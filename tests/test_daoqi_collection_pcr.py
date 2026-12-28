"""Protocol 2 budget validation and signed frozen-collection integration."""
from concurrent.futures import Future
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from conftest import operator_entry
from gocube_golden.artifact_catalog import ArtifactCatalog
from gocube_golden.artifact_resolver import ArtifactResolver
from gocube_golden.notifications import NotificationDispatcher, NotificationStore
from gocube_golden.orchestrator_v2 import (
    daoqi_collection, execution_permit, frozen_collection, operator_job, production_entrypoint, replay_sources,
)
from gocube_golden.orchestrator_v2.workflow import WorkflowRunner, WorkflowSpec, pending_control
from gocube_golden.torus9_pcr import PlayoutCapRandomization
from gocube_golden.torus9_selfplay import torus9_game_seed
from tools.arena_daoqi import DaoqiPlayer, DaoqiPlayerError, analysis_query, pcr_visit_target

EXAMPLE = Path("configs/operator/daoqi-torus16-pcr64-256.json")


def example():
    return json.loads(EXAMPLE.read_text())


@pytest.mark.parametrize("field", ["no-protocol", "board", "reuse", "mcts", "mixed-komi", "fixed"])
def test_daoqi_pcr_is_explicit_and_scoped(field):
    raw = example()
    play = raw["self_play"]
    if field == "no-protocol":
        del play["external_player"]["tree_reuse_protocol"]
    elif field == "board":
        play["board_mix"] = {"9": 1}
    elif field == "reuse":
        play["tree_reuse"] = False
    elif field == "mcts":
        raw["training"]["mcts_simulations"] = 64
    elif field == "mixed-komi":
        del play["komi_cycle"]
        play["komi_mix"] = {"4.5": 1, "5.5": 1}
    else:
        play.update(search_mode="fixed")
        del play["pcr"]
    with pytest.raises(ValueError, match="Daoqi"):
        operator_job.parse_job(raw)


def test_total_policy_not_new_only_and_first_root_expansion():
    for trace, inherited, fresh in [([], 0, 64), ([36], 61, 256), ([36, 71], 188, 64)]:
        q = dict(analysis_query("ply", trace, 256, 16, 5.5), gocubeNewChildVisits=fresh)
        total = max(1, inherited) + fresh
        r = dict(id="ply", turnNumber=len(trace), isDuringSearch=False, gocubeInheritedRootVisits=inherited,
                 gocubeRequestedNewChildVisits=fresh, gocubeNewChildVisits=fresh,
                 rootInfo={"visits": total, "currentPlayer": "W" if len(trace) % 2 else "B"},
                 moveInfos=[{"move": "A16", "order": 0, "visits": total - 1}])
        counts, raw_inherited = pcr_visit_target(r, q)
        assert raw_inherited == inherited and sum(counts) == total - 1
        for wrong in (dict(r, gocubeNewChildVisits=fresh - 1),
                      dict(r, moveInfos=[{"move": "A16", "order": 0, "visits": total - 2}]),
                      dict(r, rootInfo={**r["rootInfo"], "visits": total - 1})):
            with pytest.raises(DaoqiPlayerError):
                pcr_visit_target(wrong, q)


class FakePCRAnalysis:
    """Only transport is mocked: worker RNG, shared buffers and replay are real."""

    requests = []

    def __init__(self, player, log_dir, *, komi, targets):
        self.player = player
        self.komi = komi
        assert targets and player.options.board_size == 16

    def start(self):
        pass

    def close(self):
        pass

    def submit(self, ident, actions, *, slot, new_child_visits):
        assert new_child_visits in (64, 256)
        self.requests.append((self.komi, slot, tuple(actions), new_child_visits))
        inherited_root = 11 if actions else 0
        counts = [0] * 256 + [new_child_visits + max(0, inherited_root - 1)]
        f = Future()
        f.set_result((counts, inherited_root))
        return f


def test_native_cli_checked_and_collection_resume_keeps_all_64_256_rows(tmp_path, monkeypatch, capsys):
    torch.set_num_threads(1)
    raw = example()
    raw["run_id"] = "torus16-pcr-transport-test"
    raw["execution"]["workers"] = 2
    raw["training"].update(iterations=2, games_per_iteration=8)
    raw["self_play"]["external_player"].update(installation=str(tmp_path), capacity=8, analysis_workers=8)
    raw["self_play"]["master_seed"] = 17
    resolved_options = None

    def resolve(options):
        nonlocal resolved_options
        resolved_options = options
        assert options.tree_reuse_protocol == 2
        return DaoqiPlayer(options, "sha256:" + "1" * 64, "sha256:" + "2" * 64, "mock CUDA")

    monkeypatch.setattr(DaoqiPlayer, "resolve", staticmethod(resolve))
    monkeypatch.setattr(daoqi_collection, "DaoqiAnalysis", FakePCRAnalysis)
    FakePCRAnalysis.requests.clear()
    path = tmp_path / "job.json"
    path.write_text(json.dumps(raw))
    runs = tmp_path / "runs"
    assert production_entrypoint.main(["job", str(path), "--runs-root", str(runs), "--check"]) == 0
    validated = json.loads(capsys.readouterr().out)
    assert validated["state"] == "VALIDATED" and resolved_options.board_size == 16
    spec = WorkflowSpec.from_dict(validated["resolved"]["workflow"])
    plan, = spec.steps
    assert plan.action == "frozen_collection" and plan.config["lineage_topology"] == "torus16"
    assert plan.config["self_play"]["external_player"]["options"]["tree_reuse_protocol"] == 2
    assert not runs.exists()
    workflow = runs / "torus9/orchestration/workflows" / spec.workflow_id
    output = runs / "torus16/active" / spec.workflow_id
    monkeypatch.setattr(frozen_collection, "create_telegram_dispatcher", lambda root:
                        NotificationDispatcher(NotificationStore(root), background=False,
                                               transport=SimpleNamespace(send=lambda msg: None)))
    monkeypatch.setattr(frozen_collection.shutil, "disk_usage", lambda p: SimpleNamespace(free=20 * 2**30))
    native = frozen_collection.generate_shard

    def generate(*args, **kwargs):
        result = native(*args, **dict(kwargs, device="cpu"))
        return result

    monkeypatch.setattr(frozen_collection, "generate_shard", generate)

    def collect(*, config, state, resume, **kw):
        calls = 0

        def boundary():
            nonlocal calls
            calls += 1
            if calls == 2 and not resume:
                frozen_collection.atomic_write_json(workflow / "runtime/control.json",
                    dict(operation="stop", id="stop-boundary", spec_fingerprint=state["spec_fingerprint"]), strict=True)
            frozen_collection.operation_boundary()

        return frozen_collection.collect(dict(config, workflow_id=spec.workflow_id),
            resolver=ArtifactResolver(runs), resume=resume, boundary=boundary,
            requested=lambda: bool(pending_control(workflow, state)))

    runner = WorkflowRunner(spec, root=workflow, handlers={"frozen_collection": collect})
    with operator_entry(), execution_permit._production_authority(
            mode="generate-only", topology="torus9", run_id=spec.workflow_id,
            code_identity="test-pinned-commit"):
        stopped = runner.run()
        assert stopped["state"] == "SOFT_STOPPED"
        assert len(FakePCRAnalysis.requests) == 16
        assert {k for k, *_ in FakePCRAnalysis.requests} == {5.5}
        resumed = runner.run()
    assert resumed["state"] == "COMPLETED"
    assert len(FakePCRAnalysis.requests) == 32 and {k for k, *_ in FakePCRAnalysis.requests} == {5.5, 4.5}
    catalog = ArtifactCatalog.load(output / "runtime/artifact-catalog.json", root=output)
    assert list(catalog.payload["generations"]) == ["1", "2"]
    assert not list((output / "checkpoints").glob("*.pt"))
    caps = PlayoutCapRandomization(64, 256, .25)
    seen = set()
    for komi, gen in [(5.5, 1), (4.5, 2)]:
        shard, = [x for x in catalog.payload["generations"][str(gen)]["artifact_paths"] if x.startswith("replay/")]
        source = {"topology": "torus16", "lineage_id": spec.workflow_id, "board_size": 16,
                  "komi": komi, "target": "golden-2", "shards": [{"path": shard, "sha256": catalog.identity(shard)["sha256"]}]}
        verified = list(replay_sources.references(runs, source))
        assert len(verified) == 1
        board, target = replay_sources.condition(source)
        indexed = replay_sources._index(replay_sources.ShardReader(), *verified[0], board, target, None)
        assert len(indexed) == 8 and sum(row[2] for row in indexed) == 16
        saved = torch.load(verified[0][0], weights_only=True)
        assert saved["metadata"]["replay_positions"] == "all"
        assert saved["detail"]["positions"] == 16
        assert len(saved["games"]) == len(saved["action_traces"]) == 8
        for game, trace in zip(saved["games"], saved["action_traces"]):
            assert trace == ["PASS", "PASS"]
            expected = [256 if caps.mode(torus9_game_seed(17, spec.workflow_id, game["game_id"]), ply) == "full"
                        else 64 for ply in (1, 2)]
            seen.update(expected)
            assert game["observation"].shape == (2, 5, 256)
            assert game["requested_new_simulations"].tolist() == game["new_simulations"].tolist() == expected
            assert game["inherited_visits"].tolist() == [0, 10]
            assert game["visits"].sum(1).tolist() == [expected[0], expected[1] + 10]
            assert game["pi"][:, -1].tolist() == [1., 1.]
    assert seen == {64, 256}
