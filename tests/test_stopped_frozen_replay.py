"""Native V2 replay export on an isolated, properly stopped PCR collection."""
import json
from types import SimpleNamespace

import pytest
import torch

from conftest import operator_entry
from gocube_golden.artifact_catalog import ArtifactCatalog
from gocube_golden.artifact_resolver import ArtifactResolver
from gocube_golden.notifications import NotificationDispatcher, NotificationStore, RecordingEventSink
from gocube_golden.orchestrator_v2 import execution_permit as permits, frozen_collection as frozen
from gocube_golden.orchestrator_v2 import operator_job, production_entrypoint as cli
from gocube_golden.orchestrator_v2 import collection_queue, replay_sources
from gocube_golden.orchestrator_v2.board_mix import game_identity
from gocube_golden.orchestrator_v2.stopped_replay import export_id, is_exported
from gocube_golden.orchestrator_v2.workflow import WorkflowRunner, WorkflowSpec, pending_control
from gocube_golden.provenance import file_sha256
from test_offline_scratch import compiled, cpu, mixed_fixture


def test_export_stopped_part_of_pcr_quota_via_cli(tmp_path, monkeypatch, capsys):
    torch.set_num_threads(1)
    runs = tmp_path / "runs"
    resolver = ArtifactResolver(runs)
    from gocube_golden.orchestrator_v2.scratch_training import ScratchTrainer
    create = ScratchTrainer.__init__

    def pass_biased_init(self, *args, **kwargs):
        create(self, *args, **kwargs)
        with torch.no_grad():
            self.model.pass_policy.bias.fill_(50.)

    monkeypatch.setattr(ScratchTrainer, "__init__", pass_biased_init)
    with operator_entry():
        cpu(compiled(mixed_fixture(runs), resolver), resolver, RecordingEventSink())
    raw = {"schema": operator_job.SCHEMA, "run_id": "frozen", "parent": "smoke/S4",
           "training": {"iterations": 3, "games_per_iteration": 8, "mcts_simulations": 400},
           "execution": {"workers": 1},
           "self_play": {"generate_only": True, "komi_cycle": [2.5, 2.5, 3.5],
                         "master_seed": 10, "referee": "golden-2", "search_mode": "pcr",
                         "search_backend": "daoqi-native-v1", "tree_reuse": True,
                         "pcr": {"cheap_simulations": 64, "full_simulations": 400, "full_probability": .25},
                         "collection_queue": {"active_games": 2, "gpu_batch_cap": 4,
                                              "mode": "continuous", "replay_positions": "all"}}}
    path = tmp_path / "job.json"
    path.write_text(json.dumps(raw))
    resolved = cli.launch_operator_job(raw, runs_root=runs, check_only=True)
    registration = operator_job.registration_root(raw, runs)
    registration.mkdir(parents=True)
    (registration / ".registration.lock").touch()
    commit = cli._entrypoint_code_identity()
    submission = cli.sha256_fingerprint(raw)
    registration_commit = cli.sha256_fingerprint(
        [commit, submission, resolved["parameters"], resolved["resolved"]])
    for name, value in (("execution-commit.json", {"commit": commit, "submission_sha256": submission,
                                                  "registration_sha256": registration_commit}),
                        ("parameters.json", resolved["parameters"]), ("resolved.json", resolved["resolved"])):
        (registration / name).write_text(cli.canonical_json(value) + "\n")
    spec = WorkflowSpec.from_dict(resolved["resolved"]["workflow"])
    workflow = runs / "torus9/orchestration/workflows/frozen"
    root = runs / "torus9/active/frozen"
    destination = root.parent / export_id("frozen")
    notices = []
    monkeypatch.setattr(frozen, "create_telegram_dispatcher", lambda output:
                        NotificationDispatcher(NotificationStore(output), background=False,
                                               transport=SimpleNamespace(send=notices.append)))
    monkeypatch.setattr(frozen.shutil, "disk_usage", lambda path: SimpleNamespace(free=20 * 2**30))
    monkeypatch.setattr(cli, "_require_committed_job_code", lambda: None)
    monkeypatch.setattr(cli, "_require_file_backed_entrypoint", lambda: None)
    load_model, engine = frozen.load_model, collection_queue.selfplay
    monkeypatch.setattr(frozen, "load_model", lambda obj, **kw: load_model(obj, device="cpu"))

    def collect(*, config, state, resume, **kwargs):
        def simulate(*args, on_record, **kw):
            def completed(record, active):
                on_record(record, active)
                if record.game_id == game_identity("frozen", 2, 0):
                    frozen.atomic_write_json(workflow / "runtime/control.json",
                        dict(operation="stop", id="stop-1", spec_fingerprint=state["spec_fingerprint"]),
                        strict=True)
            return engine(*args, **dict(kw, device="cpu"), on_record=completed)
        monkeypatch.setattr(collection_queue, "selfplay", simulate)
        return frozen.collect(dict(config, workflow_id=spec.workflow_id), resolver=resolver, resume=resume,
                              requested=lambda: bool(pending_control(workflow, state)))

    with operator_entry(), permits._production_authority(
            mode="generate-only", topology="torus9", run_id="frozen", code_identity=commit):
        runner = WorkflowRunner(spec, root=workflow, handlers={"frozen_collection": collect})
        assert runner.run()["state"] == "SOFT_STOPPED"
    stage = root / "runtime/queue"
    paths = sorted(stage.glob("g*/*.pt"))
    assert 8 < len(paths) < 16
    snapshot = {}
    for path_stage in paths:
        item = torch.load(path_stage, weights_only=True)
        game = item["game"]
        snapshot[game["game_id"]] = (item["seed"], item["trace"], game)
    before = {str(p.relative_to(root)): file_sha256(p) for p in root.rglob("*") if p.is_file()}
    args = ["job", str(path), "--export-stopped-replay", "--runs-root", str(runs)]
    capsys.readouterr()
    assert cli.main([*args, "--check"]) == 0
    check = json.loads(capsys.readouterr().out)
    assert check["state"] == "VALIDATED" and check["games"] == check["valid_games"] == len(paths)
    assert not destination.exists() and not is_exported(runs, "frozen")
    assert set(check["positions_by_new_simulations"]) == {"64", "400"}
    assert cli.main(args) == 0
    exported = json.loads(capsys.readouterr().out)
    assert exported["state"] == "COMPLETED" and exported["games"] == len(paths)

    assert is_exported(runs, "frozen")
    assert json.loads((registration / "stopped-replay-export.json").read_text())["export_lineage"] == destination.name
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out) == exported
    assert before == {str(p.relative_to(root)): file_sha256(p) for p in root.rglob("*") if p.is_file()}
    assert not list(destination.glob("checkpoints/*.pt"))
    manifest = json.loads((destination / "manifest.json").read_text())
    assert manifest["parent_checkpoint"] == exported["parent_checkpoint"]
    assert manifest["status"] == "ACTIVE"
    catalog = ArtifactCatalog.load(destination / "runtime/artifact-catalog.json", root=destination)
    assert catalog.fingerprint == exported["catalog_fingerprint"]
    source = {"topology": "torus9", "lineage_id": destination.name,
              "shards": [{k: row[k] for k in ("path", "sha256")} for row in exported["shards"]]}
    loaded = []
    for replay, sha in replay_sources.references(runs, source):
        assert file_sha256(replay) == sha
        data = torch.load(replay, weights_only=True)
        seeds = {diag["id"]: diag["seed"] for diag in data["detail"]["records"] if "seed" in diag}
        for game, trace in zip(data["games"], data["action_traces"]):
            key = game["game_id"]
            loaded.append(key)
            seed, original_trace, original = snapshot[key]
            assert seeds[key] == seed
            assert trace == original_trace
            for k, v in original.items():
                assert torch.equal(v, game[k]) if torch.is_tensor(v) else v == game[k]
    assert len(loaded) == len(set(loaded)) == len(snapshot)
    monkeypatch.setattr("gocube_golden.notifications.telegram.load_config", lambda: object())
    with pytest.raises(ValueError, match="resume is closed"):
        cli.main(["job", str(path), "--resume", "--runs-root", str(runs)])
