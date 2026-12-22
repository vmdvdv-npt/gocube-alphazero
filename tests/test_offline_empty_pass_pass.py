"""Synthetic offline replay eligibility via the V2 job contract."""
import json

import pytest
import torch

from gocube_golden.artifact_resolver import ArtifactResolver
from gocube_golden.orchestrator_v2 import production_entrypoint as cli, replay_sources as replay
from gocube_golden.provenance import file_sha256
from test_offline_scratch import mixed_fixture


def make_source(root, name, *, extra=(), traces=True):
    source = dict(id=name, lineage_id=name, topology="torus9", board_size=9, komi=4.5,
                  target="golden-2", weight=1, shards=[])
    owner = root / "torus9/archive" / name
    owner.mkdir(parents=True)
    (owner / "manifest.json").write_text(json.dumps(dict(status="ARCHIVED", topology="torus9", lineage_id=name)))
    board, contract = replay.condition(source)
    games = []
    moves = []
    start = {"a": 0, "b": 20}[name]
    for game_id, point, trace, label in [
        *((f"{name}-{i}", start + i, [start + i, "PASS", "PASS"], None) for i in range(20)),
        *extra,
    ]:
        n = 2
        obs = torch.zeros(n, *board.observation_shape)
        obs[:, 2] = obs[:, 4] = 1.
        legal = torch.ones(n, board.action_count, dtype=torch.bool)
        if point is not None:
            obs[:, 0, point] = 1.
            obs[:, 4, point] = 0.
            legal[:, point] = False
        game = dict(game_id=game_id, observation=obs, actor_hash="actor", contract=contract,
                    komi=board.komi, legal=legal, visits=legal.long(),
                    pi=legal.float() / legal.sum(1, keepdim=True),
                    score=torch.full((n,), -board.komi / board.score_scale),
                    z=torch.tensor([[0., 0., 1.]] * n),
                    ownership=torch.full((n, board.point_count), 2, dtype=torch.long))
        if label:
            game["split"] = label
        games.append(game)
        moves.append(trace)
    path = owner / "games.pt"
    data = dict(metadata={"batch_komi": board.komi, "board_size": board.width}, detail={}, games=games)
    if traces:
        data["action_traces"] = moves
    torch.save(data, path)
    source["shards"].append(dict(path=path.name, sha256=file_sha256(path)))
    return source, path


def test_offline_cli_filter_excludes_empty_two_pass_games_from_every_panel(tmp_path, capsys):
    torch.set_num_threads(1)
    raw = mixed_fixture(tmp_path)
    # Same observations across sources and supplied split labels must never
    # become a training or held-out sample once this explicit policy is on.
    a, a_path = make_source(tmp_path, "a", extra=[
        ("a-empty", None, ["PASS", "PASS"], "validation"),
        ("completed-nonempty", 47, ["PASS", "PASS"], None),
        ("short-sample", None, ["PASS", 49, "PASS", "PASS"], None),
    ])
    b, b_path = make_source(tmp_path, "b", extra=[("b-empty", None, ["PASS", "PASS"], "test")])
    raw["replay_sources"]["datasets"] = [a, b]
    raw["offline_scratch"]["exclude_empty_board_pass_pass"] = True
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(raw))
    assert cli.main(["job", str(job_path), "--runs-root", str(tmp_path), "--check"]) == 0
    normalized = json.loads(capsys.readouterr().out)
    plan = normalized["resolved"]["workflow"]["steps"][0]["config"]
    assert plan["offline_scratch"]["exclude_empty_board_pass_pass"] is True
    result_root = tmp_path / "offline-index"
    resolver = ArtifactResolver(tmp_path)
    panels, result = replay.prepare_offline(plan, resolver, result_root, mark=None)
    ids = {g["game_id"] for data in panels.values() for window in data[1:] for g in window}
    assert (result["games"], result["positions"]) == (42, 84)
    assert ids >= {"completed-nonempty", "short-sample"}
    assert {"a-empty", "b-empty"}.isdisjoint(ids)
    audit = result["replay_eligibility"]
    assert audit["reason"] == "two_passes_from_empty_board"
    assert [audit[k] for k in ("excluded_games", "excluded_positions")] == [2, 4]
    assert audit["by_source"] == {"a": {"games": 1, "positions": 2}, "b": {"games": 1, "positions": 2}}
    assert json.loads((result_root / "dataset.json").read_text())["replay_eligibility"] == audit
    assert replay.prepare_offline(plan, resolver, result_root, mark=None)[1] == result
    assert file_sha256(a_path) == a["shards"][0]["sha256"]
    assert file_sha256(b_path) == b["shards"][0]["sha256"]
    plan["offline_scratch"]["exclude_empty_board_pass_pass"] = False
    with pytest.raises(ValueError, match="Duplicate replay game"):
        replay.prepare_offline(plan, resolver, None, mark=None)


@pytest.mark.parametrize("duplicate_ids", [False, True])
def test_filter_never_disables_existing_duplicate_protections(tmp_path, duplicate_ids):
    # Distinct games with duplicated ordinary trajectories are still blocked;
    # so are repeated IDs, even if those IDs otherwise qualify for exclusion.
    options = [("same-ID", None, ["PASS", "PASS"], None)] * 2 if duplicate_ids else [
        ("normal-1", 55, [55, "PASS", "PASS"], None),
        ("normal-2", 55, [55, "PASS", "PASS"], None),
    ]
    a, _ = make_source(tmp_path, "a", extra=options)
    split = {"seed": 7, "train": .9, "validation": .05, "test": .05}
    with pytest.raises(ValueError, match="Duplicate replay game"):
        replay.load_sources({"datasets": [a]}, tmp_path, (), (), split=split, empty_pass_pass_audit={})


def test_missing_action_trace_is_not_inferred_and_online_cannot_opt_in(tmp_path):
    a, _ = make_source(tmp_path, "a", extra=[("unknown", None, [], None)], traces=False)
    spec = {"datasets": [a]}
    split = {"seed": 7, "train": .9, "validation": .05, "test": .05}
    audit = {}
    panels = replay.load_sources(spec, tmp_path, (), (), split=split, empty_pass_pass_audit=audit)
    assert "unknown" in {g["game_id"] for window in panels["a"][1:] for g in window}
    assert audit == {"a": {"games": 0, "positions": 0}}
    with pytest.raises(ValueError, match="independent offline"):
        replay.load_sources(spec, tmp_path, (), (), empty_pass_pass_audit={})
