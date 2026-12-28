"""Narrow historical PCR dedup opt-in; no production replay or CUDA."""
import json

import pytest
import torch

from gocube_golden.artifact_resolver import ArtifactResolver
from gocube_golden.orchestrator_v2 import operator_job, production_entrypoint as cli, replay_sources as replay
from gocube_golden.provenance import file_sha256
from test_offline_scratch import mixed_fixture

SPLIT = {"seed": 7, "train": .9, "validation": .05, "test": .05}


def make_source(root, name, extra=(), *, target="historical"):
    source = dict(id=name, lineage_id=name, topology="torus9", board_size=9, komi=1.5,
                  target=target, weight=1, shards=[])
    owner = root / "torus9/archive" / name
    owner.mkdir(parents=True)
    (owner / "manifest.json").write_text(json.dumps(dict(status="ARCHIVED", topology="torus9", lineage_id=name)))
    board, contract = replay.condition(source)
    games = []
    start = {"a": 0, "b": 20}[name]
    for game_id, point, n, label in [
        *((f"{name}-{i}", start + i, 2, "validation" if i == 0 else None) for i in range(10)),
        *extra,
    ]:
        if n == 0:
            games.append(dict(game_id=game_id, technical=True))
            continue
        obs = torch.zeros(n, *board.observation_shape)
        obs[:, 2] = obs[:, 4] = 1.
        obs[:, 0, point] = 1.
        obs[:, 4, point] = 0.
        legal = torch.ones(n, board.action_count, dtype=torch.bool)
        legal[:, point] = False
        game = dict(game_id=game_id, observation=obs, actor_hash="fixture", contract=contract,
                    komi=board.komi, legal=legal, visits=legal.long(),
                    pi=legal.float() / legal.sum(1, keepdim=True),
                    score=torch.full((n,), -board.komi / board.score_scale),
                    z=torch.tensor([[0., 0., 1.]] * n),
                    ownership=torch.full((n, board.point_count), 2, dtype=torch.long))
        if label == "corrupt":
            game["pi"][0, 0] = float("nan")
        elif label:
            game["split"] = label
        games.append(game)
    path = owner / "games.pt"
    torch.save(dict(contract=contract, actor_hash="fixture", games=games), path)
    source["shards"].append(dict(path=path.name, sha256=file_sha256(path)))
    return source, path


def test_historical_dedup_cli_counts_cross_source_and_preserves_first_split(tmp_path, capsys):
    torch.set_num_threads(1)
    raw = mixed_fixture(tmp_path)
    a, a_path = make_source(tmp_path, "a", [("same-source", 0, 2, "train")])
    b, b_path = make_source(tmp_path, "b", [
        ("cross-source", 1, 2, "test"),
        ("technical-unique", 0, 0, None),
    ])
    raw["replay_sources"]["datasets"] = [a, b]
    raw["offline_scratch"]["exclude_duplicate_historical_trajectories"] = True
    path = tmp_path / "job.json"
    path.write_text(json.dumps(raw))
    assert cli.main(["job", str(path), "--runs-root", str(tmp_path), "--check"]) == 0
    plan = json.loads(capsys.readouterr().out)["resolved"]["workflow"]["steps"][0]["config"]
    resolver = ArtifactResolver(tmp_path)
    root = tmp_path / "index"
    panels, result = replay.prepare_offline(plan, resolver, root, mark=None)
    assert (result["games"], result["positions"]) == (20, 40)
    audit = result["historical_trajectory_eligibility"]
    assert audit["excluded_games"] == 2 and audit["excluded_positions"] == 4
    assert audit["by_source"] == {"a": {"games": 1, "positions": 2}, "b": {"games": 1, "positions": 2}}
    assert audit["max_observation_rows"] == 3
    assert "a-0" in {g["game_id"] for g in panels["a"][2]}
    all_games = [g for panel in panels.values() for window in panel[1:] for g in window]
    assert len({replay._trajectory(g) for g in all_games}) == len(all_games)
    assert {"same-source", "cross-source", "technical-unique"}.isdisjoint(g["game_id"] for g in all_games)
    assert json.loads((root / "dataset.json").read_text())["historical_trajectory_eligibility"] == audit
    assert replay.prepare_offline(plan, resolver, root, mark=None)[1] == result
    assert [file_sha256(a_path), file_sha256(b_path)] == [s["shards"][0]["sha256"] for s in (a, b)]
    plan["offline_scratch"]["exclude_duplicate_historical_trajectories"] = False
    with pytest.raises(ValueError, match="Duplicate replay game"):
        replay.prepare_offline(plan, resolver, None, mark=None)


@pytest.mark.parametrize("extra,error", [
    ([("duplicate", 0, 2, None), ("duplicate", 1, 2, None)], "Duplicate replay game"),
    ([("long-original", 70, 4, None), ("long-copy", 70, 4, None)], "Duplicate replay game"),
    ([("corrupt-copy", 0, 2, "corrupt")], "nonfinite"),
    ([("invalid-split-copy", 0, 2, "unknown")], "Unknown replay split"),
    ([("a-0", 0, 0, None)], "Duplicate replay game"),
])
def test_historical_dedup_does_not_hide_ids_long_duplicates_invalid_or_technical(tmp_path, extra, error):
    a, _ = make_source(tmp_path, "a", extra)
    with pytest.raises(ValueError, match=error):
        replay.load_sources({"datasets": [a]}, tmp_path, (), (), split=SPLIT, historical_dedup_audit={})


def test_historical_dedup_scope_and_fingerprint(tmp_path):
    raw = mixed_fixture(tmp_path)
    a, _ = make_source(tmp_path, "a")
    raw["replay_sources"]["datasets"] = [a]
    resolver = ArtifactResolver(tmp_path)
    from test_offline_scratch import compiled
    original = replay.prepare_offline(compiled(raw, resolver), resolver, None, None)[1]
    raw["offline_scratch"]["exclude_duplicate_historical_trajectories"] = True
    filtered = replay.prepare_offline(compiled(raw, resolver), resolver, None, None)[1]
    assert filtered["games"] == original["games"]
    assert filtered["dataset_fingerprint"] != original["dataset_fingerprint"]
    assert filtered["split_fingerprint"] != original["split_fingerprint"]
    with pytest.raises(ValueError, match="independent offline"):
        replay.load_sources({"datasets": [a]}, tmp_path, (), (), historical_dedup_audit={})
    raw["replay_sources"]["datasets"][0]["target"] = "golden-2"
    with pytest.raises(ValueError, match="historical offline Torus9"):
        operator_job.parse_job(raw)
    raw["offline_scratch"]["exclude_duplicate_historical_trajectories"] = "true"
    with pytest.raises(ValueError, match="boolean"):
        operator_job.parse_job(raw)
