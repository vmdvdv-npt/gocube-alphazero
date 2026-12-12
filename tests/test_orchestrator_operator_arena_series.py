from types import SimpleNamespace

import pytest

from gocube_golden.artifact_graph import CheckpointRef, EffectiveConfig
from gocube_golden.orchestrator_v2 import operator_job as job
from gocube_golden.orchestrator_v2.workflow import WorkflowDecisionRequired, WorkflowRunner


def node(name, i):
    cfg = EffectiveConfig(topology="torus9", compatibility={"input_channels": 5}, self_play={"komi": 1.5},
                          training={"optimizer": "Adam"}, replay={}, execution={}, extensions={})
    return SimpleNamespace(ref=CheckpointRef("torus9", "lineage", name, i, f"checkpoints/{name}.pt", "sha256:" + str(i) * 64),
                           effective_config=SimpleNamespace(config=cfg))


def params():
    return {"schema": job.SCHEMA, "run_id": "series", "arena_series": {
        "leader": "lineage/S4", "challengers": ["lineage/S3", "lineage/S2", "lineage/S1"],
        "games": 768, "mcts_simulations": 64, "master_seed": 123,
        "execution": {"workers": 16, "games_per_worker": 12, "inference_batch_rows": 64, "inference_batch_wait_ms": 4}}}


def test_series_compiles_pinned_conditional_arenas(monkeypatch):
    nodes = {f"lineage/S{i}": node(f"S{i}", i) for i in range(1, 5)}
    monkeypatch.setattr(job, "resolve_checkpoint", lambda selector, *, resolver: nodes[selector])
    steps = job.compile_job(params(), resolver=SimpleNamespace(), execution_commit="a" * 40)["workflow"]["steps"]
    assert [s["action"] for s in steps] == ["arena", "select"] * 3
    for i, step in enumerate(steps[::2]):
        cfg = step["config"]
        assert cfg["candidate_checkpoint"] == nodes[f"lineage/S{3-i}"].ref.to_dict()
        assert cfg["reference_checkpoint"] == (nodes["lineage/S4"].ref.to_dict() if i == 0 else {"$ref": f"winner-{i}.outputs.selected"})
        assert cfg["arena_config"]["games_per_worker"] == 12
        assert cfg["arena_config"]["inference_batch_wait_ms"] == 4
        assert cfg["arena_config"]["strict_production"] is True
        assert cfg["master_seed"] == 123
        assert "referee=daoqi" not in cfg["profile"]
    assert job.parse_job(job.parse_job(params())) == job.parse_job(params())
    with pytest.raises(ValueError):
        job.parse_job({**params(), "training": {"iterations": 0}})


def select(wins, losses, draws, validity="VALID", technical=0, mismatch=False):
    candidate, reference = node("S3", 3).ref.to_dict(), node("S4", 4).ref.to_dict()
    arena = {"validity": validity, "candidate_checkpoint": candidate, "reference_checkpoint": reference,
             "metrics": {"candidate_wins": wins, "reference_wins": losses, "draws": draws, "valid_games": 768},
             "summary": {"technical_games": technical}}
    return WorkflowRunner._select({"rule": "arena-series-winner", "arena_result": arena, "expected_games": 768,
        "candidates": {"candidate": {"checkpoint": reference if mismatch else candidate, "effective_config": {}},
                       "reference": {"checkpoint": reference, "effective_config": {}}}}, {})


def test_series_winner_and_failure_gates():
    assert select(385, 383, 0)["selected_key"] == "candidate"
    assert select(383, 385, 0)["selected_key"] == "reference"
    assert select(300, 300, 168)["selected_key"] == "reference"
    for kwargs in ({"validity": "TECHNICAL"}, {"technical": 1}, {"mismatch": True}):
        with pytest.raises(WorkflowDecisionRequired):
            select(385, 383, 0, **kwargs)


def test_series_runs_order_and_stops_on_invalid(monkeypatch, tmp_path):
    from gocube_golden.orchestrator_v2.workflow import WorkflowSpec
    nodes = {f"lineage/S{i}": node(f"S{i}", i) for i in range(1, 5)}
    monkeypatch.setattr(job, "resolve_checkpoint", lambda selector, *, resolver: nodes[selector])
    plan = job.compile_job(params(), resolver=SimpleNamespace(), execution_commit="a" * 40)
    seen = []
    def arena(config, **kwargs):
        seen.append((config["candidate_checkpoint"]["checkpoint_id"], config["reference_checkpoint"]["checkpoint_id"]))
        wins, losses, draws = [(400, 368, 0), (384, 384, 0), (300, 468, 0)][len(seen) - 1]
        return {"candidate_checkpoint": config["candidate_checkpoint"], "reference_checkpoint": config["reference_checkpoint"],
                "validity": "VALID", "metrics": {"candidate_wins": wins, "reference_wins": losses,
                "draws": draws, "valid_games": 768}, "summary": {"technical_games": 0}}
    state = WorkflowRunner(WorkflowSpec.from_dict(plan["workflow"]), root=tmp_path / "valid", handlers={"arena": arena}).run()
    assert state["state"] == "COMPLETED"
    assert seen == [("S3", "S4"), ("S2", "S3"), ("S1", "S3")]
    assert state["steps"]["winner-3"]["outputs"]["selected"]["checkpoint_id"] == "S3"
    seen.clear()
    def invalid(config, **kwargs):
        result = arena(config)
        result["validity"] = "TECHNICAL"
        return result
    state = WorkflowRunner(WorkflowSpec.from_dict(plan["workflow"]), root=tmp_path / "invalid", handlers={"arena": invalid}).run()
    assert state["state"] != "COMPLETED"
    assert len(seen) == 1
