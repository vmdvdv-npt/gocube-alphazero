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
    return {"schema": job.SCHEMA, "run_id": "series", "arenas": [
        {"id": str(i), "candidate": f"lineage/S{4-i}", "select_winner": True,
         "reference": "previous_winner" if i > 1 else "lineage/S4",
         "games": 768, "mcts_simulations": 64, "master_seed": 123,
         "execution": {"workers": 16, "games_per_worker": 12, "inference_batch_rows": 64, "inference_batch_wait_ms": 4}}
        for i in range(1, 4)]}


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
        assert "referee=golden-2" in cfg["profile"]
    assert job.parse_job(job.parse_job(params())) == job.parse_job(params())
    with pytest.raises(ValueError):
        job.parse_job({**params(), "arena_series": {}})


def select(wins, losses, draws, validity="VALID", technical=0, mismatch=False):
    candidate, reference = node("S3", 3).ref.to_dict(), node("S4", 4).ref.to_dict()
    arena = {"validity": validity, "candidate_checkpoint": candidate, "reference_checkpoint": reference,
             "metrics": {"candidate_wins": wins, "reference_wins": losses, "draws": draws, "valid_games": 768},
             "summary": {"technical_games": technical}}
    return WorkflowRunner._select({"rule": "arena-winner", "tie": "reference", "arena_result": arena, "expected_games": 768,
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


@pytest.mark.parametrize("chain", [True, False])
def test_operator_stop_commits_result_and_resumes_once(monkeypatch, tmp_path, capsys, chain):
    import json
    from gocube_golden.orchestrator_v2 import production_entrypoint as entry
    from gocube_golden.orchestrator_v2.operator_pause import arena_control
    from gocube_golden.orchestrator_v2.workflow import WorkflowSpec

    def payload():
        raw = params()
        if not chain:
            for item in raw["arenas"]:
                del item["select_winner"]
                item["reference"] = "lineage/S4"
        return raw

    nodes = {f"lineage/S{i}": node(f"S{i}", i) for i in range(1, 5)}
    monkeypatch.setattr(job, "resolve_checkpoint", lambda selector, *, resolver: nodes[selector])
    plan = job.compile_job(payload(), resolver=SimpleNamespace(), execution_commit="a" * 40)
    base = tmp_path / "torus9" / "orchestration"
    folder = base / "jobs" / "series"
    folder.mkdir(parents=True)
    parameters = folder / "parameters.json"
    from gocube_golden.provenance import canonical_json
    from gocube_golden.notifications import telegram
    from gocube_golden.orchestrator_v2.immutable_runtime import ImmutableRuntimeManager
    parameters.write_text(canonical_json(job.parse_job(payload())) + "\n")
    (folder / "resolved.json").write_text(canonical_json(plan) + "\n")
    (folder / "execution-commit.json").write_text(canonical_json({"commit": "a" * 40}) + "\n")
    monkeypatch.setattr(telegram, "load_config", lambda: ("mock", "mock"))
    monkeypatch.setattr(entry, "_require_committed_job_code", lambda: None)
    monkeypatch.setattr(ImmutableRuntimeManager, "ensure", lambda _, commit: commit)
    monkeypatch.setattr(entry, "_launch_durable_workflow_controller",
                        lambda path, **kw: {"runtime": kw["runtime"]})
    root = base / "workflows" / "series"
    seen = []

    def command(name):
        assert entry.main(["job", "--" + name, str(parameters), "--runs-root", str(tmp_path)]) == 0
        return json.loads(capsys.readouterr().out)

    def arena(config, **kwargs):
        seen.append((config["candidate_label"], config["reference_label"]))
        if len(seen) == 1:
            pending = command("stop-after-arena")
            assert pending["stop_requested"] and not pending["safe_to_shutdown"]
            assert command("stop-after-arena")["request_id"] == pending["request_id"]
            with pytest.raises(ValueError, match="another operator request"):
                command("pause")
            assert command("stop-after-arena")["last_started"] == "arena-1"
        elif len(seen) == 2:
            assert not command("status")["stop_requested"]
        else:
            assert command("stop-after-arena")["last_arena"]
        return {"candidate_checkpoint": config["candidate_checkpoint"], "reference_checkpoint": config["reference_checkpoint"],
                "validity": "VALID", "metrics": {"candidate_wins": 400, "reference_wins": 368,
                "draws": 0, "valid_games": 768}, "summary": {"technical_games": 0}}

    def run():
        return WorkflowRunner(WorkflowSpec.from_dict(plan["workflow"]), root=root, handlers={"arena": arena}).run()

    stopped = run()
    assert stopped["state"] == "SOFT_STOPPED"
    if chain:
        assert stopped["steps"]["winner-1"]["outputs"]["selected"]["checkpoint_id"] == "S3"
    assert stopped["steps"]["arena-2"]["attempts"] == 0
    status = command("status")
    assert not status["controller_active"] and status["safe_to_shutdown"]
    assert status["acknowledged_request_id"] == stopped["consumed_arena_stop"]["id"]
    assert command("stop-after-arena")["state"] == "SOFT_STOPPED"
    assert command("resume")["runtime"] == "a" * 40
    assert run()["state"] == "COMPLETED"
    assert seen == [("S3", "S4"), ("S2", "S3" if chain else "S4"), ("S1", "S2" if chain else "S4")]
    assert command("status")["completed_comparisons"] == 3
    wrong = payload()
    wrong["arenas"][0]["games"] = 64
    with pytest.raises(ValueError, match="parameters differ"):
        arena_control(wrong, tmp_path, request_stop=True)
    legacy = json.loads((root / "state.json").read_text())
    del legacy["arena_stop_protocol"]
    (root / "state.json").write_text(json.dumps(legacy))
    with pytest.raises(ValueError, match="pinned workflow"):
        arena_control(payload(), tmp_path, request_stop=True)
