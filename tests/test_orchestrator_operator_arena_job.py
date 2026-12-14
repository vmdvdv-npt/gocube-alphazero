from types import SimpleNamespace

import pytest

from gocube_golden.artifact_graph import CheckpointRef, EffectiveConfig
from gocube_golden.orchestrator_v2 import operator_job as job


def _node(lineage: str, checkpoint_id: str, generation: int, fill: str):
    config = EffectiveConfig(
        topology="torus9",
        compatibility={"input_channels": 5},
        self_play={"komi": 1.5},
        training={"optimizer": "Adam", "batch_size": 64},
        replay={"cap": None},
        execution={"device": "cuda", "workers": 16},
        extensions={"training_driver": job.DRIVER},
    )
    return SimpleNamespace(
        ref=CheckpointRef(
            "torus9",
            lineage,
            checkpoint_id,
            generation,
            f"checkpoints/{checkpoint_id}.pt",
            "sha256:" + fill * 64,
        ),
        effective_config=SimpleNamespace(config=config),
    )


def _ladder():
    lineage = "torus9-m203-learner-recovery-20260929-v3"
    return {
        "schema": job.SCHEMA,
        "run_id": "m204-m214-ladder",
        "arenas": [
            {
                "id": "m206-vs-m204",
                "candidate": f"{lineage}/M206",
                "reference": f"{lineage}/M204",
                "games": 192,
                "mcts_simulations": 64,
            },
            {
                "id": "m208-vs-m206",
                "candidate": f"{lineage}/M208",
                "reference": f"{lineage}/M206",
                "games": 192,
                "mcts_simulations": 64,
            },
            {
                "id": "m210-vs-m208",
                "candidate": f"{lineage}/M210",
                "reference": f"{lineage}/M208",
                "games": 192,
                "mcts_simulations": 64,
            },
        ],
    }


def test_arena_only_job_does_not_implicitly_train():
    normalized = job.parse_job(_ladder())
    assert normalized["parent"] is None
    assert normalized["training"]["iterations"] == 0
    assert normalized["ab_tests"] == []
    assert len(normalized["arenas"]) == 3
    assert job.parse_job(normalized) == normalized


def test_arena_ladder_compiles_to_sequential_v2_arena_steps(monkeypatch):
    raw = _ladder()
    lineage = "torus9-m203-learner-recovery-20260929-v3"
    nodes = {
        f"{lineage}/M204": _node(lineage, "M204", 204, "a"),
        f"{lineage}/M206": _node(lineage, "M206", 206, "b"),
        f"{lineage}/M208": _node(lineage, "M208", 208, "c"),
        f"{lineage}/M210": _node(lineage, "M210", 210, "d"),
    }
    monkeypatch.setattr(
        job,
        "resolve_checkpoint",
        lambda selector, *, resolver: nodes[selector],
    )

    compiled = job.compile_job(raw, resolver=SimpleNamespace())
    steps = compiled["workflow"]["steps"]

    assert [step["action"] for step in steps] == ["arena", "arena", "arena"]
    assert [step["step_id"] for step in steps] == [
        "arena-m206-vs-m204",
        "arena-m208-vs-m206",
        "arena-m210-vs-m208",
    ]
    assert steps[0]["dependencies"] == []
    assert steps[1]["dependencies"] == ["arena-m206-vs-m204"]
    assert steps[2]["dependencies"] == ["arena-m208-vs-m206"]

    for step in steps:
        config = step["config"]
        assert config["arena_config"]["games"] == 192
        assert "simulations=64" in config["profile"]
        assert "komi=1.5" in config["profile"]
        assert config["master_seed"] == job.ARENA_RUN_MASTER_SEED
        assert config["workload"]["paired_starts"] is True
        assert config["workload"]["color_swap"] is True
        assert config["workload"]["gating"] == "off"
        assert config["candidate_checkpoint"]["sha256"].startswith("sha256:")
        assert config["reference_checkpoint"]["sha256"].startswith("sha256:")

    assert steps[0]["config"]["candidate_checkpoint"]["checkpoint_id"] == "M206"
    assert steps[0]["config"]["reference_checkpoint"]["checkpoint_id"] == "M204"


def test_arena_only_job_resolves_every_checkpoint_before_runtime(monkeypatch):
    raw = _ladder()
    seen = []

    def fail_on_second(selector, *, resolver):
        seen.append(selector)
        if selector.endswith("/M204"):
            raise ValueError("missing registered checkpoint")
        return _node("lineage", "M206", 206, "e")

    monkeypatch.setattr(job, "resolve_checkpoint", fail_on_second)
    with pytest.raises(ValueError, match="missing registered checkpoint"):
        job.compile_job(raw, resolver=SimpleNamespace())
    assert seen[:2] == [
        raw["arenas"][0]["candidate"],
        raw["arenas"][0]["reference"],
    ]


@pytest.mark.parametrize(
    "arena_patch",
    [
        {"games": 193},
        {"games": 62},
        {"mcts_simulations": 0},
        {"candidate": "../../M206"},
        {"reference": "lineage/../../M204"},
        {"master_seed": -1},
        {"referee": "unknown"},
    ],
)
def test_bad_arena_job_parameters_fail_before_checkpoint_resolution(
    monkeypatch, arena_patch
):
    raw = _ladder()
    raw["arenas"][0].update(arena_patch)
    monkeypatch.setattr(
        job,
        "resolve_checkpoint",
        lambda *args, **kwargs: pytest.fail("resolved before parameter validation"),
    )
    with pytest.raises(ValueError):
        job.compile_job(raw, resolver=SimpleNamespace())


def test_duplicate_arena_ids_are_rejected():
    raw = _ladder()
    raw["arenas"][1]["id"] = raw["arenas"][0]["id"]
    with pytest.raises(ValueError, match="Duplicate Arena id"):
        job.parse_job(raw)


def test_training_still_requires_parent_when_no_arena_only_shape():
    raw = {
        "schema": job.SCHEMA,
        "run_id": "training-without-parent",
        "training": {"iterations": 1},
    }
    with pytest.raises(ValueError, match="parent"):
        job.parse_job(raw)


def test_cross_lineage_arena_keeps_checkpoint_references_not_copies(monkeypatch):
    raw = {
        "schema": job.SCHEMA,
        "run_id": "cross-lineage-eval",
        "arenas": [
            {
                "id": "candidate-vs-reference",
                "candidate": "candidate-line/M214",
                "reference": "reference-line/M208",
                "games": 192,
                "mcts_simulations": 64,
                "master_seed": 12345,
            }
        ],
    }
    nodes = {
        "candidate-line/M214": _node("candidate-line", "M214", 214, "f"),
        "reference-line/M208": _node("reference-line", "M208", 208, "1"),
    }
    monkeypatch.setattr(
        job,
        "resolve_checkpoint",
        lambda selector, *, resolver: nodes[selector],
    )

    step = job.compile_job(raw, resolver=SimpleNamespace())["workflow"]["steps"][0]
    config = step["config"]
    assert config["candidate_checkpoint"]["lineage_id"] == "candidate-line"
    assert config["reference_checkpoint"]["lineage_id"] == "reference-line"
    assert config["master_seed"] == 12345
    assert "output_dir" not in config


def test_new_standalone_arenas_default_to_golden2_and_reject_legacy_golden(monkeypatch):
    from gocube_golden.orchestrator_v2.production_entrypoint import _torus_profile_with_search
    from tools.arena_profiles import get_profile

    raw = _ladder()
    raw["arenas"][0]["referee"] = "daoqi"
    raw["arenas"][2]["referee"] = "golden"
    with pytest.raises(ValueError, match="GOLDEN"):
        job.parse_job(raw)
    del raw["arenas"][2]["referee"]
    normalized = job.parse_job(raw)
    assert job.parse_job(normalized) == normalized
    monkeypatch.setattr(job, "resolve_checkpoint",
                        lambda selector, **_: _node("lineage", selector.split("/")[1], 206, "a"))
    monkeypatch.setattr(job, "resolve_execution_commit", lambda *_: "a" * 40)
    with pytest.raises(ValueError, match="override_reason"):
        job.compile_job(raw, resolver=SimpleNamespace())
    raw["override_reason"] = "Compare scoring with the Daoqi oracle"
    raw["allow_legacy_mcts"] = True
    first, second, third = job.compile_job(raw, resolver=SimpleNamespace())["workflow"]["steps"]
    assert first["config"]["execution_code_commit"] == "a" * 40
    profile = _torus_profile_with_search(first["config"]["profile"], {})
    assert get_profile(profile).referee == "daoqi"
    assert get_profile(profile).komi == 1.5
    assert get_profile(second["config"]["profile"]).referee == "golden-2"
    assert second["config"]["execution_code_commit"] == "a" * 40
    assert get_profile(third["config"]["profile"]).referee == "golden-2"


def test_small_arena_is_explicit_and_cannot_train(monkeypatch):
    raw = _ladder()
    raw['arenas'] = [{**raw['arenas'][0], 'games': 16, 'small_diagnostic': True}]
    nodes = {
        raw['arenas'][0]['candidate']: _node('torus9-m203-learner-recovery-20260929-v3', 'M206', 206, 'a'),
        raw['arenas'][0]['reference']: _node('torus9-m203-learner-recovery-20260929-v3', 'M204', 204, 'b'),
    }
    monkeypatch.setattr(job, 'resolve_checkpoint', lambda selector, *, resolver: nodes[selector])
    plan = job.compile_job(raw, resolver=SimpleNamespace())
    config = plan['workflow']['steps'][0]['config']['arena_config']
    assert config['games'] == 16 and config['workers'] == 16
    assert config['device'] == 'cuda' and config['strict_production'] is False
    assert job.parse_job(job.parse_job(raw)) == job.parse_job(raw)
    raw['training'] = {'iterations': 1}
    raw['parent'] = raw['arenas'][0]['candidate']
    with pytest.raises(ValueError, match='Arena-only'):
        job.parse_job(raw)
    del raw['training'], raw['parent'], raw['arenas'][0]['small_diagnostic']
    with pytest.raises(ValueError, match='minimum'):
        job.parse_job(raw)


def test_rule_utility_control_is_explicit_and_round_trips():
    raw = _ladder()
    item = raw["arenas"][0]
    item["utility"] = "wdl"
    with pytest.raises(ValueError, match="utility"):
        job.parse_job(raw)
    item["referee"] = "mixed"
    normalized = job.parse_job(raw)
    assert job.parse_job(normalized) == normalized
    step = job._arena_step(normalized, normalized["arenas"][0],
                           _node("one", "M1", 1, "a"), _node("two", "M2", 2, "b"),
                           None, execution_commit="c" * 40)
    assert step["config"]["profile"].endswith("|referee=mixed|utility=wdl")


def test_policy_blocks_legacy_referee_even_with_a_reason_and_rejects_search_drift(monkeypatch):
    from gocube_golden import arena_contract
    from gocube_golden.orchestrator_v2.game_policy import validate_online_game

    raw = _ladder()
    raw["override_reason"] = "Regression comparison"
    raw["arenas"][0]["referee"] = "golden"
    with pytest.raises(ValueError, match="GOLDEN"):
        job.compile_job(raw)
    with pytest.raises(ValueError, match="GOLDEN"):
        validate_online_game(SimpleNamespace(extensions={}, self_play={}))
    monkeypatch.setattr(arena_contract, "SEARCH_IMPLEMENTATION_ID", "unreviewed")
    with pytest.raises(ValueError, match="Unreviewed search"):
        job.compile_job(_ladder())


def test_winner_reference_requires_an_adjacent_selection():
    raw = _ladder()
    raw["arenas"][1]["reference"] = "previous_winner"
    with pytest.raises(ValueError, match="select_winner"):
        job.parse_job(raw)
