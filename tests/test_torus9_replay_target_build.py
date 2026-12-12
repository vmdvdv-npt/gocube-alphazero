from __future__ import annotations

from dataclasses import replace

import pytest

import gocube_golden as g
from gocube_golden import torus9_monolith as _core
from gocube_golden.result import result_from_terminal
from gocube_golden.torus9_contract import (
    TORUS9_ACTION_COUNT,
    TORUS9_CURRENT_PROFILE_ID,
    TORUS9_CURRENT_SELFPLAY_CONTRACT_ID,
    current_torus9_profile_fingerprint,
    current_torus9_selfplay_contract_fingerprint,
    load_torus9_current_profile,
)
from training_engine import TrainingEngine


def _one_hot_action(action: int | str) -> tuple[float, ...]:
    values = [0.0] * TORUS9_ACTION_COUNT
    index = TORUS9_ACTION_COUNT - 1 if action == g.PASS else int(action)
    values[index] = 1.0
    return tuple(values)


def _one_visit_action(action: int | str) -> tuple[int, ...]:
    values = [0] * TORUS9_ACTION_COUNT
    index = TORUS9_ACTION_COUNT - 1 if action == g.PASS else int(action)
    values[index] = 1
    return tuple(values)


def _four_ply_double_pass_record(*, komi: float = 0.5) -> g.Torus9SelfPlayGameRecord:
    profile = load_torus9_current_profile()
    profile_fp = current_torus9_profile_fingerprint(profile)
    contract_fp = current_torus9_selfplay_contract_fingerprint()
    model_hash = "test-model-hash"
    state = g.initial_state(topology=g.TORUS_9X9, komi=komi)
    start_state = _core.torus9_state_identity(state)
    actions: tuple[int | str, ...] = (0, 1, g.PASS, g.PASS)
    positions: list[g.Torus9SelfPlayPosition] = []
    for ply, action in enumerate(actions, 1):
        assert action in g.legal_actions(state)
        positions.append(
            g.Torus9SelfPlayPosition(
                ply=ply,
                state=_core.torus9_state_identity(state),
                side_to_move=state.side_to_move.name,
                root_visits=_one_visit_action(action),
                pi=_one_hot_action(action),
                selected_action=action,
                search_seed=1000 + ply,
                model_hash=model_hash,
            )
        )
        state = g.apply_action(state, action).after
    assert state.is_terminal
    return g.Torus9SelfPlayGameRecord(
        run_id="replay-target-build-test",
        game_id="game-0000",
        profile_id=TORUS9_CURRENT_PROFILE_ID,
        profile_fingerprint=profile_fp,
        selfplay_contract_id=TORUS9_CURRENT_SELFPLAY_CONTRACT_ID,
        selfplay_contract_fingerprint=contract_fp,
        model_checkpoint_label="M0",
        model_hash=model_hash,
        checkpoint_artifact_hash="test-checkpoint-hash",
        git_commit="test-commit",
        git_tree="test-tree",
        git_worktree_clean=True,
        master_seed=20260916,
        game_seed=2026091601,
        start_state=start_state,
        positions=tuple(positions),
        final_action_trace=actions,
        formal_result=result_from_terminal(state).winner.value,
        technical_termination=None,
        nn_evaluations=4,
    )


@pytest.mark.parametrize("change_selection", [False, True])
def test_torus9_rejects_substituted_opening_before_building_targets(change_selection) -> None:
    from gocube_golden.torus9_adaptation import game_targets

    game = _four_ply_double_pass_record(komi=1.5)
    assert game_targets(game)["ownership"][0, :3].tolist() == [0, 1, 2]
    first, *rest = game.positions
    if change_selection:
        first = replace(first, selected_action=2, pi=_one_hot_action(2), root_visits=_one_visit_action(2))
    bad = replace(game, positions=(first, *rest), final_action_trace=(2, *game.final_action_trace[1:]))
    with pytest.raises(ValueError, match="trace"):
        bad.validate()
    with pytest.raises(ValueError, match="trace"):
        game_targets(bad)
    with pytest.raises(ValueError, match="trace"):
        _core.torus9_build_replay_samples(bad)


def test_torus9_adaptation_still_rejects_legacy_komi() -> None:
    from gocube_golden.torus9_adaptation import game_targets

    with pytest.raises(ValueError, match="komi"):
        game_targets(_four_ply_double_pass_record())


def test_torus9_checks_ply_and_full_history_even_for_cheap_positions() -> None:
    game = _four_ply_double_pass_record()
    first, second, *rest = game.positions
    cheap = replace(second, search_mode="cheap", search_simulations=1, training_eligible=False)
    for bad in (replace(cheap, ply=3), replace(cheap, state={"trace_prefix": 1}),
                replace(cheap, state={**cheap.state, "superko_history": []})):
        with pytest.raises(ValueError, match="trace"):
            replace(game, positions=(first, bad, *rest)).validate()


def test_adapter_fused_auxiliary_build_is_exactly_legacy_equivalent() -> None:
    record = _four_ply_double_pass_record()
    expected = _core.torus9_build_ownership_score_replay_samples(record)
    adapter = g.Torus9TrainingAdapter(profile=load_torus9_current_profile())
    actual = tuple(adapter.build_samples((record,)))
    assert actual == expected


def test_adapter_fused_auxiliary_build_removes_repeated_terminal_scoring(monkeypatch) -> None:
    record = _four_ply_double_pass_record()
    counts = {"apply_action": 0, "score_terminal": 0}
    original_apply_action = _core.apply_action
    original_score_terminal = _core.score_terminal

    def counted_apply_action(*args, **kwargs):
        counts["apply_action"] += 1
        return original_apply_action(*args, **kwargs)

    def counted_score_terminal(*args, **kwargs):
        counts["score_terminal"] += 1
        return original_score_terminal(*args, **kwargs)

    monkeypatch.setattr(_core, "apply_action", counted_apply_action)
    monkeypatch.setattr(_core, "score_terminal", counted_score_terminal)

    adapter = g.Torus9TrainingAdapter(profile=load_torus9_current_profile())
    rows = tuple(adapter.build_samples((record,)))

    assert len(rows) == 4
    # One trace replay remains in the proven base row builder and one computes
    # the shared terminal state for both auxiliaries. The legacy composed path
    # replayed the same four actions three times.
    assert counts["apply_action"] == 8
    # Ownership and score are computed once per side, not once per replay row.
    # For four rows the legacy composed builder performs eight terminal scores.
    assert counts["score_terminal"] == 4


def test_construction_only_api_preserves_public_validated_contract(monkeypatch) -> None:
    record = _four_ply_double_pass_record()
    adapter = g.Torus9TrainingAdapter(profile=load_torus9_current_profile())
    calls = {"count": 0}
    original = adapter.validate_sample

    def counted(sample):
        calls["count"] += 1
        return original(sample)

    monkeypatch.setattr(adapter, "validate_sample", counted)
    constructed = tuple(adapter.build_samples_for_replay((record,)))
    assert calls["count"] == 0

    validated = tuple(adapter.build_samples((record,)))
    assert calls["count"] == len(validated) == 4
    assert constructed == validated


def test_construction_only_api_validates_and_excludes_technical_records() -> None:
    record = _four_ply_double_pass_record()
    technical = replace(record, formal_result=None, technical_termination="WORKER_FAILURE")
    adapter = g.Torus9TrainingAdapter(profile=load_torus9_current_profile())

    assert adapter.build_samples_for_replay((technical,)) == ()


def test_construction_only_api_fails_closed_on_invalid_record() -> None:
    record = _four_ply_double_pass_record()
    malformed = replace(record, positions=record.positions[:-1])
    adapter = g.Torus9TrainingAdapter(profile=load_torus9_current_profile())

    with pytest.raises(ValueError, match="trace length drift"):
        adapter.build_samples_for_replay((malformed,))


def test_torus9_records_use_one_authoritative_semantic_validation_per_row(monkeypatch, tmp_path) -> None:
    record = _four_ply_double_pass_record()
    calls = {"count": 0}
    original = _core.validate_torus9_replay_sample

    def counted(sample, **kwargs):
        calls["count"] += 1
        return original(sample, **kwargs)

    monkeypatch.setattr(_core, "validate_torus9_replay_sample", counted)

    old_adapter = g.Torus9TrainingAdapter(profile=load_torus9_current_profile())
    old_rows = old_adapter.build_samples((record,))
    old_stamped = old_adapter.stamp_samples(old_rows, 1)
    old_replay = g.Torus9RollingReplay()
    old_adapter.update_replay(old_replay, 1, old_stamped)
    assert calls["count"] == len(old_stamped) * 2

    calls["count"] = 0
    new_adapter = g.Torus9TrainingAdapter(profile=load_torus9_current_profile())
    state = new_adapter.create_state(g.Torus9CurrentGraphNet(), run_id="call-count-test")

    def fake_train(state, rows, seed):
        trainer = state.adapter_state
        trainer.update_count = 1
        trainer.samples_consumed = len(rows)
        return {
            "optimizer_steps": 1,
            "samples_consumed": len(rows),
            "sampled_replay_row_ids": tuple(row["replay_row_id"] for row in rows),
        }

    monkeypatch.setattr(new_adapter, "train", fake_train)
    monkeypatch.setattr(new_adapter, "verify_checkpoint", lambda *args: None)
    result = TrainingEngine(new_adapter).run_iteration(
        state=state,
        generation=1,
        output_dir=tmp_path / "new",
        run_id="call-count-test",
        training_seed=1,
        records=(record,),
        device="cpu",
    )

    assert result.fresh_positions == len(record.positions)
    assert calls["count"] == result.fresh_positions


def test_validation_cache_is_bound_to_replay_row_content() -> None:
    record = _four_ply_double_pass_record()
    adapter = g.Torus9TrainingAdapter(profile=load_torus9_current_profile())
    rows = adapter.build_samples((record,))
    stamped = adapter.stamp_samples(rows, 1)
    replay = g.Torus9RollingReplay()
    adapter.update_replay(replay, 1, stamped)

    # The cache contains this deterministic row ID, but changing semantic
    # content must invalidate the cache hit and force full validation.
    replay.rows[0]["pi"] = [0.0] * TORUS9_ACTION_COUNT
    with pytest.raises(ValueError, match="policy target"):
        adapter.validate_replay(adapter.replay_rows(replay))


def test_update_replay_rejects_noncanonical_id_before_mutation() -> None:
    record = _four_ply_double_pass_record()
    adapter = g.Torus9TrainingAdapter(profile=load_torus9_current_profile())
    rows = adapter.build_samples((record,))
    stamped = [dict(row) for row in adapter.stamp_samples(rows, 1)]
    stamped[0]["replay_row_id"] = "non-canonical-but-non-empty"
    replay = g.Torus9RollingReplay()

    with pytest.raises(ValueError, match="row ID is not deterministic"):
        adapter.update_replay(replay, 1, stamped)

    assert replay.rows == ()
    assert replay.last_generation == 0
    assert adapter._validated_sample_fingerprints == {}


def test_update_replay_rejects_generation_mismatch_before_mutation() -> None:
    record = _four_ply_double_pass_record()
    adapter = g.Torus9TrainingAdapter(profile=load_torus9_current_profile())
    rows = adapter.build_samples((record,))
    stamped = [dict(row) for row in adapter.stamp_samples(rows, 1)]
    stamped[0]["source_generation"] = 2
    replay = g.Torus9RollingReplay()

    with pytest.raises(ValueError, match="source generation"):
        adapter.update_replay(replay, 1, stamped)

    assert replay.rows == ()
    assert replay.last_generation == 0
    assert adapter._validated_sample_fingerprints == {}


def test_failed_batch_does_not_populate_validation_cache_or_mutate_replay() -> None:
    record = _four_ply_double_pass_record()
    adapter = g.Torus9TrainingAdapter(profile=load_torus9_current_profile())
    rows = adapter.build_samples((record,))
    stamped = [dict(row) for row in adapter.stamp_samples(rows, 1)]
    stamped[-1]["pi"] = [0.0] * TORUS9_ACTION_COUNT
    replay = g.Torus9RollingReplay()

    with pytest.raises(ValueError, match="policy target"):
        adapter.update_replay(replay, 1, stamped)

    assert replay.rows == ()
    assert replay.last_generation == 0
    assert adapter._validated_sample_fingerprints == {}
