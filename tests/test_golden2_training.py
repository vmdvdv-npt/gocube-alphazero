"""Synthetic throw-in changes the winner under Golden-2."""
from dataclasses import replace

import pytest

from gocube_golden import golden2, torus9_monolith as core
from gocube_golden.board_spec import TORUS9
from gocube_golden.golden2_verify import invasion
from gocube_golden.state import PASS, initial_state
from gocube_golden.torus9_adaptation import game_targets, validate_game
from tools.arena_profiles.torus9 import _WorkerGame, _finish_game


def test_throw_in_replay_and_paired_start_agree():
    referee = golden2.referee_contract(1.5)
    contract = TORUS9.target_fingerprint(referee)
    trace = invasion(9)
    initial = state = initial_state(topology=TORUS9.graph, komi=1.5)
    positions = []
    for ply, action in enumerate(trace, 1):
        visits = tuple(int(i == (81 if action == PASS else action)) for i in range(82))
        positions.append(core.Torus9SelfPlayPosition(
            ply, core.torus9_state_identity(state), state.side_to_move.name, visits,
            tuple(map(float, visits)), action, ply, "actor"))
        state = core.apply_action(state, action).after
    assert core.result_from_terminal(state).winner.value == "WHITE"
    area = (1,) * 42 + (2,) * 39
    record = core.Torus9SelfPlayGameRecord(
        "test", "game", core.profile_id_for(TORUS9), contract, core.search_id_for(TORUS9),
        "search", "weights", "actor", "checkpoint", "commit", "tree", True, 1, 1,
        core.torus9_state_identity(initial), tuple(positions), tuple(trace), "BLACK", None,
        referee=referee, formal_area=area)
    row = game_targets(record)
    validate_game(row, contract=contract)
    assert row["z"][:2].tolist() == [[1., 0., 0.], [0., 0., 1.]]
    assert row["score"][:2].tolist() == pytest.approx([1.5 / 81.5, -1.5 / 81.5])
    assert row["ownership"][:2, 12].tolist() == [0, 1]
    with pytest.raises(ValueError, match="contract"):
        validate_game(row)
    with pytest.raises(ValueError, match="trace"):
        game_targets(replace(record, formal_result="WHITE"))
    with pytest.raises(ValueError, match="trace"):
        game_targets(replace(record, formal_area=area[::-1]))
    cheap = replace(positions[2], state=positions[0].state, search_mode="cheap",
                    search_simulations=1, training_eligible=False)
    with pytest.raises(ValueError, match="trace"):
        game_targets(replace(record, positions=(*positions[:2], cheap, *positions[3:])))

    task = dict(run_id="test", comparison="comparison", pair_id="pair", game_id="game",
                start_id="start", worker_id=1, candidate_black=True, candidate_hash="a",
                reference_hash="b", state=positions[2].state, trace=trace[:2], referee=referee)
    game = _WorkerGame(task, state, [{"action": a} for a in trace[2:]], len(trace)-2, 0.)
    result = _finish_game(game, referee=golden2.ID)
    assert result["formal_result"] == "BLACK" and result["mapped_result"] == "A_WIN"
    assert result["margin_black"] == 1.5 and result["formal_area"] == list(area)

    # The same three-point area lead loses at 3.5. Rebuild the state identities
    # for this synthetic game, keeping the trace, visits and ownership identical.
    board = replace(TORUS9, komi=3.5)
    new_ref = golden2.referee_contract(board.komi)
    target = board.target_fingerprint(new_ref)
    switched = replace(
        record, start_state=core.torus9_state_identity(initial_state(topology=board.graph, komi=board.komi)),
        positions=tuple(replace(p, state={"trace_prefix": p.ply - 1}) for p in positions),
        profile_id=core.profile_id_for(board), selfplay_contract_id=core.search_id_for(board),
        profile_fingerprint=target, referee=new_ref, formal_result="WHITE")
    new_row = game_targets(switched, board=board)
    validate_game(new_row, board=board, contract=target)
    assert new_row["z"][:2].tolist() == [[0., 0., 1.], [1., 0., 0.]]
    assert new_row["score"][:2].tolist() == pytest.approx([-0.5 / 81.5, 0.5 / 81.5])
    with pytest.raises(ValueError, match="contract"):
        validate_game(new_row, board=TORUS9, contract=contract)
    task["trace"] = []
    with pytest.raises(ValueError, match="history"):
        _finish_game(game, referee=golden2.ID)
