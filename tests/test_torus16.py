"""Synthetic positions only. No checkpoint or CUDA dependency."""
import pytest
import torch

from gocube_golden.rules import (
    IllegalMoveError, IllegalMoveReason, apply_action, group_from_board,
    liberties_from_board, prepare_legal_actions,
)
from gocube_golden.search_adapter import GoldenSearchAdapter
from gocube_golden.state import PASS, initial_state
from gocube_golden.topology import TORUS_16X16
from gocube_golden.torus9_m137_5ch import ScratchGraphNet, Torus9M137FiveChannelGraphNet
from tools.arena_daoqi import analysis_query, selected_action
from tools.arena_profiles import get_profile
from tools.arena_profiles.torus16 import TransferredNet, starts


def play(*actions):
    state = initial_state(topology=TORUS_16X16, komi=1.5)
    for action in actions:
        state = apply_action(state, action).after
    return state


def test_seams_capture_suicide_mask_and_pass():
    assert set(TORUS_16X16.neighbors(0)) == {15, 1, 16, 240}
    assert all(len(set(n)) == 4 for n in TORUS_16X16.adjacency)
    state = play(0, 1, 15, 14, 90, 16, 92, 31, 94, 255, 96)
    assert liberties_from_board(state, group_from_board(state, 0)) == {240}
    assert set(apply_action(state, 240).captured) == {0, 15}
    state = play(15, 90, 16, 92, 1, 94, 240)
    with pytest.raises(IllegalMoveError) as exc:
        apply_action(state, 0)
    assert exc.value.reason == IllegalMoveReason.SUICIDE
    ctx = prepare_legal_actions(state)
    obs = get_profile("torus16")._build_five_channel_observation(state, ctx)
    assert obs.shape == (5, 256) and obs[:, 90].tolist() == [1, 0, -1, 0, 0]
    assert obs[4].bool().tolist() == list(ctx.action_mask[:-1])
    assert not ctx.action_mask[0] and ctx.action_mask[256]
    assert GoldenSearchAdapter().action_index(state, PASS) == 256
    assert play(PASS, PASS).is_terminal


def test_ko_and_history():
    state = play(16, 17, 1, 2, 33, 19, 100, 34, 18)
    with pytest.raises(IllegalMoveError) as exc:
        apply_action(state, 17)
    assert exc.value.reason == IllegalMoveReason.SUPERKO
    rows = list(starts(100, 8))
    assert rows == list(starts(100, 8))
    assert [len(row["trace"]) for row in rows] == list(range(2, 17, 2))
    for row in rows:
        assert get_profile("torus16").restore_start(row) == play(*row["trace"])


def test_coordinates_and_full_history():
    actions = [0, 255, PASS, 8]
    query = analysis_query("a", actions, 64, 16)
    assert query["moves"] == [("B", "A16"), ("W", "Q1"), ("B", "pass"), ("W", "J16")]
    for point in [*range(256), PASS]:
        move = analysis_query("a", [point], 64, 16)["moves"][0][1]
        reply = dict(id="a", turnNumber=4, isDuringSearch=False, rootInfo=dict(currentPlayer="B", visits=64),
                     moveInfos=[dict(order=0, move=move)])
        assert selected_action(reply, query) == (point, 64)


@pytest.mark.parametrize("scratch", [False, True])
@torch.no_grad()
def test_transfer_symmetries_and_source_inference(scratch):
    source = (ScratchGraphNet(hidden=128, blocks=16) if scratch else Torus9M137FiveChannelGraphNet()).eval()
    old = torch.randn(1, 5, 81)
    before = source(old)
    model = TransferredNet.transfer(source)
    assert dict(model.named_parameters()).keys() == dict(source.named_parameters()).keys()
    for key, value in source.named_parameters():
        assert torch.equal(value, model.get_parameter(key))
    x = torch.randn(1, 5, 256)
    policy, value, ownership, score = model.forward_auxiliary(x)
    assert [tuple(t.shape) for t in (policy, value, ownership, score)] == [(1,257),(1,3),(1,256,3),(1,)]
    grid = torch.arange(256).reshape(16, 16)
    for flip in (grid, grid.flip(0)):
        for k in range(4):
            perm = flip.rot90(k).roll((5, 9), (0, 1)).flatten()
            outputs = model.forward_auxiliary(x[:, :, perm])
            expected = (policy[:, perm.tolist() + [256]], value, ownership[:, perm], score)
            for actual, target in zip(outputs, expected):
                assert torch.isfinite(actual).all()
                torch.testing.assert_close(actual, target, atol=1e-5, rtol=1e-5)
    after = source(old)
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    assert before[0].argmax() == after[0].argmax()


def test_referee_scores_identical_full_game_and_board():
    from tools.arena_profiles import daoqi_referee as referee
    from gocube_golden.run_storage import topology_for_profile
    assert topology_for_profile("torus16") == "torus16"
    assert referee.referee_contract(1.5, 16)["rules_fingerprint"] != referee.referee_contract(1.5)["rules_fingerprint"]
    try:
        oracle = referee.installed_oracle()
    except referee.DaoqiRefereeError:
        pytest.skip("model-free Daoqi oracle is not installed")
    actions = [0, 1, 15, 14, 90, 16, 92, 31, 94, 255, 96, 240, PASS, PASS]
    result = referee.score_game(oracle, play(*actions), actions)
    assert len(result.ownership) == 256
    with pytest.raises(referee.DaoqiRefereeError):
        referee.score_game(oracle, play(*actions), [PASS, PASS])
