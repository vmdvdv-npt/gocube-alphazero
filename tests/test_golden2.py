"""Small area proofs independent of any external scorer."""
from itertools import zip_longest

import pytest

from gocube_golden import golden2
from gocube_golden.golden2_verify import SIZES, invasion
from gocube_golden.rules import IllegalMoveError, apply_action, legal_actions
from gocube_golden.scoring import score_terminal as legacy_score
from gocube_golden.search_adapter import GoldenSearchBoundaryError
from gocube_golden.state import BLACK, EMPTY, PASS, WHITE, initial_state, research_state_from_stones
from gocube_golden.topology import research_topology, torus


def seki():
    # Two bands with an eye each and two shared liberties across the seams.
    holes = {3, 53, 37, 42}
    black = [i for i in range(81) if i % 9 < 4 and i not in holes]
    white = [i for i in range(81) if i % 9 >= 4 and i not in holes]
    return [m for pair in zip_longest(black, white, fillvalue=PASS) for m in pair] + [PASS, PASS]


def large_atari(width=4):
    # Enclose D6. Vary the number of interior points while keeping a single liberty.
    whites = [y * 9 + x for y in range(2, 5) for x in range(2, 2 + width) if y * 9 + x != 30]
    blacks = [i for i in range(81) if i not in whites and i not in (0, 60, 30)]
    return ([a for i in blacks for a in (i, PASS)][:-1]
            + [a for i in whites for a in (i, PASS)][:-1])


def play(moves, size=9, komi=1.5):
    return golden2.replay(moves, topology=torus(size, size), komi=komi)


@pytest.mark.parametrize("size", SIZES)
def test_unanswerable_throw_in_does_not_flip_winner(size):
    trace = invasion(size)
    state = play(trace, size)
    before = state.state_key
    score = golden2.score_game(state, trace)
    split = (size * size + 3) // 2
    expected = (1,) * split + (2,) * (size * size - split)
    assert score.ownership == expected
    assert (score.black_area, score.white_area) == (split, size * size - split)
    assert score.dead_stones == (size + 3,)
    assert score.winner == "BLACK" and score.margin_black == (1.5 if size % 2 else 0.5)
    assert state.state_key == before and state.stones[size + 3] == WHITE
    assert legacy_score(state).margin_black == score.margin_black - 3
    assert score.rules_fingerprint != state.rules_fingerprint
    assert {group.color for group in score.pass_alive} == {BLACK, WHITE}
    assert all(len(g.vital_regions) >= 2 for g in score.pass_alive)
    for moves in (invasion(size, throw_in=False), invasion(size, capture=True)):
        clean = golden2.score_terminal(play(moves, size))
        assert clean.ownership == expected and not clean.dead_stones

    adapter = golden2.Golden2SearchAdapter()
    result = adapter.terminal_result(state)
    assert result.rules_fingerprint == score.rules_fingerprint
    assert result.margin_black == score.margin_black
    assert adapter.terminal_utility(state) == 1
    assert adapter.terminal_utility(play(invasion(size, capture=True), size)) == -1


@pytest.mark.parametrize("size", SIZES)
def test_rotate_translate_over_seam_and_swap_colors(size):
    trace = invasion(size)

    def perm(p):
        # Rotate and put the two-point eye across the vertical seam.
        return ((p % size - 3) % size) * size + (-(p // size)) % size

    moved = [perm(p) if p != PASS else PASS for p in trace]
    base = golden2.score_terminal(play(trace, size))
    for swap in (False, True):
        score = golden2.score_terminal(play(([PASS] if swap else []) + moved, size))
        assert score.dead_stones == (perm(size + 3),)
        assert all(score.ownership[perm(p)] == (3 - c if swap else c)
                   for p, c in enumerate(base.ownership))
        assert score.margin_black == (-base.margin_black - 3 if swap else base.margin_black)


def test_seki_does_not_award_shared_liberties_or_kill_unproven_chains():
    score = golden2.score_terminal(play(seki()))
    assert not score.pass_alive and not score.dead_stones
    assert score.ownership[3] == score.ownership[53] == EMPTY
    assert (score.ownership[37], score.ownership[42]) == (BLACK, WHITE)


def test_lost_shared_region_removes_a_second_chain():
    # 0 initially has two potential eyes. Point 1 is shared with chain 2
    # which has no second eye, so even chain 0 must fail in the next round.
    graph = research_topology([(1, 3), (0, 2), (1,), (0,)])
    state = research_state_from_stones([BLACK, EMPTY, BLACK, EMPTY], topology=graph, consecutive_passes=2)
    score = golden2.score_terminal(state)
    assert not score.pass_alive and score.ownership == (1, 1, 1, 1)


@pytest.mark.parametrize("swap", (False, True))
def test_dead_ring_does_not_keep_its_empty_center(swap):
    # Eight stones surround D6. Only that one point is interior. The proven
    # claim must override the dead chain's own empty territory in either order.
    moves = ([PASS] if swap else []) + large_atari(width=3) + [PASS, PASS]
    score = golden2.score_terminal(play(moves))
    assert len(score.dead_stones) == 8
    assert score.ownership == ((2,) if swap else (1,)) * 81


def test_large_atari_still_needs_playout():
    base = large_atari()
    state = initial_state(topology=torus(9, 9), komi=1.5)
    for move in base:
        state = apply_action(state, move).after
    assert legal_actions(apply_action(state, PASS).after) == (PASS,)
    assert len(apply_action(state, 30).captured) == 11
    unplayed = golden2.score_terminal(play(base + [PASS, PASS]))
    captured = golden2.score_terminal(play(base + [30, PASS, PASS]))
    assert unplayed.margin_black == 55.5 and not unplayed.dead_stones
    assert captured.margin_black == 79.5


def test_boundaries_identity_and_replay():
    initial = initial_state(topology=torus(9, 9), komi=1.5)
    with pytest.raises(GoldenSearchBoundaryError):
        golden2.Golden2SearchAdapter().terminal_result(initial)
    with pytest.raises(ValueError, match="DOUBLE_PASS"):
        golden2.score_terminal(apply_action(initial, PASS).after)
    with pytest.raises(ValueError, match="DOUBLE_PASS"):
        play([0, PASS])
    for moves in ([0, 0, PASS, PASS], [PASS, PASS, 0], [True, PASS, PASS]):
        with pytest.raises(IllegalMoveError):
            play(moves)
    with pytest.raises(ValueError, match="history"):
        golden2.score_game(play([0, 1, PASS, PASS]), [2, 1, PASS, PASS])
    with pytest.raises(ValueError, match="liberties"):
        golden2.score_terminal(research_state_from_stones([BLACK]*81, topology=initial.topology,
                                                           consecutive_passes=2))
    draw = play([PASS, PASS], komi=0)
    score = golden2.score_terminal(draw)
    assert score.winner == "DRAW" and score.ownership == (0,) * 81
    assert golden2.Golden2SearchAdapter().terminal_utility(draw) == 0
    white = golden2.score_terminal(play([PASS, PASS]))
    assert white.margin_black == -1.5 and white.winner == "WHITE"
    assert len({score.rules_fingerprint, white.rules_fingerprint,
                golden2.score_terminal(play([PASS, PASS], 13)).rules_fingerprint}) == 3


def test_search_backs_up_the_selected_referee():
    from gocube_golden import Evaluation, GoldenSearchAdapter, SearchSettings, SequentialPUCT

    class PassEvaluator:
        def evaluate(self, state):
            return Evaluation(policy=(0.,) * 81 + (1.,), wdl=(0., 1., 0.))

    state = initial_state(topology=torus(9, 9), komi=1.5)
    for move in invasion(9)[:-1]:
        state = apply_action(state, move).after
    assert state.side_to_move == WHITE
    for adapter, value in ((GoldenSearchAdapter(), 1), (golden2.Golden2SearchAdapter(), -1)):
        result = SequentialPUCT(SearchSettings(simulations=1), adapter=adapter).search(state, PassEvaluator())
        assert result.action == PASS and result.root_q[-1] == value


def test_example_and_bad_trace(tmp_path, capsys):
    import json
    from gocube_golden.golden2_verify import main

    main(["--example", "16"])
    report = json.loads(capsys.readouterr().out)
    assert report["verified_against"] is None
    assert (report["legacy_margin_black"], report["margin_black"]) == (-2.5, 0.5)
    assert report["dead_stones"] == [19] and report["ownership_changes"] == [18, 19]
    path = tmp_path / "moves.json"
    path.write_text(json.dumps({"size": 9, "komi": 1.5, "actions": [0, 0, PASS, PASS]}))
    with pytest.raises(SystemExit) as e:
        main(["--trace", str(path)])
    assert e.value.code == 2
