"""Differential tests against the unmodified Daoqi Board and BoardHistory."""

import random

import pytest

from gocube_golden.rules import IllegalMoveError, IllegalMoveReason, apply_action, legal_actions, probe_action
from gocube_golden.scoring import Ownership, score_terminal
from gocube_golden.state import BLACK, PASS, WHITE, initial_state, research_state_from_stones
from gocube_golden.topology import TORUS_9X9
from katago_reference_runner import KatagoOracleProcess
from tools.daoqi.positions import (
    KOMI, SEAM_CAPTURE, SIZE, SUICIDE, TRIPLE_KO_CAPTURES, point, scoring_stones, triple_ko_history,
)

pytestmark = pytest.mark.katago_reference
BOARD_POINTS = SIZE * SIZE
OWNERS = {Ownership.BLACK: 1, Ownership.WHITE: 2, Ownership.NEUTRAL: 0}


@pytest.fixture
def oracle():
    with KatagoOracleProcess(x_size=SIZE, y_size=SIZE, komi=KOMI, daoqi=True) as process:
        yield process


def local_action(move):
    return PASS if move == "pass" else point(move)


def reference_action(action):
    return "pass" if action == PASS else list(TORUS_9X9.point_to_coordinate(action))


def compare(reference, local, prefix):
    context = f"after {prefix!r}"
    assert reference["board"] == list(local.stones), context
    assert reference["next_player"] == ("B" if local.side_to_move == BLACK else "W"), context
    assert reference["is_game_finished"] == local.is_terminal, context
    assert not reference["is_no_result"], context
    assert reference["consecutive_passes"] == local.consecutive_passes, context
    actions = set(legal_actions(local))
    assert reference["legal_mask"] == [int(move in actions) for move in (*range(BOARD_POINTS), PASS)], context
    assert reference["move_count"] == len(prefix), context


def replay(oracle, moves):
    local = initial_state(topology=TORUS_9X9, komi=KOMI)
    reference = oracle.request({"op": "snapshot"})
    compare(reference, local, [])
    for turn, move in enumerate(moves, 1):
        action = local_action(move)
        reference = oracle.play(reference_action(action))
        assert reference["ok"], (moves[:turn], reference)
        local = apply_action(local, action).after
        compare(reference, local, moves[:turn])
    return local, reference


@pytest.mark.parametrize("moves", (SEAM_CAPTURE, SUICIDE))
def test_wrap_capture_suicide_double_pass_and_sparse_area(oracle, moves):
    local, reference = replay(oracle, moves + ("pass", "pass"))
    if moves == SEAM_CAPTURE:
        assert local.stones[point("A1")] == 0
        assert reference["captures"] == {"black": 0, "white": 1}
    score = score_terminal(local)
    assert reference["formal_area"] == [OWNERS[owner] for owner in score.ownership]
    assert reference["final_score"] == -score.margin_black


def test_suicide_rejected_at_corner(oracle):
    local, reference = replay(oracle, SUICIDE)
    action = point("A9")
    with pytest.raises(IllegalMoveError) as error:
        probe_action(local, action)
    assert error.value.reason == IllegalMoveReason.SUICIDE
    assert not reference["legal_mask"][action]
    assert not oracle.play(reference_action(action))["ok"]


def test_full_history_positional_superko(oracle):
    local, reference = replay(oracle, triple_ko_history() + TRIPLE_KO_CAPTURES[:-1])
    recapture = point(TRIPLE_KO_CAPTURES[-1])
    with pytest.raises(IllegalMoveError) as error:
        probe_action(local, recapture)
    assert error.value.reason == IllegalMoveReason.SUPERKO
    assert reference["simple_ko"] != reference_action(recapture)
    assert not oracle.play(reference_action(recapture))["ok"]

    # Same stones and side with a fresh history allow the sixth capture.
    setup = {"black": [], "white": [], "next_player": "W"}
    for action, stone in enumerate(local.stones):
        if stone:
            setup["black" if stone == BLACK else "white"].append(reference_action(action))
    fresh = oracle.setup(setup)
    assert fresh["board"] == list(local.stones)
    assert fresh["legal_mask"][recapture]
    assert oracle.play(reference_action(recapture))["ok"]


@pytest.mark.parametrize("seed", range(8))
def test_seeded_full_games_match_all_legal_moves_and_end(oracle, seed):
    rng = random.Random(seed)
    local = initial_state(topology=TORUS_9X9, komi=KOMI)
    reference = oracle.request({"op": "snapshot"})
    prefix = []
    while not local.is_terminal:
        compare(reference, local, prefix)
        actions = [i for i, allowed in enumerate(reference["legal_mask"][:-1]) if allowed]
        # Always finish with a pair of passes, including any preceding passes.
        action = rng.choice(actions) if actions and len(prefix) < 125 and rng.random() > 0.025 else PASS
        move = reference_action(action)
        prefix.append(move)
        reference = oracle.play(move)
        local = apply_action(local, action).after
    compare(reference, local, prefix)


def test_pass_alive_does_not_auto_end_but_daoqi_scores_dead_stone_differently(oracle):
    # Adapt the bridge's pass-alive torus fixture. A9 and B9 form one vital
    # region across the corner of Black's chain; E5 is the other. The White
    # stone at B9 still has A9 as a liberty when both players pass.
    black_vertices, white_vertex = scoring_stones()
    black = {point(move) for move in black_vertices}
    white = point(white_vertex)
    reference = oracle.setup({"black": [reference_action(i) for i in black],
                              "white": [reference_action(white)]})
    stones = [BLACK if i in black else WHITE if i == white else 0 for i in range(BOARD_POINTS)]
    local = research_state_from_stones(stones, topology=TORUS_9X9, komi=KOMI)
    assert reference["all_points_pass_alive"]
    compare(reference, local, [])
    for prefix in (["pass"], ["pass", "pass"]):
        reference = oracle.play("pass")
        local = apply_action(local, PASS).after
        compare(reference, local, prefix)
    score = score_terminal(local)
    assert score.ownership[point("A9")] == Ownership.NEUTRAL
    assert score.ownership[white] == Ownership.WHITE
    assert reference["formal_area"][point("A9")] == reference["formal_area"][white] == 1
    assert reference["final_score"] == -79.5
    assert score.margin_black == 76.5


def test_golden2_against_native_daoqi_on_all_sizes():
    """Golden-2 must agree even if a mismatch would preserve the final margin."""
    from dataclasses import replace
    from gocube_golden import golden2
    from gocube_golden.golden2_verify import SIZES, build_reference, compare_reference, invasion, synthetic_trace
    from test_golden2 import large_atari, play, seki

    with build_reference() as binary:
        for size in SIZES:
            cases = [[PASS, PASS], invasion(size), invasion(size, capture=True),
                     [PASS] + invasion(size)]
            if size == 9:
                cases += [large_atari(width=3) + [PASS, PASS], [PASS] + large_atari(width=3) + [PASS, PASS],
                          seki(), large_atari() + [PASS, PASS], large_atari() + [30, PASS, PASS],
                          [local_action(m) for m in SEAM_CAPTURE] + [PASS, PASS],
                          [local_action(m) for m in triple_ko_history() + TRIPLE_KO_CAPTURES[:-1]] + [PASS, PASS]]
            cases += [synthetic_trace(size, seed) for seed in range(12)]
            for moves in cases:
                state = play(moves, size)
                score = golden2.score_terminal(state)
                compare_reference(binary, state, moves, score)

        moves = [0, 1, PASS, PASS]
        state = play(moves)
        score = golden2.score_terminal(state)
        with pytest.raises(ValueError, match="ownership"):
            compare_reference(binary, state, moves,
                              replace(score, ownership=(2, 1, *score.ownership[2:])))
        with pytest.raises(ValueError, match="board"):
            compare_reference(binary, state, [2, 1, PASS, PASS], score)
        with pytest.raises(ValueError, match="Score mismatch"):
            compare_reference(binary, state, moves, replace(score, winner="BLACK"))
        with pytest.raises(ValueError, match="illegal move"):
            compare_reference(binary, state, [0, 0, PASS, PASS], score)
