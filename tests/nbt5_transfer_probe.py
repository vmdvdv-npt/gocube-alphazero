"""Opt-in, synthetic policy-only experiment. Run with PYTHONPATH=. python tests/nbt5_transfer_probe.py."""
from itertools import combinations, product
import random

import torch

from gocube_golden.board_spec import BoardSpec
from gocube_golden.model_factory import inference_board_model, new_model
from gocube_golden.rules import apply_action
from gocube_golden.state import BLACK, WHITE, research_state_from_stones
from gocube_golden.torus9_m137_5ch import KATAGO_NBT_ARCHITECTURE_ID, build_five_channel_observation

DIRECTIONS = ((0, 1), (0, -1), (1, 0), (-1, 0))
PAIRS = tuple(combinations(DIRECTIONS, 2))
OFFSETS = tuple((r, c) for r, c in product(range(-4, 5), repeat=2) if max(abs(r), abs(c)) == 4)
HELD_OUT = tuple(offset for offset in OFFSETS if min(map(abs, offset)) == 4)
TRAIN = tuple(offset for offset in OFFSETS if offset not in HELD_OUT)


def puzzles(n, cases, wrap=False):
    """One enemy in atari and one decoy with two liberties. Match offsets across sizes."""
    board = BoardSpec(n, n, 1.5)
    rows, labels = [], []
    for own, (dr, dc), (dy, dx), pair in cases:
        enemy = WHITE if own == BLACK else BLACK
        r = (0 if dr < 0 else n - 1) if wrap and dr else n // 2
        c = (0 if dc < 0 else n - 1) if wrap and dc else n // 2

        def point(y, x):
            return ((r + y) % n) * n + (c + x) % n

        center, goal = point(0, 0), point(dr, dc)
        stones = [0] * (n * n)
        stones[center] = stones[point(dy, dx)] = enemy
        for j in board.graph.neighbors(center):
            if j != goal:
                stones[j] = own
        for y, x in pair:
            stones[point(dy + y, dx + x)] = own
        state = research_state_from_stones(stones, side_to_move=own, topology=board.graph, komi=1.5)
        assert not apply_action(state, goal).after.stones[center]
        rows.append(build_five_channel_observation(state, board))
        labels.append(goal)
    return torch.stack(rows), torch.tensor(labels)


@torch.no_grad()
def evaluate(model, panels):
    result = {}
    for (n, wrap), (obs, labels) in panels.items():
        actor = inference_board_model(model, BoardSpec(n, n, 1.5))
        logits = torch.cat([actor(x)[0] for x in obs.split(8)])
        logits[:, :-1].masked_fill_(obs[:, 4] == 0, -torch.inf)
        result[n, wrap] = int((logits.argmax(1) == labels).sum())
    return result


if __name__ == '__main__':
    torch.set_num_threads(1)
    rng = random.Random(2026)
    held = [(color, direction, *case) for color in (BLACK, WHITE) for direction in DIRECTIONS
            for case in rng.sample(list(product(HELD_OUT, PAIRS)), 4)]
    panels = {(n, w): puzzles(n, held, w) for n in (9, 13, 16, 19) for w in (False, True)}
    train = list(product((BLACK, WHITE), DIRECTIONS, TRAIN, PAIRS))
    print('Correct top-1 captures out of', len(held), list(panels), flush=True)
    for seed in (17, 29, 41):
        torch.manual_seed(seed)
        initial = new_model(hidden=192, blocks=5, architecture_id=KATAGO_NBT_ARCHITECTURE_ID)
        print(seed, 'before', list(evaluate(initial, panels).values()), flush=True)
        for source in (9, 13):
            model = new_model(hidden=192, blocks=5, board=BoardSpec(source, source, 1.5),
                              architecture_id=KATAGO_NBT_ARCHITECTURE_ID)
            model.load_state_dict(initial.state_dict())
            opt = torch.optim.Adam(model.parameters(), lr=0.0003)
            rng = random.Random(seed)
            for _ in range(64):
                x, y = puzzles(source, rng.sample(train, 8))
                opt.zero_grad()
                torch.nn.functional.cross_entropy(model(x)[0], y).backward()
                opt.step()
            # Return the learned tensors to the canonical 9x9 view for evaluation.
            canonical = new_model(hidden=192, blocks=5, architecture_id=KATAGO_NBT_ARCHITECTURE_ID)
            canonical.load_state_dict(model.state_dict())
            print(seed, source, list(evaluate(canonical, panels).values()), flush=True)
