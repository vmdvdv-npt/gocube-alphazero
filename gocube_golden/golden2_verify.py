"""Inspect a synthetic history or compare Golden-2 with an independent Daoqi build."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
from itertools import zip_longest
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory

from . import golden2
from .rules import IllegalMoveError, apply_action
from .scoring import Ownership, score_terminal as legacy_score
from .state import PASS, initial_state
from .topology import torus

DAOQI_COMMIT = "38e31dd05177a3fc6668c006eca74a4c9e983811"
SIZES = (9, 13, 16, 19)


@contextmanager
def build_reference():
    """Build outside the checkout, from the same unmodified commit as the Arena."""
    source = Path(__file__).resolve().parents[1] / "external/daoqi/KataGo"
    if not (source / ".git").exists():
        raise ValueError("Run tools/daoqi/install.sh --source-only before verification")

    def git(*args):
        return subprocess.check_output(["git", "-C", source, *args], text=True).strip()

    if git("rev-parse", "HEAD") != DAOQI_COMMIT or git("status", "--porcelain"):
        raise ValueError("Expected a clean Daoqi checkout at " + DAOQI_COMMIT)
    # Only BoardHistory and its dependencies are needed, without model or GPU.
    cpp = source / "cpp"
    core = ("global", "hash", "rand", "rand_helpers", "sha2", "md5", "datetime", "bsearch", "timer")
    with TemporaryDirectory(prefix="golden2-reference-") as tmp:
        binary = Path(tmp) / "daoqi"
        subprocess.run([
            "g++", "-std=c++17", "-O1", "-pthread", "-DNO_GIT_REVISION=1",
            "-I", cpp, "-I", cpp / "external", Path(__file__).with_name("golden2_daoqi.cpp"),
            *(cpp / "game" / (name + ".cpp") for name in ("board", "boardhistory", "rules")),
            *(cpp / "core" / (name + ".cpp") for name in core), "-o", binary,
        ], check=True, timeout=180)
        yield binary


def compare_reference(binary, state, actions, score):
    """The C++ side sees only the moves, size and komi. Always compare every point."""
    size = state.topology.width
    moves = " ".join("-1" if p == PASS else str(p) for p in actions)
    reply = subprocess.run([binary], input=f"{size} {state.komi} {len(actions)} {moves}\n",
                           text=True, capture_output=True, timeout=10)
    if reply.returncode != 0:
        raise ValueError("Daoqi rejected the history: " + reply.stderr.strip())
    margin, winner, board, area, alive = reply.stdout.split()
    for label, actual, foreign in (("board", state.board_key, board), ("ownership", score.ownership, area)):
        if len(foreign) != size * size or len(actual) != size * size:
            raise ValueError(f"Wrong {label} size")
        for p, (value, digit) in enumerate(zip(actual, foreign)):
            if value != int(digit):
                raise ValueError(f"{label}[{p}]: Golden-2={value}, Daoqi={digit}")
    if len(alive) != size * size:
        raise ValueError("Wrong pass-alive plane size")
    living = {p for group in score.pass_alive for p in group.stones}
    expected = {p for p, c in enumerate(board) if c != '0' and c == alive[p]}
    if living != expected:
        raise ValueError(f"Pass-alive stones differ at {sorted(living ^ expected)}")
    expected_dead = tuple(p for p, c in enumerate(board) if c != '0' and c != area[p])
    if score.dead_stones != expected_dead:
        raise ValueError(f"Dead stones differ: Golden-2={score.dead_stones}, Daoqi={expected_dead}")
    if (score.komi != state.komi or (score.black_area, score.white_area) != (area.count("1"), area.count("2"))
            or score.margin_black != -float(margin)
            or score.winner != {"1": "BLACK", "2": "WHITE", "0": "DRAW"}[winner]):
        raise ValueError(f"Score mismatch: Golden-2 {score.winner} {score.margin_black}, "
                         f"Daoqi winner {winner}, W-B {margin}")


def invasion(size, *, throw_in=True, capture=False):
    # Two living bands. Black leads by the smallest possible positive
    # integer area difference above komi 1.5 (2 on even, 3 on odd tori).
    split = (size * size + 3) // 2
    holes = {size + 2, size + 3, 2*size + 5, 3*size + 1,
             (size-3)*size + 2, (size-2)*size + 6, (size-2)*size + 4}
    black = [p for p in range(split) if p not in holes]
    white = [p for p in range(split, size*size) if p not in holes]
    moves = [p for pair in zip_longest(black, white, fillvalue=PASS) for p in pair][:-1]
    if throw_in:
        moves.append(size + 3)
    if capture:
        moves.append(size + 2)
    return moves + [PASS, PASS]


def synthetic_trace(size, seed):
    """Vary density through late captures, retaining an exactly reproducible trace."""
    rng = random.Random(seed)
    state = initial_state(topology=torus(size, size), komi=1.5)
    actions = []
    for _ in range(rng.randint(size, 2 * size * size)):
        candidates = [p for p, stone in enumerate(state.stones) if not stone]
        rng.shuffle(candidates)
        for p in candidates:
            try:
                state = apply_action(state, p).after
            except IllegalMoveError:
                continue
            actions.append(p)
            break
        else:
            break
    return actions + [PASS, PASS]


def inspect(size, komi, actions, binary=None):
    if type(size) is not int or size not in SIZES or not isinstance(actions, list):
        raise ValueError("Expected a supported size and a JSON array of moves")
    state = golden2.replay(actions, topology=torus(size, size), komi=komi)
    score = golden2.score_terminal(state)
    if binary is not None:
        compare_reference(binary, state, actions, score)
    old = legacy_score(state)
    colors = {Ownership.NEUTRAL: 0, Ownership.BLACK: 1, Ownership.WHITE: 2}
    changed = [p for p, owner in enumerate(old.ownership) if colors[owner] != score.ownership[p]]
    return {"referee": golden2.ID, "size": size, "board": state.board_key,
            "legacy_margin_black": old.margin_black, "ownership_changes": changed,
            "verified_against": DAOQI_COMMIT if binary else None, **asdict(score)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--trace", type=argparse.FileType("r"), help="JSON {size, komi, actions}, or - for stdin")
    mode.add_argument("--example", type=int, choices=SIZES, help="show a throw-in that flips the old result")
    mode.add_argument("--suite", type=int, help="compare N synthetic games per board size with Daoqi")
    parser.add_argument("--verify", action="store_true", help="also check a single trace against Daoqi")
    args = parser.parse_args(argv)
    try:
        if args.suite is not None:
            if args.suite <= 0:
                raise ValueError("--suite must be positive")
            with build_reference() as binary:
                for size in SIZES:
                    for seed in range(args.suite):
                        actions = synthetic_trace(size, seed)
                        try:
                            inspect(size, 1.5, actions, binary)
                        except (ValueError, subprocess.SubprocessError):
                            print(json.dumps({"size": size, "komi": 1.5, "actions": actions}), file=sys.stderr)
                            raise
                    print(json.dumps({"size": size, "matched": args.suite, "verified_against": DAOQI_COMMIT}))
        else:
            if args.example:
                payload = {"size": args.example, "komi": 1.5, "actions": invasion(args.example)}
            else:
                with args.trace:
                    payload = json.load(args.trace)
                if not isinstance(payload, dict) or set(payload) != {"size", "komi", "actions"}:
                    raise ValueError("Trace must contain exactly size, komi and actions")
            if args.verify:
                with build_reference() as binary:
                    result = inspect(**payload, binary=binary)
            else:
                result = inspect(**payload)
            print(json.dumps(result))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
