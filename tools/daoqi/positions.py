"""Synthetic Torus 9 histories shared by inference and rule diagnostics."""

from itertools import zip_longest

SIZE = 9
KOMI = 1.5
COLUMNS = "ABCDEFGHJ"
RULES = {
    "ko": "POSITIONAL", "scoring": "AREA", "tax": "NONE", "suicide": False,
    "hasButton": False, "whiteHandicapBonus": "0", "friendlyPassOk": False,
}

# Stage 1 surrounded white A1 through both wrap seams. Interleave real
# alternating moves so each engine retains the full history.
SEAM_CAPTURE = ("J1", "A1", "A9", "D5", "B1", "F4", "A2", "G6")
SUICIDE = ("J9", "D5", "A1", "E6", "A8", "G4", "B9")
MIDGAME = ("E5", "D4", "A1", "J9", "F6", "D6", "C5", "D5",
           "G3", "B7", "E4", "C4", "F5", "E6", "G6", "F4", "pass", "B1")

# Three disjoint one-stone kos. The first is the existing seam-ko bridge
# shape at (0,0)/(8,0). The sixth capture would repeat the initial board
# without being an immediate ko recapture.
TRIPLE_KO_CAPTURES = ("A9", "E7", "E3", "J9", "E6", "E2")


def point(vertex):
    if vertex == "pass":
        return SIZE * SIZE
    return (SIZE - int(vertex[1:])) * SIZE + COLUMNS.index(vertex[0])


def vertex(action):
    if action == SIZE * SIZE:
        return "pass"
    y, x = divmod(action, SIZE)
    return f"{COLUMNS[x]}{SIZE - y}"


def colored(moves):
    return [("B" if turn % 2 == 0 else "W", move) for turn, move in enumerate(moves)]


def triple_ko_history():
    black, white = set(), set()

    def neighbors(move):
        y, x = divmod(point(move), SIZE)
        return {vertex(((y + dy) % SIZE) * SIZE + (x + dx) % SIZE)
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1))}

    for capture, recapture, attackers, defenders in (
        ("A9", "J9", black, white),
        ("E7", "E6", white, black),
        ("E3", "E2", black, white),
    ):
        attackers.update(neighbors(recapture) - {capture})
        defenders.update(neighbors(capture) - {recapture})
        defenders.add(recapture)

    return tuple(move for pair in zip_longest(sorted(black), sorted(white), fillvalue="pass")
                 for move in pair)


def inference_positions():
    return {
        "wrap-capture": SEAM_CAPTURE,
        "suicide": SUICIDE,
        "midgame-after-pass": MIDGAME[:-1],
        "midgame": MIDGAME,
        "historical-superko": triple_ko_history() + TRIPLE_KO_CAPTURES[:-1],
    }


def scoring_stones():
    """Two black vital regions, one containing a white stone still on board."""
    white = "B9"
    black = tuple(vertex(i) for i in range(SIZE * SIZE)
                  if vertex(i) not in ("A9", white, "E5"))
    return black, white
