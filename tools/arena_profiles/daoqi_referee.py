"""Pinned model-free terminal scorer for the opt-in Torus9 Arena profile."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

from gocube_golden.provenance import file_sha256
from gocube_golden.rules import apply_action
from gocube_golden.state import BLACK, PASS, GoldenState, initial_state
from gocube_golden.topology import TORUS_9X9
from gocube_golden.torus9_contract import TORUS9_ALLOWED_KOMI

SOURCE_COMMIT = "38e31dd05177a3fc6668c006eca74a4c9e983811"
PROTOCOL = "daoqi-torus9-score-trace-v1"
NAME = "Дао-ци (Daoqi)"
_RULES = {
    "ko": "POSITIONAL", "scoring": "AREA", "tax": "NONE", "suicide": False,
    "hasButton": False, "friendlyPassOk": False, "whiteHandicapBonus": "0",
}


class DaoqiRefereeError(RuntimeError):
    """Daoqi did not return a compatible, verifiable formal result."""


@dataclass(frozen=True)
class DaoqiScore:
    black_area: int
    white_area: int
    margin_black: float
    winner: str


def referee_contract(komi: float) -> dict[str, object]:
    if komi not in TORUS9_ALLOWED_KOMI:
        raise ValueError("Unsupported komi for the model-free Daoqi referee")
    return {
        "id": "daoqi", "name": NAME, "version": PROTOCOL, "source_commit": SOURCE_COMMIT,
        "topology": "torus9", "board_x": 9, "board_y": 9, "wrap_x": True, "wrap_y": True,
        "rules": {**_RULES, "komi": komi}, "ending": "DOUBLE_PASS", "benson_auto_ending": False,
    }


def validate_start_history(state: GoldenState, trace: list[int | str]) -> None:
    replay = initial_state(topology=TORUS_9X9, komi=state.komi)
    for action in trace:
        replay = apply_action(replay, action).after
    if replay != state or replay.is_terminal:
        raise ValueError("Daoqi Arena start must match its complete legal history from an empty board")


def score_trace(oracle: Path, state: GoldenState, actions: list[int | str]) -> DaoqiScore:
    if state.topology != TORUS_9X9 or not state.is_terminal or list(actions[-2:]) != [PASS, PASS]:
        raise DaoqiRefereeError("Daoqi requires a Torus9 game finished by two passes")
    request = {"op": "score_trace", "komi": state.komi, "actions": actions}
    try:
        completed = subprocess.run(
            [str(oracle)], input=json.dumps(request) + "\n", capture_output=True,
            text=True, timeout=10, check=True,
        )
        result = json.loads(completed.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise DaoqiRefereeError(f"Rule oracle failed: {exc}") from exc
    if not isinstance(result, dict) or result.get("ok") is not True:
        detail = result.get("error") if isinstance(result, dict) else result
        raise DaoqiRefereeError(f"Rule oracle rejected the trace: {detail}")
    expected = {
        "katago_commit": SOURCE_COMMIT, "protocol": PROTOCOL,
        "rules": referee_contract(state.komi)["rules"], "encore_phase": 0,
        "board": list(state.board_key), "move_count": len(actions),
        "consecutive_passes": 2, "is_game_finished": True, "is_no_result": False,
        "next_player": "B" if state.side_to_move == BLACK else "W",
    }
    for key, value in expected.items():
        if result.get(key) != value:
            raise DaoqiRefereeError(f"Rule oracle returned incompatible {key}")
    area = result.get("formal_area")
    if not isinstance(area, list) or len(area) != 81 or any(type(owner) is not int or not 0 <= owner <= 2 for owner in area):
        raise DaoqiRefereeError("Rule oracle returned invalid area")
    black, white = area.count(1), area.count(2)
    margin = black - white - state.komi
    winner = "BLACK" if margin > 0 else "WHITE" if margin < 0 else "DRAW"
    score = result.get("final_score")  # Daoqi reports White minus Black.
    if type(score) not in (int, float) or score != -margin or result.get("winner") != winner.lower():
        raise DaoqiRefereeError("Rule oracle score, ownership and winner disagree")
    return DaoqiScore(black, white, margin, winner)


def prepare_oracle(komi: float) -> tuple[Path, dict[str, object]]:
    contract = referee_contract(komi)
    build = Path(__file__).resolve().parents[1] / "katago_reference" / "build_oracle.sh"
    try:
        process = subprocess.run([str(build), "--daoqi"], capture_output=True,
                                 text=True, timeout=180, check=True)
        oracle = Path(process.stdout.splitlines()[-1]).resolve(strict=True)
    except (OSError, subprocess.SubprocessError, IndexError) as exc:
        detail = exc.stderr.strip() if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        raise DaoqiRefereeError(f"Cannot prepare the pinned Daoqi rule oracle: {detail}") from exc
    # Fail in startup if this executable has the wrong protocol or komi.
    start = initial_state(topology=TORUS_9X9, komi=komi)
    final = apply_action(apply_action(start, PASS).after, PASS).after
    if score_trace(oracle, final, [PASS, PASS]) != DaoqiScore(0, 0, -komi, "WHITE"):
        raise DaoqiRefereeError("Daoqi failed the empty-board score check")
    return oracle, {**contract, "oracle_sha256": file_sha256(oracle)}
