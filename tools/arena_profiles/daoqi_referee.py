"""Pinned model-free terminal scoring for Torus9."""

from __future__ import annotations

import atexit
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import socket
import threading
import subprocess

from gocube_golden.provenance import file_sha256, sha256_fingerprint
from gocube_golden.result import DOUBLE_PASS, GoldenResult, Winner
from gocube_golden.rules import apply_action
from gocube_golden.search_adapter import GoldenSearchAdapter
from gocube_golden.state import BLACK, PASS, GoldenState, initial_state
from gocube_golden.topology import TORUS_9X9, TORUS_16X16
from gocube_golden.torus9_contract import TORUS9_ALLOWED_KOMI

SOURCE_COMMIT = "38e31dd05177a3fc6668c006eca74a4c9e983811"
PROTOCOL = "daoqi-torus9-score-trace-v1"
BOARD_PROTOCOL = "daoqi-torus9-score-board-v1"
NAME = "Дао-ци (Daoqi)"
REQUEST_TIMEOUT_SECONDS = 10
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
    ownership: tuple[int, ...]


def referee_contract(komi: float, size=9) -> dict[str, object]:
    if komi not in TORUS9_ALLOWED_KOMI:
        raise ValueError("Unsupported komi for the model-free Daoqi referee")
    contract = {
        "id": "daoqi", "name": NAME, "version": PROTOCOL.replace("torus9", f"torus{size}"), "source_commit": SOURCE_COMMIT,
        "topology": f"torus{size}", "board_x": size, "board_y": size, "wrap_x": True, "wrap_y": True,
        "rules": {**_RULES, "komi": komi}, "ending": "DOUBLE_PASS", "benson_auto_ending": False,
        "terminal_search_protocol": BOARD_PROTOCOL.replace("torus9", f"torus{size}"),
    }
    return {**contract, "rules_fingerprint": sha256_fingerprint(contract)}


def validate_start_history(state: GoldenState, trace: list[int | str]) -> None:
    replay = initial_state(topology=state.topology, komi=state.komi)
    for action in trace:
        replay = apply_action(replay, action).after
    if replay != state or replay.is_terminal:
        raise ValueError("Daoqi Arena start must match its complete legal history from an empty board")


def _trace_request(request, oracle):
    try:
        completed = subprocess.run(
            [str(oracle)], input=json.dumps(request) + "\n", capture_output=True,
            text=True, timeout=REQUEST_TIMEOUT_SECONDS, check=True,
        )
        result = json.loads(completed.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise DaoqiRefereeError(f"Rule oracle failed: {exc}") from exc
    return result


def score_from_area(komi, area, points=81) -> DaoqiScore:
    if not isinstance(area, (tuple, list)) or len(area) != points or any(type(owner) is not int or not 0 <= owner <= 2 for owner in area):
        raise DaoqiRefereeError("Rule oracle returned invalid area")
    black, white = area.count(1), area.count(2)
    margin = black - white - komi
    winner = "BLACK" if margin > 0 else "WHITE" if margin < 0 else "DRAW"
    return DaoqiScore(black, white, margin, winner, tuple(area))


def _verified_result(result, board, komi, protocol, **extra) -> DaoqiScore:
    if not isinstance(result, dict) or result.get("ok") is not True:
        detail = result.get("error") if isinstance(result, dict) else result
        raise DaoqiRefereeError(f"Rule oracle rejected the trace: {detail}")
    expected = {
        "katago_commit": SOURCE_COMMIT, "protocol": protocol,
        "rules": {**_RULES, "komi": komi}, "board": list(board), **extra,
    }
    for key, value in expected.items():
        if result.get(key) != value:
            raise DaoqiRefereeError(f"Rule oracle returned incompatible {key}")
    formal = score_from_area(komi, result.get("formal_area"), len(board))
    score = result.get("final_score")  # Daoqi reports White minus Black.
    if type(score) not in (int, float) or score != -formal.margin_black or result.get("winner") != formal.winner.lower():
        raise DaoqiRefereeError("Rule oracle score, ownership and winner disagree")
    return formal


def _require_terminal(state):
    if state.topology not in (TORUS_9X9, TORUS_16X16) or not state.is_terminal:
        raise DaoqiRefereeError("Daoqi requires a toroidal game finished by two passes")
    if state.komi not in TORUS9_ALLOWED_KOMI:
        raise DaoqiRefereeError("Unsupported komi for the model-free Daoqi referee")


class _Oracle:
    """One model-free JSONL process per worker. EOF also closes it on worker exit."""

    def __init__(self, path):
        connection, peer = socket.socketpair()
        try:
            with peer:
                self.process = subprocess.Popen([path], stdin=peer, stdout=peer)
        except BaseException:
            connection.close()
            raise
        self.lock = threading.Lock()
        self.connection = connection
        connection.settimeout(REQUEST_TIMEOUT_SECONDS)
        self.reader = connection.makefile("rb")

    def request(self, data):
        # Serving can multiplex several searches on one process-local socket.
        with self.lock:
            return self._exchange(data)

    def _exchange(self, data):
        try:
            self.connection.sendall(json.dumps(data, separators=(",", ":")).encode() + b"\n")
            return json.loads(self.reader.readline(65536))
        except (OSError, ValueError) as exc:
            self.close()
            raise DaoqiRefereeError(f"Daoqi rule oracle unavailable: {exc}") from exc

    def close(self):
        self.reader.close()
        self.connection.close()
        try:
            self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


@lru_cache(maxsize=None)
def _connection(pid, path):
    try:
        oracle = _Oracle(path)
    except OSError as exc:
        raise DaoqiRefereeError(f"Daoqi rule oracle unavailable: {exc}") from exc
    atexit.register(oracle.close)
    return oracle


def score_trace(oracle: Path, state: GoldenState, actions: list[int | str], *, persistent=False) -> DaoqiScore:
    _require_terminal(state)
    if list(actions[-2:]) != [PASS, PASS]:
        raise DaoqiRefereeError("Daoqi requires a toroidal game finished by two passes")
    request = {"op": "score_trace", "size": state.topology.width, "komi": state.komi, "actions": actions}
    result = _connection(os.getpid(), str(oracle)).request(request) if persistent else _trace_request(request, oracle)
    return _verified_result(result, state.board_key, state.komi, referee_contract(state.komi, state.topology.width)["version"], encore_phase=0,
                            move_count=len(actions), consecutive_passes=2, is_game_finished=True,
                            is_no_result=False, next_player="B" if state.side_to_move == BLACK else "W")


@lru_cache(maxsize=4096)
def _board_score(pid, oracle, komi, board):
    size = 16 if len(board) == 256 else 9
    result = _connection(pid, oracle).request({"op": "score_board", "size": size, "komi": komi, "board": board})
    return _verified_result(result, board, komi, referee_contract(komi, size)["terminal_search_protocol"])


def score_board(oracle: Path | str, state: GoldenState) -> DaoqiScore:
    _require_terminal(state)
    return _board_score(os.getpid(), str(oracle), state.komi, state.board_key)


def score_game(oracle: Path | str, state: GoldenState, actions: list[int | str]) -> DaoqiScore:
    result = score_board(oracle, state)
    if result != score_trace(Path(oracle), state, actions, persistent=True):
        raise DaoqiRefereeError("Daoqi terminal search score differs from full-trace scoring")
    return result


@dataclass(frozen=True)
class DaoqiSearchAdapter(GoldenSearchAdapter):
    oracle: str

    def terminal_result(self, state: GoldenState) -> GoldenResult:
        result = score_board(self.oracle, state)
        return GoldenResult(Winner(result.winner), result.black_area, result.white_area, state.komi,
                            result.margin_black, DOUBLE_PASS, referee_contract(state.komi, state.topology.width)["rules_fingerprint"],
                            state.topology.fingerprint)

    def terminal_utility(self, state: GoldenState) -> float:
        winner = score_board(self.oracle, state).winner
        if winner == "DRAW":
            return 0.0
        return 1.0 if winner == state.side_to_move.name else -1.0


def installed_oracle() -> str:
    """Locate the oracle already built by the Arena owner in this checkout."""
    root = Path(__file__).resolve().parents[2]
    path = root / "external" / "daoqi" / "build" / f"oracle-{SOURCE_COMMIT}" / "katago-rule-oracle"
    if not path.is_file() or not os.access(path, os.X_OK):
        raise DaoqiRefereeError("The pinned Daoqi rule oracle was not prepared for this worker")
    return str(path)


def prepare_oracle(komi: float, topology=TORUS_9X9, source=None) -> tuple[Path, dict[str, object]]:
    contract = referee_contract(komi, topology.width)
    build = Path(__file__).resolve().parents[1] / "katago_reference" / "build_oracle.sh"
    try:
        process = subprocess.run([str(build), "--daoqi", *([str(source)] if source else [])], capture_output=True,
                                 text=True, timeout=180, check=True)
        oracle = Path(process.stdout.splitlines()[-1]).resolve(strict=True)
    except (OSError, subprocess.SubprocessError, IndexError) as exc:
        detail = exc.stderr.strip() if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        raise DaoqiRefereeError(f"Cannot prepare the pinned Daoqi rule oracle: {detail}") from exc
    # Fail in startup if this executable has the wrong protocol or komi.
    start = initial_state(topology=topology, komi=komi)
    final = apply_action(apply_action(start, PASS).after, PASS).after
    if score_game(oracle, final, [PASS, PASS]) != DaoqiScore(0, 0, -komi, "WHITE", (0,) * topology.point_count):
        raise DaoqiRefereeError("Daoqi failed the empty-board score check")
    return oracle, {**contract, "oracle_sha256": file_sha256(oracle)}
