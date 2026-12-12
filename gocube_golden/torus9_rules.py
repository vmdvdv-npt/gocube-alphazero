"""Rule-conditioned Torus9 games using the pinned, model-free Daoqi BoardHistory."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import os

from tools.arena_profiles import daoqi_referee as daoqi

from .board_spec import TORUS9
from .provenance import sha256_fingerprint
from .result import GoldenResult, Winner
from .rules import LegalActionContext
from .search_adapter import GoldenSearchAdapter
from .state import BLACK, PASS, WHITE, Stone

PROFILES = ("chinese", "japanese")
MODES = (*PROFILES, "mixed")
PROTOCOL = "daoqi-torus9-rule-state-v1"
_DIGITS = bytes.maketrans(b"012", bytes(range(3)))
_STONES = (Stone.EMPTY, BLACK, WHITE)
SCORE_WEIGHT = 0.1
SCORE_RADIUS = 2 * TORUS9.width


@lru_cache(maxsize=2)
def _profile_rules(profile):
    area = daoqi.referee_contract(TORUS9.komi)["rules"]
    if profile == "chinese":
        return area
    if profile == "japanese":
        return dict(area, ko="SIMPLE", scoring="TERRITORY", tax="SEKI")
    raise ValueError("Unknown Torus9 game rules")


def contract(mode, *, wdl_only=False):
    if mode not in MODES:
        raise ValueError("Unknown Torus9 rule selection")
    data = {
        "id": "daoqi-rules-v1", "name": f"{daoqi.NAME} ({mode})", "mode": mode, "protocol": PROTOCOL,
        "source_commit": daoqi.SOURCE_COMMIT, "topology": TORUS9.graph.fingerprint,
        "profiles": {p: dict(_profile_rules(p)) for p in (PROFILES if mode == "mixed" else (mode,))},
        "selection": "alternate-games-balance-eight-start-lengths-v1", "benson_auto_ending": False,
        "score": "formal-area-minus-white-bonus-and-komi-v1",
        "utility": {"static_atan_weight": 0.0 if wdl_only else SCORE_WEIGHT, "radius": SCORE_RADIUS},
        "no_result": "exclude",
    }
    return dict(data, rules_fingerprint=sha256_fingerprint(data))


def profile_for(mode, index):
    if mode == "mixed":
        return PROFILES[index % 2]
    if mode not in PROFILES:
        raise ValueError("Unknown rules mode")
    return mode


def arena_profile(mode, pair_index):
    # Arena cycles through eight opening lengths. Reverse the assignment
    # on every new cycle so both rules see every opening length.
    return profile_for(mode, pair_index + pair_index // 8)


def game_profile(mode, game_id):
    # The generation driver assigns a global ordinal before worker dispatch.
    return profile_for(mode, int(game_id.rsplit("-", 1)[-1]))


@dataclass(frozen=True)
class RuleState:
    profile: str
    trace: tuple
    stones: tuple
    legal: tuple
    phase: int
    consecutive_passes: int
    white_bonus: int
    blocked: tuple
    second_start: tuple
    score: daoqi.DaoqiScore | None
    no_result: bool

    topology = TORUS9.graph
    komi = TORUS9.komi

    @property
    def side_to_move(self):
        return WHITE if len(self.trace) % 2 else BLACK

    @property
    def state_key(self):
        return PROTOCOL, self.profile, self.trace

    @property
    def is_terminal(self):
        return self.no_result or self.score is not None

    def identity(self):
        # A canonical history uniquely identifies all ko and scoring state.
        return {"profile": self.profile, "trace": list(self.trace), "komi": self.komi}

    def context(self):
        actions = tuple(PASS if i == 81 else i for i, ok in enumerate(self.legal) if ok)
        return LegalActionContext(self.state_key, actions, self.legal)


def read_state(oracle, profile, actions=(), *, search=False):
    trace = tuple(actions)
    expected_rules = _profile_rules(profile)
    reply = daoqi._connection(os.getpid(), str(oracle)).request(
        {"op": "rule_step" if search else "rule_state", "profile": profile, "actions": trace})
    if not isinstance(reply, dict) or reply.get("ok") is not True:
        raise daoqi.DaoqiRefereeError(f"Rejected {profile} history: {reply}")
    expected = {"katago_commit": daoqi.SOURCE_COMMIT, "protocol": PROTOCOL, "rules": expected_rules,
                "move_count": len(trace), "next_player": "W" if len(trace) % 2 else "B"}
    if any(reply.get(k) != v for k, v in expected.items()):
        raise daoqi.DaoqiRefereeError("Daoqi rules or history identity mismatch")
    try:
        if search and not reply["is_game_finished"]:
            for key in ("board", "legal_mask", "second_cleanup_start_colors"):
                value = reply[key]
                if not isinstance(value, str) or not value.isascii() or not value.isdecimal():
                    raise ValueError("Invalid compact rule plane")
                reply[key] = value.encode("ascii").translate(_DIGITS)
        return _decode(profile, trace, reply)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        raise daoqi.DaoqiRefereeError("Malformed Daoqi rules response") from exc


def _decode(profile, trace, r):
    terminal, no_result = r["is_game_finished"], r["is_no_result"]
    phase, passes = r["encore_phase"], r["consecutive_passes"]
    bonus = int(r["white_bonus_score"])
    legal, board, start = r["legal_mask"], r["board"], r["second_cleanup_start_colors"]
    blocked = tuple(y * 9 + x for x, y in r["ko_recap_blocked"])
    if any(type(x) is not int or type(y) is not int or not (0 <= x < 9 and 0 <= y < 9)
           for x, y in r["ko_recap_blocked"]):
        raise ValueError("Invalid ko block")
    if (type(terminal) is not bool or type(no_result) is not bool or (no_result and not terminal)
            or type(phase) is not int or phase not in (0, 1, 2)
            or type(passes) is not int or passes not in (0, 1, 2)
            or bonus != r["white_bonus_score"] or abs(bonus) > len(trace)
            or (profile == "chinese" and (phase or bonus or no_result))
            or len(legal) != 82 or any(type(v) is not int or v not in (0, 1) for v in legal)
            or (any(legal) if terminal else not legal[-1])
            or any(len(a) != 81 or any(type(v) is not int or v not in (0, 1, 2) for v in a) for a in (board, start))
            or (phase != 2 and any(start)) or (phase == 0 and blocked)
            or any(not (0 <= i < 81 and board[i]) for i in blocked)):
        raise ValueError("State fields disagree")
    score = None
    if terminal and not no_result:
        if phase != (2 if profile == "japanese" else 0) or not trace or trace[-1] != PASS:
            raise ValueError("Premature scoring")
        # KataGo returns a formal ownership map PLUS a separate bonus.
        # The latter is not part of komi or a color on the board.
        score = daoqi.score_from_area(TORUS9.komi + bonus, r["formal_area"])
        if r["final_score"] != -score.margin_black or r["winner"] != score.winner.lower():
            raise ValueError("Terminal ownership, bonus, score and WDL disagree")
    elif r["final_score"] is not None:
        raise ValueError("Unscored game has a score")
    return RuleState(profile, trace, tuple(_STONES[i] for i in board), tuple(map(bool, legal)), phase,
                     passes, bonus, blocked, tuple(start), score, no_result)


def prepare(mode):
    oracle, _ = daoqi.prepare_oracle(TORUS9.komi)
    for profile in contract(mode)["profiles"]:
        state = read_state(oracle, profile, [PASS] * (6 if profile == "japanese" else 2))
        if read_state(oracle, profile, search=True) != read_state(oracle, profile):
            raise daoqi.DaoqiRefereeError("Daoqi search and full replay disagree")
        if state.score != daoqi.score_from_area(TORUS9.komi, [0] * 81):
            raise daoqi.DaoqiRefereeError("Daoqi failed rule-state startup check")
    return str(oracle)


@dataclass(frozen=True)
class RuleSearchAdapter(GoldenSearchAdapter):
    oracle: str
    wdl_only: bool = False

    def prepare_legal_actions(self, state):
        return state.context()

    def legal_actions(self, state):
        return state.context().actions

    def apply_action(self, state, action):
        if state.is_terminal or not state.legal[self.action_index(state, action)]:
            raise ValueError("Illegal rule-state action")
        return read_state(self.oracle, state.profile, (*state.trace, action), search=True)

    def terminal_result(self, state):
        s = state.score
        if s is None:
            raise ValueError("Expected a scored game")
        return GoldenResult(Winner(s.winner), s.black_area, s.white_area, state.komi, s.margin_black,
                            "SCORED", contract(state.profile, wdl_only=self.wdl_only)["rules_fingerprint"], state.topology.fingerprint)

    def terminal_utility(self, state):
        if state.no_result:
            return 0.0
        margin = self.terminal_result(state).margin_black * (1 if state.side_to_move == BLACK else -1)
        if self.wdl_only:
            return float((margin > 0) - (margin < 0))
        static = (2 / math.pi) * math.atan(margin / SCORE_RADIUS)
        return (((margin > 0) - (margin < 0)) + SCORE_WEIGHT * static) / (1 + SCORE_WEIGHT)


def validate_record(game):
    """Re-adjudicate the raw trace before deriving any learner tensors."""
    from .board_spec import TORUS9_RULES
    mode = (game.referee or {}).get("mode")
    if (game.referee != contract(mode) or game.profile_fingerprint != TORUS9_RULES.target_fingerprint()
            or game.start_state != {"profile": game_profile(mode, game.game_id), "trace": [], "komi": TORUS9.komi}):
        raise ValueError("Rule-state self-play identity mismatch")
    if game.technical_termination and game.formal_area is not None:
        raise ValueError("Unscored game has ownership")
    if game.technical_termination not in (None, "NO_RESULT"):
        return None
    final = read_state(daoqi.installed_oracle(), game.start_state["profile"], game.final_action_trace)
    if final.no_result != (game.technical_termination == "NO_RESULT") or not final.is_terminal:
        raise ValueError("Rule-state termination mismatch")
    if not final.no_result and (final.score.winner != game.formal_result or final.score.ownership != game.formal_area):
        raise ValueError("Rule-state terminal score mismatch")
    for i, position in enumerate(game.positions):
        if (position.ply != i + 1 or position.selected_action != final.trace[i]
                or position.state != {"profile": final.profile, "trace": list(final.trace[:i]), "komi": final.komi}):
            raise ValueError("Self-play position and rule-state history disagree")
    return final
