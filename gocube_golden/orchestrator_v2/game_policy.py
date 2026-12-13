"""Reviewed production game policy shared by the operator and workers."""
from .. import golden2


def require_mcts():
    from ..arena_contract import SEARCH_IMPLEMENTATION_ID
    if SEARCH_IMPLEMENTATION_ID != "golden-sequential-puct-v1":
        raise ValueError("Unreviewed search implementation. Operator approval required.")
    return SEARCH_IMPLEMENTATION_ID


def require_current_referee(referee):
    if referee in (None, "golden"):
        raise ValueError("УСТАРЕВШИЙ GOLDEN ЗАПРЕЩЁН. Нужны отдельное разрешение оператора "
                         "и обоснование. Используйте golden-2.")
    return referee


def validate_online_game(config):
    if config.extensions.get("offline_ab_replay"):
        return
    require_mcts()
    referee = config.self_play.get("referee") or {}
    if "rules" not in config.self_play and require_current_referee(referee.get("id")) != golden2.ID:
        raise ValueError("Online Torus 5CH requires Golden-2")
