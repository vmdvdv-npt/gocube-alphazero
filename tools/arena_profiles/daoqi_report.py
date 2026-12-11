"""Statistics for paired GoCube vs Daoqi games."""

from collections import defaultdict
import math
from statistics import mean

from gocube_golden.torus9_monolith import torus9_hoeffding_interval


def _wld(results):
    return {label: results.count(result) for label, result in
            (("wins", "A_WIN"), ("losses", "B_WIN"), ("draws", "DRAW"))}


def external_report(records, *, wall_time, simulations, go_rows, daoqi, gpu_memory, gpu_utilization):
    valid = [row for row in records if row["technical_termination"] is None]
    official = [row["mapped_result"] for row in valid]
    counts = _wld(official)
    paired_wins = defaultdict(list)
    rescored = []
    changes = 0
    for game in valid:
        paired_wins[game["pair_id"]].append(game["mapped_result"] == "A_WIN")
        gold = game["golden_rescore"]
        if gold is not None:
            candidate_color = "BLACK" if game["candidate_black"] else "WHITE"
            mapped = "DRAW" if gold == "DRAW" else "A_WIN" if gold == candidate_color else "B_WIN"
            rescored.append(mapped)
            changes += mapped != game["mapped_result"]

    complete = len(valid) == len(records)
    score = (counts["wins"] + 0.5 * counts["draws"]) / len(valid) if valid else None
    elo = 400 * math.log10(score / (1 - score)) if complete and score is not None and 0 < score < 1 else None
    go_moves = sum(step["legal"] and step["player"] == "candidate"
                   for game in records for step in game["action_trace"])
    moves = [step for game in records for step in game["action_trace"] if "visits" in step]
    visits = sum(step["visits"] for step in moves)
    return {
        "protocol": "Equal nominal MCTS budgets can have different compute costs",
        "search_scoring_limitation": "GoCube retains Golden territory scoring during search",
        "games_per_hour": len(valid) * 3600 / wall_time,
        "mean_game_seconds": mean(row["wall_time_sec"] for row in valid) if valid else None,
        "mean_game_moves_including_start": mean(
            len(row["start_trace"]) + len(row["action_trace"]) for row in valid
        ) if valid else None,
        "wld": counts,
        "by_color": {
            color: _wld([game["mapped_result"] for game in valid if game["candidate_black"] == black])
            for color, black in (("black", True), ("white", False))
        },
        "gocube_win_rate": counts["wins"] / len(valid) if valid else None,
        "gocube_win_rate_ci95": torus9_hoeffding_interval(
            [mean(pair) for pair in paired_wins.values()]
        ) if complete else None,
        "ci_method": "Hoeffding on two-game start-pair mean win indicators",
        "gocube_score_rate": score,
        "gocube_elo_vs_daoqi": elo,
        "technical_games": len(records) - len(valid),
        "golden_rescore": {
            "games": len(rescored), "changed_winners": changes, "wld": _wld(rescored),
            "wld_delta": {key: value - counts[key] for key, value in _wld(rescored).items()},
        },
        "gpu_peak_memory_mib": gpu_memory.get("max"),
        "gpu_mean_utilization_percent": gpu_utilization.get("mean"),
        "gocube": {"moves": go_moves, "simulations_per_second": go_moves * simulations / wall_time,
                   "nn_rows": go_rows, "nn_rows_per_second": go_rows / wall_time},
        "daoqi": {**daoqi, "searches": len(moves), "visits": visits,
                  "visits_per_second": visits / wall_time,
                  "nn_rows_per_second": (
                      daoqi["nn_rows"] / wall_time if daoqi["nn_rows"] is not None else None
                  )},
    }
