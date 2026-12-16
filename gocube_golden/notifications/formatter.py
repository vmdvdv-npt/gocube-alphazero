"""Deterministic, bounded human presentation of structured operator facts."""
from __future__ import annotations

from typing import Any, Mapping

from .events import OperatorEvent


DEFAULT_MESSAGE_BUDGET = 3900


def _value(value: object) -> str | None:
    if value is None or value == "":
        return None
    if isinstance(value, (dict, list, tuple)):
        return None
    return str(value)


def _line(lines: list[str], label: str, value: object) -> None:
    text = _value(value)
    if text is not None:
        lines.append(f"{label}: {text}")


def _ref(value: object) -> str | None:
    if isinstance(value, Mapping):
        lineage = value.get("lineage_id", value.get("lineage"))
        checkpoint = value.get("checkpoint_id", value.get("checkpoint"))
        if lineage is not None and checkpoint is not None:
            return f"{lineage}/{checkpoint}"
        if value.get("label") is not None:
            return str(value["label"])
    return _value(value)


def _format_selfplay(event: OperatorEvent) -> str:
    data = event.payload
    phase = event.event_type.rsplit("_", 1)[1]
    lines = [f"SELF-PLAY {phase} — GoCube AlphaZero", ""]
    _line(lines, "Model", data["model"])
    _line(lines, "Board", event.topology if "board_size" not in data else
          f"{data['board_size']}×{data['board_size']}")
    if "planned_games" in data:
        _line(lines, "План", data["planned_games"])
        _line(lines, "Активно", data["active_games"])
        _line(lines, "Сохранено", data["saved_games"])
        _line(lines, "GPU batch cap", data["gpu_batch_cap"])
        _line(lines, "Queue", data["queue_mode"])
    else:
        _line(lines, "Games", data.get("games"))
    _line(lines, "Komi", data.get("komi"))
    _line(lines, "MCTS", data.get("simulations"))
    _line(lines, "PCR cheap", data.get("cheap_simulations"))
    _line(lines, "Dirichlet noise", f"{data['dirichlet_epsilon']:.0%}")
    if "temperature_until_ply" in data:
        lines.append(f"Temperature 1 for the first {data['temperature_until_ply']} moves, then 0")
    if data.get("generate_only"):
        lines.append("Training data collection · weights frozen")
    for label, key in (("Valid games", "valid_games"), ("Positions", "positions"),
                       ("Replay", "replay"), ("Error", "error_code")):
        _line(lines, label, data.get(key))
    from ..inference_queue import inference_lines
    lines.extend(inference_lines(data.get("inference")))
    _line(lines, "Action", event.action_id)
    return "\n".join(lines)


def _format_arena(event: OperatorEvent) -> str:
    payload = event.payload
    title = "🟢 ARENA COMPLETED" if event.event_type == "ARENA_COMPLETED" else event.event_type.replace("_", " ")
    lines = [f"{title} — GoCube AlphaZero"]
    if payload.get("wld") is not None:
        wld = payload.get("wld")
        if isinstance(wld, (list, tuple)) and len(wld) == 3:
            _line(lines, "W/L/D", "/".join(str(item) for item in wld))
    lines.append("")
    _line(lines, "Topology", event.topology)
    _line(lines, "Owner", f"{event.owner_type}/{event.owner_id}")
    _line(lines, "Action", event.action_id)
    _line(lines, "Evaluation", payload.get("evaluation_id", event.action_id))
    _line(lines, "Candidate", _ref(payload.get("candidate")))
    _line(lines, "Reference", _ref(payload.get("reference")))
    _line(lines, "Candidate lineage", payload.get("candidate_lineage"))
    _line(lines, "Reference lineage", payload.get("reference_lineage"))
    _line(lines, "Profile", payload.get("profile"))
    if payload.get("root_noise") is False and payload.get("temperature") == 0:
        lines.append("Root noise OFF · Temperature 0")
    _line(lines, "MCTS sims", payload.get("simulations"))
    _line(lines, "Daoqi visits", payload.get("reference_visits"))
    _line(lines, "Daoqi precision", payload.get("reference_precision"))
    _line(lines, "Referee", payload.get("referee"))
    _line(lines, "Seed", payload.get("seed"))
    _line(lines, "Validity", payload.get("validity"))
    _line(lines, "Execution commit", event.execution_code_commit)
    _line(lines, "Report", payload.get("evaluation_report", payload.get("report_ref")))
    for label, key in (
        ("Games", "games"),
        ("Valid games", "valid_games"),
        ("Technical games", "technical_games"),
        ("Performance", "performance_status"),
        ("Mean batch", "inference_mean_batch_rows"),
    ):
        _line(lines, label, payload.get(key))
    from ..inference_queue import inference_lines
    lines.extend(inference_lines(payload.get("inference")))
    if event.event_type == "ARENA_FAILED":
        _line(lines, "Error", payload.get("error_code", payload.get("error")))
    return "\n".join(lines)


def format_event(event: OperatorEvent, *, max_chars: int = DEFAULT_MESSAGE_BUDGET) -> str:
    """Render an event without inventing missing measurements.

    If the bounded message budget is exceeded, the durable event and its
    evidence remain complete; only the chat presentation is shortened.
    """
    if event.event_type == "TRAINING_STARTED" and isinstance(event.payload.get("training"), Mapping):
        from types import SimpleNamespace
        from ..orchestrator_v2.operator_messages import format_training_started
        payload = event.payload
        arena = dict(payload.get("arena", {}))
        config = SimpleNamespace(**{k: payload.get(k, {}) for k in (
            "self_play", "training", "replay", "execution", "arena", "compatibility", "extensions")})
        text = format_training_started(
            topology=event.topology, lineage_id=payload.get("lineage_id", event.owner_id),
            parent_label=_ref(payload.get("parent")) or "unknown",
            parent_checkpoint=payload.get("parent"),
            parent_training=payload.get("parent_training"),
            network=payload.get("network"), effective_config=config,
            arena_cadence=int(arena["every_iterations"]) if arena.get("every_iterations") is not None else None,
            arena_enabled=arena.get("enabled", True),
            execution_mode=payload.get("execution_mode", "online"),
            arena_config=SimpleNamespace(games=arena.get("games")))
        budget = payload.get("stop_after_iterations")
        text += "\nStop: " + (f"after {budget} iterations" if budget is not None else "operator request")
    elif event.event_type == 'EXPERIMENT_COMPLETED' and event.payload.get('cross_job_summary'):
        payload = event.payload
        lines = [f"EXPERIMENT SUMMARY — {event.owner_id}", '', 'Combination | LR | updates/gen']
        for row in payload['combinations']:
            lines.append(f"{row['id']} | {row['learning_rate']:g} | {row['updates_per_generation']}")
            for seed, result in row['seed_results'].items():
                lines.append(f"  seed {seed}: {result}")
        lines.append('')
        for seed, result in payload['confirmation_results'].items():
            lines.append(f"Confirmation seed {seed}: {result}")
        _line(lines, 'Decision', payload['decision'])
        _line(lines, 'Rationale', payload['rationale'])
        _line(lines, 'Report', payload['report_ref'])
        text = '\n'.join(lines)
    elif event.event_type.startswith("SELF_PLAY_"):
        event.validate_game_mode()
        text = _format_selfplay(event)
    elif event.event_type in {"ARENA_STARTED", "ARENA_COMPLETED", "ARENA_FAILED"}:
        # Old frozen collection events lack evidence of noise. Keep their IDs and
        # delivery records, but never display them as matches or promise noise.
        if event.payload.get("profile") == "generate_only / frozen self-play":
            text = f"DATA COLLECTION {event.event_type.split('_')[-1]} — {event.action_id}"
        else:
            text = _format_arena(event)
    elif event.event_type in {"RUN_STOPPED", "RUN_COMPLETED"}:
        lines = ["🛑 ALL STOPPED — GoCube AlphaZero", ""]
        _line(lines, "Reason", event.payload.get("reason") or event.payload.get("legacy_message") or event.event_type.replace("_", " ").lower())
        _line(lines, "Topology", event.topology)
        _line(lines, "Lineage", event.owner_id)
        _line(lines, "Checkpoint", event.payload.get("checkpoint"))
        text = "\n".join(lines)
    else:
        title = "🎬 TRAINING STARTED" if event.event_type == "TRAINING_STARTED" else event.event_type.replace("_", " ")
        lines = [f"{title} — GoCube AlphaZero", ""]
        _line(lines, "Topology", event.topology)
        _line(lines, "Owner", f"{event.owner_type}/{event.owner_id}")
        _line(lines, "Action", event.action_id)
        for key, value in event.payload.items():
            if key in {"stack_trace", "traceback", "token", "url"}:
                continue
            label = key.replace("_", " ").title()
            if isinstance(value, (str, int, float, bool)):
                _line(lines, label, value)
        from ..inference_queue import inference_lines
        lines.extend(inference_lines(event.payload.get("inference")))
        _line(lines, "Evidence", event.evidence_refs[0].get("ref") if event.evidence_refs else None)
        text = "\n".join(lines)
    limit = max(128, int(max_chars))
    if len(text) <= limit:
        return text
    suffix = "\n[details truncated; see local evidence]"
    return text[: max(0, limit - len(suffix))].rstrip() + suffix


__all__ = ["DEFAULT_MESSAGE_BUDGET", "format_event"]
