"""Central operator-facing multiline messages for Orchestrator V2."""
from __future__ import annotations

from ..torus9_pcr import search_description
from ..inference_queue import inference_selection, inference_lines


def _pick(mapping: object, *names: str) -> object | None:
    data = dict(mapping or {}) if hasattr(mapping, "items") else {}
    for name in names:
        if data.get(name) is not None:
            return data[name]
    return None


def _line(lines: list[str], label: str, value: object | None, suffix: str = "") -> None:
    if value is not None and value != "":
        lines.append(f"{label}: {value}{suffix}")


def format_training_started(*, topology: str, lineage_id: str, parent_label: str, network: object | None, effective_config: object, arena_cadence: int | None, arena_config: object, arena_enabled: bool = True, execution_mode: str = "online", arena_reference: str | None = None, parent_checkpoint: object = None, parent_training: object = None) -> str:
    self_play = getattr(effective_config, "self_play", {})
    training = getattr(effective_config, "training", {})
    replay = getattr(effective_config, "replay", {})
    execution = getattr(effective_config, "execution", {})
    arena = getattr(effective_config, "arena", {})
    compatibility = getattr(effective_config, "compatibility", {})
    network = network or _pick(compatibility, "network", "architecture", "architecture_id")
    games = _pick(self_play, "games_per_iteration", "games")
    selfplay_sims = _pick(self_play, "mcts_simulations", "simulations")
    contexts = _pick(execution, "total_active_contexts", "active_contexts", "contexts")
    if contexts is None and _pick(execution, "workers") is not None and _pick(execution, "active_games_per_worker") is not None:
        contexts = int(execution["workers"]) * int(execution["active_games_per_worker"])
    lr = _pick(training, "learning_rate", "lr")
    steps = _pick(training, "optimizer_steps_per_iteration", "optimizer_steps", "steps")
    batch = _pick(training, "batch_size", "batch")
    gradient_clip = _pick(training, "gradient_clip")
    replay_generations = _pick(replay, "generations", "window")
    replay_cap = _pick(replay, "cap", "positions_cap", "max_positions")
    arena_sims = _pick(arena, "simulations", "mcts_simulations")
    offline = execution_mode == "offline" or bool(getattr(effective_config, "extensions", {}).get("offline_ab_replay"))
    title = "TRAINING STARTED" if offline else "ONLINE TRAINING STARTED"
    lines = [f"🎬 {title} — GoCube AlphaZero", ""]
    _line(lines, "Topology", topology)
    _line(lines, "Lineage", lineage_id)
    _line(lines, "Parent", parent_label)
    _line(lines, "Parent SHA256", _pick(parent_checkpoint, "sha256"))
    generation = _pick(parent_checkpoint, "generation")
    if generation is not None:
        _line(lines, "Next generation", f"M{int(generation) + 1}")
    _line(lines, "Parent training seed", _pick(parent_training, "seed"))
    _line(lines, "Network", network)
    _line(lines, "Arena komi" if "komi_mix" in self_play or "komi_schedule" in self_play else "Komi", _pick(self_play, "komi"))
    if not offline:
        _line(lines, "Судья", _pick(_pick(self_play, "referee"), "name", "id") or "Golden GoCube")
    _line(lines, "Mode", "offline replay" if offline else "online training")
    lines.extend(["", "Self-play:"])
    if offline:
        lines.append("Disabled — 0 new games")
    else:
        if games is not None:
            lines.append(f"games/generation={games}")
        if "mcts_mix" in self_play:
            lines.append("Fixed MCTS mix (sims × weight) " + ", ".join(
                f"{k} × {w}" for k, w in sorted(self_play["mcts_mix"].items(), key=lambda row: int(row[0]))))
        elif selfplay_sims is not None or self_play.get('search_mode') == 'pcr':
            lines.append(search_description(self_play))
        _line(lines, "Tree reuse", "ON" if self_play.get("tree_reuse", False) else "OFF")
        _line(lines, "Workers", _pick(execution, "workers"))
        _line(lines, "Search backend", _pick(self_play, "search_backend"))
        _line(lines, "Self-play seed", _pick(execution, "selfplay_master_seed"))
        _line(lines, "Contexts", contexts)
        lines.extend(inference_lines(inference_selection(
            execution, mode="selfplay", contexts=contexts,
            batch_cap=execution.get("inference_batch_cap", 64))))
    lines.extend(["", "Training:"])
    if lr is not None:
        lines.append(f"LR={lr}")
    _line(lines, "Training seed", _pick(execution, "training_master_seed"))
    _line(lines, "Parameter mode", training.get("parameter_mode"))
    _line(lines, "Trainable parameters", training.get("trainable_parameters"))
    _line(lines, "Steps", steps)
    _line(lines, "Batch", batch)
    _line(lines, "Gradient clip", gradient_clip)
    lines.extend(["", "Replay:"])
    if offline:
        lines.append("Historical replay manifests (no new self-play)")
        _line(lines, "Position cap", replay_cap)
    elif replay_generations is not None or replay_cap is not None:
        cap_text = "no position cap" if replay_cap is None else f"{replay_cap} positions"
        lines.append(f"replay={replay_generations} generations / {cap_text}")
    sampling = dict(replay.get("sampling") or {"mode": "uniform"})
    sampling_text = str(sampling["mode"]) + (" (offline)" if offline else " (online)")
    if self_play.get("komi_round"):
        _line(lines, "Self-play komi per round", " -> ".join(sorted(self_play["komi_schedule"], key=float)))
        _line(lines, "Games per komi", games // len(self_play["komi_schedule"]) if games is not None else None)
        sampling_text = "uniform positions across available komi; one update block per round"
    elif "komi_schedule" in self_play:
        _line(lines, "Self-play komi × batch weight", ", ".join(
            f"{k} × {w}" for k, w in sorted(self_play["komi_schedule"].items())))
        sampling_text = "uniform positions across available komi"
    elif "board_mix" in self_play:
        from .board_mix import BoardMix
        mix = BoardMix.parse(self_play["board_mix"], games, steps, komi_mix=self_play.get("komi_mix"))
        entries = []
        for key in mix.games:
            board = mix.board(key)
            komi = f" komi={board.komi}" if mix.komi_mix else ""
            entries.append(f"{board.width}×{board.width}{komi} {mix.games[key]} games / {mix.updates[key]} updates")
        size = arena.get("board_size", 9)
        group = "size and komi" if mix.komi_mix else "size"
        sampling_text = ", ".join(entries) + f" (uniform positions per {group}, Arena {size}×{size})"
    if self_play.get("rules") == "mixed":
        sampling_text = "50% chinese / 50% japanese, uniform positions within each profile"
    parent_sampling = _pick(parent_training, "sampling")
    if not offline and parent_sampling and parent_sampling.get("mode") == "policy_surprise":
        label = _pick(parent_training, "arm") or parent_label
        sampling_text += f"; parent {label} trained offline with Policy Surprise {parent_sampling['weight']:g}"
    _line(lines, "Replay sampling", sampling_text)
    lines.extend(["", "Arena:"])
    if not arena_enabled:
        lines.append("Periodic Arena disabled; final comparisons belong to the experiment")
    else:
        if arena_cadence is not None:
            lines.append(f"Arena cadence=every {arena_cadence} generations")
        if arena_reference:
            lines.append(f"Arena reference={arena_reference}")
        if "board_size" in arena:
            size = arena["board_size"]
            _line(lines, "Board", f"{size}×{size}")
        _line(lines, "Games", getattr(arena_config, "games", None))
        _line(lines, "Arena seed", _pick(arena, "master_seed"))
        _line(lines, "MCTS", arena_sims, " sims")
    return "\n".join(lines).rstrip()


def format_arena_started(*, topology: str, evaluation_id: str, candidate: str, reference: str, profile: str, komi: object | None, games: int, simulations: object | None, seed: int, workers: int, contexts: int, batch_cap: int, wait_ms: float) -> str:
    lines = ["ARENA STARTED — GoCube AlphaZero", ""]
    for label, value in (("Topology", topology), ("Evaluation", evaluation_id), ("Candidate", candidate), ("Reference", reference), ("Profile", profile), ("Komi", komi)):
        _line(lines, label, value)
    lines.append("")
    _line(lines, "Games", games)
    _line(lines, "Pairs", games // 2)
    _line(lines, "MCTS", simulations, " sims")
    _line(lines, "Seed", seed)
    lines.append("")
    _line(lines, "Workers", workers)
    _line(lines, "Contexts", contexts)
    _line(lines, "Batch cap", batch_cap)
    _line(lines, "Wait", f"{wait_ms:g}", " ms")
    return "\n".join(lines).rstrip()


def format_action_started(title: str, **fields: object) -> str:
    lines = [f"{title.upper()} — GoCube AlphaZero"]
    for label, value in fields.items():
        _line(lines, label.replace("_", " ").title(), value)
    return "\n".join(lines)


def format_arena_completed(*, topology: str, evaluation_id: str, candidate: str,
                           reference: str, validity: str, wld: tuple[int, int, int],
                           summary: object, execution_code_commit: str | None) -> str:
    data = dict(summary or {})
    telemetry = data.get("telemetry", {})
    lines = ["🟢 ARENA COMPLETED — GoCube AlphaZero", "W/L/D: " + "/".join(map(str, wld)), ""]
    for label, value in (("Topology", topology), ("Evaluation", evaluation_id),
                         ("Candidate", candidate), ("Reference", reference),
                         ("Validity", validity)):
        _line(lines, label, value)
    _line(lines, "Valid games", _pick(data, "valid_games", "games_valid"))
    _line(lines, "Technical games", _pick(telemetry, "technical_games"))
    _line(lines, "Performance", _pick(telemetry, "performance_status"))
    _line(lines, "Execution commit", execution_code_commit)
    return "\n".join(lines)


__all__ = ["format_action_started", "format_arena_started", "format_arena_completed", "format_training_started"]
