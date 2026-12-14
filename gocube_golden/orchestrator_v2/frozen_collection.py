"""Isolated, inference-only V5 self-play collection; never commits a lineage."""
import json
from itertools import count
import logging
import shutil

import torch

from .. import golden2
from ..torus9_pcr import resolve_search_mode
from ..model_factory import shared_board_model, load_model
from ..notifications import create_telegram_dispatcher, operator_event
from ..process_supervision import atomic_write_json
from ..torus9_m137_5ch import MLV_ARCHITECTURE_ID
from ..torus9_adaptation import game_targets, save_torch, selfplay, validate_game
from .board_mix import BoardMix, generate_shard, run_wave
from .contracts import CheckpointRef
from .execution_permit import active_authority, announced_arena
from .workflow import operation_boundary


def collect(plan, *, resolver, resume):
    owner = active_authority()
    run_id = plan["run_id"]
    if (owner is None or owner.mode != "generate-only" or owner.run_id != run_id
            or owner.topology != "torus9"):
        raise RuntimeError("generate_only requires a registered workflow")
    parent = resolver.checkpoint(CheckpointRef.from_dict(plan["parent"]))
    source = parent.path
    output = resolver.runs_root / "torus9" / "datasets" / run_id
    if output.is_symlink() or not output.resolve().is_relative_to(resolver.runs_root.resolve()):
        raise ValueError("Invalid dataset output")
    config = dict(schema="gocube-frozen-selfplay-v1", checkpoint=source.name,
                  checkpoint_sha256=parent.ref.sha256, commit=owner.code_identity,
                  training_updates=0, workflow_id=plan["workflow_id"], iterations=plan["iterations"],
                  self_play=plan["self_play"], execution=plan["execution"])
    manifest = output / "manifest.json"
    if output.exists():
        if not resume or json.loads(manifest.read_text()) != config:
            raise ValueError("Dataset output already exists or differs from registered plan")
    else:
        output.mkdir(parents=True)
        atomic_write_json(manifest, config, strict=True)
    sink = create_telegram_dispatcher(output)
    try:
        return _run(plan, source, config, output, sink)
    finally:
        sink.close()


def _run(plan, source, config, output, sink):
    run_id = plan["run_id"]
    raw = torch.load(source, map_location="cpu", weights_only=True)
    original = load_model(raw, device=plan["execution"]["device"]).eval().requires_grad_(False)
    if original.architecture_id != MLV_ARCHITECTURE_ID:
        raise ValueError("This collection mode requires a V5 source")

    settings = plan["self_play"]
    caps = resolve_search_mode(settings)
    simulations = caps.full_simulations if caps else settings["mcts_simulations"]
    mix = BoardMix.parse(settings["board_mix"], settings["games_per_iteration"], None,
                         referee=golden2.referee_contract(settings["komi"]), komi_mix=settings.get("komi_mix"))

    def batch(item, workers):
        offset, number, board, _ = item
        komi = board.komi
        batch_id = f"shard-g{generation:04d}-{offset:04d}-{board.name}-k{komi}"
        report = output / (batch_id + ".json")
        shard = output / (batch_id + ".pt")
        info = dict(profile="generate_only / frozen self-play", candidate=config["checkpoint"],
                    reference=config["checkpoint"], games=number, simulations=simulations,
                    referee="golden-2", seed=settings["master_seed"], komi=komi)

        def event(kind, **fields):
            return operator_event(kind, topology=board.name, owner_type="workflow", owner_id=run_id,
                                  action_id=f"{run_id}:{batch_id}", payload={**info, **fields},
                                  execution_code_commit=config["commit"])

        def completed(detail):
            return event("ARENA_COMPLETED", valid_games=detail["games"],
                         evaluation_report=str(shard))

        if report.exists():
            detail = json.loads(report.read_text())
            if detail["batch"] != batch_id or not shard.is_file():
                raise ValueError("Missing or inconsistent committed dataset shard")
            # An interruption between commit and publication must not replay the games.
            fact = completed(detail)
            if sink.store.read_event(fact.event_id) is None:
                sink.publish(fact)
            return detail["games"]

        with announced_arena(sink, event("ARENA_STARTED")):
            try:
                if shard.exists():
                    saved = torch.load(shard, map_location="cpu", weights_only=True)
                    if (saved["metadata"] != {**config, "batch_komi": komi, "board_size": board.width}
                            or saved["detail"]["batch"] != batch_id
                            or len(saved["games"]) != saved["detail"]["games"]):
                        raise ValueError("Unexpected dataset shard")
                    detail = saved["detail"]
                else:
                    if shutil.disk_usage(output).free < 10 * 2**30:
                        raise RuntimeError("Dataset collection needs at least 10 GiB free")
                    detail = play(board, offset, number, batch_id, workers, shard)
                atomic_write_json(report, detail, strict=True)
            except Exception as exc:
                try:
                    sink.publish(event("ARENA_FAILED", error_code=type(exc).__name__))
                except Exception:
                    logging.getLogger(__name__).exception("Could not record dataset failure %s", batch_id)
                raise
            sink.publish(completed(detail))
            return detail["games"]

    def play(board, offset, number, batch_id, workers, shard):
        actor = actors[board]
        komi = board.komi
        referee = golden2.referee_contract(komi)

        def progress(done, total):
            print(f"{batch_id} {done}/{total}", flush=True)

        result = generate_shard(selfplay, original, actor, play=settings, run_id=run_id,
                                generation=generation, offset=offset, number=number, checkpoint=source,
                                seed=settings["master_seed"], workers=workers, device=plan["execution"]["device"],
                                referee_options={"referee": referee}, progress=progress)
        rows, diagnostics = [], []
        for r in result.records:
            d = dict(id=r.game_id, moves=len(r.final_action_trace), formal=r.formal_result,
                     technical=r.technical_termination, error=r.error, komi=komi)
            diagnostics.append(d)
            if r.technical_termination or not r.formal_result:
                continue
            g = game_targets(r, board=board)
            if not g:
                continue
            g["komi"] = komi
            validate_game(g, board=board, contract=board.target_fingerprint(referee))
            if g["observation"].shape[1:] != board.observation_shape:
                raise RuntimeError("Unexpected observation shape in collection")
            rows.append((g, list(r.final_action_trace)))
        detail = dict(batch=batch_id, games=len(rows), positions=sum(len(x[0]["z"]) for x in rows),
                      simulations=simulations, records=diagnostics)
        print(json.dumps(detail), flush=True)
        if len(result.records) != number or len(rows) < max(1, (number * 3 + 3) // 4):
            raise RuntimeError(f"Quality gate failed for {batch_id}")
        save_torch(shard, dict(metadata={**config, "batch_komi": komi, "board_size": board.width},
                               detail=detail, games=[g for g, _ in rows], action_traces=[t for _, t in rows]))
        return detail

    total = 0
    for generation in count(1) if plan["iterations"] is None else range(1, plan["iterations"] + 1):
        for wave in mix.waves():
            operation_boundary()
            actors = {board: shared_board_model(original, board).eval().requires_grad_(False) for _, _, board, _ in wave}
            if any(actor.board != board or any(p.requires_grad for p in actor.parameters())
                   for board, actor in actors.items()):
                raise RuntimeError("Actor is not frozen on the requested board")
            total += sum(run_wave(batch, wave, plan["execution"]["workers"]))
    return {"games": total, "training_updates": 0, "output": str(output)}
