"""Isolated, inference-only Torus16 self-play collection; never commits a lineage."""
import json
from itertools import count
import logging
import shutil

import torch

from .. import gns, golden2
from ..board_spec import BoardSpec
from ..model_factory import inference_board_model, load_model
from ..notifications import create_telegram_dispatcher, operator_event
from ..process_supervision import atomic_write_json
from ..torus9_m137_5ch import MLV_ARCHITECTURE_ID
from ..torus9_adaptation import game_targets, save_torch, selfplay, validate_game
from .contracts import CheckpointRef
from .execution_permit import active_authority, announced_arena
from .workflow import operation_boundary


def collect(plan, *, resolver, resume):
    owner = active_authority()
    run_id = plan["run_id"]
    if (owner is None or owner.mode != "dataset-only" or owner.run_id != run_id
            or owner.topology != "torus16"):
        raise RuntimeError("dataset_only requires a registered workflow")
    parent = resolver.checkpoint(CheckpointRef.from_dict(plan["parent"]))
    source = parent.path
    output = resolver.runs_root / "torus16" / "datasets" / run_id
    if output.is_symlink() or not output.resolve().is_relative_to(resolver.runs_root.resolve()):
        raise ValueError("Invalid dataset output")
    config = dict(schema="gocube-torus16-dataset-v1", board_size=16, topology="torus16",
                  checkpoint=source.name, checkpoint_sha256=parent.ref.sha256, seed=plan["seed"],
                  commit=owner.code_identity, referee="golden-2", backend=gns.BACKEND,
                  simulation_budget=128, training_updates=0, shards=plan["shards"],
                  workflow_id=plan["workflow_id"])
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
    original = load_model(raw, metadata=raw["metadata"]).eval().requires_grad_(False)
    if original.architecture_id != MLV_ARCHITECTURE_ID:
        raise ValueError("This collection mode requires a V5 source")

    def batch(komi, number, simulations, label):
        operation_boundary()
        batch_id = f"{label}-k{str(komi).replace('.', 'p')}"
        report = output / (batch_id + ".json")
        shard = output / (batch_id + ".pt")
        info = dict(profile="dataset_only / frozen self-play", candidate=config["checkpoint"],
                    reference=config["checkpoint"], games=number, simulations=simulations,
                    referee="golden-2", seed=plan["seed"], komi=komi)

        def event(kind, **fields):
            return operator_event(kind, topology="torus16", owner_type="workflow", owner_id=run_id,
                                  action_id=f"{run_id}:{batch_id}", payload={**info, **fields},
                                  execution_code_commit=config["commit"])

        def completed(detail):
            return event("ARENA_COMPLETED", valid_games=detail["games"],
                         evaluation_report=str(shard if label != "pilot" else report))

        if report.exists():
            detail = json.loads(report.read_text())
            if detail["batch"] != batch_id or (label != "pilot" and not shard.is_file()):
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
                    if (label == "pilot" or saved["metadata"] != {**config, "batch_komi": komi}
                            or saved["detail"]["batch"] != batch_id
                            or len(saved["games"]) != saved["detail"]["games"]):
                        raise ValueError("Unexpected dataset shard")
                    detail = saved["detail"]
                else:
                    if shutil.disk_usage(output).free < 10 * 2**30:
                        raise RuntimeError("Dataset collection needs at least 10 GiB free")
                    detail = play(komi, number, simulations, batch_id, shard if label != "pilot" else None)
                atomic_write_json(report, detail, strict=True)
            except Exception as exc:
                try:
                    sink.publish(event("ARENA_FAILED", error_code=type(exc).__name__))
                except Exception:
                    logging.getLogger(__name__).exception("Could not record dataset failure %s", batch_id)
                raise
            sink.publish(completed(detail))
            return detail["games"]

    def play(komi, number, simulations, batch_id, shard):
        board = BoardSpec(16, 16, komi)
        actor = inference_board_model(original, board)
        if actor.board != board or any(p.requires_grad for p in actor.parameters()):
            raise RuntimeError("Actor is not frozen on the requested board")
        referee = golden2.referee_contract(komi)

        def progress(done, total):
            print(f"{batch_id} {done}/{total}", flush=True)

        result = selfplay(actor, checkpoint=source, run_id=run_id,
                          ids=[f"{batch_id}-{i:03d}" for i in range(number)],
                          seed=plan["seed"], workers=min(6, number), simulations=simulations,
                          tree_reuse=True, referee=referee, search_backend=gns.BACKEND,
                          progress=progress)
        rows, diagnostics = [], []
        for r in result.records:
            d = dict(id=r.game_id, moves=len(r.final_action_trace), formal=r.formal_result,
                     technical=r.technical_termination, error=r.error, komi=komi)
            diagnostics.append(d)
            if r.technical_termination or not r.formal_result:
                continue
            g = game_targets(r, board=board)
            if not g or d["moves"] < 40:
                continue
            g["komi"] = komi
            validate_game(g, board=board, contract=board.target_fingerprint(referee))
            if g["observation"].shape[1:] != (5, 256):
                raise RuntimeError("Non-Torus16 game in collection")
            rows.append((g, list(r.final_action_trace)))
        detail = dict(batch=batch_id, games=len(rows), positions=sum(len(x[0]["z"]) for x in rows),
                      simulations=simulations, records=diagnostics)
        print(json.dumps(detail), flush=True)
        if len(result.records) != number or len(rows) < max(1, (number * 3 + 3) // 4):
            raise RuntimeError(f"Quality gate failed for {batch_id}")
        if shard is not None:
            save_torch(shard, dict(metadata={**config, "batch_komi": komi}, detail=detail,
                                   games=[g for g, _ in rows], action_traces=[t for _, t in rows]))
        return detail

    batch(5.5, 4, 32, "pilot")
    total = 0
    head = [(5.5, 12), (4.5, 6), (6.5, 6), (2.5, 2), (1.5, 1),
            (5.5, 12), (3.5, 4), (4.5, 6), (6.5, 6),
            (5.5, 12), (4.5, 5), (6.5, 5), (5.5, 14), (4.5, 4), (6.5, 5)]
    cycle = head + [(11-k if k in (4.5, 6.5) else k, n) for k, n in head]
    for i in count() if plan["shards"] is None else range(plan["shards"]):
        komi, number = cycle[i % len(cycle)]
        total += batch(komi, number, 128, f"shard-{i:03d}")
    return {"games": total, "training_updates": 0, "output": str(output)}
