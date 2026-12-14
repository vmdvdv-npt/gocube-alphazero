"""Frozen V5 self-play publishes replay generations without creating model checkpoints."""
import json
from itertools import count
import logging
import shutil

import torch

from .. import golden2, run_storage
from ..artifact_catalog import ArtifactCatalog, sha256_file
from ..torus9_pcr import resolve_search_mode
from ..model_factory import shared_board_model, load_model
from ..notifications import create_telegram_dispatcher, operator_event
from ..process_supervision import atomic_write_json
from ..torus9_m137_5ch import MLV_ARCHITECTURE_ID
from ..torus9_adaptation import game_targets, save_torch, selfplay, validate_game
from .board_mix import BoardMix, collection_topology, generate_shard, run_wave
from .contracts import CheckpointRef, EffectiveConfig
from .execution_permit import active_authority, announced_arena
from .production_lineage import ProductionLineage
from .workflow import _WorkflowStopped, current_arena_boundary, operation_boundary


def collect(plan, *, resolver, resume):
    owner = active_authority()
    run_id = plan["run_id"]
    if (owner is None or owner.mode != "generate-only" or owner.run_id != run_id
            or owner.topology != "torus9"):
        raise RuntimeError("generate_only requires a registered workflow")
    parent = resolver.checkpoint(CheckpointRef.from_dict(plan["parent"]))
    source = parent.path
    topology = collection_topology(plan["self_play"]["board_mix"])
    if topology != plan["lineage_topology"]:
        raise ValueError("Collection topology differs from registered plan")
    runs = resolver.runs_root.resolve()
    root = runs / topology / run_storage.ACTIVE / run_id
    if root.resolve() != root or root.name != run_id or not root.is_relative_to(runs):
        raise ValueError("Invalid collection lineage path")
    for base in runs.glob(f"*/{run_storage.ACTIVE}"):
        if (base / run_id).exists() and (base / run_id != root or not resume):
            raise ValueError("Collection lineage already exists")
    if any((base / run_id).exists() for base in runs.glob(f"*/{run_storage.ARCHIVE}")):
        raise ValueError("Cannot resume or replace an archived lineage")

    effective = EffectiveConfig(
        topology=topology, compatibility={"architecture_id": MLV_ARCHITECTURE_ID, "input_channels": 5},
        self_play=plan["self_play"], execution=plan["execution"],
        training={"iterations": plan["iterations"], "optimizer_steps_per_iteration": 0},
        replay={"policy": "frozen-selfplay"},
        extensions={"workflow_id": plan["workflow_id"], "execution_code_commit": owner.code_identity})
    catalog_path = root / "runtime" / "artifact-catalog.json"
    state_path = root / "runtime" / "state.json"
    if any((root / folder).is_symlink() for folder in ("runtime", "metrics", "metadata", "replay")):
        raise ValueError("Collection directories must belong to the lineage")
    if state_path.exists() and not catalog_path.is_file():
        raise ValueError("Missing collection artifact catalog")
    output, resolved = ProductionLineage(runs).prepare(
        topology=topology, lineage_id=run_id, parent=parent, effective_config=effective,
        experiment_id=plan["workflow_id"], arm_id="generate_only")
    catalog = ArtifactCatalog.load(catalog_path, root=output)
    if catalog.payload["lineage_id"] != run_id:
        raise ValueError("Collection catalog owner mismatch")
    provenance = {"parent_checkpoint": parent.ref.to_dict(), "effective_config": resolved.ref.to_dict()}
    state = dict(lineage_id=run_id, topology=topology, parent_checkpoint=parent.ref.to_dict(),
                 effective_config_fingerprint=effective.fingerprint, training_updates=0,
                 last_committed_generation=len(catalog.payload["generations"]))

    def persist(status):
        atomic_write_json(state_path, {**state, "state": status}, strict=True)

    def commit(generation, artifacts, games):
        catalog.register_generation(generation, artifacts, transaction={**provenance, "games": games})
        state.update(last_committed_generation=generation)
        persist("RUNNING")

    persist("RUNNING")
    try:
        sink = create_telegram_dispatcher(output)
        try:
            games = _run(plan, source, provenance, output, sink, catalog, commit)
        finally:
            sink.close()
    except _WorkflowStopped:
        persist(current_arena_boundary().state["state"])
        raise
    except BaseException:
        persist("FAILED")
        raise
    persist("COMPLETED")
    return {"games": games, "training_updates": 0, "topology": topology, "lineage_id": run_id,
            "output": str(output), "effective_config": resolved.ref.to_dict()}


def _identity(root, path):
    return {"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size}


def _run(plan, source, provenance, output, sink, catalog, commit):
    run_id = plan["run_id"]
    owner = active_authority()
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
        report = output / "metrics" / (batch_id + ".json")
        shard = output / "replay" / (batch_id + ".pt")
        metadata = {**provenance, "batch_komi": komi, "board_size": board.width}
        info = dict(profile="generate_only / frozen self-play", candidate=source.name,
                    reference=source.name, games=number, simulations=simulations,
                    referee="golden-2", seed=settings["master_seed"], komi=komi)

        def event(kind, **fields):
            return operator_event(kind, topology=plan["lineage_topology"], owner_type="lineage", owner_id=run_id,
                                  action_id=f"{run_id}:{batch_id}", payload={**info, **fields},
                                  execution_code_commit=owner.code_identity)

        def completed(detail):
            return event("ARENA_COMPLETED", valid_games=detail["games"],
                         evaluation_report=str(shard))

        if report.exists():
            detail = json.loads(report.read_text())
            if (detail["batch"] != batch_id or not shard.is_file()
                    or detail["artifact"] != _identity(output, shard)):
                raise ValueError("Missing or inconsistent committed dataset shard")
            # An interruption between commit and publication must not replay the games.
            fact = completed(detail)
            if sink.store.read_event(fact.event_id) is None:
                sink.publish(fact)
            return detail["games"], detail["artifact"], _identity(output, report)

        with announced_arena(sink, event("ARENA_STARTED")):
            try:
                if shard.exists():
                    saved = torch.load(shard, map_location="cpu", weights_only=True)
                    if (saved["metadata"] != metadata
                            or saved["detail"]["batch"] != batch_id
                            or len(saved["games"]) != saved["detail"]["games"]):
                        raise ValueError("Unexpected dataset shard")
                    detail = saved["detail"]
                else:
                    if shutil.disk_usage(output).free < 10 * 2**30:
                        raise RuntimeError("Dataset collection needs at least 10 GiB free")
                    detail = play(board, offset, number, batch_id, workers, shard, metadata)
                detail["artifact"] = _identity(output, shard)
                atomic_write_json(report, detail, strict=True)
            except Exception as exc:
                try:
                    sink.publish(event("ARENA_FAILED", error_code=type(exc).__name__))
                except Exception:
                    logging.getLogger(__name__).exception("Could not record dataset failure %s", batch_id)
                raise
            sink.publish(completed(detail))
            return detail["games"], detail["artifact"], _identity(output, report)

    def play(board, offset, number, batch_id, workers, shard, metadata):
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
        save_torch(shard, dict(metadata=metadata,
                               detail=detail, games=[g for g, _ in rows], action_traces=[t for _, t in rows]))
        return detail

    total = 0
    for generation in count(1) if plan["iterations"] is None else range(1, plan["iterations"] + 1):
        committed = catalog.payload["generations"].get(str(generation))
        if committed is not None:
            operation_boundary()
            if any(committed["transaction"].get(k) != v for k, v in provenance.items()):
                raise ValueError("Collection generation provenance mismatch")
            catalog.verify(committed["artifact_paths"])
            total += committed["transaction"]["games"]
            continue
        artifacts = []
        games = 0
        for wave in mix.waves():
            operation_boundary()
            actors = {board: shared_board_model(original, board).eval().requires_grad_(False) for _, _, board, _ in wave}
            if any(actor.board != board or any(p.requires_grad for p in actor.parameters())
                   for board, actor in actors.items()):
                raise RuntimeError("Actor is not frozen on the requested board")
            for n, shard, report in run_wave(batch, wave, plan["execution"]["workers"]):
                games += n
                artifacts.extend((shard, report))
        # Only the controller writes the catalog, after all parallel groups have joined.
        commit(generation, artifacts, games)
        total += games
    return total
