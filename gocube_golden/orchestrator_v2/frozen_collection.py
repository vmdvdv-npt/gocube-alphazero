"""Frozen V5 self-play publishes replay generations without creating model checkpoints."""
import json
from pathlib import Path
import sys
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
from ..torus9_m137_5ch import MLV_ARCHITECTURE_ID, COLLECTION_MLV_ARCHITECTURE_IDS
from ..torus9_adaptation import game_targets, save_torch, selfplay, validate_game
from .board_mix import BoardMix, collection_topology, generate_shard, run_wave
from .contracts import CheckpointRef, EffectiveConfig
from .game_policy import require_selfplay_noise
from .execution_permit import active_authority, announced_selfplay
from .production_lineage import ProductionLineage
from .workflow import _WorkflowStopped, current_arena_boundary, operation_boundary


def collect(plan, *, resolver, resume, supervised=False, heartbeat=None, boundary=operation_boundary,
            requested=lambda: False):
    owner = active_authority()
    run_id = plan["run_id"]
    if (owner is None or owner.mode != "generate-only" or owner.run_id != run_id
            or owner.topology != "torus9"):
        raise RuntimeError("generate_only requires a registered workflow")
    external = plan["self_play"].get("external_player")
    require_selfplay_noise(plan["self_play"])
    parent = None if external else resolver.checkpoint(CheckpointRef.from_dict(plan["parent"]))
    source = Path(external["weights"]["path"]) if external else parent.path
    parent_ref = None if external else parent.ref.to_dict()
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

    # New architectures are explicitly pinned by operator compilation.
    # Legacy V5 and external Daoqi plans retain their historical identity.
    architecture = plan.get("architecture_id", MLV_ARCHITECTURE_ID)
    if architecture not in COLLECTION_MLV_ARCHITECTURE_IDS or (external and architecture != MLV_ARCHITECTURE_ID):
        raise ValueError("Invalid frozen collection architecture")
    effective = EffectiveConfig(
        topology=topology, compatibility={"architecture_id": architecture, "input_channels": 5},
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
    provenance = {"parent_checkpoint": parent_ref, **({"external_player": external} if external else {}), "effective_config": resolved.ref.to_dict()}
    state = dict(lineage_id=run_id, topology=topology, parent_checkpoint=parent_ref,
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
        if supervised:
            result = supervise(plan, output, runs, owner)
            if result.get("interrupted"):
                operation_boundary()
                raise RuntimeError("Missing collection control request")
            return result
        sink = create_telegram_dispatcher(output)
        try:
            games = _run(plan, source, provenance, output, sink, catalog, commit, heartbeat, boundary, requested)
        finally:
            sink.close()
    except _Interrupted:
        raise
    except _WorkflowStopped:
        state["last_committed_generation"] = len(ArtifactCatalog.load(catalog_path, root=output).payload["generations"])
        workflow_state = current_arena_boundary().state
        persist(workflow_state["state"])
        request = workflow_state.get("acknowledged_request") or {}
        if workflow_state["state"] == "SOFT_STOPPED" and request.get("operation") == "stop":
            # The controller reaches this point after the collection worker has
            # drained and persisted progress, including in supervised jobs.
            try:
                sink = create_telegram_dispatcher(output)
                try:
                    sink.publish(operator_event(
                        "RUN_STOPPED", topology=topology, owner_type="lineage",
                        owner_id=run_id, action_id="self-play-stop:" + request["id"],
                        payload={"reason": "Self-play soft-stopped. Collection progress saved."},
                        execution_code_commit=owner.code_identity,
                    ))
                finally:
                    sink.close()
            except (OSError, RuntimeError, ValueError):
                logging.getLogger(__name__).exception("Could not enqueue self-play stop for %s", run_id)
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


def generation_komi(settings, generation):
    cycle = settings.get("komi_cycle")
    return cycle[(generation - 1) % len(cycle)] if cycle else settings["komi"]


def quota_end(settings, start, iterations):
    """Last original generation in the next homogeneous continuous queue."""
    komi = generation_komi(settings, start)
    cycle = settings.get("komi_cycle")
    # A job with no end and no komi change has no finite aggregate quota.
    # Bound lookahead to one configured cycle; never consume an infinite iterator.
    period = len(cycle or (komi,))
    stop = (iterations if iterations is not None else
            ((start - 1) // period + 1) * period if not cycle or all(k == komi for k in cycle)
            else start + period - 1)
    end = start
    while end < stop and generation_komi(settings, end + 1) == komi:
        end += 1
    return end


def generation_mix(settings, generation):
    komi = generation_komi(settings, generation)
    return BoardMix.parse(settings["board_mix"], settings["games_per_iteration"], None,
                          referee=golden2.referee_contract(komi), komi_mix=settings.get("komi_mix"),
                          mcts_mix=settings.get("mcts_mix"))


def _run(plan, source, provenance, output, sink, catalog, commit, heartbeat, boundary, requested):
    run_id = plan["run_id"]
    owner = active_authority()
    external = plan["self_play"].get("external_player")
    if external:
        from tools.arena_daoqi import DaoqiPlayer
        original = DaoqiPlayer.verify(external)
    else:
        raw = torch.load(source, map_location="cpu", weights_only=True)
        original = load_model(raw, device=plan["execution"]["device"]).eval().requires_grad_(False)
        if original.architecture_id != plan.get("architecture_id", MLV_ARCHITECTURE_ID):
            raise ValueError("Frozen collection architecture differs from the bound checkpoint")

    settings = plan["self_play"]
    caps = resolve_search_mode(settings)
    external_pcr = bool(external and caps)
    if "collection_queue" in settings:
        from .collection_queue import finish_pending_quota, run_queue
        finish_pending_quota(output, sink, commit, _identity, catalog.payload["generations"])

    def batch(item, workers):
        offset, number, board, _ = item
        komi = board.komi
        simulations = caps.full_simulations if caps else mix.shard_budgets[offset] or settings["mcts_simulations"]
        batch_id = f"shard-g{generation:04d}-{offset:04d}-{board.name}-k{komi}"
        report = output / "metrics" / (batch_id + ".json")
        shard = output / "replay" / (batch_id + ".pt")
        metadata = {**provenance, "batch_komi": komi, "board_size": board.width}
        if mix.mcts_mix:
            metadata["mcts_simulations"] = simulations
        if external_pcr:
            metadata.update(search_mode="pcr", pcr=dict(settings["pcr"]), replay_positions="all",
                            budget_semantics="new-child-visits-plus-inherited")
        info = dict(generate_only=True, model=original.name if external else source.name,
                    board_size=board.width, root_noise=True, dirichlet_epsilon=0.25,
                    temperature_until_ply=8, games=number, simulations=simulations,
                    **({"cheap_simulations": caps.cheap_simulations} if caps else {}),
                    referee="golden-2", seed=settings["master_seed"], komi=komi)

        def event(kind, **fields):
            if not external:
                from ..inference_queue import inference_selection
                from ..torus9_five_channel_training import inference_settings
                cfg = inference_settings(plan["execution"], workers=workers)
                fields["inference"] = inference_selection(plan["execution"], mode="collection",
                    contexts=min(number, cfg["total_active_contexts"] or workers * plan["execution"].get("active_games_per_worker", 4)),
                    batch_cap=cfg["inference_batch_cap"])
            return operator_event(kind, topology=plan["lineage_topology"], owner_type="lineage", owner_id=run_id,
                                  action_id=f"{run_id}:{batch_id}", payload={**info, **fields},
                                  execution_code_commit=owner.code_identity)

        def completed(detail):
            return event("SELF_PLAY_COMPLETED", valid_games=detail["games"],
                         positions=detail["positions"], replay=str(shard))

        if report.exists():
            detail = json.loads(report.read_text())
            if (detail["batch"] != batch_id or not shard.is_file()
                    or (mix.mcts_mix and detail["simulations"] != simulations)
                    or detail["artifact"] != _identity(output, shard)):
                raise ValueError("Missing or inconsistent committed dataset shard")
            # An interruption between commit and publication must not replay the games.
            fact = completed(detail)
            if sink.store.read_event(fact.event_id) is None:
                sink.publish(fact)
            return detail["games"], detail["artifact"], _identity(output, report)

        with announced_selfplay(sink, event("SELF_PLAY_STARTED")):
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
                    sink.publish(event("SELF_PLAY_FAILED", error_code=type(exc).__name__))
                except Exception:
                    logging.getLogger(__name__).exception("Could not record dataset failure %s", batch_id)
                raise
            sink.publish(completed(detail))
            return detail["games"], detail["artifact"], _identity(output, report)

    def play(board, offset, number, batch_id, workers, shard, metadata):
        actor = actors[board]
        budget = metadata.get("mcts_simulations")
        search = {"mcts_simulations": budget} if budget else {}
        komi = board.komi
        referee = golden2.referee_contract(komi)

        def progress(done, total):
            if heartbeat:
                heartbeat.mark(batch_id, done, total)
            print(f"{batch_id} {done}/{total}", flush=True)

        engine = selfplay
        if external:
            from functools import partial
            from .daoqi_collection import play_games
            engine = partial(play_games, root_noise=settings["root_noise"],
                             log_dir=output / "runtime/daoqi" / batch_id)
        from ..torus9_five_channel_training import inference_settings
        execution = ({} if external else {
            **inference_settings(plan["execution"], workers=workers),
            "active_games_per_worker": plan["execution"].get("active_games_per_worker", 4)})
        result = generate_shard(engine, original, actor, play=settings, run_id=run_id,
                                generation=generation, offset=offset, number=number, checkpoint=source, budget=budget,
                                seed=settings["master_seed"], workers=workers, device=plan["execution"]["device"],
                                referee_options={"referee": referee}, progress=progress, **execution)
        rows, diagnostics = [], []
        for r in result.records:
            d = dict(id=r.game_id, moves=len(r.final_action_trace), formal=r.formal_result,
                     technical=r.technical_termination, error=r.error, komi=komi, **search)
            if external and settings.get("tree_reuse"):
                d.update(reused_root_positions=sum(pos.reused_root is True for pos in r.positions),
                         inherited_child_visits=sum(pos.inherited_visits or 0 for pos in r.positions))
            diagnostics.append(d)
            if r.technical_termination or not r.formal_result:
                continue
            g = game_targets(r, board=board, **({"actual_search_budget": True}
                            if external and settings.get("tree_reuse") else {}),
                             **({"include_cheap": True} if external_pcr else {}))
            if not g:
                if external_pcr:
                    raise RuntimeError("Formal Daoqi PCR game has no learner positions")
                continue
            if external_pcr:
                requested = torch.tensor([pos.search_simulations for pos in r.positions], dtype=torch.long)
                # Recheck against the canonical per-game/move RNG rather than
                # trusting inference or the saved metadata to label a budget.
                expected = [caps.full_simulations if caps.mode(r.game_seed, ply) == "full"
                            else caps.cheap_simulations for ply in range(1, len(r.final_action_trace) + 1)]
                if (requested.tolist() != expected or not torch.equal(requested, g["new_simulations"])
                        or len(g["z"]) != len(r.final_action_trace)):
                    raise RuntimeError("Daoqi PCR targets did not preserve all requested new child visits")
                g["requested_new_simulations"] = requested
                d.update(positions_by_new_simulations={str(cap): expected.count(cap)
                         for cap in (caps.cheap_simulations, caps.full_simulations)})
            g.update(komi=komi, **search)
            validate_game(g, board=board, contract=board.target_fingerprint(referee))
            if g["observation"].shape[1:] != board.observation_shape:
                raise RuntimeError("Unexpected observation shape in collection")
            rows.append((g, list(r.final_action_trace)))
        detail = dict(batch=batch_id, games=len(rows), positions=sum(len(x[0]["z"]) for x in rows),
                      simulations=budget or (caps.full_simulations if caps else settings["mcts_simulations"]), records=diagnostics)
        if external and settings.get("tree_reuse"):
            detail.update(tree_reuse=True, budget_semantics=("new-child-visits-plus-inherited"
                          if external_pcr else "fixed-total-root-visits"),
                          reused_root_positions=sum(d["reused_root_positions"] for d in diagnostics),
                          inherited_child_visits=sum(d["inherited_child_visits"] for d in diagnostics))
        if external_pcr:
            detail.update(search_mode="pcr", pcr=dict(settings["pcr"]), replay_positions="all",
                          positions_by_new_simulations={
                              str(cap): sum(d.get("positions_by_new_simulations", {}).get(str(cap), 0)
                                            for d in diagnostics)
                              for cap in (caps.cheap_simulations, caps.full_simulations)})
        print(json.dumps(detail), flush=True)
        if len(result.records) != number or len(rows) < max(1, (number * 3 + 3) // 4):
            raise RuntimeError(f"Quality gate failed for {batch_id}")
        save_torch(shard, dict(metadata=metadata,
                               detail=detail, games=[g for g, _ in rows], action_traces=[t for _, t in rows]))
        return detail

    total = 0
    next_generation = 1
    for generation in count(1) if plan["iterations"] is None else range(1, plan["iterations"] + 1):
        if generation < next_generation:
            continue
        committed = catalog.payload["generations"].get(str(generation))
        if committed is not None:
            boundary()
            if any(committed["transaction"].get(k) != v for k, v in provenance.items()):
                raise ValueError("Collection generation provenance mismatch")
            catalog.verify(committed["artifact_paths"])
            total += committed["transaction"]["games"]
            continue
        artifacts = []
        games = 0
        mix = generation_mix(settings, generation)
        if "collection_queue" in settings:
            boundary()
            board = mix.board("9")
            actor = shared_board_model(original, board).eval().requires_grad_(False)
            if actor.board != board or any(p.requires_grad for p in actor.parameters()):
                raise RuntimeError("Actor is not frozen on the requested board")
            end = (quota_end(settings, generation, plan["iterations"])
                   if settings["collection_queue"]["mode"] == "continuous" else generation)
            if any(str(g) in catalog.payload["generations"] for g in range(generation + 1, end + 1)):
                raise ValueError("Collection catalog contains a gap in the planned quota")
            total += run_queue(plan, generation, mix, original, actor, source, provenance, output,
                               sink, heartbeat, boundary, requested, commit, _identity, quota_end=end)
            next_generation = end + 1
            if heartbeat:
                heartbeat.mark("generation", end, plan["iterations"])
            boundary()
            continue
        for wave in mix.waves():
            boundary()
            if external:
                from .daoqi_collection import ExternalBoard
                actors = {board: ExternalBoard(board) for _, _, board, _ in wave}
            else:
                actors = {board: shared_board_model(original, board).eval().requires_grad_(False) for _, _, board, _ in wave}
            if not external and any(actor.board != board or any(p.requires_grad for p in actor.parameters())
                   for board, actor in actors.items()):
                raise RuntimeError("Actor is not frozen on the requested board")
            for n, shard, report in run_wave(batch, wave, plan["execution"]["workers"]):
                games += n
                artifacts.extend((shard, report))
        # Only the controller writes the catalog, after all parallel groups have joined.
        commit(generation, artifacts, games)
        if heartbeat:
            heartbeat.mark("generation", generation, plan["iterations"])
        total += games
    return total


def supervise(plan, output, runs, owner):
    from .production_generation import launch_signed_worker
    from .immutable_runtime import ImmutableRuntimeManager
    from .supervisor import SupervisorV2
    from ..provenance import sha256_fingerprint

    runtime = ImmutableRuntimeManager(Path(__file__).resolve().parents[2]).ensure(owner.code_identity)
    request = {"plan": plan, "runs": str(runs), "commit": runtime.commit}
    path = output / "runtime/requests/collection.json"
    result = output / "runtime/results/collection.json"
    token = sha256_fingerprint(request)
    if path.exists() and json.loads(path.read_text()) != request:
        raise ValueError("Collection request changed")
    atomic_write_json(path, request, strict=True)
    command = [sys.executable, "-m", "gocube_golden.orchestrator_v2.frozen_collection", str(path), token]
    heartbeat = output / "runtime/heartbeats/collection.json"

    def launch(child):
        result.unlink(missing_ok=True)
        return launch_signed_worker(command=command, runtime=runtime, output=output,
                                    run_id=owner.run_id, attempt=child.attempt, action="collection")

    supervisor = SupervisorV2(output, execution_id=owner.run_id + ":collection",
                              liveness_path=heartbeat, progress_path=heartbeat, launcher=launch,
                              wait_for_descendants=True, command=command, cwd=runtime.path)
    outcome = supervisor.run_once()
    if not outcome.success:
        raise RuntimeError(f"Collection worker stopped: {outcome.reason}")
    saved = json.loads(result.read_text())
    if saved["request"] != token:
        raise ValueError("Collection worker result mismatch")
    return saved["result"]


class _Interrupted(BaseException):
    pass


def worker(path, token):
    from .execution_permit import require_child_execution_permit, _AUTHORITY, OrchestratorAuthority
    from .immutable_runtime import validate_runtime_head
    from .artifact_resolver import ArtifactResolver
    from .workflow import pending_control
    from ..torus9_five_channel_training import TrainingHeartbeat
    from ..provenance import sha256_fingerprint

    permit = require_child_execution_permit(__name__, action_type="collection", topology="torus9")
    request = json.loads(path.read_text())
    plan = request["plan"]
    runs = Path(request["runs"])
    output = runs / plan["lineage_topology"] / "active" / plan["run_id"]
    if (sha256_fingerprint(request) != token or request["commit"] != permit["code_identity"]
            or plan["run_id"] != permit["run_id"] or path != output / "runtime/requests/collection.json"):
        raise ValueError("Collection worker identity mismatch")
    validate_runtime_head(Path.cwd(), request["commit"])
    workflow = runs / "torus9/orchestration/workflows" / plan["workflow_id"]

    def requested():
        return bool(pending_control(workflow, json.loads((workflow / "state.json").read_text())))

    def boundary():
        if requested():
            raise _Interrupted()

    heartbeat = TrainingHeartbeat(output / "runtime/heartbeats/collection.json", 0)
    heartbeat.start()
    scope = _AUTHORITY.set(OrchestratorAuthority(permit["launch_id"], "generate-only", "torus9",
                                                 plan["run_id"], request["commit"]))
    try:
        try:
            result = collect(plan, resolver=ArtifactResolver(runs), resume=True,
                             heartbeat=heartbeat, boundary=boundary, requested=requested)
        except _Interrupted:
            result = {"interrupted": True}
        atomic_write_json(output / "runtime/results/collection.json",
                          {"request": token, "result": result}, strict=True)
    finally:
        _AUTHORITY.reset(scope)
        heartbeat.close()


if __name__ == "__main__":
    worker(Path(sys.argv[1]), sys.argv[2])
