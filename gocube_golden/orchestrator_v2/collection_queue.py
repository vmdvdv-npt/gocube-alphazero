"""Homogeneous frozen collection: one replenished queue, independent storage boundaries."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import shutil
import time

import torch

from .. import golden2
from ..notifications import operator_event
from ..process_supervision import atomic_write_json
from ..provenance import file_sha256
from ..selfplay_engine import BatchSuspended
from ..torus9_adaptation import game_targets, save_torch, selfplay, validate_game
from ..torus9_selfplay import torus9_game_seed
from .board_mix import game_identity, generate_shard
from .execution_permit import active_authority, announced_selfplay
from ..inference_queue import inference_selection, graph_facts


class QueueJournal:
    """One atomic per-attempt result until the generation transaction commits.

    Logical slots belong to the original 128-row shard ranges. A technical
    game uses up an attempt, never a slot. Replacements are numbered above
    the original range, independently of the order in which games finish.
    """
    def __init__(self, output, plan, generation, board, provenance, source):
        self.tag = f"g{generation:04d}"
        self.root = output / "runtime/queue" / self.tag
        if self.root.resolve() != self.root:
            raise ValueError("Unsafe queue directory")
        self.root.mkdir(parents=True, exist_ok=True)
        self.plan = plan
        self.generation = generation
        self.board = board
        self.play = plan["self_play"]
        self.count = self.play["games_per_iteration"]
        self.referee = golden2.referee_contract(board.komi)
        self.metadata = {**provenance, "batch_komi": board.komi, "board_size": board.width}
        self.actor_hash = file_sha256(source)
        self.valid = {}
        self.failed = {}
        self.paths = []
        for path in sorted(self.root.glob("*.pt"), key=lambda p: int(p.stem)):
            index = int(path.stem)
            if path != self.path(index) or path.is_symlink():
                raise ValueError("Unsafe pending game")
            self.accept(index, torch.load(path, map_location="cpu", weights_only=True), restore=True)

    def path(self, index):
        return self.root / f"{index:06d}.pt"

    def identity(self, index):
        return game_identity(self.plan["run_id"], self.generation, index)

    def seed(self, index):
        return torus9_game_seed(self.play["master_seed"], self.plan["run_id"], self.identity(index))

    def pending(self, slots):
        return [slot + self.count * len(self.failed.get(slot, ())) for slot in slots if slot not in self.valid]

    def store(self, index, record):
        if (record.game_id != self.identity(index) or record.game_seed != self.seed(index)
                or record.checkpoint_artifact_hash != self.actor_hash or record.referee != self.referee):
            raise ValueError("Game identity, actor, seed or referee drift")
        game = None
        if not record.technical_termination and record.formal_result:
            if any(p.search_simulations != self.play["mcts_simulations"] or p.search_mode != "fixed"
                   or not p.training_eligible for p in record.positions):
                raise ValueError("Fixed MCTS budget mismatch")
            game = game_targets(record, board=self.board)
            if game is not None:
                game["komi"] = self.board.komi
        diagnostic = dict(id=record.game_id, moves=len(record.final_action_trace), formal=record.formal_result,
                          technical=record.technical_termination, error=record.error, komi=self.board.komi)
        self.accept(index, dict(metadata=self.metadata, seed=record.game_seed, diagnostic=diagnostic,
                                game=game, trace=list(record.final_action_trace)), restore=False)

    def accept(self, index, item, *, restore):
        slot = index % self.count
        diagnostic, game = item["diagnostic"], item["game"]
        if (self.pending([slot]) != [index] or item["metadata"] != self.metadata
                or item["seed"] != self.seed(index) or diagnostic["id"] != self.identity(index)
                or diagnostic["komi"] != self.board.komi or diagnostic["moves"] != len(item["trace"])):
            raise ValueError("Duplicate or inconsistent pending game")
        if game is not None:
            if (game["game_id"] != diagnostic["id"] or game["actor_artifact"] != self.actor_hash
                    or game["komi"] != self.board.komi or not diagnostic["formal"] or diagnostic["technical"]):
                raise ValueError("Inconsistent pending game targets")
            validate_game(game, board=self.board, contract=self.board.target_fingerprint(self.referee))
        path = self.path(index)
        if not restore:
            if path.exists() or path.is_symlink():
                raise ValueError("Duplicate pending game")
            save_torch(path, item)
        self.paths.append(path)
        if game is None:
            self.failed.setdefault(slot, []).append(diagnostic)
        else:
            self.valid[slot] = (path, diagnostic["id"], item["seed"])

    def publish(self, mix, output, identity):
        """Same replay keys, stable offsets and row order as the legacy generator."""
        artifacts, positions = [], 0
        for offset, n, board, _ in mix.shards():
            batch = f"shard-{self.tag}-{offset:04d}-{board.name}-k{board.komi}"
            shard = output / "replay" / (batch + ".pt")
            report = output / "metrics" / (batch + ".json")
            slots = range(offset, offset + n)
            rows = [torch.load(self.valid[i][0], map_location="cpu", weights_only=True) for i in slots]
            games = [r["game"] for r in rows]
            traces = [r["trace"] for r in rows]
            diagnostics = [d for i in slots for d in self.failed.get(i, [])] + [r["diagnostic"] for r in rows]
            detail = dict(batch=batch, games=n, positions=sum(len(g["z"]) for g in games),
                          simulations=self.play["mcts_simulations"], records=diagnostics)
            positions += detail["positions"]
            if shard.is_symlink() or report.is_symlink() or (report.exists() and not shard.exists()):
                raise ValueError("Inconsistent collection artifacts")
            if not shard.exists():
                save_torch(shard, dict(metadata=self.metadata, detail=detail, games=games, action_traces=traces))
            else:
                data = torch.load(shard, map_location="cpu", weights_only=True)
                if (data["metadata"] != self.metadata or data["detail"] != detail
                        or data["action_traces"] != traces or len(data["games"]) != n):
                    raise ValueError("Inconsistent saved collection shard")
                for a, b in zip(data["games"], games):
                    if a.keys() != b.keys() or any(not torch.equal(a[k], v) if torch.is_tensor(v)
                                                   else a[k] != v for k, v in b.items()):
                        raise ValueError("Saved game differs from staging")
            detail["artifact"] = identity(output, shard)
            if not report.exists():
                atomic_write_json(report, detail, strict=True)
            elif json.loads(report.read_text()) != detail:
                raise ValueError("Inconsistent collection report")
            artifacts.extend([detail["artifact"], identity(output, report)])
        return artifacts, positions


class Tail:
    """Time with unfilled slots after the queue runs out, excluding worker teardown."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.previous = capacity
        self.last = None
        self.seconds = self.idle_slot_seconds = 0.0

    def observe(self, active):
        now = time.perf_counter()
        if self.previous < self.capacity:
            elapsed = now - self.last
            self.seconds += elapsed
            self.idle_slot_seconds += (self.capacity - self.previous) * elapsed
        self.previous = active
        self.last = now


def run_queue(plan, generation, mix, original, actor, source, provenance, output,
              sink, heartbeat, boundary, requested, commit, identity):
    workers = plan["execution"]["workers"]
    play = plan["self_play"]
    options = play["collection_queue"]
    mode, capacity, gpu = options["mode"], options["active_games"], options["gpu_batch_cap"]
    groups = mix.collection_groups(mode)
    journal = QueueJournal(output, plan, generation, actor.board, provenance, source)
    n, tag = journal.count, journal.tag
    initial = len(journal.valid)
    resumed = bool(journal.paths)
    first = next((len(p) for group in groups if (p := journal.pending(group))), 0)
    common = dict(generate_only=True, model=source.name, board_size=actor.board.width, root_noise=True,
                  dirichlet_epsilon=0.25, temperature_until_ply=8, games=n, planned_games=n,
                  simulations=play["mcts_simulations"], referee="golden-2", seed=play["master_seed"],
                  komi=actor.board.komi, gpu_batch_cap=gpu, queue_mode=mode)
    owner = active_authority()
    action = f"{plan['run_id']}:{tag}-k{actor.board.komi}"

    def event(phase, active, **fields):
        graph = graph_facts(counts for run in runs for counts in (run.get("cuda_graph_outcomes") or {}).values())
        infer = inference_selection(plan["execution"], mode="collection", contexts=min(capacity, n),
                                   batch_cap=gpu, continuous=mode=="continuous",
                                   observed_graph=graph if phase == "COMPLETED" else None)
        return operator_event("SELF_PLAY_" + phase, topology=plan["lineage_topology"],
                              owner_type="lineage", owner_id=plan["run_id"],
                              action_id=action + (f":from-{len(journal.paths)}" if phase == "STARTED" else ""),
                              payload=dict(common, active_games=active, saved_games=len(journal.valid), inference=infer, **fields),
                              execution_code_commit=owner.code_identity)

    if shutil.disk_usage(output).free < 10 * 2**30:
        raise RuntimeError("Dataset collection needs at least 10 GiB free")
    runs = []
    start = last = None

    def process(indices):
        nonlocal last
        lookup = {journal.identity(i): i for i in indices}
        tail = Tail(min(capacity, len(indices)))
        futures = deque()

        def save(index, record, active):
            journal.store(index, record)
            done = len(journal.valid)
            progress = dict(planned=n, active=active, saved=done, attempts=len(journal.paths),
                            komi=actor.board.komi, mode=mode, generation=generation)
            atomic_write_json(journal.root / "progress.json", progress, strict=True)
            if heartbeat:
                heartbeat.mark(f"queue-{tag} active={active}", done, n)
            print(json.dumps(progress), flush=True)

        def completed(record, active):
            tail.observe(active)
            index = lookup.pop(record.game_id)
            while futures and (len(futures) >= 16 or futures[0].done()):
                futures.popleft().result()
            futures.append(writer.submit(save, index, record, active))

        # Refill happens in the engine before this callback. Validation and
        # fsync run on a single writer, not the inference or scheduling thread.
        with ThreadPoolExecutor(max_workers=1) as writer:
            try:
                result = generate_shard(
                    selfplay, original, actor, play=play, run_id=plan["run_id"],
                    generation=generation, offset=indices[0], number=len(indices), game_indices=indices,
                    checkpoint=source, seed=play["master_seed"], workers=workers,
                    device=plan["execution"]["device"], referee_options={"referee": journal.referee},
                    active_games_per_worker=(capacity + workers - 1) // workers,
                    total_active_contexts=capacity, inference_batch_cap=gpu,
                    inference_batch_wait_ms=plan["execution"].get("inference_batch_wait_ms", 1.0),
                    prefetch_batches=plan["execution"].get("prefetch_batches", False),
                    prefetch_h2d=plan["execution"].get("prefetch_h2d", False),
                    overlap_delivery=plan["execution"].get("overlap_delivery", False),
                    inference_device_timing=plan["execution"].get("inference_device_timing", False),
                    cuda_graphs=(False if plan["execution"].get("inference_profile") == "baseline" else plan["execution"].get("cuda_graphs")),
                    on_record=completed, drain_requested=requested, retain_records=False)
            except BatchSuspended:
                for future in futures:
                    future.result()
                boundary()
                raise RuntimeError("Collection drained without a control request")
            for future in futures:
                future.result()
        if lookup or result.telemetry["games_completed"] != len(indices):
            raise RuntimeError("Missing self-play completions")
        last = tail.last
        telemetry = result.telemetry
        runs.append(dict(attempts=len(indices), tail_seconds=tail.seconds,
                         idle_slot_seconds=tail.idle_slot_seconds,
                         peak_active=telemetry["peak_concurrent_search_contexts"],
                         gpu_batch_cap=telemetry["inference_batch_cap"],
                         engine_seconds=telemetry["wall_time_sec"],
                         moves_per_second=telemetry.get("moves_per_sec"),
                         search_simulations_per_second=telemetry.get("search_simulations_per_second"),
                         inference_rows_per_second=telemetry.get("inference_rows_per_sec"),
                         inference_timing=telemetry.get("inference_timing_split"),
                         batch_histogram=telemetry.get("batch_histogram"),
                         cuda_graph_outcomes=telemetry.get("cuda_graph_outcomes_by_rows")))

    try:
        if first:
            with announced_selfplay(sink, event("STARTED", min(capacity, first))):
                start = time.perf_counter()
                for group in groups:
                    while indices := journal.pending(group):
                        boundary()
                        if max(indices) >= 4 * n:
                            raise RuntimeError("Repeated technical games: refusing to change komi")
                        process(indices)
        if len(journal.valid) != n:
            raise RuntimeError("Incomplete frozen collection")
        artifacts, positions = journal.publish(mix, output, identity)
        elapsed = last - start if start is not None else 0.0
        metrics = dict(common, resumed=resumed, active_limit=capacity, actor_sha256=journal.actor_hash,
                       game_seeds={game_id: seed for _, game_id, seed in journal.valid.values()},
                       initial_valid=initial, valid_games=n, engine_calls=runs,
                       last_valid_seconds=elapsed, games_per_hour=(n - initial) * 3600 / elapsed if elapsed else None,
                       tail_seconds=sum(r["tail_seconds"] for r in runs),
                       idle_slot_seconds=sum(r["idle_slot_seconds"] for r in runs))
        report = output / "metrics" / f"queue-{tag}.json"
        if not report.exists():
            atomic_write_json(report, metrics, strict=True)
        artifacts.append(identity(output, report))
        sink.publish(event("COMPLETED", 0, valid_games=n, positions=positions, replay=str(output / "replay")))
        commit(generation, artifacts, n)
    except Exception as exc:
        try:
            sink.publish(event("FAILED", 0, error_code=type(exc).__name__))
        except Exception:
            logging.getLogger(__name__).exception("Could not publish collection failure")
        raise
    # Only the private staging copies can be removed after the catalog commit.
    for path in journal.paths:
        path.unlink(missing_ok=True)
    return n
