"""Homogeneous frozen collection: one replenished queue, independent storage boundaries."""
from collections import Counter, deque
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
from ..torus9_pcr import resolve_search_mode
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
    def __init__(self, output, plan, generation, board, provenance, source, *, read_only=False):
        self.tag = f"g{generation:04d}"
        self.root = output / "runtime/queue" / self.tag
        if self.root.resolve() != self.root:
            raise ValueError("Unsafe queue directory")
        if not read_only:
            self.root.mkdir(parents=True, exist_ok=True)
        elif not self.root.is_dir():
            raise ValueError("Missing staged collection generation")
        self.plan = plan
        self.generation = generation
        self.board = board
        self.play = plan["self_play"]
        self.caps = resolve_search_mode(self.play)
        self.all_positions = self.play.get("collection_queue", {}).get("replay_positions") == "all"
        self.totals = Counter()
        self.search = {}
        if self.caps:
            self.search = dict(search_mode="pcr", pcr=dict(self.play["pcr"]),
                               cheap_simulations=self.caps.cheap_simulations,
                               tree_reuse=self.play.get("tree_reuse", False),
                               policy_target="total_root_visits")
        self.count = self.play["games_per_iteration"]
        self.referee = golden2.referee_contract(board.komi)
        self.metadata = {**provenance, "batch_komi": board.komi, "board_size": board.width}
        if self.all_positions:
            self.search["replay_positions"] = self.metadata["replay_positions"] = "all"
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
        diagnostic = dict(id=record.game_id, moves=len(record.final_action_trace), formal=record.formal_result,
                          technical=record.technical_termination, error=record.error, komi=self.board.komi)
        if not record.technical_termination and record.formal_result:
            if self.caps:
                # game_targets validates ply order and eligibility against
                # search_mode. Recheck caps and targets on disk recovery too.
                diagnostic["search"] = [
                    dict(mode=pos.search_mode, new_simulations=pos.search_simulations,
                         inherited_visits=pos.inherited_visits, reused_root=pos.reused_root,
                         total_visits=sum(pos.root_visits))
                    for pos in record.positions
                ]
            elif any(p.search_simulations != self.play["mcts_simulations"] or p.search_mode != "fixed"
                     or not p.training_eligible for p in record.positions):
                raise ValueError("Fixed MCTS budget mismatch")
            game = game_targets(record, board=self.board, include_cheap=self.all_positions)
            if game is not None:
                game["komi"] = self.board.komi
            elif self.caps:
                # Formal all-cheap games fill a slot but have no learner row.
                diagnostic["action_trace"] = list(record.final_action_trace)
        self.accept(index, dict(metadata=self.metadata, seed=record.game_seed, diagnostic=diagnostic,
                                game=game, trace=list(record.final_action_trace)), restore=False)

    def validate_pcr(self, item):
        diagnostic = item["diagnostic"]
        moves = diagnostic["search"]
        if not moves or len(moves) != len(item["trace"]):
            raise ValueError("Incomplete PCR trajectory")
        targets = []
        selected = []
        for ply, move in enumerate(moves, 1):
            mode = self.caps.mode(item["seed"], ply)
            if move["mode"] != mode:
                raise ValueError("PCR position selection mismatch")
            full = mode == "full"
            budget = self.caps.full_simulations if full else self.caps.cheap_simulations
            inherited = move["inherited_visits"]
            reused = move["reused_root"]
            if (type(reused) is not bool or (reused and (ply == 1 or not self.search["tree_reuse"]))
                    or type(inherited) is not int or inherited < 0 or (inherited and not reused)
                    or move["new_simulations"] != budget or move["total_visits"] != inherited + budget):
                raise ValueError("PCR budget or tree reuse mismatch")
            if full or self.all_positions:
                targets.append(move["total_visits"])
                selected.append(move)
        game = item["game"]
        if targets:
            if game is None or game["visits"].sum(1).tolist() != targets:
                raise ValueError("PCR replay policy targets differ from root visits")
            if self.all_positions:
                for field in ("new_simulations", "inherited_visits"):
                    expected = [m[field] for m in selected]
                    value = game.get(field)
                    if not isinstance(value, torch.Tensor) or value.tolist() != expected:
                        raise ValueError("PCR replay budget metadata mismatch: " + field)
        elif game is not None or diagnostic.get("action_trace") != item["trace"]:
            raise ValueError("Invalid all-cheap game")

    def accept(self, index, item, *, restore):
        slot = index % self.count
        diagnostic, game = item["diagnostic"], item["game"]
        if (self.pending([slot]) != [index] or item["metadata"] != self.metadata
                or item["seed"] != self.seed(index) or diagnostic["id"] != self.identity(index)
                or diagnostic["komi"] != self.board.komi or diagnostic["moves"] != len(item["trace"])):
            raise ValueError("Duplicate or inconsistent pending game")
        formal = diagnostic["formal"] and not diagnostic["technical"]
        if self.caps and formal:
            self.validate_pcr(item)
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
        if game is None and not (self.caps and formal):
            self.failed.setdefault(slot, []).append(diagnostic)
        else:
            self.valid[slot] = (path, diagnostic["id"], item["seed"])
            if self.caps:
                for ply, move in enumerate(diagnostic["search"], 1):
                    self.totals["moves"] += 1
                    self.totals["new_simulations"] += move["new_simulations"]
                    self.totals["inherited_visits"] += move["inherited_visits"]
                    self.totals["reused_roots"] += move["reused_root"]
                    if self.search["tree_reuse"] and ply > 1 and not move["reused_root"]:
                        self.totals["missing_roots"] += 1
                    if move["mode"] == "full":
                        self.totals["full_black" if ply % 2 else "full_white"] += 1

    def publish(self, mix, output, identity, *, partial=False):
        """Same replay keys, stable offsets and row order as the legacy generator."""
        artifacts, positions = [], 0
        for offset, n, board, _ in mix.shards():
            batch = f"shard-{self.tag}-{offset:04d}-{board.name}-k{board.komi}"
            shard = output / "replay" / (batch + ".pt")
            report = output / "metrics" / (batch + ".json")
            slots = range(offset, offset + n)
            if partial:
                slots = [i for i in slots if i in self.valid]
                if not slots:
                    continue
            rows = [torch.load(self.valid[i][0], map_location="cpu", weights_only=True) for i in slots]
            learner = [r for r in rows if r["game"] is not None]
            if partial and not learner:
                continue
            games = [r["game"] for r in learner]
            traces = [r["trace"] for r in learner]
            diagnostics = [d for i in slots for d in self.failed.get(i, [])] + [
                (dict(r["diagnostic"], seed=r["seed"]) if partial else r["diagnostic"]) for r in rows]
            detail = dict(batch=batch, games=len(games), positions=sum(len(g["z"]) for g in games),
                          simulations=self.caps.full_simulations if self.caps else self.play["mcts_simulations"],
                          records=diagnostics, **self.search)
            positions += detail["positions"]
            if shard.is_symlink() or report.is_symlink() or (report.exists() and not shard.exists()):
                raise ValueError("Inconsistent collection artifacts")
            if not shard.exists():
                save_torch(shard, dict(metadata=self.metadata, detail=detail, games=games, action_traces=traces))
            else:
                data = torch.load(shard, map_location="cpu", weights_only=True)
                if (data["metadata"] != self.metadata or data["detail"] != detail
                        or data["action_traces"] != traces or len(data["games"]) != len(games)):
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


def finish_pending_quota(output, sink, commit, identity, committed, *, verify=True):
    """Recover a quota that drained before all its catalog entries were committed."""
    receipt = output / "runtime/queue/finalize.json"
    if not receipt.exists():
        return
    if receipt.resolve() != receipt:
        raise ValueError("Unsafe collection finalization receipt")
    pending = json.loads(receipt.read_text())
    members = pending["members"]
    owner = active_authority()
    if (pending["event"]["owner_id"] != owner.run_id
            or pending["event"]["execution_code_commit"] != owner.code_identity
            or pending["event"]["topology"] != owner.topology
            or pending["event"]["owner_type"] != "lineage"
            or len(members) < 2):
        raise ValueError("Collection finalization receipt identity mismatch")
    for member in members:
        generation, artifacts, games = member["generation"], member["artifacts"], member["games"]
        if verify:
            for artifact in artifacts:
                path = output / artifact["path"]
                if (path.parent not in (output / "metrics", output / "replay")
                        or path.resolve() != path or artifact != identity(output, path)):
                    raise ValueError("Collection finalization artifact mismatch")
        previous = committed.get(str(generation))
        if previous is None:
            commit(generation, artifacts, games)
        elif (set(previous["artifact_paths"]) != {ref["path"] for ref in artifacts}
              or previous["transaction"]["games"] != games):
            raise ValueError("Committed collection differs from prepared quota")
    fact = operator_event("SELF_PLAY_COMPLETED", **pending["event"])
    if sink.store.read_event(fact.event_id) is None:
        sink.publish(fact)
    for member in members:
        stage = output / "runtime/queue" / f"g{member['generation']:04d}"
        if stage.resolve() != stage:
            raise ValueError("Unsafe queue directory")
        for path in stage.glob("*.pt"):
            path.unlink()
    receipt.unlink()


def run_queue(plan, generation, mix, original, actor, source, provenance, output,
              sink, heartbeat, boundary, requested, commit, identity, *, quota_end=None):
    workers = plan["execution"]["workers"]
    play = plan["self_play"]
    options = play["collection_queue"]
    mode, capacity, gpu = options["mode"], options["active_games"], options["gpu_batch_cap"]
    end = generation if quota_end is None else quota_end
    if end < generation or (end > generation and mode != "continuous"):
        raise ValueError("Multi-generation quota requires a continuous queue")
    journals = [QueueJournal(output, plan, g, actor.board, provenance, source)
                for g in range(generation, end + 1)]
    first_journal = journals[0]
    groups = ([(tuple(journals), mix.collection_groups(mode)[0])] if mode == "continuous"
              else [((first_journal,), group) for group in mix.collection_groups(mode)])
    grouped = end != generation
    n = sum(j.count for j in journals)
    tag = first_journal.tag
    quota_tag = f"{tag}-g{end:04d}" if grouped else tag
    initial = sum(len(j.valid) for j in journals)
    initial_positions = sum(j.totals["moves"] if j.all_positions else
                            j.totals["full_black"] + j.totals["full_white"] for j in journals)
    resumed = any(j.paths for j in journals)
    saved = initial
    attempts = sum(len(j.paths) for j in journals)

    def pending(members, slots):
        return [(j, index) for j in members for index in j.pending(slots)]

    first = next((len(tickets) for m, g in groups if (tickets := pending(m, g))), 0)
    common = dict(generate_only=True, model=source.name, board_size=actor.board.width, root_noise=True,
                  dirichlet_epsilon=0.25, temperature_until_ply=8, games=n, planned_games=n,
                  simulations=first_journal.caps.full_simulations if first_journal.caps else play["mcts_simulations"],
                  **first_journal.search, referee="golden-2", seed=play["master_seed"],
                  komi=actor.board.komi, gpu_batch_cap=gpu, queue_mode=mode)
    owner = active_authority()
    action = f"{plan['run_id']}:{quota_tag}-k{actor.board.komi}"

    def event(phase, active, **fields):
        graph = graph_facts(counts for run in runs for counts in (run.get("cuda_graph_outcomes") or {}).values())
        infer = inference_selection(plan["execution"], mode="collection", contexts=min(capacity, n),
                                   batch_cap=gpu, continuous=mode=="continuous",
                                   observed_graph=graph if phase == "COMPLETED" else None)
        return operator_event("SELF_PLAY_" + phase, topology=plan["lineage_topology"],
                              owner_type="lineage", owner_id=plan["run_id"],
                              action_id=action + (f":from-{attempts}" if phase == "STARTED" else ""),
                              payload=dict(common, active_games=active, saved_games=saved, inference=infer, **fields),
                              execution_code_commit=owner.code_identity)

    if shutil.disk_usage(output).free < 10 * 2**30:
        raise RuntimeError("Dataset collection needs at least 10 GiB free")
    runs = []
    start = last = None

    def write_progress(journal, active):
        progress = dict(planned=journal.count, active=active, saved=len(journal.valid),
                        attempts=len(journal.paths), komi=actor.board.komi, mode=mode,
                        generation=journal.generation)
        if grouped:
            progress.update(quota_planned=n, quota_saved=saved, quota_attempts=attempts,
                            quota_first=generation, quota_last=end)
        atomic_write_json(journal.root / "progress.json", progress, strict=True)
        return progress

    def process(tickets):
        nonlocal last, saved, attempts
        lookup = {j.identity(i): (j, i) for j, i in tickets}
        tail = Tail(min(capacity, len(tickets)))
        futures = deque()

        def save(journal, index, record, active):
            nonlocal saved, attempts
            journal.store(index, record)
            if index % journal.count in journal.valid:
                saved += 1
            attempts += 1
            progress = write_progress(journal, active)
            if heartbeat:
                heartbeat.mark(f"queue-{quota_tag} active={active}", saved, n)
            print(json.dumps(progress), flush=True)

        def completed(record, active):
            tail.observe(active)
            journal, index = lookup.pop(record.game_id)
            while futures and (len(futures) >= 16 or futures[0].done()):
                futures.popleft().result()
            futures.append(writer.submit(save, journal, index, record, active))

        # Refill happens in the engine before this callback. Validation and
        # fsync run on a single writer, not the inference or scheduling thread.
        with ThreadPoolExecutor(max_workers=1) as writer:
            try:
                result = generate_shard(
                    selfplay, original, actor, play=play, run_id=plan["run_id"],
                    generation=generation, offset=tickets[0][1], number=len(tickets),
                    game_slots=[(j.generation, i) for j, i in tickets],
                    checkpoint=source, seed=play["master_seed"], workers=workers,
                    device=plan["execution"]["device"], referee_options={"referee": first_journal.referee},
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
                if grouped:
                    for journal in journals:
                        write_progress(journal, 0)
                boundary()
                raise RuntimeError("Collection drained without a control request")
            for future in futures:
                future.result()
        if lookup or result.telemetry["games_completed"] != len(tickets):
            raise RuntimeError("Missing self-play completions")
        last = tail.last
        telemetry = result.telemetry
        runs.append(dict(attempts=len(tickets), tail_seconds=tail.seconds,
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
                for members, group in groups:
                    while tickets := pending(members, group):
                        boundary()
                        if any(i >= 4 * j.count for j, i in tickets):
                            raise RuntimeError("Repeated technical games: refusing to change komi")
                        process(tickets)
        if saved != n or any(len(j.valid) != j.count for j in journals):
            raise RuntimeError("Incomplete frozen collection")
        elapsed = last - start if start is not None else 0.0
        publications = []
        total_positions = 0
        for journal in journals:
            if grouped:
                write_progress(journal, 0)
            artifacts, positions = journal.publish(mix, output, identity)
            publications.append((journal, artifacts, positions))
            total_positions += positions
        for journal, artifacts, positions in publications:
            metrics = dict(common, games=journal.count, planned_games=journal.count, resumed=resumed,
                           active_limit=capacity, actor_sha256=journal.actor_hash,
                           game_seeds={game_id: seed for _, game_id, seed in journal.valid.values()},
                           valid_games=journal.count)
            if grouped:
                metrics.update(quota_first=generation, quota_last=end, quota_planned=n,
                               quota_metrics=f"metrics/queue-{tag}.json")
            if journal is first_journal:
                metrics.update(initial_valid=initial, engine_calls=runs, last_valid_seconds=elapsed,
                               games_per_hour=(n - initial) * 3600 / elapsed if elapsed else None,
                               tail_seconds=sum(r["tail_seconds"] for r in runs),
                               idle_slot_seconds=sum(r["idle_slot_seconds"] for r in runs))
                if first_journal.caps:
                    metrics["training_positions_per_hour"] = (
                        (total_positions - initial_positions) * 3600 / elapsed if elapsed else None)
            if journal.caps:
                totals = journal.totals
                metrics.update(totals, missing_roots=totals["missing_roots"], training_positions=positions,
                               reuse_fraction=totals["reused_roots"] / totals["moves"])
            report = output / "metrics" / f"queue-{journal.tag}.json"
            if not report.exists():
                atomic_write_json(report, metrics, strict=True)
            artifacts.append(identity(output, report))
        fact = event("COMPLETED", 0, valid_games=n, positions=total_positions, replay=str(output / "replay"))
        if grouped:
            receipt = output / "runtime/queue/finalize.json"
            if receipt.exists() or receipt.is_symlink():
                raise ValueError("Previous collection quota finalization is pending")
            atomic_write_json(receipt, {
                "members": [dict(generation=j.generation, games=j.count, artifacts=artifacts)
                            for j, artifacts, _ in publications],
                "event": dict(topology=plan["lineage_topology"], owner_type="lineage",
                              owner_id=plan["run_id"], action_id=action, payload=dict(fact.payload),
                              execution_code_commit=owner.code_identity)
            }, strict=True)
            finish_pending_quota(output, sink, commit, identity, {}, verify=False)
        else:
            sink.publish(fact)
            commit(generation, publications[0][1], n)
            # Only private staging copies can be removed after the catalog commit.
            for path in first_journal.paths:
                path.unlink(missing_ok=True)
    except Exception as exc:
        try:
            sink.publish(event("FAILED", 0, error_code=type(exc).__name__))
        except Exception:
            logging.getLogger(__name__).exception("Could not publish collection failure")
        raise
    return n
