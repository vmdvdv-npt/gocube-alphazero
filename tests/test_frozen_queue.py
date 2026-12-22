"""Generation-only queue integration; no live artifacts or external delivery."""
import json
from types import SimpleNamespace

import pytest
import torch

from conftest import operator_entry
from gocube_golden.notifications import NotificationDispatcher, NotificationStore
from gocube_golden.orchestrator_v2 import execution_permit as permits, frozen_collection as frozen
from gocube_golden.orchestrator_v2 import operator_job as job, collection_queue as queue
from gocube_golden.orchestrator_v2.board_mix import game_identity
from gocube_golden.orchestrator_v2.workflow import WorkflowRunner, WorkflowSpec, pending_control
from test_five_channel_boards import scratch_parent
from test_orchestrator_operator_arena_series import node


def parameters():
    return {"schema": job.SCHEMA, "run_id": "frozen", "parent": "source/S1536",
            "training": {"iterations": 1, "games_per_iteration": 384, "mcts_simulations": 512},
            "execution": {"workers": 16},
            "self_play": {"generate_only": True, "komi_cycle": [2.5, 3.5, 4.5, 5.5, 6.5],
                          "master_seed": 123, "referee": "golden-2", "search_mode": "fixed"}}


def test_full_queue_and_storage_are_independent():
    raw = parameters()
    play = dict(job.parse_job(raw)["self_play"], games_per_iteration=384)
    assert play["collection_queue"] == {"mode": "continuous", "active_games": 128, "gpu_batch_cap": 64}
    for generation, value in enumerate([2.5, 3.5, 4.5, 5.5, 6.5, 2.5], 1):
        mix = frozen.generation_mix(play, generation)
        assert mix.collection_groups("continuous") == [range(384)]
        assert mix.collection_groups("serial") == [range(128), range(128, 256), range(256, 384)]
        assert [(i, n, b.komi) for i, n, b, _ in mix.shards()] == [(i, 128, value) for i in (0, 128, 256)]
    for options in ({"gpu_batch_cap": 513}, {"active_games": 1025}, {"gpu_batch_cap": 7},
                    {"mode": "oops"}, {"active_games": True}, {"unknown": True}):
        raw["self_play"]["collection_queue"] = options
        with pytest.raises(ValueError):
            job.parse_job(raw)
    raw["self_play"] = {"collection_queue": {"active_games": 32}}
    with pytest.raises(ValueError, match="collection_queue"):
        job.parse_job(raw)


@pytest.mark.parametrize("pcr", [False, True, "all"])
def test_frozen_queue_drain_resume_real_cpu(tmp_path, monkeypatch, capsys, pcr):
    torch.set_num_threads(1)
    parent = SimpleNamespace(path=tmp_path / "S1.pt", ref=node("S1", 1).ref)
    with operator_entry():
        scratch_parent(parent.path, job.MLV_ARCHITECTURE_ID)
    resolver = SimpleNamespace(checkpoint=lambda value: parent, runs_root=tmp_path)
    play = dict(generate_only=True, board_mix={"9": 1}, komi_cycle=[2.5, 3.5], master_seed=4,
                games_per_iteration=5, mcts_simulations=4, search_mode="fixed", search_backend="daoqi-native-v1",
                collection_queue={"active_games": 2, "gpu_batch_cap": 4, "mode": "continuous"})
    if pcr:
        play.update(search_mode="pcr", tree_reuse=True, games_per_iteration=133,
                    pcr=dict(cheap_simulations=4, full_simulations=8, full_probability=.25))
    if pcr == "all":
        play["games_per_iteration"] = 5
        play["pcr"].update(cheap_simulations=64, full_simulations=400)
        play["collection_queue"]["replay_positions"] = "all"
    n = play["games_per_iteration"]
    plan = dict(parent=parent.ref.to_dict(), run_id="frozen", workflow_id="schedule", iterations=2,
                lineage_topology="torus9", execution={"device": "cpu", "workers": 1}, self_play=play)
    messages = []
    monkeypatch.setattr(frozen, "create_telegram_dispatcher", lambda root:
                        NotificationDispatcher(NotificationStore(root), background=False,
                                               transport=SimpleNamespace(send=messages.append)))
    monkeypatch.setattr(frozen.shutil, "disk_usage", lambda path: SimpleNamespace(free=20 * 2**30))
    workflow = tmp_path / "torus9/orchestration/workflows/schedule"
    spec = WorkflowSpec.from_dict(dict(workflow_id="schedule", topology="torus9", steps=[
        dict(step_id="collect", action="frozen_collection", config=plan)]))

    def collect(*, state, resume, **kwargs):
        polls = []

        def requested():
            polls.append(1)
            if not resume and len(polls) == 2:
                frozen.atomic_write_json(workflow / "runtime/control.json",
                                         dict(operation="stop", id="stop-1",
                                              spec_fingerprint=state["spec_fingerprint"]), strict=True)
            return bool(pending_control(workflow, state))

        return frozen.collect(plan, resolver=resolver, resume=resume, requested=requested)

    def run():
        return WorkflowRunner(spec, root=workflow, handlers={"frozen_collection": collect}).run()

    root = tmp_path / "torus9/active/frozen"
    with operator_entry(), permits._production_authority(
            mode="generate-only", topology="torus9", run_id="frozen", code_identity="commit"):
        stopped = run()
        assert stopped["state"] == "SOFT_STOPPED"
        assert stopped["acknowledged_request"]["id"] == "stop-1"
        stage = root / "runtime/queue/g0001"
        assert sorted(p.stem for p in stage.glob("*.pt")) == ["000000", "000001"]
        assert json.loads((stage / "progress.json").read_text())["active"] == 0
        assert json.loads((root / "runtime/state.json").read_text())["state"] == "SOFT_STOPPED"
        assert sum("Self-play soft-stopped. Collection progress saved." in m for m in messages) == 1
        saved = {i: torch.load(stage / f"{i:06d}.pt", weights_only=True) for i in range(2)}
        resumed = run()
        assert resumed["state"] == "COMPLETED"
        result = resumed["steps"]["collect"]["outputs"]
        assert result["training_updates"] == 0 and result["games"] == 2 * n
        assert frozen.collect(plan, resolver=resolver, resume=True)["games"] == 2 * n
    assert sum("Self-play soft-stopped. Collection progress saved." in m for m in messages) == 1
    assert any(f"План: {n}" in m and "Активно: 2" in m and "Сохранено: 2" in m for m in messages)
    if pcr is True:
        progress = [json.loads(line) for line in capsys.readouterr().out.splitlines() if '"saved":' in line]
        assert [r["active"] for r in progress if r["saved"] == 128] == [2, 2]
    for generation, komi in [(1, 2.5), (2, 3.5)]:
        metrics = json.loads((root / f"metrics/queue-g{generation:04d}.json").read_text())
        if pcr:
            expected = metrics["moves"] if pcr == "all" else metrics["full_black"] + metrics["full_white"]
            assert metrics["training_positions"] == expected
            assert metrics["training_positions_per_hour"] > 0 and 0 < metrics["reuse_fraction"] < 1
        call, = metrics["engine_calls"]
        assert call["attempts"] == (n - 2 if generation == 1 else n)
        assert call["peak_active"] == 2 and call["gpu_batch_cap"] == 4
        shards = sorted((root / "replay").glob(f"shard-g{generation:04d}-*.pt"))
        assert len(shards) == (2 if pcr is True else 1)
        ids = []
        for shard in shards:
            data = torch.load(shard, weights_only=True)
            assert set(data) == {"metadata", "games", "detail", "action_traces"}
            games = {g["game_id"]: (g, t) for g, t in zip(data["games"], data["action_traces"])}
            if pcr == "all":
                from gocube_golden.orchestrator_v2.replay_sources import ShardReader, IndexedWindow, _index
                from gocube_golden.provenance import file_sha256
                board = frozen.generation_mix(play, generation).board("9")
                contract = data["games"][0]["contract"]
                sha = file_sha256(shard)
                reader = ShardReader()
                rows = _index(reader, shard, sha, board, contract, None)
                window = IndexedWindow.build(reader, [(shard, sha, r[0], r[1], r[2]) for r in rows],
                                             board, contract)
                assert window.positions == data["detail"]["positions"]
                assert {n for g in window.for_update(123, 1) for n in g["new_simulations"].tolist()} == {64, 400}
            assert all(g["komi"] == komi for g in data["games"])
            for record in data["detail"]["records"]:
                i = len(ids)
                key = record["id"]
                ids.append(key)
                if generation == 1 and i < 2:
                    assert record == saved[i]["diagnostic"]
                if pcr:
                    moves = record["search"]
                    targets = [m["total_visits"] for m in moves if pcr == "all" or m["new_simulations"] == 8]
                    assert not moves[0]["reused_root"]
                    if not targets:
                        assert key not in games and len(record["action_trace"]) == len(moves)
                        continue
                    game, trace = games[key]
                    assert len(trace) == len(moves)
                    assert game["visits"].sum(1).tolist() == targets
                    if pcr == "all":
                        assert len(game["z"]) == len(trace)
                        for field in ("new_simulations", "inherited_visits"):
                            assert game[field].tolist() == [m[field] for m in moves]
                else:
                    assert key in games
        assert ids == [game_identity("frozen", generation, i) for i in range(n)]
        assert not list((root / f"runtime/queue/g{generation:04d}").glob("*.pt"))


@pytest.mark.parametrize("pcr", [False, True])
def test_technical_attempt_gets_a_distinct_seed_and_cannot_cross_komi(tmp_path, pcr):
    play = dict(parameters()["self_play"], board_mix={"9": 1}, games_per_iteration=384)
    if pcr:
        play.update(search_mode="pcr", tree_reuse=True,
                    pcr=dict(cheap_simulations=100, full_simulations=400, full_probability=.25))
    plan = dict(self_play=play, run_id="frozen")
    source = tmp_path / "source"
    source.write_bytes(b"synthetic")
    mix = frozen.generation_mix(play, 1)
    journal = queue.QueueJournal(tmp_path, plan, 1, mix.board("9"), {}, source)
    record = SimpleNamespace(game_id=journal.identity(10), game_seed=journal.seed(10), referee=journal.referee,
                             checkpoint_artifact_hash=journal.actor_hash, formal_result=None,
                             technical_termination=True, final_action_trace=[], error="technical")
    journal.store(10, record)
    with pytest.raises(ValueError, match="Duplicate"):
        journal.store(10, record)
    restored = queue.QueueJournal(tmp_path, plan, 1, mix.board("9"), {}, source)
    assert not restored.valid and not restored.totals
    assert restored.pending([10, 11]) == [394, 11]
    assert restored.seed(394) != journal.seed(10)
    with pytest.raises(ValueError, match="inconsistent"):
        queue.QueueJournal(tmp_path, plan, 1, frozen.generation_mix(play, 2).board("9"), {}, source)


def test_tail_measures_idle_slots_not_startup(monkeypatch):
    clock = iter([4., 10., 14., 16.])
    monkeypatch.setattr(queue, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    tail = queue.Tail(3)
    for active in (3, 2, 1, 0):
        tail.observe(active)
    assert tail.seconds == 6 and tail.idle_slot_seconds == 8


def test_pcr_cuda_comparison(tmp_path, monkeypatch):
    """Opt-in benchmark using isolated weights and the normal frozen collector."""
    import os
    from pathlib import Path
    import shutil
    import time

    checkpoint = os.environ.get("GOCUBE_TEST_PCR_CHECKPOINT")
    if not checkpoint:
        pytest.skip("set GOCUBE_TEST_PCR_CHECKPOINT to a V5 S3000 test checkpoint")
    config = job.parse_job(json.loads((Path(__file__).parents[1] / "configs/operator/v5-s3000-pcr400.json").read_text()))
    parent = SimpleNamespace(path=tmp_path / "S3000.pt", ref=node("S3000", 3).ref)
    shutil.copyfile(checkpoint, parent.path)
    monkeypatch.setattr(frozen, "create_telegram_dispatcher", lambda root:
                        NotificationDispatcher(NotificationStore(root), background=False,
                                               transport=SimpleNamespace(send=lambda message: None)))
    for reuse in (False, True):
        resolver = SimpleNamespace(checkpoint=lambda value: parent, runs_root=tmp_path / str(reuse))
        play = dict(config["self_play"], games_per_iteration=32, mcts_simulations=400,
                    komi_cycle=[5.5, 5.5], tree_reuse=reuse)
        plan = dict(parent=parent.ref.to_dict(), run_id="pcr-test", workflow_id="schedule", iterations=1,
                    lineage_topology="torus9", execution=config["execution"], self_play=play)
        with operator_entry(), permits._production_authority(
                mode="generate-only", topology="torus9", run_id="pcr-test", code_identity="commit"):
            start = time.perf_counter()
            result = frozen.collect(plan, resolver=resolver, resume=False)
            elapsed = time.perf_counter() - start
        assert result["games"] == 32
        root = Path(result["output"])
        data = torch.load(next((root / "replay").glob("*.pt")), weights_only=True)
        records = [r for r in data["detail"]["records"] if r["formal"] and not r["technical"]]
        moves = [m for r in records for m in r["search"]]
        full = [m for m in moves if m["new_simulations"] == 400]
        assert len(full) == data["detail"]["positions"]
        assert {i % 2 for r in records for i, m in enumerate(r["search"]) if m["new_simulations"] == 400} == {0, 1}
        assert any(m["inherited_visits"] for m in moves) == reuse
        print(json.dumps(dict(reuse=reuse, seconds=elapsed, games_h=32*3600/elapsed,
                              positions_h=len(full)*3600/elapsed, positions=len(full), moves=len(moves),
                              reused=sum(m["reused_root"] for m in moves),
                              inherited=sum(m["inherited_visits"] > 0 for m in moves))), flush=True)


def test_pcr_job_caps_and_queue_scope():
    from collections import Counter
    from pathlib import Path

    raw = json.loads((Path(__file__).parents[1] / "configs/operator/v5-s3000-pcr400.json").read_text())
    parsed = job.parse_job(raw)
    play = parsed["self_play"]
    assert play["tree_reuse"] and play["generate_only"] and play["search_mode"] == "pcr"
    assert play["pcr"] == dict(cheap_simulations=100, full_simulations=400, full_probability=.25)
    all_raw = {**raw, "self_play": {**raw["self_play"], "collection_queue": {"replay_positions": "all"}}}
    assert job.parse_job(all_raw)["self_play"]["collection_queue"]["replay_positions"] == "all"
    assert play["collection_queue"] == dict(active_games=128, gpu_batch_cap=64, mode="continuous")
    assert parsed["execution"]["workers"] == 16
    assert parsed["training"]["iterations"] == len(play["komi_cycle"])
    assert {k: n * parsed["training"]["games_per_iteration"] for k, n in Counter(play["komi_cycle"]).items()} == {
        1.5: 320, 2.5: 320, 3.5: 640, 4.5: 960, 5.5: 960, 6.5: 640}
    for change in (dict(collection_queue={"mode": "serial"}), dict(search_backend="golden-python"),
                   dict(komi_mix={"1.5": 1, "2.5": 1}), dict(board_mix={"16": 1}), dict(generate_only=False)):
        with pytest.raises(ValueError):
            job.parse_job(dict(raw, self_play={**raw["self_play"], **change}))


def test_legacy_7680_komi_plan_compiles_six_quotas():
    raw = parameters()
    raw["training"].update(iterations=12, games_per_iteration=640)
    raw["self_play"]["komi_cycle"] = [1.5, 2.5, 3.5, 3.5, 4.5, 4.5, 4.5, 5.5, 5.5, 5.5, 6.5, 6.5]
    parsed = job.parse_job(raw)
    assert parsed["self_play"]["komi_cycle"] == raw["self_play"]["komi_cycle"]
    assert parsed["self_play"]["collection_queue"]["mode"] == "continuous"
    play = dict(parsed["self_play"], games_per_iteration=640)
    start = 1
    quotas = []
    while start <= 12:
        end = frozen.quota_end(play, start, 12)
        quotas.append((frozen.generation_komi(play, start), (end + 1 - start) * 640))
        start = end + 1
    assert quotas == [(1.5, 640), (2.5, 640), (3.5, 1280),
                      (4.5, 1920), (5.5, 1920), (6.5, 1280)]
    assert frozen.quota_end(play, 5, 6) == 6  # finite end truncates a repeat
    assert frozen.quota_end({"komi_cycle": [1.5, 2.5, 1.5]}, 3, None) == 4
    identical = {"komi_cycle": [4.5, 4.5, 4.5]}
    assert frozen.quota_end(identical, 8, None) == 9  # fixed cycle boundary on recovery
    assert frozen.quota_end(identical, 8, 15) == 15


def test_1920_queue_preserves_legacy_slots_seeds_and_retry(tmp_path, monkeypatch):
    from gocube_golden.provenance import file_sha256
    from gocube_golden.torus9_selfplay import torus9_game_seed

    source = tmp_path / "source.pt"
    source.write_bytes(b"synthetic")
    for directory in ("metrics", "replay"):
        (tmp_path / directory).mkdir()
    play = dict(parameters()["self_play"], komi_cycle=[4.5, 4.5, 4.5],
                games_per_iteration=640, mcts_simulations=512, board_mix={"9": 1},
                collection_queue={"active_games": 128, "gpu_batch_cap": 64, "mode": "continuous"})
    plan = dict(run_id="frozen", self_play=play, lineage_topology="torus9", execution={"workers": 16, "device": "cpu"})
    mix = frozen.generation_mix(play, 1)
    board = mix.board("9")
    sha = file_sha256(source)
    calls = []
    commits = []
    committed = {}
    notices = []

    def commit(generation, artifacts, n):
        commits.append((generation, len(artifacts), n))
        committed[str(generation)] = {
            "artifact_paths": [a["path"] for a in artifacts], "transaction": {"games": n}}
        if generation == 1:
            raise SystemExit("power loss after first catalog commit")

    def fake_engine(_, *, ids, on_record, total_active_contexts, inference_batch_cap, **kwargs):
        assert total_active_contexts == 128 and inference_batch_cap == 64
        calls.append(ids)
        # Out-of-order completion must not change logical slots or artifact order.
        for i, key in enumerate(reversed(ids)):
            bad = key == game_identity("frozen", 2, 0)
            on_record(SimpleNamespace(game_id=key, game_seed=torus9_game_seed(123, "frozen", key),
                checkpoint_artifact_hash=sha, referee=queue.golden2.referee_contract(board.komi),
                final_action_trace=[0], formal_result=None if bad else "B+1.5", technical_termination=bad,
                positions=[], error="technical" if bad else None), min(128, len(ids) - i - 1))
        return SimpleNamespace(records=[], telemetry=dict(games_completed=len(ids),
            peak_concurrent_search_contexts=min(128, len(ids)), inference_batch_cap=64, wall_time_sec=1.))

    monkeypatch.setattr(queue, "selfplay", fake_engine)
    monkeypatch.setattr(queue, "game_targets", lambda rec, **kwargs:
                        dict(game_id=rec.game_id, actor_artifact=sha, z=[1]))
    monkeypatch.setattr(queue, "validate_game", lambda *a, **kw: None)
    monkeypatch.setattr(queue.shutil, "disk_usage", lambda p: SimpleNamespace(free=20 * 2**30))
    sink = NotificationDispatcher(NotificationStore(tmp_path), background=False,
                                  transport=SimpleNamespace(send=lambda message: None))
    native_publish = NotificationDispatcher.publish

    def record_notice(self, fact):
        result = native_publish(self, fact)
        if self is sink:
            notices.append((fact.payload.get("planned_games"), fact.payload.get("valid_games")))
        return result

    monkeypatch.setattr(NotificationDispatcher, "publish", record_notice)
    with operator_entry(), permits._production_authority(
            mode="generate-only", topology="torus9", run_id="frozen", code_identity="commit"):
        with pytest.raises(SystemExit, match="power loss"):
            queue.run_queue(plan, 1, mix, object(), SimpleNamespace(board=board), source, {}, tmp_path,
                            sink, None, lambda: None, lambda: False, commit, frozen._identity, quota_end=3)
        assert list(committed) == ["1"]
        recover = lambda: queue.finish_pending_quota(tmp_path, sink, commit, frozen._identity, committed)
        recover()
        recover()
    assert notices == [(1920, None), (1920, 1920)]  # one start, one completion across recovery
    assert not (tmp_path / "runtime/queue/finalize.json").exists()
    assert calls == [[game_identity("frozen", g, i) for g in (1, 2, 3) for i in range(640)],
                     [game_identity("frozen", 2, 640)]]
    assert commits == [(g, 11, 640) for g in (1, 2, 3)]
    for generation in (1, 2, 3):
        report = json.loads((tmp_path / f"metrics/queue-g{generation:04d}.json").read_text())
        shards = sorted((tmp_path / "replay").glob(f"shard-g{generation:04d}-*.pt"))
        assert len(shards) == 5
        games = [game["game_id"] for shard in shards for game in torch.load(shard, weights_only=True)["games"]]
        assert games == [game_identity("frozen", generation, 640 if generation == 2 and i == 0 else i)
                         for i in range(640)]
        assert report["quota_planned"] == 1920
        assert report["game_seeds"] == {key: torus9_game_seed(123, "frozen", key) for key in games}
        if generation == 1:
            assert [row["attempts"] for row in report["engine_calls"]] == [1920, 1]
        else:
            assert "engine_calls" not in report and report["quota_metrics"] == "metrics/queue-g0001.json"
        assert not list((tmp_path / f"runtime/queue/g{generation:04d}").glob("*.pt"))


def test_grouped_soft_stop_resumes_beyond_base_iteration_real_cpu(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    parent = SimpleNamespace(path=tmp_path / "S1.pt", ref=node("S1", 1).ref)
    with operator_entry():
        scratch_parent(parent.path, job.MLV_ARCHITECTURE_ID)
    resolver = SimpleNamespace(checkpoint=lambda value: parent, runs_root=tmp_path)
    play = dict(generate_only=True, board_mix={"9": 1}, komi_cycle=[2.5, 2.5, 3.5], master_seed=10,
                games_per_iteration=4, mcts_simulations=4, search_mode="fixed", search_backend="daoqi-native-v1",
                collection_queue={"active_games": 2, "gpu_batch_cap": 4, "mode": "continuous"})
    plan = dict(parent=parent.ref.to_dict(), run_id="frozen", workflow_id="schedule", iterations=3,
                lineage_topology="torus9", execution={"device": "cpu", "workers": 1}, self_play=play)
    monkeypatch.setattr(frozen, "create_telegram_dispatcher", lambda root:
                        NotificationDispatcher(NotificationStore(root), background=False,
                                               transport=SimpleNamespace(send=lambda message: None)))
    monkeypatch.setattr(frozen.shutil, "disk_usage", lambda path: SimpleNamespace(free=20 * 2**30))
    workflow = tmp_path / "torus9/orchestration/workflows/schedule"
    root = tmp_path / "torus9/active/frozen"
    spec = WorkflowSpec.from_dict(dict(workflow_id="schedule", topology="torus9", steps=[
        dict(step_id="collect", action="frozen_collection", config=plan)]))
    requests, completions = [], []
    real_engine = queue.selfplay

    def collect(*, state, resume, **kwargs):
        def engine(*args, ids, on_record, **kw):
            requests.append(list(ids))

            def save(record, active):
                assert record.game_id not in completions
                completions.append(record.game_id)
                on_record(record, active)
                if not resume and record.game_id == game_identity("frozen", 2, 0):
                    frozen.atomic_write_json(workflow / "runtime/control.json",
                                             dict(operation="stop", id="stop-1",
                                                  spec_fingerprint=state["spec_fingerprint"]), strict=True)
            return real_engine(*args, ids=ids, on_record=save, **kw)

        monkeypatch.setattr(queue, "selfplay", engine)
        return frozen.collect(plan, resolver=resolver, resume=resume,
                              requested=lambda: bool(pending_control(workflow, state)))

    runner = WorkflowRunner(spec, root=workflow, handlers={"frozen_collection": collect})
    with operator_entry(), permits._production_authority(
            mode="generate-only", topology="torus9", run_id="frozen", code_identity="commit"):
        assert runner.run()["state"] == "SOFT_STOPPED"
        assert (root / "runtime/queue/g0002/000000.pt").is_file()
        assert not (root / "runtime/queue/g0003").exists()
        assert not json.loads((root / "runtime/artifact-catalog.json").read_text())["generations"]
        staged = set(completions)
        result = runner.run()
        assert result["state"] == "COMPLETED"
        assert result["steps"]["collect"]["outputs"]["games"] == 12
        assert frozen.collect(plan, resolver=resolver, resume=True)["games"] == 12
    assert requests[0] == [game_identity("frozen", g, i) for g in (1, 2) for i in range(4)]
    assert not set(requests[1]) & staged
    assert requests[2] == [game_identity("frozen", 3, i) for i in range(4)]
    assert len(completions) == len(set(completions)) == 12
    assert list(json.loads((root / "runtime/artifact-catalog.json").read_text())["generations"]) == ["1", "2", "3"]


def test_legacy_quota_preflight_uses_native_cli(tmp_path, capsys):
    from gocube_golden.artifact_resolver import ArtifactResolver
    from gocube_golden.notifications import RecordingEventSink
    from gocube_golden.orchestrator_v2 import production_entrypoint
    from test_offline_scratch import compiled, cpu, mixed_fixture

    torch.set_num_threads(1)
    runs = tmp_path / "runs"
    resolver = ArtifactResolver(runs)
    with operator_entry():
        seed, _ = cpu(compiled(mixed_fixture(runs), resolver), resolver, RecordingEventSink())
    assert (seed / "checkpoints/S4.pt").is_file()
    raw = parameters()
    raw["parent"] = "smoke/S4"
    raw["training"].update(iterations=12, games_per_iteration=640)
    cycle = [1.5, 2.5, 3.5, 3.5, 4.5, 4.5, 4.5, 5.5, 5.5, 5.5, 6.5, 6.5]
    raw["self_play"]["komi_cycle"] = cycle
    spec = tmp_path / "job.json"
    spec.write_text(json.dumps(raw))
    capsys.readouterr()
    assert production_entrypoint.main(["job", str(spec), "--check", "--runs-root", str(runs)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["state"] == "VALIDATED"
    step, = result["resolved"]["workflow"]["steps"]
    assert step["action"] == "frozen_collection"
    plan = step["config"]
    assert plan["iterations"] == 12 and plan["self_play"]["komi_cycle"] == cycle
    assert plan["self_play"]["games_per_iteration"] == 640
    assert frozen.quota_end(plan["self_play"], 5, plan["iterations"]) == 7
    assert not (runs / "torus9/active/frozen").exists()
