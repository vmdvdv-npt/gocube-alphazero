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
