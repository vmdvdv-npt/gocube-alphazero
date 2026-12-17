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


def test_frozen_queue_drain_resume_real_cpu(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    parent = SimpleNamespace(path=tmp_path / "S1.pt", ref=node("S1", 1).ref)
    with operator_entry():
        scratch_parent(parent.path, job.MLV_ARCHITECTURE_ID)
    resolver = SimpleNamespace(checkpoint=lambda value: parent, runs_root=tmp_path)
    play = dict(generate_only=True, board_mix={"9": 1}, komi_cycle=[2.5, 3.5], master_seed=4,
                games_per_iteration=5, mcts_simulations=4, search_mode="fixed", search_backend="daoqi-native-v1",
                collection_queue={"active_games": 2, "gpu_batch_cap": 4, "mode": "continuous"})
    plan = dict(parent=parent.ref.to_dict(), run_id="frozen", workflow_id="schedule", iterations=2,
                lineage_topology="torus9", execution={"device": "cpu", "workers": 1}, self_play=play)
    messages = []
    monkeypatch.setattr(frozen, "create_telegram_dispatcher", lambda root:
                        NotificationDispatcher(NotificationStore(root), background=False,
                                               transport=SimpleNamespace(send=messages.append)))
    monkeypatch.setattr(frozen.shutil, "disk_usage", lambda path: SimpleNamespace(free=20 * 2**30))
    polls = []

    def requested():
        polls.append(1)
        return len(polls) > 1

    def boundary():
        if len(polls) > 1:
            raise frozen._Interrupted()

    root = tmp_path / "torus9/active/frozen"
    with operator_entry(), permits._production_authority(
            mode="generate-only", topology="torus9", run_id="frozen", code_identity="commit"):
        with pytest.raises(frozen._Interrupted):
            frozen.collect(plan, resolver=resolver, resume=False, requested=requested, boundary=boundary)
        stage = root / "runtime/queue/g0001"
        assert sorted(p.stem for p in stage.glob("*.pt")) == ["000000", "000001"]
        assert json.loads((stage / "progress.json").read_text())["active"] == 0
        result = frozen.collect(plan, resolver=resolver, resume=True)
        assert result["training_updates"] == 0 and result["games"] == 10
        assert frozen.collect(plan, resolver=resolver, resume=True)["games"] == 10
    assert any("План: 5" in m and "Активно: 2" in m and "Сохранено: 2" in m for m in messages)
    for generation, komi in [(1, 2.5), (2, 3.5)]:
        metrics = json.loads((root / f"metrics/queue-g{generation:04d}.json").read_text())
        call, = metrics["engine_calls"]
        assert call["attempts"] == (3 if generation == 1 else 5)
        assert call["peak_active"] == 2 and call["gpu_batch_cap"] == 4
        shard, = (root / "replay").glob(f"shard-g{generation:04d}-*.pt")
        data = torch.load(shard, weights_only=True)
        assert set(data) == {"metadata", "games", "detail", "action_traces"}
        assert [g["game_id"] for g in data["games"]] == [game_identity("frozen", generation, i) for i in range(5)]
        assert all(g["komi"] == komi for g in data["games"])
        assert not list((root / f"runtime/queue/g{generation:04d}").glob("*.pt"))


def test_technical_attempt_gets_a_distinct_seed_and_cannot_cross_komi(tmp_path):
    play = dict(parameters()["self_play"], board_mix={"9": 1}, games_per_iteration=384)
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
