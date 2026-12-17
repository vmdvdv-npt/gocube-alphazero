from concurrent.futures import ThreadPoolExecutor
import queue
import threading

import pytest
import torch

from gocube_golden.inference import BatchedPolicyWDLInferenceOwner
from gocube_golden.inference_queue import (BatchPrefetch, CompatibleBatchScheduler, inference_lines,
                                             inference_selection, validate_execution_resources)
from gocube_golden.inference_metrics import Samples
from gocube_golden.torus9_m137_5ch import MultiValueGraphNet
from gocube_golden.board_spec import BoardSpec


def test_compatible_queue_deadline_fairness_and_backpressure():
    scheduler = CompatibleBatchScheduler([("a", 9), ("b", 16)], cap=4, wait_ms=10, max_pending_rows=9)
    def add(key, sent, rows):
        scheduler.enqueue({"rows": rows, "enqueued_at": sent}, model_key=key)
    add(("a", 9), 1.000, 4)
    add(("a", 9), 1.002, 4)
    add(("b", 16), 1.001, 1)
    with pytest.raises(RuntimeError, match="admission bound"):
        add(("b", 16), 1.003, 1)
    first = scheduler.next_ready_model(1.010)
    assert first == ("a", 9)
    rows, received = scheduler.pop_batch(first)
    assert len(rows) == 1 and received == 1.0
    assert scheduler.next_ready_model(1.012) == ("b", 16)


def test_busy_prefetch_can_fill_but_does_not_steal_due_partial_turn():
    scheduler = CompatibleBatchScheduler(("a", "b"), cap=4, wait_ms=2)

    def add(model, stamp, ticket, rows=1):
        scheduler.enqueue(dict(rows=rows, broker_received_at=stamp, ticket=ticket), model_key=model)

    add("a", 1., 1)
    add("b", 1., 2, rows=4)
    scheduler.set_prefetch_owner_busy(True)
    assert scheduler.next_ready_model(1.003, prefetch=True) is None
    assert scheduler.next_deadline(prefetch=True) is None
    assert scheduler.next_deadline() == pytest.approx(1.002)  # ordinary/eager deadline unaffected
    add("a", 1.004, 3, rows=3)
    assert scheduler.next_ready_model(1.005, prefetch=True) == "a"
    taken, timestamp = scheduler.pop_batch("a")
    assert timestamp == 1.
    assert [x["ticket"] for x in taken] == [1, 3]
    assert scheduler.next_ready_model(1.005, prefetch=True) == "b"
    assert [x["ticket"] for x in scheduler.pop_batch("b")[0]] == [2]
    add("a", 1.006, 4)
    assert scheduler.next_ready_model(1.009, prefetch=True) is None
    scheduler.set_prefetch_owner_busy(False)
    # Release does not start another wait: the original request is already due.
    assert scheduler.next_deadline(prefetch=True) == pytest.approx(1.008)
    assert scheduler.next_ready_model(1.009, prefetch=True) == "a"
    assert scheduler.pop_batch("a")[1] == 1.006
    assert scheduler.pending_rows() == 0


def test_prefetch_owner_release_or_cancel_wakes_due_partial_without_losing_tickets():
    scheduler = CompatibleBatchScheduler(("a",), cap=4, wait_ms=1)
    scheduler.enqueue(dict(rows=1, broker_received_at=1., ticket=11), model_key="a")
    scheduler.set_prefetch_owner_busy(True)
    blocked = threading.Event()
    cancelled = threading.Event()
    discarded = []

    def wake():
        with scheduler.condition:
            scheduler.condition.notify_all()

    def take():
        with scheduler.condition:
            while not pipeline.stop_requested.is_set():
                key = scheduler.next_ready_model(1.1, prefetch=True)
                if key is not None:
                    return scheduler.pop_batch(key)[0]
                blocked.set()
                scheduler.condition.wait()
            cancelled.set()
            return None

    pipeline = BatchPrefetch(take, lambda q: [x["ticket"] for x in q],
                             wake=wake, discard=discarded.append, name="test-busy-release")
    pipeline.start()
    try:
        assert blocked.wait(timeout=2)
        assert scheduler.pending_rows() == 1
        with scheduler.condition:
            scheduler.set_prefetch_owner_busy(False)
        assert pipeline.pop(timeout=2) == [11]
        with scheduler.condition:
            blocked.clear()
            scheduler.set_prefetch_owner_busy(True)
            scheduler.enqueue(dict(rows=1, broker_received_at=1.01, ticket=12), model_key="a")
        assert blocked.wait(timeout=2)
    finally:
        pipeline.close()
    assert cancelled.is_set()
    assert discarded == []
    assert [x["ticket"] for x in scheduler.pop_batch("a")[0]] == [12]


def test_cpu_prefetch_progress_while_compute_blocked_and_abort_cleanup():
    arrivals = queue.Queue()
    second_ready = threading.Event()
    prepared = []
    discarded = []
    def prepare(value):
        prepared.append(value)
        if value == 2:
            second_ready.set()
        return value
    pipeline = BatchPrefetch(arrivals.get, prepare, wake=lambda: None, name="test-prefetch",
                             discard=discarded.append)
    for i in (1, 2, 3, None):
        arrivals.put(i)
    pipeline.start()
    try:
        first = pipeline.pop(timeout=2)
        assert first == 1
        # As if the caller is busy computing/delivering first.
        assert second_ready.wait(timeout=2)
        assert prepared == [1, 2]
    finally:
        pipeline.close()
    assert discarded == [2]


def test_metrics_history_is_bounded_and_lifetime_counts_exact():
    samples = Samples(8, histogram=True)
    samples.extend(range(100))
    assert len(samples) == 100 and len(samples.recent) == 8
    assert samples.total == 4950
    assert samples.summary()["p99"] == 99 and samples.summary()["mean"] == 49.5
    assert sum(samples.histogram.values()) == 100


@pytest.mark.skipif(not torch.cuda.is_available(), reason="NVIDIA CUDA required")
@pytest.mark.parametrize("size,komi", [(9, 1.5), (9, 5.5), (13, 1.5), (16, 5.5), (19, 5.5)])
def test_two_streamed_batches_match_eager_and_invalidate_on_weight_update(size, komi):
    board = BoardSpec(size, size, komi)
    model = MultiValueGraphNet(hidden=12, blocks=2, board=board).eval()
    def make_owner(graph):
        owner = BatchedPolicyWDLInferenceOwner(
            model, device="cuda", expected_observation_shape=board.observation_shape,
            expected_policy_size=board.action_count, forward_policy_wdl_logits=model, measure_device=True,
        )
        if graph:
            owner.enable_cuda_graphs()
        return owner
    eager, graph = make_owner(False), make_owner(True)
    with ThreadPoolExecutor(max_workers=1) as producer:
        for rows in (64, 96):
            xs = [torch.rand(rows, *board.observation_shape) for _ in range(3)]
            ahead = producer.submit(graph.transfer_ahead, xs[0])
            for i, x in enumerate(xs):
                staged = ahead.result()
                if i + 1 < len(xs):
                    ahead = producer.submit(graph.transfer_ahead, xs[i + 1])
                actual = graph.evaluate_shared_batch(staged)
                expected = eager.evaluate_shared_batch(x)
                assert torch.equal(actual.policy, expected.policy)
                assert torch.equal(actual.wdl, expected.wdl)
            assert graph._forward_policy_wdl_logits.outcome == "replay"
        with torch.no_grad():
            model.point_policy.weight.add_(0.1)
        changed = graph.evaluate_shared_batch(xs[-1])
        expected = eager.evaluate_shared_batch(xs[-1])
        assert graph._forward_policy_wdl_logits.outcome == "warmup"
        assert torch.equal(changed.policy, expected.policy)
        assert torch.equal(changed.wdl, expected.wdl)



def test_universal_profile_status_is_not_an_acceleration_claim():
    auto = inference_selection({"workers": 16}, mode="selfplay", contexts=128, batch_cap=64)
    assert auto["engine"] == "Universal" and auto["profile"] == "AUTO"
    assert auto["flags"]["prefetch_h2d"]["resolved"] == "OFF"
    assert auto["flags"]["prefetch_h2d"]["reason"] == "not_yet_qualified"
    baseline = inference_selection({"workers": 16, "inference_profile": "baseline"},
                                   mode="selfplay", contexts=128, batch_cap=64)
    assert baseline["flags"]["cuda_graphs"]["resolved"] == "OFF"
    assert any("BASELINE" in line for line in inference_lines(baseline))
    with pytest.raises(ValueError, match="baseline"):
        validate_execution_resources({"workers": 16, "inference_profile": "baseline", "cuda_graphs": True})
    validate_execution_resources({"workers": 16, "inference_batch_cap": 192,
                                  "total_active_contexts": 256, "active_games_per_worker": 16})


def test_arena_population_summary_uses_lifetime_totals_beyond_recent_window():
    from tools.arena_engine import _dispatch_population_summary

    workers, queue_wait = Samples(histogram=True), Samples()
    workers.extend([3] * 4096 + [1] * 4096)
    queue_wait.extend([4.0] * 4096 + [0.125] * 4096)
    telemetry = _dispatch_population_summary(workers, queue_wait)
    assert telemetry["cross_worker_inference_calls"] == 4096
    assert telemetry["cross_worker_inference_call_rate"] == .5
    assert telemetry["mean_workers_per_inference_call"] == 2.
    assert telemetry["workers_per_inference_call"]["count"] == 8192
    assert telemetry["workers_per_inference_call"]["recent_samples"] == 4096
    assert telemetry["queue_wait_ms_mean"] == 2.0625
    assert telemetry["queue_wait_ms_p95"] == .125
    with pytest.raises(TypeError):
        iter(workers)
