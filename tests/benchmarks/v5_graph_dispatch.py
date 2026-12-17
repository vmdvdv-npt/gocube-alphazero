"""Synthetic shared-slot benchmark. Run with PYTHONPATH=. python tests/benchmarks/v5_graph_dispatch.py."""
from dataclasses import replace
from queue import Queue
from time import perf_counter

import torch

from gocube_golden.inference import BatchedPolicyWDLInferenceOwner
from gocube_golden.torus9_m137_5ch import MultiValueGraphNet, TORUS9
from selfplay_engine import SharedMemorySpec, _CentralInference, _Request


def measure(model, slots, graphs):
    shape = model.board.observation_shape
    owner = BatchedPolicyWDLInferenceOwner(
        model, device="cuda", expected_observation_shape=shape,
        expected_policy_size=82, forward_policy_wdl_logits=model)
    if graphs:
        owner.enable_cuda_graphs(baseline=True)
    inputs = [torch.randn(slots, *shape) for _ in range(16)]
    responses = [[Queue()] for _ in inputs]
    broker = _CentralInference(Queue(), responses, None, batch_cap=64, wait_ms=1., device="cuda",
        shared_spec=SharedMemorySpec(shape, 82, 3, lambda *_: None, lambda *_: None),
        infer_shared_batch=owner.evaluate_shared_batch, shared_inputs=inputs,
        shared_policy=[torch.empty(slots, 82) for _ in inputs],
        shared_wdl=[torch.empty(slots, 3) for _ in inputs])
    # Alternate two groups of eight workers. No game logic, queue wait or IPC.
    for i in range(160):
        if i == 40:
            start = perf_counter()
        workers = range(i % 2 * 8, i % 2 * 8 + 8)
        broker._dispatch([_Request(w, 0, i, slot_ids=tuple(range(slots)),
                                   broker_received_at=perf_counter()) for w in workers])
        for w in workers:
            responses[w][0].get_nowait()
    print(slots, graphs, round(120 * 8 * slots / (perf_counter() - start)), "rows/s", flush=True)


if __name__ == "__main__":
    torch.manual_seed(123)
    torch.set_num_threads(1)
    model = MultiValueGraphNet(hidden=128, blocks=16, board=replace(TORUS9, komi=4.5))
    for slots in (4, 8):
        for graphs in (False, True, True, False):
            measure(model, slots, graphs)
