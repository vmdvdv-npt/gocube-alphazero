from __future__ import annotations

import pytest

from tools.arena_engine import ArenaExecutionConfig, classify_arena_performance


@pytest.mark.parametrize(
    ("mean_batch", "status", "hard_failures", "warnings"),
    (
        (7.0, "SEVERE_WARNING", [], ["mean_inference_batch_rows"]),
        (10.0, "WARNING", [], ["mean_inference_batch_rows"]),
        (13.25, "HEALTHY", [], []),
        (14.0, "HEALTHY", [], []),
    ),
)
def test_standard_64_arena_performance_policy_boundaries(
    mean_batch: float,
    status: str,
    hard_failures: list[str],
    warnings: list[str],
):
    config = ArenaExecutionConfig(
        games=64,
        workers=16,
        games_per_worker=4,
        inference_batch_rows=64,
        inference_batch_wait_ms=1.0,
        device="cpu",
        strict_production=True,
    )

    policy = classify_arena_performance(mean_batch, config)

    assert policy["status"] == status
    assert policy["hard_failures"] == hard_failures
    assert policy["warnings"] == warnings
    assert policy["severe_warning_threshold"] == 9.0
    assert policy["healthy_minimum"] == 13.25
