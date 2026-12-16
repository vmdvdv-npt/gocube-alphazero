"""Continuous execution preserves existing scientific replay boundaries."""
from types import SimpleNamespace

from gocube_golden.orchestrator_v2.board_mix import training_batches


def test_continuous_coalesces_identical_board_and_budget_only():
    board = object()
    large = object()
    items = [(0, 128, board, True), (128, 128, board, False),
             (256, 128, board, False), (384, 64, large, True)]
    waves = [[item] for item in items]
    plan = SimpleNamespace(shard_budgets={0: 512, 128: 512, 256: 128, 384: 128})
    assert list(training_batches(waves, plan, True)) == [
        (True, items[:2]), (False, items[2:3]), (False, items[3:])]
    assert list(training_batches(waves, plan, False)) == [(False, wave) for wave in waves]


def test_parallel_mixed_waves_are_not_reordered_or_coalesced():
    first, second = object(), object()
    mixed = [[(0, 128, first, True), (256, 128, second, True)],
             [(128, 128, first, False), (384, 128, second, False)]]
    assert list(training_batches(mixed, None, True)) == [(False, wave) for wave in mixed]
