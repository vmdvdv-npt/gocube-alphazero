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
        (True, waves[:2]), (False, items[2:3]), (False, items[3:])]
    assert list(training_batches(waves, plan, False)) == [(False, wave) for wave in waves]


def test_parallel_mixed_waves_keep_order_and_worker_shares():
    first, second = object(), object()
    mixed = [[(0, 128, first, True), (256, 128, second, True)],
             [(128, 128, first, False), (384, 128, second, False)]]
    assert list(training_batches(mixed, None, True)) == [(True, mixed)]
    tail = [(512, 128, second, False)]
    assert list(training_batches(mixed + [tail], None, True)) == [(True, mixed), (False, tail)]
    changed = [mixed[0], list(reversed(mixed[1]))]
    assert list(training_batches(changed, None, True)) == [(False, wave) for wave in changed]


def test_ordinary_pcr_generation_streams_replay_without_changing_targets(tmp_path, monkeypatch):
    """Real CPU owner, search workers and optimizer; only the shard size is shrunk for the fixture."""
    from dataclasses import asdict
    import gzip
    from pathlib import Path
    import json

    import torch

    from conftest import operator_entry
    from gocube_golden.artifact_graph import CheckpointRef, EffectiveConfig
    from gocube_golden.artifact_resolver import ArtifactResolver
    from gocube_golden.board_spec import TORUS9
    from gocube_golden.orchestrator_v2 import operator_job
    from gocube_golden.orchestrator_v2.board_mix import BoardMix
    from gocube_golden.orchestrator_v2.execution_permit import _test_authority
    from gocube_golden.orchestrator_v2.generation_runner import GenerationRunner, OutputLineage, ResolvedGenerationInput
    from gocube_golden.orchestrator_v2.production_lineage import ProductionLineage
    from gocube_golden.orchestrator_v2.topology_binding import production_path_for
    from gocube_golden.provenance import file_sha256
    from gocube_golden.torus9_five_channel_training import SCHEMA
    from gocube_golden.torus9_m137_5ch import MLV_ARCHITECTURE_ID
    from test_five_channel_boards import scratch_parent

    torch.set_num_threads(1)
    path = tmp_path / "S1.pt"
    with operator_entry():
        scratch_parent(path, MLV_ARCHITECTURE_ID)
    ref = CheckpointRef("torus9", "source", path.stem, 0, path.name, file_sha256(path))
    base = EffectiveConfig(
        topology="torus9",
        compatibility={"input_channels": 5, "board_spec": asdict(TORUS9),
                       "architecture_id": MLV_ARCHITECTURE_ID, "target_fingerprint": TORUS9.target_fingerprint()},
        self_play={"komi": 1.5}, training={"optimizer": "Adam", "weight_decay": 0., "l2_sp": False},
        replay={"cap": None}, execution={"training_master_seed": 7, "selfplay_master_seed": 99},
        extensions={"training_driver": SCHEMA, "scratch_parent": ref.to_dict()})
    parent = SimpleNamespace(ref=ref, path=path, generation=0, effective_config=SimpleNamespace(config=base))
    monkeypatch.setattr(operator_job, "resolve_parent", lambda *a, **kw: parent)

    def two_shards(mix):
        board = mix.board(next(iter(mix.games)))
        yield [(0, 3, board, True)]
        yield [(3, 3, board, False)]

    monkeypatch.setattr(BoardMix, "waves", two_shards)
    evidence = []
    for streaming in (False, True):
        runs = tmp_path / ("continuous" if streaming else "serial")
        raw = {"schema": operator_job.SCHEMA, "run_id": "test-run", "parent": "source/S1",
               "training": {"iterations": 1, "games_per_iteration": 6, "updates_per_iteration": 1,
                            "mcts_simulations": 2, "batch_size": 2},
               "execution": {"workers": 1, "active_games_per_worker": 2,
                             "prefetch_batches": streaming, "continuous_selfplay_queue": streaming},
               "self_play": {"board_mix": {"9": 1}, "komi_schedule": {"1.5": 1, "2.5": 1},
                             "referee": "golden-2", "search_mode": "pcr",
                             "pcr": {"cheap_simulations": 1, "full_simulations": 2, "full_probability": .995}}}
        plan = operator_job.compile_job(raw, runs_root=runs)
        cfg = plan["workflow"]["steps"][0]["config"]["effective_config"]
        cfg["execution"]["device"] = "cpu"
        root, effective = ProductionLineage(runs).prepare(
            topology="torus9", lineage_id="test-run", parent=parent, effective_config=EffectiveConfig.from_dict(cfg),
            experiment_id="test", arm_id="test")
        with operator_entry(), _test_authority():
            outcome = GenerationRunner(production_path_for("torus9")).run(
                ResolvedGenerationInput(parent, 1, effective, OutputLineage("torus9", root.name, root)))
        saved = torch.load(ArtifactResolver(runs).checkpoint(outcome.checkpoint).path, weights_only=True)
        assert saved["ordinary_update"] == 1
        shards = saved["replay_buckets"][-1]["shards"]
        assert [item["games"] for item in shards] == [3, 3]
        games = []
        traces = []
        for shard in shards:
            artifact = Path(shard["path"])
            games.extend(torch.load(artifact, weights_only=True)["games"])
            with gzip.open(artifact.with_suffix(".games.jsonl.gz"), "rt") as stream:
                traces.extend(json.loads(row) for row in stream)
        evidence.append((saved["model_state_dict"], games, traces))
        assert bool(list((root / "replay").glob("*.cohort-telemetry.json"))) is streaming

    baseline, optimized = evidence
    assert [row["game_id"] for row in baseline[1]] == [row["game_id"] for row in optimized[1]]
    for before, after in zip(baseline[1], optimized[1]):
        assert before.keys() == after.keys()
        assert all(torch.equal(v, after[k]) if torch.is_tensor(v) else v == after[k] for k, v in before.items())
    assert baseline[2] == optimized[2]
    assert all(torch.equal(v, optimized[0][k]) for k, v in baseline[0].items())
