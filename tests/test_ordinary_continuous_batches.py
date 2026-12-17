"""Continuous execution preserves existing scientific replay boundaries."""
from types import SimpleNamespace

import pytest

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
    from gocube_golden.orchestrator_v2._ordinary_replay_spool import OrdinaryReplaySpool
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
    for mode in ("serial", "continuous", "crash-resume"):
        streaming = mode != "serial"
        runs = tmp_path / mode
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
        resolved = ResolvedGenerationInput(parent, 1, effective, OutputLineage("torus9", root.name, root))
        runner = GenerationRunner(production_path_for("torus9"))
        spooled = []
        store = OrdinaryReplaySpool.save
        if mode == "crash-resume":
            def interrupt(self, index, record):
                store(self, index, record)
                spooled.append(record.game_id)
                raise InterruptedError("simulated exit after durable write before acknowledgement")

            with monkeypatch.context() as crash, operator_entry(), _test_authority():
                crash.setattr(OrdinaryReplaySpool, "save", interrupt)
                with pytest.raises(InterruptedError, match="after durable write"):
                    runner.run(resolved)
            assert len(spooled) == 1
            assert len(list((root / "replay" / ".ordinary-staging").glob("*/*/manifest.json"))) == 1

        def reject_replay(self, index, record):
            assert record.game_id not in spooled
            store(self, index, record)

        with monkeypatch.context() as resume, operator_entry(), _test_authority():
            resume.setattr(OrdinaryReplaySpool, "save", reject_replay)
            outcome = runner.run(resolved)
        assert not list((root / "replay" / ".ordinary-staging").glob("*/*/manifest.json"))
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

    baseline, *optimized_arms = evidence
    for optimized in optimized_arms:
        assert [row["game_id"] for row in baseline[1]] == [row["game_id"] for row in optimized[1]]
        for before, after in zip(baseline[1], optimized[1]):
            assert before.keys() == after.keys()
            assert all(torch.equal(v, after[k]) if torch.is_tensor(v) else v == after[k] for k, v in before.items())
        assert baseline[2] == optimized[2]
        assert all(torch.equal(v, optimized[0][k]) for k, v in baseline[0].items())


def test_ordinary_game_spool_refuses_corrupt_record_or_changed_komi(tmp_path):
    import json
    from dataclasses import replace

    from gocube_golden.board_spec import TORUS9
    from gocube_golden.orchestrator_v2._ordinary_replay_spool import OrdinaryReplaySpool
    from gocube_golden.torus9_monolith import Torus9SelfPlayGameRecord, profile_id_for
    from gocube_golden.torus9_selfplay import torus9_game_seed

    actor = "sha256:" + "a" * 64
    root = tmp_path / "spool"
    opts = {"request": {"parent": {"sha256": actor}}, "run_id": "test-run", "generation": 7, "master_seed": 99}
    spool = OrdinaryReplaySpool(root, board=TORUS9, **opts)
    key = spool.identity(0)
    record = Torus9SelfPlayGameRecord(
        "test-run", key, profile_id_for(TORUS9), "", "", "", "S1", "", actor, "", "", True, 99,
        torus9_game_seed(99, "test-run", key), {"komi": 1.5}, (), (), "BLACK", None,
    )
    assert spool.read(0) is None
    spool.save(0, record)
    assert spool.read(0) == record
    with pytest.raises(ValueError, match="Duplicate"):
        spool.save(0, record)
    with pytest.raises(ValueError, match="identity"):
        OrdinaryReplaySpool(root, board=replace(TORUS9, komi=5.5), **opts).read(0)
    manifest = root / "000000" / "manifest.json"
    digest = json.loads(manifest.read_text())["sha256"].split(":")[1]
    (manifest.parent / digest).write_bytes(b"corrupted staging payload")
    with pytest.raises(ValueError, match="SHA-256"):
        spool.read(0)
