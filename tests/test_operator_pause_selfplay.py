"""CPU-only process teardown/restart with actual Torus9 search and target construction."""
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
import json
import multiprocessing as mp
import os
import time
from unittest.mock import patch

import pytest
import torch

from gocube_golden import torus9_adaptation as adapter
from gocube_golden.orchestrator_v2.execution_permit import _test_authority
from gocube_golden.orchestrator_v2 import pause
from gocube_golden.orchestrator_v2.pause import GenerationPaused, PausePaths, Snapshot
from gocube_golden.process_supervision import atomic_write_json
from gocube_golden.provenance import sha256_fingerprint
from gocube_golden.selfplay_engine import SharedMemorySpec
from gocube_golden.torus9_selfplay import (Torus9SelfPlayAdapter, _decode_torus9_shared_output,
                                           _make_torus9_cooperative_game)
from conftest import operator_entry
from test_torus9_pcr import CAPS, context


def _start_once(directory, context, game_id, client):
    (directory / game_id).touch(exist_ok=False)
    return _make_torus9_cooperative_game(context, game_id, client)


class CPUAdapter(Torus9SelfPlayAdapter):
    """Use a deterministic synthetic pass evaluator instead of a production model."""
    def __init__(self, paths, trigger):
        self.paths = paths
        self.trigger = trigger
        contract = adapter.PCRSearchContract(simulations=7, komi=1.5, pcr=CAPS, tree_reuse=True)
        self.worker_context = context(contract)
        self.shared_memory = SharedMemorySpec((5, 81), 82, 3, adapter.write_observation, _decode_torus9_shared_output)

    @property
    def worker_game_factory(self):
        if self.trigger in {"baseline", "normal"}:
            return super().worker_game_factory
        directory = self.paths.lineage / "started"
        directory.mkdir(parents=True, exist_ok=True)
        return partial(_start_once, directory)

    def infer_shared_batch(self, batch):
        if self.trigger == "move" and not hasattr(self, "requested"):
            # Advance the eight-minute drain deadline without a real eight-minute wait.
            atomic_write_json(self.paths.request, {"id": "cpu", "requested_at": time.time() - 480})
            self.requested = time.monotonic()
            self.await_signal()
        policy = torch.zeros((len(batch), 82))
        policy[:, -1] = 1.
        return policy, torch.full((len(batch), 3), 1 / 3)


def _batch_owner(root, mode, oracle=None, prefetch=False, committed=()):
    torch.set_num_threads(1)
    paths = PausePaths(root)
    paths.signal_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = Snapshot(paths.snapshot(1, "selfplay-0000"), {"parent": "synthetic", "generation": 1})
    scientific = CPUAdapter(paths, mode)
    if oracle is not None:
        from tools.arena_profiles.daoqi_referee import referee_contract
        scientific.worker_context = replace(scientific.worker_context,
                                            referee=referee_contract(1.5), daoqi_oracle=str(oracle))
    config = adapter.SelfPlayEngineConfig
    start_method = "fork" if mode in {"baseline", "normal"} else "spawn"

    def progress(done, total):
        if mode in {"drain", "full-drain"} and not hasattr(scientific, "requested"):
            atomic_write_json(paths.request, {"id": "drain", "requested_at": time.time()})
            scientific.requested = time.monotonic()
            scientific.await_signal()

    # Spawn starts a fresh interpreter without the parent pytest context.
    with operator_entry(), _test_authority(), ExitStack() as stack, \
            patch.object(adapter, "AdaptationSelfPlayAdapter", return_value=scientific), \
            patch.object(adapter, "SelfPlayEngineConfig",
                         side_effect=lambda **kw: replace(config(**kw), process_start_method=start_method)):
        pause_signal = None
        if mode != "baseline":
            if mode not in {"normal", "restart", "full-resume"}:
                stack.enter_context(patch.object(pause, "POLL_SECONDS", .01))
            stack.enter_context(pause.watch_pause(paths))
            pause_signal = stack.enter_context(paths.open_signal())
            def await_signal():
                while not pause_signal[0]:
                    assert time.monotonic() - scientific.requested < 5
                    time.sleep(.001)
            scientific.await_signal = await_signal
        def snapshot_factory():
            assert mode not in {"baseline", "normal"}, "normal self-play entered the snapshot path"
            return snapshot

        started = time.monotonic()
        observed = []

        def on_record(record, _active):
            observed.append(record.game_id)

        try:
            ids = [f"game-{n}" for n in range(4 if mode.startswith("full-") else 12)]
            batch = adapter.selfplay(None, checkpoint=None, run_id="cpu", ids=[key for key in ids if key not in committed],
                                     seed=1, device="cpu", workers=1, progress=progress,
                                     pause_signal=pause_signal, snapshot_factory=snapshot_factory,
                                     prefetch_batches=prefetch, on_record=on_record if prefetch else None,
                                     committed_game_ids=committed,
                                     recovering=mode not in {"baseline", "normal"} and snapshot.manifest.exists())
        except GenerationPaused as exc:
            outcome = {**exc.progress, "pause_seconds": time.monotonic() - scientific.requested}
        else:
            records = [record.to_dict() for record in batch.records]
            samples = []
            for record in batch.records:
                targets = adapter.game_targets(record)
                if targets is not None:
                    samples.append([record.game_id, {key: targets[key].tolist() for key in
                                   ("observation", "pi", "z", "ownership", "score", "legal", "visits")}])
            outcome = {"records": sha256_fingerprint(records), "samples": sha256_fingerprint(samples),
                       "ids": [record.game_id for record in batch.records]}
        if prefetch:
            outcome["on_record"] = observed
    assert not mp.active_children()
    atomic_write_json(root / "result.json", {**outcome, "seconds": time.monotonic() - started})


def _run_owner(root, mode, oracle=None, *, prefetch=False, committed=()):
    p = mp.get_context("spawn").Process(target=_batch_owner, args=(root, mode, oracle, prefetch, committed))
    p.start()
    p.join(timeout=120)
    if p.is_alive():
        p.kill()
        p.join()
        pytest.fail("synthetic self-play owner timed out")
    assert p.exitcode == 0
    return json.loads((root / "result.json").read_text())


def test_restart_drain_and_mid_move_match_continuous_cpu_records_and_targets(tmp_path):
    baseline = _run_owner(tmp_path / "baseline", "baseline")
    observed = _run_owner(tmp_path / "observed", "normal")
    root = tmp_path / "cycles"
    pauses = []
    for mode in ("drain", "move", "move"):
        paused = _run_owner(root, mode, prefetch=(mode == "move"))
        assert 0 < paused["completed_games"] < 12
        assert (paused["saved_games"] == 0) == (mode == "drain")
        pauses.append(paused["pause_seconds"])
        PausePaths(root).request.unlink()
    import shutil
    stale_root = tmp_path / "stale-snapshot-after-crash"
    # Branch the synthetic fixture before either resume touches its launch markers.
    shutil.copytree(root, stale_root)
    resumed = _run_owner(root, "restart", prefetch=True)
    for key in ("records", "samples", "ids"):
        assert resumed[key] == observed[key] == baseline[key]
    assert set(resumed["ids"]) == {path.name for path in (root / "started").iterdir()}
    assert len(set(resumed["ids"])) == 12
    print("CPU selfplay seconds", {"baseline": baseline["seconds"], "polling": observed["seconds"],
                                   "drain_and_two_snapshots": pauses})

    # A prior resumed process may have durably staged finished games and
    # crashed while the original pause snapshot still listed them suspended.
    saved = Snapshot(PausePaths(stale_root).snapshot(1, "selfplay-0000"), {"generation": 1})
    with saved.verified_payload(saved.manifest, json.loads(saved.manifest.read_text())).open("rb") as stream:
        _, _, suspended = adapter._GameUnpickler.load_snapshot(stream)
    one_staged = next(iter(suspended))
    restarted = _run_owner(stale_root, "restart", prefetch=True, committed=(one_staged,))
    assert restarted["ids"] == [key for key in baseline["ids"] if key != one_staged]
    assert one_staged not in restarted["on_record"]


def test_drain_saves_all_records_when_last_batch_is_fully_dispatched(tmp_path):
    paused = _run_owner(tmp_path, "full-drain")
    assert (paused["completed_games"], paused["saved_games"]) == (4, 0)
    PausePaths(tmp_path).request.unlink()
    assert _run_owner(tmp_path, "full-resume")["ids"] == [f"game-{n}" for n in range(4)]
    # One durable shard already owns games 0 and 1. The snapshot still has
    # all completed records; resuming a prefetching cohort must not replay or
    # re-emit the committed prefix.
    subset = _run_owner(tmp_path, "full-resume", prefetch=True,
                        committed=("game-0", "game-1"))
    assert subset["ids"] == ["game-2", "game-3"]
    assert set(subset["on_record"]) == {"game-2", "game-3"}


@pytest.mark.katago_reference
def test_daoqi_pause_restores_suspended_games_with_same_rules_and_targets(tmp_path):
    from tools.arena_profiles.daoqi_referee import prepare_oracle
    oracle, _ = prepare_oracle(1.5)
    baseline = _run_owner(tmp_path / "baseline", "baseline", oracle)
    root = tmp_path / "pause"
    paused = _run_owner(root, "move", oracle)
    assert paused["saved_games"] > 0
    PausePaths(root).request.unlink()
    relocated = tmp_path / "oracle"
    relocated.symlink_to(oracle)
    resumed = _run_owner(root, "restart", relocated)
    for key in ("records", "samples", "ids"):
        assert resumed[key] == baseline[key]


def _interrupt_save(directory):
    def partial(stream):
        stream.write(b"partial")
        stream.flush()
        os._exit(17)
    Snapshot(directory, {"generation": 1}).save(partial)


def test_process_exit_during_snapshot_keeps_previous_commit(tmp_path):
    directory = tmp_path / "runtime" / "pause" / "generation-0001" / "training"
    snapshot = Snapshot(directory, {"generation": 1})
    snapshot.save(lambda stream: stream.write(b"first complete snapshot"))
    p = mp.get_context("fork").Process(target=_interrupt_save, args=(directory,))
    p.start()
    p.join(10)
    assert p.exitcode == 17
    assert snapshot.load(lambda stream: stream.read()) == b"first complete snapshot"
    digest = json.loads(snapshot.manifest.read_text())["sha256"].split(":")[1]
    (directory / digest).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        snapshot.load(lambda stream: stream.read())


@pytest.mark.parametrize("rename_completed", [False, True])
def test_snapshot_collects_orphans_only_after_syncing_replacement_manifest(tmp_path, monkeypatch, rename_completed):
    directory = PausePaths(tmp_path).snapshot(1, "training")
    snapshot = Snapshot(directory, {"generation": 1})
    snapshot.save(lambda stream: stream.write(b"first"))
    old = snapshot.verified_payload(snapshot.manifest, json.loads(snapshot.manifest.read_text()))
    orphan = directory / "tmpabcdefgh"
    orphan.write_bytes(b"interrupted write")
    unrelated = directory / "notes.txt"
    unrelated.write_text("preserve")
    write_manifest = pause.atomic_write_json

    def interrupt(path, value, *, strict):
        assert old.read_bytes() == b"first"
        assert orphan.exists()
        if rename_completed:
            write_manifest(path, value)
        raise OSError("interrupted manifest")

    monkeypatch.setattr(pause, "atomic_write_json", interrupt)
    with pytest.raises(OSError, match="interrupted manifest"):
        snapshot.save(lambda stream: stream.write(b"second"))
    # If a crash rolls back the manifest rename, its previous payload is
    # still intact. If the rename survives, the new payload is complete.
    assert snapshot.load(lambda stream: stream.read()) == (b"second" if rename_completed else b"first")
    assert old.exists() and orphan.exists()
    monkeypatch.setattr(pause, "atomic_write_json", write_manifest)
    for _ in range(2):
        snapshot.save(lambda stream: stream.write(b"second"))
        assert snapshot.load(lambda stream: stream.read()) == b"second"
        assert not old.exists() and not orphan.exists()
    assert unrelated.read_text() == "preserve"
