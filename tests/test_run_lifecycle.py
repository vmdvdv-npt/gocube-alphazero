from __future__ import annotations

import json
from pathlib import Path

import pytest

import gocube_golden.run_storage as run_storage
from gocube_golden.run_lifecycle import archive_lineage, discard_lineage


def _lineage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lineage_id: str = "life-test") -> Path:
    monkeypatch.setattr(run_storage, "RUNS_ROOT", tmp_path / "runs")
    root = run_storage.active_lineage_dir("cube4", lineage_id)
    manifest = {
        "lineage_id": lineage_id,
        "topology": "cube4",
        "status": "ACTIVE",
        "parent_checkpoint": None,
        "git_commit": "deadbeef",
        "config_fingerprint": "sha256:config",
        "created_at": "2026-09-16T00:00:00+00:00",
        "checkpoint_hashes": {"checkpoints/M1.pt": "sha256:model-one"},
    }
    run_storage.create_lineage(
        "cube4",
        lineage_id,
        manifest=manifest,
        extra_directories=("runtime",),
    )
    (root / "runtime" / "state.json").write_text(
        json.dumps({"state":"COMPLETED"}), encoding="utf-8"
    )
    (root / "checkpoints" / "M1.pt").write_text("heavy", encoding="utf-8")
    return root


def test_archive_moves_whole_lineage_without_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    active = _lineage(tmp_path, monkeypatch)
    target = archive_lineage(repo_root=tmp_path, lineage_id="life-test")
    assert not active.exists()
    assert target == run_storage.archived_lineage_dir("cube4", "life-test")
    assert (target / "checkpoints" / "M1.pt").read_text() == "heavy"
    manifest = json.loads((target / "manifest.json").read_text())
    assert manifest["status"] == "ARCHIVED"


def test_discard_requires_explicit_confirmation_data_and_retains_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    active = _lineage(tmp_path, monkeypatch)
    record = discard_lineage(
        repo_root=tmp_path,
        lineage_id="life-test",
        reason="duplicate broken experiment",
        useful_result="none",
    )
    assert not active.exists()
    assert record.is_file()
    text = record.read_text()
    assert "Status: DISCARDED" in text
    assert "duplicate broken experiment" in text
    assert "Useful result: none" in text


def test_discard_refuses_referenced_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    active = _lineage(tmp_path, monkeypatch)
    evaluation = tmp_path / "runs" / "cube4" / "evaluations" / "compare" / "manifest.json"
    evaluation.parent.mkdir(parents=True)
    evaluation.write_text(
        json.dumps({"reference_sha256":"sha256:model-one"}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="reference"):
        discard_lineage(
            repo_root=tmp_path,
            lineage_id="life-test",
            reason="superseded",
            useful_result="none",
        )
    assert active.exists()


@pytest.mark.parametrize("operation", ["archive", "discard"])
def test_lifecycle_excludes_writer_and_live_descendants(tmp_path, monkeypatch, operation):
    import fcntl
    import os
    root = _lineage(tmp_path, monkeypatch)

    def act():
        if operation == "archive":
            return archive_lineage(repo_root=tmp_path, lineage_id=root.name)
        return discard_lineage(repo_root=tmp_path, lineage_id=root.name, reason="fixture", useful_result="none")

    directory = tmp_path / "runs/cube4/orchestration/workflows/.lineage-locks"
    directory.mkdir(parents=True)
    with (directory / (root.name + ".lock")).open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="locked"):
            act()
    (root / "runtime/active-child.json").write_text(json.dumps({"process_group": os.getpgrp()}))
    with pytest.raises(RuntimeError, match="child"):
        act()
    assert json.loads((root / "manifest.json").read_text())["status"] == "ACTIVE"
    assert not (tmp_path / "docs").exists()


def test_replay_digest_and_shared_reader_prevent_discard(tmp_path, monkeypatch):
    from gocube_golden.artifact_catalog import ArtifactCatalog, sha256_file
    from gocube_golden.orchestrator_v2.workflow import WorkflowRunner, WorkflowSpec

    active = _lineage(tmp_path, monkeypatch)
    replay = active / "replay" / "fixture.pt"
    replay.parent.mkdir(exist_ok=True)
    replay.write_bytes(b"synthetic replay")
    catalog = ArtifactCatalog.initialize(active / "runtime/artifact-catalog.json", root=active,
                                         lineage_id=active.name)
    catalog.register_generation(1, [dict(path="replay/fixture.pt", sha256=sha256_file(replay),
                                         size_bytes=replay.stat().st_size)])
    spec = WorkflowSpec.from_dict({"workflow_id": "reader", "topology": "torus9", "steps": [
        {"step_id": "read", "action": "continuous_training",
         "config": {"lineage_id": "other", "parent_checkpoint": {"lineage_id": active.name}}}]})
    workflows = tmp_path / "runs/torus9/orchestration/workflows"
    with WorkflowRunner(spec, root=workflows / "reader")._exclusive_lock(controller=False):
        with pytest.raises(RuntimeError, match="locked"):
            archive_lineage(repo_root=tmp_path, lineage_id=active.name)
    reference = tmp_path / "runs/torus13/archive/kept/replay/history.jsonl"
    reference.parent.mkdir(parents=True)
    reference.write_text(json.dumps({"sha": sha256_file(replay)}) + "\n")
    with pytest.raises(RuntimeError, match="history.jsonl"):
        discard_lineage(repo_root=tmp_path, lineage_id=active.name, reason="test", useful_result="none")
    assert replay.is_file()
