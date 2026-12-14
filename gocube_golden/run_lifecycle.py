"""Lifecycle operations for completed/recoverable training lineages.

These helpers implement the repository Run Storage and Archiving Policy:
archive moves a whole lineage without copying; discard requires an explicit
reason, conservatively checks references, writes the required short Markdown
record, and only then removes the heavy lineage directory.
"""
from __future__ import annotations

from datetime import datetime, timezone
import os
import fcntl
from contextlib import ExitStack, contextmanager
from pathlib import Path
import shutil
import subprocess
from typing import Mapping

from .process_supervision import atomic_write_json, atomic_write_text, process_group_exists, read_json


RUNNING_STATES = frozenset({"RUNNING", "SOFT_STOP_REQUESTED"})


def discover_active_lineage(repo_root: str | Path, lineage_id: str) -> Path:
    if not lineage_id or Path(lineage_id).name != lineage_id or lineage_id in (".", "..") or "\\" in lineage_id:
        raise ValueError("lineage id must be one safe path component")
    matches = [base / lineage_id for base in (Path(repo_root).resolve() / "runs").glob("*/active")
               if (base / lineage_id / "manifest.json").is_file()]
    if not matches:
        raise FileNotFoundError(f"Active lineage not found: {lineage_id}")
    if len(matches) != 1:
        raise RuntimeError(f"Lineage id is ambiguous across topologies: {lineage_id}")
    return matches[0]


def _git_sha(repo_root: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _assert_not_running(lineage_root: Path) -> dict[str, object]:
    state_path = lineage_root / "runtime" / "state.json"
    if not state_path.is_file():
        raise ValueError("Lineage runtime state is missing")
    state = read_json(state_path)
    if str(state.get("state")) in RUNNING_STATES:
        raise RuntimeError("Cannot archive/discard a running lineage")
    lock = lineage_root / "runtime" / "orchestrator.lock"
    if lock.exists():
        raise RuntimeError("Cannot archive/discard while orchestrator lock exists")
    return state


def lineage_lock_path(workflows: Path, lineage_id: str) -> Path:
    directory = workflows / ".lineage-locks"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / (lineage_id + ".lock")


def assert_child_exited(lineage_root: Path):
    child = lineage_root / "runtime/active-child.json"
    if child.exists():
        group = read_json(child).get("process_group")
        if type(group) is not int or group <= 1 or process_group_exists(group):
            raise RuntimeError(f"{lineage_root.name} has an unresolved supervised child")


@contextmanager
def _exclusive(repo_root, lineage_id):
    root = Path(repo_root).resolve()
    source = discover_active_lineage(root, lineage_id)
    topology = source.parent.parent.name
    if source.resolve() != source or (source / "manifest.json").is_symlink():
        raise ValueError("Unsafe lineage path")
    with ExitStack() as locks:
        # Single-size collections are controlled by a Torus9 workflow.
        for name in sorted({topology, "torus9"}):
            workflows = root / "runs" / name / "orchestration/workflows"
            handle = locks.enter_context(lineage_lock_path(workflows, lineage_id).open("a+"))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("Lineage is locked by a running operation") from exc
        if discover_active_lineage(root, lineage_id) != source:
            raise RuntimeError("Lineage moved while acquiring lock")
        manifest = read_json(source / "manifest.json")
        if (manifest.get("lineage_id") != lineage_id or manifest.get("topology") != topology
                or manifest.get("status") != "ACTIVE"):
            raise ValueError("Expected matching ACTIVE lineage manifest")
        assert_child_exited(source)
        _assert_not_running(source)
        yield source, manifest


def archive_lineage(*, repo_root: str | Path, lineage_id: str) -> Path:
    root = Path(repo_root).resolve()
    with _exclusive(root, lineage_id) as (lineage_root, manifest):
        topology = str(manifest["topology"])
        target = root / "runs" / topology / "archive" / lineage_id
        if target.resolve() != target:
            raise ValueError("Unsafe archive path")
        if target.exists():
            raise FileExistsError(f"Archive target already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        os.rename(lineage_root, target)
        manifest["status"] = "ARCHIVED"
        manifest["archived_at"] = datetime.now(timezone.utc).isoformat()
        try:
            atomic_write_json(target / "manifest.json", manifest, strict=True)
        except BaseException:
            if read_json(target / "manifest.json").get("status") == "ACTIVE":
                os.rename(target, lineage_root)
            raise
        return target


def _external_references(
    repo_root: Path,
    lineage_root: Path,
    lineage_id: str,
    checkpoint_hashes: Mapping[str, object],
) -> list[str]:
    needles = {str(lineage_id), *(str(value) for value in checkpoint_hashes.values())}
    findings: list[str] = []
    runs_root = repo_root / "runs"
    if not runs_root.exists():
        return findings
    catalog = lineage_root / "runtime/artifact-catalog.json"
    if catalog.is_file():
        from .artifact_catalog import ArtifactCatalog
        for path, entry in ArtifactCatalog.load(catalog, root=lineage_root).entries.items():
            if path.startswith(("replay/", "checkpoints/")):
                needles.add(entry["sha256"])
    for path in runs_root.rglob("*"):
        if lineage_root in path.parents:
            continue
        if path.is_symlink() and path.resolve().is_relative_to(lineage_root):
            findings.append(str(path.relative_to(repo_root)))
        if path.suffix not in {".json", ".jsonl"} or not path.is_file():
            continue
        # The writer's registration describes its own outputs. Other jobs
        # and retained evaluations still count, even after their owner moved.
        parts = path.relative_to(runs_root).parts
        if (len(parts) >= 5 and parts[1] == "orchestration" and parts[2] in {"workflows", "jobs"}
                and parts[3] == lineage_id):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise RuntimeError(f"Cannot check references in {path}") from exc
        if any(needle and needle in text for needle in needles):
            findings.append(str(path.relative_to(repo_root)))
    return sorted(set(findings))


def discard_lineage(
    *,
    repo_root: str | Path,
    lineage_id: str,
    reason: str,
    useful_result: str,
) -> Path:
    root = Path(repo_root).resolve()
    reason = str(reason).strip()
    useful_result = str(useful_result).strip()
    if not reason:
        raise ValueError("Discard requires an explicit non-empty reason")
    if not useful_result:
        raise ValueError("Discard requires an explicit useful-result statement (use 'none' if applicable)")
    with _exclusive(root, lineage_id) as (lineage_root, manifest):
        checkpoint_hashes = manifest.get("checkpoint_hashes")
        if not isinstance(checkpoint_hashes, Mapping):
            raise ValueError("Lineage manifest checkpoint_hashes is malformed")
        references = _external_references(
            root, lineage_root, lineage_id, checkpoint_hashes
        )
        if references:
            raise RuntimeError(
                "Discard refused because retained artifacts reference this lineage/checkpoints: "
                + ", ".join(references[:20])
            )

        now = datetime.now(timezone.utc)
        record_dir = root / "docs" / "experiments" / "discarded"
        record = record_dir / f"{now.strftime('%Y%m%d')}-{lineage_id}.md"
        if record.exists():
            raise FileExistsError(f"Discard record already exists: {record}")
        manifest["status"] = "DISCARDED"
        manifest["discarded_at"] = now.isoformat()
        manifest["discard_reason"] = reason
        text = "\n".join(
            [
                f"# Discarded training lineage `{lineage_id}`",
                "",
                f"Run: `{lineage_id}`",
                "Status: DISCARDED",
                f"Date: {now.date().isoformat()}",
                f"Reason: {reason}",
                f"Useful result: {useful_result}",
                f"PR / commit: `{_git_sha(root)}`",
                f"Topology: `{manifest.get('topology')}`",
                f"Config fingerprint: `{manifest.get('config_fingerprint')}`",
                "",
            ]
        )
        atomic_write_text(record, text, strict=True)
        atomic_write_json(lineage_root / "manifest.json", manifest, strict=True)
        shutil.rmtree(lineage_root)
        return record


__all__ = ["archive_lineage", "discard_lineage"]
