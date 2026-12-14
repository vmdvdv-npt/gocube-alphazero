"""Durable operational state, separate from immutable generation artifacts."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
import logging
import mmap
import os
from pathlib import Path
import re
import threading
import time
from tempfile import NamedTemporaryFile

from ..process_supervision import atomic_write_json
from ..provenance import file_sha256


POLL_SECONDS = 60
DRAIN_SECONDS = 8 * 60
TARGET_PAUSE_SECONDS = 15 * 60
MAX_PAUSE_SECONDS = 30 * 60
_STAGE = re.compile(r"training|selfplay-[0-9]{4,}")
_PAYLOAD = re.compile(r"[0-9a-f]{64}")
_TEMPORARY = re.compile(r"\.payload-[a-z0-9_]+\.tmp|tmp[a-z0-9_]{8}|\.manifest\.json\.[0-9]+\.[0-9a-f]{32}\.tmp")
_LOG = logging.getLogger(__name__)

# The controller is the sole writer. Children only read this mapped byte.
RUNNING, DRAIN, SUSPEND = range(3)


@dataclass(frozen=True)
class PausePaths:
    lineage: Path

    @property
    def request(self):
        return self.lineage / "control" / "pause.json"

    def boundary_request(self):
        """Read durable intent at admission, independent of the worker poll timer."""
        try:
            return json.loads(self.request.read_text())
        except FileNotFoundError:
            return None

    def training_request(self):
        request = self.boundary_request()
        if request is not None:
            return dict(request, operation="pause")
        try:
            return dict(json.loads(self.request.with_name("soft-stop.json").read_text()), operation="stop")
        except FileNotFoundError:
            return None

    @property
    def resume(self):
        return self.request.with_name("resume.json")

    @property
    def signal_path(self):
        return self.lineage / "runtime" / "pause-signal"

    def open_signal(self):
        try:
            stream = self.signal_path.open("rb")
        except FileNotFoundError:
            return None  # Generation outside a continuous controller.
        with stream:
            return mmap.mmap(stream.fileno(), 1, access=mmap.ACCESS_READ)

    def consume_request(self):
        self.request.unlink()
        sync_directory(self.request.parent)

    @property
    def state(self):
        return self.lineage / "runtime" / "state.json"

    def generation_root(self, generation):
        return self.lineage / "runtime" / "pause" / f"generation-{generation:04d}"

    def snapshot(self, generation, stage):
        return self.generation_root(generation) / stage

    def snapshot_manifest(self, progress):
        ref = progress.get("snapshot")
        if ref is None:
            return None
        if not _STAGE.fullmatch(ref["stage"]):
            raise ValueError("invalid pause snapshot stage")
        manifest = self.snapshot(progress["generation"], ref["stage"]) / "manifest.json"
        if file_sha256(manifest) != ref["manifest_sha256"]:
            raise ValueError("confirmed pause manifest differs from saved lineage state")
        return manifest

    def retire_paused_result(self, progress):
        result = self.lineage / "runtime" / "results" / f"train-one-{progress['generation']:04d}.json"
        try:
            saved = json.loads(result.read_text())
        except FileNotFoundError:
            return
        if saved.get("schema") == "gocube-generation-paused-v1" and saved["request_id"] == progress["id"]:
            result.unlink()
            sync_directory(result.parent)

    def discard_committed_generation(self, generation):
        root = self.generation_root(generation)
        if not root.is_dir() or root.resolve() != root:
            return
        for directory in root.iterdir():
            if _STAGE.fullmatch(directory.name) and not directory.is_symlink() and directory.is_dir():
                Snapshot(directory, None).discard()
        _remove_if_empty(root)


class GenerationPaused(Exception):
    def __init__(self, progress):
        super().__init__("generation reached a durable pause boundary")
        self.progress = progress


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _ensure_directory(path):
    if not path.is_dir():
        _ensure_directory(path.parent)
        path.mkdir(exist_ok=True)
        sync_directory(path.parent)


def _remove_if_empty(path):
    if not any(path.iterdir()):
        path.rmdir()
        sync_directory(path.parent)


class Snapshot:
    """Single writer under the workflow lease, after authorization of any resume."""

    def __init__(self, directory, identity):
        self.directory = directory
        self.identity = identity
        self.manifest = directory / "manifest.json"

    def save(self, write):
        if self.directory.resolve() != self.directory:
            raise ValueError("pause snapshots require a private lineage directory")
        _ensure_directory(self.directory)
        with NamedTemporaryFile(dir=self.directory, prefix=".payload-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                write(stream)
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        try:
            digest = file_sha256(temporary)
            destination = self.directory / digest.split(":")[1]
            os.replace(temporary, destination)
            sync_directory(self.directory)
            atomic_write_json(self.manifest, {"schema": 1, "identity": self.identity, "sha256": digest}, strict=True)
        finally:
            temporary.unlink(missing_ok=True)

        # The payload was synced before installing the manifest. A failure
        # before the directory sync above must leave the previous payload in place.
        try:
            self._collect(keep=destination.name)
        except OSError:
            _LOG.warning("Could not clean superseded pause payloads in %s", self.directory, exc_info=True)

    def _collect(self, *, keep=None):
        for path in self.directory.iterdir():
            if path.name != keep and (_PAYLOAD.fullmatch(path.name) or _TEMPORARY.fullmatch(path.name)):
                if not path.is_symlink() and path.is_file():
                    path.unlink(missing_ok=True)
        sync_directory(self.directory)

    def discard(self):
        if self.manifest.is_symlink():
            return
        # Once the generation commit supersedes this stage, retire its
        # manifest before unlinking any payload it referenced.
        self.manifest.unlink(missing_ok=True)
        sync_directory(self.directory)
        self._collect()
        _remove_if_empty(self.directory)

    def reference(self):
        return {"stage": self.directory.name, "manifest_sha256": file_sha256(self.manifest)}

    @staticmethod
    def verified_payload(manifest, saved):
        digest = saved["sha256"]
        if (saved["schema"] != 1
                or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest)):
            raise ValueError("pause manifest identity mismatch")
        path = manifest.parent / digest.split(":")[1]
        if file_sha256(path) != digest:
            raise ValueError("pause snapshot SHA-256 mismatch")
        return path

    def load(self, read):
        if not self.manifest.exists():
            return None
        saved = json.loads(self.manifest.read_text())
        if self.identity != saved["identity"]:
            raise ValueError("pause manifest identity mismatch")
        path = self.verified_payload(self.manifest, saved)
        with path.open("rb") as stream:
            return read(stream)


@contextmanager
def watch_pause(paths):
    """Keep one poll schedule across shards, optimizer steps and generations.

    Map the same inode on controller reattachment so an existing child sees
    the recovered signal. The durable request is authoritative after a reboot.
    """
    with paths.signal_path.open("a+b") as stream:
        if not os.fstat(stream.fileno()).st_size:
            stream.write(bytes([RUNNING]))
            stream.flush()
        signal = mmap.mmap(stream.fileno(), 1)
    stopped = threading.Event()
    request = None
    error = None

    def poll():
        nonlocal request
        try:
            raw = paths.request.read_bytes()
        except FileNotFoundError:
            if signal[0] != RUNNING:
                signal[0] = RUNNING
            return
        request = json.loads(raw)
        remaining = request["requested_at"] + DRAIN_SECONDS - time.time()
        signal[0] = DRAIN if remaining > 0 else SUSPEND

    def observe():
        nonlocal error
        try:
            while request is None:
                if stopped.wait(POLL_SECONDS):
                    return
                poll()
            remaining = request["requested_at"] + DRAIN_SECONDS - time.time()
            if not stopped.wait(max(0, remaining)):
                signal[0] = SUSPEND
        except Exception as exc:
            error = exc

    def observed_request():
        if error is not None:
            raise RuntimeError("pause monitor failed") from error
        return request

    with signal:
        poll()
        watcher = threading.Thread(target=observe, name="operator-pause", daemon=True)
        watcher.start()
        try:
            yield observed_request
        finally:
            stopped.set()
            watcher.join()
