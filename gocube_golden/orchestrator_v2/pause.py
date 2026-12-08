"""Durable operational state, separate from immutable generation artifacts."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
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
MAX_PAUSE_SECONDS = 30 * 60

# The controller is the sole writer. Children only read this mapped byte.
RUNNING, DRAIN, SUSPEND = range(3)


@dataclass(frozen=True)
class PausePaths:
    lineage: Path

    @property
    def request(self):
        return self.lineage / "control" / "pause.json"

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
        _sync_directory(self.request.parent)

    @property
    def state(self):
        return self.lineage / "runtime" / "state.json"

    def snapshot(self, generation, stage):
        return self.lineage / "runtime" / "pause" / f"generation-{generation:04d}" / stage


class GenerationPaused(Exception):
    def __init__(self, progress):
        super().__init__("generation reached a durable pause boundary")
        self.progress = progress


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _ensure_directory(path):
    if not path.is_dir():
        _ensure_directory(path.parent)
        path.mkdir(exist_ok=True)
        _sync_directory(path.parent)


class Snapshot:
    """Publish the payload before replacing the single manifest commit point."""

    def __init__(self, directory, identity):
        self.directory = directory
        self.identity = identity
        self.manifest = directory / "manifest.json"

    def save(self, write):
        _ensure_directory(self.directory)
        with NamedTemporaryFile(dir=self.directory, delete=False) as stream:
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
            _sync_directory(self.directory)
            atomic_write_json(self.manifest, {"schema": 1, "identity": self.identity, "sha256": digest})
            _sync_directory(self.directory)
        finally:
            temporary.unlink(missing_ok=True)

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
