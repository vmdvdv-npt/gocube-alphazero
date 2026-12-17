"""Durable, per-game staging for ordinary self-play ahead of shard publication."""

from __future__ import annotations

import pickle

from .board_mix import game_identity
from .pause import Snapshot
from ..torus9_adaptation import _GameUnpickler
from ..torus9_monolith import Torus9SelfPlayGameRecord, profile_id_for
from ..torus9_selfplay import torus9_game_seed


class OrdinaryReplaySpool:
    """Records are materialized one at a time, or one finished shard for publication."""

    def __init__(self, root, *, request, run_id, generation, master_seed, board):
        self.root = root
        self.request = request
        self.run_id = run_id
        self.generation = generation
        self.master_seed = master_seed
        self.board = board

    def identity(self, index):
        return game_identity(self.run_id, self.generation, index)

    def _snapshot(self, index):
        if type(index) is not int or index < 0:
            raise ValueError("Invalid ordinary self-play ordinal")
        return Snapshot(self.root / f"{index:06d}",
                        {"schema": "gocube-ordinary-replay-spool-v1", "request": self.request,
                         "index": index, "game_id": self.identity(index),
                         "board": self.board.width, "komi": self.board.komi,
                         "seed": self.master_seed})

    def _check(self, index, record):
        if (not isinstance(record, Torus9SelfPlayGameRecord) or record.game_id != self.identity(index)
                or record.run_id != self.run_id or record.master_seed != self.master_seed
                or record.game_seed != torus9_game_seed(self.master_seed, self.run_id, record.game_id)
                or record.checkpoint_artifact_hash != self.request["parent"]["sha256"]
                or record.profile_id != profile_id_for(self.board)
                or record.start_state.get("komi") != self.board.komi):
            raise ValueError("Ordinary self-play spool identity mismatch")
        return record

    def read(self, index):
        snapshot = self._snapshot(index)
        if snapshot.directory.resolve() != snapshot.directory or snapshot.manifest.is_symlink():
            raise ValueError("Ordinary self-play spool must be a private lineage directory")
        record = snapshot.load(_GameUnpickler.load_snapshot)
        return self._check(index, record) if record is not None else None

    def save(self, index, record):
        self._check(index, record)
        snapshot = self._snapshot(index)
        if snapshot.manifest.exists() or snapshot.manifest.is_symlink():
            raise ValueError("Duplicate ordinary self-play spool record")
        snapshot.save(lambda stream: pickle.dump(record, stream, protocol=5))

    def discard(self, indices):
        """Called only after publishing the authoritative replay shard marker."""
        for index in indices:
            snapshot = self._snapshot(index)
            if snapshot.directory.is_dir() and snapshot.directory.resolve() == snapshot.directory:
                snapshot.discard()
