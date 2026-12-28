"""Persistent CUDA Daoqi JSON Analysis player for the cooperative Torus9 Arena."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import subprocess
import threading
from typing import ClassVar, Mapping, Sequence

from gocube_golden.provenance import file_sha256
from gocube_golden.state import PASS
from tools.daoqi.positions import RULES, colored
from tools.daoqi.qualify import ANALYSIS_OPTIONS, COMMON_OPTIONS, CUDA_OPTIONS, MODEL_HASH, UPSTREAM


NAME = "DAOQI-daoqi-s60820864-d11149172"
ARCHITECTURE = "b20c256"
KOMI = 1.5
DEFAULT_TIMEOUT = 60.0


class DaoqiPlayerError(RuntimeError):
    pass


@dataclass(frozen=True)
class DaoqiOptions:
    installation: Path
    visits: int = 64
    precision: str = "fp32"
    capacity: int = 64
    analysis_workers: int = 64
    timeout_seconds: float = DEFAULT_TIMEOUT
    board_size: int = 9
    tree_reuse: bool = False
    tree_reuse_protocol: int = 1

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DaoqiOptions:
        allowed = {"engine", "installation", "visits", "precision", "capacity",
                   "analysis_workers", "timeout_seconds", "board_size", "tree_reuse", "tree_reuse_protocol"}
        if set(raw) - allowed or raw.get("engine") != "daoqi":
            raise ValueError("external_player requires engine=daoqi and supported Daoqi options")
        location = raw.get("installation")
        if not isinstance(location, str) or not Path(location).is_absolute():
            raise ValueError("Daoqi installation must be an absolute path to external/daoqi")
        visits = raw.get("visits", 64)
        capacity = raw.get("capacity", 64)
        workers = raw.get("analysis_workers", 64)
        timeout = raw.get("timeout_seconds", DEFAULT_TIMEOUT)
        precision = raw.get("precision", "fp32")
        if type(visits) is not int or visits < 2:
            raise ValueError("Daoqi visits must be an integer >= 2")
        if type(capacity) is not int or not 1 <= capacity <= 64:
            raise ValueError("Daoqi capacity must be an integer in [1, 64]")
        if type(workers) is not int or not 1 <= workers <= 64:
            raise ValueError("Daoqi analysis_workers must be an integer in [1, 64]")
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 180:
            raise ValueError("Daoqi timeout_seconds must be in (0, 180]")
        if precision not in ("fp32", "fp16"):
            raise ValueError("Daoqi precision must be fp32 or fp16")
        size = raw.get("board_size", 9)
        if type(size) is not int or size not in (9, 13, 16, 19):
            raise ValueError("Unsupported Daoqi board size")
        reuse = raw.get("tree_reuse", False)
        if type(reuse) is not bool:
            raise ValueError("Daoqi tree_reuse must be boolean")
        protocol = raw.get("tree_reuse_protocol", 1)
        if type(protocol) is not int or protocol not in (1, 2) or (protocol == 2 and not reuse):
            raise ValueError("Daoqi PCR protocol 2 requires tree_reuse=true")
        return cls(Path(location).resolve(), visits, precision, capacity, workers, float(timeout), size, reuse, protocol)

    @property
    def weights(self) -> Path:
        return self.installation / "katrain_daoqi/katrain/models/model.bin.gz"

    @property
    def executable(self) -> Path:
        if not self.tree_reuse:
            return self.installation / "build/cuda/katago"
        directory = "cuda-reuse-pcr" if self.tree_reuse_protocol == 2 else "cuda-reuse"
        return self.installation / "build" / directory / "katago"

    @property
    def config(self) -> Path:
        return self.installation / "KataGo/cpp/configs/analysis_example.cfg"

    def settings(self, log_dir: Path) -> dict[str, object]:
        return {
            **COMMON_OPTIONS, **CUDA_OPTIONS, **ANALYSIS_OPTIONS,
            "maxBoardSizeForNNBuffer": self.board_size, "logDir": log_dir, "numAnalysisThreads": self.analysis_workers,
            "nnMaxBatchSize": self.capacity,
            "cudaUseFP16": "true" if self.precision == "fp16" else "false",
            "rootNoiseEnabled": "false", "chosenMoveTemperature": 0,
            "chosenMoveTemperatureEarly": 0, "preventCleanupPhase": "true",
            "analysisPVLen": 1,
        }

    def to_dict(self) -> dict[str, object]:
        return {**({"board_size": self.board_size} if self.board_size != 9 else {}),
                **({"tree_reuse": True} if self.tree_reuse else {}),
                **({"tree_reuse_protocol": 2} if self.tree_reuse_protocol == 2 else {}),
                "engine": "daoqi", "installation": str(self.installation),
                "visits": self.visits, "precision": self.precision, "capacity": self.capacity,
                "analysis_workers": self.analysis_workers, "timeout_seconds": self.timeout_seconds}

    def environment(self) -> dict[str, str]:
        deps = self.installation / "deps"
        libraries = (deps / "cpu/usr/lib/x86_64-linux-gnu", deps / "cuda/lib",
                     deps / "cudnn/lib", Path("/usr/lib/wsl/lib"))
        return {**os.environ, "LD_LIBRARY_PATH": os.pathsep.join(map(str, libraries)),
                "OMP_NUM_THREADS": "1", "NVIDIA_TF32_OVERRIDE": "0"}


@dataclass(frozen=True)
class DaoqiPlayer:
    """A pinned external player identity, independent of checkpoint lineage."""

    options: DaoqiOptions
    executable_sha256: str
    config_sha256: str
    version: str
    @property
    def topology(self):
        return f"torus{self.options.board_size}"

    model_hash: ClassVar[str] = MODEL_HASH
    artifact_sha256: ClassVar[str] = MODEL_HASH
    name: ClassVar[str] = NAME

    @property
    def path(self) -> Path:
        return self.options.weights

    @classmethod
    def resolve(cls, options: DaoqiOptions) -> DaoqiPlayer:
        source = options.installation / "KataGo"
        revision = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True, timeout=10,
        ).strip()
        if revision != UPSTREAM or file_sha256(options.weights) != MODEL_HASH:
            raise ValueError("Daoqi source revision or original weights SHA-256 mismatch")
        config_diff = subprocess.check_output(
            ["git", "-C", str(source), "status", "--porcelain", "--", "cpp/configs/analysis_example.cfg"],
            text=True, timeout=10,
        )
        if config_diff:
            raise ValueError("Daoqi Analysis config differs from the pinned source")
        if options.tree_reuse:
            build_path = options.executable.parent / "build.json"
            if not build_path.is_file() or not options.executable.is_file():
                raise ValueError(f"Daoqi reuse protocol {options.tree_reuse_protocol} is not built: {options.executable}")
            build = json.loads(build_path.read_text())
            patch = Path(__file__).parent / "daoqi/analysis-tree-reuse.patch"
            if options.tree_reuse_protocol == 2 and (
                    build.get("protocol") != 2 or build.get("pcr_patch_sha256") !=
                    file_sha256(patch.with_name("analysis-tree-reuse-pcr.patch"))):
                raise ValueError("Daoqi PCR executable does not match reviewed protocol 2")
            if (build.get("upstream") != UPSTREAM
                    or build.get("patch_sha256") != file_sha256(patch)
                    or build.get("executable_sha256") != file_sha256(options.executable)
                    or build.get("original_binary_sha256") != file_sha256(options.installation / "build/cuda/katago")):
                raise ValueError("Daoqi tree reuse executable does not match reviewed patch and pinned build")
        version = subprocess.check_output(
            [str(options.executable), "version"], env=options.environment(), text=True, timeout=15,
        ).strip()
        if "CUDA" not in version:
            raise ValueError("Daoqi external player requires a CUDA build")
        return cls(options, file_sha256(options.executable), file_sha256(options.config), version)

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": "external_player", "topology": self.topology,
            "name": self.name, "architecture": ARCHITECTURE, "source_commit": UPSTREAM,
            "weights": {"path": str(self.path), "sha256": MODEL_HASH},
            "executable": {"path": str(self.options.executable), "sha256": self.executable_sha256,
                           "version": self.version, "backend": "cuda"},
            "analysis_config": {"path": str(self.options.config), "sha256": self.config_sha256},
            "options": self.options.to_dict(),
        }

    @classmethod
    def verify(cls, raw: Mapping[str, object]) -> DaoqiPlayer:
        options = raw.get("options")
        if not isinstance(options, Mapping):
            raise ValueError("Invalid pinned Daoqi configuration")
        player = cls.resolve(DaoqiOptions.from_dict(options))
        if player.to_dict() != dict(raw):
            raise ValueError("Pinned Daoqi player identity drift")
        return player


COLUMNS = "ABCDEFGHJKLMNOPQRST"


def _vertex(action, size):
    if action == PASS:
        return "pass"
    if type(action) is not int or not 0 <= action < size * size:
        raise DaoqiPlayerError("Invalid point in Daoqi history")
    return f"{COLUMNS[action % size]}{size - action // size}"


def analysis_query(request_id: str, actions: Sequence[int | str], visits: int, size: int = 9, komi: float = KOMI) -> dict[str, object]:
    return {
        "id": request_id,
        "moves": colored(_vertex(action, size) for action in actions),
        "initialPlayer": "B", "boardXSize": size, "boardYSize": size,
        "rules": RULES, "komi": komi, "maxVisits": visits,
        "analyzeTurns": [len(actions)],
    }


def selected_action(reply: object, query: Mapping[str, object]) -> tuple[int | str, int]:
    if not isinstance(reply, dict) or reply.get("id") != query["id"]:
        raise DaoqiPlayerError("Invalid Daoqi response identity")
    for field in ("error", "warning", "noResults"):
        if field in reply:
            raise DaoqiPlayerError(f"Daoqi analysis {field}: {reply[field]}")
    turn = query["analyzeTurns"][0]
    root = reply.get("rootInfo")
    if (reply.get("isDuringSearch") is not False or type(reply.get("turnNumber")) is not int
            or reply["turnNumber"] != turn or not isinstance(root, dict)
            or root.get("currentPlayer") != ("W" if turn % 2 else "B")):
        raise DaoqiPlayerError("Daoqi returned an incompatible history or incomplete search")
    visits = root.get("visits")
    if type(visits) is not int or visits != query["maxVisits"]:
        raise DaoqiPlayerError(f"Daoqi root visits {visits!r}, expected {query['maxVisits']}")
    moves = reply.get("moveInfos")
    if not isinstance(moves, list) or any(not isinstance(move, dict) for move in moves):
        raise DaoqiPlayerError("Daoqi returned malformed moveInfos")
    choices = [move.get("move") for move in moves if type(move.get("order")) is int and move["order"] == 0]
    if len(choices) != 1:
        raise DaoqiPlayerError("Daoqi returned no unique rank-zero MCTS move")
    move = choices[0]
    return _action(move, query["boardXSize"]), visits


def _action(move, size):
    if move == "pass":
        return PASS
    if (not isinstance(move, str) or not re.fullmatch(r"[A-HJ-T][1-9][0-9]?", move)
            or move[0] not in COLUMNS[:size] or int(move[1:]) > size):
        raise DaoqiPlayerError(f"Daoqi returned an invalid vertex: {move!r}")
    return (size - int(move[1:])) * size + COLUMNS.index(move[0])


def visit_target(reply, query):
    """KataGo counts one root expansion separately from child visits."""
    _, visits = selected_action(reply, query)
    size = query["boardXSize"]
    counts = [0] * (size * size + 1)
    seen = set()
    for item in reply["moveInfos"]:
        action = _action(item.get("move"), size)
        count = item.get("visits")
        if action in seen or type(count) is not int or count < 0:
            raise DaoqiPlayerError("Invalid MCTS child visits")
        seen.add(action)
        counts[-1 if action == PASS else action] = count
    if sum(counts) != visits - 1:
        raise DaoqiPlayerError("Incomplete Daoqi MCTS visit distribution")
    return counts


def pcr_visit_target(reply, query):
    """Check exact additional child visits; the policy uses all child visits."""
    inherited = reply.get("gocubeInheritedRootVisits") if isinstance(reply, dict) else None
    requested = query["gocubeNewChildVisits"]
    if (type(inherited) is not int or inherited < 0 or (not query["moves"] and inherited)
            or type(reply.get("gocubeRequestedNewChildVisits")) is not int
            or type(reply.get("gocubeNewChildVisits")) is not int
            or reply["gocubeRequestedNewChildVisits"] != requested
            or reply["gocubeNewChildVisits"] != requested):
        raise DaoqiPlayerError("Daoqi PCR response has an invalid inherited root or new child-visit budget")
    counts = visit_target(reply, {**query, "maxVisits": max(1, inherited) + requested})
    if sum(counts) != requested + max(0, inherited - 1):
        raise DaoqiPlayerError("Daoqi PCR child visits do not match new plus inherited visits")
    return counts, inherited


class DaoqiAnalysis:
    """Own one engine and multiplex one outstanding request per Arena lane."""

    def __init__(self, player: DaoqiPlayer, log_dir: Path, *, komi=KOMI, targets=False):
        self.komi, self.targets = komi, targets
        self.player = player
        self.log_dir = log_dir
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, name="daoqi-analysis", daemon=True)
        self.pending: dict[str, asyncio.Future] = {}
        self.failure: str | None = None
        self.process = None
        self.reader = None

    def start(self) -> None:
        self.thread.start()
        asyncio.run_coroutine_threadsafe(self._start(), self.loop).result(timeout=20)

    async def _start(self) -> None:
        options = self.player.options
        self.log_dir.mkdir(parents=True, exist_ok=True)
        overrides = ",".join(f"{key}={value}" for key, value in options.settings(self.log_dir).items())
        with (self.log_dir / "stderr.txt").open("wb") as stderr:
            self.process = await asyncio.create_subprocess_exec(
                str(options.executable), "analysis", "-model", str(options.weights),
                "-config", str(options.config), "-override-config", overrides,
                "-quit-without-waiting", env=options.environment(),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=stderr,
            )
        self.reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        try:
            while line := await self.process.stdout.readline():
                reply = json.loads(line)
                reply_id = reply.get("id")
                pending = self.pending.get(reply_id)
                if self.failure is not None:
                    continue
                if pending is None:
                    raise DaoqiPlayerError(f"Unexpected Daoqi reply id: {reply_id!r}")
                if not pending.done():
                    pending.set_result(reply)
            raise DaoqiPlayerError("Daoqi Analysis closed its output")
        except (ValueError, AttributeError, TypeError, DaoqiPlayerError) as exc:
            self._fail(str(exc))
            # Drain remaining output so asyncio can reap a process that wrote
            # malformed output with more replies already buffered.
            await self.process.stdout.read()

    def _fail(self, message: str) -> None:
        if self.failure is None:
            self.failure = message
        for pending in self.pending.values():
            if not pending.done():
                pending.set_exception(DaoqiPlayerError(self.failure))

    async def _request(self, request_id: str, actions: Sequence[int | str], slot=None, new_child_visits=None):
        if self.failure is not None:
            raise DaoqiPlayerError(self.failure)
        options = self.player.options
        query = analysis_query(request_id, actions, options.visits, options.board_size, self.komi)
        if options.tree_reuse:
            if not self.targets or type(slot) is not int or not 0 <= slot < options.analysis_workers:
                raise DaoqiPlayerError("Daoqi reuse requires a dedicated collection slot")
            query["gocubeReuseSlot"] = slot
        elif slot is not None:
            raise DaoqiPlayerError("Unexpected Daoqi reuse slot")
        if options.tree_reuse_protocol == 2:
            if type(new_child_visits) is not int or not 2 <= new_child_visits <= 4096:
                raise DaoqiPlayerError("Daoqi PCR requires a new child-visit budget in [2,4096]")
            query["gocubeNewChildVisits"] = new_child_visits
        elif new_child_visits is not None:
            raise DaoqiPlayerError("New child visits require Daoqi PCR protocol 2")
        pending = self.loop.create_future()
        self.pending[request_id] = pending
        async def exchange() -> object:
            self.process.stdin.write((json.dumps(query) + "\n").encode())
            await self.process.stdin.drain()
            return await pending

        try:
            reply = await asyncio.wait_for(exchange(), timeout=options.timeout_seconds)
            if options.tree_reuse_protocol == 2:
                return pcr_visit_target(reply, query)
            if options.tree_reuse:
                counts = visit_target(reply, query)
                inherited = reply.get("gocubeInheritedRootVisits")
                if type(inherited) is not int or not 0 <= inherited < options.visits:
                    raise DaoqiPlayerError("Invalid Daoqi inherited root visits; reuse protocol unavailable")
                if not actions and inherited:
                    raise DaoqiPlayerError("Daoqi reuse leaked visits into a new game")
                return counts, inherited
            return visit_target(reply, query) if self.targets else selected_action(reply, query)
        except (asyncio.TimeoutError, OSError) as exc:
            self.pending.pop(request_id, None)
            self._fail(f"Daoqi Analysis transport failure ({type(exc).__name__}): {request_id}")
            if self.process.returncode is None:
                try:
                    self.process.kill()
                except ProcessLookupError:
                    pass
            raise DaoqiPlayerError(self.failure) from exc
        finally:
            self.pending.pop(request_id, None)

    def submit(self, request_id: str, actions: Sequence[int | str], *, slot=None, new_child_visits=None):
        return asyncio.run_coroutine_threadsafe(self._request(request_id, actions, slot, new_child_visits), self.loop)

    async def _close(self) -> None:
        if self.process is None:
            return
        self.process.stdin.close()
        try:
            await asyncio.wait_for(self.process.wait(), timeout=5)
        except asyncio.TimeoutError:
            self.process.kill()
            await self.process.wait()
        if self.reader is not None:
            await self.reader

    def close(self) -> None:
        if not self.thread.is_alive():
            self.loop.close()
            return
        try:
            asyncio.run_coroutine_threadsafe(self._close(), self.loop).result(timeout=10)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join()
            self.loop.close()

    def measurements(self) -> dict[str, object]:
        log = "\n".join(path.read_text() for path in sorted(self.log_dir.glob("*.log")))
        counters = {}
        for label in ("rows", "batches"):
            values = re.findall(rf"NN {label}: (\d+)", log)
            counters[f"nn_{label}"] = int(values[-1]) if values else None
        return {
            **counters,
            "pid": self.process.pid if self.process else None,
            "exit_code": self.process.returncode if self.process else None,
            "precision_confirmed": f"useFP16 = {str(self.player.options.precision == 'fp16').lower()}" in log,
        }
