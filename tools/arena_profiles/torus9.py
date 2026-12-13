"""Torus 9x9 scientific adapter for the universal Arena engine.

Scientific state/scoring remains here. Cooperative lane execution and parent
inference mechanics are shared with every Arena topology.
"""

from __future__ import annotations

from gocube_golden import gns

from dataclasses import dataclass
from functools import partial
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import torch

from gocube_golden.arena_contract import SearchSettings
from gocube_golden.neural import model_hash
from gocube_golden.provenance import derive_seed, file_sha256, sha256_fingerprint
from gocube_golden.result import result_from_terminal
from gocube_golden.rules import IllegalMoveError, apply_action
from gocube_golden import torus9_rules as rule_play
from gocube_golden.board_spec import BoardSpec, TORUS9, TORUS9_RULES
from gocube_golden.model_factory import board_from_metadata, inference_board_model
from gocube_golden.scoring import score_terminal
from gocube_golden.search_adapter import GoldenSearchAdapter
from gocube_golden.topology import TORUS_9X9
from gocube_golden.state import BLACK, WHITE
from gocube_golden.torus9 import (
    TORUS9_TOPOLOGY_FINGERPRINT,
    build_torus9_observation,
    generate_torus9_evaluation_starts,
    summarize_torus9_arena,
    torus9_load_checkpoint,
    torus9_model_from_metadata,
    torus9_state_from_identity,
)
from gocube_golden.torus9_m137_5ch import (
    BOARD_ARCHITECTURE_ID, M137_FIVE_CHANNEL_ARCHITECTURE_ID, SCRATCH_ARCHITECTURE_IDS, SIZE_ARCHITECTURE_ID,
    KOMI_ARCHITECTURE_IDS, MLV_ARCHITECTURE_ID, ScratchGraphNet,
    build_m137_five_channel_observation, build_five_channel_observation,
    RULES_ARCHITECTURE_ID, rule_search_logits,
)
from gocube_golden.torus9_contract import (
    TORUS9_ACTION_COUNT,
    TORUS9_ARENA_MOVE_LIMIT,
    TORUS9_ALLOWED_KOMI,
    TORUS9_CURRENT_ARCHITECTURE_ID,
    TORUS9_CURRENT_PROFILE_ID,
    TORUS9_KOMI,
    TORUS9_POINT_COUNT,
)
from tools.arena_engine import ArenaExecutionConfig, CheckpointIdentity
from tools.arena_inference import infer_policy_wdl_batch
from tools.arena_profiles import daoqi_referee
from gocube_golden import golden2
from tools.arena_daoqi import DaoqiPlayer
from tools.arena_worker import (
    CooperativeArenaCallbacks,
    run_cooperative_arena_worker,
)

PROFILE_ID = "torus9"
PRODUCTION_WORKERS = 16
PRODUCTION_MIN_GAMES = 192
PRODUCTION_MIN_BATCH_ROWS = 16
FIVE_CHANNEL_ARCHITECTURES = (M137_FIVE_CHANNEL_ARCHITECTURE_ID, *SCRATCH_ARCHITECTURE_IDS, BOARD_ARCHITECTURE_ID)


def native_board_checkpoint(metadata):
    """V3 uses one architecture ID on both the training and evaluation boards."""
    architecture = metadata.get("architecture_id")
    if architecture in KOMI_ARCHITECTURE_IDS:
        return not board_from_metadata(metadata).is_torus9_5ch
    return architecture == BOARD_ARCHITECTURE_ID or (
        architecture == SIZE_ARCHITECTURE_ID and board_from_metadata(metadata) != TORUS9)


@dataclass
class _WorkerGame:
    task: Mapping[str, object]
    state: Any
    trace: list[dict[str, object]]
    ply: int
    started_at: float
    formal: str | None = None
    technical: str | None = None
    error: str | None = None
    golden_result: str | None = None
    golden_margin_black: float | None = None
    search_timing: dict[str, float] | None = None


def _make_game(task: Mapping[str, object], restore=None) -> _WorkerGame:
    return _WorkerGame(
        task=task,
        state=restore(task) if restore else torus9_state_from_identity(
            task["state"], expected_komi=float(task["komi"])  # type: ignore[arg-type]
        ),
        trace=[],
        ply=0,
        started_at=time.perf_counter(),
    )


def _candidate_turn(game: _WorkerGame) -> bool:
    state = game.state
    candidate_black = bool(game.task["candidate_black"])
    return (state.side_to_move == BLACK and candidate_black) or (
        state.side_to_move == WHITE and not candidate_black
    )


def _finish_game(game: _WorkerGame, *, referee: str = "golden") -> dict[str, object]:
    task = game.task
    state = game.state
    formal = game.formal if referee == "golden" else None
    score = None
    if referee in rule_play.MODES and game.technical is None:
        actions = [*task["trace"], *(step["action"] for step in game.trace)]
        final = rule_play.read_state(task["daoqi_oracle"], task["rules_profile"], actions)
        if state != final or not final.is_terminal:
            raise daoqi_referee.DaoqiRefereeError("Arena terminal differs from complete rule history")
        if state.no_result:
            game.technical = "NO_RESULT"
        else:
            score, formal = final.score, final.score.winner
    elif referee == golden2.ID and game.technical is None:
        actions = [*task["trace"], *(step["action"] for step in game.trace)]
        score = golden2.score_game(state, actions)
        formal = score.winner
    elif referee == "daoqi" and game.technical is None:
        actions = [*task["trace"], *(step["action"] for step in game.trace)]
        try:
            score = daoqi_referee.score_game(str(task["daoqi_oracle"]), state, actions)
        except daoqi_referee.DaoqiRefereeError as exc:
            game.technical = "ERROR_REFEREE"
            game.error = str(exc)
        else:
            formal = score.winner
    elif formal is not None:
        score = score_terminal(state)
    candidate_black = bool(task["candidate_black"])
    row: dict[str, object] = {
        "run_id": str(task["run_id"]),
        "comparison": str(task["comparison"]),
        "pair_id": str(task["pair_id"]),
        "game_id": str(task["game_id"]),
        "start_id": str(task["start_id"]),
        "worker_id": int(task["worker_id"]),
        "worker_pid": os.getpid(),
        "candidate_black": candidate_black,
        "candidate_model_hash": str(task["candidate_hash"]),
        "reference_model_hash": str(task["reference_hash"]),
        "komi": float(state.komi),
        "topology_fingerprint": state.topology.fingerprint,
        "start_state": task["state"],
        "start_trace": task["trace"],
        "action_trace": game.trace,
        "final_board": [int(stone) for stone in state.stones],
        "formal_result": formal,
        "technical_termination": game.technical,
        "error": game.error,
        "black_area": None,
        "white_area": None,
        "margin_black": None,
        "mapped_result": None,
        "wall_time_sec": time.perf_counter() - game.started_at,
    }
    if referee in rule_play.MODES:
        row.update(rules_profile=task["rules_profile"], white_bonus=state.white_bonus)
    if referee == golden2.ID:
        row["rules_fingerprint"] = golden2.rules_fingerprint(state.topology, state.komi)
    if referee != "golden":
        row["referee"] = task["referee"]
        if score is not None:
            row["formal_area"] = list(score.ownership)
    if task.get("external_reference"):
        row["golden_rescore"] = game.golden_result
        row["golden_rescore_margin_black"] = game.golden_margin_black
    if score is not None:
        row.update(
            {
                "black_area": score.black_area,
                "white_area": score.white_area,
                "margin_black": score.margin_black,
            }
        )
        if formal == "DRAW":
            row["mapped_result"] = "DRAW"
        elif (formal == "BLACK") == candidate_black:
            row["mapped_result"] = "A_WIN"
        else:
            row["mapped_result"] = "B_WIN"
    return row


def frozen_prefix(descriptor, seed, pairs, komi):
    """Check the whole ordered pool, including unused starts of a shorter match."""
    if descriptor["pairs"] < pairs:
        raise ValueError("Not enough frozen pairs")
    pool = _select_starts(seed, descriptor["pairs"], komi=komi)
    if sha256_fingerprint(pool) != descriptor["fingerprint"]:
        raise ValueError("Frozen Arena startset mismatch")
    return pool[:pairs]


def _select_starts(
    master_seed: int,
    pairs: int,
    *,
    komi: float = TORUS9_KOMI,
    offset_pairs: int = 0,
) -> tuple[dict[str, object], ...]:
    if pairs <= 0:
        raise ValueError("Arena requires at least one pair")
    if offset_pairs < 0:
        raise ValueError("Arena startset offset must be non-negative")
    per_stratum = max(1, (pairs + offset_pairs + 7) // 8)
    generated = generate_torus9_evaluation_starts(
        master_seed=master_seed,
        accepted_per_stratum=per_stratum,
        komi=komi,
    )
    selected: list[dict[str, object]] = []
    for offset in range(per_stratum):
        for stratum in range(8):
            index = stratum * per_stratum + offset
            if index < len(generated):
                selected.append(dict(generated[index]))
                if len(selected) == pairs + offset_pairs:
                    return tuple(selected[offset_pairs:])
    raise RuntimeError("Could not build requested Torus9 Arena startset")


def _state_for_komi(state: Mapping[str, object], komi: float) -> dict[str, object]:
    """Rebind only the referee-owned komi fields of a frozen legal start."""
    from gocube_golden.state import rules_fingerprint_for
    from gocube_golden.topology import TORUS_9X9

    result = dict(state)
    result["komi"] = float(komi)
    result["rules_fingerprint"] = rules_fingerprint_for(TORUS_9X9, float(komi))
    return result


def _load_frozen_starts(
    path: Path,
    *,
    master_seed: int,
    pair_indices: object,
    expected_fingerprint: str | None,
    komi: float,
) -> tuple[dict[str, object], ...]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read frozen Arena startset: {path}") from exc
    if not isinstance(payload, Mapping) or payload.get("schema") != "torus9-frozen-startset-v1":
        raise ValueError("Arena frozen startset schema mismatch")
    if int(payload.get("master_seed", -1)) != int(master_seed):
        raise ValueError("Arena frozen startset master seed mismatch")
    pairs = payload.get("pairs")
    if isinstance(pairs, (str, bytes)) or not isinstance(pairs, Sequence) or not pairs:
        raise ValueError("Arena frozen startset pairs are malformed")
    body = {str(key): value for key, value in payload.items() if key != "fingerprint"}
    actual_fingerprint = sha256_fingerprint(body)
    declared_fingerprint = str(payload.get("fingerprint", ""))
    if declared_fingerprint != actual_fingerprint or (
        expected_fingerprint is not None and expected_fingerprint != actual_fingerprint
    ):
        raise ValueError("Arena frozen startset fingerprint mismatch")
    if pair_indices is None:
        selected_indices = list(range(len(pairs)))
    else:
        if isinstance(pair_indices, (str, bytes)) or not isinstance(pair_indices, Sequence):
            raise ValueError("Arena workload pair_indices must be a sequence")
        selected_indices = [int(value) for value in pair_indices]
    selected: list[dict[str, object]] = []
    for index in selected_indices:
        if index < 0 or index >= len(pairs):
            raise ValueError("Arena frozen startset pair index is out of range")
        raw = pairs[index]
        if not isinstance(raw, Mapping):
            raise ValueError("Arena frozen startset pair is malformed")
        start = dict(raw)
        state = start.get("state")
        if not isinstance(state, Mapping):
            raise ValueError("Arena frozen startset pair has no state")
        start["state"] = _state_for_komi(state, komi)
        selected.append(start)
    return tuple(selected)


class Torus9ArenaProfile:
    profile_id = PROFILE_ID
    run_id_prefix = "torus9-arena"
    worker_process_prefix = "arena-torus9-worker"
    observation_shape = (6, TORUS9_POINT_COUNT)
    topology = TORUS_9X9
    restore_start = None
    select_starts = staticmethod(_select_starts)
    policy_size = TORUS9_ACTION_COUNT
    wdl_size = 3
    last_infer_timing: Mapping[str, float] = {}

    def __init__(
        self,
        *,
        komi: float = TORUS9_KOMI,
        profile_id: str = PROFILE_ID,
        simulations: int = 64,
        cpuct: float = 1.25,
        fpu: float = 0.0,
        watchdog: int = TORUS9_ARENA_MOVE_LIMIT,
        five_channel: bool = False,
        tree_reuse: bool = False,
        referee: str = "golden",
    ) -> None:
        if not isinstance(komi, (int, float)) or isinstance(komi, bool) or float(komi) not in TORUS9_ALLOWED_KOMI:
            raise ValueError("Torus9 Arena komi must be one of 0.5, 1.5, 2.5, 3.5, or 4.5")
        if isinstance(simulations, bool) or not isinstance(simulations, int) or simulations <= 0:
            raise ValueError("Torus9 Arena simulations must be a positive integer")
        if not isinstance(cpuct, (int, float)) or isinstance(cpuct, bool) or not math.isfinite(float(cpuct)) or float(cpuct) <= 0:
            raise ValueError("Torus9 Arena cpuct must be finite and positive")
        if not isinstance(fpu, (int, float)) or isinstance(fpu, bool) or not math.isfinite(float(fpu)):
            raise ValueError("Torus9 Arena fpu must be finite")
        if isinstance(watchdog, bool) or not isinstance(watchdog, int) or watchdog <= 0:
            raise ValueError("Torus9 Arena watchdog must be a positive integer")
        self.komi = float(komi)
        self.profile_id = str(profile_id)
        self.simulations = int(simulations)
        self.cpuct = float(cpuct)
        self.fpu = float(fpu)
        if type(tree_reuse) is not bool:
            raise ValueError("Torus9 Arena tree_reuse must be a boolean")
        self.tree_reuse = tree_reuse
        self.watchdog = int(watchdog)
        self._configure_referee(referee)
        self._five_channel = bool(five_channel)
        self._set_observation_shape()

    def _set_observation_shape(self):
        if self.referee in rule_play.MODES:
            if self.komi != 1.5 or self._five_channel:
                raise ValueError("Rule-conditioned Arena requires komi=1.5 and the rules observation")
            self.observation_shape = TORUS9_RULES.observation_shape
        else:
            self.observation_shape = (5 if self._five_channel else 6, self.topology.point_count)

    def _configure_referee(self, referee: str) -> None:
        if referee not in ("golden", golden2.ID, "daoqi", *rule_play.MODES):
            raise ValueError(f"Unsupported Torus9 referee: {referee!r}")
        self.wdl_only = "utility=wdl" in self.profile_id.split("|")
        self.referee = referee
        self._daoqi_contract = daoqi_referee.referee_contract(self.komi) if referee == "daoqi" else None
        if referee in rule_play.MODES:
            self._daoqi_contract = rule_play.contract(referee, wdl_only=self.wdl_only)

    def matches_metadata(self, metadata: Mapping[str, object]) -> bool:
        architecture = metadata.get("architecture_config")
        architecture_topology = (
            architecture.get("topology_fingerprint")
            if isinstance(architecture, Mapping)
            else None
        )
        topology_fingerprint = metadata.get("topology_fingerprint", architecture_topology)
        legacy = (
            metadata.get("profile_id") == TORUS9_CURRENT_PROFILE_ID
            and metadata.get("architecture_id") == TORUS9_CURRENT_ARCHITECTURE_ID
            and topology_fingerprint == TORUS9_TOPOLOGY_FINGERPRINT
        )
        five_channel = (
            metadata.get("architecture_id") in FIVE_CHANNEL_ARCHITECTURES
            and not native_board_checkpoint(metadata)
            and topology_fingerprint == TORUS9_TOPOLOGY_FINGERPRINT
            and metadata.get("observation_shape") == [5, TORUS9_POINT_COUNT]
        )
        experimental = (metadata.get("schema") == "weightspace-torus9-experiment-v1"
                        and metadata.get("architecture", {}).get("architecture_id")
                        == "experimental-torus9-graphnet8x120-direct-weights-v0")
        if self.referee in rule_play.MODES:
            return five_channel or (metadata.get("architecture_id") == RULES_ARCHITECTURE_ID
                and topology_fingerprint == TORUS9_TOPOLOGY_FINGERPRINT
                and metadata.get("observation_shape") == list(TORUS9_RULES.observation_shape))
        return legacy or five_channel or experimental

    def validate_execution_config(self, config: ArenaExecutionConfig) -> None:
        if config.strict_production:
            if config.games < PRODUCTION_MIN_GAMES and not config.monitoring_acceptance:
                raise ValueError(
                    f"Production Torus9 Arena requires at least {PRODUCTION_MIN_GAMES} games"
                )
            if config.workers != PRODUCTION_WORKERS:
                raise ValueError("Production Torus9 Arena requires exactly 16 OS workers")
            if torch.device(config.device).type != "cuda":
                raise ValueError("Production Torus9 Arena requires CUDA central inference")
            if config.inference_batch_rows < PRODUCTION_MIN_BATCH_ROWS:
                raise ValueError(
                    "Production Torus9 Arena inference_batch_rows must be >= 16"
                )

    def load_identity(self, path: Path) -> CheckpointIdentity:
        metadata_path = path.with_suffix(".metadata.json")
        if not path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(f"Missing Torus9 checkpoint or metadata: {path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not self.matches_metadata(metadata):
            raise ValueError("Checkpoint does not match Torus9 Arena profile")
        if metadata.get("schema") == "weightspace-torus9-experiment-v1":
            if not self._five_channel:
                raise ValueError("Experimental model requires 5CH Arena")
            from tools.arena_profiles.weightspace import load_weightspace
            model = load_weightspace(path, metadata)
            return CheckpointIdentity(path=path, model_hash=model_hash(model),
                                      artifact_sha256=file_sha256(path),
                                      architecture_config=dict(metadata["architecture"]),
                                      metadata=dict(metadata))
        architecture = metadata.get("architecture_config")
        if not isinstance(architecture, Mapping):
            raise ValueError("Torus9 checkpoint architecture metadata is malformed")
        if metadata.get("architecture_id") == MLV_ARCHITECTURE_ID:
            from gocube_golden.multi_value import check_condition
            check_condition(self.topology.width, self.komi, inference_only=True)
            if self.referee in rule_play.MODES:
                raise ValueError("V5 requires an area-scoring 5CH Arena")
        native_board = native_board_checkpoint(metadata)
        is_five_channel = metadata.get("architecture_id") in FIVE_CHANNEL_ARCHITECTURES
        if is_five_channel:
            if architecture.get("input_channels") != 5:
                raise ValueError("Torus9 5CH checkpoint input_channels drift")
            if metadata.get("observation_shape") != [5, self.topology.point_count if native_board else TORUS9_POINT_COUNT]:
                raise ValueError("Torus9 5CH checkpoint observation shape drift")
        else:
            metadata_komi = float(metadata.get("komi", -1.0))
            allowed_metadata_komi = {0.5} if self.profile_id == PROFILE_ID else {0.5, self.komi}
            if metadata_komi not in allowed_metadata_komi:
                raise ValueError("Torus9 Arena checkpoint metadata komi is incompatible")
        if self.referee not in rule_play.MODES and self._five_channel != is_five_channel:
            raise ValueError("Torus9 Arena profile/checkpoint channel contract mismatch")
        self._set_observation_shape()
        identity_model_hash = metadata.get("model_hash", metadata.get("converted_model_hash"))
        if not isinstance(identity_model_hash, str) or not identity_model_hash:
            raise ValueError("Torus9 checkpoint metadata has no model hash")
        return CheckpointIdentity(
            path=path,
            model_hash=identity_model_hash,
            artifact_sha256=file_sha256(path),
            architecture_config=dict(architecture),
            metadata=dict(metadata),
        )

    def load_parent_model(
        self,
        identity: CheckpointIdentity,
        device: torch.device,
    ) -> torch.nn.Module:
        if identity.metadata.get("schema") == "weightspace-torus9-experiment-v1":
            from tools.arena_profiles.weightspace import load_weightspace
            model = load_weightspace(identity.path, identity.metadata)
            if model_hash(model) != identity.model_hash:
                raise RuntimeError("Experimental model identity changed")
            return model.to(device).eval()
        if identity.metadata.get("architecture_id") in (*FIVE_CHANNEL_ARCHITECTURES, RULES_ARCHITECTURE_ID):
            try:
                payload = torch.load(identity.path, map_location=device, weights_only=False)
            except TypeError:
                payload = torch.load(identity.path, map_location=device)
            if not isinstance(payload, Mapping) or not isinstance(payload.get("model_state_dict"), Mapping):
                raise ValueError("Torus9 5CH checkpoint payload is malformed")
            from gocube_golden.model_factory import load_model
            if (identity.metadata["architecture_id"] in (*SCRATCH_ARCHITECTURE_IDS, BOARD_ARCHITECTURE_ID)
                    and not identity.metadata.get("diagnostic_only")
                    and payload.get("metadata") != {k: v for k, v in identity.metadata.items() if k != "artifact_sha256"}):
                raise ValueError("scratch payload/metadata mismatch")
            board = TORUS9_RULES if identity.metadata["architecture_id"] == RULES_ARCHITECTURE_ID else TORUS9
            if identity.metadata["architecture_id"] in KOMI_ARCHITECTURE_IDS:
                board = board_from_metadata(identity.metadata)
            elif native_board_checkpoint(identity.metadata):
                board = self.board
            model = load_model(payload, metadata=identity.metadata, expected_board=board, device=device)
            if model_hash(model) != identity.model_hash:
                raise RuntimeError("Parent inference broker loaded the wrong Torus9 5CH checkpoint")
            if model.architecture_id in KOMI_ARCHITECTURE_IDS:
                target = getattr(self, "board", BoardSpec(9, 9, self.komi))
                if target != model.board:
                    return inference_board_model(model, target)
            model.eval()
            return model
        model = torus9_model_from_metadata(identity.metadata).to(device)
        torus9_load_checkpoint(
            identity.path,
            model=model,
            expected={"model_hash": identity.model_hash},
            device=device,
        )
        if model_hash(model) != identity.model_hash:
            raise RuntimeError("Parent inference broker loaded the wrong Torus9 checkpoint")
        model.eval()
        return model

    def build_tasks(
        self,
        *,
        run_id: str,
        comparison: str,
        candidate: CheckpointIdentity,
        reference: CheckpointIdentity | DaoqiPlayer,
        master_seed: int,
        games: int,
        workers: int,
        workload: Mapping[str, object] | None = None,
    ) -> tuple[list[dict[str, object]], int]:
        pairs = games // 2
        workload = workload or {}
        offset_pairs = int(workload.get("continuation_offset_pairs", 0))
        startset_path = workload.get("startset_path")
        pair_indices = workload.get("pair_indices")
        selected_game_ids = workload.get("game_ids")
        if "frozen_startset" in workload:
            if startset_path is not None or offset_pairs or pair_indices is not None:
                raise ValueError("Conflicting frozen Arena startset selectors")
            starts = frozen_prefix(workload["frozen_startset"], master_seed, pairs, self.komi)
        elif startset_path is not None:
            starts = _load_frozen_starts(
                Path(str(startset_path)),
                master_seed=master_seed,
                pair_indices=pair_indices,
                expected_fingerprint=(
                    None
                    if workload.get("startset_fingerprint") is None
                    else str(workload["startset_fingerprint"])
                ),
                komi=self.komi,
            )
        else:
            starts = self.select_starts(
                master_seed,
                pairs,
                komi=self.komi,
                offset_pairs=offset_pairs,
            )
        if selected_game_ids is not None:
            if isinstance(selected_game_ids, (str, bytes)) or not isinstance(selected_game_ids, Sequence):
                raise ValueError("Arena workload game_ids must be a sequence")
            selected = {str(value) for value in selected_game_ids}
        else:
            selected = None
        referee_task: dict[str, object] = {}
        if self.referee in rule_play.MODES:
            referee_task = {"daoqi_oracle": rule_play.prepare(self.referee), "referee": self._daoqi_contract}
        elif self.referee == "daoqi":
            if self.topology == TORUS_9X9:
                oracle, referee = daoqi_referee.prepare_oracle(self.komi)
            else:
                oracle, referee = daoqi_referee.prepare_oracle(
                    self.komi, self.topology, reference.options.installation / "KataGo"
                )
            referee_task = {"daoqi_oracle": str(oracle), "referee": referee}
        elif self.referee == golden2.ID:
            referee_task = {"referee": golden2.referee_contract(self.komi)}
        tasks: list[dict[str, object]] = []
        for pair_index, row in enumerate(starts):
            if self.referee in rule_play.MODES:
                ordinal = pair_indices[pair_index] if pair_indices is not None else pair_index + offset_pairs
                referee_task["rules_profile"] = rule_play.arena_profile(self.referee, int(ordinal))
            if referee_task and self.topology == TORUS_9X9 and not isinstance(reference, DaoqiPlayer):
                state = torus9_state_from_identity(row["state"], expected_komi=self.komi)
                daoqi_referee.validate_start_history(state, row["trace"])
            pair_id = str(row.get("pair_id") or f"{comparison}--{row['start_id']}")
            for suffix, candidate_black in (("g1", True), ("g2", False)):
                game_id = f"{pair_id}--{suffix}"
                if selected is not None and game_id not in selected:
                    continue
                tasks.append(
                    {
                        "run_id": run_id,
                        "comparison": comparison,
                        "pair_id": pair_id,
                        "game_id": game_id,
                        "start_id": row["start_id"],
                        "state": row["state"],
                        "trace": row["trace"],
                        "candidate_black": candidate_black,
                        "candidate_hash": candidate.model_hash,
                        "reference_hash": reference.model_hash,
                        "candidate_artifact_sha256": candidate.artifact_sha256,
                        "reference_artifact_sha256": reference.artifact_sha256,
                        "komi": self.komi,
                        "game_seed": derive_seed(master_seed, pair_id, game_id),
                        "worker_id": len(tasks) % workers,
                        **({"external_reference": True} if isinstance(reference, DaoqiPlayer) else {}),
                        **referee_task,
                    }
                )
        return tasks, pairs

    def worker_main(
        self,
        worker_id: int,
        task_queue: Any,
        games_per_worker: int,
        worker_local_wait_ms: float,
        candidate_hash: str,
        reference_hash: str,
        input_slot: torch.Tensor,
        policy_slot: torch.Tensor,
        wdl_slot: torch.Tensor,
        request_queue: Any,
        response_queues: Any,
        start_event: Any,
    ) -> None:
        search_adapter = (daoqi_referee.DaoqiSearchAdapter(daoqi_referee.installed_oracle())
                          if self.referee == "daoqi" else GoldenSearchAdapter())

        if self.referee == golden2.ID:
            search_adapter = golden2.Golden2SearchAdapter()
        elif self.referee in rule_play.MODES:
            search_adapter = rule_play.RuleSearchAdapter(daoqi_referee.installed_oracle(), wdl_only=self.wdl_only)

        def apply_action_result(game: _WorkerGame, action: int | str, visits: int | None = None, simulations=None) -> bool:
            state = game.state
            player_is_candidate = _candidate_turn(game)
            game.ply += 1
            search_stats = {"visits": visits} if visits is not None else {}
            if simulations is not None:
                search_stats["simulations"] = simulations
                if simulations != self.simulations:
                    raise ValueError("Incomplete GoCube search budget")
            try:
                if self.referee in rule_play.MODES:
                    next_state = search_adapter.apply_action(state, action)
                else:
                    next_state = apply_action(state, action).after
            except IllegalMoveError as exc:
                game.technical = "ERROR_ILLEGAL_PLAYER_ACTION"
                game.error = f"{type(exc).__name__}: {exc}"
                game.trace.append(
                    {
                        "ply": game.ply,
                        "side_to_move": state.side_to_move.name,
                        "player": (
                            "candidate" if player_is_candidate else "reference"
                        ),
                        "action": action,
                        **search_stats,
                        "legal": False,
                        "error": game.error,
                    }
                )
                return True

            game.state = next_state
            game.trace.append(
                {
                    "ply": game.ply,
                    "side_to_move": (
                        BLACK if next_state.side_to_move == WHITE else WHITE
                    ).name,
                    "player": "candidate" if player_is_candidate else "reference",
                    "action": action,
                    **search_stats,
                    "legal": True,
                }
            )
            if next_state.is_terminal:
                if self.referee == "golden":
                    game.formal = result_from_terminal(next_state).winner.value
                if game.task.get("external_reference"):
                    golden = result_from_terminal(next_state)
                    game.golden_margin_black = golden.margin_black
                    game.golden_result = golden.winner.value
                return True
            start_plies = len(game.task["trace"]) if game.task.get("external_reference") else 0
            if game.ply + start_plies >= self.watchdog:
                game.technical = "TRUNCATED_MOVE_LIMIT"
                game.error = (
                    f"{self.topology.topology_id} Arena watchdog reached "
                    f"{self.watchdog} actions"
                )
                return True
            return False

        def make_game(task: Mapping[str, object]) -> _WorkerGame:
            game = _make_game(task) if self.restore_start is None else _make_game(task, self.restore_start)
            if self.referee in rule_play.MODES:
                state = rule_play.read_state(task["daoqi_oracle"], task["rules_profile"], task["trace"])
                if state.stones != game.state.stones or state.side_to_move != game.state.side_to_move or state.is_terminal:
                    raise ValueError("Rule-conditioned Arena start mismatch")
                game.state = state
            if task.get("external_reference"):
                try:
                    daoqi_referee.validate_start_history(game.state, task["trace"])
                except (ValueError, TypeError) as exc:
                    game.technical = "ERROR_INCOMPATIBLE_HISTORY"
                    game.error = str(exc)
            return game

        def external_history(game: _WorkerGame) -> list[int | str] | None:
            if game.technical is not None:
                raise ValueError(game.error)
            if game.task.get("external_reference") and not _candidate_turn(game):
                return [*game.task["trace"], *(step["action"] for step in game.trace)]
            return None

        def mark_search_error(game: _WorkerGame, exc: Exception) -> None:
            if game.technical is not None:
                return
            game.technical = (
                "ERROR_REFEREE" if isinstance(exc, daoqi_referee.DaoqiRefereeError) else
                "ERROR_EXTERNAL_SEARCH" if game.task.get("external_reference") and not _candidate_turn(game)
                else "ERROR_SEARCH"
            )
            game.error = f"{type(exc).__name__}: {exc}"

        def apply_search_result(game, result):
            # Fresh trees give one root edge visit per completed simulation.
            completed = sum(result.root_visits) if self.profile_id == "torus16" else None
            done = apply_action_result(game, result.action, simulations=completed)
            if self.search_backends:
                move = game.trace[-1]
                move.update(game.search_timing)
                move.update(backend=self.search_backends[move["player"]], simulations=result.simulations,
                            nn_evaluations=result.evaluator_calls,
                            reused_visits=sum(result.root_visits) - result.simulations)
            return done

        callbacks = CooperativeArenaCallbacks(
            search_settings=SearchSettings(
                simulations=self.simulations,
                cpuct=self.cpuct,
                fpu=self.fpu,
                deterministic_tie_break=True,
                tree_reuse=self.tree_reuse,
            ),
            search_adapter=search_adapter,
            search_backends=self.search_backends,
            make_game=make_game,
            game_id=lambda game: str(game.task["game_id"]),
            search_state=lambda game: game.state,
            search_seed=lambda game: derive_seed(
                int(game.task["game_seed"]),
                game.ply + 1,
                "arena-search",
            ),
            model_role=lambda game: (
                "candidate" if _candidate_turn(game) else "reference"
            ),
            build_observation=(
                self._build_rule_observation if self.referee in rule_play.MODES else
                self._build_five_channel_observation if self._five_channel
                else self._build_six_channel_observation
            ),
            apply_search_result=apply_search_result,
            external_history=external_history,
            apply_external_action=apply_action_result,
            mark_search_error=mark_search_error,
            finish_record=(
                partial(_finish_game, referee=self.referee) if self.referee != "golden" else _finish_game
            ),
        )
        # Both search backends use this cooperative scheduler.
        run_cooperative_arena_worker(
            callbacks=callbacks,
            worker_id=worker_id,
            task_queue=task_queue,
            games_per_worker=games_per_worker,
            worker_local_wait_ms=worker_local_wait_ms,
            candidate_hash=candidate_hash,
            reference_hash=reference_hash,
            input_slot=input_slot,
            policy_slot=policy_slot,
            wdl_slot=wdl_slot,
            request_queue=request_queue,
            response_queues=response_queues,
            start_event=start_event,
        )

    @staticmethod
    def _build_rule_observation(state, legal_context):
        return build_five_channel_observation(state, TORUS9_RULES, legal_context=legal_context)

    @staticmethod
    def _build_five_channel_observation(state: Any, legal_context: Any) -> torch.Tensor:
        return build_m137_five_channel_observation(state, legal_context=legal_context)

    @staticmethod
    def _build_six_channel_observation(state: Any, legal_context: Any) -> torch.Tensor:
        return build_torus9_observation(state, legal_context=legal_context)

    @staticmethod
    def forward_policy_wdl_logits(
        model: torch.nn.Module,
        batch: torch.Tensor,
    ) -> object:
        return model(batch)

    def infer_batch(
        self,
        model: torch.nn.Module,
        cpu_batch: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (getattr(model, "architecture_id", None) == MLV_ARCHITECTURE_ID
                and model.board.komi != self.komi):
            raise ValueError("V5 Arena model komi mismatch")
        inferred = infer_policy_wdl_batch(
            model,
            cpu_batch,
            device,
            observation_shape=self.observation_shape,
            policy_size=self.policy_size,
            wdl_size=self.wdl_size,
            forward_key=self.profile_id,
            forward_policy_wdl_logits=(
                partial(rule_search_logits, wdl_only=self.wdl_only)
                if self.referee in rule_play.MODES else self.forward_policy_wdl_logits
            ),
            cuda_graph_rows=64 if (
                self._five_channel and isinstance(model, ScratchGraphNet) and model.board == TORUS9
                and model.architecture_id in SCRATCH_ARCHITECTURE_IDS
                and model.hidden == 128 and model.blocks_count == 16
            ) else 0,
        )
        self.last_infer_timing = inferred.timing
        return inferred.policy, inferred.wdl

    def summarize(
        self,
        records: Sequence[Mapping[str, object]],
        *,
        candidate_label: str,
        reference_label: str,
        pairs: int,
    ) -> dict[str, object]:
        summary = summarize_torus9_arena(
            records,
            candidate_label=candidate_label,
            reference_label=reference_label,
            pairs=pairs,
        )
        if self.search_backends:
            summary.update(gns.comparison_stats(records, self.search_backends, summary))
        if self.referee in rule_play.MODES:
            if any(row["referee"] != self._daoqi_contract or row["rules_profile"] not in self._daoqi_contract["profiles"]
                   for row in records):
                raise ValueError("Arena rules contract mismatch")
            summary.update(referee=self._daoqi_contract, historical_golden_elo=False, by_rules={})
            for key in self._daoqi_contract["profiles"]:
                subset = [row for row in records if row["rules_profile"] == key]
                if subset:
                    summary["by_rules"][key] = summarize_torus9_arena(
                        subset, candidate_label=candidate_label, reference_label=reference_label, pairs=len(subset) // 2)
        elif self.referee == golden2.ID:
            referee = golden2.referee_contract(self.komi)
            fingerprint = golden2.rules_fingerprint(self.topology, self.komi)
            if any(row.get("referee") != referee or row.get("rules_fingerprint") != fingerprint for row in records):
                raise ValueError("Golden-2 Arena referee mismatch")
            summary.update(referee=referee, rules_fingerprint=fingerprint, historical_golden_elo=False)
        elif self.referee == "daoqi":
            referee = records[0]["referee"]
            if any(row.get("referee") != referee for row in records):
                raise ValueError("Daoqi referee identity drift across Arena records")
            summary.update(referee=referee, historical_golden_elo=False)
        scientific = self.scientific_contract(ArenaExecutionConfig(games=2 * pairs))
        summary["arena_contract_fingerprint"] = sha256_fingerprint(scientific)
        for key, part in summary.get("by_rules", {}).items():
            part["arena_contract_fingerprint"] = sha256_fingerprint({
                "arena": scientific, "rules_profile": key, "games": part["games"]})
        return summary

    @property
    def search_backends(self):
        for field in self.profile_id.split("|"):
            if field.startswith("backends="):
                return dict(zip(("candidate", "reference"), field[9:].split(",")))
        return None

    def scientific_contract(
        self,
        config: ArenaExecutionConfig,
    ) -> Mapping[str, object]:
        return {
            "profile": self.profile_id,
            "games": config.games,
            "komi": self.komi,
            "simulations": self.simulations,
            "cpuct": self.cpuct,
            "fpu": self.fpu,
            "noise": False,
            "temperature": 0.0,
            "fast_search": False,
            "resign": False,
            "watchdog": self.watchdog,
            "paired_starts_color_swap": True,
            **({"search_backends": self.search_backends, "gns": gns.semantics(self.tree_reuse)}
               if self.search_backends else {}),
            "deterministic_tie_break": True,
            "technical_fail_closed": True,
            **({"tree_reuse": True} if self.tree_reuse else {}),
            **({"search_utility": "wdl" if self.wdl_only else "wdl_score"}
               if self.referee in rule_play.MODES else {}),
            "input_channels": self.observation_shape[0],
            "komi_observation_channel": self.observation_shape[0] == 6,
            **({"referee": golden2.referee_contract(self.komi),
                "rules_fingerprint": golden2.rules_fingerprint(self.topology, self.komi)}
               if self.referee == golden2.ID else {}),
            **({"referee": self._daoqi_contract,
                "rules_fingerprint": self._daoqi_contract["rules_fingerprint"]} if self._daoqi_contract else {}),
        }


PROFILE = Torus9ArenaProfile()
