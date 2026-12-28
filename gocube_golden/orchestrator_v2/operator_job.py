"""Strict operator parameters compiled into the existing V2 workflow.

This module does not run engines, create execution authority or send messages.
All generated actions use the existing continuous, Arena and experiment runners.
"""
from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import re

from tools.arena_daoqi import DaoqiOptions, DaoqiPlayer
from tools.arena_profiles import LARGE_TORI, arena_move_limit

from .. import gns, golden2, multi_value
from ..artifact_graph import CheckpointNode, EffectiveConfig
from ..artifact_resolver import ArtifactResolver
from ..provenance import file_sha256, sha256_fingerprint
from ..torus9_pcr import resolve_search_mode
from ..torus9_m137_5ch import (
    RULES_ARCHITECTURE_ID, SCRATCH_ARCHITECTURE_ID, SCRATCH_ARCHITECTURE_IDS,
    SIZE_ARCHITECTURE_IDS, KOMI_ARCHITECTURE_IDS, MLV_ARCHITECTURE_ID, MLV_ARCHITECTURE_IDS, COLLECTION_MLV_ARCHITECTURE_IDS,
)
from ..board_spec import TORUS9, TORUS9_RULES
from ..torus9_rules import MODES, contract as rule_contract
from ..torus9_five_channel_training import SCHEMA as DRIVER, PARAMETER_MODES, selfplay_capacity, trainable, validate_config
from .game_policy import require_current_referee, require_mcts
from .board_mix import BOARDS, BoardMix, collection_topology, scheduled_komi
from .continuous_training import ContinuousTrainingConfig
from .experiment_plan import ExperimentConfig
from .immutable_runtime import resolve_execution_commit
from .topology_binding import torus_profile
from .workflow import WorkflowSpec

SCHEMA = "gocube-operator-job-v1"
_COMPONENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
TRAINING_DEFAULTS = {
    "iterations": 5, "games_per_iteration": 384, "mcts_simulations": 200,
    "learning_rate": 0.00005, "updates_per_iteration": 160,
    "batch_size": 64, "gradient_clip": 1.0, "replay_generations": 6,
}
ARENA_DEFAULTS = {"every_iterations": 5, "games": 192, "mcts_simulations": 128}
EXECUTION_DEFAULTS = {"device": "cuda", "workers": 16}
SELFPLAY_EXECUTION_OPTIONS = {"inference_profile", "prefetch_batches", "prefetch_h2d", "overlap_delivery", "cuda_graphs", "inference_device_timing", "continuous_selfplay_queue",
                              "active_games_per_worker", "total_active_contexts",
                              "inference_batch_cap", "inference_batch_wait_ms"}
ARENA_RUN_MASTER_SEED = 2026092902


def _object(value, allowed, label):
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(f"{label}: unknown fields: {', '.join(sorted(unknown))}")
    return dict(value)


def _name(value, label):
    if not isinstance(value, str) or not _COMPONENT.fullmatch(value):
        raise ValueError(f"{label} must be a simple name (letters, digits, dash, underscore, dot)")
    return value


def _selector(value, label):
    if not isinstance(value, str) or len(value.split("/")) != 2:
        raise ValueError(f"{label} must be lineage/checkpoint_id, not a path or executable")
    lineage, checkpoint = value.split("/")
    _name(lineage, f"{label} lineage")
    _name(checkpoint, f"{label} checkpoint")
    return value


def _integer(value, label, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _tree_reuse(value, label):
    if type(value) is not bool:
        raise ValueError(f"{label} must be a boolean")
    return value


def _training(value, *, defaults=TRAINING_DEFAULTS, allow_iterations=True):
    allowed = (set(TRAINING_DEFAULTS) | {"replay_sampling", "replay_cap", "training_seed", "parameter_mode"}) - (set() if allow_iterations else {"iterations"})
    result = {**defaults, **_object(value, allowed, "training")}
    result.setdefault("parameter_mode", "full")
    for key, number in result.items():
        if key == "parameter_mode":
            if number not in PARAMETER_MODES:
                raise ValueError("training.parameter_mode requires full, komi_only or komi_and_heads")
            continue
        if key == "replay_cap" and number is None:
            continue
        if key == "training_seed":
            _integer(number, key, minimum=0)
            continue
        if key == "replay_sampling":
            from ..policy_surprise import sampling_setting
            result[key] = sampling_setting(number)
            continue
        if key == "iterations" and number is None:
            # The public operator job uses JSON null for the V2 continuous
            # runner's existing unbounded generation budget.
            continue
        elif key == "learning_rate":
            if type(number) not in (float, int) or not math.isfinite(number) or number <= 0:
                raise ValueError("learning_rate must be a finite positive number")
        elif key == "gradient_clip":
            if type(number) not in (float, int) or not math.isfinite(number) or number <= 0:
                raise ValueError("gradient_clip must be a finite positive number")
        else:
            _integer(number, key, minimum=0 if key == "iterations" else 1)
    return result


def _board_size(value):
    if type(value) is not int or value not in (9, *LARGE_TORI.values()):
        raise ValueError("Arena board_size must be 9, 13, 16 or 19")
    return value


def _arena(value, *, defaults=ARENA_DEFAULTS):
    result = {**defaults, **_object(value, {*ARENA_DEFAULTS, "execution", "master_seed", "tree_reuse", "compare_to_parent", "board_size"}, "arena")}
    for key, number in result.items():
        if key == "execution":
            result[key] = _match_execution(number, defaults.get("execution", {}))
            continue
        if key == "board_size":
            _board_size(number)
            continue
        if key == "tree_reuse":
            _tree_reuse(number, "arena.tree_reuse")
            continue
        if key == "compare_to_parent":
            if type(number) is not bool:
                raise ValueError("arena.compare_to_parent must be a boolean")
            continue
        _integer(number, "arena." + key, minimum=0 if key == "master_seed" else 1)
    if result["games"] % 2 or result["games"] < 64:
        raise ValueError("Production arena requires an even games count >= 64")
    return result


def _execution_settings(value):
    defaults = {"workers": 8, "games_per_worker": 8, "inference_batch_rows": 64,
                "inference_batch_wait_ms": 4.0, "cuda_graphs": False, "inference_device_timing": False,
                "prefetch_batches": False, "prefetch_h2d": False, "inference_profile": "auto"}
    result = {**defaults, **_object(value, set(defaults), "Arena execution")}
    for key in ("workers", "games_per_worker", "inference_batch_rows"):
        _integer(result[key], f"Arena execution.{key}")
    for flag in ("cuda_graphs", "inference_device_timing", "prefetch_batches", "prefetch_h2d"):
        if type(result[flag]) is not bool:
            raise ValueError(f"Arena execution.{flag} must be boolean")
    from ..inference_queue import validate_inference_profile
    validate_inference_profile(result)
    if result["prefetch_h2d"] and not result["prefetch_batches"]:
        raise ValueError("Arena prefetch_h2d requires prefetch_batches")
    wait = result["inference_batch_wait_ms"]
    if type(wait) not in (float, int) or not math.isfinite(wait) or wait < 0:
        raise ValueError("Arena inference_batch_wait_ms must be finite and non-negative")
    if result["games_per_worker"] > result["inference_batch_rows"]:
        raise ValueError("Arena batch cap must cover one worker's lanes")
    return result


def _match_execution(value, defaults, *, diagnostic=False):
    settings = {"workers": 16, "games_per_worker": 4, "inference_batch_rows": 64,
                "inference_batch_wait_ms": 1.0, "cuda_graphs": False, "inference_device_timing": False,
                "prefetch_batches": False, "prefetch_h2d": False, "inference_profile": "auto", **defaults}
    result = _execution_settings({**settings, **_object(value, set(settings), "Arena execution")})
    if not diagnostic:
        from tools.arena_profiles.torus9 import PRODUCTION_MIN_BATCH_ROWS, PRODUCTION_WORKERS
        if result["workers"] != PRODUCTION_WORKERS or result["inference_batch_rows"] < PRODUCTION_MIN_BATCH_ROWS:
            raise ValueError(f"production Arena requires {PRODUCTION_WORKERS} workers and "
                             f"inference_batch_rows >= {PRODUCTION_MIN_BATCH_ROWS}")
    return result


def _golden2_komi(value, referee):
    from ..state import validate_komi
    if referee != golden2.ID or type(value) not in (float, int):
        raise ValueError("komi requires a number and referee=golden-2")
    return validate_komi(value)


def _arena_runs(value, *, defaults):
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("arenas must be a list")
    normalized = []
    names = set()
    allowed = {"id", "candidate", "reference", "select_winner", "games", "mcts_simulations", "master_seed",
               "tree_reuse", "referee", "komi", "utility", "search_backends", "frozen_startset", "external_player", "execution", "startset", "small_diagnostic", "board_size"}
    for index, raw_item in enumerate(value):
        item = _object(raw_item, allowed, f"arenas[{index}]")
        arena_id = _name(item.get("id"), f"arenas[{index}].id")
        if arena_id in names:
            raise ValueError(f"Duplicate Arena id: {arena_id}")
        names.add(arena_id)
        candidate = _selector(item.get("candidate"), f"arenas[{index}].candidate")
        external = item.get("external_player")
        referee = require_current_referee(item.get("referee", golden2.ID))
        backends = item.get("search_backends")
        if "search_backends" in item:
            from .. import gns
            backends = _object(backends, {"candidate", "reference"}, "search_backends")
            if (len(backends) != 2 or any(v not in (gns.BACKEND, gns.PYTHON) for v in backends.values())
                    or external is not None or referee != golden2.ID):
                raise ValueError("search_backends requires candidate and reference with Golden-2")
        if "frozen_startset" in item:
            frozen = _object(item["frozen_startset"], {"pairs", "fingerprint"}, "frozen_startset")
            if (not backends or item.get("board_size", defaults.get("board_size", 9)) != 9
                    or not re.fullmatch("sha256:[0-9a-f]{64}", str(frozen.get("fingerprint")))):
                raise ValueError("frozen_startset requires Torus9 backend comparison and fingerprint")
            _integer(frozen.get("pairs"), "frozen_startset.pairs")
        select = item.get("select_winner", False)
        if type(select) is not bool or (select and external is not None):
            raise ValueError("select_winner requires a boolean and two checkpoints")
        execution = {}
        if external is not None:
            if "reference" in item or not isinstance(external, Mapping):
                raise ValueError("external_player requires an object and replaces reference")
            player = DaoqiOptions.from_dict(external)
            if player.tree_reuse_protocol == 2:
                raise ValueError("Daoqi PCR protocol 2 is frozen self-play only")
        else:
            if "startset" in item:
                raise ValueError("startset overrides require external_player")
            if "execution" in item or "execution" in defaults:
                execution = _match_execution(item.get("execution", {}), defaults.get("execution", {}),
                                             diagnostic=item.get("small_diagnostic", False))
            reference = item.get("reference")
            if reference == "previous_winner":
                if not normalized or not normalized[-1].get("select_winner"):
                    raise ValueError("previous_winner requires select_winner on the preceding Arena")
            else:
                reference = _selector(reference, f"arenas[{index}].reference")
        games = _integer(item.get("games", defaults["games"]), f"arenas[{index}].games")
        small = item.get("small_diagnostic", False)
        if type(small) is not bool:
            raise ValueError("small_diagnostic must be a boolean")
        if games % 2 or games < (2 if small or external is not None else 64):
            raise ValueError(f"arenas[{index}].games must be even and meet the minimum")
        simulations = _integer(
            item.get("mcts_simulations", defaults["mcts_simulations"]),
            f"arenas[{index}].mcts_simulations",
        )
        seed = _integer(
            item.get("master_seed", defaults.get("master_seed", ARENA_RUN_MASTER_SEED)),
            f"arenas[{index}].master_seed",
            minimum=0,
        )
        reuse = _tree_reuse(item.get("tree_reuse", defaults.get("tree_reuse", False)), f"arenas[{index}].tree_reuse")
        size = _board_size(item.get("board_size", defaults.get("board_size", 9)))
        if external is not None:
            if player.tree_reuse:
                raise ValueError("Daoqi session tree reuse is collection-only")
            if "board_size" in external:
                if ("board_size" in item or "board_size" in defaults) and size != player.board_size:
                    raise ValueError("External Daoqi board_size mismatch")
                size = player.board_size
            player = replace(player, board_size=size)
            item["board_size"] = size
            multi_value.check_condition(size, item.get("komi", 1.5))
        if size != 9 and referee != golden2.ID:
            raise ValueError("Large-board Arena requires referee=golden-2")
        if external is not None and referee not in ("daoqi", golden2.ID):
            raise ValueError("External Daoqi comparisons require Golden-2 or Daoqi")
        if "utility" in item and (item["utility"] != "wdl" or referee not in MODES):
            raise ValueError("utility=wdl requires a chinese, japanese or mixed Arena")
        if referee not in ("golden-2", "daoqi", *MODES):
            raise ValueError(f"arenas[{index}].referee must be golden-2, daoqi, chinese, japanese or mixed")
        normalized.append(
            {
                "id": arena_id,
                **({"komi": _golden2_komi(item["komi"], referee)} if "komi" in item else {}),
                **({"board_size": size} if "board_size" in item or "board_size" in defaults else {}),
                "candidate": candidate,
                **({"frozen_startset": frozen} if "frozen_startset" in item else {}),
                **({"search_backends": backends} if backends else {}),
                **({"reference": reference} if external is None else {
                    "external_player": player.to_dict(),
                    "execution": _execution_settings(item.get("execution", {})),
                    **({"startset": item["startset"]} if "startset" in item else {}),
                }),
                "games": games,
                "mcts_simulations": simulations,
                "master_seed": seed,
                **({"utility": item["utility"]} if "utility" in item else {}),
                "referee": referee,
                **({"select_winner": True} if select else {}),
                **({"execution": execution} if execution else {}),
                **({"small_diagnostic": True} if small else {}),
                **({"tree_reuse": reuse} if "tree_reuse" in item or "tree_reuse" in defaults else {}),
            }
        )
    return normalized


def registration_root(value, runs_root):
    if not isinstance(value, Mapping) or value.get("schema") != SCHEMA or value.get("topology", "torus9") != "torus9":
        raise ValueError("expected a Torus9 operator job")
    return Path(runs_root).resolve() / "torus9/orchestration/jobs" / _name(value.get("run_id"), "run_id")


def registered_parameters(value, runs_root):
    """Match the original submission or its saved expansion before applying any defaults."""
    plan = registration_root(value, runs_root)
    pin = plan / "execution-commit.json"
    if pin.is_file():
        identity = json.loads(pin.read_text())
        saved = json.loads((plan / "parameters.json").read_text())
        if "registration_sha256" in identity or "submission_sha256" in identity:
            resolved = json.loads((plan / "resolved.json").read_text())
            digest = sha256_fingerprint([identity["commit"], identity["submission_sha256"], saved, resolved])
            if digest != identity["registration_sha256"]:
                raise ValueError("registered plan or execution pin changed")
            if sha256_fingerprint(value) not in (identity["submission_sha256"], sha256_fingerprint(saved)):
                raise ValueError("different parameters from registered job")
            return saved
        if sha256_fingerprint(value) == sha256_fingerprint(saved):
            return saved
    return parse_job(value)


def new_parameters(value, runs_root):
    """Production admission. Keep legacy normalization separate for old registrations."""
    if "sequence" in value:
        return _sequence(value, lambda item: new_parameters(item, runs_root))
    raw = dict(value)
    profile = raw.pop("profile", None)
    if profile == "parent":
        for key in ("arena", "execution", "self_play"):
            if key in raw and not isinstance(raw[key], Mapping):
                raise ValueError(f"{key} must be an object")
        if not isinstance(raw.get("training"), Mapping) or "iterations" not in raw["training"]:
            raise ValueError("parent profile requires explicit training.iterations")
        selector = _selector(raw.get("parent"), "parent")
        parent = resolve_parent(selector, resolver=ArtifactResolver(runs_root))
        cfg = parent.effective_config.config.to_dict()
        if cfg["extensions"].get("training_driver") != DRIVER:
            raise ValueError("parent profile requires an ordinary training checkpoint")
        play, train, arena = cfg["self_play"], cfg["training"], cfg["arena"]
        inherited = {"games_per_iteration": play.get("games_per_iteration"),
                     "mcts_simulations": play.get("mcts_simulations"),
                     "updates_per_iteration": train.get("optimizer_steps_per_iteration"),
                     "replay_generations": cfg["replay"].get("generations"),
                     "replay_cap": cfg["replay"].get("cap"),
                     **({"replay_sampling": cfg["replay"]["sampling"]} if "sampling" in cfg["replay"] else {}),
                     **{k: train.get(k) for k in ("learning_rate", "batch_size", "gradient_clip")}}
        if "parameter_mode" in train:
            inherited["parameter_mode"] = train["parameter_mode"]
        raw["training"] = {**inherited, **raw["training"]}
        raw["arena"] = {"games": arena.get("games"), "mcts_simulations": arena.get("simulations"),
                        "every_iterations": arena.get("every_generations"),
                        **{k: arena[k] for k in ("tree_reuse", "board_size", "compare_to_parent", "master_seed", "execution") if k in arena},
                        **raw.get("arena", {})}
        raw["execution"] = {**{k: cfg["execution"][k] for k in EXECUTION_DEFAULTS}, **raw.get("execution", {})}
        settings = {k: play[k] for k in ("rules", "board_mix", "komi_mix", "komi_schedule", "komi_round", "komi", "tree_reuse") if k in play}
        if "komi_schedule" in raw.get("self_play", {}):
            settings.pop("komi_mix", None)
        elif "komi_mix" in raw.get("self_play", {}):
            settings.pop("komi_schedule", None)
            settings.pop("komi_round", None)
        if not {"search_mode", "mcts_mix"}.intersection(raw.get("self_play", {})):
            settings.update({k: play[k] for k in ("search_mode", "pcr", "mcts_mix") if k in play})
        if "selfplay_master_seed" in cfg["execution"]:
            settings["master_seed"] = cfg["execution"]["selfplay_master_seed"]
        raw["self_play"] = {**settings, **raw.get("self_play", {})}
    elif profile not in (None, "historical-v1"):
        raise ValueError("profile must be parent or historical-v1")
    job = parse_job(raw)
    if "training" in job and job["training"]["iterations"] is None and job["arenas"]:
        raise ValueError("unbounded training cannot reach subsequent arenas")
    if profile is None and "training" in job:
        training_keys = raw.get("training", {}).keys()
        arena_keys = raw.get("arena", {}).keys()
        match_fields = {"games", "mcts_simulations"}
        if job["training"]["iterations"] != 0:
            missing = set(TRAINING_DEFAULTS) - training_keys
            if job.get("self_play", {}).get("generate_only"):
                missing &= {"iterations", "games_per_iteration", "mcts_simulations"}
            else:
                missing.update(set(ARENA_DEFAULTS) - arena_keys)
            if "mcts_mix" in job.get("self_play", {}):
                missing.discard("mcts_simulations")
            if missing:
                raise ValueError("choose a profile or specify " + ", ".join(sorted(missing)))
        for test in raw.get("ab_tests", []):
            # A/B cadence equals the arm budget. Offline arms never play games.
            required = set(TRAINING_DEFAULTS) - {"iterations"}
            if test.get("offline_replay"):
                required -= {"games_per_iteration", "mcts_simulations"}
            arms = test.get("arms") or {k: test[k] for k in ("A", "B")}
            for name, arm in arms.items():
                missing = required - training_keys - arm.keys()
                if missing:
                    raise ValueError(f"arm {name} needs a profile or " + ", ".join(sorted(missing)))
            if not match_fields <= (arena_keys | test.get("arena", {}).keys()):
                raise ValueError("specify A/B Arena games and mcts_simulations or choose a profile")
        for match in raw.get("arenas") or []:
            if not match_fields <= (match.keys() | arena_keys):
                raise ValueError("specify Arena games and mcts_simulations or choose a profile")
    return job


def _sequence(value, normalize):
    from datetime import datetime, timezone

    _object(value, {"schema", "run_id", "topology", "sequence"}, "sequence job")
    if value.get("schema") != SCHEMA or value.get("topology", "torus9") != "torus9":
        raise ValueError("sequence requires a Torus9 operator job")
    owner = _name(value.get("run_id"), "run_id")
    items = value["sequence"]
    if not isinstance(items, list) or not items:
        raise ValueError("sequence requires a non-empty list")
    stages = []
    names = {owner}
    for index, item in enumerate(items):
        stage = _object(item, {"job", "not_before"}, "sequence stage")
        raw = stage.get("job")
        if not isinstance(raw, Mapping) or "sequence" in raw:
            raise ValueError("each stage requires a non-nested operator job")
        job = normalize(raw)
        if job["run_id"] in names:
            raise ValueError("sequence run_id values must be unique")
        names.add(job["run_id"])
        if index + 1 < len(items) and job.get("training", {}).get("iterations", 0) is None:
            raise ValueError("only the last stage can be unbounded")
        entry = {"job": job}
        if "not_before" in stage:
            date = datetime.fromisoformat(str(stage["not_before"]).replace("Z", "+00:00"))
            if date.tzinfo is None:
                raise ValueError("not_before requires an explicit timezone")
            entry["not_before"] = date.astimezone(timezone.utc).isoformat()
        stages.append(entry)
    return {"schema": SCHEMA, "topology": "torus9", "run_id": owner, "sequence": stages}


def parse_job(value):
    if isinstance(value, Mapping) and "sequence" in value:
        return _sequence(value, parse_job)
    if isinstance(value, Mapping) and value.get("profile") == "historical-v1":
        value = dict(value)
        del value["profile"]
    if isinstance(value, Mapping) and "allow_legacy_mcts" in value:
        raw = dict(value)
        if raw.pop("allow_legacy_mcts") is not True or not raw.get("override_reason"):
            raise ValueError("allow_legacy_mcts requires true and override_reason")
        return {**parse_job(raw), "allow_legacy_mcts": True}
    if not isinstance(value, Mapping) or "override_reason" not in value:
        return _parse_job(value)
    raw = dict(value)
    reason = raw.pop("override_reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("override_reason must explain the change in referee or search")
    return {**_parse_job(raw), "override_reason": reason.strip()}


def execution_policy(job):
    """Review actual scientific defaults before resolving artifacts or launching."""
    require_mcts()
    if "sequence" in job:
        policies = {stage["job"]["run_id"]: execution_policy(stage["job"]) for stage in job["sequence"]}
        return {"referee_default": golden2.ID, "stages": policies,
                "legacy_mcts": any(p["legacy_mcts"] for p in policies.values()),
                "referee_overrides": {k: p["referee_overrides"] for k, p in policies.items() if p["referee_overrides"]}}
    if "replay_budget" in job:
        raise ValueError("replay_budget requires legacy GOLDEN targets and cannot run with Golden-2")
    choices = {}
    if "rules" in job.get("self_play", {}):
        choices["self_play"] = job["self_play"]["rules"]
    for item in job.get("arenas", []):
        if item["referee"] != golden2.ID:
            choices["arenas." + item["id"]] = item["referee"]
    scratch = job.get("offline_scratch", {}).get("arena", {})
    if scratch.get("referee", golden2.ID) != golden2.ID:
        choices["offline_scratch.arena"] = scratch["referee"]
    backends = {}
    for item in job.get("arenas", []):
        default = gns.BACKEND if item["referee"] == golden2.ID else gns.PYTHON
        backends[item["id"]] = item.get("search_backends", {
            "candidate": default, "reference": "daoqi-analysis" if "external_player" in item else default})
    play = job.get("self_play", {})
    self_play = ("daoqi-analysis" if "external_player" in play else
                 gns.PYTHON if "rules" in play else play.get("search_backend", gns.BACKEND))
    if "offline_scratch" in job:
        self_play = None
    legacy = (self_play == gns.PYTHON or any(gns.PYTHON in pair.values() for pair in backends.values())
              or scratch.get("referee", golden2.ID) != golden2.ID)
    if legacy and not (job.get("allow_legacy_mcts") is True and job.get("override_reason")):
        raise ValueError("Legacy Python MCTS blocked. Require allow_legacy_mcts=true and override_reason")
    if choices and not job.get("override_reason"):
        raise ValueError(f"ОТКЛОНЕНИЕ ОТ GOLDEN-2: {choices}. Укажите причину в override_reason.")
    needs_native = (any(gns.BACKEND in pair.values() for pair in backends.values())
                    or (self_play == gns.BACKEND and "training" in job and
                        (job["training"]["iterations"] != 0 or job.get("ab_tests")))
                    or bool(scratch and scratch.get("referee") == golden2.ID))
    if needs_native:
        from ..gns_build import load
        load()
    return {"referee_default": golden2.ID, "search": "MCTS", "implementation": gns.BACKEND,
            "self_play_backend": self_play, "arena_backends": backends, "legacy_mcts": legacy,
            "referee_overrides": choices, "override_reason": job.get("override_reason")}


def _parse_job(value):
    raw = _object(
        value,
        {
            "schema", "run_id", "topology", "parent", "training", "arena",
            "execution", "ab_tests", "arenas", "self_play", "winner_selection", "offline_scratch", "replay_budget", "final_arena",
            "learning_curve", "arena_series", "replay_sources",
        },
        "job",
    )
    if raw.get("schema") != SCHEMA:
        raise ValueError(f"job.schema must be {SCHEMA}")
    _name(raw.get("run_id"), "run_id")
    if raw.get("topology", "torus9") != "torus9":
        raise ValueError(
            "The simple operator job currently supports Torus9 5CH; "
            "other topologies have no public job compiler"
        )

    if "arena_series" in raw:
        raise ValueError("arena_series retired. Use arenas with select_winner and reference=previous_winner")

    if "offline_scratch" in raw:
        from .scratch_job import normalize
        return normalize(raw)
    if "learning_curve" in raw:
        from .learning_curve import parse_parameters
        forbidden = set(raw) & {"replay_sources", "replay_budget", "final_arena", "training", "arena", "execution", "ab_tests", "arenas", "self_play", "winner_selection"}
        if forbidden:
            raise ValueError("learning_curve is an exclusive diagnostic mode; remove " + ", ".join(sorted(forbidden)))
        return {"schema": SCHEMA, "run_id": raw["run_id"], "topology": "torus9",
                "parent": _selector(raw.get("parent"), "parent"),
                "learning_curve": parse_parameters(raw["learning_curve"])}

    self_play = None
    if 'self_play' in raw:
        self_play = _object(raw['self_play'], {'search_mode', 'pcr', 'master_seed', 'tree_reuse', 'search_backend', 'rules', 'board_mix', 'komi_mix', 'komi_schedule', 'komi_round', 'mcts_mix', 'generate_only', 'external_player', 'komi_cycle', 'root_noise', 'referee', 'komi', 'collection_queue'}, 'self_play')
        require_current_referee(self_play.get('referee', golden2.ID))
        if 'search_backend' in self_play:
            if self_play['search_backend'] not in (gns.PYTHON, gns.BACKEND) or 'rules' in self_play:
                raise ValueError('Explicit self_play.search_backend requires golden-2')
            self_play.setdefault('referee', golden2.ID)
        if type(self_play.get("komi_round", False)) is not bool or ("komi_round" in self_play and "komi_schedule" not in self_play):
            raise ValueError("komi_round requires komi_schedule and a boolean value")
        if "komi_schedule" in self_play:
            scheduled_komi(self_play["komi_schedule"], 0)
            if ({"komi_mix", "komi_cycle", "external_player"}.intersection(self_play)
                    or self_play.get("generate_only") or "replay_sources" in raw):
                raise ValueError("komi_schedule requires ordinary online training without komi_mix, komi_cycle or external sources")
            self_play.setdefault("board_mix", {"9": 1})
            self_play.setdefault("referee", golden2.ID)
        if type(self_play.get("generate_only", False)) is not bool:
            raise ValueError("self_play.generate_only must be a boolean")
        if "root_noise" in self_play and "external_player" not in self_play:
            raise ValueError("root_noise requires external_player")
        if "komi_cycle" in self_play and not self_play.get("generate_only"):
            raise ValueError("komi_cycle requires generate_only")
        if "external_player" in self_play and self_play.setdefault("root_noise", True) is not True:
            raise ValueError("Daoqi self-play requires root_noise=true")
        if "komi_cycle" in self_play:
            cycle = self_play["komi_cycle"]
            if (not isinstance(cycle, list) or len(cycle) < 2 or "komi_mix" in self_play
                    or "komi" in self_play):
                raise ValueError("komi_cycle requires a list of at least two values and replaces komi and komi_mix")
            for value in cycle:
                multi_value.check_condition(9, _golden2_komi(value, golden2.ID))
        if "komi_mix" in self_play and self_play["komi_mix"] is None:
            raise ValueError("komi_mix requires weights")
        if "mcts_mix" in self_play:
            if (self_play["mcts_mix"] is None or self_play.setdefault("search_mode", "fixed") != "fixed"
                    or "pcr" in self_play or "external_player" in self_play):
                raise ValueError("mcts_mix requires fixed self-play weights without PCR or external_player")
        if self_play.get("generate_only") or "komi_mix" in self_play:
            self_play.setdefault("board_mix", {"9": 1})
        if 'komi' in self_play:
            self_play['komi'] = _golden2_komi(self_play['komi'], self_play.get('referee', golden2.ID))
        if 'rules' in self_play and self_play['rules'] not in MODES:
            raise ValueError('self_play.rules requires chinese, japanese or mixed on the current Daoqi runtime')
        if 'tree_reuse' in self_play:
            _tree_reuse(self_play['tree_reuse'], 'self_play.tree_reuse')
        if 'master_seed' in self_play:
            _integer(self_play['master_seed'], 'self_play.master_seed', minimum=0)
        resolve_search_mode(self_play)
    arena = _arena(raw.get("arena", {}))
    arenas = _arena_runs(raw.get("arenas", []), defaults=arena)
    winner_selection = None
    if raw.get("winner_selection") is not None:
        selection = _object(raw["winner_selection"],
                            {"candidate", "reference", "games", "mcts_simulations", "master_seed", "tree_reuse", "board_size", "execution"},
                            "winner_selection")
        winner_selection = _arena_runs(
            [{"id": "winner-selection", **selection}], defaults=arena)[0]
        if winner_selection["candidate"] == winner_selection["reference"]:
            raise ValueError("winner_selection must compare two distinct checkpoints")
        if raw.get("parent") is not None:
            raise ValueError("winner_selection replaces parent; do not specify both")
        if raw.get("ab_tests"):
            raise ValueError("winner_selection cannot be combined with ab_tests")

    # Arena-only jobs must not accidentally inherit the historical five-iteration
    # training default merely because the training section was omitted.
    arena_only_shape = bool(arenas) and "training" not in raw and "ab_tests" not in raw
    training_defaults = (
        {**TRAINING_DEFAULTS, "iterations": 0}
        if arena_only_shape
        else TRAINING_DEFAULTS
    )
    training = _training(raw.get("training", {}), defaults=training_defaults)
    if training.get("replay_sampling", {}).get("mode") == "policy_surprise":
        raise ValueError("replay_sampling must be an offline arm setting")
    if any(item.get("small_diagnostic") for item in arenas) and (
        training["iterations"] != 0 or raw.get("ab_tests") or winner_selection is not None
    ):
        raise ValueError("small_diagnostic requires an Arena-only job")
    if winner_selection is not None and training["iterations"] == 0:
        raise ValueError("winner_selection requires positive training iterations or null")

    execution = {
        **EXECUTION_DEFAULTS,
        **_object(raw.get("execution", {}), set(EXECUTION_DEFAULTS) | SELFPLAY_EXECUTION_OPTIONS, "execution"),
    }
    _integer(execution["workers"], "execution.workers")
    from ..inference_queue import validate_execution_resources
    validate_execution_resources(execution)
    if execution["device"] != "cuda":
        raise ValueError("Production Torus9 job requires device=cuda")

    if self_play:
        eligible = (self_play.get("generate_only") and isinstance(self_play.get("board_mix"), Mapping)
                    and set(self_play["board_mix"]) == {"9"}
                    and not {"komi_mix", "mcts_mix", "external_player", "rules"}.intersection(self_play))
        if "collection_queue" in self_play or (eligible and self_play.get("search_mode") == "fixed"
                                                and training["games_per_iteration"] > 128):
            if not eligible:
                raise ValueError("collection_queue requires Torus9 generate_only without mixed budgets or opponents")
            options = _object(self_play.get("collection_queue", {}), {"active_games", "gpu_batch_cap", "mode", "replay_positions"},
                              "collection_queue")
            workers = execution["workers"]
            active = _integer(options.setdefault("active_games", min(128, 8 * workers)), "active_games")
            cap = _integer(options.setdefault("gpu_batch_cap", 64), "gpu_batch_cap")
            if (active > 1024 or cap > 512 or active > workers * cap
                    or options.setdefault("mode", "continuous") not in ("serial", "continuous")):
                raise ValueError("Invalid collection_queue mode or active/GPU capacity")
            if "replay_positions" in options and (
                    options["replay_positions"] not in ("full", "all")
                    or self_play.get("search_mode") != "pcr"):
                raise ValueError("collection_queue.replay_positions requires PCR and must be full or all")
            self_play["collection_queue"] = options
            if self_play.setdefault("search_mode", "fixed") == "pcr" and (
                    options["mode"] != "continuous" or self_play.get("search_backend", gns.BACKEND) != gns.BACKEND):
                raise ValueError("PCR collection_queue requires continuous mode and daoqi-native-v1")

    tests = raw.get("ab_tests", [])
    if not isinstance(tests, list):
        raise ValueError("ab_tests must be a list")
    normalized_tests, names = [], set()
    for test in tests:
        item = _object(
            test,
            {"id", "iterations", "A", "B", "arena", "arms", "offline_replay", "training_seed"},
            "ab_test",
        )
        name = _name(item.get("id"), "ab_test.id")
        if name in names:
            raise ValueError("Duplicate A/B test id")
        names.add(name)
        iterations = _integer(item.get("iterations"), "ab_test.iterations")
        offline = item.get("offline_replay")
        training_seed = None
        if "training_seed" in item:
            if offline is None:
                raise ValueError("ab_test.training_seed is supported only for offline A/B tests")
            training_seed = _integer(item["training_seed"], "ab_test.training_seed", minimum=0)
        arm_values = item.get("arms")
        if arm_values is not None:
            if offline is None or "A" in item or "B" in item:
                raise ValueError("named arms are supported only for offline A/B tests")
            if not isinstance(arm_values, dict) or len(arm_values) < 2:
                raise ValueError("offline arms must contain at least two variants")
            for arm_name in arm_values:
                _name(arm_name, "offline arm id")
        else:
            arm_values = {arm: item.get(arm) for arm in ("A", "B")}
        if offline is not None:
            if training["iterations"] != 0:
                raise ValueError("offline A/B tests require training.iterations=0")
            if not isinstance(offline, list) or len(offline) != iterations:
                raise ValueError("offline_replay must specify one checkpoint per iteration")
            offline = [_selector(v, "offline_replay checkpoint") for v in offline]
        if arm_values is None or any(v is None for v in arm_values.values()):
            raise ValueError("Every A/B test must specify A and B training overrides")
        arms = {
            arm: _training(
                arm_values[arm],
                defaults={**training, "iterations": iterations},
                allow_iterations=False,
            )
            for arm in arm_values
        }
        for arm in arms.values():
            arm.pop("iterations")
            if offline is not None and "training_seed" in arm:
                raise ValueError("offline arm: unknown fields: training_seed, use ab_tests[].training_seed")
            if arm.get("replay_sampling", {}).get("mode") == "policy_surprise" and offline is None:
                raise ValueError("replay_sampling is supported only for offline experiments")
        test_arena = _object(
            item.get("arena", {}),
            {"games", "mcts_simulations", "tree_reuse", "master_seed", "reference", "board_size", "execution"},
            "ab_test.arena",
        )
        arena_reference = test_arena.pop("reference", None)
        if arena_reference is not None:
            if offline is None:
                raise ValueError("ab_test.arena.reference is supported only for offline experiments")
            arena_reference = _selector(arena_reference, "ab_test.arena.reference")
        arena_master_seed = None
        if "master_seed" in test_arena:
            arena_master_seed = _integer(
                test_arena.pop("master_seed"),
                "ab_test.arena.master_seed",
                minimum=0,
            )
        checked_arena = _arena(test_arena, defaults=arena)
        checked_arena.pop("every_iterations")
        if arena_master_seed is not None:
            checked_arena["master_seed"] = arena_master_seed
        if arena_reference is not None:
            checked_arena["reference"] = arena_reference
        normalized_test = {
            "id": name,
            "iterations": iterations,
            "arena": checked_arena,
            **({"offline_replay": offline, "arms": arms} if offline is not None else arms),
        }
        if training_seed is not None:
            normalized_test["training_seed"] = training_seed
        normalized_tests.append(normalized_test)

    if training["iterations"] is None and normalized_tests:
        raise ValueError("Unbounded training cannot be followed by A/B tests")
    if arena.get("compare_to_parent") and training["iterations"] == 0:
        raise ValueError("arena.compare_to_parent requires continuous training")
    if arena.get("compare_to_parent") and normalized_tests:
        raise ValueError("arena.compare_to_parent cannot be combined with A/B tests")

    parent = raw.get("parent")
    training_requested = training["iterations"] != 0
    if self_play and "referee" in self_play:
        if (self_play["referee"] != golden2.ID or "rules" in self_play or
                not (training_requested or any("offline_replay" not in t for t in normalized_tests))):
            raise ValueError("self_play.referee requires golden-2 and online training without rules")
    if self_play and ("board_mix" in self_play or "mcts_mix" in self_play):
        if (not training_requested or normalized_tests or winner_selection
                or "replay_budget" in raw or "rules" in self_play):
            raise ValueError("board_mix requires ordinary online training without rules or A/B")
        if self_play.get("generate_only") and (arenas or "final_arena" in raw):
            raise ValueError("generate_only cannot run arenas")
        BoardMix.parse(self_play.get("board_mix", {"9": 1}), training["games_per_iteration"],
                       None if self_play.get("generate_only") else training["updates_per_iteration"],
                       komi_mix=self_play.get("komi_mix"), mcts_mix=self_play.get("mcts_mix"),
                       komi_schedule=self_play.get("komi_schedule"), komi_round=self_play.get("komi_round", False))
        if execution["workers"] < len(self_play.get("komi_mix", {})):
            raise ValueError("komi_mix requires at least one worker per komi")
    if self_play and "rules" in self_play:
        if not training_requested or normalized_tests or winner_selection or "replay_budget" in raw:
            raise ValueError("self_play.rules requires ordinary online training with an explicit parent")
        if training["games_per_iteration"] < (4 if self_play["rules"] == "mixed" else 2):
            raise ValueError("Need fresh training and validation games for each rules profile")
    sources = {}
    if "replay_sources" in raw:
        from .replay_sources import normalize
        if (not training_requested or normalized_tests or winner_selection or "replay_budget" in raw
                or (self_play or {}).get("generate_only") or "rules" in (self_play or {})):
            raise ValueError("replay_sources requires ordinary online V5 training")
        sources["replay_sources"] = normalize(raw["replay_sources"], training["updates_per_iteration"])
    needs_parent = training_requested or bool(normalized_tests)
    if self_play and "external_player" in self_play:
        options = self_play["external_player"]
        if (not self_play.get("generate_only") or parent is not None or not isinstance(options, Mapping)
                or "board_size" in options or ("tree_reuse" in options and options["tree_reuse"] != self_play.get("tree_reuse", False))
                or "search_backend" in self_play):
            raise ValueError("Daoqi replaces parent in generate_only")
        caps = resolve_search_mode(self_play)
        if caps is not None and (
                options.get("tree_reuse_protocol") != 2 or not self_play.get("tree_reuse")
                or set(self_play["board_mix"]) != {"16"} or "komi_mix" in self_play or "rules" in self_play
                or self_play.get("referee", golden2.ID) != golden2.ID
                or not 2 <= caps.cheap_simulations < caps.full_simulations <= 4096
                or caps.full_simulations != training["mcts_simulations"]):
            raise ValueError("Daoqi PCR requires explicit protocol 2, Torus16, Golden-2, tree reuse, "
                             "no mixed komi, and training.mcts_simulations equal to the full cap [2,4096]")
        if caps is None and options.get("tree_reuse_protocol", 1) != 1:
            raise ValueError("Daoqi protocol 2 requires self_play.search_mode=pcr")
        visits = training["mcts_simulations"]
        if options.get("visits", visits) != visits:
            raise ValueError("Daoqi visits must equal mcts_simulations")
        self_play["external_player"] = DaoqiOptions.from_dict({**options, "visits": visits,
            "tree_reuse": self_play.get("tree_reuse", False)}).to_dict()
        if self_play.get("tree_reuse") and (len(self_play["board_mix"]) != 1 or "komi_mix" in self_play
                or training["games_per_iteration"] > self_play["external_player"]["analysis_workers"]):
            raise ValueError("Daoqi reuse requires one homogeneous batch and an exclusive slot per game")
    elif needs_parent and winner_selection is None:
        parent = _selector(parent, "parent")
    elif parent is not None:
        parent = _selector(parent, "parent")

    if any("external_player" in item for item in arenas) and (training_requested or normalized_tests or winner_selection):
        raise ValueError("External player requires an Arena-only operator job")
    if not training_requested and not normalized_tests and not arenas:
        raise ValueError(
            "Job has no work: specify training iterations, A/B tests, or arenas"
        )

    final_arena = None
    if 'final_arena' in raw:
        if not isinstance(training['iterations'], int) or training['iterations'] <= 0 or normalized_tests or winner_selection or raw.get('replay_budget'):
            raise ValueError('final_arena requires finite ordinary training without A/B, selection or replay_budget')
        item = _object(raw['final_arena'], {'reference', 'games', 'mcts_simulations', 'master_seed', 'tree_reuse', 'board_size', 'execution'}, 'final_arena')
        final_arena = {k: v for k, v in _arena_runs([{'id': 'final', 'candidate': parent, **item}], defaults=arena)[0].items() if k not in ('id', 'candidate', 'referee')}
    if self_play and "rules" in self_play and any(
        item.get("board_size", 9) != 9 for item in (arena, final_arena or {}, winner_selection or {})
    ):
        raise ValueError("Rule-conditioned Arena requires board_size=9")
    budget = None
    if 'replay_budget' in raw:
        from .replay_budget import parameters
        if training['iterations'] != 1 or normalized_tests or arenas or winner_selection:
            raise ValueError('replay_budget requires exactly one ordinary generation and no other comparisons')
        if arena['every_iterations'] <= 1:
            raise ValueError('replay_budget requires arena.every_iterations > 1 to avoid duplicate periodic Arena')
        budget = parameters(raw['replay_budget'], training['updates_per_iteration'])
    return {
        **sources,
        **({"winner_selection": {k: v for k, v in winner_selection.items() if k not in ("id", "referee")}}
           if winner_selection is not None else {}),
        **({"self_play": self_play} if self_play is not None else {}),
        **({"replay_budget": budget} if budget is not None else {}),
        **({"final_arena": final_arena} if final_arena is not None else {}),
        "schema": SCHEMA,
        "run_id": raw["run_id"],
        "topology": "torus9",
        "parent": parent,
        "training": training,
        "arena": arena,
        "execution": execution,
        "ab_tests": normalized_tests,
        "arenas": arenas,
    }


def resolve_checkpoint(selector, *, resolver):
    lineage, checkpoint = selector.split("/")
    matches = []
    for state in ("active", "archive"):
        root = resolver.runs_root / "torus9" / state / lineage
        path = root / "metadata" / "checkpoints" / (checkpoint + ".json")
        if path.is_file():
            matches.append(CheckpointNode.from_dict(json.loads(path.read_text())).checkpoint)
    if len(matches) != 1:
        raise ValueError(
            f"checkpoint {selector!r} must identify exactly one registered checkpoint"
        )
    ref = matches[0]
    if (
        ref.topology != "torus9"
        or ref.lineage_id != lineage
        or ref.checkpoint_id != checkpoint
    ):
        raise ValueError("Checkpoint selector disagrees with registered graph identity")
    return resolver.checkpoint(ref)


def resolve_parent(selector, *, resolver):
    # Compatibility name retained for callers/tests that patch the historical helper.
    return resolve_checkpoint(selector, resolver=resolver)


def _require_five_channel_checkpoint(node, label, *, rules=None, board_size=9):
    config = node.effective_config.config
    if config.topology != "torus9":
        raise ValueError(f"{label} must be a Torus9 checkpoint")
    if board_size != 9 and "weightspace_source_state_sha256" in config.extensions:
        raise ValueError(f"{label} uses a weightspace network restricted to Torus9")
    if rules in MODES and config.compatibility.get("architecture_id") == RULES_ARCHITECTURE_ID:
        return
    if config.compatibility.get("input_channels") != 5:
        raise ValueError(f"{label} must use the current 5-channel Torus9 network")


def _check_board_models(learner, sizes, komi=None):
    """Preflight each geometry against the real parent on CPU, without games."""
    import torch
    with torch.no_grad():
        for size in sizes:
            board = replace(BOARDS[size], komi=learner.model.board.komi if komi is None else komi)
            if board.komi != learner.model.board.komi:
                if learner.model.architecture_id not in KOMI_ARCHITECTURE_IDS:
                    raise ValueError("Configurable training komi requires V4 or V5")
                from ..model_factory import shared_board_model
                model = shared_board_model(learner.model, board)
            else:
                model = learner.board_model(board)
            sample = torch.zeros(1, *board.observation_shape)
            sample[:, 2] = sample[:, 4] = 1
            expected = [(1, board.action_count), (1, 3), (1, board.point_count, 3), (1,)]
            if model.architecture_id in MLV_ARCHITECTURE_IDS:
                heads = model.forward_training(sample)
                expected.append((1, 2 * board.point_count + 1))
            else:
                heads = model.forward_auxiliary(sample)
            if [tuple(y.shape) for y in heads] != expected or not all(torch.isfinite(y).all() for y in heads):
                raise ValueError(f"Invalid board_mix model output for {board.name}")


def _parameter_counts(model):
    return {mode: sum(p.numel() for n, p in model.named_parameters() if trainable(n, mode))
            for mode in PARAMETER_MODES}


def _base_config(parent, *, historical_replay=True, board_sizes=None, komi=None):
    """Inherit ordinary config, or bind the completed adaptation's replay."""
    effective = parent.effective_config.config
    if effective.compatibility.get("evaluation_only"):
        raise ValueError("Evaluation-only checkpoints cannot be training parents")
    if effective.extensions.get("diagnostic_evaluation_only"):
        raise ValueError("Diagnostic checkpoints are evaluation-only; training promotion requires a separate contract")
    if effective.extensions.get("training_driver") == DRIVER:
        config = effective.to_dict()
        if board_sizes and "board_mix" in config["self_play"]:
            from ..torus9_five_channel_training import OrdinaryTrainer
            learner = OrdinaryTrainer(parent.path, seed=effective.execution["training_master_seed"],
                                      learning_rate=effective.training["learning_rate"])
            if learner.model.architecture_id != effective.compatibility["architecture_id"]:
                raise ValueError("Checkpoint disagrees with board_mix architecture")
            if learner.parent_metadata.get("board_targets") != config["replay"].get("board_targets"):
                raise ValueError("Checkpoint disagrees with board_mix targets")
            config["training"]["parameter_counts"] = _parameter_counts(learner.model)
            _check_board_models(learner, board_sizes, komi)
        elif effective.compatibility.get("architecture_id") in KOMI_ARCHITECTURE_IDS:
            import torch
            from ..model_factory import model_from_metadata
            # Only model geometry is needed here. Avoid materializing Adam tensors.
            meta = torch.load(parent.path, map_location="meta", weights_only=True)["metadata"]
            with torch.random.fork_rng(devices=[]):
                config["training"]["parameter_counts"] = _parameter_counts(model_from_metadata(meta))
        # Offline replay is an experiment input, never an inherited training mode.
        for key in ("scratch_parent", "online_seed_override", "offline_training_seed_override", "offline_ab_replay", "policy_surprise_spec", "policy_surprise_cache", "replay_budget"):
            config["extensions"].pop(key, None)
        return config
    root = parent.owner_root
    metadata_path = parent.path.with_suffix(".metadata.json")
    meta = json.loads(metadata_path.read_text())
    scratch = effective.extensions.get("training_driver") == "offline_scratch"
    if scratch:
        from ..torus9_five_channel_training import OrdinaryTrainer
        step = meta.get("optimizer_step")
        architecture = effective.training.get("architecture_id", SCRATCH_ARCHITECTURE_ID)
        initial = (step == 0 and bool(board_sizes) and architecture in SIZE_ARCHITECTURE_IDS
                   and parent.generation == 0 and parent.node.genesis)
        if (type(step) is not int or step < (0 if initial else 1) or parent.ref.checkpoint_id != f"S{step}"
                or meta.get("artifact_sha256") != parent.ref.sha256
                or architecture not in SCRATCH_ARCHITECTURE_IDS or meta.get("architecture_id") != architecture
                or meta.get("architecture_config") != effective.to_dict()["compatibility"]
                or meta.get("identity") != effective.to_dict()["replay"]):
            raise ValueError("Expected a registered trained scratch checkpoint or a V3/V4/V5 S0 for board_mix")
        if initial:
            # Verify S0 against a fresh CPU initialization with the registered seed.
            from .scratch_training import ScratchTrainer
            ScratchTrainer(effective.training, "cpu", initial=parent.path)
        seed = effective.training["training_seed"]
        # Check the actual weights, named Adam state and all clocks during --check.
        learner = OrdinaryTrainer(parent.path, seed=seed, learning_rate=meta["learning_rate"], allow_size_s0=initial)
        if meta != {**learner.parent_metadata, "artifact_sha256": parent.ref.sha256}:
            raise ValueError("Scratch checkpoint differs from registered metadata")
        if board_sizes:
            _check_board_models(learner, board_sizes, komi)
        adam = effective.training["adam"]
        if any(tuple(group["betas"]) != (adam["beta1"], adam["beta2"]) or group["eps"] != adam["eps"]
               for group in learner.optimizer.param_groups):
            raise ValueError("Scratch Adam differs from registered training config")
        replay_fields = {"validation_buckets": []}
    else:
        if (
            meta.get("adaptation_update") != 2400
            or meta.get("observation_shape") != [5, 81]
            or meta.get("komi") != 1.5
            or meta.get("artifact_sha256") != parent.ref.sha256
        ):
            raise ValueError("Parent must be a completed komi=1.5 5CH adaptation or ordinary checkpoint")
        replay_fields = _adaptation_replay(root, meta) if historical_replay else {}
        seed = int(json.loads((root / "config.json").read_text())["seed"])
    return EffectiveConfig(
        topology="torus9",
        compatibility={
            "input_channels": 5,
            "observation_shape": [5, 81],
            "architecture_id": meta["architecture_id"],
            **({"board_spec": meta["board_spec"]} if "board_spec" in meta else {}),
            "target_fingerprint": meta["target_fingerprint"],
        },
        self_play={"komi": 1.5},
        training={
            "optimizer": "Adam",
            "weight_decay": 0.0,
            "l2_sp": False,
            "gradient_clip": 1.0,
            "lr_scheduler": None,
            **({"parameter_counts": _parameter_counts(learner.model)} if scratch else {}),
        },
        replay={"cap": None, "policy": "rolling-recent-generations"},
        execution={
            "device": "cuda",
            "workers": 16,
            "active_games_per_worker": 4,
            "inference_batch_cap": 64,
            "inference_batch_wait_ms": 1.0,
            "training_master_seed": seed,
            "selfplay_master_seed": 2026092901,
        },
        extensions={
            "training_driver": DRIVER,
            **({"scratch_parent": parent.ref.to_dict()} if scratch else {"adaptation_parent": parent.ref.to_dict()}),
            **replay_fields,
        },
    ).to_dict()


def _adaptation_replay(root, meta):
    state = json.loads((root / "state.json").read_text())
    requested = set(meta["replay_ids"])
    shards = [s for s in state["shards"] if s["sha"] in requested]
    if {s["sha"] for s in shards} != requested:
        raise ValueError("Adaptation replay references are incomplete")

    def shard_ref(shard):
        path = Path(shard["path"]).resolve()
        path.relative_to(root.resolve())
        if file_sha256(path) != shard["sha"]:
            raise ValueError("Adaptation replay SHA mismatch")
        return {"path": str(path), "sha": shard["sha"]}

    return {
        "initial_replay_buckets": [
            {"generation": g, "shards": [shard_ref(s) for s in shards if s["generation"] == g]}
            for g in sorted({s["generation"] for s in shards})
        ],
        "validation_buckets": [{"generation": 0, "shards": [
            shard_ref(s) for s in state["shards"] if s["generation"] == 0
        ]}],
    }


def _effective(base, training, arena, self_play=None, offline=None, *, parent_generation=0):
    cfg = copy.deepcopy(base)
    cfg["extensions"].pop("replay_sources", None)
    cfg["extensions"].pop("komi_schedule_parent", None)
    cfg["self_play"].pop("komi_schedule", None)
    cfg["self_play"].pop("komi_round", None)
    if "komi_schedule" in (self_play or {}):
        cfg["self_play"].pop("komi_mix", None)
        cfg["extensions"]["komi_schedule_parent"] = parent_generation
    if (self_play or {}).get("search_mode") == "fixed":
        cfg["self_play"].pop("pcr", None)
    cfg["self_play"].pop("search_backend", None)
    cfg["self_play"].pop("mcts_mix", None)
    if self_play is not None:
        settings = copy.deepcopy(self_play)
        settings.pop("generate_only", None)
        if 'master_seed' in settings:
            # The engine already owns this seed in the execution contract.
            # Keep the learner seed and inherited Adam state unchanged.
            cfg['execution']['selfplay_master_seed'] = settings.pop('master_seed')
        cfg['self_play'].update(settings)
    cfg["self_play"].update(
        games_per_iteration=training["games_per_iteration"],
        mcts_simulations=training["mcts_simulations"],
    )
    mode = training.get("parameter_mode", "full")
    cfg["training"]["parameter_mode"] = mode
    counts = cfg["training"].pop("parameter_counts", {})
    cfg["training"].pop("trainable_parameters", None)
    if mode in counts and "rules" not in cfg["self_play"]:
        cfg["training"]["trainable_parameters"] = counts[mode]
    cfg["training"].update(
        learning_rate=training["learning_rate"],
        batch_size=training["batch_size"],
        optimizer_steps_per_iteration=training["updates_per_iteration"],
        gradient_clip=training["gradient_clip"],
    )
    if "training_seed" in training:
        if offline is not None:
            raise ValueError("use ab_tests[].training_seed for offline replay")
        cfg["execution"]["training_master_seed"] = training["training_seed"]
        cfg["extensions"]["online_seed_override"] = True
    if "replay_cap" in training:
        cfg["replay"]["cap"] = training["replay_cap"]
    if "replay_sampling" in training:
        cfg["replay"]["sampling"] = training["replay_sampling"]
    cfg["replay"]["generations"] = training["replay_generations"]
    for key, default in EXECUTION_DEFAULTS.items():
        cfg["execution"].setdefault(key, default)
    cfg["arena"] = {
        "komi": cfg["self_play"]["komi"],
        "games": arena["games"],
        "simulations": arena["mcts_simulations"],
        **{k: arena[k] for k in ("master_seed", "execution") if k in arena},
        "every_generations": arena["every_iterations"],
        "reference_gap": arena["every_iterations"],
        "cpuct": 1.25,
        "fpu": 0.0,
        "watchdog": arena_move_limit(arena.get("board_size", 9)),
        **({"board_size": arena["board_size"]} if "board_size" in arena else {}),
        "diagnostic_only": True,
        "gating": False,
        **({"tree_reuse": arena["tree_reuse"]} if "tree_reuse" in arena else {}),
        **({"compare_to_parent": True} if arena.get("compare_to_parent") else {}),
    }
    if "scratch_parent" in cfg["extensions"] and (offline is not None or training["games_per_iteration"] < 2):
        raise ValueError("Starting from scratch requires at least two fresh self-play games")
    if offline is not None:
        cfg["extensions"]["offline_ab_replay"] = offline
    mode = (self_play or {}).get("rules")
    board = replace(TORUS9, komi=cfg["self_play"].get("komi", TORUS9.komi))
    if board != TORUS9 and cfg["compatibility"].get("architecture_id") not in KOMI_ARCHITECTURE_IDS:
        raise ValueError("Configurable training komi requires V4 or V5")
    local_referee = golden2.referee_contract(board.komi) if offline is None and mode is None else None
    old_komi = base["self_play"].get("komi", TORUS9.komi)
    komi_change = (local_referee is not None and board.komi != old_komi
                   and base["self_play"].get("referee") == golden2.referee_contract(old_komi))
    if local_referee:
        if cfg["compatibility"].get("input_channels") != 5:
            raise ValueError("Golden-2 requires online 5CH training")
        cfg["self_play"].setdefault("search_backend", gns.BACKEND)
        cfg["self_play"]["referee"] = cfg["arena"]["referee"] = local_referee
        cfg["arena"]["komi"] = board.komi
        cfg["compatibility"]["target_fingerprint"] = board.target_fingerprint(local_referee)
        if cfg["compatibility"].get("architecture_id") in KOMI_ARCHITECTURE_IDS:
            cfg["compatibility"]["board_spec"] = asdict(board)
        for field in ("initial_replay_buckets", "validation_buckets"):
            cfg["extensions"].pop(field, None)
    if "board_mix" in cfg["self_play"]:
        if (offline is not None or cfg["compatibility"].get("architecture_id") not in SCRATCH_ARCHITECTURE_IDS
                or "board_mix" not in (self_play or {})):
            raise ValueError("board_mix requires an explicit mix and online 5CH scratch parent")
        mix = BoardMix.parse(self_play["board_mix"], training["games_per_iteration"], training["updates_per_iteration"],
                             referee=local_referee, komi_mix=self_play.get("komi_mix"), mcts_mix=self_play.get("mcts_mix"),
                             komi_schedule=self_play.get("komi_schedule"), komi_round=self_play.get("komi_round", False))
        if mix.komi_mix and cfg["compatibility"]["architecture_id"] not in MLV_ARCHITECTURE_IDS:
            raise ValueError("komi_schedule requires an MLV model" if mix.scheduled else "komi_mix requires an MLV model")
        if "komi_mix" in base["self_play"] and not mix.komi_mix:
            raise ValueError("Specify komi_mix explicitly when continuing a mixed parent")
        if cfg["compatibility"]["architecture_id"] in MLV_ARCHITECTURE_IDS:
            for size in self_play["board_mix"]:
                multi_value.check_condition(int(size), board.komi)
        if "board_mix" in base["self_play"] and set(base["self_play"]["board_mix"]) != set(self_play["board_mix"]):
            raise ValueError("Changing the set of board_mix sizes requires a fresh scratch parent")
        if "board_mix" not in base["self_play"] and "scratch_parent" not in cfg["extensions"] and not mix.komi_mix:
            raise ValueError("Start board_mix from a trained offline scratch checkpoint or a V3/V4/V5 S0")
        if "board_mix" in base["self_play"] and base["replay"]["board_targets"] != mix.targets and not komi_change and not mix.komi_mix:
            raise ValueError("Changing board_mix referee requires a fresh scratch parent")
        cfg["replay"]["board_targets"] = mix.targets
    elif mode is not None:
        if (offline is not None or cfg["compatibility"].get("architecture_id")
                not in (SCRATCH_ARCHITECTURE_ID, RULES_ARCHITECTURE_ID)):
            raise ValueError("Rule conditioning requires an online Torus9 scratch or derived ordinary checkpoint")
        referee = rule_contract(mode)
        cfg["compatibility"].update(architecture_id=RULES_ARCHITECTURE_ID,
            input_channels=TORUS9_RULES.input_channels, observation_shape=list(TORUS9_RULES.observation_shape),
            board_spec=asdict(TORUS9_RULES), target_fingerprint=TORUS9_RULES.target_fingerprint(referee))
        cfg["self_play"]["referee"] = cfg["arena"]["referee"] = referee
        for field in ("initial_replay_buckets", "validation_buckets"):
            cfg["extensions"].pop(field, None)
    elif cfg["compatibility"].get("architecture_id") == RULES_ARCHITECTURE_ID:
        raise ValueError("Rule-conditioned parent requires explicit self_play.rules")
    elif local_referee:
        if not komi_change and base["self_play"].get("referee") not in (None, local_referee):
            raise ValueError("Incompatible parent referee for Golden-2")
    elif cfg["self_play"].get("referee") is not None:
        raise ValueError("Historical Golden replay experiments cannot take a Daoqi parent")
    if offline is None:
        cfg["execution"].setdefault("inference_batch_cap", 64)
        default_slots = selfplay_capacity(cfg["compatibility"], cfg["self_play"], cfg["execution"])
        # An explicit execution object wins; parent selection supplies only
        # the old machine defaults, not an inferred relationship to GPU rows.
        cfg["execution"].setdefault("active_games_per_worker", default_slots)
    result = EffectiveConfig.from_dict(cfg)
    validate_config(result)
    return result.to_dict()


def _offline_effective(base, training, arena, offline, self_play=None, training_seed=None):
    cfg = _effective(base, training, arena, self_play, offline=offline)
    if offline is not None:
        if any(len(row["buckets"]) != training["replay_generations"] for row in offline):
            raise ValueError("offline replay window differs from requested replay_generations")
        cfg["extensions"]["offline_ab_replay"] = offline
    if training_seed is not None:
        cfg["execution"]["training_master_seed"] = training_seed
        # Allow the new learner RNG on the first candidate while retaining
        # strict seed continuity after that candidate is checkpointed.
        cfg["extensions"]["offline_training_seed_override"] = True
    return cfg


def _arena_execution(arena):
    return {
        "games": arena["games"],
        "workers": 16,
        "games_per_worker": 4,
        "inference_batch_rows": 64,
        "inference_batch_wait_ms": 1.0,
        "device": "cuda",
        **arena.get("execution", {}),
        "strict_production": not arena.get("small_diagnostic", False),
        "monitoring_acceptance": False,
        "min_mean_inference_batch_rows": 0.0,
        "min_effective_cpu_cores": 0.0,
        "early_gate_enabled": False,
    }


def _arena_profile(arena, *, rules=None):
    rules = require_current_referee(rules if rules is not None else golden2.ID)
    size = _board_size(arena.get("board_size", 9))
    if size != 9 and rules != golden2.ID:
        raise ValueError("Large-board Arena requires Golden-2")

    return torus_profile(size=size, komi=arena.get("komi", 1.5), simulations=arena["mcts_simulations"],
                         five_channel=rules not in MODES, reuse=arena.get("tree_reuse", False),
                         referee=rules, wdl_only=arena.get("utility") == "wdl", backends=arena.get("search_backends"))


def _validate_arena_player(player, item):
    if player.effective_config.config.compatibility.get("architecture_id") in MLV_ARCHITECTURE_IDS:
        multi_value.check_condition(item.get("board_size", 9), item.get("komi", 1.5), inference_only=True)
        if item.get("referee") in MODES:
            raise ValueError("MLV requires an area-scoring 5CH Arena")


def _arena_step(job, item, candidate, reference, previous, *, execution_commit):
    arena = item
    external = isinstance(reference, DaoqiPlayer)
    for player in ((candidate,) if external else (candidate, reference)):
        _validate_arena_player(player, item)
    step_id = "arena-" + item["id"]
    profile = _arena_profile(arena, rules=item.get("referee"))
    config = {
        "candidate_checkpoint": candidate.ref.to_dict(),
        **({"external_player": reference.to_dict()} if external else
           {"reference_checkpoint": reference.ref.to_dict()}),
        "arena_config": _arena_execution(arena),
        "profile": profile,
        "master_seed": item["master_seed"],
        "candidate_label": candidate.ref.checkpoint_id,
        "reference_label": reference.name if external else reference.ref.checkpoint_id,
        "comparison": f"{job['run_id']}:{item['id']}",
        "workload": {
            "mode": "diagnostic-only",
            "gating": "off",
            "paired_starts": True,
            "color_swap": True,
            "operator_job_id": job["run_id"],
            "arena_id": item["id"],
        },
    }
    if external:
        config["arena_config"]["strict_production"] = False
        if "startset" in item:
            config["startset"] = item["startset"]
    if "search_backends" in item:
        config["workload"]["search_backends"] = item["search_backends"]
        for role in ("candidate", "reference"):
            config[role + "_label"] += "-" + item["search_backends"][role]
    if "frozen_startset" in item:
        from tools.arena_profiles.torus9 import frozen_prefix
        frozen_prefix(item["frozen_startset"], item["master_seed"], item["games"] // 2, item.get("komi", 1.5))
        config["workload"]["frozen_startset"] = item["frozen_startset"]
    config["execution_code_commit"] = execution_commit or resolve_execution_commit(Path(__file__).resolve().parents[2], "HEAD")
    return {
        "step_id": step_id,
        "action": "arena",
        "dependencies": [previous] if previous else [],
        "config": config,
    }


def compile_job(value, *, runs_root=None, resolver=None, execution_commit=None):
    """Read/verify input identities and return a deterministic standard workflow."""
    job = parse_job(value)
    policy = execution_policy(job)
    plan = _compile_workflow(job, resolver or ArtifactResolver(runs_root), execution_commit)
    allocations = {}
    previews = {}
    budgets = {}
    for step in plan["workflow"]["steps"]:
        config = step["config"]
        if step["action"] == "continuous_training":
            config = config.get("effective_config", {})
        play = config.get("self_play", {})
        if "komi_schedule" in play:
            previews[step["step_id"]] = ([sorted(map(float, play["komi_schedule"])) for _ in range(12)]
                if play.get("komi_round") else [float(scheduled_komi(play["komi_schedule"], i)[0]) for i in range(12)])
        elif "komi_mix" in play or "mcts_mix" in play:
            mix = BoardMix.parse(play.get("board_mix", {"9": 1}), play["games_per_iteration"], None,
                                 komi_mix=play.get("komi_mix"), mcts_mix=play.get("mcts_mix"))
            allocations[step["step_id"]] = mix.games
            if mix.mcts_mix:
                budgets[step["step_id"]] = mix.budgets
    return {**plan, "referee_default": policy["referee_default"], "execution_policy": policy,
            **({"komi_schedule_preview": previews} if previews else {}),
            **({"games_by_mcts": budgets} if budgets else {}),
            **({"games_per_iteration_by_condition": allocations} if allocations else {})}


def _prefix_refs(value, prefix):
    if isinstance(value, dict):
        if set(value) == {"$ref"}:
            return {"$ref": prefix + value["$ref"]}
        return {key: _prefix_refs(item, prefix) for key, item in value.items()}
    if isinstance(value, list):
        return [_prefix_refs(item, prefix) for item in value]
    return value


def _compile_workflow(job, resolver, execution_commit):
    if "sequence" in job:
        steps = []
        for index, stage in enumerate(job["sequence"], 1):
            prefix = f"s{index}-"
            if "not_before" in stage:
                steps.append({"step_id": prefix + "wait", "action": "wait_until",
                              "dependencies": [steps[-1]["step_id"]] if steps else [],
                              "config": {"not_before": stage["not_before"]}})
            plan = _compile_workflow(stage["job"], resolver, execution_commit)
            for step in plan["workflow"]["steps"]:
                dependencies = [prefix + name for name in step.get("dependencies", [])]
                if steps and steps[-1]["step_id"] not in dependencies:
                    dependencies.append(steps[-1]["step_id"])
                steps.append({**step, "step_id": prefix + step["step_id"], "dependencies": dependencies,
                              "config": _prefix_refs(step["config"], prefix)})
        workflow = {"workflow_id": job["run_id"], "topology": "torus9", "steps": steps}
        WorkflowSpec.from_dict(workflow)
        return {"schema": "gocube-orchestrator-v2-run-spec-v1", "mode": "workflow", "workflow": workflow}

    def configured_parent(node, **options):
        base = _base_config(node, **options)
        # These are operator choices, not properties of inherited weights.
        for key in SELFPLAY_EXECUTION_OPTIONS:
            base["execution"].pop(key, None)
        base["execution"].update(job["execution"])
        if (base["replay"].get("sampling") or {}).get("mode") == "policy_surprise":
            # The cache belongs to the old immutable window. A new window
            # needs its own evidence for every inheriting offline arm.
            for test in job["ab_tests"]:
                if "offline_replay" in test:
                    for arm in test.get("arms", {k: test[k] for k in ("A", "B") if k in test}).values():
                        arm.setdefault("replay_sampling", base["replay"]["sampling"])
        return base

    if "offline_scratch" in job:
        from .scratch_job import compile_scratch
        workflow = {"workflow_id": job["run_id"], "topology": "torus9",
                    "steps": [{"step_id": "training", "action": "continuous_training",
                               "config": compile_scratch(job, resolver)}]}
        WorkflowSpec.from_dict(workflow)
        return {"schema": "gocube-orchestrator-v2-run-spec-v1", "mode": "workflow", "workflow": workflow}
    if "learning_curve" in job:
        from .learning_curve import compile_parameters
        config = compile_parameters(job, resolver=resolver)
        result = {"schema": "gocube-orchestrator-v2-run-spec-v1", "mode": "workflow",
                  "workflow": {"workflow_id": job["run_id"], "topology": "torus9",
                               "steps": [{"step_id": "learning-curve", "action": "learning_curve", "config": config}]}}
        WorkflowSpec.from_dict(result["workflow"])
        return result
    steps = []
    previous = None

    parent = None
    base = None
    mixed_boards = "board_mix" in job.get("self_play", {})
    selection = job.get("winner_selection")
    if selection is not None:
        item = {"id": "winner-selection", **selection}
        candidates = {}
        for role in ("candidate", "reference"):
            node = resolve_checkpoint(item[role], resolver=resolver)
            _require_five_channel_checkpoint(node, "Winner selection " + role, board_size=item.get("board_size", 9))
            candidates[role] = node
        step = _arena_step(job, item, candidates["candidate"], candidates["reference"], None,
                           execution_commit=execution_commit)
        steps.append(step)
        choices = {}
        for role, node in candidates.items():
            effective = _effective(configured_parent(node, historical_replay=False),
                                   job["training"], job["arena"], job.get("self_play"))
            choices[role] = {"checkpoint": node.ref.to_dict(), "effective_config": effective}
            ContinuousTrainingConfig(
                parent_checkpoint=node.ref.to_dict(), lineage_id=job["run_id"],
                effective_config=effective, generations=job["training"]["iterations"],
                arena_cadence=job["arena"]["every_iterations"],
                arena_config=_arena_execution(job["arena"]),
                arena_profile=_arena_profile(dict(job["arena"], komi=effective["self_play"]["komi"])),
            )
        komis = {choice["effective_config"]["self_play"]["komi"] for choice in choices.values()}
        if len(komis) != 1:
            raise ValueError("winner_selection requires a common training komi")
        steps.append({"step_id": "winner", "action": "select",
                      "dependencies": [step["step_id"]], "config": {
                          "rule": "arena-winner",
                          "arena_result": {"$ref": step["step_id"] + ".outputs"},
                          "expected_games": item["games"], "candidates": choices}})
        previous = "winner"
    training_requested = job["training"]["iterations"] != 0
    if training_requested or job["ab_tests"]:
        arena = job["arena"]
        if selection is not None:
            main_config = {"$ref": "winner.outputs.selected_effective_config"}
            parent_ref = {"$ref": "winner.outputs.selected"}
        else:
            external = job.get("self_play", {}).get("external_player")
            if external:
                options = DaoqiOptions.from_dict(external)
                if options.tree_reuse_protocol == 2:
                    from dataclasses import replace
                    options = replace(options, board_size=16)
                player = DaoqiPlayer.resolve(options)
            elif mixed_boards and job["parent"].endswith("/best-validation"):
                from .scratch_job import validation_winner
                parent = validation_winner(job["parent"].split("/")[0], resolver)
            else:
                parent = resolve_parent(job["parent"], resolver=resolver)
            if job.get("self_play", {}).get("generate_only"):
                play = dict(job["self_play"])
                if external:
                    play["external_player"] = player.to_dict()
                else:
                    play.setdefault("search_backend", gns.BACKEND)
                    cfg = parent.effective_config.config
                    if cfg.compatibility.get("architecture_id") not in COLLECTION_MLV_ARCHITECTURE_IDS:
                        raise ValueError("generate_only requires a registered V5 or NBT5 parent")
                    for size in play["board_mix"]:
                        _require_five_channel_checkpoint(parent, "Frozen self-play", board_size=int(size))
                    for key in ("komi", "tree_reuse", "search_mode", "pcr"):
                        if key in cfg.self_play and not (key == "pcr" and play.get("search_mode") == "fixed"):
                            play.setdefault(key, cfg.self_play[key])
                play.setdefault("komi", play.get("komi_cycle", [1.5])[0])
                multi_value.check_condition(9, play["komi"])
                play.setdefault("master_seed", 2026092901 if external else cfg.execution.get("selfplay_master_seed", 2026092901))
                play.update({k: job["training"][k] for k in ("games_per_iteration", "mcts_simulations")})
                step = {"step_id": "collection", "action": "frozen_collection",
                        "config": {"run_id": job["run_id"], "parent": None if external else parent.ref.to_dict(),
                                   "lineage_topology": collection_topology(play["board_mix"]),
                                   **({"architecture_id": cfg.compatibility["architecture_id"]}
                                      if not external and cfg.compatibility["architecture_id"] != MLV_ARCHITECTURE_ID else {}),
                                   "iterations": job["training"]["iterations"], "self_play": play,
                                   "execution": job["execution"]}}
                workflow = {"workflow_id": job["run_id"], "topology": "torus9", "steps": [step]}
                WorkflowSpec.from_dict(workflow)
                return {"schema": "gocube-orchestrator-v2-run-spec-v1", "mode": "workflow", "workflow": workflow}
            need_history = any("offline_replay" in test for test in job["ab_tests"])
            if mixed_boards:
                base = configured_parent(parent, historical_replay=False, board_sizes=job["self_play"]["board_mix"],
                                    komi=job["self_play"].get("komi"))
            else:
                base = configured_parent(parent, historical_replay=need_history)
            if base["compatibility"].get("input_channels") not in (5, TORUS9_RULES.input_channels):
                raise ValueError("Simple jobs cannot launch retired 6-channel training")
            if training_requested:
                main_config = _effective(base, job["training"], arena, job.get("self_play"),
                                         parent_generation=parent.ref.generation)
                if "replay_sources" in job:
                    from .replay_sources import allocation, references
                    if main_config["compatibility"]["architecture_id"] not in MLV_ARCHITECTURE_IDS:
                        raise ValueError("replay_sources requires an MLV model")
                    spec = job["replay_sources"]
                    for source in spec["datasets"]:
                        list(references(resolver.runs_root, source))
                    from ..torus9_five_channel_training import board_mix
                    allocation(spec, job["training"]["updates_per_iteration"],
                             board_mix(EffectiveConfig.from_dict(main_config)))
                    main_config["extensions"]["replay_sources"] = spec
            parent_ref = parent.ref.to_dict()
        if training_requested:
            config = {
                "parent_checkpoint": parent_ref,
                "lineage_id": job["run_id"],
                "effective_config": main_config,
                "generations": job["training"]["iterations"],
                "arena_cadence": arena["every_iterations"],
                "arena_reference_gap": arena["every_iterations"],
                "arena_reference_parent": arena.get("compare_to_parent", False),
                "arena_config": _arena_execution(arena),
                "arena_profile": _arena_profile(dict(arena, komi=next(iter(komis)) if selection else main_config["self_play"]["komi"]),
                                                rules=job.get("self_play", {}).get("rules") or job.get("self_play", {}).get("referee")),
                "arena_master_seed": arena.get("master_seed", ARENA_RUN_MASTER_SEED),
                "arena_workload": {
                    "mode": "diagnostic-only",
                    "gating": "off",
                    "paired_starts": True,
                    "color_swap": True,
                },
            }
            if selection is None:
                ContinuousTrainingConfig(**config)
            steps.append(
                {
                    "step_id": "training",
                    "action": "continuous_training",
                    **({"dependencies": [previous]} if previous else {}),
                    "config": config,
                }
            )
            parent_ref = {"$ref": "training.outputs.checkpoint"}
            previous = "training"

        for test in job["ab_tests"]:
            step_id = "ab-" + test["id"]
            test_arena = {
                **test["arena"],
                "every_iterations": test["iterations"],
            }
            offline = None
            if "offline_replay" in test:
                from .offline_replay import resolve_offline_replay
                offline = resolve_offline_replay(test["offline_replay"], parent=parent, resolver=resolver)
            surprise_spec = None
            weights = {arm["replay_sampling"]["weight"] for arm in test.get("arms", {key:test[key] for key in ("A", "B") if key in test}).values()
                       if arm.get("replay_sampling", {}).get("mode") == "policy_surprise"}
            if weights:
                variants = test.get("arms") or {name: test[name] for name in ("A", "B")}
                if any(arm.get("replay_cap", base["replay"].get("cap")) is not None for arm in variants.values()):
                    raise ValueError("replay_cap conflicts with full-window policy surprise telemetry")
                if len(weights) != 1:
                    raise ValueError("One historical surprise weight per experiment is supported")
                from ..policy_surprise import resolve_spec
                surprise_spec = resolve_spec(offline, parent=parent, resolver=resolver, weight=next(iter(weights)))
            config = {
                "experiment_id": job["run_id"] + "-" + step_id,
                "topology": "torus9",
                "parent": parent_ref,
                "arms": [
                    {
                        "arm_id": arm,
                        "generations": test["iterations"],
                        "lineage_id": job["run_id"] + "-" + step_id + "-" + arm,
                        "config": _offline_effective(
                            base,
                            test.get("arms", test)[arm],
                            test_arena,
                            offline,
                            job.get("self_play"),
                            training_seed=test.get("training_seed"),
                        ),
                    }
                    for arm in test.get("arms", {"A": {}, "B": {}})
                ],
                "arena": {
                    "config": _arena_execution(test_arena),
                    "profile": _arena_profile(dict(test_arena, komi=job.get("self_play", {}).get("komi", base["self_play"]["komi"]))),
                    "master_seed": test_arena.get("master_seed", ARENA_RUN_MASTER_SEED),
                    "winner_rule": "candidate_if_wins_gt_losses_else_reference",
                },
            }
            if test_arena.get("reference") is not None:
                reference = resolve_checkpoint(test_arena["reference"], resolver=resolver)
                _require_five_channel_checkpoint(reference, "Offline Arena reference", board_size=test_arena.get("board_size", 9))
                config["offline_reference"] = reference.ref.to_dict()
            if surprise_spec is not None:
                for arm in config["arms"]:
                    arm["config"]["extensions"]["policy_surprise_spec"] = surprise_spec
            # Validate all concrete budgets/contracts before training. Only the
            # future checkpoint identity is replaced here, never an arm setting.
            ExperimentConfig.from_dict({**config, "parent": parent.ref.to_dict()})
            steps.append(
                {
                    "step_id": step_id,
                    "action": "experiment",
                    **({"failure_policy": {"on_technical_failure": "retry", "max_retries": 2}}
                       if offline is not None else {}),
                    "dependencies": [previous] if previous else [],
                    "config": config,
                }
            )
            previous = step_id

    if job.get('final_arena'):
        item = {'id': 'final', **job['final_arena']}
        reference = (parent if item['reference'] == job['parent']
                     else resolve_checkpoint(item['reference'], resolver=resolver))
        item['komi'] = main_config['self_play'].get('komi', 1.5)
        if 'rules' in job.get('self_play', {}):
            item['referee'] = job['self_play']['rules']
        _require_five_channel_checkpoint(reference, 'Final Arena reference', rules=item.get('referee'), board_size=item.get('board_size', 9))
        step = _arena_step(job, item, parent, reference, previous, execution_commit=execution_commit)
        step['config']['candidate_checkpoint'] = {'$ref': 'training.outputs.checkpoint'}
        step['config']['candidate_label'] = 'training-final'
        steps.append(step)
        previous = step['step_id']

    # Arena-only (or post-training) comparisons are compiled into ordinary V2
    # workflow Arena actions. The operator plan stores immutable checkpoint
    # references with hashes; no checkpoint is copied into the evaluation.
    possible_winners = []
    for item in job["arenas"]:
        candidate = resolve_checkpoint(item["candidate"], resolver=resolver)
        _require_five_channel_checkpoint(candidate, "Arena candidate", rules=item.get("referee"), board_size=item.get("board_size", 9))
        if "external_player" in item:
            player = DaoqiPlayer.resolve(DaoqiOptions.from_dict(item["external_player"]))
            step = _arena_step(job, item, candidate, player, previous, execution_commit=execution_commit)
            steps.append(step)
            previous = step["step_id"]
            continue
        dynamic = item["reference"] == "previous_winner"
        if not dynamic:
            possible_winners = [resolve_checkpoint(item["reference"], resolver=resolver)]
        for opponent in possible_winners:
            _require_five_channel_checkpoint(opponent, "Arena reference", rules=item["referee"],
                                             board_size=item.get("board_size", 9))
            if (dynamic or item.get("select_winner")) and opponent.ref == candidate.ref:
                raise ValueError("Winner comparison requires distinct checkpoints")
            _validate_arena_player(opponent, item)
        reference = possible_winners[0]
        possible_winners.append(candidate)
        step = _arena_step(job, item, candidate, reference, previous, execution_commit=execution_commit)
        config = step["config"]
        if item.get("reference") == "previous_winner":
            config["reference_checkpoint"] = {"$ref": previous + ".outputs.selected"}
            config["reference_label"] = {"$ref": previous + ".outputs.selected.checkpoint_id"}
        steps.append(step)
        previous = step["step_id"]
        if item.get("select_winner"):
            select_id = "winner-" + item["id"]
            steps.append({"step_id": select_id, "action": "select", "dependencies": [previous], "config": {
                "rule": "arena-winner", "tie": "reference", "arena_result": {"$ref": previous + ".outputs"},
                "expected_games": item["games"], "candidates": {
                    role: {"checkpoint": config[role + "_checkpoint"], "effective_config": {}}
                    for role in ("candidate", "reference")}}})
            previous = select_id

    result = {
        "schema": "gocube-orchestrator-v2-run-spec-v1",
        "mode": "workflow",
        "workflow": {
            "workflow_id": job["run_id"],
            "topology": "torus9",
            "steps": steps,
        },
    }
    WorkflowSpec.from_dict(result["workflow"])
    return result
