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
from tools.arena_profiles.torus9 import _load_frozen_starts

from .. import golden2, multi_value
from ..artifact_graph import CheckpointNode, EffectiveConfig
from ..artifact_resolver import ArtifactResolver
from ..provenance import file_sha256
from ..torus9_pcr import resolve_search_mode
from ..torus9_m137_5ch import (
    RULES_ARCHITECTURE_ID, SCRATCH_ARCHITECTURE_ID, SCRATCH_ARCHITECTURE_IDS,
    SIZE_ARCHITECTURE_IDS, KOMI_ARCHITECTURE_IDS, MLV_ARCHITECTURE_ID,
)
from ..board_spec import TORUS9, TORUS9_RULES
from ..torus9_rules import MODES, contract as rule_contract
from ..torus9_five_channel_training import SCHEMA as DRIVER, validate_config
from .board_mix import BOARDS, BoardMix
from .continuous_training import ContinuousTrainingConfig
from .experiment_plan import ExperimentConfig
from .immutable_runtime import resolve_execution_commit
from .topology_binding import profile_komi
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
    allowed = (set(TRAINING_DEFAULTS) | {"replay_sampling"}) - (set() if allow_iterations else {"iterations"})
    result = {**defaults, **_object(value, allowed, "training")}
    for key, number in result.items():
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
    result = {**defaults, **_object(value, {*ARENA_DEFAULTS, "tree_reuse", "compare_to_parent", "board_size"}, "arena")}
    for key, number in result.items():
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
        _integer(number, "arena." + key)
    if result["games"] % 2 or result["games"] < 64:
        raise ValueError("Production arena requires an even games count >= 64")
    return result


def _external_execution(value):
    defaults = {"workers": 8, "games_per_worker": 8, "inference_batch_rows": 64,
                "inference_batch_wait_ms": 4.0}
    result = {**defaults, **_object(value, set(defaults), "external Arena execution")}
    for key in ("workers", "games_per_worker", "inference_batch_rows"):
        _integer(result[key], f"external Arena execution.{key}")
    wait = result["inference_batch_wait_ms"]
    if type(wait) not in (float, int) or not math.isfinite(wait) or wait < 0:
        raise ValueError("external Arena inference_batch_wait_ms must be finite and non-negative")
    if result["games_per_worker"] > result["inference_batch_rows"]:
        raise ValueError("external Arena batch cap must cover one worker's lanes")
    return result


def _external_startset(value, *, seed, games):
    if value is None:
        return {}, {}
    item = _object(value, {"path", "pair_indices"}, "external Arena startset")
    path = item.get("path")
    if not isinstance(path, str) or not Path(path).is_absolute():
        raise ValueError("external Arena startset.path must be an absolute path")
    path = Path(path).resolve(strict=True)
    indices = item.get("pair_indices")
    if indices is not None and (
        not isinstance(indices, list) or any(type(index) is not int or index < 0 for index in indices)
        or len(indices) != len(set(indices))
    ):
        raise ValueError("external Arena startset.pair_indices must be unique nonnegative integers")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or not isinstance(raw.get("fingerprint"), str):
        raise ValueError("external Arena startset requires a declared fingerprint")
    starts = _load_frozen_starts(
        path, master_seed=seed, pair_indices=indices, expected_fingerprint=raw["fingerprint"], komi=1.5,
    )
    if (len(starts) != games // 2 or len({row.get("start_id") for row in starts}) != len(starts)
            or len({row.get("pair_id") or row.get("start_id") for row in starts}) != len(starts)):
        raise ValueError("external Arena startset must contain one distinct start per color-swapped pair")
    reference = {"id": "torus9-frozen-startset-v1", "fingerprint": raw["fingerprint"],
                 "artifact": {"path": path.name, "sha256": file_sha256(path)}}
    workload = {"startset_path": str(path), "startset_fingerprint": raw["fingerprint"],
                **({"pair_indices": indices} if indices is not None else {})}
    return {"startset": reference}, workload


def _golden2_komi(value, referee):
    from ..state import validate_komi
    if referee != golden2.ID or type(value) not in (float, int):
        raise ValueError("komi requires a number and referee=golden-2")
    return validate_komi(value)


def _arena_runs(value, *, defaults, legacy_referee=False):
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("arenas must be a list")
    normalized = []
    names = set()
    allowed = {"id", "candidate", "reference", "games", "mcts_simulations", "master_seed",
               "tree_reuse", "referee", "komi", "utility", "search_backends", "frozen_startset", "external_player", "execution", "startset", "small_diagnostic", "board_size"}
    for index, raw_item in enumerate(value):
        item = _object(raw_item, allowed, f"arenas[{index}]")
        arena_id = _name(item.get("id"), f"arenas[{index}].id")
        if arena_id in names:
            raise ValueError(f"Duplicate Arena id: {arena_id}")
        names.add(arena_id)
        candidate = _selector(item.get("candidate"), f"arenas[{index}].candidate")
        external = item.get("external_player")
        backends = item.get("search_backends")
        if "search_backends" in item:
            from .. import gns
            backends = _object(backends, {"candidate", "reference"}, "search_backends")
            if (len(backends) != 2 or any(v not in (gns.BACKEND, gns.PYTHON) for v in backends.values())
                    or external is not None or item.get("referee") not in ("golden", "golden-2") or legacy_referee):
                raise ValueError("search_backends requires candidate and reference with explicit Golden referee")
        if "frozen_startset" in item:
            frozen = _object(item["frozen_startset"], {"pairs", "fingerprint"}, "frozen_startset")
            if (not backends or item.get("board_size", 9) != 9
                    or not re.fullmatch("sha256:[0-9a-f]{64}", str(frozen.get("fingerprint")))):
                raise ValueError("frozen_startset requires Torus9 backend comparison and fingerprint")
            _integer(frozen.get("pairs"), "frozen_startset.pairs")
        if external is not None:
            if "reference" in item or not isinstance(external, Mapping):
                raise ValueError("external_player requires an object and replaces reference")
            player = DaoqiOptions.from_dict(external)
        else:
            if ("execution" in item and not backends) or "startset" in item:
                raise ValueError("standalone Arena execution and startset overrides require external_player")
            reference = _selector(item.get("reference"), f"arenas[{index}].reference")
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
            item.get("master_seed", ARENA_RUN_MASTER_SEED),
            f"arenas[{index}].master_seed",
            minimum=0,
        )
        reuse = _tree_reuse(item.get("tree_reuse", defaults.get("tree_reuse", False)), f"arenas[{index}].tree_reuse")
        referee = item.get("referee", "daoqi" if external is not None else "golden")
        size = _board_size(item.get("board_size", defaults.get("board_size", 9)))
        if external is not None and ("board_size" in item or "board_size" in defaults):
            raise ValueError("External Daoqi uses external_player settings, not Arena board_size")
        if size != 9 and referee not in ("golden", "golden-2"):
            raise ValueError("Large-board Arena requires referee=golden or golden-2")
        if external is not None and referee != "daoqi":
            raise ValueError("External Daoqi comparisons require referee=daoqi")
        if "utility" in item and (item["utility"] != "wdl" or referee not in MODES):
            raise ValueError("utility=wdl requires a chinese, japanese or mixed Arena")
        if legacy_referee and referee in (*MODES, "golden-2"):
            raise ValueError("Rule-conditioned Arena requires a new job")
        if referee not in ("golden", "golden-2", "daoqi", *MODES):
            raise ValueError(f"arenas[{index}].referee must be golden, golden-2, daoqi, chinese, japanese or mixed")
        normalized.append(
            {
                "id": arena_id,
                **({"komi": _golden2_komi(item["komi"], referee)} if "komi" in item else {}),
                **({"board_size": size} if "board_size" in item or "board_size" in defaults else {}),
                "candidate": candidate,
                **({"frozen_startset": frozen} if "frozen_startset" in item else {}),
                **({"search_backends": backends, "execution": _external_execution(item.get("execution", {}))}
                   if backends else {}),
                **({"reference": reference} if external is None else {
                    "external_player": player.to_dict(),
                    "execution": _external_execution(item.get("execution", {})),
                    **({"startset": item["startset"]} if "startset" in item else {}),
                }),
                "games": games,
                "mcts_simulations": simulations,
                "master_seed": seed,
                **({"utility": item["utility"]} if "utility" in item else {}),
                **({"referee": referee} if (external is not None or "referee" in item) and (referee == "daoqi" or not legacy_referee) else {}),
                **({"small_diagnostic": True} if small else {}),
                **({"tree_reuse": reuse} if "tree_reuse" in item or "tree_reuse" in defaults else {}),
            }
        )
    return normalized


def parse_job(value, *, legacy_referee=False):
    raw = _object(
        value,
        {
            "schema", "run_id", "topology", "parent", "training", "arena",
            "execution", "ab_tests", "arenas", "self_play", "winner_selection", "offline_scratch", "replay_budget", "final_arena",
            "policy_target_mix",
            "learning_curve", "arena_series",
        },
        "job",
    )
    if raw.get("schema") != SCHEMA:
        raise ValueError(f"job.schema must be {SCHEMA}")
    _name(raw.get("run_id"), "run_id")
    if raw.get("topology", "torus9") != "torus9":
        raise ValueError(
            "The simple operator job currently supports Torus9 5CH; "
            "other topologies use the existing V2 run-spec"
        )

    if "arena_series" in raw:
        if set(raw) - {"schema", "run_id", "topology", "arena_series"}:
            raise ValueError("arena_series is an exclusive Arena-only job")
        series = _object(raw["arena_series"], {"leader", "challengers", "games", "mcts_simulations", "master_seed", "tree_reuse", "execution", "board_size"}, "arena_series")
        leader = _selector(series.get("leader"), "arena_series.leader")
        challengers = series.get("challengers")
        if not isinstance(challengers, list) or not challengers:
            raise ValueError("arena_series.challengers must be a nonempty list")
        challengers = [_selector(x, "arena_series.challengers") for x in challengers]
        if len(set([leader] + challengers)) != len(challengers) + 1:
            raise ValueError("arena_series checkpoints must be distinct")
        item = _arena_runs([{"id": "series", "candidate": challengers[0], "reference": leader,
                             **{k: series[k] for k in ("games", "mcts_simulations", "master_seed", "tree_reuse", "board_size") if k in series}}], defaults=_arena({}))[0]
        execution = _external_execution({"workers": 16, **_object(series.get("execution", {}),
            {"workers", "games_per_worker", "inference_batch_rows", "inference_batch_wait_ms"}, "arena_series.execution")})
        if execution["workers"] != 16:
            raise ValueError("arena_series requires 16 workers")
        return {"schema": SCHEMA, "run_id": raw["run_id"], "topology": "torus9", "arena_series": {
            **({"board_size": item["board_size"]} if "board_size" in item else {}),
            "leader": leader, "challengers": challengers, "games": item["games"],
            "mcts_simulations": item["mcts_simulations"], "master_seed": item["master_seed"],
            "tree_reuse": item.get("tree_reuse", False), "execution": execution}}

    if "offline_scratch" in raw:
        from .scratch_job import normalize
        return normalize(raw)
    if "learning_curve" in raw:
        from .learning_curve import parse_parameters
        forbidden = set(raw) & {"policy_target_mix", "replay_budget", "final_arena", "training", "arena", "execution", "ab_tests", "arenas", "self_play", "winner_selection"}
        if forbidden:
            raise ValueError("learning_curve is an exclusive diagnostic mode; remove " + ", ".join(sorted(forbidden)))
        return {"schema": SCHEMA, "run_id": raw["run_id"], "topology": "torus9",
                "parent": _selector(raw.get("parent"), "parent"),
                "learning_curve": parse_parameters(raw["learning_curve"])}

    self_play = None
    if 'self_play' in raw:
        self_play = _object(raw['self_play'], {'search_mode', 'pcr', 'master_seed', 'tree_reuse', 'search_backend', 'rules', 'board_mix', 'referee', 'komi'}, 'self_play')
        if 'search_backend' in self_play:
            from .. import gns
            if (self_play['search_backend'] not in (gns.PYTHON, gns.BACKEND)
                    or self_play.get('referee') != golden2.ID):
                raise ValueError('Explicit self_play.search_backend requires golden-2')
        if 'komi' in self_play:
            self_play['komi'] = _golden2_komi(self_play['komi'], self_play.get('referee'))
        if 'rules' in self_play and (legacy_referee or self_play['rules'] not in MODES):
            raise ValueError('self_play.rules requires chinese, japanese or mixed on the current Daoqi runtime')
        if 'tree_reuse' in self_play:
            _tree_reuse(self_play['tree_reuse'], 'self_play.tree_reuse')
        if 'master_seed' in self_play:
            _integer(self_play['master_seed'], 'self_play.master_seed', minimum=0)
        resolve_search_mode(self_play)
    arena = _arena(raw.get("arena", {}))
    arenas = _arena_runs(raw.get("arenas", []), defaults=arena, legacy_referee=legacy_referee)
    winner_selection = None
    if raw.get("winner_selection") is not None:
        selection = _object(raw["winner_selection"],
                            {"candidate", "reference", "games", "mcts_simulations", "master_seed", "tree_reuse", "board_size"},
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
    if "replay_sampling" in training:
        raise ValueError("replay_sampling must be an offline arm setting")
    if any(item.get("small_diagnostic") for item in arenas) and (
        training["iterations"] != 0 or raw.get("ab_tests") or winner_selection is not None
    ):
        raise ValueError("small_diagnostic requires an Arena-only job")
    if winner_selection is not None and training["iterations"] == 0:
        raise ValueError("winner_selection requires positive training iterations or null")

    execution = {
        **EXECUTION_DEFAULTS,
        **_object(raw.get("execution", {}), EXECUTION_DEFAULTS, "execution"),
    }
    if execution != EXECUTION_DEFAULTS:
        raise ValueError("Production Torus9 job requires device=cuda and workers=16")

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
            if "replay_sampling" in arm and offline is None:
                raise ValueError("replay_sampling is supported only for offline experiments")
        test_arena = _object(
            item.get("arena", {}),
            {"games", "mcts_simulations", "tree_reuse", "master_seed", "reference", "board_size"},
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
        if (legacy_referee or self_play["referee"] != "golden-2" or "rules" in self_play
                or not training_requested or normalized_tests or winner_selection or "replay_budget" in raw):
            raise ValueError("self_play.referee requires golden-2 and ordinary online training without rules or A/B")
    if self_play and "board_mix" in self_play:
        if (legacy_referee or not training_requested or normalized_tests or winner_selection
                or "replay_budget" in raw or "rules" in self_play):
            raise ValueError("board_mix requires ordinary online training without rules or A/B")
        BoardMix.parse(self_play["board_mix"], training["games_per_iteration"], training["updates_per_iteration"])
    if self_play and "rules" in self_play:
        if not training_requested or normalized_tests or winner_selection or "replay_budget" in raw:
            raise ValueError("self_play.rules requires ordinary online training with an explicit parent")
        if training["games_per_iteration"] < (4 if self_play["rules"] == "mixed" else 2):
            raise ValueError("Need fresh training and validation games for each rules profile")
    policy_mix = None
    if raw.get("policy_target_mix") is not None:
        from .policy_target_mixture import validate_operator_payload
        policy_mix = validate_operator_payload(raw["policy_target_mix"], training=training)
        if training_requested or normalized_tests or arenas or winner_selection is not None:
            raise ValueError("policy_target_mix is a standalone diagnostic job")
    needs_parent = training_requested or bool(normalized_tests) or policy_mix is not None
    if needs_parent and winner_selection is None:
        parent = _selector(parent, "parent")
    elif parent is not None:
        parent = _selector(parent, "parent")

    if any("external_player" in item for item in arenas) and (training_requested or normalized_tests or winner_selection):
        raise ValueError("External player requires an Arena-only operator job")
    if not training_requested and not normalized_tests and not arenas and policy_mix is None:
        raise ValueError(
            "Job has no work: specify training iterations, A/B tests, or arenas"
        )

    final_arena = None
    if 'final_arena' in raw:
        if not isinstance(training['iterations'], int) or training['iterations'] <= 0 or normalized_tests or winner_selection or raw.get('replay_budget'):
            raise ValueError('final_arena requires finite ordinary training without A/B, selection or replay_budget')
        item = _object(raw['final_arena'], {'reference', 'games', 'mcts_simulations', 'master_seed', 'tree_reuse', 'board_size'}, 'final_arena')
        final_arena = {k: v for k, v in _arena_runs([{'id': 'final', 'candidate': parent, **item}], defaults=arena)[0].items() if k not in ('id', 'candidate')}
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
        **({"winner_selection": {k: v for k, v in winner_selection.items() if k != "id"}}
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
        **({"policy_target_mix": policy_mix} if policy_mix is not None else {}),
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
            if model.architecture_id == MLV_ARCHITECTURE_ID:
                heads = model.forward_training(sample)
                expected.append((1, 2 * board.point_count + 1))
            else:
                heads = model.forward_auxiliary(sample)
            if [tuple(y.shape) for y in heads] != expected or not all(torch.isfinite(y).all() for y in heads):
                raise ValueError(f"Invalid board_mix model output for {board.name}")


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
            _check_board_models(learner, board_sizes, komi)
        # Offline replay is an experiment input, never an inherited training mode.
        for key in ("scratch_parent", "offline_ab_replay", "policy_surprise_spec", "policy_surprise_cache", "replay_budget"):
            config["extensions"].pop(key, None)
        config["replay"].pop("sampling", None)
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


def _effective(base, training, arena, self_play=None, offline=None, *, daoqi):
    cfg = copy.deepcopy(base)
    # A new job defaults to fixed even when its parent used PCR.
    cfg['self_play'].pop('pcr', None)
    cfg['self_play'].pop('search_mode', None)
    # Reuse always requires explicit opt-in for the new job.
    cfg['self_play'].pop('tree_reuse', None)
    cfg['self_play'].pop('search_backend', None)
    if self_play is not None:
        settings = copy.deepcopy(self_play)
        if 'master_seed' in settings:
            # The engine already owns this seed in the execution contract.
            # Keep the learner seed and inherited Adam state unchanged.
            cfg['execution']['selfplay_master_seed'] = settings.pop('master_seed')
        cfg['self_play'].update(settings)
    cfg["self_play"].update(
        games_per_iteration=training["games_per_iteration"],
        mcts_simulations=training["mcts_simulations"],
    )
    cfg["training"].update(
        learning_rate=training["learning_rate"],
        batch_size=training["batch_size"],
        optimizer_steps_per_iteration=training["updates_per_iteration"],
        gradient_clip=training["gradient_clip"],
    )
    cfg["replay"].pop("sampling", None)
    if "replay_sampling" in training:
        cfg["replay"]["sampling"] = training["replay_sampling"]
    cfg["replay"].update(generations=training["replay_generations"], cap=None)
    cfg["execution"].update(EXECUTION_DEFAULTS)
    cfg["arena"] = {
        "komi": 1.5,
        "games": arena["games"],
        "simulations": arena["mcts_simulations"],
        "every_generations": arena["every_iterations"],
        "reference_gap": arena["every_iterations"],
        "cpuct": 1.25,
        "fpu": 0.0,
        "watchdog": arena_move_limit(arena.get("board_size", 9)),
        **({"board_size": arena["board_size"]} if "board_size" in arena else {}),
        "diagnostic_only": True,
        "gating": False,
        **({"tree_reuse": arena["tree_reuse"]} if "tree_reuse" in arena else {}),
    }
    if "scratch_parent" in cfg["extensions"] and (offline is not None or training["games_per_iteration"] < 2):
        raise ValueError("Starting from scratch requires at least two fresh self-play games")
    if offline is not None:
        cfg["extensions"]["offline_ab_replay"] = offline
    mode = (self_play or {}).get("rules")
    board = replace(TORUS9, komi=cfg["self_play"].get("komi", TORUS9.komi))
    if board != TORUS9 and cfg["compatibility"].get("architecture_id") not in KOMI_ARCHITECTURE_IDS:
        raise ValueError("Configurable training komi requires V4 or V5")
    local_referee = golden2.referee_contract(board.komi) if (self_play or {}).get("referee") == golden2.ID else None
    old_komi = base["self_play"].get("komi", TORUS9.komi)
    komi_change = (local_referee is not None and board.komi != old_komi
                   and base["self_play"].get("referee") == golden2.referee_contract(old_komi))
    if local_referee:
        if offline is not None or not daoqi or mode or cfg["compatibility"].get("input_channels") != 5:
            raise ValueError("Golden-2 requires online 5CH training")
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
                             referee=local_referee)
        if "board_mix" in base["self_play"] and set(base["self_play"]["board_mix"]) != set(mix.games):
            raise ValueError("Changing the set of board_mix sizes requires a fresh scratch parent")
        if "board_mix" not in base["self_play"] and "scratch_parent" not in cfg["extensions"]:
            raise ValueError("Start board_mix from a trained offline scratch checkpoint or a V3/V4/V5 S0")
        if "board_mix" in base["self_play"] and base["replay"]["board_targets"] != mix.targets and not komi_change:
            raise ValueError("Changing board_mix referee requires a fresh scratch parent")
        cfg["replay"]["board_targets"] = mix.targets
    elif mode is not None:
        if (offline is not None or not daoqi or cfg["compatibility"].get("architecture_id")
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
    elif daoqi and offline is None:
        if base["self_play"].get("referee") == golden2.referee_contract(board.komi):
            raise ValueError("Continue Golden-2 with explicit self_play.referee")
        from tools.arena_profiles.daoqi_referee import referee_contract
        from ..torus9_adaptation import target_fingerprint
        referee = referee_contract(1.5)
        cfg["self_play"]["referee"] = referee
        if arena.get("board_size", 9) == 9:
            cfg["arena"]["referee"] = referee
        cfg["compatibility"]["target_fingerprint"] = target_fingerprint(referee)
        for field in ("initial_replay_buckets", "validation_buckets"):
            cfg["extensions"].pop(field, None)
    elif cfg["self_play"].get("referee") is not None:
        raise ValueError("Historical Golden replay experiments cannot take a Daoqi parent")
    result = EffectiveConfig.from_dict(cfg)
    validate_config(result)
    return result.to_dict()


def _offline_effective(base, training, arena, offline, self_play=None, training_seed=None, *, daoqi=False):
    cfg = _effective(base, training, arena, self_play, offline=offline, daoqi=daoqi)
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
        "strict_production": not arena.get("small_diagnostic", False),
        "monitoring_acceptance": False,
        "min_mean_inference_batch_rows": 0.0,
        "min_effective_cpu_cores": 0.0,
        "early_gate_enabled": False,
    }


def _arena_profile(arena, *, daoqi=False, rules=None):
    size = _board_size(arena.get("board_size", 9))
    if size != 9:
        if rules in MODES or rules == "daoqi":
            raise ValueError("Large-board Arena requires Golden")
        daoqi = False
    return (
        f"torus{size}|komi={profile_komi(arena.get('komi', 1.5))}|simulations={arena['mcts_simulations']}"
        f"|cpuct=1.25|fpu=0|watchdog={arena_move_limit(size)}"
        + ("" if rules in MODES else "|5ch")
        + ("|tree_reuse=true" if arena.get("tree_reuse", False) else "")
        + (f"|referee={rules}" if rules in (*MODES, "golden-2") else "|referee=daoqi" if daoqi else "")
    )


def _arena_step(job, item, candidate, reference, previous, *, daoqi, execution_commit):
    arena = {
        "board_size": item.get("board_size", 9),
        "komi": item.get("komi", 1.5),
        "games": item["games"],
        "mcts_simulations": item["mcts_simulations"],
        **({"small_diagnostic": True} if item.get("small_diagnostic") else {}),
        **({"tree_reuse": item["tree_reuse"]} if "tree_reuse" in item else {}),
    }
    for player in (candidate, reference):
        if (not isinstance(player, DaoqiPlayer)
                and player.effective_config.config.compatibility.get("architecture_id") == MLV_ARCHITECTURE_ID):
            multi_value.check_condition(arena["board_size"], arena["komi"], inference_only=True)
            if item.get("referee") in MODES:
                raise ValueError("V5 requires an area-scoring 5CH Arena")
    step_id = "arena-" + item["id"]
    use_daoqi = item.get("referee", "daoqi" if daoqi and arena["board_size"] == 9 else "golden") == "daoqi"
    profile = _arena_profile(arena, daoqi=use_daoqi, rules=item.get("referee"))
    if "search_backends" in item:
        profile += "|backends=" + ",".join(item["search_backends"][k] for k in ("candidate", "reference"))
    if item.get("utility") == "wdl":
        profile += "|utility=wdl"
    if isinstance(reference, DaoqiPlayer) and reference.topology == "torus16":
        from tools.arena_profiles.torus16 import TORUS16_SOURCES
        if (candidate.ref.sha256 not in TORUS16_SOURCES or item["mcts_simulations"] != 64
                or reference.options.visits != 64 or reference.options.precision != "fp32"
                or item.get("tree_reuse") or "startset" in item):
            raise ValueError("Torus16 requires M313 or S118000, 64/64 FP32, generated starts and no reuse")
        profile = "torus16"
    config = {
        "candidate_checkpoint": candidate.ref.to_dict(),
        **({"external_player": reference.to_dict()} if isinstance(reference, DaoqiPlayer)
           else {"reference_checkpoint": reference.ref.to_dict()}),
        "arena_config": _arena_execution(arena),
        "profile": profile,
        "master_seed": item["master_seed"],
        "candidate_label": candidate.ref.checkpoint_id,
        "reference_label": reference.name if isinstance(reference, DaoqiPlayer) else reference.ref.checkpoint_id,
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
    if isinstance(reference, DaoqiPlayer):
        startset, workload = _external_startset(item.get("startset"), seed=item["master_seed"], games=item["games"])
        config.update(startset)
        config["workload"].update(workload)
        config["arena_config"].update(item["execution"], strict_production=False)
    if "search_backends" in item:
        config["arena_config"].update(item["execution"])
        config["workload"]["search_backends"] = item["search_backends"]
        for role in ("candidate", "reference"):
            config[role + "_label"] += "-" + item["search_backends"][role]
        if "frozen_startset" in item:
            from tools.arena_profiles.torus9 import frozen_prefix
            if arena["board_size"] != 9:
                raise ValueError("Frozen backend comparison requires Torus9")
            frozen_prefix(item["frozen_startset"], item["master_seed"], item["games"] // 2, arena["komi"])
            config["workload"]["frozen_startset"] = item["frozen_startset"]
    if "search_backends" in item or arena["board_size"] != 9 or use_daoqi or item.get("referee") in (*MODES, "golden-2"):
        # The new Arena implementation can use older checkpoints without moving
        # either checkpoint owner's immutable execution pin.
        config["execution_code_commit"] = execution_commit or resolve_execution_commit(Path(__file__).resolve().parents[2], "HEAD")
    return {
        "step_id": step_id,
        "action": "arena",
        "dependencies": [previous] if previous else [],
        "config": config,
    }


def compile_job(value, *, runs_root=None, resolver=None, default_daoqi=True, execution_commit=None):
    """Read/verify input identities and return a deterministic standard workflow."""
    job = parse_job(value, legacy_referee=not default_daoqi)
    from .. import gns
    if ((job.get("self_play") or {}).get("search_backend") == gns.BACKEND
            or any(gns.BACKEND in item.get("search_backends", {}).values() for item in job.get("arenas", []))):
        from ..gns_build import load
        load()
    resolver = resolver or ArtifactResolver(runs_root)
    if "arena_series" in job:
        series = job["arena_series"]
        nodes = [resolve_checkpoint(selector, resolver=resolver) for selector in [series["leader"], *series["challengers"]]]
        for node in nodes:
            _require_five_channel_checkpoint(node, "Arena series checkpoint", board_size=series.get("board_size", 9))
        steps = []
        previous = None
        for index, candidate in enumerate(nodes[1:], start=1):
            item = {"id": str(index), "board_size": series.get("board_size", 9), "games": series["games"], "mcts_simulations": series["mcts_simulations"],
                    "master_seed": series["master_seed"], "tree_reuse": series["tree_reuse"], "referee": "golden"}
            step = _arena_step(job, item, candidate, nodes[0], previous, daoqi=False, execution_commit=execution_commit)
            step["config"]["arena_config"].update(series["execution"])
            step["config"]["execution_code_commit"] = execution_commit or resolve_execution_commit(Path(__file__).resolve().parents[2], "HEAD")
            reference = nodes[0].ref.to_dict() if previous is None else {"$ref": previous + ".outputs.selected"}
            step["config"]["reference_checkpoint"] = reference
            if previous is not None:
                step["config"]["reference_label"] = {"$ref": previous + ".outputs.selected.checkpoint_id"}
            steps.append(step)
            select_id = "winner-" + str(index)
            steps.append({"step_id": select_id, "action": "select", "dependencies": [step["step_id"]], "config": {
                "rule": "arena-series-winner", "arena_result": {"$ref": step["step_id"] + ".outputs"},
                "expected_games": series["games"], "candidates": {
                    "candidate": {"checkpoint": candidate.ref.to_dict(), "effective_config": {}},
                    "reference": {"checkpoint": reference, "effective_config": {}}}}})
            previous = select_id
        result = {"referee_default": "daoqi", "schema": "gocube-orchestrator-v2-run-spec-v1", "mode": "workflow",
                  "workflow": {"workflow_id": job["run_id"], "topology": "torus9", "steps": steps}}
        WorkflowSpec.from_dict(result["workflow"])
        return result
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
    if job.get("policy_target_mix") is not None:
        from .policy_target_mixture import resolve_source_window
        parent = resolve_parent(job["parent"], resolver=resolver)
        base = _base_config(parent)
        offline = [resolve_source_window(job["policy_target_mix"]["offline_replay"][0], resolver=resolver)]
        effective = _offline_effective(
            base, job["training"], job["arena"], offline, job.get("self_play")
        )
        from .policy_target_mixture import check_artifacts
        checked = check_artifacts(
            job["policy_target_mix"], offline=offline,
            parent_path=parent.path, training_seed=int(effective["execution"]["training_master_seed"]),
        )
        steps.append({
            "step_id": "policy-target-mixture",
            "action": "policy_target_mixture",
            "config": {
                "run_id": job["run_id"], "parent": parent.ref.to_dict(),
                "parent_path": str(parent.path), "offline_replay": offline,
                "effective_config": effective, "policy_target_mix": job["policy_target_mix"],
                "preflight": checked,
            },
        })
        result = {
            "schema": "gocube-orchestrator-v2-run-spec-v1", "mode": "workflow",
            "workflow": {"workflow_id": job["run_id"], "topology": "torus9", "steps": steps},
        }
        WorkflowSpec.from_dict(result["workflow"])
        return result
    # Historical replay-budget panels use Golden targets and Golden evaluation.
    if job.get("replay_budget"):
        default_daoqi = False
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
                           daoqi=default_daoqi, execution_commit=execution_commit)
        steps.append(step)
        choices = {}
        for role, node in candidates.items():
            effective = _effective(_base_config(node, historical_replay=not default_daoqi),
                                   job["training"], job["arena"], job.get("self_play"), daoqi=default_daoqi)
            choices[role] = {"checkpoint": node.ref.to_dict(), "effective_config": effective}
            ContinuousTrainingConfig(
                parent_checkpoint=node.ref.to_dict(), lineage_id=job["run_id"],
                effective_config=effective, generations=job["training"]["iterations"],
                arena_cadence=job["arena"]["every_iterations"],
                arena_config=_arena_execution(job["arena"]),
                arena_profile=_arena_profile(job["arena"], daoqi=default_daoqi),
            )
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
            if mixed_boards and job["parent"].endswith("/best-validation"):
                from .scratch_job import validation_winner
                parent = validation_winner(job["parent"].split("/")[0], resolver)
            else:
                parent = resolve_parent(job["parent"], resolver=resolver)
            need_history = not default_daoqi or any("offline_replay" in test for test in job["ab_tests"])
            if mixed_boards:
                base = _base_config(parent, historical_replay=False, board_sizes=job["self_play"]["board_mix"],
                                    komi=job["self_play"].get("komi"))
            else:
                base = _base_config(parent, historical_replay=need_history)
            if base["compatibility"].get("input_channels") not in (5, TORUS9_RULES.input_channels):
                raise ValueError("Simple jobs cannot launch retired 6-channel training")
            if training_requested:
                main_config = _effective(base, job["training"], arena, job.get("self_play"), daoqi=default_daoqi)
            parent_ref = parent.ref.to_dict()
            if job.get('replay_budget'):
                main_config['extensions']['replay_budget'] = job['replay_budget']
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
                "arena_profile": _arena_profile(dict(arena, komi=main_config.get("self_play", {}).get("komi", 1.5)),
                                                daoqi=default_daoqi and not mixed_boards,
                                                rules=job.get("self_play", {}).get("rules") or job.get("self_play", {}).get("referee")),
                "arena_master_seed": ARENA_RUN_MASTER_SEED,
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
                            daoqi=default_daoqi and offline is None,
                        ),
                    }
                    for arm in test.get("arms", {"A": {}, "B": {}})
                ],
                "arena": {
                    "config": _arena_execution(test_arena),
                    "profile": _arena_profile(test_arena, daoqi=default_daoqi and offline is None),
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

    if job.get('replay_budget'):
        for update in job['replay_budget']['snapshots']:
            item = {'id': 'u'+str(update), 'board_size': job['arena'].get('board_size', 9), 'games': job['arena']['games'],
                    'mcts_simulations': job['arena']['mcts_simulations'],
                    'tree_reuse': job['arena'].get('tree_reuse', False),
                    'master_seed': job['replay_budget']['arena_seed']}
            step = _arena_step(job, item, parent, parent, previous, daoqi=False, execution_commit=execution_commit)
            step['config']['candidate_checkpoint'] = {'$ref': 'training.outputs.snapshots.u'+str(update)}
            step['config']['candidate_label'] = 'updates-'+str(update)
            steps.append(step)
            previous = step['step_id']

    if job.get('final_arena'):
        item = {'id': 'final', **job['final_arena']}
        reference = (parent if item['reference'] == job['parent']
                     else resolve_checkpoint(item['reference'], resolver=resolver))
        if 'referee' in job.get('self_play', {}):
            item['referee'] = job['self_play']['referee']
            item['komi'] = main_config['self_play']['komi']
        if 'rules' in job.get('self_play', {}):
            item['referee'] = job['self_play']['rules']
        _require_five_channel_checkpoint(reference, 'Final Arena reference', rules=item.get('referee'), board_size=item.get('board_size', 9))
        step = _arena_step(job, item, parent, reference, previous, daoqi=default_daoqi and not mixed_boards, execution_commit=execution_commit)
        step['config']['candidate_checkpoint'] = {'$ref': 'training.outputs.checkpoint'}
        step['config']['candidate_label'] = 'training-final'
        steps.append(step)
        previous = step['step_id']

    # Arena-only (or post-training) comparisons are compiled into ordinary V2
    # workflow Arena actions. The operator plan stores immutable checkpoint
    # references with hashes; no checkpoint is copied into the evaluation.
    for item in job["arenas"]:
        candidate = resolve_checkpoint(item["candidate"], resolver=resolver)
        _require_five_channel_checkpoint(candidate, "Arena candidate", rules=item.get("referee"), board_size=item.get("board_size", 9))
        if "external_player" in item:
            reference = DaoqiPlayer.resolve(DaoqiOptions.from_dict(item["external_player"]))
        else:
            reference = resolve_checkpoint(item["reference"], resolver=resolver)
            _require_five_channel_checkpoint(reference, "Arena reference", rules=item.get("referee"), board_size=item.get("board_size", 9))
            if candidate.ref.topology != reference.ref.topology:
                raise ValueError("Arena candidate/reference topologies differ")
        step = _arena_step(job, item, candidate, reference, previous,
                           daoqi=default_daoqi, execution_commit=execution_commit)
        if not isinstance(reference, DaoqiPlayer) and (
                reference.effective_config.config.extensions.get("training_driver") == "offline_scratch"
                or reference.effective_config.config.compatibility.get("architecture_id") in SCRATCH_ARCHITECTURE_IDS):
            # A historical candidate's runtime predates scratch metadata.
            step["config"]["execution_code_commit"] = execution_commit or resolve_execution_commit(Path(__file__).resolve().parents[2], "HEAD")
        steps.append(step)
        previous = step["step_id"]

    result = {
        **({"referee_default": "daoqi"} if default_daoqi else {}),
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
