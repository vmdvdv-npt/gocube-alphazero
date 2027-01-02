"""Strict offline-from-scratch operator contract and metadata-only replay plan."""
from __future__ import annotations

import json
import math

from tools.arena_profiles.torus9 import PRODUCTION_MIN_GAMES

from ..artifact_graph import CheckpointNode, EffectiveConfig
from ..multi_value import check_condition
from ..provenance import file_sha256
from ..state import rules_fingerprint_for
from ..topology import TORUS_9X9
from ..torus9_rules import MODES
from ..torus9_adaptation import FINGERPRINT
from ..torus9_m137_5ch import (MLV_ARCHITECTURE_ID, MLV_ARCHITECTURE_IDS, RESTNET_ARCHITECTURE_ID, KATAGO_NBT_ARCHITECTURE_ID,
                               SCRATCH_ARCHITECTURE_ID, SCRATCH_ARCHITECTURE_IDS)
from ..torus9_five_channel_training import SCHEMA as ORDINARY
from .operator_job import (ARENA_DEFAULTS, _arena_runs, _integer, _name, _object,
                           _require_five_channel_checkpoint, _selector, resolve_checkpoint)


RULES = rules_fingerprint_for(TORUS_9X9, 1.5)


def check_contract(record):
    # Legacy ordinary learner shards attest Golden graph-area via the driver
    # and target contract. Explicit metadata must agree at every level.
    expected = {"komi": 1.5, "referee": "golden", "rules_fingerprint": RULES,
                "topology": "torus9", "topology_fingerprint": TORUS_9X9.fingerprint,
                "target_fingerprint": FINGERPRINT, "input_channels": 5}
    if any(record.get(k, v) != v for k, v in expected.items()):
        raise ValueError("incompatible Torus9 replay contract")
    for key in ("rules", "scoring", "scoring_contract"):
        if key in record and record[key] not in ("golden", "graph-area"):
            raise ValueError(f"incompatible {key}")


def number(value, label, *, zero=False):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value < 0 or (not zero and not value)):
        raise ValueError(f"invalid {label}")
    return float(value)


def schedule(raw):
    cfg = _object(raw, {"rates", "warmup", "stage_steps", "cosine_end", "patience", "min_steps",
                        "min_delta", "stop_on_plateau", "linear_knots"}, "schedule")
    if "linear_knots" in cfg:
        if set(cfg) != {"linear_knots"}:
            raise ValueError("linear_knots cannot be combined with legacy schedule settings")
        raw_knots = cfg["linear_knots"]
        if not isinstance(raw_knots, list) or len(raw_knots) < 2:
            raise ValueError("linear_knots requires at least two knots")
        knots = []
        for item in raw_knots:
            knot = _object(item, {"step", "lr"}, "linear knot")
            step = _integer(knot.get("step"), "linear knot step", 0)
            lr = number(knot.get("lr"), "linear knot lr")
            if (not knots and step != 0) or (knots and step <= knots[-1]["step"]):
                raise ValueError("linear knots must start at step 0 and increase strictly")
            knots.append({"step": step, "lr": lr})
        return {"linear_knots": knots}
    rates = cfg.get("rates")
    if not isinstance(rates, list) or not rates:
        raise ValueError("schedule.rates must be a nonempty list")
    rates = [number(rate, "learning rate") for rate in rates]
    if any(a <= b for a, b in zip(rates, rates[1:])):
        raise ValueError("learning rates must decrease")
    warmup = _integer(cfg.get("warmup", 0), "warmup", 0)
    minimum = _integer(cfg.get("min_steps", 1), "min_steps")
    if "cosine_end" in cfg:
        end = number(cfg["cosine_end"], "cosine_end")
        if (len(rates) != 1 or end >= rates[0] or warmup or "stage_steps" in cfg
                or cfg.get("stop_on_plateau")):
            raise ValueError("cosine_end requires one higher starting rate without warmup or transitions")
    if "stage_steps" in cfg:
        steps = cfg["stage_steps"]
        if not isinstance(steps, list) or len(steps) != len(rates) - 1:
            raise ValueError("provide one duration per transition")
        for step in steps:
            _integer(step, "stage_steps", minimum)
    stop = cfg.get("stop_on_plateau", False)
    if type(stop) is not bool:
        raise ValueError("stop_on_plateau must be boolean")
    if stop or (len(rates) > 1 and "stage_steps" not in cfg):
        _integer(cfg.get("patience"), "patience")
    return {**cfg, "rates": rates, "warmup": warmup, "min_steps": minimum,
            "patience": _integer(cfg.get("patience", 1), "patience"),
            "min_delta": number(cfg.get("min_delta", 0), "min_delta", zero=True),
            "stop_on_plateau": stop}


def normalize(raw):
    _object(raw, {"schema", "run_id", "topology", "offline_scratch", "replay_sources"}, "scratch job")
    cfg = _object(raw["offline_scratch"], {
        "continue_sha256", "continue_from", "architecture_id", "blocks", "hidden", "initialization_seed", "initial_checkpoint", "training_seed",
        "dataset", "split", "batch_size", "adam", "preserve_adam", "schedule", "sampling", "gradient_clip",
        "max_steps", "max_passes", "validate_every", "save_every", "arena", "parameter_mode",
        "gpu_temperature_limit_c", "exclude_empty_board_pass_pass", "required_new_simulations",
        "minimum_total_visits_by_board",
    }, "offline_scratch")
    if cfg.get("architecture_id", SCRATCH_ARCHITECTURE_ID) not in SCRATCH_ARCHITECTURE_IDS:
        raise ValueError("Unsupported offline_scratch.architecture_id")
    for key in ("blocks", "hidden", "batch_size", "validate_every", "save_every"):
        _integer(cfg.get(key), key)
    for key in ("initialization_seed", "training_seed"):
        if _integer(cfg.get(key), key, 0) >= 2**63:
            raise ValueError("seed exceeds signed 64-bit range")
    if cfg.get("architecture_id") == RESTNET_ARCHITECTURE_ID and (
            (cfg["blocks"], cfg["hidden"]) != (6, 256) or "replay_sources" not in raw
            or "parameter_mode" in cfg or cfg.get("sampling", "uniform") != "uniform"
            or "initial_checkpoint" in cfg or "continue_from" in cfg or "continue_sha256" in cfg):
        raise ValueError("ResTNet RRTRRT requires 6 blocks, width 256, uniform offline replay_sources and fresh initialization")
    if cfg.get("architecture_id") == KATAGO_NBT_ARCHITECTURE_ID and (
            (cfg["blocks"], cfg["hidden"]) != (5, 192) or "replay_sources" not in raw):
        raise ValueError("KataGo NBT5 requires 5 blocks, width 192 and offline replay_sources")
    if "parameter_mode" in cfg and (
            cfg["parameter_mode"] not in ("komi_only", "full_finetune")
            or "initial_checkpoint" not in cfg or "replay_sources" not in raw
            or cfg.get("architecture_id") not in MLV_ARCHITECTURE_IDS
            or (cfg["parameter_mode"] == "komi_only" and cfg.get("architecture_id") != MLV_ARCHITECTURE_ID)):
        raise ValueError("offline parameter_mode requires full_finetune with MLV or komi_only with V5, initial_checkpoint and replay_sources")
    if "preserve_adam" in cfg and (
            type(cfg["preserve_adam"]) is not bool
            or cfg.get("parameter_mode") != "full_finetune"
            or "initial_checkpoint" not in cfg):
        raise ValueError("preserve_adam requires boolean opt-in with full_finetune and initial_checkpoint")
    if "initial_checkpoint" in cfg:
        _selector(cfg["initial_checkpoint"], "initial_checkpoint")
    if "exclude_empty_board_pass_pass" in cfg and (
            type(cfg["exclude_empty_board_pass_pass"]) is not bool or "replay_sources" not in raw):
        raise ValueError("exclude_empty_board_pass_pass requires a boolean and offline replay_sources")
    if "required_new_simulations" in cfg:
        _integer(cfg["required_new_simulations"], "required_new_simulations")
        if ("replay_sources" not in raw or cfg.get("sampling", "uniform") != "uniform"
                or cfg.get("parameter_mode") != "full_finetune"):
            raise ValueError("required_new_simulations requires uniform offline full_finetune replay_sources")
    if "minimum_total_visits_by_board" in cfg:
        limits = cfg["minimum_total_visits_by_board"]
        if (not isinstance(limits, dict) or not limits
                or any(key not in ("9", "13", "16", "19") for key in limits)
                or "required_new_simulations" in cfg
                or "replay_sources" not in raw
                or cfg.get("sampling", "uniform") != "uniform"
                or cfg.get("parameter_mode") != "full_finetune"):
            raise ValueError("minimum_total_visits_by_board requires uniform offline full_finetune replay_sources without required_new_simulations")
        for size, threshold in limits.items():
            _integer(threshold, f"minimum_total_visits_by_board.{size}")
        boards = {str(source["board_size"]) for source in raw["replay_sources"]["datasets"]}
        if not set(limits) <= boards:
            raise ValueError("minimum_total_visits_by_board references absent board")
    if cfg.setdefault("sampling", "uniform") not in ("uniform", "balanced_komi"):
        raise ValueError("scratch sampling requires uniform or balanced_komi")
    if cfg["sampling"] == "balanced_komi" and cfg.get("parameter_mode") not in ("komi_only", "full_finetune"):
        raise ValueError("balanced_komi requires offline V5 komi_only or full_finetune")
    if not ({"max_steps", "max_passes"} & cfg.keys()):
        raise ValueError("specify max_steps or max_passes")
    if "max_steps" in cfg:
        _integer(cfg["max_steps"], "max_steps")
    if "max_passes" in cfg:
        number(cfg["max_passes"], "max_passes")
    cfg["gradient_clip"] = number(cfg.get("gradient_clip"), "gradient_clip")
    adam = _object(cfg.get("adam", {}), {"beta1", "beta2", "eps", "weight_decay"}, "adam")
    for key, default in (("beta1", .9), ("beta2", .999), ("eps", 1e-8), ("weight_decay", 0)):
        adam[key] = number(adam.get(key, default), key, zero=key != "eps")
        if key.startswith("beta") and adam[key] >= 1:
            raise ValueError("Adam betas must be below one")
    cfg["adam"] = adam
    cfg["schedule"] = schedule(cfg.get("schedule"))
    if "linear_knots" in cfg["schedule"] and (
            cfg.get("max_steps") != cfg["schedule"]["linear_knots"][-1]["step"]
            or "max_passes" in cfg or ("continue_sha256" in cfg and "continue_from" not in cfg)):
        raise ValueError("linear_knots requires an exact max_steps budget ending at the last knot")
    if "gpu_temperature_limit_c" in cfg:
        limit = _integer(cfg["gpu_temperature_limit_c"], "gpu_temperature_limit_c", 50)
        if limit > 86 or cfg.get("parameter_mode") != "full_finetune" or "arena" in cfg:
            raise ValueError("gpu_temperature_limit_c must be at most 86 and requires full_finetune without embedded Arena")
    if "cosine_end" in cfg["schedule"] and ("continue_sha256" in cfg or cfg.get("max_steps", 2) < 2):
        raise ValueError("cosine_end requires at least two updates without continuation")
    split = _object(cfg.get("split"), {"seed", "train", "validation", "test"}, "split")
    _integer(split.get("seed"), "split.seed", 0)
    fractions = [number(split.get(k), k) for k in ("train", "validation", "test")]
    if not math.isclose(sum(fractions), 1., rel_tol=0, abs_tol=1e-10):
        raise ValueError("split fractions must sum to 1")
    if "replay_sources" in raw:
        from .replay_sources import normalize as normalize_sources
        if cfg.get("architecture_id") not in MLV_ARCHITECTURE_IDS or "dataset" in cfg:
            raise ValueError("Offline replay_sources replaces dataset and requires an MLV model")
        raw = dict(raw, replay_sources=normalize_sources(raw["replay_sources"], cfg.get("max_steps"), offline=True))
        if cfg["sampling"] == "balanced_komi":
            weights = {}
            for src in raw["replay_sources"]["datasets"]:
                if src["board_size"] != 9 or src["target"] != "golden-2":
                    raise ValueError("balanced_komi requires Torus9 Golden-2 sources")
                k = src["komi"]
                weights[k] = weights.get(k, 0) + src["weight"]
            if not 2 <= len(weights) <= cfg["batch_size"] or len(set(weights.values())) != 1:
                raise ValueError("balanced_komi requires equal total weights and one row per komi")
    else:
        data = _object(cfg.get("dataset"), {"first", "last", "sources"}, "dataset")
        first = _integer(data.get("first"), "first")
        last = _integer(data.get("last"), "last", first)
        if not isinstance(data.get("sources"), list) or not data["sources"]:
            raise ValueError("supply registered source ranges")
        for item in data["sources"]:
            source = _object(item, {"lineage", "first", "last"}, "source")
            _name(source.get("lineage"), "source lineage")
            start = _integer(source.get("first"), "source first", first)
            if _integer(source.get("last"), "source last", start) > last:
                raise ValueError("source outside requested range")
    if "arena" in cfg:
        allowed = {"reference", "games", "mcts_simulations", "master_seed",
                   "referee", "tree_reuse", "every_steps", "board_size"}
        if cfg.get("architecture_id") in MLV_ARCHITECTURE_IDS:
            allowed.add("komi")
        item = _object(cfg["arena"], allowed, "arena")
        every = item.pop("every_steps", None)
        arena, = _arena_runs([dict(item, id="final", candidate="scratch/best")], defaults=ARENA_DEFAULTS)
        del arena["candidate"], arena["id"]
        if cfg.get("architecture_id") in MLV_ARCHITECTURE_IDS:
            check_condition(arena.get("board_size", 9), arena.get("komi", 1.5), inference_only=True)
            if arena["referee"] in MODES:
                raise ValueError("MLV requires an area-scoring 5CH Arena")
        if arena["games"] < PRODUCTION_MIN_GAMES:
            raise ValueError(f"scratch production Arena requires >= {PRODUCTION_MIN_GAMES} games")
        if every is not None:
            arena["every_steps"] = _integer(every, "arena.every_steps")
        cfg["arena"] = arena
    if "continue_from" in cfg:
        _selector(cfg["continue_from"], "continue_from")
        if ("continue_sha256" not in cfg or cfg.get("parameter_mode") != "full_finetune"
                or "arena" in cfg or "linear_knots" not in cfg["schedule"]
                or raw["run_id"] != cfg["continue_from"].split("/")[0] + "-continue"
                or cfg["max_steps"] < 2
                or cfg["schedule"]["linear_knots"][1]["step"] < 2):
            raise ValueError("V5 continuation requires full_finetune, pinned winner, linear tail and no Arena")
    elif "continue_sha256" in cfg:
        if ("arena" not in cfg or "initial_checkpoint" in cfg or cfg["schedule"]["warmup"]
                or raw["run_id"] != cfg["arena"]["reference"].split("/")[0] + "-continue"):
            raise ValueError("continuation requires lineage-continue, Arena reference and no initialization or warmup")
    return {**raw, "topology": "torus9", "offline_scratch": cfg}


def owned(root, relative):
    path = (root / relative).resolve()
    path.relative_to(root.resolve())
    return path


def verified(root, ref):
    path = owned(root, ref.path)
    if file_sha256(path) != ref.sha256:
        raise ValueError(f"source metadata SHA mismatch: {ref.path}")
    return json.loads(path.read_text())


def validation_winner(lineage, resolver):
    """Pin the original completed scratch run's winner, even after a continuation."""
    base = resolver.runs_root / "torus9"
    roots = [base / state / lineage for state in ("active", "archive")
             if (base / state / lineage).is_dir()]
    if len(roots) != 1:
        raise ValueError(f"best-validation requires one completed offline_scratch lineage: {lineage}")
    root, = roots
    try:
        manifest = json.loads(owned(root, "manifest.json").read_text())
        report = json.loads(owned(root, "report.json").read_text())
        state_file = "runtime/original-state.json" if manifest.get("continuation") else "runtime/state.json"
        state = json.loads(owned(root, state_file).read_text())
        winner = report["best_checkpoint"]
        row = min(report["validation"], key=lambda item: number(item["total"], "validation loss", zero=True))
        step = _integer(row["step"], "validation step")
        if (manifest["mode"] != "offline_scratch" or report["state"] != "COMPLETED"
                or state["state"] != "COMPLETED" or state["checkpoint"] != winner
                or report["checkpoint"] != winner or winner["lineage_id"] != lineage
                or winner["topology"] != "torus9" or winner["checkpoint_id"] != f"S{step}"
                or report["best"] != {"step": step, "loss": row["total"]}):
            raise ValueError("inconsistent scratch winner")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"best-validation requires a consistent completed offline_scratch report: {lineage}") from exc
    node = resolver.checkpoint(winner)
    if node.effective_config.config.extensions.get("training_driver") != "offline_scratch":
        raise ValueError("best-validation requires a registered offline_scratch checkpoint")
    return node


def source_record(resolver, lineage, generation):
    base = resolver.runs_root / "torus9"
    roots = [base / state / lineage for state in ("active", "archive")
             if (base / state / lineage).is_dir()]
    label = f"M{generation}"
    if len(roots) != 1:
        raise ValueError(f"missing or ambiguous source {lineage}/{label}")
    root, = roots
    path = owned(root, f"metadata/checkpoints/{label}.json")
    if not path.is_file():
        raise ValueError(f"missing requested source {lineage}/{label}")
    node = CheckpointNode.from_dict(json.loads(path.read_text()))
    ref = node.checkpoint
    manifest = json.loads((root / "manifest.json").read_text())
    if (ref.lineage_id != lineage or ref.checkpoint_id != label or ref.topology != "torus9"
            or ref.generation != generation or not node.parent or not node.fresh_replay
            or manifest["status"] not in ("ACTIVE", "ARCHIVED")
            or manifest["lineage_id"] != lineage or manifest["topology"] != "torus9"
            or manifest["checkpoint_hashes"].get(ref.path) != ref.sha256):
        raise ValueError(f"unregistered source {lineage}/{label}")
    effective = EffectiveConfig.from_dict(verified(root, node.effective_config.artifact))
    compat = effective.to_dict()["compatibility"]
    if (effective.fingerprint != node.effective_config.fingerprint or effective.topology != "torus9"
            or effective.extensions.get("training_driver") != ORDINARY
            or effective.extensions.get("offline_ab_replay")
            or effective.self_play.get("komi") != 1.5 or compat.get("input_channels") != 5
            or compat.get("observation_shape") != [5, 81] or compat.get("target_fingerprint") != FINGERPRINT):
        raise ValueError(f"incompatible self-play contract or offline alias at {lineage}/{label}")
    for contract in (compat, effective.self_play, effective.extensions, effective.replay):
        check_contract(contract)
    provenance = verified(root, node.provenance)
    identities = provenance["artifact_identities"]
    bucket = verified(root, node.fresh_replay)
    if (bucket["generation"] != generation or not bucket["shards"]
            or provenance["checkpoint"] != ref.to_dict() or provenance["immediate_parent"] != node.parent.to_dict()
            or identities["fresh_replay"]["sha256"] != node.fresh_replay.sha256):
        raise ValueError(f"invalid replay provenance at {label}")
    check_contract(bucket)
    checkpoint = owned(root, ref.path)
    if (not checkpoint.is_file() or identities["checkpoint"]["sha256"] != ref.sha256
            or identities["checkpoint"]["size_bytes"] != checkpoint.stat().st_size):
        raise ValueError(f"source checkpoint size or identity mismatch at {label}")
    shards = []
    for index, shard in enumerate(bucket["shards"]):
        identity = identities[f"replay_shard_{index}"]
        path = owned(root, identity["path"])
        if (identity["sha256"] != shard["sha"] or path.stat().st_size != identity["size_bytes"]
                or not path.is_file()):
            raise ValueError(f"invalid registered replay shard at {label}")
        shards.append(identity)
    return {"checkpoint": ref.to_dict(), "actor": node.parent.to_dict(),
            "provenance": node.provenance.to_dict(), "fresh": node.fresh_replay.to_dict(),
            "shards": shards}


def compile_scratch(job, resolver):
    cfg = job["offline_scratch"]
    if "replay_sources" in job:
        from .replay_sources import references
        sources = job["replay_sources"]["datasets"]
        for source in sources:
            list(references(resolver.runs_root, source))
        plan = {"lineage_id": job["run_id"], "offline_scratch": cfg, "missing_generations": [],
                "sources": sources, "replay_sources": job["replay_sources"]}
    else:
        data = cfg["dataset"]
        selected = sorted({(g, row["lineage"]) for row in data["sources"]
                           for g in range(row["first"], row["last"] + 1)})
        missing = sorted(set(range(data["first"], data["last"] + 1)) - {g for g, _ in selected})
        plan = {"lineage_id": job["run_id"], "offline_scratch": cfg, "missing_generations": missing,
                "sources": [source_record(resolver, owner, g) for g, owner in selected]}
    if "initial_checkpoint" in cfg:
        node = resolve_checkpoint(cfg["initial_checkpoint"], resolver=resolver)
        adapting = cfg.get("parameter_mode") in ("komi_only", "full_finetune")
        if adapting:
            if node.effective_config.config.extensions.get("training_driver") != "offline_scratch":
                raise ValueError("offline parameter_mode requires trained offline V5 weights")
        elif node.generation != 0 or not node.node.genesis or node.checkpoint_id != "S0":
            raise ValueError("only a registered scratch initialization S0 may be reused")
        meta = json.loads(node.path.with_suffix(".metadata.json").read_text())
        if (meta["architecture_id"] != cfg.get("architecture_id", SCRATCH_ARCHITECTURE_ID)
                or (meta["optimizer_step"] <= 0 if adapting else meta["optimizer_step"] != 0)
                or node.checkpoint_id != f"S{meta['optimizer_step']}"
                or meta["artifact_sha256"] != node.ref.sha256):
            raise ValueError("invalid scratch initialization metadata")
        for key in ("hidden", "blocks"):
            if meta["architecture_config"][key] != cfg[key]:
                raise ValueError("initial architecture mismatch")
        if meta["initialization_seed"] != cfg["initialization_seed"]:
            raise ValueError("initialization seed mismatch")
        plan["initial"] = node.ref.to_dict()
        if cfg.get("preserve_adam"):
            # Validate the registered, SHA-pinned parent with the exact runtime
            # constructor on CPU. Pin the clock origin in the compiled plan, so
            # a child checkpoint cannot invent optimizer history on resume.
            from .scratch_training import ScratchTrainer
            trainer = ScratchTrainer(cfg, "cpu", initial=node.path)
            if (meta != {**trainer.initial_metadata, "artifact_sha256": node.ref.sha256}
                    or meta.get("identity") != node.effective_config.config.to_dict()["replay"]):
                raise ValueError("Pinned Adam source metadata differs from registered checkpoint")
            plan["adam_clock_origin"] = dict(trainer.clock_origin)

    if "arena" in cfg:
        node = resolve_checkpoint(cfg["arena"]["reference"], resolver=resolver)
        _require_five_channel_checkpoint(node, "Arena reference", board_size=cfg["arena"].get("board_size", 9))
        plan["reference"] = node.ref.to_dict()
    if "continue_from" in cfg:
        # The operator specifies a new relative LR tail. Keep the original
        # parent, data and split; restore the winner including optimizer/RNG.
        node = resolve_checkpoint(cfg["continue_from"], resolver=resolver)
        winner = validation_winner(node.ref.lineage_id, resolver)
        root = node.owner_root
        report = json.loads((root / "report.json").read_text())
        manifest = json.loads((root / "manifest.json").read_text())
        old = node.effective_config.config.to_dict()["training"]
        meta = json.loads(node.path.with_suffix(".metadata.json").read_text())
        ignored = {"schedule", "max_steps", "continue_sha256", "continue_from"}
        unchanged = lambda settings: {k: v for k, v in settings.items() if k not in ignored}
        if (winner.ref != node.ref or cfg["continue_sha256"] != node.ref.sha256
                or manifest["status"] != "ACTIVE" or manifest["sources"] != plan["sources"]
                or unchanged(cfg) != unchanged(old) or "linear_knots" not in old["schedule"]
                or meta["identity"] != node.effective_config.config.to_dict()["replay"]
                or meta["optimizer_step"] != report["best"]["step"]):
            raise ValueError("V5 continuation requires the pinned completed winner and unchanged training/data contract")
        offset = meta["optimizer_step"]
        rate = meta["learning_rate"]
        knots = cfg["schedule"]["linear_knots"]
        if knots[0]["lr"] > rate or any(a["lr"] < b["lr"] for a, b in zip(knots, knots[1:])):
            raise ValueError("V5 continuation must not increase the winning checkpoint LR")
        # Absolute coordinates are required for checkpoint LR verification.
        # Keep the exact original prefix and the restored checkpoint's LR.
        prefix = [dict(k) for k in old["schedule"]["linear_knots"] if k["step"] < offset]
        prefix.append({"step": offset, "lr": rate})
        tail = [{"step": offset + max(1, k["step"]), "lr": k["lr"]} for k in knots]
        cfg = dict(cfg, schedule={"linear_knots": prefix + tail})
        plan.update(lineage_id=root.name, offline_scratch=cfg, reference=node.ref.to_dict(),
                    continuation={"job": job["run_id"], "best": report["best"],
                                  "identity": meta["identity"], "previous_step": report["step"]})
    elif "continue_sha256" in cfg:
        root = node.owner_root
        report = json.loads((root / "report.json").read_text())
        manifest = json.loads((root / "manifest.json").read_text())
        state = json.loads((root / "runtime/state.json").read_text())
        previous = node.effective_config.config.to_dict()
        old = previous["training"]
        meta = json.loads(node.path.with_suffix(".metadata.json").read_text())
        if (manifest["status"] != "ACTIVE" or manifest["mode"] != "offline_scratch"
                or previous["extensions"]["training_driver"] != "offline_scratch"
                or report["state"] != "COMPLETED" or report["best_checkpoint"] != plan["reference"]
                or cfg["continue_sha256"] != node.ref.sha256 or manifest["sources"] != plan["sources"]
                or meta["identity"] != previous["replay"] or report["best"]["step"] != meta["optimizer_step"]
                or meta["learning_rate"] != cfg["schedule"]["rates"][0]
                or (not manifest.get("continuation") and state["state"] != "COMPLETED")):
            raise ValueError("continuation requires the pinned completed scratch winner")
        rates = old["schedule"]["rates"]
        schedule_tail = dict(old["schedule"], warmup=0, rates=rates[rates.index(meta["learning_rate"]):])
        expected = dict(old, schedule=schedule_tail, continue_sha256=node.ref.sha256,
                        arena=dict(old["arena"], reference=cfg["arena"]["reference"]))
        if cfg != expected or "stage_steps" in schedule_tail or "every_steps" in cfg["arena"]:
            raise ValueError("continuation must preserve the original adaptive training and Arena settings")
        plan.update(lineage_id=root.name, continuation={"job": job["run_id"], "best": report["best"],
                    "identity": meta["identity"], "previous_step": report["step"]})
    return plan
