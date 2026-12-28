"""Fixed-window mode of the ordinary Torus9 learner, executed only in a V2 worker."""
from __future__ import annotations

import logging
import math
import os
import random
import time

import torch

from ..artifact_graph import ArtifactRef, CheckpointNode, CheckpointRef, EffectiveConfig, EffectiveConfigRef
from ..neural import model_hash
from ..notifications import operator_event
from ..ordinary_adam import OrdinaryAdam
from ..process_supervision import atomic_write_json, read_json
from ..provenance import file_sha256, sha256_fingerprint
from ..torus9_adaptation import save_torch
from ..torus9_five_channel_training import OrdinaryTrainer, brier_by_condition
from ..model_factory import bind_checkpoint_search, model_metadata, new_model, restore_model
from ..board_spec import TORUS9
from .execution_permit import require_engine_execution
from .pause import sync_directory
from .scratch_data import immutable_json, prepare
from .scratch_metrics import record_step, validation_row, write_curves


def notify(sink, root, kind, key, **payload):
    if (root / "runtime/original-state.json").exists():
        key = "continue:" + key
    try:
        sink.publish(operator_event(kind, topology="torus9", owner_type="lineage",
                                    owner_id=root.name, action_id=f"{root.name}:{key}",
                                    payload=payload, correlation_id=root.name))
    except Exception:
        logging.exception("Could not publish scratch training event")


def validate_named_adam(raw, model, optimizer):
    """Validate a scratch checkpoint's Adam groups, moments and absolute clocks.

    Source checkpoints before this feature have zero origins, except that the
    explicitly frozen parameters of legacy komi-only fine-tuning never stepped.
    A transferred stage instead records the parent clocks as its origins.
    """
    from ..torus9_five_channel_training import trainable
    from ..torus9_m137_5ch import MLV_ARCHITECTURE_ID
    meta = raw["metadata"]
    update, lr = meta.get("optimizer_step"), meta.get("learning_rate")
    if (type(update) is not int or update < 0 or type(lr) not in (int, float)
            or not math.isfinite(lr) or lr <= 0):
        raise ValueError("Invalid source Adam step or learning rate")
    parameters = dict(model.named_parameters())
    names = list(parameters)
    mode = meta.get("offline_parameter_mode", "full")
    explicit = "adam_clock_origin" in meta
    origins = meta.get("adam_clock_origin", dict.fromkeys(names, 0))
    if (mode not in ("full", "komi_only")
            or (mode == "komi_only" and (explicit or model.architecture_id != MLV_ARCHITECTURE_ID))
            or not isinstance(origins, dict) or set(origins) != set(names)
            or any(type(v) is not int or v < 0 for v in origins.values())):
        raise ValueError("Invalid source Adam clock origins or parameter mode")
    if explicit and not any(origins.values()):
        raise ValueError("Inherited Adam origin is empty")
    expected = {n: origins[n] + (update if trainable(n, mode) else 0) for n in names}
    saved = raw.get("optimizer_state_dict")
    if not isinstance(saved, dict) or set(saved) != {"param_groups", "state"}:
        raise ValueError("Invalid source Adam state dictionary")
    groups, states = saved["param_groups"], saved["state"]
    current = optimizer.state_dict()["param_groups"]
    if (not isinstance(groups, list) or not isinstance(states, dict)
            or len(groups) != len(names) or set(states) != set(range(len(names)))):
        raise ValueError("Named Adam group order mismatch")
    for i, (name, group, wanted) in enumerate(zip(names, groups, current)):
        if (not isinstance(group, dict) or group.get("name") != name
                or group.get("params") != [i] or group.get("lr") != lr
                or {k: v for k, v in group.items() if k != "lr"} !=
                   {k: v for k, v in wanted.items() if k != "lr"}):
            raise ValueError("Adam group order or hyperparameters differ from source: " + name)
        state = states[i]
        if not isinstance(state, dict) or set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("Invalid source Adam state: " + name)
        clock = state["step"]
        if (not isinstance(clock, torch.Tensor) or clock.ndim != 0
                or clock.device.type != "cpu" or not clock.is_floating_point()
                or float(clock) != expected[name]):
            raise ValueError("Adam clock mismatch: " + name)
        for key in ("exp_avg", "exp_avg_sq"):
            value = state[key]
            if (not isinstance(value, torch.Tensor) or value.shape != parameters[name].shape
                    or value.dtype != parameters[name].dtype or value.device.type != "cpu"
                    or value.layout != torch.strided or not torch.isfinite(value).all()
                    or (key == "exp_avg_sq" and (value < 0).any())):
                raise ValueError("Invalid source Adam moment " + key + ": " + name)
            if expected[name] == 0 and torch.count_nonzero(value):
                raise ValueError("Zero-clock Adam parameters must have zero moments: " + name)
    return expected


class ScratchTrainer(OrdinaryTrainer):
    """Keep the ordinary sampler, model-specific losses, gradient and Adam clock checks."""

    def __init__(self, cfg, device, *, initial=None, board=TORUS9):
        self.parameter_mode = "komi_only" if cfg.get("parameter_mode") == "komi_only" else "full"
        self.finetune = cfg.get("parameter_mode") == "full_finetune"
        self.preserve_adam = cfg.get("preserve_adam", False)
        self.schedule = cfg["schedule"]
        self.batch_size = cfg["batch_size"]
        self.gradient_clip = cfg["gradient_clip"]
        self.seed = cfg["training_seed"]
        self.replay_sampling = {"mode": "uniform"}
        self.sampling_telemetry = None
        self._views = {}
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg["initialization_seed"])
            self.model = new_model(hidden=cfg["hidden"], blocks=cfg["blocks"], board=board,
                                   architecture_id=cfg.get("architecture_id"))
        if initial is not None:
            raw = torch.load(initial, map_location="cpu", weights_only=True)
            meta = raw["metadata"]
            self.initial_metadata = meta
            bind_checkpoint_search(self.model, meta)
            adapting = self.parameter_mode == "komi_only" or self.finetune
            if ((meta["optimizer_step"] <= 0 if adapting else meta["optimizer_step"] != 0)
                    or meta["architecture_config"] != self.model.architecture_config
                    or meta["initialization_seed"] != cfg["initialization_seed"]
                    or (not adapting and meta["model_hash"] != model_hash(self.model))):
                raise ValueError("not the requested initialization")
            restore_model(self.model, raw)
        self.model.to(device)
        self.update = 0
        self.clock_origin = {name: 0 for name, _ in self.model.named_parameters()}
        self.learning_rate = initial_rate(self.schedule)
        adam = cfg["adam"]
        self.optimizer = OrdinaryAdam(
            [{"name": n, "params": [p]} for n, p in self.model.named_parameters()],
            lr=self.learning_rate, betas=(adam["beta1"], adam["beta2"]),
            eps=adam["eps"], weight_decay=adam["weight_decay"])
        self.apply_parameter_mode()
        if self.preserve_adam and initial is not None:
            self.clock_origin = validate_named_adam(raw, self.model, self.optimizer)
            if not any(self.clock_origin.values()):
                raise ValueError("Preserving Adam requires a trained initial checkpoint")
            self.optimizer.load_state_dict(raw["optimizer_state_dict"])
            for group in self.optimizer.param_groups:
                group["lr"] = self.learning_rate
            self.validate_clocks()
            return
        # OrdinaryTrainer verifies every clock before the first update.
        for p in self.model.parameters():
            self.optimizer.state[p] = {"step": torch.tensor(0.), "exp_avg": torch.zeros_like(p),
                                       "exp_avg_sq": torch.zeros_like(p)}
        self.validate_clocks()

    # Diagnostic transport is deliberately opt-in and never serialized.
    diagnostic_transfer = None
    training_graphs = None
    slice_validation = False

    def enable_fast_paths(self, cfg, remaining):
        if not next(self.model.parameters()).is_cuda:
            return
        self.slice_validation = self.batch_size >= 64
        # Full-size V5 only. Multiple forward passes in a balanced-komi step
        # could overwrite saved activations before the single backward.
        if (self.finetune and cfg.get("sampling") == "uniform" and remaining >= 5000
                and self.batch_size == 128 and not torch.is_anomaly_enabled()):
            from .training_graphs import TrainingGraphs
            self.training_graphs = TrainingGraphs()

    def losses(self, batch, *, evaluation_metrics=False, model=None):
        if self.training_graphs is not None and model is not None and len(batch["score"]) == self.batch_size:
            return self.training_graphs.losses(model, batch, super().losses, validation=evaluation_metrics)
        return super().losses(batch, evaluation_metrics=evaluation_metrics, model=model)

    def _stack_rows(self, indices):
        if self.diagnostic_transfer is not None:
            return self.diagnostic_transfer(indices, next(self.model.parameters()).device)
        return super()._stack_rows(indices)

    def restore(self, raw, identity, *, expected_origin=None):
        self.training_graphs = None
        meta = raw["metadata"]
        previous_mode = getattr(self.model, "search_mode", None)
        bind_checkpoint_search(self.model, meta)
        if previous_mode != getattr(self.model, "search_mode", None):
            self._views.clear()
        if (meta.get("offline_parameter_mode", "full") != self.parameter_mode
                or identity != meta["identity"] or self.model.architecture_config != meta["architecture_config"]
                or raw["sampler"] != [self.seed, meta["optimizer_step"] + 1]):
            raise ValueError("scratch checkpoint identity mismatch")
        restore_model(self.model, raw)
        if self.preserve_adam:
            if ("adam_clock_origin" not in meta
                    or (expected_origin is not None and meta["adam_clock_origin"] != expected_origin)):
                raise ValueError("Scratch Adam clock origin differs from pinned source")
            validate_named_adam(raw, self.model, self.optimizer)
            self.clock_origin = dict(meta["adam_clock_origin"])
        elif "adam_clock_origin" in meta:
            raise ValueError("Scratch checkpoint requires preserve_adam")
        self.optimizer.load_state_dict(raw["optimizer_state_dict"])
        self.update = meta["optimizer_step"]
        self.learning_rate = meta["learning_rate"]
        self.validate_clocks()
        if ("linear_knots" in self.schedule
                and self.learning_rate != linear_lr(self.schedule["linear_knots"], self.update)):
            raise ValueError("scratch checkpoint LR differs from its linear update")
        if (not math.isfinite(self.learning_rate) or self.learning_rate <= 0
                or any(g["lr"] != self.learning_rate for g in self.optimizer.param_groups)
                or not all(torch.isfinite(p).all() for p in self.model.parameters())):
            raise ValueError("invalid scratch checkpoint parameters")
        random.setstate(raw["python_rng"])
        torch.set_rng_state(raw["torch_rng"])
        if raw["cuda_rng"] is not None:
            torch.cuda.set_rng_state(raw["cuda_rng"])
        return raw["progress"]

    @torch.no_grad()
    def score_split(self, window, phase, mark, *, board=None, thermal=None, validation_batch_size=None):
        size = self.batch_size if validation_batch_size is None else validation_batch_size
        if type(size) is not int or size <= 0:
            raise ValueError("invalid validation batch size")
        model = self.board_model(board)
        self.check_replay_view(model, window)
        model.eval()
        sums = {}
        from .validation_batches import batches, ValidationTransfer
        device = next(self.model.parameters()).device
        transfer = (ValidationTransfer(device, min(size, window.positions))
                    if self.slice_validation and device.type == "cuda" else None)
        done = 0
        for pieces, count in batches(window, size):
            if thermal is not None:
                thermal.check()
            if transfer is None:
                batch = self._stack_rows([(game, row) for game, start, stop in pieces
                                          for row in range(start, stop)])
            else:
                batch = transfer(pieces, count)
            losses, metrics = self.losses(batch, evaluation_metrics=True, model=model)
            values = {**losses, **metrics}
            for k, value in values.items():
                sums[k] = sums.get(k, 0.) + value.double() * count
            done += count
            if done % (128 * size) == 0:
                mark(phase, done, window.positions)
        if done != window.positions or not done:
            raise ValueError("incomplete evaluation split")
        means = {k: float(v / done) for k, v in sums.items()}
        if not all(math.isfinite(v) for v in means.values()):
            raise FloatingPointError("nonfinite evaluation loss")
        # Match the training objective, excluding diagnostics such as Brier.
        means["total"] = sum(means[k] for k in losses)
        return means


def advance(schedule, state, step, loss):
    """Called after an update. A transition changes the next update's LR."""
    if "linear_knots" in schedule:
        return False
    age = step - state["start"]
    if age < 1:
        return False
    if loss is not None:
        if state["baseline"] is None or loss < state["baseline"] - schedule["min_delta"]:
            state.update(baseline=loss, stale=0)
        else:
            state["stale"] += 1
    plateau = loss is not None and state["stale"] >= schedule["patience"]
    if age < schedule["min_steps"]:
        return False
    if state["stage"] == len(schedule["rates"]) - 1:
        return plateau and schedule["stop_on_plateau"]
    transition = (age >= schedule["stage_steps"][state["stage"]]
                  if "stage_steps" in schedule else plateau)
    if transition:
        state.update(stage=state["stage"] + 1, start=step, baseline=None, stale=0)
    return False


def artifact(root, path):
    return ArtifactRef(path.relative_to(root).as_posix(), file_sha256(path))


def checkpoint_label(step, previous_step=0):
    # The earlier branch may already own this optimizer step.
    return f"S{step}-continue" if 0 < step <= previous_step else f"S{step}"


class Checkpoints:
    """Publish verified immutable graph nodes before advancing the resume cursor."""

    def __init__(self, root, cfg, identity, *, expected_origin=None):
        self.root, self.cfg, self.identity = root, cfg, identity
        self.expected_origin = expected_origin
        self.previous_step = read_json(root / "manifest.json").get("continuation", {}).get("previous_step", 0)
        self.pending = root / "runtime/pending.json"
        self.staged = root / "runtime/checkpoint.tmp"
        self.continuing = "continue_sha256" in cfg
        self.cursor = root / ("runtime/continuation-current.json" if self.continuing else "runtime/current.json")
        self.last = read_json(self.cursor) if self.cursor.exists() else None
        if self.pending.exists():
            self.commit()
        manifest = read_json(root / "manifest.json")
        hashes = manifest["checkpoint_hashes"]
        if self.continuing:
            parent = manifest["continuation_parent"]
            self.last = self.last or parent
            if self.last != manifest.get("continuation_tip", parent) or hashes.get(self.last["path"]) != self.last["sha256"]:
                raise ValueError("invalid continuation cursor")
            return
        first = manifest.get("parent_checkpoint") if "initial_checkpoint" in cfg else None
        first_generation = first["generation"] if first else (0 if "initial_checkpoint" in cfg else -1)
        if hashes and (not self.last or hashes.get(self.last["path"]) != self.last["sha256"]
                       or self.last["lineage_id"] != root.name
                       or self.last["generation"] != len(hashes) + first_generation):
            raise ValueError("missing or stale scratch resume cursor")

    def commit(self):
        pending = read_json(self.pending)
        ref = CheckpointRef.from_dict(pending["ref"])
        path = self.root / ref.path
        if (ref.path != f"checkpoints/{ref.checkpoint_id}.pt" or ref.lineage_id != self.root.name
                or ref.topology != "torus9"):
            raise ValueError("invalid pending checkpoint path")
        if not path.exists():
            if file_sha256(self.staged) != ref.sha256:
                raise ValueError("staged checkpoint SHA mismatch")
            os.replace(self.staged, path)
            sync_directory(path.parent)
        if file_sha256(path) != ref.sha256:
            raise ValueError("scratch checkpoint SHA mismatch")
        raw = torch.load(path, map_location="cpu", weights_only=True)
        meta = raw["metadata"]
        if meta["identity"] != self.identity or ref.checkpoint_id != checkpoint_label(meta["optimizer_step"], self.previous_step):
            raise ValueError("wrong scratch checkpoint owner")
        # Exercise the real resume path before exposing this node.
        checked = ScratchTrainer(self.cfg, "cpu")
        checked.restore(raw, self.identity, expected_origin=self.expected_origin)
        immutable_json(path.with_suffix(".metadata.json"), {**meta, "artifact_sha256": ref.sha256})
        config = EffectiveConfig(topology="torus9", compatibility=meta["architecture_config"],
                                 training=self.cfg, replay=self.identity,
                                 extensions={"training_driver": "offline_scratch"})
        config_path = self.root / ("metadata/continuation-config.json" if self.continuing else "metadata/scratch-config.json")
        immutable_json(config_path, config.to_dict())
        prov = self.root / f"metadata/provenance-v2/{ref.checkpoint_id}.json"
        immutable_json(prov, {**pending, "metadata": meta, "split": artifact(self.root, self.root / "split.json").to_dict()})
        parent = CheckpointRef.from_dict(pending["parent"]) if pending["parent"] else None
        node = CheckpointNode(ref, parent is None, parent,
                              artifact(self.root, self.root / "dataset.json") if parent else None,
                              EffectiveConfigRef(artifact(self.root, config_path), config.fingerprint),
                              artifact(self.root, prov))
        manifest = read_json(self.root / "manifest.json")
        if manifest["checkpoint_hashes"].setdefault(ref.path, ref.sha256) != ref.sha256:
            raise ValueError("immutable scratch checkpoint conflict")
        if self.continuing:
            manifest["continuation_tip"] = ref.to_dict()
        atomic_write_json(self.root / "manifest.json", manifest, strict=True)
        immutable_json(self.root / f"metadata/checkpoints/{ref.checkpoint_id}.json", node.to_dict())
        self.last = ref.to_dict()
        atomic_write_json(self.cursor, self.last, strict=True)
        self.pending.unlink()
        sync_directory(self.pending.parent)

    def save(self, trainer, progress):
        step = trainer.update
        label = checkpoint_label(step, self.previous_step)
        model = trainer.model
        meta = {**model_metadata(model),
                "initialization_seed": self.cfg["initialization_seed"], "identity": self.identity,
                "optimizer_step": step, "learning_rate": trainer.learning_rate}
        if trainer.parameter_mode == "komi_only":
            meta["offline_parameter_mode"] = trainer.parameter_mode
        if trainer.preserve_adam:
            if trainer.clock_origin != self.expected_origin:
                raise ValueError("Scratch Adam clock origin differs from pinned source")
            meta["adam_clock_origin"] = dict(trainer.clock_origin)
        save_torch(self.staged, {"metadata": meta, "model_state_dict": model.state_dict(),
                   "optimizer_state_dict": trainer.optimizer.state_dict(), "progress": progress,
                   "sampler": [trainer.seed, step + 1], "python_rng": random.getstate(),
                   "torch_rng": torch.get_rng_state(),
                   "cuda_rng": torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None})
        ref = CheckpointRef("torus9", self.root.name, label, self.last["generation"] + 1 if self.last else 0,
                            f"checkpoints/{label}.pt", file_sha256(self.staged))
        atomic_write_json(self.pending, {"ref": ref.to_dict(), "parent": self.last}, strict=True)
        self.commit()


def initial_rate(schedule):
    if "linear_knots" in schedule:
        return schedule["linear_knots"][0]["lr"]
    return schedule["rates"][0]


def linear_lr(knots, step):
    if not 0 <= step <= knots[-1]["step"]:
        raise ValueError("linear LR step is outside its budget")
    for left, right in zip(knots, knots[1:]):
        if step == left["step"]:
            return left["lr"]
        if step < right["step"]:
            portion = (step - left["step"]) / (right["step"] - left["step"])
            return left["lr"] + portion * (right["lr"] - left["lr"])
    return knots[-1]["lr"]


def step_rate(schedule, step, budget, stage):
    if "linear_knots" in schedule:
        return linear_lr(schedule["linear_knots"], step)
    rate = schedule["rates"][stage]
    if "cosine_end" in schedule:
        return cosine_lr(rate, schedule["cosine_end"], step, budget)
    if step <= schedule["warmup"]:
        rate *= step / schedule["warmup"]
    return rate


def cosine_lr(start, end, step, budget):
    if not 1 <= step <= budget or budget < 2:
        raise ValueError("cosine decay requires at least two steps")
    if step == 1:
        return start
    return end + (start - end) * (1 + math.cos(math.pi * (step - 1) / (budget - 1))) / 2


def balanced_komi_window(panels):
    from dataclasses import replace
    from ..torus9_five_channel_training import OrdinaryReplayWindow
    from .board_mix import BoardMix
    # Keep references to memory-mapped train tensors. Never include held-out games.
    groups = {}
    for board, window, _, _ in panels.values():
        groups.setdefault(str(board.komi), []).extend(window)
    strata = tuple(OrdinaryReplayWindow.from_games(groups[k]) for k in sorted(groups))
    # The ordinary sampler rotates the first stratum by absolute update number.
    pool = OrdinaryReplayWindow.from_games(g for w in strata for g in w)
    pool = replace(pool, rule_windows=strata)
    return pool, BoardMix({}, {}, komi_mix=dict.fromkeys(groups, 1))


def train(plan, resolver, root, *, device, mark, control, sink, completed_arena=0):
    require_engine_execution("offline scratch training", action="training", topology="torus9")
    cfg = plan["offline_scratch"]
    thermal = None
    if "gpu_temperature_limit_c" in cfg:
        from .scratch_thermal import GpuThermalGuard, ThermalInterruption
        if torch.device(device).type != "cuda":
            raise ValueError("offline thermal guard requires CUDA")
        thermal = GpuThermalGuard(cfg["gpu_temperature_limit_c"])
    try:
        if thermal is not None:
            thermal.check()
        return _train(plan, resolver, root, device=device, mark=mark, control=control, sink=sink,
                      completed_arena=completed_arena, thermal=thermal)
    except Exception as exc:
        if thermal is None or not isinstance(exc, ThermalInterruption):
            raise
        cursor = root / "runtime/current.json"
        checkpoint = read_json(cursor) if cursor.exists() else plan["initial"]
        step = int(checkpoint["checkpoint_id"][1:]) if cursor.exists() else 0
        return {"state": "THERMAL_PAUSED", "checkpoint": checkpoint, "step": step,
                "thermal": exc.evidence}


def _train(plan, resolver, root, *, device, mark, control, sink, completed_arena, thermal):
    cfg = plan["offline_scratch"]
    spec = plan.get("replay_sources")
    if spec:
        from .replay_sources import prepare_offline, quotas
        from .board_mix import BoardMix
        panels, dataset = prepare_offline(plan, resolver, root, mark)
        weights = {s["id"]: s["weight"] for s in spec["datasets"]}
    else:
        windows, dataset = prepare(plan, resolver, root, mark)
    train_positions = dataset["split_counts"]["train"]["positions"]

    def score(phase):
        if not spec:
            return trainer.score_split(windows[phase], phase, mark)
        index = 2 if phase == "validation" else 3
        kwargs = {} if thermal is None else {"thermal": thermal}
        scores = {name: trainer.score_split(panel[index], phase, mark, board=panel[0], **kwargs)
                  for name, panel in panels.items()}
        total = sum(weights.values())
        means = {key: sum(weights[name] * row[key] for name, row in scores.items()) / total
                 for key in next(iter(scores.values()))}
        if "brier_wdl" in means:
            means["by_condition"] = brier_by_condition(
                (panel[0], scores[name], panel[index].positions) for name, panel in panels.items()
            )
        return {**means, "by_source": scores}

    limits = {}
    if "max_steps" in cfg:
        limits["max_steps"] = cfg["max_steps"]
    if "max_passes" in cfg:
        limits["max_passes"] = math.floor(cfg["max_passes"] * train_positions / cfg["batch_size"])
    budget = min(limits.values())
    if not budget:
        raise ValueError("pass budget smaller than one batch")
    mixed = cfg.get("sampling") == "balanced_komi"
    if mixed:
        pool, komi_plan = balanced_komi_window(panels)
    elif spec:
        allocation = quotas(spec, budget)
        batches = BoardMix({}, allocation).schedule()
    continuation = plan.get("continuation")
    offset = continuation["best"]["step"] if continuation else 0
    budget += offset
    output = root / "continuation" if continuation else root
    identity = {k: dataset[k] for k in ("dataset_fingerprint", "split_fingerprint")}
    identity["config_fingerprint"] = sha256_fingerprint(plan)
    manifest = read_json(root / "manifest.json")
    for k, v in identity.items():
        if manifest.get(k) not in (None, v):
            raise ValueError(f"scratch {k} changed")
    atomic_write_json(root / "manifest.json", {**manifest, **identity}, strict=True)
    origin = plan.get("adam_clock_origin")
    if bool(origin) != cfg.get("preserve_adam", False):
        raise ValueError("Missing compiled Adam handoff origin")
    store = Checkpoints(root, cfg, identity, expected_origin=origin)
    schedule = cfg["schedule"]
    random.seed(cfg["training_seed"])
    torch.manual_seed(cfg["training_seed"])
    initial = resolver.checkpoint(plan["initial"]).path if "initial" in plan else None
    if thermal is not None:
        thermal.check()
    trainer = ScratchTrainer(cfg, device, initial=initial)
    if origin is not None and trainer.clock_origin != origin:
        raise ValueError("Initial Adam clock origin differs from pinned source")
    if store.last:
        raw = torch.load(resolver.checkpoint(store.last).path, map_location="cpu", weights_only=True)
        if continuation and store.last == plan["reference"]:
            original = trainer.restore(raw, continuation["identity"], expected_origin=origin)
            if original["best"] != continuation["best"] or trainer.update != offset:
                raise ValueError("inconsistent continuation baseline")
            progress = {"scheduler": dict(original["scheduler"], stage=0),
                        "validation": [], "best": original["best"], "gpu_seconds": 0., "finished": None}
        else:
            progress = trainer.restore(raw, identity, expected_origin=origin)
        if store.last != plan.get("reference") and store.last["checkpoint_id"] != checkpoint_label(trainer.update, store.previous_step):
            raise ValueError("scratch cursor step mismatch")
        del raw
        trainer.enable_fast_paths(cfg, budget - trainer.update)
    else:
        trainer.enable_fast_paths(cfg, budget)
        progress = {"scheduler": {"stage": 0, "start": schedule.get("warmup", 0), "baseline": None, "stale": 0},
                    "validation": [], "best": None, "gpu_seconds": 0., "finished": None}
        if initial:
            store.last = plan["initial"]
            if trainer.parameter_mode == "komi_only" or trainer.finetune:
                progress["initial_validation"] = score("validation")
                progress["trainable_parameters"] = trainer.trainable_parameters
        else:
            store.save(trainer, progress)
    if mixed:
        counts = progress.setdefault("sampled_by_komi", dict.fromkeys(komi_plan.komi_mix, 0))
    elif spec:
        used = progress.setdefault("source_updates", dict.fromkeys(weights, 0))
        for _ in range(trainer.update - offset):
            next(batches)
    arena = cfg.get("arena", {})
    warmup = schedule.get("warmup", 0)
    if "linear_knots" in schedule:
        schedule_text = "linear " + " → ".join(f"{k['step']}:{k['lr']:g}" for k in schedule["linear_knots"])
    else:
        rates = " → ".join(f"{r:g}" for r in schedule["rates"])
        transitions = "constant"
        if "cosine_end" in schedule:
            transitions = f"cosine to {schedule['cosine_end']:g}"
        elif "stage_steps" in schedule:
            transitions = f"steps {schedule['stage_steps']}"
        elif len(schedule["rates"]) > 1:
            transitions = f"plateau, patience {schedule['patience']}"
        schedule_text = f"{rates}, {transitions}, warmup {warmup}"
    final = (f"{arena['reference']}, {arena['games']} games × {arena['mcts_simulations']} sims, "
             f"referee {arena['referee']}") if arena else "OFF"
    notify(sink, root, "TRAINING_STARTED", "start", mode=("Offline continuation (Adam/RNG restored)" if continuation else
                 "Offline V5 komi_only" if trainer.parameter_mode == "komi_only" else
                 "Offline full fine-tuning (Adam moments/clocks inherited)" if trainer.preserve_adam else
                 "Offline V5 full fine-tuning" if trainer.finetune else "Offline training from scratch"),
           architecture=f"{cfg['blocks']} × {cfg['hidden']} • " + (cfg["architecture_id"] if spec else "Torus9 5CH"),
           dataset=", ".join(weights) if spec else f"M{cfg['dataset']['first']}–M{cfg['dataset']['last']}",
           games=dataset["games"], positions=dataset["positions"], batch_size=cfg["batch_size"],
           initial_lr=(step_rate(schedule, offset + 1, budget, 0) if continuation and "linear_knots" in schedule
                       else initial_rate(schedule) / max(1, warmup)),
           schedule=schedule_text, max_steps=budget,
           max_passes=cfg.get("max_passes"), validate_every=cfg["validate_every"],
           final_arena=final, self_play="OFF")
    state = progress["scheduler"]
    if trainer.update and not progress["finished"]:
        notify(sink, root, "EXPERIMENT_STAGE_DECIDED", f"resume:{trainer.update}",
               resumed_step=trainer.update, stage=state["stage"] + 1, learning_rate=trainer.learning_rate)
    if progress.get("arena_due") and progress["arena_due"] > completed_arena:
        return {"state": "ARENA", "checkpoint": store.last, "step": trainer.update}
    cuda = next(trainer.model.parameters()).is_cuda
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    while not progress["finished"]:
        decision = control()
        if decision:
            if not store.last or (trainer.update != offset and store.last["checkpoint_id"] != checkpoint_label(trainer.update, store.previous_step)):
                store.save(trainer, progress)
            return {"state": decision, "step": trainer.update, "checkpoint": store.last}
        if thermal is not None:
            thermal.check()
        step = trainer.update + 1
        before = state["stage"]
        lr = step_rate(schedule, step, budget, before)
        trainer.learning_rate = lr
        for group in trainer.optimizer.param_groups:
            group["lr"] = lr
        if cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        started = time.perf_counter()
        if mixed:
            metrics = trainer.step(pool, komi_plan=komi_plan)
            draws = metrics["sampled_by_komi"]
            if (draws.keys() != counts.keys() or sum(draws.values()) != trainer.batch_size
                    or max(draws.values()) - min(draws.values()) > 1):
                raise ValueError("unbalanced komi batch")
            for key, n in draws.items():
                counts[key] += n
        elif spec:
            source = next(batches)
            board, window, _, _ = panels[source]
            metrics = trainer.step(window.for_update(trainer.seed, step), board=board)
            used[source] += 1
        else:
            metrics = trainer.step(windows["train"])
        if cuda:
            end.record()
            end.synchronize()
            progress["gpu_seconds"] += start.elapsed_time(end) / 1000
        record_step(progress, metrics, time.perf_counter() - started,
                    torch.cuda.max_memory_allocated(device) if cuda else None)
        mark("training", step, budget)
        loss = None
        improved = False
        if (step - offset) % cfg["validate_every"] == 0 or step == budget:
            losses = score("validation")
            loss = losses["total"]
            peak = torch.cuda.max_memory_allocated(device) if cuda else None
            progress["validation"].append(validation_row(progress, step, lr, before, losses, peak))
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            atomic_write_json(output / "metrics/validation.json", progress["validation"], strict=True)
            write_curves(output, progress["validation"])
            improved = progress["best"] is None or loss < progress["best"]["loss"]
            if improved:
                progress["best"] = {"loss": loss, "step": step}
        if advance(schedule, state, step, loss):
            progress["finished"] = "validation_plateau"
        elif step >= budget:
            progress["finished"] = min(limits, key=limits.get)
        intermediate = "every_steps" in arena and step % arena["every_steps"] == 0 and not progress["finished"]
        if intermediate:
            progress["arena_due"] = step
        changed = before != state["stage"]
        if improved or changed or intermediate or progress["finished"] or (step - offset) % cfg["save_every"] == 0:
            store.save(trainer, progress)
        if loss is not None or changed:
            notify(sink, root, "EXPERIMENT_STAGE_DECIDED", f"progress:{step}",
                   progress=f"{step}/{budget}", learning_rate=lr, validation_loss=loss,
                   stage=state["stage"] + 1,
                   next_rate=(step_rate(schedule, min(step + 1, budget), budget, state["stage"])
                              if "linear_knots" in schedule or "cosine_end" in schedule
                              else schedule["rates"][state["stage"]]))
        if intermediate:
            return {"state": "ARENA", "checkpoint": store.last, "step": step}
    finished_step = trainer.update
    best = progress["best"]
    label = checkpoint_label(best["step"], store.previous_step)
    node = (plan["reference"] if continuation and best["step"] == offset else
            read_json(root / f"metadata/checkpoints/{label}.json")["checkpoint"])
    path = resolver.checkpoint(node).path
    winner_identity = continuation["identity"] if continuation and node == plan["reference"] else identity
    trainer.restore(torch.load(path, map_location="cpu", weights_only=True), winner_identity,
                    expected_origin=origin)
    if trainer.update != best["step"]:
        raise ValueError("validation winner step mismatch")
    test = score("test")
    return {"state": "COMPLETED", "step": finished_step,
            "checkpoint": node, "test": test, "dataset": dataset, **progress}
