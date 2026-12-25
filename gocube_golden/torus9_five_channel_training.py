"""Ordinary 5CH generations behind the existing V2 production boundary.

An immutable adaptation, scratch or ordinary checkpoint supplies the network
and named Adam states. Per-parameter clocks survive the transition. Replay
retains whole-generation buckets with the selected board and referee contract.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import threading
import time

import torch
from . import golden2, multi_value
from .ordinary_adam import OrdinaryAdam
from .board_spec import BoardSpec, TORUS9, TORUS9_RULES
from .model_factory import load_model, model_metadata, shared_board_model, transfer_model
from .orchestrator_v2.board_mix import BOARDS, BoardMix, generate_shard, run_wave
from .torus9_m137_5ch import (
    ScratchGraphNet, RULES_ARCHITECTURE_ID, SCRATCH_ARCHITECTURE_IDS, SIZE_ARCHITECTURE_IDS,
    KOMI_ARCHITECTURE_IDS, MLV_ARCHITECTURE_ID, MLV_ARCHITECTURE_IDS,
)

from .training_profile import span, measured, sampled, transfer

from .artifact_graph import ArtifactRef, CheckpointRef, publish_checkpoint_graph
from .neural import model_hash
from .process_supervision import atomic_write_json, atomic_write_text
from .provenance import file_sha256
from .torus9_adaptation import (
    AdaptationTrainer, FINGERPRINT, activation, _replay_contracts,
    game_targets, save_torch, selfplay, target_fingerprint, validate_game,
)
from .torus9_pcr import position_telemetry, resolve_search_mode, search_description
from .torus9_new_komi_guard import assert_new_komi_training_checkpoint_metadata

SCHEMA = 'torus9-five-channel-ordinary-training-v1'


PARAMETER_MODES = ('full', 'komi_only', 'komi_and_heads')
OUTPUT_HEADS = ('point_policy', 'pass_policy', 'value_head', 'ownership_head', 'score_head',
                'size_wdl_pass', 'size_score', 'area_context', 'area_offset', 'area_logit')


def trainable(name, mode):
    return (mode == 'full' or name == 'komi_input.weight'
            or (mode == 'komi_and_heads' and name.partition('.')[0] in OUTPUT_HEADS))


VALIDATION_BATCHES = 32


class OrdinaryTrainer(AdaptationTrainer):
    # ScratchTrainer shares the step and clock checks.
    parameter_mode = 'full'
    frozen_steps = None
    mode_start = 0

    def __init__(self, checkpoint, *, learning_rate, seed, gradient_clip=None, batch_size=None,
                 device='cpu', replay_sampling=None, allow_seed_change=False, transfer_to=None,
                 allow_size_s0=False, parameter_mode=None):
        from .policy_surprise import sampling_setting
        self.replay_sampling = sampling_setting(replay_sampling)
        self.sampling_telemetry = None
        if type(allow_seed_change) is not bool:
            raise ValueError('allow_seed_change must be a boolean')
        raw = torch.load(checkpoint, map_location='cpu', weights_only=True)
        meta = raw['metadata']
        self.parent_metadata = meta
        self._views = {}
        assert_new_komi_training_checkpoint_metadata(meta)
        self.model = load_model(raw, device=device)
        if not self.model.architecture_config.get('training_ready') or meta.get('evaluation_only') or meta.get('diagnostic_only'):
            raise ValueError('Parent checkpoint is not training ready')
        if meta.get('referee') is not None and self.model.board != TORUS9_RULES:
            from tools.arena_profiles.daoqi_referee import referee_contract
            if meta['referee'] not in (referee_contract(TORUS9.komi), golden2.referee_contract(self.model.board.komi)):
                raise ValueError('Ordinary 5CH referee mismatch')
        scratch = isinstance(self.model, ScratchGraphNet)
        if transfer_to is not None and self.model.board != transfer_to:
            self.model = transfer_model(self.model, transfer_to)
        names = list(dict(self.model.named_parameters()))
        groups = raw['optimizer_state_dict']['param_groups']
        if ([g.get('name') for g in groups] != names
                or any(g['params'] != [i] for i, g in enumerate(groups))
                or set(raw['optimizer_state_dict']['state']) != set(range(len(names)))):
            raise ValueError('Named Adam group order mismatch')
        self.optimizer = OrdinaryAdam([
            {'params': [p], 'name': n} for n, p in self.model.named_parameters()])
        self.optimizer.load_state_dict(raw['optimizer_state_dict'])
        self.learning_rate = float(learning_rate)
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError('Invalid learning rate')
        configured_clip = meta.get('gradient_clip', 1.0) if gradient_clip is None else gradient_clip
        if (type(configured_clip) not in (float, int) or
                not math.isfinite(configured_clip) or configured_clip <= 0):
            raise ValueError('Invalid gradient clip')
        self.gradient_clip = float(configured_clip)
        configured_batch = meta.get('batch_size', 64) if batch_size is None else batch_size
        if type(configured_batch) is not int or configured_batch <= 0:
            raise ValueError('batch_size must be a positive integer')
        self.batch_size = configured_batch
        saved_mode = meta.get('parameter_mode', 'full')
        self.parameter_mode = saved_mode if parameter_mode is None else parameter_mode
        for mode in (saved_mode, self.parameter_mode):
            if mode not in PARAMETER_MODES or (mode != 'full' and 'komi_input.weight' not in names):
                raise ValueError('Invalid parameter_mode for checkpoint architecture')
        for group in self.optimizer.param_groups:
            group['lr'] = self.learning_rate
            if group['weight_decay'] != 0:
                raise ValueError('Expected unregularized Adam')
            if (len(group['betas']) != 2 or not all(0 <= b < 1 for b in group['betas'])
                    or not math.isfinite(group['eps']) or group['eps'] <= 0):
                raise ValueError('Invalid Adam hyperparameters')
        self.apply_parameter_mode()
        self.update = raw.get('ordinary_update', 0)
        if type(self.update) is not int or self.update < 0 or meta.get('ordinary_update', self.update) != self.update:
            raise ValueError('Invalid ordinary update count')
        if meta.get('ordinary_schema') == SCHEMA:
            if 'optimizer_step' in meta:
                raise ValueError('Ambiguous scratch and ordinary checkpoint')
            self.clock_origin = raw['clock_origin']
            if int(raw['seed']) != int(seed) and not allow_seed_change:
                raise ValueError('Training seed changed across resume')
        elif scratch:
            # The learner counter starts at zero. Adam bias correction continues
            # from S<step>, independently of the checkpoint graph generation.
            step = meta.get('optimizer_step')
            initial = allow_size_s0 is True and meta['architecture_id'] in SIZE_ARCHITECTURE_IDS
            if (type(step) is not int or step < (0 if initial else 1) or self.update or 'ordinary_schema' in meta
                    or raw.get('sampler') != [seed, step + 1]):
                raise ValueError('Expected a trained scratch checkpoint or authorized V3/V4/V5 S0 with matching seed and step')
            if step == 0 and any(torch.count_nonzero(s[k]) for s in self.optimizer.state.values()
                                 for k in ('exp_avg', 'exp_avg_sq')):
                raise ValueError('S0 must have zero Adam moments')
            self.clock_origin = dict.fromkeys(names, step)
            if 'offline_parameter_mode' in meta:
                if (meta['offline_parameter_mode'] != 'komi_only' or step == 0
                        or meta['architecture_id'] != MLV_ARCHITECTURE_ID):
                    raise ValueError('Invalid offline komi adaptation checkpoint')
                # The offline branch started fresh Adam and stepped only the komi projection.
                for name, p in self.model.named_parameters():
                    if not trainable(name, 'komi_only'):
                        self.clock_origin[name] = 0
                        if any(torch.count_nonzero(self.optimizer.state[p][k]) for k in ('exp_avg', 'exp_avg_sq')):
                            raise ValueError('Frozen offline parameters must have zero Adam moments')
        else:
            if 'ordinary_schema' in meta or self.update or raw.get('update') != 2400:
                raise ValueError('Ordinary training requires completed adaptation')
            self.clock_origin = {
                n: (0 if n == 'input_projection.bias' else 15520) + 2400 - activation(n)
                for n in names}
        if set(self.clock_origin) != set(names) or any(type(v) is not int or v < 0 for v in self.clock_origin.values()):
            raise ValueError('Invalid Adam clock origins')
        # Keep origins immutable across mode changes. A pause restores update
        # against the same parent, so skipped steps need no mutable side counter.
        self.mode_start = self.update
        self.frozen_steps = raw.get('frozen_steps', dict.fromkeys(names, 0))
        if (not isinstance(self.frozen_steps, dict) or set(self.frozen_steps) != set(names)
                or any(type(v) is not int or not 0 <= v <= self.update for v in self.frozen_steps.values())
                or ('parameter_mode' in meta and 'frozen_steps' not in raw)):
            raise ValueError('Invalid frozen Adam steps')
        self.seed = int(seed)
        self.validate_clocks()

    def enable_rule_inputs(self):
        """Widen a validated parent in memory, preserving Adam bias correction."""
        from .model_factory import extend_rule_inputs
        if self.model.board == TORUS9_RULES:
            return
        model = extend_rule_inputs(self.model)
        state = self.optimizer.state_dict()
        optimizer = OrdinaryAdam([{'params': [p], 'name': n} for n, p in model.named_parameters()])
        if [g['name'] for g in state['param_groups']] != [g['name'] for g in optimizer.param_groups]:
            raise ValueError("Parameter order changed during rule conditioning")
        group = next(g for g in state['param_groups'] if g['name'] == 'input_projection.weight')
        index = group['params'][0]
        # Optimizer.state_dict() aliases nested dictionaries in the original.
        moments = state['state'][index] = dict(state['state'][index])
        for k in ('exp_avg', 'exp_avg_sq'):
            moments[k] = torch.nn.functional.pad(moments[k], (0, TORUS9_RULES.input_channels - TORUS9.input_channels))
        optimizer.load_state_dict(state)
        self.model, self.optimizer = model, optimizer
        self.validate_clocks()

    def apply_parameter_mode(self):
        for group in self.optimizer.param_groups:
            group['params'][0].requires_grad_(trainable(group['name'], self.parameter_mode))

    def skipped_steps(self, name):
        previous = self.frozen_steps[name] if self.frozen_steps else 0
        return previous if trainable(name, self.parameter_mode) else previous + self.update - self.mode_start

    def expected_clock(self, name):
        return self.clock_origin[name] + self.update - self.skipped_steps(name)

    @property
    def trainable_parameters(self):
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def validate_clocks(self):
        # Adam clocks remain CPU scalars; inspect all structural constraints before
        # packing the read-only moment tensors. The detailed path preserves the
        # original first-error order and messages if anything is invalid.
        moments, variances = [], []
        device = next(self.model.parameters()).device
        for n, p in self.model.named_parameters():
            state = self.optimizer.state[p]
            with span('validate.step'):
                try:
                    clock = float(state['step'])
                except (KeyError, TypeError, ValueError, OverflowError, RuntimeError):
                    return self._validate_clocks_detailed()
                if clock != self.expected_clock(n):
                    return self._validate_clocks_detailed()
            for key, collection in (('exp_avg', moments), ('exp_avg_sq', variances)):
                if key not in state or not isinstance(state[key], torch.Tensor):
                    return self._validate_clocks_detailed()
                value = state[key]
                if value.shape != p.shape or value.device != device or value.layout != torch.strided or value.is_complex():
                    return self._validate_clocks_detailed()
                collection.append(value)
        with torch.no_grad():
            with span('validate.pack'):
                average = torch.cat([value.reshape(-1) for value in moments])
                variance = torch.cat([value.reshape(-1) for value in variances])
            with span('validate.exp_avg'):
                average_finite = torch.isfinite(average).all()
            with span('validate.exp_avg_sq'):
                variance_finite = torch.isfinite(variance).all()
            with span('validate.negative'):
                variance_negative = (variance < 0).any()
            with span('validate.scalar_sync'):
                valid_average, valid_variance, negative = torch.stack(
                    (average_finite, variance_finite, variance_negative)).cpu().tolist()
        if not valid_average or not valid_variance or negative:
            self._validate_clocks_detailed()

    def _validate_clocks_detailed(self):
        for n, p in self.model.named_parameters():
            state = self.optimizer.state[p]
            if measured('validate.step', lambda: float(state['step']) != self.expected_clock(n)):
                raise ValueError('Adam clock mismatch: ' + n)
            for key in ('exp_avg', 'exp_avg_sq'):
                if measured('validate.' + key, lambda: state[key].shape != p.shape or not torch.isfinite(state[key]).all()):
                    raise ValueError('Invalid Adam state: ' + n)
            if measured('validate.negative', lambda: bool((state['exp_avg_sq'] < 0).any())):
                raise ValueError('Negative Adam variance')

    def _draw_rows(self, games, update):
        # Rule-conditioned windows alternate profiles, then sample uniformly
        # over positions within the selected profile. Absolute update numbers
        # keep odd-sized batches balanced across pause and resume.
        with span('batch.sampling'):
            import bisect
            if isinstance(games, OrdinaryReplayWindow):
                cumulative, count = games.cumulative, games.positions
            else:
                # Mutable caller-owned sequences retain the uncached sampler.
                cumulative, count = [], 0
                for g in games:
                    count += len(g['score'])
                    cumulative.append(count)
            rng = random.Random(self.seed + update)
            indices = []
            strata = games.strata if isinstance(games, OrdinaryReplayWindow) else ()
            for row in range(self.batch_size):
                if strata:
                    window = strata[(row + update) % len(strata)]
                    index = window.draw(rng)
                    game = bisect.bisect_right(window.cumulative, index)
                    indices.append((window[game], index - (window.cumulative[game - 1] if game else 0)))
                    continue
                if (getattr(self, "replay_sampling", {}).get("mode") == "policy_surprise"
                        and self.replay_sampling["weight"] != 0):
                    if self.sampling_telemetry is None:
                        raise ValueError("policy_surprise sampling requires verified historical cache")
                    indices.append(self.sampling_telemetry.draw(rng, games))
                    continue
                index = games.draw(rng) if isinstance(games, OrdinaryReplayWindow) else rng.randrange(count)
                game = bisect.bisect_right(cumulative, index)
                indices.append((games[game], index - (cumulative[game - 1] if game else 0)))
        if getattr(self, "sampling_telemetry", None) is not None:
            self.sampling_telemetry.record(indices)
        sampled(indices, games)
        return indices

    def batch(self, games, update):
        return self._stack_rows(self._draw_rows(games, update))

    def _stack_rows(self, indices):
        device = next(self.model.parameters()).device
        return {k: transfer(k, measured('stack.' + k, lambda: torch.stack([g[k][i] for g, i in indices])), device)
                for k in ('observation', 'pi', 'z', 'ownership', 'score')}

    def board_model(self, board):
        if board is None or board == self.model.board:
            return self.model
        if ((board.komi != self.model.board.komi and self.model.architecture_id not in MLV_ARCHITECTURE_IDS)
                or board.input_channels != 5
                or board.width != board.height or str(board.width) not in BOARDS):
            raise ValueError("Unsupported mixed board")
        if board not in self._views:
            self._views[board] = shared_board_model(self.model, board)
            # PyTorch assign=True takes requires_grad from the newly built
            # view, even though the Parameter objects belong to the learner.
            self.apply_parameter_mode()
        return self._views[board]

    @staticmethod
    def check_replay_view(model, games):
        if model.architecture_id not in MLV_ARCHITECTURE_IDS:
            return
        # The historical fingerprint proves 1.5 even for rows predating
        # explicit komi. Never relabel a window by selecting another view.
        window = games if isinstance(games, OrdinaryReplayWindow) else OrdinaryReplayWindow.from_games(games)
        if (len(window.contracts) != 1 or not window.contracts.issubset(_replay_contracts(model.board))
                or not window.explicit_komi.issubset({model.board.komi})):
            raise ValueError("Replay contract differs from V5 board or komi")

    def evaluate(self, games, batches=VALIDATION_BATCHES, *, board=None):
        # Keep the original fixed validation sampler for comparability.
        with torch.no_grad():
            model = self.board_model(board)
            self.check_replay_view(model, games)
            model.eval()
            totals = {}
            for i in range(batches):
                losses, metrics = self.losses(AdaptationTrainer.batch(self, games, -10000-i), model=model)
                for k, value in {**losses, **metrics}.items():
                    totals[k] = totals.get(k, 0.) + float(value) / batches
            return totals

    def _komi_losses(self, games, mix):
        # Draw from the entire window before grouping. V5 shares parameters
        # across board views, so these means form one ordinary Adam update.
        groups = {}
        for game, index in self._draw_rows(games, self.update + 1):
            groups.setdefault(str(game["komi"]), []).append((game, index))
        losses = {}
        for komi, rows in groups.items():
            view = self.board_model(mix.board(f"9@{komi}"))
            view.train()
            self.check_replay_view(view, [game for game, _ in rows])
            terms, _ = self.losses(self._stack_rows(rows), model=view)
            for key, value in terms.items():
                losses[key] = losses.get(key, 0.) + value * (len(rows) / self.batch_size)
        return losses, {k: len(rows) for k, rows in groups.items()}

    def step(self, games, *, board=None, komi_plan=None):
        from .orchestrator_v2.execution_permit import require_engine_execution
        with span('execution_permit'):
            require_engine_execution(__name__, action='training', topology=self.model.board.name)
        with span('validate.pre'):
            self.validate_clocks()
        with span('model.train'):
            model = self.board_model(board)
            if komi_plan is None:
                self.check_replay_view(model, games)
            model.train()
        with span('zero_grad'):
            self.optimizer.zero_grad(set_to_none=True)
        with span('batch_and_losses'):
            if komi_plan is None:
                losses, _ = self.losses(self.batch(games, self.update + 1), model=model)
            else:
                losses, draws = self._komi_losses(games, komi_plan)
        with span('loss.sum'):
            total = sum(losses.values())
        with span('loss.finite'):
            if not torch.isfinite(total):
                raise FloatingPointError('Nonfinite ordinary loss')
        with span('backward'):
            total.backward()
        with span('grad_clip'):
            grad = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip, error_if_nonfinite=True)
        with span('adam'):
            self.optimizer.step()
        self.update += 1
        with span('validate.post'):
            self.validate_clocks()
        with span('weights.finite'):
            with torch.no_grad():
                weights = torch.cat([p.reshape(-1) for p in self.model.parameters()])
                if not torch.isfinite(weights).all():
                    raise FloatingPointError('Nonfinite ordinary weights')
        with span('scalar.telemetry'):
            scalars = torch.stack([v.detach() for v in losses.values()] + [grad.detach()]).cpu().tolist()
            return {'update': self.update, 'losses': dict(zip(losses, map(float, scalars[:-1]))),
                    'grad_norm_before_clip': float(scalars[-1]), 'learning_rate': self.learning_rate,
                    'gradient_clip': self.gradient_clip, 'batch_size': self.batch_size,
                    **({'sampled_by_komi': draws} if komi_plan is not None else {}),
                    'l2_sp_coefficient': 0.}

    def save(self, path, *, config_hash, parent, replay_buckets, referee=None, validation_buckets=None, board_targets=None):
        self.validate_clocks()
        meta = {**model_metadata(self.model, referee=referee), 'ordinary_schema': SCHEMA,
                'ordinary_update': self.update, 'config_hash': config_hash,
                'parameter_mode': self.parameter_mode, 'trainable_parameters': self.trainable_parameters,
                'parent_checkpoint': parent, 'learning_rate': self.learning_rate,
                'gradient_clip': self.gradient_clip, 'batch_size': self.batch_size}
        if board_targets is not None:
            meta['board_targets'] = board_targets
        save_torch(path, {'metadata': meta, 'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(), 'ordinary_update': self.update,
            'frozen_steps': {n: self.skipped_steps(n) for n in self.clock_origin},
            'clock_origin': self.clock_origin, 'seed': self.seed, 'replay_buckets': replay_buckets,
            **({'validation_buckets': validation_buckets} if validation_buckets is not None else {})})
        atomic_write_json(path.with_suffix('.metadata.json'), {**meta, 'artifact_sha256': file_sha256(path)})


class TrainingHeartbeat:
    """The ordinary driver's durable heartbeat, shared with the diagnostic loop."""
    def __init__(self, path, generation, collector=None):
        self.path, self.generation = Path(path), generation
        self.progress = {'phase': 'prepare', 'done': 0, 'total': 1, 'progress_at': time.time()}
        self.lock, self.stop = threading.Lock(), threading.Event()
        self.collector = collector
        self.pulse_writes = 0

    def beat(self):
        with span('heartbeat'):
            with self.lock:
                payload = dict(self.progress)
            payload.update(liveness_at=time.time(), generation=self.generation,
                           progress_token=f"{payload['phase']}:{payload['done']}")
            atomic_write_json(self.path, payload)

    def mark(self, phase, done, total):
        with span('mark'):
            with self.lock:
                self.progress.update(phase=phase, done=done, total=total, progress_at=time.time())
            self.beat()

    def pulse(self):
        from contextlib import nullcontext
        with self.collector.activate() if self.collector is not None else nullcontext():
            while not self.stop.wait(10):
                self.beat()
                self.pulse_writes += 1

    def start(self):
        self.beat()
        self.thread = threading.Thread(target=self.pulse, daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join(timeout=15)


@dataclass(frozen=True)
class OrdinaryReplayWindow(Sequence):
    """Read-only generation window; cache lengths without copying replay tensors.

    Loaded games and their targets are immutable for the lifetime of a window.
    Changing a window requires constructing a new one. Mutable sequences passed
    directly to batch() continue to rebuild offsets on every call.
    """
    games: tuple
    cumulative: tuple
    positions: int
    eligible: tuple | None = None
    rule_windows: tuple = ()

    def draw(self, rng):
        index = rng.randrange(self.positions)
        return index if self.eligible is None else self.eligible[index]

    @classmethod
    def from_games(cls, games):
        games = tuple(games)
        cumulative, count = [], 0
        for game in games:
            count += len(game['score'])
            cumulative.append(count)
        return cls(games, tuple(cumulative), count)

    def __len__(self):
        return len(self.games)

    def __getitem__(self, index):
        return self.games[index]

    @cached_property
    def contracts(self):
        return frozenset(g.get('contract') for g in self.games)

    @cached_property
    def explicit_komi(self):
        return frozenset(g['komi'] for g in self.games if 'komi' in g)

    @cached_property
    def strata(self):
        if self.rule_windows:
            return self.rule_windows
        if not self.games or "profile" not in self.games[0]:
            return ()
        from .torus9_rules import PROFILES
        groups = [self.from_games(g for g in self if g["profile"] == key) for key in PROFILES]
        return tuple(groups) if all(groups) else ()

    def __deepcopy__(self, memo):
        # Immutable window, shared target references; never duplicate replay data.
        return self


def komi_position_counts(games, metrics, weights):
    from bisect import bisect_left
    counts = {k: {"available": 0, "after_cap": 0,
                  "sampled": sum(row["sampled_by_komi"].get(k, 0) for row in metrics)}
              for k in sorted(weights)}
    previous = 0
    for game, end in zip(games, games.cumulative):
        row = counts[str(game["komi"])]
        row["available"] += len(game["score"])
        limit = end if games.eligible is None else bisect_left(games.eligible, end)
        row["after_cap"] += limit - previous
        previous = limit
    return counts


def read_replay_shard(path, sha, *, contract=FINGERPRINT):
    path = Path(path)
    if file_sha256(path) != sha:
        raise ValueError('Replay SHA mismatch')
    raw = torch.load(path, map_location='cpu', weights_only=False)
    if raw['contract'] != contract:
        raise ValueError('Replay target contract mismatch')
    return raw


def capped_windows(windows, cap, seed, generation):
    """Limit learner support, preserving the independent board/rule samplers."""
    total = sum(window.positions for window in windows)
    if cap is None or cap >= total:
        return windows
    if type(cap) is not int or cap < len(windows) or any(not w.positions for w in windows):
        raise ValueError("replay_cap must cover every nonempty training pool")
    # Reserve one position per pool, then allocate by largest remainder.
    capacity = total - len(windows)
    shares = [(w.positions - 1) * (cap - len(windows)) for w in windows]
    quotas = [1 + share // capacity for share in shares]
    order = sorted(range(len(windows)), key=lambda i: -(shares[i] % capacity))
    for i in order[:cap - sum(quotas)]:
        quotas[i] += 1
    rng = random.Random(f"replay-cap-v1/{seed}/{generation}")
    return tuple(OrdinaryReplayWindow(w.games, w.cumulative, n,
                                      tuple(sorted(rng.sample(range(w.positions), n))))
                 for w, n in zip(windows, quotas))


def load_replay(buckets, *, split, contract=None, board=TORUS9, mix=None):
    if contract is None:
        contract = board.target_fingerprint()
    games, seen = [], set()
    targets = mix.targets if mix else {}
    for bucket in buckets:
        for ref in bucket['shards']:
            if mix:
                key = mix.shard_key(ref)
                if key not in targets:
                    raise ValueError("Unexpected board in mixed replay")
                board = mix.board(key)
                contract = targets[key]
            elif 'board_size' in ref:
                raise ValueError("Mixed replay requires board_mix")
            raw = read_replay_shard(ref['path'], ref['sha'], contract=contract)
            if 'mcts_simulations' in ref and (
                    raw['selfplay_simulations'] != ref['mcts_simulations']
                    or any(g.get('mcts_simulations') != ref['mcts_simulations'] for g in raw['games'])):
                raise ValueError('Replay shard MCTS budget mismatch')
            if 'komi' in raw and raw['komi'] != board.komi:
                raise ValueError('Replay shard komi mismatch')
            for game in raw['games']:
                if game.get('split') != split:
                    continue
                validate_game(game, contract=contract, board=board)
                if mix and mix.scheduled and game.get("komi") != board.komi:
                    raise ValueError("Scheduled replay requires explicit game komi")
                if game['actor_hash'] != raw['actor_hash']:
                    raise ValueError('Replay actor mismatch')
                if game['game_id'] in seen:
                    raise ValueError('Duplicate replay game')
                seen.add(game['game_id'])
                games.append(game)
    if not games:
        raise ValueError('Empty replay split: ' + split)
    return OrdinaryReplayWindow.from_games(games)


def board_mix(config, generation=None):
    if "board_mix" not in config.self_play:
        if "board_targets" in config.replay or "komi_schedule" in config.self_play:
            raise ValueError("Missing board_mix")
        return None
    referee = config.to_dict()["self_play"].get("referee")
    board = BoardSpec(9, 9, config.self_play["komi"])
    if referee not in (None, golden2.referee_contract(board.komi)):
        raise ValueError("Unsupported board_mix referee")
    completed = 0
    if "komi_schedule" in config.self_play:
        origin = config.extensions.get("komi_schedule_parent")
        if (type(origin) is not int or origin < 0 or config.self_play["komi_schedule"] is None
                or config.extensions.get("replay_sources") or "komi_cycle" in config.self_play):
            raise ValueError("komi_schedule requires ordinary online self-play")
        if generation is not None:
            completed = generation - origin - 1
    mix = BoardMix.parse(config.self_play["board_mix"], config.self_play["games_per_iteration"],
                         config.training["optimizer_steps_per_iteration"], referee=referee,
                         komi_mix=config.self_play.get("komi_mix"), mcts_mix=config.self_play.get("mcts_mix"),
                         komi_schedule=config.self_play.get("komi_schedule"), completed=completed,
                         komi_round=config.self_play.get("komi_round", False))
    if mix.komi_mix and (config.compatibility.get("architecture_id") not in MLV_ARCHITECTURE_IDS
                         or referee is None or (not mix.scheduled and config.execution["workers"] < len(mix.komi_mix))):
        if mix.scheduled:
            raise ValueError("komi_schedule requires V5 and Golden-2")
        raise ValueError("komi_mix requires V5, Golden-2 and one worker per komi")
    if (config.topology != TORUS9.name or config.compatibility.get("architecture_id") not in SCRATCH_ARCHITECTURE_IDS
            or config.compatibility.get("target_fingerprint") != board.target_fingerprint(referee)
            or config.compatibility.get("input_channels") != 5 or (board != TORUS9 and referee is None)
            or config.replay.get("board_targets") != mix.targets
            or config.arena.get("referee") != referee or "rules" in config.self_play
            or config.extensions.get("offline_ab_replay") or config.extensions.get("replay_budget")):
        raise ValueError("board_mix requires online Golden 5CH scratch training and matching targets")
    return mix


def single_board_search(config):
    """Plan fixed budgets without changing the ordinary single-board replay contract."""
    return BoardMix.parse({"9": 1}, config.self_play["games_per_iteration"],
                          config.training["optimizer_steps_per_iteration"],
                          referee=config.self_play.get("referee"), mcts_mix=config.self_play["mcts_mix"])


def board_windows(games, mix):
    windows = {key: OrdinaryReplayWindow.from_games(g for g in games if g["contract"] == target)
               for key, target in mix.targets.items()}
    if mix.scheduled:
        windows = {k: w for k, w in windows.items() if w}
    if not all(windows.values()) or sum(map(len, windows.values())) != len(games):
        raise ValueError("Missing or unknown board in replay split")
    return windows


BRIER_METRICS = ("brier", "brier_wdl", "brier_area")


def brier_by_condition(rows):
    """Pool held-out means by position count, independently of training quotas."""
    groups = {}
    for board, scores, count in rows:
        key = f"{board.width}@{board.komi}"
        group = groups.setdefault(key, {"positions": 0, **dict.fromkeys(BRIER_METRICS, 0.)})
        group["positions"] += count
        for metric in BRIER_METRICS:
            group[metric] += scores[metric] * count
    for group in groups.values():
        for metric in BRIER_METRICS:
            group[metric] /= group["positions"]
    return groups


def evaluate_boards(trainer, games, mix):
    if not mix:
        return trainer.evaluate(games), {}
    rows = {key: trainer.evaluate(window, board=mix.board(key))
            for key, window in board_windows(games, mix).items()}
    if not all(math.isfinite(v) for row in rows.values() for v in row.values()):
        raise FloatingPointError("Nonfinite board validation")
    if mix.scheduled:
        return {metric: sum(row[metric] for row in rows.values()) / len(rows)
                for metric in next(iter(rows.values()))}, rows
    total = sum(mix.updates.values())
    return {metric: sum(row[metric] * mix.updates[k] for k, row in rows.items()) / total
            for metric in next(iter(rows.values()))}, rows


def selfplay_capacity(compatibility, play, execution):
    """Capacity for newly compiled jobs. Older configs retain their recorded limit."""
    if (compatibility.get("architecture_id") == MLV_ARCHITECTURE_ID
            and execution.get("workers") == 16 and execution.get("device") == "cuda"
            and set(play.get("board_mix", {"9": 1})) == {"9"} and not play.get("komi_mix")):
        return 8
    return 4


def inference_settings(execution, *, workers):
    cap = execution.get("total_active_contexts")
    # Mixed waves divide the configured worker and context budget using the
    # actual worker assignment; one cohort receives its full original cap.
    total = None if cap is None else max(1, cap * workers // execution["workers"])
    return dict(total_active_contexts=total,
                inference_batch_cap=execution.get("inference_batch_cap", 64),
                inference_batch_wait_ms=execution.get("inference_batch_wait_ms", 1.0),
                prefetch_batches=execution.get("prefetch_batches", False),
                prefetch_h2d=execution.get("prefetch_h2d", False),
                overlap_delivery=execution.get("overlap_delivery", False),
                inference_device_timing=execution.get("inference_device_timing", False),
                cuda_graphs=(False if execution.get("inference_profile") == "baseline" else execution.get("cuda_graphs")))


def validate_config(config):
    from .policy_surprise import sampling_setting
    setting = sampling_setting(config.replay.get('sampling'))
    if setting['mode'] == 'policy_surprise' and not config.extensions.get('offline_ab_replay'):
        raise ValueError('policy_surprise requires an offline experiment')
    if config.compatibility.get('input_channels') not in (5, TORUS9_RULES.input_channels):
        raise ValueError('Legacy 6-channel Torus9 training is retired; use a 5CH checkpoint')
    gradient_clip = config.training.get('gradient_clip', 1.0)
    if (type(gradient_clip) not in (float, int) or
            not math.isfinite(gradient_clip) or gradient_clip <= 0):
        raise ValueError('gradient_clip must be a finite positive number')
    batch_size = config.training.get('batch_size')
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError('batch_size must be a positive integer')
    expected = {'optimizer': 'Adam', 'weight_decay': 0.0,
                'l2_sp': False}
    if any(config.training.get(k) != v for k,v in expected.items()):
        raise ValueError('Unsupported ordinary training contract')
    board = BoardSpec(**config.compatibility['board_spec']) if 'board_spec' in config.compatibility else TORUS9
    if (config.compatibility.get('input_channels') != board.input_channels
            or config.topology != board.name or config.self_play.get('komi') != board.komi
            or tuple(config.compatibility.get('observation_shape', board.observation_shape)) != board.observation_shape):
        raise ValueError('Ordinary training requires a matching topology, komi and observation')
    if config.compatibility.get('architecture_id') in MLV_ARCHITECTURE_IDS:
        multi_value.check_condition(board.width, board.komi)
        multi_value.check_condition(config.arena.get('board_size', 9), config.arena.get('komi', board.komi))
    if board.is_torus9_5ch and board != TORUS9 and (
            config.compatibility.get('architecture_id') not in KOMI_ARCHITECTURE_IDS
            or config.self_play.get('referee') != golden2.referee_contract(board.komi)):
        raise ValueError("Configurable Torus9 komi requires V4 or V5 with Golden-2")
    if board not in (TORUS9, TORUS9_RULES) and (
            config.compatibility.get('target_fingerprint') != board.target_fingerprint(config.to_dict()['self_play'].get('referee'))
            or config.extensions.get('offline_ab_replay') or config.extensions.get('replay_budget')):
        raise ValueError('Expected board-specific targets and fresh self-play')
    if board == TORUS9_RULES:
        from .torus9_rules import contract
        mode = config.self_play.get('rules')
        referee = contract(mode)
        if (config.compatibility.get('architecture_id') != RULES_ARCHITECTURE_ID
                or config.to_dict()['self_play'].get('referee') != referee
                or config.to_dict()['arena'].get('referee') != referee
                or config.compatibility.get('target_fingerprint') != board.target_fingerprint(referee)
                or config.extensions.get('offline_ab_replay') or config.extensions.get('replay_budget')
                or config.self_play['games_per_iteration'] < (4 if mode == 'mixed' else 2)):
            raise ValueError('Rule conditioning requires matching online self-play, targets and Arena')
    elif 'rules' in config.self_play:
        raise ValueError('Rule selection requires a rule-conditioned board')
    elif config.self_play.get('referee') == golden2.referee_contract(board.komi):
        referee = golden2.referee_contract(board.komi)
        if (config.arena.get('referee') != referee or config.arena.get('komi', 1.5) != board.komi
                or config.compatibility.get('target_fingerprint') != board.target_fingerprint(referee)
                or config.extensions.get('offline_ab_replay') or config.extensions.get('replay_budget')
                or config.self_play['games_per_iteration'] < 2):
            raise ValueError('Golden-2 requires matching online self-play, targets and Arena')
    elif 'referee' in config.self_play:
        from tools.arena_profiles.daoqi_referee import referee_contract
        referee = referee_contract(1.5)
        if (config.topology != 'torus9' or config.to_dict()['self_play']['referee'] != referee
                or config.compatibility.get('target_fingerprint') != target_fingerprint(referee)):
            raise ValueError('Ordinary training requires the pinned Torus9 Daoqi referee contract')
        if config.extensions.get('offline_ab_replay') or config.self_play['games_per_iteration'] < 2:
            raise ValueError('Daoqi ordinary training requires online play and at least two games')
    if int(config.replay['generations']) <= 0:
        raise ValueError('Replay window must be positive')
    mode = config.training.get("parameter_mode", "full")
    if mode not in PARAMETER_MODES or (mode != "full" and config.compatibility.get("architecture_id") not in KOMI_ARCHITECTURE_IDS):
        raise ValueError("Selective parameter_mode requires V4 or V5")
    caps = resolve_search_mode(config.self_play)
    if "mcts_mix" in config.self_play:
        if caps or config.self_play["mcts_mix"] is None or "pcr" in config.self_play or "rules" in config.self_play:
            raise ValueError("mcts_mix requires fixed self-play without PCR or rules")
        if "board_mix" not in config.self_play:
            single_board_search(config)
    if 'search_backend' in config.self_play:
        from . import gns
        if (config.self_play['search_backend'] not in (gns.PYTHON, gns.BACKEND)
                or (config.self_play.get('referee') or {}).get('id') != 'golden-2'):
            raise ValueError("Invalid self-play backend or referee")
    if type(config.self_play.get('tree_reuse', False)) is not bool:
        raise ValueError('self_play.tree_reuse must be a boolean')
    if caps is None:
        value = config.self_play.get('mcts_simulations')
        if type(value) is not int or value <= 0:
            raise ValueError('Generation budgets must be positive integers')
    for value in (config.training['optimizer_steps_per_iteration'],
                  config.self_play['games_per_iteration'],
                  config.execution['workers']):
        if type(value) is not int or value <= 0:
            raise ValueError('Generation budgets must be positive integers')
    if config.extensions.get('training_driver') != SCHEMA:
        raise ValueError('Missing ordinary 5CH driver selection')
    # The shared 5CH adapter owns these fixed search/execution semantics;
    # refuse unsupported overrides instead of silently ignoring a run setting.
    search = {'cpuct': 1.25, 'fpu': 0., 'dirichlet_alpha': .11,
              'dirichlet_epsilon': .25, 'watchdog': 500, 'root_noise': True,
              'resign': False, 'temperature_until_ply': 8, 'temperature_after': 0.}
    from .inference_queue import validate_execution_resources
    validate_execution_resources(config.execution)
    if any(config.self_play.get(k, v) != v for k, v in search.items()):
        raise ValueError('Unsupported 5CH search/execution override')
    mix = board_mix(config)
    cap = config.replay.get("cap")
    if cap is not None:
        pools = len(mix.games) if mix else (2 if config.self_play.get("rules") == "mixed" else 1)
        if type(cap) is not int or cap < pools:
            raise ValueError(f"replay_cap must be an integer >= {pools} or null")
        if (config.extensions.get("policy_surprise_spec") or config.extensions.get("replay_budget")
                or (config.replay.get("sampling") or {}).get("mode") == "policy_surprise"):
            raise ValueError("replay_cap requires uniform sampling without full-window diagnostics")
    if config.training.get('lr_scheduler') is not None:
        raise ValueError('Ordinary block requires a fixed LR')
    return board


def rule_game_counts(records, games, profiles):
    from .state import PASS
    counts = {}
    for key in profiles:
        rows = [r for r in records if r.start_state["profile"] == key]
        traces = [r.final_action_trace for r in rows]
        after = [next((len(t) - i - 1 for i in range(1, len(t))
                       if t[i - 1] == t[i] == PASS), 0) for t in traces]
        counts[key] = {
            "games": len(rows),
            "moves": sum(map(len, traces)),
            "passes": sum(t.count(PASS) for t in traces),
            "moves_after_first_double_pass": sum(after),
            "first_encore_moves": sum(g["phase_moves"][1] for g in games if g["profile"] == key),
            "second_encore_moves": sum(g["phase_moves"][2] for g in games if g["profile"] == key),
            "no_result": sum(r.technical_termination == "NO_RESULT" for r in rows),
            "move_limit": sum(r.technical_termination == "TRUNCATED_MOVE_LIMIT" for r in rows),
            "train_games": sum(g["profile"] == key and g["split"] == "train" for g in games),
        }
    return counts


def evaluate_rules(trainer, validation, profiles):
    results = {}
    for key in profiles:
        group = [g for g in validation if g["profile"] == key]
        if not group:
            raise ValueError(f"No validation games for {key}")
        results[key] = trainer.evaluate(group)
        if not all(math.isfinite(v) for v in results[key].values()):
            raise FloatingPointError(f"Nonfinite validation for {key}")
    return results


def publish_selfplay_shard(path, result, model, cfg, caps, *, expected, generation,
                           offset, number, games_count, mark, heldout_ids=(), new_validation=False):
    """Publish one production shard, including its raw games and durable identity."""
    identity_path = path.with_suffix('.identity.json')
    referee = cfg.to_dict()['self_play'].get('referee') if 'referee' in cfg.self_play else None
    board = model.board
    if 'komi_mix' in cfg.self_play or 'komi_schedule' in cfg.self_play:
        referee = golden2.referee_contract(board.komi)
    contract = board.target_fingerprint(referee)
    if any(getattr(record, 'referee', None) != referee for record in result.records):
        raise ValueError('Mixed referee contracts in self-play results')
    search = {'mcts_simulations': expected['mcts_simulations']} if 'mcts_mix' in cfg.self_play else {}
    raw_path = path.with_suffix('.games.jsonl.gz')
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = raw_path.with_suffix('.tmp')
    with temporary.open("wb") as raw:
        with gzip.open(raw, 'wt', encoding='utf-8') as stream:
            for game in result.records:
                stream.write(json.dumps({**game.to_dict(), **search})+'\n')
        raw.flush()
        os.fsync(raw.fileno())
    os.replace(temporary,raw_path)
    mixed = 'board_mix' in cfg.self_play
    games = []
    for i, record in enumerate(result.records):
        mark('target-build', offset+i,games_count)
        if board == TORUS9_RULES and record.technical_termination == 'NO_RESULT':
            continue
        if (mixed or referee is not None) and record.technical_termination == 'TRUNCATED_MOVE_LIMIT':
            continue
        game = game_targets(record, board=board)
        if game is None:
            continue
        if model.architecture_id in MLV_ARCHITECTURE_IDS:
            game['komi'] = board.komi
        game.update(search)
        game['split'] = 'validation' if game['game_id'] in heldout_ids else 'train'
        validate_game(game, contract=contract, board=board)
        games.append(game)
    if new_validation:
        # With one game per budget the remaining shards supply training.
        minimum = 1 if search else 2
        if len(games) < minimum:
            raise ValueError(f'First validation shard needs at least {minimum} game(s) with learner targets')
        groups = [games]
        if board == TORUS9_RULES:
            groups = [[g for g in games if g['profile'] == key] for key in referee['profiles']]
        for group in groups:
            if len(group) < minimum:
                raise ValueError('Need train and validation games for each rules profile')
            cap, divisor = (16, 4) if board == TORUS9_RULES else (8, 8)
            for game in group[:max(1, min(cap, len(group) // divisor))]:
                game['split'] = 'validation'
    if len(result.records) != number:
        raise ValueError('Incomplete self-play batch')
    save_torch(path, {'contract': contract, 'actor_hash': model_hash(model),
        **({'komi': board.komi} if model.architecture_id in MLV_ARCHITECTURE_IDS else {}),
        'games': games, 'raw_games_sha': file_sha256(raw_path), 'generation': generation,
        'selfplay_simulations': None if caps else expected.get('mcts_simulations', cfg.self_play['mcts_simulations']),
        **({'search_mode': 'pcr', 'pcr': dict(cfg.self_play['pcr'])} if caps else {})})
    shard = {'path': str(path), 'sha': file_sha256(path), 'games': number, **search}
    if 'komi_mix' in cfg.self_play or 'komi_schedule' in cfg.self_play:
        shard['komi'] = board.komi
    if mixed:
        shard.update(board_size=str(board.width), train_games=sum(g['split'] == 'train' for g in games),
                     truncated=sum(r.technical_termination == 'TRUNCATED_MOVE_LIMIT' for r in result.records))
    telemetry = dict(result.telemetry)
    if board == TORUS9_RULES:
        shard["rules"] = rule_game_counts(result.records, games, referee["profiles"])
        telemetry["rules"] = shard["rules"]
    pcr_telemetry = position_telemetry(result.records, caps) if caps else {}
    if caps:
        excluded = sum(p.training_eligible for record in result.records
                       if (mixed or referee is not None) and record.technical_termination is not None for p in record.positions)
        if pcr_telemetry['training_positions'] - excluded != sum(len(g['score']) for g in games):
            raise ValueError('PCR learner position count drift')
        if mixed or referee is not None or heldout_ids or new_validation:
            heldout = sum(len(g['score']) for g in games if g['split'] == 'validation')
            pcr_telemetry['validation_positions'] = heldout
            pcr_telemetry['training_positions'] -= excluded + heldout
    telemetry.update(pcr_telemetry)
    atomic_write_json(path.with_suffix('.telemetry.json'), telemetry)
    atomic_write_json(identity_path, {'request': expected, 'shard': shard,
        **({'pcr_telemetry': pcr_telemetry} if caps else {})}, strict=True)
    return shard, pcr_telemetry


def run_generation(resolved):
    from .orchestrator_v2.execution_permit import require_engine_execution
    from .orchestrator_v2.generation_runner import GenerationExecutionResult
    from .orchestrator_v2.pause import GenerationPaused, PausePaths, Snapshot
    cfg = resolved.effective_config.config
    require_engine_execution(__name__, action='training', topology=cfg.topology)
    board = validate_config(cfg)
    mix = board_mix(cfg, resolved.generation)
    scheduled = mix is not None and mix.scheduled
    search_plan = mix or (single_board_search(cfg) if "mcts_mix" in cfg.self_play else None)
    if resolved.output_lineage.topology != board.name or resolved.parent_checkpoint.ref.topology != board.name:
        raise ValueError('Generation topology mismatch')
    budget = cfg.to_dict()['extensions'].get('replay_budget')
    if budget:
        from .orchestrator_v2.replay_budget import parameters, frozen_split, read_snapshot, save_snapshot, publish_snapshots
        budget = parameters(dict(budget), cfg.training['optimizer_steps_per_iteration'])
    if resolved.execution_overrides:
        raise ValueError('5CH execution overrides are not supported')
    caps = resolve_search_mode(cfg.self_play)
    referee = cfg.to_dict()['self_play'].get('referee') if 'referee' in cfg.self_play else None
    contract = board.target_fingerprint(referee)
    referee_options = {}
    if board == TORUS9_RULES:
        from .torus9_rules import prepare
        referee_options = {'referee': referee, 'daoqi_oracle': prepare(referee['mode'])}
    elif referee == golden2.referee_contract(board.komi):
        referee_options = {'referee': referee}
    elif referee is not None:
        from tools.arena_profiles.daoqi_referee import prepare_oracle
        oracle, actual = prepare_oracle(cfg.self_play['komi'])
        if any(actual.get(key) != value for key, value in referee.items()):
            raise ValueError('Prepared Daoqi referee differs from the pinned training contract')
        referee_options = {'referee': referee, 'daoqi_oracle': str(oracle)}
    from .orchestrator_v2.offline_replay import iteration_input
    offline = iteration_input(cfg, resolved.generation)
    root, generation = resolved.output_lineage.root, resolved.generation
    pause = PausePaths(root)
    parent = resolved.parent_checkpoint
    if file_sha256(parent.path) != parent.ref.sha256:
        raise ValueError('Parent checkpoint SHA mismatch')
    seed = int(cfg.execution['training_master_seed'])
    device = str(cfg.execution['device'])
    torch.set_num_threads(1)
    offline_seed_override = cfg.extensions.get('offline_training_seed_override') is True
    offline_rows = cfg.extensions.get('offline_ab_replay', ())
    first_offline_generation = min((int(row['generation']) for row in offline_rows), default=None)
    # Only the first candidate starts from a checkpoint saved with the old seed.
    allow_seed_change = offline_seed_override and generation == first_offline_generation
    if cfg.extensions.get("online_seed_override") is True and offline is None:
        allow_seed_change = parent.ref.lineage_id != root.name
    load_seed = seed
    if allow_seed_change and "scratch_parent" in cfg.extensions:
        load_seed = parent.effective_config.config.training["training_seed"]
    trainer = OrdinaryTrainer(parent.path, learning_rate=cfg.training['learning_rate'],
                               parameter_mode=cfg.training.get('parameter_mode', 'full'),
                               gradient_clip=cfg.training.get('gradient_clip', 1.0),
                               batch_size=cfg.training['batch_size'],
                               seed=load_seed, device=device, replay_sampling=cfg.replay.get("sampling"),
                               allow_seed_change=allow_seed_change,
                               transfer_to=board if cfg.compatibility.get('architecture_id') in KOMI_ARCHITECTURE_IDS else None,
                               allow_size_s0=mix is not None and 'scratch_parent' in cfg.extensions)
    if (parent.ref.lineage_id == root.name and
            trainer.parent_metadata.get('parameter_mode', 'full') != trainer.parameter_mode):
        raise ValueError('Resume parameter_mode mismatch')
    if cfg.training.get('trainable_parameters', trainer.trainable_parameters) != trainer.trainable_parameters:
        raise ValueError('Configured trainable parameter count differs from model')
    trainer.seed = seed
    raw_parent = torch.load(parent.path, map_location='cpu', weights_only=True)
    if board == TORUS9_RULES:
        trainer.enable_rule_inputs()
    if trainer.model.board != board:
        raise ValueError('Generation requires a matching checkpoint board')
    parent_contract = raw_parent['metadata']['target_fingerprint']
    if (mix or cfg.compatibility.get('architecture_id') in KOMI_ARCHITECTURE_IDS) and (
            trainer.model.architecture_id != cfg.compatibility['architecture_id']):
        raise ValueError('Generation requires the configured scratch architecture')
    meta = raw_parent['metadata']
    komi_change = (trainer.model.architecture_id in KOMI_ARCHITECTURE_IDS
                   and meta['komi'] != board.komi and parent.ref.lineage_id != root.name
                   and referee == golden2.referee_contract(board.komi)
                   and meta.get('referee') == golden2.referee_contract(meta['komi']))
    if (mix and mix.komi_mix and parent.ref.lineage_id != root.name
            and 'optimizer_step' not in meta and (komi_change or meta.get('board_targets') != mix.targets)):
        # A new set of conditions starts with fresh train and validation splits.
        buckets, validation_buckets = [], []
    elif komi_change:
        if set(meta.get('board_targets', {})) != set(mix.games if mix else ()):
            raise ValueError('Changing komi requires the same board sizes')
        # Fresh lineage: retain the optimizer, never reuse labels from another komi.
        buckets, validation_buckets = [], []
    elif 'optimizer_step' not in raw_parent['metadata'] and (
            raw_parent['metadata'].get('board_targets') != (mix.targets if mix else None)):
        raise ValueError('Parent board mix differs from requested replay')
    elif 'optimizer_step' in raw_parent['metadata']:
        declared = cfg.to_dict()['extensions'].get('scratch_parent')
        if declared is not None and declared != parent.ref.to_dict():
            raise ValueError('Scratch parent identity mismatch')
        # Offline partitions are never eligible as online training or validation.
        buckets, validation_buckets = [], []
    elif referee is not None:
        compatible = parent_contract == contract and raw_parent['metadata'].get('referee') == referee
        if not compatible and (parent.ref.lineage_id == root.name
                               or (board != TORUS9_RULES and parent_contract != FINGERPRINT)):
            raise ValueError('Incompatible Daoqi or Golden-2 parent replay contract')
        buckets = raw_parent['replay_buckets'] if compatible else []
        validation_buckets = raw_parent['validation_buckets'] if compatible else []
    elif parent_contract != contract:
        raise ValueError('Golden training cannot consume Daoqi replay')
    elif raw_parent['metadata'].get('ordinary_schema') == SCHEMA:
        buckets = raw_parent['replay_buckets']
    else:
        if parent.ref.to_dict() != cfg.extensions['adaptation_parent']:
            raise ValueError('Adaptation parent identity mismatch')
        buckets = cfg.to_dict()['extensions']['initial_replay_buckets']
        if {s['sha'] for b in buckets for s in b['shards']} != set(raw_parent['metadata']['replay_ids']):
            raise ValueError('Adaptation replay differs from parent checkpoint')
    if referee is None and 'optimizer_step' not in raw_parent['metadata']:
        validation_buckets = raw_parent.get('validation_buckets', cfg.to_dict()['extensions'].get('validation_buckets'))
        if validation_buckets is None:
            raise ValueError('Missing historical validation buckets')
    new_validation = not validation_buckets
    if scheduled:
        seen_validation_keys = {mix.shard_key(shard) for bucket in validation_buckets for shard in bucket["shards"]}
        missing_validation_keys = set(mix.games) - seen_validation_keys
        new_validation = bool(missing_validation_keys)
    if new_validation and (offline is not None or cfg.self_play['games_per_iteration'] < 2):
        raise ValueError('A new validation split requires at least two fresh self-play games')
    validation = None if new_validation else load_replay(validation_buckets, split='validation', contract=contract, board=board, mix=mix)
    # Validate inherited data before allocating self-play workers.
    if buckets:
        inherited = load_replay(buckets, split='train', contract=contract, board=board, mix=mix)
        if mix:
            board_windows(inherited, mix)
        if validation is not None and {g['game_id'] for g in inherited} & {g['game_id'] for g in validation}:
            raise ValueError('Validation leaked into replay')
        del inherited
    del raw_parent
    if not new_validation:
        baseline, baseline_boards = evaluate_boards(trainer, validation, mix)
    heartbeat = Path(os.environ.get('AZ_DRIVER_HEARTBEAT_PATH', root / 'runtime' / 'heartbeats' / f'generation-{generation:04d}.json'))
    heartbeat_writer = TrainingHeartbeat(heartbeat, generation)
    mark = heartbeat_writer.mark
    heartbeat_writer.start()
    pause_signal = None
    try:
        if offline is None:
            pause_signal = pause.open_signal()
        # A fresh generation has no snapshot manifests. Probe once at startup
        # so normal shards and optimizer updates never perform recovery I/O.
        recovering = pause_signal is not None and pause.snapshot(generation, "").is_dir()
        fresh_shards = []
        shard_telemetry = []
        games_count = int(cfg.self_play['games_per_iteration'])
        heldout_ids = set()
        if budget:
            if offline is not None:
                raise ValueError('replay_budget requires fresh self-play')
            heldout_ids = frozen_split(root, generation, games_count, budget)
        if offline is None:
            waves = search_plan.waves() if search_plan else (
                [(i, min(128, games_count-i), board, i == 0)] for i in range(0, games_count, 128))
            validation_shards = []

            def shard_identity(item):
                offset, number, play_board, first = item
                path = root / 'replay' / f'g{generation:04d}-{offset:04d}.pt'
                identity_path = path.with_suffix('.identity.json')
                expected = {'parent': parent.ref.to_dict(), 'config': cfg.fingerprint,
                            'generation': generation, 'offset': offset, 'games': number}
                if search_plan and search_plan.mcts_mix:
                    expected['mcts_simulations'] = search_plan.shard_budgets[offset]
                if mix:
                    expected['board_size'] = str(play_board.width)
                    if mix.komi_mix:
                        expected['komi'] = play_board.komi
                return path, identity_path, expected

            def load_shard(item):
                path, identity_path, expected = shard_identity(item)
                if identity_path.exists():
                    saved = json.loads(identity_path.read_text())
                    if saved['request'] != expected or file_sha256(path) != saved['shard']['sha']:
                        raise ValueError('Saved self-play shard identity mismatch')
                    return saved['shard'], saved.get('pcr_telemetry')

            def publish_shard(item, result, actor, report=mark):
                offset, number, play_board, first = item
                path, _, expected = shard_identity(item)
                return publish_selfplay_shard(
                    path, result, actor, cfg, caps, expected=expected, generation=generation,
                    offset=offset, number=number, games_count=games_count, mark=report,
                    heldout_ids=heldout_ids, new_validation=(new_validation and first and
                        (not scheduled or f"{play_board.width}@{play_board.komi}" in missing_validation_keys)))

            def play_shard(item, workers):
                if (saved := load_shard(item)) is not None:
                    return saved
                offset, number, play_board, _ = item
                _, _, expected = shard_identity(item)
                def shard_snapshot():
                    return Snapshot(pause.snapshot(generation, f"selfplay-{offset:04d}"), expected)
                if pause_signal is not None and pause_signal[0] and not recovering:
                    raise GenerationPaused({"stage": "selfplay", "completed_games": offset, "saved_games": 0})
                mark('selfplay', offset, games_count)
                actor = actors[play_board]
                result = generate_shard(selfplay, trainer.model, actor, play=cfg.self_play,
                    checkpoint=parent.path, run_id=root.name, generation=generation, number=number,
                    seed=int(cfg.execution['selfplay_master_seed']), device=device, workers=workers,
                    active_games_per_worker=cfg.execution.get("active_games_per_worker", 4),
                    **inference_settings(cfg.execution, workers=workers),
                    pause_signal=pause_signal, snapshot_factory=shard_snapshot, recovering=recovering,
                    offset=offset, referee_options=referee_options, budget=expected.get("mcts_simulations"),
                    progress=lambda d,n: mark('selfplay',offset+d,games_count))
                return publish_shard(item, result, actor)

            def play_cohort(items, workers):
                from concurrent.futures import ThreadPoolExecutor
                from .selfplay_engine import CooperativeSelfPlayResult
                from .orchestrator_v2._ordinary_replay_spool import OrdinaryReplaySpool

                offset, _, play_board, _ = items[0]
                actor = actors[play_board]
                _, _, expected = shard_identity(items[0])
                request = {**expected, 'cohort': [[item[0], item[1]] for item in items]}
                seed = int(cfg.execution['selfplay_master_seed'])
                spool = OrdinaryReplaySpool(root / 'replay' / '.ordinary-staging' / f'g{generation:04d}-{offset:04d}',
                    request=request, run_id=root.name, generation=generation, master_seed=seed, board=play_board)
                results = {}
                missing = {}
                committed = set()
                by_id = {}
                staged = {}
                for item in items:
                    start, count, _, _ = item
                    indices = range(start, start + count)
                    if (saved := load_shard(item)) is not None:
                        results[start] = saved
                        committed.update(spool.identity(i) for i in indices)
                        spool.discard(indices)
                        continue
                    missing[start] = (item, indices)
                    staged[start] = 0
                    for i in indices:
                        key = spool.identity(i)
                        if spool.read(i) is not None:
                            committed.add(key)
                            staged[start] += 1
                        else:
                            by_id[key] = (start, i)
                if missing:
                    pending_write = None
                    durable_ids = set()

                    def snapshot():
                        return Snapshot(pause.snapshot(generation, f"selfplay-{offset:04d}"), request)

                    def write(start):
                        item, indices = missing[start]
                        records = []
                        for index in indices:
                            record = spool.read(index)
                            if record is None:
                                raise RuntimeError('Ordinary self-play spool has missing game')
                            records.append(record)
                        result = CooperativeSelfPlayResult(tuple(sorted(records, key=lambda r: r.game_id)), {})
                        saved = publish_shard(item, result, actor, report=lambda *args: None)
                        spool.discard(indices)
                        return saved

                    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="replay-shard") as writer:
                        def collect_write(wait=False):
                            nonlocal pending_write
                            if pending_write is not None:
                                key, future = pending_write
                                if wait or future.done():
                                    results[key] = future.result()
                                    pending_write = None

                        def submit_ready(start):
                            nonlocal pending_write
                            collect_write(wait=True)
                            pending_write = start, writer.submit(write, start)

                        def release_committed_ids():
                            collect_write()
                            released = tuple(durable_ids)
                            durable_ids.clear()
                            return released

                        def completed(record, active):
                            where = by_id.pop(record.game_id, None)
                            if where is None:
                                return
                            start, index = where
                            simulations = expected.get('mcts_simulations')
                            if simulations is not None and any(
                                    p.search_mode != 'fixed' or p.search_simulations != simulations
                                    or not p.training_eligible for p in record.positions):
                                raise ValueError('Fixed MCTS budget or position eligibility mismatch')
                            spool.save(index, record)
                            durable_ids.add(record.game_id)
                            staged[start] += 1
                            if staged[start] == len(missing[start][1]):
                                submit_ready(start)

                        for start in missing:
                            if staged[start] == len(missing[start][1]):
                                submit_ready(start)

                        indices = [index for _, index in by_id.values()]
                        result = None
                        try:
                            if indices:
                                result = generate_shard(selfplay, trainer.model, actor, play=cfg.self_play,
                                    checkpoint=parent.path, run_id=root.name, generation=generation,
                                    number=len(indices), game_indices=indices, offset=offset, seed=seed,
                                    device=device, workers=workers,
                                    active_games_per_worker=cfg.execution.get("active_games_per_worker", 4),
                                    **inference_settings(cfg.execution, workers=workers),
                                    pause_signal=pause_signal, snapshot_factory=snapshot, recovering=recovering,
                                    referee_options=referee_options, budget=expected.get('mcts_simulations'),
                                    on_record=completed, committed_game_ids=committed,
                                    release_committed_ids=release_committed_ids,
                                    progress=lambda d,n: mark('selfplay',offset+d+len(committed),games_count))
                                for record in result.records:
                                    completed(record, 0)
                        finally:
                            collect_write(wait=True)
                    if by_id:
                        raise RuntimeError('Continuous self-play did not complete every requested game')
                    if result is not None:
                        atomic_write_json(root / 'replay' / f'g{generation:04d}-{offset:04d}.cohort-telemetry.json',
                                          result.telemetry)
                return [results[item[0]] for item in items]

            from .orchestrator_v2.board_mix import training_batches
            for is_cohort, wave in training_batches(
                    waves, search_plan, cfg.execution.get('continuous_selfplay_queue', False)):
                if is_cohort:
                    grouped_waves = wave
                    lanes = list(zip(*grouped_waves))
                    actors = {lane[0][2]: trainer.board_model(lane[0][2]) for lane in lanes}
                    lane_results = run_wave(play_cohort, lanes, int(cfg.execution['workers']))
                    by_offset = {item[0]: result for lane, results in zip(lanes, lane_results)
                                 for item, result in zip(lane, results)}
                    wave = [item for group in grouped_waves for item in group]
                    results = [by_offset[item[0]] for item in wave]
                else:
                    # Preserve the existing multi-condition wave allocation.
                    actors = {item[2]: trainer.board_model(item[2]) for item in wave}
                    results = run_wave(play_shard, wave, int(cfg.execution['workers']))
                for (_, _, _, first), (shard, telemetry) in zip(wave, results):
                    if first and (not scheduled or mix.shard_key(shard) in missing_validation_keys):
                        validation_shards.append(len(fresh_shards))
                    fresh_shards.append(shard)
                    if caps:
                        shard_telemetry.append(telemetry)
        else:
            # Offline experiment inputs are immutable external references. No
            # self-play adapter is called and no source artifact is rewritten.
            fresh_shards = list(offline['fresh_bucket']['shards'])
            games_count = 0
        fresh_path = root / 'replay' / f'iter-{generation:02d}-fresh.json'
        fresh_bucket = {'generation': generation, 'shards': fresh_shards}
        if new_validation:
            validation_buckets = [*validation_buckets, {'generation': generation,
                                  'shards': [fresh_shards[i] for i in validation_shards]}]
            validation = load_replay(validation_buckets, split='validation', contract=contract, board=board, mix=mix)
            baseline, baseline_boards = evaluate_boards(trainer, validation, mix)
        atomic_write_json(fresh_path, fresh_bucket)
        buckets = (offline['buckets'] if offline is not None else
                   (list(buckets)+[fresh_bucket])[-int(cfg.replay['generations']):])
        games = load_replay(buckets, split='train', contract=contract, board=board, mix=mix)
        if {g['game_id'] for g in games} & {g['game_id'] for g in validation}:
            raise ValueError('Validation leaked into training')
        if mix:
            if not scheduled:
                windows = board_windows(games, mix)
                schedule = list(mix.schedule())
            fresh_stats = {}
            for key, count in mix.games.items():
                shards = [s for s in fresh_shards if mix.shard_key(s) == key]
                stats = {k: sum(s[k] for s in shards) for k in ('games', 'train_games', 'truncated')}
                if stats['games'] != count or not stats['train_games']:
                    raise ValueError(f"Missing fresh training games for board {key}")
                fresh_stats[key] = stats
        if board == TORUS9_RULES:
            profiles = referee["profiles"]
            fresh_stats = {}
            for key in profiles:
                rows = [s["rules"][key] for s in fresh_shards]
                totals = {name: sum(row[name] for row in rows) for name in rows[0]}
                if not totals["train_games"]:
                    raise ValueError(f"No usable fresh training games for {key}")
                totals["mean_moves"] = totals["moves"] / totals["games"]
                fresh_stats[key] = totals
            baseline_rules = evaluate_rules(trainer, validation, profiles)
        available = games.positions
        cap = cfg.replay.get("cap")
        if cap is not None:
            if mix and not scheduled:
                keys = sorted(windows)
                limited = capped_windows([windows[k] for k in keys], cap, seed, generation)
                windows = dict(zip(keys, limited))
            elif games.strata:
                limited = capped_windows(games.strata, cap, seed, generation)
                games = OrdinaryReplayWindow(games.games, games.cumulative, sum(w.positions for w in limited),
                                             rule_windows=limited)
            else:
                games, = capped_windows((games,), cap, seed, generation)
        rolling_path = root / 'replay' / f'rolling-after-{generation:02d}.jsonl'
        atomic_write_text(rolling_path, ''.join(json.dumps(b,sort_keys=True)+'\n' for b in buckets))
        if cfg.extensions.get('policy_surprise_spec') is not None:
            from .policy_surprise import load_cache, SamplingTelemetry
            spec = cfg.to_dict()['extensions']['policy_surprise_spec']
            cache_ref = cfg.to_dict()['extensions']['policy_surprise_cache']
            evidence = load_cache(cache_ref, spec)
            # Both arms measure the same historical surprises; uniform draws stay intact.
            trainer.sampling_telemetry = SamplingTelemetry(games, evidence, cache_ref, spec['weight'], trainer.replay_sampling['mode'])
        updates = int(cfg.training['optimizer_steps_per_iteration'])
        sources = cfg.to_dict()["extensions"].get("replay_sources")
        panels = {}
        if sources:
            from .orchestrator_v2 import replay_sources
            if trainer.model.architecture_id not in MLV_ARCHITECTURE_IDS or offline or budget:
                raise ValueError("Independent replay requires online V5")
            panels = replay_sources.load_sources(sources, root.parents[2], games, validation,
                                                 cache=root / "runtime/replay-index", mark=mark)
            source_schedule = replay_sources.schedule(sources, updates, mix)
            panel_metrics = {
                name: {"baseline_validation": trainer.evaluate(held, board=view),
                       "training_games": len(window), "validation_games": len(held),
                       "positions": window.positions, "contract": window[0]["contract"]}
                for name, (view, window, held) in panels.items()}
        metrics = []
        start_update = 0
        evaluations = {}
        origin_update = trainer.update
        if budget:
            holdout = load_replay([fresh_bucket], split='validation')
            actual_heldout = {g['game_id'] for g in holdout}
            if not actual_heldout <= heldout_ids or actual_heldout & {g['game_id'] for g in games}:
                raise ValueError('Whole-game holdout leaked or changed')
            present = [u for u in budget['snapshots'] if (root/'snapshots'/f'u{u}').exists()]
            if present != budget['snapshots'][:len(present)]:
                raise ValueError('Replay-budget snapshots contain a gap')
            for update in budget['snapshots']:
                path = root/'snapshots'/f'u{update}'
                if not path.exists():
                    break
                evidence = read_snapshot(path)
                if (evidence['parent'] != parent.ref.to_dict() or evidence['config'] != cfg.fingerprint
                        or evidence['update'] != update or evidence['ordinary_update'] != origin_update + update):
                    raise ValueError('Snapshot resume identity mismatch')
                trainer = OrdinaryTrainer(path/'checkpoint.pt', learning_rate=cfg.training['learning_rate'],
                    gradient_clip=cfg.training.get('gradient_clip', 1.0), batch_size=cfg.training['batch_size'],
                    seed=seed, device=device)
                if trainer.update != origin_update + update:
                    raise ValueError('Snapshot resume Adam clock mismatch')
                start_update, metrics, evaluations = update, evidence['metrics'], evidence['evaluations']
            if not start_update:
                evaluations['0'] = {'heldout_fresh': trainer.evaluate(holdout),
                                     'historical_validation': baseline, 'train_window': trainer.evaluate(games)}
            atomic_write_json(root/'training'/'replay-budget-data.json', {
                'planned_holdout_games': len(heldout_ids), 'actual_holdout_games': len(actual_heldout),
                'holdout_positions': holdout.positions, 'training_positions': games.positions,
                'fresh_generation': generation, 'holdout_game_ids': sorted(actual_heldout),
                'sampling': 'uniform-over-positions', 'validation_sampling': '32 fixed batches per panel'})

        if device.startswith('cuda'):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        elapsed = 0.
        def training_snapshot():
            return Snapshot(pause.snapshot(generation, "training"), {
                "parent": parent.ref.to_dict(), "config": cfg.fingerprint, "generation": generation,
                "replay": buckets,
            })

        if recovering:
            saved = training_snapshot().load(lambda stream: torch.load(stream, map_location="cpu", weights_only=True))
            if saved is not None:
                metrics, elapsed = saved["metrics"], saved["elapsed"]
                if saved["update"] != origin_update + len(metrics) or not start_update <= len(metrics) <= updates:
                    raise ValueError("pause snapshot optimizer clock mismatch")
                trainer.model.load_state_dict(saved["model"], strict=True)
                trainer.optimizer.load_state_dict(saved["optimizer"])
                trainer.update = saved["update"]
                trainer.validate_clocks()
                del saved
        training_started = time.perf_counter()
        for i in range(len(metrics), updates):
            if pause_signal is not None and pause_signal[0]:
                elapsed += time.perf_counter() - training_started
                snapshot = training_snapshot()
                snapshot.save(lambda stream: torch.save({
                    "model": trainer.model.state_dict(), "optimizer": trainer.optimizer.state_dict(),
                    "update": trainer.update, "metrics": metrics, "elapsed": elapsed,
                }, stream))
                raise GenerationPaused({"stage": "training", "completed_games": games_count,
                                        "saved_games": 0, "updates": i, "snapshot": snapshot.reference()})
            if sources:
                name, key = source_schedule[i]
                if name == "online":
                    view, window = (mix.board(key), windows[key]) if mix else (board, games)
                else:
                    view, window, _ = panels[name]
                    window = window.for_update(trainer.seed, trainer.update + 1)
                metrics.append({**trainer.step(window, board=view), "source": name,
                                "board_size": key or str(view.width), "komi": view.komi})
            elif scheduled:
                metrics.append(trainer.step(games, komi_plan=mix))
            elif mix:
                key = schedule[i]
                metrics.append({**trainer.step(windows[key], board=mix.board(key)), "board_size": key})
            else:
                metrics.append(trainer.step(games))
            mark('training',i+1,updates)
            if budget and i+1 in budget['snapshots']:
                evaluations[str(i+1)] = {'heldout_fresh': trainer.evaluate(holdout),
                    'historical_validation': trainer.evaluate(validation), 'train_window': trainer.evaluate(games)}
                saved = save_snapshot(trainer, root, i+1, cfg, parent, buckets, metrics, evaluations)
                checked = OrdinaryTrainer(saved/'checkpoint.pt', learning_rate=cfg.training['learning_rate'],
                    gradient_clip=cfg.training.get('gradient_clip', 1.0), batch_size=cfg.training['batch_size'],
                    seed=seed, device='cpu')
                if model_hash(checked.model) != model_hash(trainer.model):
                    raise ValueError('Budget snapshot reload changed model')
                for name, parameter in trainer.model.named_parameters():
                    restored = dict(checked.model.named_parameters())[name]
                    for key in ('step', 'exp_avg', 'exp_avg_sq'):
                        if not torch.equal(trainer.optimizer.state[parameter][key].cpu(), checked.optimizer.state[restored][key].cpu()):
                            raise ValueError('Budget snapshot reload changed Adam')
                del checked

        if device.startswith('cuda'):
            torch.cuda.synchronize()
        training_wall = elapsed + time.perf_counter() - training_started
        performance = {'training_wall_time_sec': training_wall,
                       'training_minutes': training_wall / 60,
                       'optimizer_updates_per_sec': (updates-start_update) / training_wall,
                       'samples_per_sec': (updates-start_update) * trainer.batch_size / training_wall,
                       'processed_samples': updates * trainer.batch_size,
                       'peak_allocated_vram_bytes': torch.cuda.max_memory_allocated() if device.startswith('cuda') else None,
                       'peak_reserved_vram_bytes': torch.cuda.max_memory_reserved() if device.startswith('cuda') else None}
        if offline is None:
            from .inference_queue import inference_selection, graph_facts
            cohort_paths = list((root / "replay").glob(f"g{generation:04d}-*.cohort-telemetry.json"))
            per_shard_paths = list((root / "replay").glob(f"g{generation:04d}-*.telemetry.json"))
            # Streamed shard reports have targets/PCR counts but no shared
            # engine counters; aggregate each cohort exactly once.
            counts = graph_facts(row for path in cohort_paths + per_shard_paths
                                 for row in json.loads(path.read_text()).get("cuda_graph_outcomes_by_rows", {}).values())
            requested_contexts = cfg.execution.get("total_active_contexts",
                cfg.execution["workers"] * cfg.execution.get("active_games_per_worker", 4))
            performance["inference"] = inference_selection(cfg.execution, mode="selfplay",
                contexts=requested_contexts, batch_cap=cfg.execution.get("inference_batch_cap", 64),
                observed_graph=counts)
        result_validation, validation_boards = evaluate_boards(trainer, validation, mix)
        if not all(math.isfinite(v) for v in result_validation.values()):
            raise FloatingPointError('Nonfinite validation')
        if board == TORUS9_RULES:
            validation_rules = evaluate_rules(trainer, validation, profiles)
        checkpoint_path = root / 'checkpoints' / f'M{generation}.pt'
        trainer.save(checkpoint_path, config_hash=cfg.fingerprint, parent=parent.ref.to_dict(),
                     replay_buckets=buckets, referee=referee, validation_buckets=validation_buckets,
                     board_targets=mix.targets if mix else None)
        reloaded = OrdinaryTrainer(checkpoint_path, learning_rate=cfg.training['learning_rate'],
                                   gradient_clip=cfg.training.get('gradient_clip', 1.0),
                                   batch_size=cfg.training['batch_size'],
                                   seed=seed, device='cpu')
        if model_hash(reloaded.model) != model_hash(trainer.model):
            raise ValueError('Checkpoint reload changed model')
        for name,p in trainer.model.named_parameters():
            q = dict(reloaded.model.named_parameters())[name]
            for key in ('step','exp_avg','exp_avg_sq'):
                if not torch.equal(trainer.optimizer.state[p][key].cpu(),reloaded.optimizer.state[q][key].cpu()):
                    raise ValueError('Checkpoint reload changed Adam state')
        training_path = root / 'training' / f'iter-{generation:02d}.json'
        mean_losses = {key: sum(row['losses'][key] for row in metrics) / updates
                       for key in metrics[0]['losses']}
        if trainer.sampling_telemetry is not None:
            if trainer.sampling_telemetry.draws != updates * trainer.batch_size:
                raise ValueError('Replay sampling draw budget drift')
            performance['sampling'] = trainer.sampling_telemetry.report()
        if budget:
            performance['replay_budget'] = {'evaluations': evaluations, 'snapshots': budget['snapshots'],
                'resumed_at_update': start_update, 'updates_this_attempt': updates-start_update,
                'timing_note': 'This attempt includes snapshot evaluation/save; not isolated optimizer time.'}
        if sources:
            for name, (view, _, held) in panels.items():
                scores = trainer.evaluate(held, board=view)
                if not all(math.isfinite(v) for v in scores.values()):
                    raise FloatingPointError("Nonfinite source validation")
                panel_metrics[name]["validation"] = scores
            performance["replay_sources"] = {"datasets": panel_metrics,
                                             "updates": replay_sources.quotas(sources, updates)}
        if "brier_wdl" in result_validation:
            # Online validation samples with replacement. Keep the independent
            # replay panels separate from the self-play distribution.
            draws = VALIDATION_BATCHES * AdaptationTrainer.FIXED_BATCH_SIZE
            conditions = ([(mix.board(k), row, draws) for k, row in validation_boards.items()]
                          if mix else [(trainer.model.board, result_validation, draws)])
            performance["validation_by_condition"] = brier_by_condition(conditions)
            if sources:
                performance["replay_sources"]["validation_by_condition"] = brier_by_condition(
                    (view, panel_metrics[name]["validation"], draws)
                    for name, (view, _, _) in panels.items()
                )
        performance.update(parameter_mode=trainer.parameter_mode, trainable_parameters=trainer.trainable_parameters)
        if search_plan and search_plan.mcts_mix:
            performance.update(mcts_mix=dict(search_plan.mcts_mix), games_by_mcts=search_plan.budgets)
        performance['mean_losses'] = mean_losses
        performance['mean_total_loss'] = sum(mean_losses.values())
        atomic_write_json(training_path, {'updates': metrics,'baseline_validation': baseline,'validation': result_validation, 'performance': performance})
        summary_path = root / f'iter-{generation:02d}-summary.json'
        summary = {'status':'COMPLETED','generation':generation,'games':games_count,'updates':updates,
                   'learning_rate':cfg.training['learning_rate'],'replay_generations':len(buckets),
                   'replay_positions': min(cap, available) if cap is not None else available,
                   'replay_available_positions': available, 'replay_cap': cap,
                   'validation':result_validation,'checkpoint_reload_verified':True}
        summary.update(performance, offline_replay=offline is not None)
        if scheduled:
            if mix.komi_round:
                summary["komi_round"] = [mix.board(k).komi for k in mix.games]
                summary["fresh_by_komi"] = fresh_stats
            else:
                active_key, = mix.games
                summary["current_komi"] = mix.board(active_key).komi
                summary["fresh"] = fresh_stats[active_key]
            summary["positions_by_komi"] = komi_position_counts(games, metrics, mix.komi_mix)
            summary["validation_by_komi"] = {str(mix.board(k).komi): v for k, v in validation_boards.items()}
        elif mix:
            targets = mix.targets
            summary['boards'] = {key: {
                'fresh': fresh_stats[key], 'updates': sum(row['board_size'] == key and row.get('source', 'online') == 'online' for row in metrics),
                'replay_positions': window.positions, 'replay_games': len(window),
                'validation_games': sum(g['contract'] == targets[key] for g in validation),
                'baseline_validation': baseline_boards[key], 'validation': validation_boards[key],
            } for key, window in windows.items()}
        if board == TORUS9_RULES:
            summary['rule_sampling'] = 'equal-rules-uniform-positions-v1'
            profile_counts = {w[0]['profile']: w.positions for w in games.strata or (games,)}
            summary['rules'] = {key: {
                'fresh': fresh_stats[key],
                'baseline_validation': baseline_rules[key],
                'validation': validation_rules[key],
                'replay_games': sum(g['profile'] == key for g in games),
                'replay_positions': profile_counts[key],
                'validation_games': sum(g['profile'] == key for g in validation),
            } for key in referee['profiles']}
        if caps and offline is None:
            counts = {key: sum(t[key] for t in shard_telemetry) for key in (
                'pcr_full_positions', 'pcr_cheap_positions', 'training_positions', 'raw_positions')}
            summary.update(counts, search_mode='pcr', pcr=dict(cfg.self_play['pcr']),
                pcr_full_fraction=counts['pcr_full_positions'] / counts['raw_positions'] if counts['raw_positions'] else 0.,
                pcr_cheap_fraction=counts['pcr_cheap_positions'] / counts['raw_positions'] if counts['raw_positions'] else 0.,
                pcr_full_simulations=caps.full_simulations, pcr_cheap_simulations=caps.cheap_simulations,
                nominal_mean_simulations=caps.nominal_mean_simulations)
        atomic_write_json(summary_path,summary)
        paths = {'checkpoint':checkpoint_path, 'checkpoint_metadata':checkpoint_path.with_suffix('.metadata.json'),
                 'fresh_replay':fresh_path,'rolling_replay':rolling_path,'training_metrics':training_path,'summary':summary_path}
        identities = {k:{'path':p.relative_to(root).as_posix(),'sha256':file_sha256(p),'size_bytes':p.stat().st_size}
                      for k,p in paths.items()}
        # Publish every payload used by the fresh replay ledger in the catalog.
        for index, shard in enumerate(fresh_shards if offline is None else []):
            p = Path(shard['path'])
            identities[f'replay_shard_{index}'] = {'path':p.relative_to(root).as_posix(),'sha256':shard['sha'],'size_bytes':p.stat().st_size}
        marker = {'generation':generation,'lineage_id':root.name,
                  **{k+'_sha256':v['sha256'] for k,v in identities.items()},
                  'rolling_replay_size_bytes':rolling_path.stat().st_size}
        marker_path = root / f'generation-{generation:02d}.complete.json'
        marker_text = json.dumps(marker,indent=2,sort_keys=True)+'\n'
        marker_ref = ArtifactRef(marker_path.name,'sha256:'+hashlib.sha256(marker_text.encode()).hexdigest())
        checkpoint_ref = CheckpointRef(board.name,root.name,f'M{generation}',generation,
                                      identities['checkpoint']['path'],identities['checkpoint']['sha256'])
        fresh_ref = ArtifactRef(identities['fresh_replay']['path'],identities['fresh_replay']['sha256'])
        publish_checkpoint_graph(root=root,parent=parent.ref,checkpoint=checkpoint_ref,fresh_replay=fresh_ref,
            effective_config=resolved.effective_config.ref,generation_commit=marker_ref,
            artifact_identities=identities,checkpoint_reload_verified=True)
        if budget:
            publish_snapshots(root, generation, parent, resolved.effective_config.ref, fresh_ref, budget)
        atomic_write_text(marker_path,marker_text)
        mark('committed',updates,updates)
        return GenerationExecutionResult(generation,True,checkpoint_ref,marker_ref,fresh_ref)
    finally:
        if pause_signal is not None:
            pause_signal.close()
        heartbeat_writer.close()


def write_block_report(result):
    """Persist the bounded coordinator result without promoting a candidate."""
    if result.state != 'COMPLETED':
        return
    root = result.lineage_root
    rows = []
    for generation in range(result.original_parent.generation + 1, result.final_checkpoint.generation + 1):
        rows.append(json.loads((root / f'iter-{generation:02d}-summary.json').read_text()))
    arenas = [{'output_dir': str(a.output_dir), 'validity': a.validity,
               'summary': {k: a.summary[k] for k in ('games','wins','losses','draws','W/L/D',
                   'win_rate','technical_games','95_percent_hoeffding_interval') if k in a.summary}}
              for a in result.arenas]
    payload = {'state': result.state, 'parent': result.original_parent.ref.to_dict(),
               'checkpoint': result.final_checkpoint.ref.to_dict(), 'iterations': rows, 'arenas': arenas}
    atomic_write_json(root / 'reports' / 'block-report.json', payload)
    lines = [f'# Обычное обучение {result.final_checkpoint.ref.topology} 5CH', '',
             f'Статус: {result.state}. Итераций: {len(rows)}.',
             f"LR: {rows[-1]['learning_rate']}. Новых игр: {sum(r['games'] for r in rows)}. "
             f"Updates: {sum(r['updates'] for r in rows)}.", '',
             f'Checkpoint: {result.final_checkpoint.path}',
             f'SHA: {result.final_checkpoint.ref.sha256}', '',
             '## Арена', '', '```json', json.dumps(arenas,ensure_ascii=False,indent=2), '```', '',
             'Блок завершён. Следующий блок автоматически не запускается.']
    last = rows[-1]
    if 'parameter_mode' in last:
        lines[2:2] = [f"Режим `{last['parameter_mode']}`. Обучаемых весов {last['trainable_parameters']}.", '']
    if 'mcts_mix' in last:
        lines[2:2] = [f"Фиксированные бюджеты MCTS и веса `{json.dumps(last['mcts_mix'])}`.",
                      f"Партий по бюджетам за итерацию `{json.dumps(last['games_by_mcts'])}`.", '']
    if rows[-1].get('search_mode') == 'pcr':
        lines[2:2] = [search_description(rows[-1]), '']
    atomic_write_text(root / 'reports' / 'block-report.md', '\n'.join(lines)+'\n')


def prepare_policy_surprise_cache(request):
    """Training-adapter preparation executed only by the supervised worker."""
    from .orchestrator_v2.execution_permit import require_engine_execution
    from .policy_surprise import build_cache
    require_engine_execution('Policy Surprise preparation', action='training')
    heartbeat = TrainingHeartbeat(request['heartbeat'], 0)
    heartbeat.start()
    try:
        cache = build_cache(request['spec'], request['cache_root'], device=request['device'],
                            progress=heartbeat.mark)
        heartbeat.mark('complete', 1, 1)
        return cache
    finally:
        heartbeat.close()
