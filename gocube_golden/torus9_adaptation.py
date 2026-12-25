"""Five-channel komi adaptation: explicit targets, frozen Adam clocks and schedules.

The immutable inference bootstrap is never modified. Production process execution
is provided by the existing cooperative self-play and arena engines.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import copy
import os
import pickle
from functools import lru_cache, partial
from pathlib import Path
import random
from typing import Any

import torch
from torch.nn import functional as F

from . import golden2, multi_value
from . import torus9_monolith as core
from .board_spec import BoardSpec, TORUS9, TORUS9_RULES
from .inference import BatchedPolicyWDLInferenceOwner
from .neural import model_hash
from .model_factory import model_metadata, restore_model
from .provenance import capture_code_identity, file_sha256, sha256_fingerprint
from .process_supervision import atomic_write_json
from .selfplay_engine import (BatchSuspended, CooperativeSelfPlayResult, SharedMemorySpec,
    SelfPlayEngineConfig, run_cooperative_selfplay)
from .katago_nbt import KataGoNBT5Torus
from .torus9_m137_5ch import MultiValueGraphNet, Torus9M137FiveChannelGraphNet, build_five_channel_observation
from .torus9_new_komi_guard import assert_new_komi_training_model
from .torus9_pcr import PlayoutCapRandomization, resolve_search_mode
from . import gns
from .search import search_implementation_fingerprint, search_semantics
from .torus9_run_owned import RunOwnedTorus9SelfPlaySearchContract
from .torus9_selfplay import (Torus9SelfPlayAdapter, Torus9SelfPlayWorkerContext,
    _decode_torus9_shared_output)

CONTRACT = TORUS9.target_contract()
FINGERPRINT = TORUS9.target_fingerprint()


def target_fingerprint(referee, *, board=TORUS9):
    return board.target_fingerprint(referee)


BOOTSTRAP_SHA = 'sha256:2face09ec5326f39f53faaae78cd4435518849d0a70ce29b3538189843f19b55'
STAGES = ('collect', 'bridge', 'partial', 'full', 'stabilize')
ENDS = (0, 160, 480, 1120, 2400)


def save_torch(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name('.' + path.name + '.tmp')
    with temp.open('wb') as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


class AdaptationModel(Torus9M137FiveChannelGraphNet):
    @property
    def architecture_config(self):
        return {**super().architecture_config, 'training_ready': True,
                'training_contract': FINGERPRINT}


class AdaptationSearchContract(RunOwnedTorus9SelfPlaySearchContract):
    def validate(self):
        super().validate()
        if self.komi != 1.5:
            raise ValueError('Adaptation self-play requires komi=1.5')

    @property
    def fingerprint(self):
        search = asdict(self)
        if not self.tree_reuse:
            search.pop('tree_reuse')
        return sha256_fingerprint({'target': FINGERPRINT, 'search': search})


@dataclass(frozen=True)
class PCRSearchContract(AdaptationSearchContract):
    pcr: PlayoutCapRandomization | None = None

    def validate(self):
        AdaptationSearchContract(**{
            f.name: getattr(self, f.name) for f in fields(AdaptationSearchContract)
        }).validate()
        if not isinstance(self.pcr, PlayoutCapRandomization):
            raise ValueError('PCR search requires resolved playout caps')


@dataclass(frozen=True)
class BoardSearchContract(RunOwnedTorus9SelfPlaySearchContract):
    board: BoardSpec = TORUS9
    pcr: PlayoutCapRandomization | None = None

    @staticmethod
    def move_limit(board):
        return max(500, (500 * board.point_count + 80) // 81)

    def validate(self):
        if self.watchdog != self.move_limit(self.board):
            raise ValueError("Board move limit mismatch")
        if self.contract_id != core.search_id_for(self.board) or self.komi != self.board.komi:
            raise ValueError("Self-play contract differs from selected board")
        if self.pcr is not None and not isinstance(self.pcr, PlayoutCapRandomization):
            raise ValueError("Invalid playout caps")
        RunOwnedTorus9SelfPlaySearchContract(**{
            f.name: getattr(self, f.name) for f in fields(RunOwnedTorus9SelfPlaySearchContract)
            if f.name not in ("contract_id", "watchdog")
        }).validate()

    @property
    def fingerprint(self):
        return sha256_fingerprint({"target": self.board.target_fingerprint(), "search": asdict(self)})


def write_observation(payload, destination, *, board=TORUS9):
    state, context = payload
    if state.komi != board.komi:
        raise ValueError('Self-play referee komi drift')
    destination.copy_(build_five_channel_observation(state, board, legal_context=context))


class AdaptationSelfPlayAdapter(Torus9SelfPlayAdapter):
    def __init__(self, model, *, run_id, checkpoint, seed, device, simulations=200, search_mode='fixed', pcr=None, tree_reuse=False,
                 referee=None, daoqi_oracle=None, search_backend=gns.PYTHON):
        if search_backend not in (gns.PYTHON, gns.BACKEND) or (search_backend == gns.BACKEND and daoqi_oracle):
            raise ValueError("Invalid self-play search backend or referee")
        caps = resolve_search_mode({'search_mode': search_mode, 'pcr': pcr})
        board = model.board
        local = referee == golden2.referee_contract(board.komi)
        settings = dict(simulations=simulations, komi=board.komi, tree_reuse=tree_reuse)
        if board == TORUS9:
            contract = (AdaptationSearchContract(**settings) if caps is None
                        else PCRSearchContract(**settings, pcr=caps))
        else:
            if referee is not None and not local and board != TORUS9_RULES:
                raise ValueError('Daoqi requires Torus9')
            contract = BoardSearchContract(**settings, board=board, contract_id=core.search_id_for(board),
                                           watchdog=BoardSearchContract.move_limit(board), pcr=caps)
        contract.validate()
        if (referee is None or local) != (daoqi_oracle is None):
            raise ValueError('Daoqi self-play requires both the pinned rules and a prepared oracle')
        forward = model
        if board == TORUS9_RULES:
            from .torus9_m137_5ch import rule_search_logits
            from .torus9_rules import contract as rules_contract
            if referee != rules_contract((referee or {}).get("mode")):
                raise ValueError("Rule-conditioned self-play referee mismatch")
            forward = partial(rule_search_logits, model)
        elif referee is not None and not local:
            from tools.arena_profiles.daoqi_referee import referee_contract
            if referee != referee_contract(contract.komi):
                raise ValueError("Incompatible Daoqi self-play referee contract")
        assert_new_komi_training_model(model)
        self.model = model
        self.device = torch.device(device)
        model.to(device).eval()
        self.owner = BatchedPolicyWDLInferenceOwner(
            model, device=self.device, expected_observation_shape=board.observation_shape,
            expected_policy_size=board.action_count, wdl_size=board.wdl_classes, forward_policy_wdl_logits=forward)
        self.worker_context = Torus9SelfPlayWorkerContext(
            run_id=run_id, model_checkpoint_label=Path(checkpoint).stem,
            checkpoint_artifact_hash=file_sha256(checkpoint), master_seed=seed,
            board=board, profile_fingerprint=board.target_fingerprint(referee if local else None), code_identity=capture_code_identity(),
            contract=contract, search_backend=search_backend,
            profile_id=core.profile_id_for(board), expected_model_hash=model_hash(model),
            referee=referee, daoqi_oracle=daoqi_oracle)
        self.shared_memory = SharedMemorySpec(
            observation_shape=board.observation_shape, policy_size=board.action_count, wdl_size=board.wdl_classes,
            write_input=partial(write_observation, board=board),
            decode_output=partial(_decode_torus9_shared_output, board=board))


class _GameUnpickler(pickle.Unpickler):
    """Only the pinned CPU game graph is valid in a private lineage snapshot."""

    types = {
        "random": {"Random"},
        "gocube_golden.gns": {"NativeTree"},
        "gocube_golden._gns": {"Tree"},
        "gocube_golden.provenance": {"CodeIdentity"},
        "gocube_golden.torus9_selfplay": {"Torus9SelfPlayWorkerContext", "_Torus9CooperativeGame"},
        "gocube_golden.torus9_monolith": {"Torus9SelfPlayGameRecord", "Torus9SelfPlayPosition"},
        "gocube_golden.torus9_adaptation": {"PCRSearchContract", "AdaptationSearchContract", "BoardSearchContract"},
        "gocube_golden.board_spec": {"BoardSpec"},
        "gocube_golden.torus9_pcr": {"PlayoutCapRandomization"},
        "gocube_golden.search": {"SearchTree", "_Node", "_Edge", "Evaluation"},
        "gocube_golden.rules": {"LegalActionContext"},
        "gocube_golden.torus9_rules": {"RuleState"},
        "tools.arena_profiles.daoqi_referee": {"DaoqiScore"},
        "gocube_golden.state": {"GoldenState", "Stone"},
        "gocube_golden.topology": {"GoldenTopology"},
    }

    def find_class(self, module, name):
        if name not in self.types.get(module, ()):
            raise pickle.UnpicklingError(f"unexpected paused game type {module}.{name}")
        if module == "gocube_golden._gns":
            from .gns_build import load
            return load().Tree
        return super().find_class(module, name)

    @classmethod
    def load_snapshot(cls, stream):
        return cls(stream).load()


def selfplay(model, *, checkpoint, run_id, ids, seed, device='cuda', workers=16,
             simulations=200, progress=None, search_mode='fixed', pcr=None, tree_reuse=False,
             pause_signal=None, snapshot_factory=None, recovering=False, offset=0,
             referee=None, daoqi_oracle=None, board_model=None, search_backend=gns.PYTHON,
             active_games_per_worker=4, total_active_contexts=None, inference_batch_cap=64,
             on_record=None, drain_requested=None, inference_batch_wait_ms=1.0,
             prefetch_batches=False, inference_device_timing=False, cuda_graphs=None,
             committed_game_ids=(), retain_records=True, prefetch_h2d=False, overlap_delivery=False, release_committed_ids=None):
    from gocube_golden.orchestrator_v2.execution_permit import require_engine_execution
    require_engine_execution('gocube_golden/torus9_adaptation.py:selfplay', action='selfplay',
                             topology=getattr(model, 'board', TORUS9).name)
    if board_model is not None:
        from .orchestrator_v2.board_mix import BOARDS
        source = dict(model.named_parameters())
        if (not model.board.is_torus9_5ch
                or (board_model.board.komi != model.board.komi and not isinstance(model, MultiValueGraphNet))
                or str(board_model.board.width) not in BOARDS or board_model.board.height != board_model.board.width
                or source.keys() != dict(board_model.named_parameters()).keys()
                or any(source[name] is not p for name, p in board_model.named_parameters())):
            raise ValueError("Mixed self-play requires a board view of the authorized actor")
        model = board_model
    adapter = AdaptationSelfPlayAdapter(model, run_id=run_id, checkpoint=checkpoint,
                                        seed=seed, device=device, simulations=simulations,
                                        search_mode=search_mode, pcr=pcr, tree_reuse=tree_reuse,
                                        referee=referee, daoqi_oracle=daoqi_oracle, search_backend=search_backend)
    # Full worker allocation excludes concurrent komi waves. Graphs live only
    # until this shard ends, before the trainer can mutate shared parameters.
    owner = getattr(adapter, "owner", None)
    uses_cuda = getattr(getattr(adapter, "device", None), "type", None) == "cuda"
    if owner is not None:
        if inference_device_timing:
            owner._measure_device = uses_cuda
        if uses_cuda and (prefetch_batches or overlap_delivery or cuda_graphs is True):
            owner.use_fair_device_lane()
        if cuda_graphs is True:
            owner.enable_cuda_graphs()
        elif (cuda_graphs is None and workers == 16 and type(model) is MultiValueGraphNet and model.board.is_torus9_5ch
                and model.hidden <= 128 and model.blocks_count <= 16 and uses_cuda):
            owner.enable_cuda_graphs(baseline=True)
    actual_graph = getattr(owner, "_forward_policy_wdl_logits", None)
    actual_graph = hasattr(actual_graph, "cache")
    import json
    print(json.dumps(dict(event="inference_selected", engine="Universal", active_contexts=min(
            len(ids), total_active_contexts or workers * active_games_per_worker),
        gpu_batch_cap=inference_batch_cap, cpu_prefetch=prefetch_batches,
        async_h2d=bool(prefetch_h2d and uses_cuda), delivery_overlap=overlap_delivery,
        cuda_graph_selected=actual_graph, cuda_graph_requested=cuda_graphs)), flush=True)
    from .orchestrator_v2.pause import GenerationPaused
    completed, suspended = {}, {}
    options = {}
    if release_committed_ids is not None and on_record is None:
        raise ValueError("Durable record release requires an on_record sink")
    if not retain_records:
        if pause_signal is not None or on_record is None:
            raise ValueError("Nonretained records require a durable sink and no training snapshot")
        options["retain_records"] = False
    if pause_signal is not None and drain_requested is not None:
        raise ValueError("Self-play must use exactly one control protocol")
    if on_record is not None:
        options.update(on_record=on_record, drain_requested=drain_requested)
    if total_active_contexts is not None:
        options["total_active_contexts"] = total_active_contexts
    if pause_signal is not None:
        saved = snapshot_factory().load(_GameUnpickler.load_snapshot) if recovering else None
        if saved is not None:
            context, completed, suspended = saved
            committed = frozenset(committed_game_ids)
            requested = set(ids)
            if (committed & requested or context != adapter.worker_context
                    or completed.keys() & suspended.keys()
                    or not completed.keys() <= (requested | committed)
                    or not suspended.keys() <= (requested | committed)
                    or any(game.context != context or game.game_id != key for key, game in suspended.items())
                    or any(record.game_id != key for key, record in completed.items())):
                raise ValueError("saved self-play batch differs from generation request")
            completed = {key: value for key, value in completed.items() if key in requested}
            # After a crash during resume the durable per-game journal may be
            # newer than this authorized pause snapshot. Never redispatch a
            # verified completed game from the earlier suspended state.
            suspended = {key: value for key, value in suspended.items() if key in requested}
            for game in suspended.values():
                game.context = adapter.worker_context
        if pause_signal[0]:
            raise GenerationPaused({"stage": "selfplay", "completed_games": offset + len(completed),
                                    "saved_games": len(suspended),
                                    **({"snapshot": snapshot_factory().reference()} if saved is not None else {})})
        options.update(pause_signal=pause_signal, restored_games=suspended)
    previous = len(completed)
    released_restored = 0

    def release_live():
        nonlocal released_restored
        live = []
        for key in release_committed_ids():
            if key in completed:
                del completed[key]
                released_restored += 1
            else:
                live.append(key)
        return live

    if release_committed_ids is not None:
        options["release_committed_ids"] = release_live
    if on_record is not None:
        for value in completed.values():
            on_record(value, 0)
    try:
        result = run_cooperative_selfplay(
            [key for key in ids if key not in completed] if completed else ids, adapter=adapter,
            engine_config=SelfPlayEngineConfig(workers=workers, inference_batch_cap=inference_batch_cap,
                inference_batch_wait_ms=inference_batch_wait_ms, device=device, process_start_method='spawn',
                prefetch_batches=prefetch_batches, prefetch_h2d=prefetch_h2d, overlap_delivery=overlap_delivery,
                lanes_per_worker=1, active_games_per_worker=active_games_per_worker),
            active_games_per_worker=active_games_per_worker,
            progress_callback=(lambda done, total: progress(previous + done, previous + total)) if previous and progress else progress,
            **options)
    except BatchSuspended as batch:
        if pause_signal is None:
            raise
        released = {key for key, value in batch.completed.items() if value is None}
        completed.update({key: value for key, value in batch.completed.items() if key not in released})
        suspended.update(batch.suspended)
        for key in completed:
            suspended.pop(key, None)
        snapshot = snapshot_factory()
        snapshot.save(lambda stream: pickle.dump((adapter.worker_context, completed, suspended),
                                                  stream, protocol=5))
        raise GenerationPaused({"stage": "selfplay", "completed_games": offset + len(completed) + len(released) + released_restored + len(committed_game_ids),
                                "saved_games": len(suspended), "snapshot": snapshot.reference()}) from None
    if previous:
        completed.update({record.game_id: record for record in result.records})
        result = CooperativeSelfPlayResult(tuple(completed[key] for key in sorted(ids) if key in completed),
                                           result.telemetry)
        result.telemetry["previously_completed_games"] = previous
    result.telemetry.update(
        tree_reuse=tree_reuse,
        search_semantics=search_semantics(tree_reuse),
        search_implementation_fingerprint=search_implementation_fingerprint(tree_reuse),
    )
    if search_backend == gns.BACKEND:
        semantics = gns.semantics(tree_reuse)
        result.telemetry.update(search_semantics=semantics,
                                search_implementation_fingerprint=sha256_fingerprint(semantics))
    return result


def game_targets(game, *, board=TORUS9, include_cheap=False, actual_search_budget=False) -> dict | None:
    """Reconstruct formal trajectory; never accept inherited replay targets."""
    final = game.validate(board=board)
    if game.technical_termination or not game.formal_result:
        raise ValueError('Technical game cannot enter adaptation replay')
    if board == TORUS9 and final.komi != board.komi:
        raise ValueError("Torus state komi identity drift")
    if not final.is_terminal:
        raise ValueError('Terminal result/trace mismatch')
    if game.referee is None:
        if core.result_from_terminal(final).winner.value != game.formal_result:
            raise ValueError('Terminal result/trace mismatch')
        ownership = {color: core.torus9_ownership_target(final, color) for color in (core.BLACK, core.WHITE)}
        score = {color: core.torus9_score_target(final, color) for color in (core.BLACK, core.WHITE)}
    else:
        from tools.arena_profiles.daoqi_referee import score_from_area
        if game.referee.get("id") == golden2.ID:
            exact = golden2.score_terminal(final)
        else:
            exact = final.score if board == TORUS9_RULES else score_from_area(final.komi, game.formal_area)
        ownership = {color: tuple(2 if owner == 0 else int(owner != color) for owner in exact.ownership)
                     for color in (core.BLACK, core.WHITE)}
        score = {core.BLACK: exact.margin_black, core.WHITE: -exact.margin_black}
    fields = {k: [] for k in ('observation', 'pi', 'z', 'ownership', 'score', 'legal', 'visits')}
    if board == TORUS9_RULES:
        from .torus9_rules import read_state
        from tools.arena_profiles.daoqi_referee import installed_oracle
        oracle = installed_oracle()
        phase_moves = [0, 0, 0]
    replay = (core.torus9_state_from_identity(game.start_state, expected_komi=board.komi, board=board)
              if board not in (TORUS9, TORUS9_RULES) else None)
    if include_cheap or actual_search_budget:
        fields.update(new_simulations=[], inherited_visits=[])
    for p in game.positions:
        keep = p.training_eligible or (include_cheap and p.search_mode == 'cheap')
        if replay is not None:
            state = replay
            replay = core.apply_action(state, p.selected_action).after
            if keep:
                context = core.prepare_legal_actions(state)
        elif board == TORUS9_RULES:
            state = read_state(oracle, final.profile, p.state["trace"])
            phase_moves[state.phase] += 1
            p.validate(expected_model_hash=game.model_hash, board=board, rule_state=state)
            context = state.context()
        elif keep:
            state = core.torus9_state_from_identity(p.state, expected_komi=board.komi, board=board)
            context = core.prepare_legal_actions(state)
        if not keep:
            continue
        if include_cheap or actual_search_budget:
            inherited = p.inherited_visits
            if actual_search_budget and (type(inherited) is not int or not 0 <= inherited < sum(p.root_visits)):
                raise ValueError("External tree reuse missing or invalid inherited visits")
            fields['new_simulations'].append(sum(p.root_visits) - inherited if actual_search_budget else p.search_simulations)
            fields['inherited_visits'].append(inherited)
        fields['observation'].append(build_five_channel_observation(state, board, legal_context=context))
        fields['pi'].append(p.pi)
        fields['z'].append(core.torus9_z_target(game.formal_result, state.side_to_move))
        fields['ownership'].append(ownership[state.side_to_move])
        fields['score'].append(score[state.side_to_move] / board.score_scale)
        fields['legal'].append(context.action_mask)
        fields['visits'].append(p.root_visits)
    if not fields['observation']:
        return None  # Entirely cheap games remain in raw storage only.
    return {
        'game_id': game.game_id, 'actor_hash': game.model_hash,
        'actor_artifact': game.checkpoint_artifact_hash, 'contract': board.target_fingerprint(game.referee),
        **({'profile': final.profile, 'white_bonus': final.white_bonus,
            'phase_moves': phase_moves} if board == TORUS9_RULES else {}),
        'observation': torch.stack(fields['observation']),
        **{k: torch.tensor(v, dtype=(torch.long if k in ('ownership', 'visits', 'new_simulations', 'inherited_visits') else
                                    torch.bool if k == 'legal' else torch.float32))
           for k, v in fields.items() if k != 'observation'},
    }


@lru_cache(maxsize=32)
def _replay_contracts(board):
    if board == TORUS9_RULES:
        from .torus9_rules import MODES, contract
        return tuple(board.target_fingerprint(contract(mode)) for mode in MODES)
    golden = board.target_fingerprint()
    local = board.target_fingerprint(golden2.referee_contract(board.komi))
    if board != TORUS9:
        return golden, local
    from tools.arena_profiles.daoqi_referee import referee_contract
    return golden, local, board.target_fingerprint(referee_contract(board.komi))


def validate_game(g, *, contract=None, board=TORUS9):
    contracts = _replay_contracts(board)
    if contract is None:
        if board == TORUS9_RULES:
            raise ValueError("Rule-conditioned replay requires the selected referee contract")
        contract = contracts[0]
    if contract not in contracts:
        raise ValueError("Replay contract differs from the selected board")
    if 'komi' in g and g['komi'] != board.komi:
        raise ValueError('Replay komi mismatch')
    if g.get('contract') != contract:
        raise ValueError('Replay contract mismatch; parent history is forbidden')
    dtypes = {'observation': torch.float32, 'pi': torch.float32, 'z': torch.float32,
              'score': torch.float32, 'ownership': torch.long, 'visits': torch.long, 'legal': torch.bool}
    for name, dtype in dtypes.items():
        value = g.get(name)
        if not isinstance(value, torch.Tensor) or value.dtype != dtype or value.layout != torch.strided:
            raise ValueError('Replay tensor dtype: ' + name)
    obs = g['observation']
    if obs.ndim != 3:
        raise ValueError('Replay tensor shape/nonfinite: observation')
    n = len(obs)
    policy = (n, board.action_count)
    shapes = {'observation': (n, *board.observation_shape), 'pi': policy, 'z': (n, board.wdl_classes),
              'ownership': (n, board.point_count), 'score': (n,), 'legal': policy, 'visits': policy}
    for k, shape in shapes.items():
        if tuple(g[k].shape) != shape or not torch.isfinite(g[k]).all():
            raise ValueError('Replay tensor shape/nonfinite: ' + k)
    if n == 0 or (g['pi'] < 0).any() or (g['pi'][~g['legal']] != 0).any():
        raise ValueError('Invalid legal policy')
    if not torch.allclose(g['pi'].sum(1), g["pi"].new_ones(n), atol=1e-5):
        raise ValueError('Policy normalization')
    if (g['visits'] < 0).any() or (g['visits'][~g['legal']] != 0).any():
        raise ValueError('Invalid root visits')
    search_fields = ("new_simulations", "inherited_visits")
    if any(key in g for key in search_fields):
        for key in search_fields:
            value = g.get(key)
            if not isinstance(value, torch.Tensor) or value.dtype != torch.long or value.shape != (n,):
                raise ValueError("Invalid replay search budget tensor: " + key)
        if ((g["new_simulations"] <= 0).any() or (g["inherited_visits"] < 0).any()
                or not torch.equal(g["visits"].sum(1), g["new_simulations"] + g["inherited_visits"])):
            raise ValueError("Replay search budget does not match root visits")
    visits = g['visits'].float()
    if not torch.allclose(g['pi'], visits / visits.sum(1, keepdim=True), atol=1e-5):
        raise ValueError('Policy does not match visits')
    if not ((g['z'] == 0) | (g['z'] == 1)).all() or not (g['z'].sum(1) == 1).all():
        raise ValueError('WDL target invalid')
    if ((g['ownership'] < 0) | (g['ownership'] >= board.ownership_classes)).any():
        raise ValueError('Ownership target invalid')

    own, opponent, side, passed, playable = obs[:, :5].unbind(1)
    bonus = 0
    occupied_move = (own + opponent + playable > 1)
    if board == TORUS9_RULES:
        from .torus9_rules import MODES, PROFILES
        mode, profile = MODES[contracts.index(contract)], g.get("profile")
        bonus = g.get("white_bonus")
        territory, first, second, offset, blocked, start_own, start_other = obs[:, 5:].unbind(1)
        # Encore ko can be lifted by playing on the blocked enemy stone.
        occupied_move = (own + opponent > 1) | (own + playable > 1) | (opponent + playable > 1 + blocked)
        if (profile not in PROFILES or mode not in ("mixed", profile)
                or type(bonus) is not int or abs(bonus) > 500
                or not (territory == int(profile == "japanese")).all()
                or (profile == "chinese" and (bonus or obs[:, 5:].any()))
                or any(not ((plane == 0) | (plane == 1)).all()
                       for plane in (first, second, blocked, start_own, start_other))
                or any(not (plane == plane[:, :1]).all() for plane in (first, second, offset))
                or (second > first).any() or (blocked > first).any() or (blocked > own + opponent).any()
                or (start_own + start_other > second).any()
                or (first[1:] < first[:-1]).any() or (second[1:] < second[:-1]).any()
                or not torch.allclose(offset * board.width, (offset * board.width).round(), atol=1e-5)
                or (offset.abs() > 500 / board.width).any()):
            raise ValueError("Invalid rule-conditioned observation or score adjustment")
        # Phase 2 freezes both the board snapshot and the move bonus, even
        # when PCR omits some of the intermediate positions from replay.
        encore = second[:, 0].bool()
        if encore.any():
            snapshots = ((start_own - start_other) * side)[encore]
            bonuses = (-offset[:, 0] * board.width * side[:, 0]).round()[encore]
            if not (snapshots == snapshots[0]).all() or not (bonuses == bonus).all():
                raise ValueError("Inconsistent second encore snapshot or score adjustment")
    if (any(not ((plane == 0) | (plane == 1)).all() for plane in (own, opponent, passed, playable))
            or not (side.abs() == 1).all() or not (side == side[:, :1]).all()
            or not (passed == passed[:, :1]).all() or occupied_move.any()
            or not torch.equal(playable.bool(), g['legal'][:, :-1]) or not g['legal'][:, -1].all()):
        raise ValueError('Invalid five-channel observation or legal mask')

    # Territory needs the explicit white bonus as well as the formal ownership map.
    # Encode own/opponent/neutral as +1/-1/0 so changing color preserves neutral points.
    ownership = (g['ownership'] == 0).float() - (g['ownership'] == 1).float()
    area = ownership.sum(1)
    color = side[:, 0].double()
    margin = area.double() - color * (board.komi + bonus)
    if not torch.equal(g['score'], (margin / board.score_scale).float()):
        raise ValueError('Score differs from terminal area and komi')
    if not torch.equal(g['z'][:, 0] - g['z'][:, 2], margin.sign()):
        raise ValueError('Score and WDL disagree')
    black_margin = color * margin
    if not (black_margin == black_margin[0]).all():
        raise ValueError('Inconsistent terminal score within game')
    black_ownership = ownership * side
    if not (black_ownership == black_ownership[0]).all():
        raise ValueError('Inconsistent terminal ownership within game')


def activation(name):
    if name.startswith(('value_head.', 'score_head.')):
        return 0
    if name.startswith(('blocks.6.', 'blocks.7.', 'output_norm.', 'point_policy.',
                        'pass_policy.', 'ownership_head.')):
        return 160
    return 480


def lr_for(name, update):
    if update <= activation(name):
        return 0.0
    if name.startswith(('value_head.', 'score_head.')):
        return 2e-6 + 8e-6 * min(1., update / 80.) if update <= 160 else 1e-5
    if update <= 480:
        return 1e-6 + 1e-6 * min(1., (update - 160) / 80.)
    if name == 'input_projection.bias':
        return 1e-6 + 4e-6 * min(1., (update - 480) / 160.)
    # Hold at 5e-6 after full warmup; later LR increases require a new reviewed config.
    return 2e-6 + 3e-6 * min(1., (update - 480) / 160.)


def shared(name):
    return name.startswith(('input_projection.', 'blocks.', 'output_norm.'))


class AdaptationTrainer:
    def __init__(self, bootstrap: Path, *, device='cpu', seed=2026092701):
        if file_sha256(bootstrap) != BOOTSTRAP_SHA:
            raise ValueError('Canonical bootstrap SHA mismatch')
        raw = torch.load(bootstrap, map_location='cpu', weights_only=False)
        self.model = AdaptationModel().to(device)
        self.model.load_state_dict(raw['model_state_dict'], strict=True)
        assert_new_komi_training_model(self.model)
        names = list(dict(self.model.named_parameters()))
        src = raw['optimizer_state_dict']
        if len(src['param_groups']) != 1 or len(src['param_groups'][0]['params']) != len(names):
            raise ValueError('Source Adam order/group mismatch')
        opts = {k: src['param_groups'][0][k] for k in ('betas', 'eps', 'weight_decay', 'amsgrad')}
        self.optimizer = torch.optim.Adam([
            {'params': [p], 'name': n, 'lr': 0.0} for n, p in self.model.named_parameters()], **opts)
        for (n, p), sid in zip(self.model.named_parameters(), src['param_groups'][0]['params']):
            old = src['state'][sid]
            self.optimizer.state[p] = {k: (v.clone().to(device if k != 'step' else 'cpu')
                                                   if torch.is_tensor(v) else copy.deepcopy(v))
                                       for k, v in old.items()}
            if n == 'input_projection.bias':
                for k in ('exp_avg', 'exp_avg_sq', 'step'):
                    self.optimizer.state[p][k].zero_()
        self.anchor = {n: p.detach().clone() for n, p in self.model.named_parameters() if shared(n)}
        self.update = 0
        self.seed = seed
        self.sp_coefficient = None
        self.lr_scale = 1.0
        self.validate_clocks()

    def validate_clocks(self):
        for n, p in self.model.named_parameters():
            s = self.optimizer.state[p]
            expected = (0 if n == 'input_projection.bias' else 15520) + max(0, self.update - activation(n))
            if int(s['step']) != expected:
                raise ValueError('Adam clock mismatch: ' + n)
            for k in ('exp_avg', 'exp_avg_sq'):
                if s[k].shape != p.shape or not torch.isfinite(s[k]).all():
                    raise ValueError('Adam state invalid: ' + n)
            if (s['exp_avg_sq'] < 0).any():
                raise ValueError('Negative second moment')

    def batch(self, games, update):
        rng = random.Random(self.seed + update)
        chosen = [games[rng.randrange(len(games))] for _ in range(64)]
        indices = []
        for i, g in enumerate(chosen):
            n = len(g['score'])
            phase = i % 3
            lo, hi = n * phase // 3, n * (phase + 1) // 3
            indices.append(rng.randrange(lo, max(lo + 1, hi)))
        device = next(self.model.parameters()).device
        return {k: torch.stack([g[k][j] for g, j in zip(chosen, indices)]).to(device)
                for k in ('observation', 'pi', 'z', 'ownership', 'score')}

    def losses(self, batch, *, evaluation_metrics=False, model=None):
        model = self.model if model is None else model
        from .training_profile import measured
        obs = batch['observation']
        if isinstance(model, MultiValueGraphNet):
            policy, value, ownership, score, area_logits = measured('forward', lambda: model.forward_training(obs))
        else:
            policy, value, ownership, score = measured('forward', lambda: model.forward_auxiliary(obs))
        losses = {
            'policy': measured('loss.policy', lambda: -(batch['pi'] * F.log_softmax(policy, 1)).sum(1).mean()),
            'wdl': measured('loss.wdl', lambda: -(batch['z'] * F.log_softmax(value, 1)).sum(1).mean()),
            'ownership': measured('loss.ownership', lambda: F.cross_entropy(ownership.reshape(-1, model.board.ownership_classes), batch['ownership'].reshape(-1))),
            'score': measured('loss.score', lambda: F.mse_loss(score, batch['score'])),
        }
        if isinstance(model, MultiValueGraphNet):
            # validate_game has checked area, normalized score, real komi,
            # side and WDL together. Never invert a rounded scalar score.
            losses.update(measured('loss.multi_value', lambda: multi_value.distribution_losses(
                area_logits, multi_value.area_margin(batch['ownership']), obs[:, 2, 0],
                area_mask=batch.get('area_mask'), label_mask=batch.get('label_mask'))))
        # Brier measures the actual NBT5 search distribution. The direct WDL
        # loss remains supervised independently and the trunk runs only once.
        prediction = value
        if isinstance(model, KataGoNBT5Torus) and not model.use_direct_wdl:
            prediction = model.area_search_logits(obs, area_logits.detach())
        metrics = {'brier': measured('metric.brier', lambda: ((prediction.softmax(1) - batch['z']) ** 2).sum(1).mean()),
                   'score_mae_points': measured('metric.score_mae_points', lambda: ((score - batch['score']).abs() * model.board.score_scale).mean()),
                   'policy_entropy': measured('metric.policy_entropy', lambda: -(policy.softmax(1) * policy.log_softmax(1)).sum(1).mean())}
        if evaluation_metrics:
            metrics['policy_kl'] = F.kl_div(policy.log_softmax(1), batch['pi'], reduction='batchmean')
            metrics['ownership_accuracy'] = (ownership.argmax(-1) == batch['ownership']).float().mean()
        return losses, metrics

    def step(self, games):
        from gocube_golden.orchestrator_v2.execution_permit import require_engine_execution
        require_engine_execution('gocube_golden/torus9_adaptation.py:step', action='training', topology='torus9')
        self.validate_clocks()
        u = self.update + 1
        self.model.train()
        for group in self.optimizer.param_groups:
            group['lr'] = lr_for(group['name'], u) * self.lr_scale
            group['params'][0].requires_grad_(group['lr'] > 0)
        self.optimizer.zero_grad(set_to_none=True)
        before = {n: p.detach().clone() for n, p in self.model.named_parameters()}
        losses, _ = self.losses(self.batch(games, u))
        total = sum(losses.values())
        if not torch.isfinite(total):
            raise FloatingPointError('Nonfinite training loss')
        total.backward()
        params = dict(self.model.named_parameters())
        size = sum(p.numel() for n, p in params.items() if shared(n))
        # Calibrate after shared weights have actually moved; never at theta=theta0.
        sp_grads = {n: 2 * (p.detach() - self.anchor[n]) / size for n, p in params.items()
                    if shared(n) and p.grad is not None}
        if self.sp_coefficient is None and u >= 200:
            a = sum(float((params[n].grad ** 2).sum()) for n in sp_grads) ** .5
            b = sum(float((g ** 2).sum()) for g in sp_grads.values()) ** .5
            if b > 1e-15:
                self.sp_coefficient = .05 * a / b
        coef = (self.sp_coefficient or 0.) * (0.5 if u > 1120 else 1.)
        for n, g in sp_grads.items():
            params[n].grad.add_(g, alpha=coef)
        grad = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
        self.optimizer.step()
        self.update = u
        self.validate_clocks()
        groups = {}
        for group in self.optimizer.param_groups:
            n, p = group['name'], group['params'][0]
            if not torch.isfinite(p).all():
                raise FloatingPointError('Nonfinite weights: ' + n)
            delta = float((p.detach() - before[n]).norm())
            if group['lr'] == 0 and delta != 0:
                raise ValueError('Frozen parameter moved')
            groups[n] = {'lr': group['lr'], 'step': int(self.optimizer.state[p]['step']),
                'grad_norm': 0. if p.grad is None else float(p.grad.norm()),
                'delta': delta, 'relative_delta': delta / max(float(before[n].norm()), 1e-8),
                'drift': float((p.detach() - self.anchor[n]).norm()) if n in self.anchor else None,
                'm_norm': float(self.optimizer.state[p]['exp_avg'].norm()),
                'v_max': float(self.optimizer.state[p]['exp_avg_sq'].max())}
        return {'update': u, 'losses': {k: float(v.detach()) for k, v in losses.items()},
                'grad_norm_before_clip': float(grad), 'clipped': float(grad) > 1.,
                'l2_sp_coefficient': coef, 'groups': groups}

    @torch.no_grad()
    def evaluate(self, games, batches=32):
        self.model.eval()
        totals = {}
        for i in range(batches):
            losses, metrics = self.losses(self.batch(games, -10000 - i))
            for k, v in {**losses, **metrics}.items():
                totals[k] = totals.get(k, 0.) + float(v) / batches
        return totals

    def save(self, path, *, replay_ids, config_hash):
        self.validate_clocks()
        meta = {**model_metadata(self.model), 'bootstrap_sha': BOOTSTRAP_SHA,
                'bias_reset': 'moments-and-local-step-zero', 'adaptation_update': self.update,
                'config_hash': config_hash, 'replay_ids': replay_ids}
        save_torch(path, {'metadata': meta, 'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(), 'update': self.update,
            'seed': self.seed, 'sp_coefficient': self.sp_coefficient,
            'lr_scale': self.lr_scale,
            'torch_rng': torch.get_rng_state(), 'python_rng': random.getstate(),
            'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None})
        atomic_write_json(path.with_suffix('.metadata.json'), {**meta, 'artifact_sha256': file_sha256(path)})

    def restore(self, path, *, config_hash, replay_ids):
        raw = torch.load(path, map_location='cpu', weights_only=False)
        meta = raw['metadata']
        if (meta['config_hash'] != config_hash or meta['target_fingerprint'] != FINGERPRINT
                or meta['replay_ids'] != replay_ids or meta['bootstrap_sha'] != BOOTSTRAP_SHA):
            raise ValueError('Checkpoint/config/replay identity mismatch')
        restore_model(self.model, raw)
        self.optimizer.load_state_dict(raw['optimizer_state_dict'])
        if [g['name'] for g in self.optimizer.param_groups] != list(dict(self.model.named_parameters())):
            raise ValueError('Optimizer named group order mismatch')
        self.update, self.seed = raw['update'], raw['seed']
        self.sp_coefficient = raw['sp_coefficient']
        self.lr_scale = float(raw.get('lr_scale', 1.0))
        torch.set_rng_state(raw['torch_rng'])
        random.setstate(raw['python_rng'])
        if torch.cuda.is_available() and raw['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(raw['cuda_rng'])
        self.validate_clocks()
