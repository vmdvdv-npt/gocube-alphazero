"""Fixed and protocol-2 PCR Daoqi search through the shared Torus cooperative self-play scheduler."""
from dataclasses import dataclass, replace
from itertools import count

import torch

from tools.arena_daoqi import DaoqiAnalysis, DaoqiOptions
from ..board_spec import BoardSpec
from ..provenance import capture_code_identity
from ..selfplay_engine import SelfPlayEngineConfig, SharedMemorySpec, run_cooperative_selfplay
from ..state import PASS
from ..torus9_adaptation import BoardSearchContract
from ..torus9_monolith import profile_id_for, search_id_for
from ..torus9_pcr import resolve_search_mode
from ..torus9_selfplay import Torus9SelfPlayAdapter, Torus9SelfPlayWorkerContext


class NoisyCollectionOptions(DaoqiOptions):
    """Use native Dirichlet exploration for every self-play search."""

    def settings(self, log_dir):
        return {**super().settings(log_dir), "rootNoiseEnabled": "true",
                "rootDirichletNoiseWeight": 0.25, "rootDirichletNoiseTotalConcentration": 10.83}


@dataclass(frozen=True)
class ExternalBoard:
    board: BoardSpec


def write_trace(actions, destination):
    destination[0] = len(actions)
    destination[1:1 + len(actions)] = torch.tensor([-1 if a == PASS else a for a in actions])


def decode_visits(policy, unused):
    return tuple(map(int, policy.tolist()))


def write_reuse_trace(payload, destination):
    slot, actions = payload
    destination[0] = slot
    write_trace(actions, destination[1:])


def write_pcr_trace(payload, destination):
    slot, actions, new_child_visits = payload
    destination[0] = slot
    destination[1] = new_child_visits
    write_trace(actions, destination[2:])


def decode_reuse_visits(policy, telemetry):
    return decode_visits(policy, telemetry), int(telemetry[0])


class DaoqiAdapter(Torus9SelfPlayAdapter):
    def __init__(self, analysis, board, referee, run_id, seed, ids=(), caps=None):
        player = analysis.player
        self.analysis = analysis
        self.requests = count()
        self.tree_reuse = player.options.tree_reuse
        self.pcr = caps is not None
        if self.pcr != (player.options.tree_reuse_protocol == 2):
            raise ValueError("Daoqi PCR settings do not match the pinned reuse protocol")
        slots = {game_id: i for i, game_id in enumerate(ids)} if self.tree_reuse else None
        if slots is not None and (not slots or len(slots) != len(ids) or len(slots) > player.options.analysis_workers):
            raise ValueError("Daoqi tree reuse requires one exclusive analysis slot per game")
        watchdog = BoardSearchContract.move_limit(board)
        contract = BoardSearchContract(board=board, contract_id=search_id_for(board), komi=board.komi,
                                       simulations=player.options.visits, watchdog=watchdog,
                                       tree_reuse=self.tree_reuse, pcr=caps)
        self.worker_context = Torus9SelfPlayWorkerContext(
            run_id=run_id, model_checkpoint_label=player.name, checkpoint_artifact_hash=player.artifact_sha256,
            master_seed=seed, board=board, profile_fingerprint=board.target_fingerprint(referee),
            code_identity=capture_code_identity(), contract=contract, search_backend="daoqi-analysis",
            profile_id=profile_id_for(board), expected_model_hash=player.model_hash, referee=referee,
            daoqi_slots=slots)
        # Only trace and root counts cross the shared buffer. Terminal targets
        # are computed by game_targets from the complete Golden-2 history.
        if self.pcr:
            self.shared_memory = SharedMemorySpec((watchdog + 3,), board.action_count, 1,
                                                  write_pcr_trace, decode_reuse_visits)
        elif self.tree_reuse:
            self.shared_memory = SharedMemorySpec((watchdog + 2,), board.action_count, 1,
                                                  write_reuse_trace, decode_reuse_visits)
        else:
            self.shared_memory = SharedMemorySpec((watchdog + 1,), board.action_count, 1,
                                                  write_trace, decode_visits)

    def infer_shared_batch(self, rows):
        futures = []
        for row in rows:
            slot = int(row[0]) if self.tree_reuse else None
            extra = {}
            if self.tree_reuse:
                row = row[1:]
                extra["slot"] = slot
            if self.pcr:
                extra["new_child_visits"] = int(row[0])
                row = row[1:]
            actions = [PASS if n == -1 else int(n) for n in row[1:1 + int(row[0])].tolist()]
            futures.append(self.analysis.submit(str(next(self.requests)), actions, **extra))
        results = [f.result() for f in futures]
        if self.tree_reuse:
            return torch.tensor([r[0] for r in results]), torch.tensor([[r[1]] for r in results])
        return torch.tensor(results), torch.zeros(len(rows), 1)


def play_games(player, *, board_model, log_dir, referee, run_id, seed, ids, workers, device,
               progress, simulations, checkpoint, offset, root_noise, tree_reuse=False,
               search_mode="fixed", pcr=None):
    board = board_model.board
    if player.path != checkpoint or player.options.visits != simulations:
        raise ValueError("Daoqi collection source mismatch")
    if tree_reuse != player.options.tree_reuse:
        raise ValueError("Daoqi tree reuse option drift")
    caps = resolve_search_mode({"search_mode": search_mode, "pcr": pcr})
    if (caps is not None) != (player.options.tree_reuse_protocol == 2) or (
            caps is not None and (not tree_reuse or board.width != 16 or caps.full_simulations != simulations)):
        raise ValueError("Invalid Daoqi PCR mode for this board, protocol or search budget")
    if root_noise is not True:
        raise ValueError("Daoqi self-play requires root_noise=true")
    options = NoisyCollectionOptions.from_dict(player.options.to_dict())
    player = replace(player, options=replace(options, board_size=board.width))
    settings = player.options.settings(log_dir)
    if settings.get("rootNoiseEnabled") != "true" or settings.get("rootDirichletNoiseWeight") != 0.25:
        raise ValueError("Daoqi self-play noise settings drifted")
    analysis = DaoqiAnalysis(player, log_dir, komi=board.komi, targets=True)
    try:
        analysis.start()
        return run_cooperative_selfplay(
            ids, adapter=DaoqiAdapter(analysis, board, referee, run_id, seed, ids, caps),
            engine_config=SelfPlayEngineConfig(workers=workers, device=device, inference_batch_cap=64,
                inference_batch_wait_ms=1., inference_request_timeout_s=player.options.timeout_seconds + 10,
                process_start_method="spawn", lanes_per_worker=1, active_games_per_worker=4),
            active_games_per_worker=4, progress_callback=progress)
    finally:
        analysis.close()
