"""Golden model comparisons on square tori with board-specific graph buffers."""
import random

from gocube_golden.board_spec import BoardSpec, TORUS9
from gocube_golden.model_factory import board_from_metadata, inference_board_model
from gocube_golden.provenance import derive_seed
from gocube_golden.rules import apply_action, legal_actions
from gocube_golden.state import PASS, initial_state
from gocube_golden.torus9_m137_5ch import (
    BOARD_ARCHITECTURE_ID, M137_FIVE_CHANNEL_ARCHITECTURE_ID, SCRATCH_ARCHITECTURE_ID,
    build_five_channel_observation,
)
from tools.arena_profiles import _RunOwnedTorus9ProfileMixin
from tools.arena_profiles.torus9 import Torus9ArenaProfile


def paired_starts(topology, komi, master_seed, pairs):
    """Interleave eight uniform legal non-pass strata, two through sixteen plies."""
    seen = set()
    indices = [0] * 8
    for pair in range(pairs):
        stratum = pair % 8
        length = 2 * (stratum + 1)
        while True:
            rng = random.Random(derive_seed(master_seed, length, indices[stratum]))
            indices[stratum] += 1
            state = initial_state(topology=topology, komi=komi)
            trace = []
            for _ in range(length):
                action = rng.choice([a for a in legal_actions(state) if a != PASS])
                trace.append(action)
                state = apply_action(state, action).after
            if state.board_key not in seen:
                seen.add(state.board_key)
                break
        yield {"start_id": f"prefix-{length:02d}-accepted-{pair // 8:02d}", "trace": trace,
               "state": {"stones": list(state.board_key), "komi": komi,
                         "topology_fingerprint": topology.fingerprint, "side_to_move": int(state.side_to_move)}}


class TorusBoardArenaProfile(_RunOwnedTorus9ProfileMixin, Torus9ArenaProfile):
    def __init__(self, *, size, **kwargs):
        if not kwargs["five_channel"] or kwargs["referee"] != "golden":
            raise ValueError("Large-board Arena requires Golden and five-channel checkpoints")
        self.board = BoardSpec(size, size, kwargs["komi"])
        self.topology = self.board.graph
        self.policy_size = self.board.action_count
        self.run_id_prefix = self.board.name + "-arena"
        self.worker_process_prefix = "arena-" + self.board.name + "-worker"
        super().__init__(**kwargs)

    def matches_metadata(self, metadata):
        if metadata.get("architecture_id") == BOARD_ARCHITECTURE_ID:
            return board_from_metadata(metadata) == self.board
        return (metadata.get("architecture_id") in (M137_FIVE_CHANNEL_ARCHITECTURE_ID, SCRATCH_ARCHITECTURE_ID)
                and board_from_metadata(metadata) == TORUS9 and super().matches_metadata(metadata))

    def load_parent_model(self, identity, device):
        source = super().load_parent_model(identity, device)
        if source.board == self.board:
            return source.eval()
        return inference_board_model(source, self.board)

    def select_starts(self, master_seed, pairs, *, komi, offset_pairs=0):
        if komi != self.komi or offset_pairs or pairs <= 0:
            raise ValueError("Expected complete generated pairs for the selected board")
        return paired_starts(self.topology, komi, master_seed, pairs)

    def build_tasks(self, **kwargs):
        workload = kwargs.get("workload") or {}
        if any(key in workload for key in ("startset_path", "pair_indices", "game_ids")):
            raise ValueError("Large-board Arena requires complete generated pairs")
        return super().build_tasks(**kwargs)

    def restore_start(self, task):
        state = initial_state(topology=self.topology, komi=self.komi)
        for action in task["trace"]:
            state = apply_action(state, action).after
        if task["state"] != {"stones": list(state.board_key), "komi": self.komi,
                             "topology_fingerprint": self.topology.fingerprint,
                             "side_to_move": int(state.side_to_move)}:
            raise ValueError("Arena start history or geometry mismatch")
        return state

    def _build_five_channel_observation(self, state, legal_context):
        return build_five_channel_observation(state, self.board, legal_context=legal_context)

    def scientific_contract(self, config):
        return {**super().scientific_contract(config), "board_size": self.board.width,
                "topology_fingerprint": self.topology.fingerprint, "policy_size": self.policy_size,
                "start_generator": self.board.name + "-evaluation-starts-v2"}

    def summarize(self, records, **kwargs):
        if any(row["topology_fingerprint"] != self.topology.fingerprint or row["komi"] != self.komi
               for row in records):
            raise ValueError("Arena result board mismatch")
        return {**super().summarize(records, **kwargs), "board_size": self.board.width,
                "topology_fingerprint": self.topology.fingerprint, "historical_golden_elo": False}
