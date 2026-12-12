"""Zero-shot M313 and S118000 evaluation. Only the graph buffers depend on board size."""
import random
from statistics import mean

import torch

from gocube_golden.board_spec import BoardSpec
from gocube_golden.provenance import derive_seed, sha256_fingerprint
from gocube_golden.rules import apply_action, legal_actions
from gocube_golden.state import BLACK, PASS, initial_state
from gocube_golden.topology import TORUS_16X16
from gocube_golden.torus9_m137_5ch import ScratchGraphNet, Torus9M137FiveChannelGraphNet
from tools.arena_engine import ArenaExecutionConfig
from tools.arena_profiles import daoqi_referee
from tools.arena_profiles.torus9 import Torus9ArenaProfile

M313 = "sha256:85dc950373f2484a4eff601ab93c49ac36febc4b74ea9086e962dadcc124d30c"
S118000 = "sha256:2932903147de6aa4ca1aac6e79f03049094134f84af37ac4db58f0584c19e043"
M313_MODEL_HASH = "sha256:506c0850f82b9703566919cb181c40fb250980f1915dd670477ac868d83e75c0"
TORUS16_SOURCES = frozenset((M313, S118000))


class TransferredNet(Torus9M137FiveChannelGraphNet):
    @classmethod
    def transfer(cls, source):
        # Meta construction allocates no random weights. Bind every parameter
        # directly to its source storage before replacing adjacency buffers.
        with torch.device("meta"):
            if isinstance(source, ScratchGraphNet):
                model = ScratchGraphNet(hidden=source.hidden, blocks=len(source.blocks),
                                        board=BoardSpec(16, 16, 1.5))
            else:
                model = cls()
        adjacency = torch.tensor(TORUS_16X16.adjacency, device=source.input_projection.weight.device)
        state = source.state_dict()
        for key in state:
            if key.endswith(".neighbors"):
                state[key] = adjacency
        if not isinstance(source, ScratchGraphNet):
            for layer in model.modules():
                if "neighbors" in layer._buffers:
                    layer.neighbors = adjacency
        model.load_state_dict(state, strict=True, assign=True)
        params = dict(source.named_parameters())
        if params.keys() != dict(model.named_parameters()).keys() or any(
            not torch.equal(params[name], value) for name, value in model.named_parameters()
        ):
            raise ValueError("Zero-shot parameter mismatch")
        return model.eval().requires_grad_(False)

    @property
    def architecture_config(self):
        return {**super().architecture_config, "point_count": 256,
                "topology_fingerprint": TORUS_16X16.fingerprint,
                "heads": {"policy": [257], "value": [3], "ownership": [256, 3], "score": [1]}}

    def project_input(self, observation):
        if observation.ndim == 2:
            observation = observation.unsqueeze(0)
        if observation.ndim != 3 or observation.shape[1:] != (5, 256):
            raise ValueError("Expected [batch,5,256]")
        layer = self.input_projection
        return torch.nn.functional.linear(
            observation.transpose(1, 2).double(), layer.weight.double(), layer.bias.double()
        ).to(observation.dtype)

    def encode(self, observation):
        nodes = self.project_input(observation)
        for block in self.blocks:
            nodes = block(nodes)
        return torch.relu(self.output_norm(nodes))

    def policy_value_from_nodes(self, nodes):
        pooled = nodes.mean(dim=1)
        return torch.cat((self.point_policy(nodes).squeeze(-1), self.pass_policy(pooled)), 1), self.value_head(pooled)


def starts(master_seed, pairs, *, komi=1.5, offset_pairs=0):
    """Interleave eight uniform legal non-pass strata, two through sixteen plies."""
    if komi != 1.5 or offset_pairs:
        raise ValueError("Torus16 requires komi 1.5 and the complete generated corpus")
    seen = set()
    indices = [0] * 8
    for pair in range(pairs):
        stratum = pair % 8
        length = 2 * (stratum + 1)
        while True:
            rng = random.Random(derive_seed(master_seed, length, indices[stratum]))
            indices[stratum] += 1
            state = initial_state(topology=TORUS_16X16, komi=1.5)
            trace = []
            for _ in range(length):
                action = rng.choice([a for a in legal_actions(state) if a != PASS])
                trace.append(action)
                state = apply_action(state, action).after
            if state.board_key not in seen:
                seen.add(state.board_key)
                break
        yield {"start_id": f"prefix-{length:02d}-accepted-{pair // 8:02d}", "trace": trace,
               "state": {"stones": list(state.board_key), "komi": 1.5,
                         "topology_fingerprint": TORUS_16X16.fingerprint, "side_to_move": int(state.side_to_move)}}


class Torus16ArenaProfile(Torus9ArenaProfile):
    policy_size = 257
    topology = TORUS_16X16
    select_starts = staticmethod(starts)
    worker_process_prefix = "arena-torus16-worker"

    def __init__(self):
        super().__init__(profile_id="torus16", komi=1.5, five_channel=True, watchdog=3160, referee="daoqi")
        self.observation_shape = (5, 256)
        self._daoqi_contract = daoqi_referee.referee_contract(1.5, 16)

    def build_tasks(self, **kwargs):
        workload = kwargs.get("workload") or {}
        if any(key in workload for key in ("startset_path", "pair_indices", "game_ids")):
            raise ValueError("Torus16 requires complete generated pairs")
        return super().build_tasks(**kwargs)

    def load_identity(self, path):
        identity = super().load_identity(path)
        if identity.artifact_sha256 not in TORUS16_SOURCES:
            raise ValueError("Torus16 requires original M313 or S118000")
        self.observation_shape = (5, 256)
        return identity

    def load_parent_model(self, identity, device):
        return TransferredNet.transfer(super().load_parent_model(identity, device))

    @staticmethod
    def restore_start(task):
        state = initial_state(topology=TORUS_16X16, komi=1.5)
        for action in task["trace"]:
            state = apply_action(state, action).after
        if list(state.board_key) != task["state"]["stones"]:
            raise ValueError("Torus16 start history mismatch")
        return state

    @staticmethod
    def _build_five_channel_observation(state, legal_context):
        legal_context.assert_compatible(state)
        stones = torch.tensor(state.board_key)
        black = state.side_to_move == BLACK
        return torch.stack((stones == (1 if black else 2), stones == (2 if black else 1),
                            torch.full((256,), 1. if black else -1.),
                            torch.full((256,), float(state.consecutive_passes == 1)),
                            torch.tensor(legal_context.action_mask[:256])))

    def summarize(self, records, **kwargs):
        summary = super().summarize(records, **kwargs)
        summary["arena_contract_fingerprint"] = sha256_fingerprint(self.scientific_contract(
            ArenaExecutionConfig(games=len(records))))
        valid = [row for row in records if row["technical_termination"] is None]
        summary["mean_margin_candidate"] = mean(
            row["margin_black"] * (1 if row["candidate_black"] else -1) for row in valid
        ) if valid else None
        if records and records[0].get("candidate_model_hash") == M313_MODEL_HASH:
            summary["mean_margin_m313"] = summary["mean_margin_candidate"]
        summary["golden_margin_disagreements"] = sum(
            row["margin_black"] != row["golden_rescore_margin_black"] for row in valid
        )
        return summary
