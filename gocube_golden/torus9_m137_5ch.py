"""Five-channel Torus models, including the inference-only M137 conversion.

The legacy six-channel model and loader remain untouched.  This module owns
the explicitly derived architecture and the deterministic 6->5 conversion;
it deliberately does not expose an optimizer conversion or a training path.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

import torch

from .board_spec import BoardSpec, TORUS9, TORUS9_RULES
from . import multi_value
from .neural import model_hash
from .provenance import file_sha256
from .rules import LegalActionContext, prepare_legal_actions
from .search import Evaluation, SearchError
from .state import BLACK, WHITE, GoldenState
from .torus9_contract import (
    TORUS9_ACTION_COUNT,
    TORUS9_CURRENT_ARCHITECTURE_ID,
    TORUS9_CURRENT_BLOCKS,
    TORUS9_CURRENT_HIDDEN,
    TORUS9_POINT_COUNT,
)
from .torus9_monolith import (
    TORUS9_TOPOLOGY_FINGERPRINT,
    Torus9CurrentGraphNet,
    Torus9OwnershipScoreGraphNet,
    torus9_load_checkpoint,
)


M137_FIVE_CHANNEL_ARCHITECTURE_ID = "GoldenGraphNetV2-Torus9-M137-5CH"
M137_FIVE_CHANNEL_CHANNELS = (
    "own_stones",
    "opponent_stones",
    "side_to_move_color",
    "previous_pass",
    "legal_point_mask",
)
RULES_ARCHITECTURE_ID = "GoldenGraphNetV2-Torus9-Rules-v1"
RULE_CHANNELS = M137_FIVE_CHANNEL_CHANNELS + (
    "territory_scoring", "first_or_second_encore", "second_encore",
    "move_bonus_for_player", "ko_recap_blocked", "second_start_own", "second_start_opponent",
)
M137_FIVE_CHANNEL_FORMULA = (
    "W5 = W[:, 0:5]; b5 = b + 0.5 * W[:, 5]; "
    "all remaining parameters copied without modification"
)


class Torus9M137FiveChannelGraphNet(Torus9CurrentGraphNet):
    """The M137-derived network with no komi input channel."""

    architecture_id = M137_FIVE_CHANNEL_ARCHITECTURE_ID

    def __init__(self, *, training_ready: bool = False, training_contract: str | None = None) -> None:
        super().__init__(hidden=TORUS9_CURRENT_HIDDEN, blocks=TORUS9_CURRENT_BLOCKS)
        self.architecture_id = M137_FIVE_CHANNEL_ARCHITECTURE_ID
        self.input_projection = torch.nn.Linear(5, TORUS9_CURRENT_HIDDEN)
        self._training_ready = bool(training_ready)
        self._training_contract = training_contract

    @property
    def architecture_config(self) -> dict[str, object]:
        config = super().architecture_config
        config["architecture_id"] = M137_FIVE_CHANNEL_ARCHITECTURE_ID
        config["input_channels"] = 5
        config["source_architecture_id"] = TORUS9_CURRENT_ARCHITECTURE_ID
        config["source_checkpoint"] = "M137"
        config["conversion"] = "linear-input-komi-fold-v1"
        if self._training_contract is not None:
            config["training_contract"] = self._training_contract
        config["training_ready"] = self._training_ready
        return config

    def encode(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.ndim == 2:
            observation = observation.unsqueeze(0)
        if observation.ndim != 3 or tuple(observation.shape[1:]) != self.board.observation_shape:
            raise ValueError(f"Expected batched observations of shape {self.board.observation_shape}")
        nodes = self.project_input(observation)
        for block in self.blocks:
            nodes = block(nodes)
        return torch.nn.functional.relu(self.output_norm(nodes))

    def project_input(self, observation: torch.Tensor) -> torch.Tensor:
        """Return the folded first-projection activation used at inference."""

        if observation.ndim == 2:
            observation = observation.unsqueeze(0)
        if observation.ndim != 3 or tuple(observation.shape[1:]) != self.board.observation_shape:
            raise ValueError(f"Expected batched observations of shape {self.board.observation_shape}")
        # Keep stored parameters and returned activations in FP32, but use
        # FP64 accumulation for this inference-only folded affine boundary.
        # This removes backend-dependent width/order rounding from the 6->5
        # identity before the shared residual trunk.
        projection_input = observation.transpose(1, 2)
        return torch.nn.functional.linear(
            projection_input.to(dtype=torch.float64),
            self.input_projection.weight.to(dtype=torch.float64),
            self.input_projection.bias.to(dtype=torch.float64),
        ).to(dtype=projection_input.dtype)


SCRATCH_ARCHITECTURE_ID = "GoldenGraphNetV2-Torus9-5CH"
BOARD_ARCHITECTURE_ID = "GoldenGraphNetV2-Torus-5CH"
SIZE_ARCHITECTURE_ID = "GoldenGraphNetV3-Torus-5CH"
KOMI_ARCHITECTURE_ID = "GoldenGraphNetV4-Torus-5CH"
MLV_ARCHITECTURE_ID = "GoldenGraphNetV5-Torus-5CH-MLV"
RESTNET_ARCHITECTURE_ID = "GoldenResTNet-RRTRRT-Torus-5CH-MLV-v1"
KATAGO_NBT_ARCHITECTURE_ID = "KataGoNBT5-Torus-5CH-MLV"
COLLECTION_MLV_ARCHITECTURE_IDS = (MLV_ARCHITECTURE_ID, KATAGO_NBT_ARCHITECTURE_ID)
MLV_ARCHITECTURE_IDS = (*COLLECTION_MLV_ARCHITECTURE_IDS, RESTNET_ARCHITECTURE_ID)
KOMI_ARCHITECTURE_IDS = (KOMI_ARCHITECTURE_ID, *MLV_ARCHITECTURE_IDS)
SIZE_ARCHITECTURE_IDS = (SIZE_ARCHITECTURE_ID, *KOMI_ARCHITECTURE_IDS)
SCRATCH_ARCHITECTURE_IDS = (SCRATCH_ARCHITECTURE_ID, *SIZE_ARCHITECTURE_IDS)


class ScratchGraphNet(Torus9OwnershipScoreGraphNet):
    """The same 5CH trunk and four heads, with no M137 conversion provenance."""

    def __init__(self, *, hidden: int, blocks: int, board: BoardSpec = TORUS9):
        if type(hidden) is not int or type(blocks) is not int:
            raise ValueError("Torus9 width and depth must be integers")
        super().__init__(hidden=hidden, blocks=blocks, board=board)
        self.architecture_id = SCRATCH_ARCHITECTURE_ID if board == TORUS9 else BOARD_ARCHITECTURE_ID
        if board == TORUS9_RULES:
            self.architecture_id = RULES_ARCHITECTURE_ID
        self.input_projection = torch.nn.Linear(board.input_channels, hidden)

    encode = Torus9M137FiveChannelGraphNet.encode
    project_input = Torus9M137FiveChannelGraphNet.project_input
    forward_auxiliary = Torus9CurrentGraphNet.forward_auxiliary

    @property
    def architecture_config(self):
        return {**super().architecture_config, "input_channels": self.board.input_channels,
                **({"observation_channels": list(RULE_CHANNELS)} if self.board == TORUS9_RULES else {}),
                "explicit_symmetry_augmentation": False, "training_contract": self.board.target_fingerprint(),
                "training_ready": True}

    @classmethod
    def from_metadata(cls, meta):
        from .model_factory import model_from_metadata
        model = model_from_metadata(meta)
        if not isinstance(model, cls):
            raise ValueError("Expected scratch architecture")
        return model


class SizeConditionedGraphNet(ScratchGraphNet):
    """Scratch 5CH network with a board-wide input and direct WDL, PASS and score biases."""

    def __init__(self, *, hidden: int, blocks: int, board: BoardSpec = TORUS9):
        if board.input_channels != 5:
            raise ValueError("Size conditioning requires a five-channel board")
        super().__init__(hidden=hidden, blocks=blocks, board=board)
        self.architecture_id = SIZE_ARCHITECTURE_ID
        # One geometry per batch. Recompute from BoardSpec for each board view,
        # including inference on sizes unseen in training. Never read it from weights.
        self.register_buffer("size_features", torch.tensor([
            (math.sqrt(board.point_count) - 9.) / 10.,
            1. - TORUS9.score_scale / board.score_scale,
        ]), persistent=False)
        self.size_input = torch.nn.Linear(2, hidden, bias=False)
        self.size_wdl_pass = torch.nn.Linear(2, board.wdl_classes + 1, bias=False)
        self.size_score = torch.nn.Linear(2, 1, bias=False)
        # A small initial signal avoids large random shifts in normalized score.
        for projection in (self.size_input, self.size_wdl_pass, self.size_score):
            torch.nn.init.normal_(projection.weight, std=0.01)

    @property
    def architecture_config(self):
        return {**super().architecture_config, "size_conditioning": {
            "features": ["(sqrt(points)-9)/10", "1-81.5/(points+0.5)"],
            "projections": ["input", "wdl_pass", "score"],
        }}

    def project_input(self, observation):
        return super().project_input(observation) + self.size_input(self.size_features)

    def pass_value_from_nodes(self, nodes):
        pass_logit, value = super().pass_value_from_nodes(nodes)
        offsets = self.size_wdl_pass(self.size_features)
        return pass_logit + offsets[-1:], value + offsets[:-1]

    def score_from_nodes(self, nodes):
        return super().score_from_nodes(nodes) + self.size_score(self.size_features)


class KomiConditionedGraphNet(SizeConditionedGraphNet):
    """V3 geometry plus a global white bonus signed for the player to move."""

    def __init__(self, *, hidden: int, blocks: int, board: BoardSpec = TORUS9):
        super().__init__(hidden=hidden, blocks=blocks, board=board)
        self.architecture_id = KOMI_ARCHITECTURE_ID
        self.komi_input = torch.nn.Linear(1, hidden, bias=False)
        torch.nn.init.normal_(self.komi_input.weight, std=0.01)

    @property
    def architecture_config(self):
        return {**super().architecture_config, "komi_conditioning": {
            "source": "board_spec.komi", "feature": "-side_to_move_color*komi/sqrt(points)",
            "projection": "input",
        }}

    def project_input(self, observation):
        nodes = super().project_input(observation)
        # Plane 2 is constant across points (+1 black, -1 white). One
        # projection per position, broadcast to every point before the trunk.
        color = observation[..., 2, :1].reshape(-1, 1)
        bonus = color * (-self.board.komi / math.sqrt(self.board.point_count))
        return nodes + self.komi_input(bonus).unsqueeze(1)


class MultiValueGraphNet(KomiConditionedGraphNet):
    """V5 adds a single shared, integer area head to the V4 trunk."""

    search_mode = "primary-at-1.5-else-area-tail-v1"

    def __init__(self, *, hidden: int, blocks: int, board: BoardSpec, inference_only=False):
        multi_value.check_condition(board.width, board.komi, inference_only=inference_only)
        if board.width != board.height:
            raise ValueError("V5 requires a square torus")
        super().__init__(hidden=hidden, blocks=blocks, board=board)
        self.architecture_id = MLV_ARCHITECTURE_ID
        # Share the scoring function across all margins. No untrained outer
        # rows appear when a Torus9 checkpoint is first evaluated on Torus19.
        channels = multi_value.AREA_CHANNELS
        self.area_context = torch.nn.Linear(hidden, channels)
        self.area_offset = torch.nn.Linear(2, channels, bias=False)
        self.area_logit = torch.nn.Linear(channels, 1, bias=False)
        n = board.point_count
        margin = torch.arange(-n, n + 1, dtype=torch.float32)
        coords = torch.stack((margin / math.sqrt(n), margin.remainder(2) - 0.5), dim=1)
        self.register_buffer("area_coordinates", coords, persistent=False)

    @property
    def architecture_config(self):
        cfg = super().architecture_config
        cfg["auxiliary_variant"] = "wdl+ownership+score+area-distribution-v1"
        cfg["heads"]["area_logits"] = [2 * self.board.point_count + 1]
        cfg["multi_value"] = {
            "bins": "integer-own-minus-opponent-area-before-komi",
            "coordinates": ["margin/sqrt(points)", "odd(margin)-0.5"],
            "channels": multi_value.AREA_CHANNELS, "komi": list(multi_value.KOMI),
            "loss": "area-nll+mean-threshold-nll-v1",
            "search": self.search_mode,
        }
        return cfg

    def area_from_nodes(self, nodes):
        context = self.area_context(nodes.mean(1)).unsqueeze(1)
        offsets = self.area_offset(self.area_coordinates)
        return self.area_logit(torch.relu(context + offsets)).squeeze(-1)

    def forward_training(self, observation):
        """All five supervised heads, one trunk pass. WDL is always factual."""
        nodes = self.encode(observation)
        policy, value = self.policy_value_from_nodes(nodes)
        return (policy, value, self.ownership_head(nodes), self.score_from_nodes(nodes).squeeze(-1),
                self.area_from_nodes(nodes))

    def forward(self, observation):
        """Search interface used by the evaluator, self-play broker and Arena."""
        nodes = self.encode(observation)
        policy, value = self.policy_value_from_nodes(nodes)
        if self.use_direct_wdl:
            return policy, value
        return policy, self.area_search_logits(observation, self.area_from_nodes(nodes))

    @property
    def use_direct_wdl(self):
        return self.search_mode == MultiValueGraphNet.search_mode and self.board.komi == TORUS9.komi

    def area_search_logits(self, observation, area_logits):
        """Convert the factual komi threshold to logits for the common WDL transport."""
        color = observation[..., 2, 0].reshape(-1)
        wdl = multi_value.score_wdl(area_logits, color, self.board.komi)[:, 0]
        finite = torch.finfo(wdl.dtype)
        return wdl.clamp_min(finite.tiny).log().masked_fill(wdl == 0, finite.min)


def build_m137_five_channel_observation(
    state: GoldenState,
    *,
    legal_context: LegalActionContext | None = None,
) -> torch.Tensor:
    """Build exactly `[5,81]`; referee komi is intentionally not consulted."""

    if state.is_terminal:
        raise ValueError("Terminal Torus9 states must never be observed")
    if state.topology.fingerprint != TORUS9_TOPOLOGY_FINGERPRINT:
        raise ValueError("M137-derived observation requires canonical Torus9")
    return build_five_channel_observation(state, TORUS9, legal_context=legal_context)


def build_five_channel_observation(state: GoldenState, board: BoardSpec, *, legal_context=None):
    """Komi is a referee setting and never appears in these five planes."""
    if state.is_terminal or state.topology.fingerprint != board.graph.fingerprint:
        raise ValueError("Expected a nonterminal state on the selected board")
    if board == TORUS9_RULES:
        context = legal_context if legal_context is not None else state.context()
    else:
        context = legal_context if legal_context is not None else prepare_legal_actions(state)
    context.assert_compatible(state)
    own = state.side_to_move
    other = WHITE if own == BLACK else BLACK
    observation = torch.zeros(board.observation_shape, dtype=torch.float32)
    for point, stone in enumerate(state.stones):
        observation[0, point] = float(stone == own)
        observation[1, point] = float(stone == other)
    observation[2].fill_(1.0 if own == BLACK else -1.0)
    observation[3].fill_(1.0 if state.consecutive_passes == 1 else 0.0)
    observation[4].copy_(torch.tensor(context.action_mask[:board.point_count], dtype=torch.float32))
    if board == TORUS9_RULES:
        observation[5].fill_(float(state.profile == "japanese"))
        observation[6].fill_(float(state.phase >= 1))
        observation[7].fill_(float(state.phase == 2))
        observation[8].fill_(state.white_bonus * (1 if own == WHITE else -1) / board.width)
        observation[9, list(state.blocked)] = 1
        start = torch.tensor(state.second_start)
        observation[10] = start == own
        observation[11] = start == other
    return observation


def rule_search_logits(model, batch, *, wdl_only=False):
    """Transport normalized W-L plus static score utility over the search-only WDL slot.

    The supervised WDL logits, policy, ownership and score heads remain independent.
    The old network gets the same utility in cross-architecture Arena matches.
    """
    from .torus9_rules import SCORE_RADIUS, SCORE_WEIGHT
    nodes = model.encode(batch[:, :model.board.input_channels])
    policy, value = model.policy_value_from_nodes(nodes)
    if wdl_only:
        return policy, value
    margin = model.score_from_nodes(nodes) * model.board.score_scale
    static = (2 / math.pi) * torch.atan(margin / SCORE_RADIUS)
    win, draw, loss = value.softmax(1).split(1, dim=1)
    half = SCORE_WEIGHT * 0.5
    probabilities = torch.cat((win + half * (1 + static), draw, loss + half * (1 - static)), dim=1)
    return policy, probabilities.clamp_min(1e-30).log()


def load_canonical_m137(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[Torus9CurrentGraphNet, dict[str, object]]:
    """Load and validate the six-channel canonical checkpoint."""

    path = Path(checkpoint_path).resolve()
    metadata_path = path.with_suffix(".metadata.json")
    import json

    raw = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("M137 metadata must be an object")
    model = Torus9CurrentGraphNet()
    loaded = torus9_load_checkpoint(
        path,
        model=model,
        expected={"model_hash": raw.get("model_hash")},
        device=device,
    )
    return model, dict(loaded)


def convert_m137_model(
    source_model: Torus9CurrentGraphNet,
) -> Torus9M137FiveChannelGraphNet:
    """Apply the exact first-layer affine conversion and copy all other weights."""

    target = Torus9M137FiveChannelGraphNet()
    source_state = source_model.state_dict()
    target_state = target.state_dict()
    source_weight = source_model.input_projection.weight.detach()
    source_bias = source_model.input_projection.bias.detach()
    with torch.no_grad():
        target.input_projection.weight.copy_(source_weight[:, :5])
        target.input_projection.bias.copy_(source_bias + 0.5 * source_weight[:, 5])
    for name, value in source_state.items():
        if name in {"input_projection.weight", "input_projection.bias"}:
            continue
        if name not in target_state:
            raise ValueError(f"M137 conversion target is missing parameter {name}")
        target_state[name].copy_(value)
    target.load_state_dict(target_state, strict=True)
    return target


def save_converted_checkpoint(
    path: str | Path,
    *,
    model: Torus9M137FiveChannelGraphNet,
    source_checkpoint: Path,
    source_metadata: Mapping[str, object],
    converter_git_commit: str,
) -> dict[str, object]:
    """Persist a model-only derived checkpoint; optimizer state is never saved."""

    destination = Path(path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "checkpoint_schema_version": 1,
        "checkpoint_label": "M137-5CH-derived",
        "architecture_id": M137_FIVE_CHANNEL_ARCHITECTURE_ID,
        "architecture_config": model.architecture_config,
        "observation_shape": [5, TORUS9_POINT_COUNT],
        "source_architecture_id": source_metadata.get("architecture_id"),
        "source_checkpoint": "M137",
        "source_checkpoint_sha256": file_sha256(source_checkpoint),
        "source_model_hash": source_metadata.get("model_hash"),
        "converted_model_hash": model_hash(model),
        "converter_git_commit": converter_git_commit,
        "conversion_formula": M137_FIVE_CHANNEL_FORMULA,
        "optimizer_conversion": "not_performed",
        "training_ready": False,
        "parent_lineage": "torus9-m125-continuous-v2-gen6-20260922-v1",
        "parent_checkpoint": "M137",
        "topology_id": "torus-9x9-row-major-v1",
        "topology_fingerprint": TORUS9_TOPOLOGY_FINGERPRINT,
        "heads": {
            "policy": [TORUS9_ACTION_COUNT],
            "wdl": [3],
            "ownership": [TORUS9_POINT_COUNT, 3],
            "score": [1],
        },
    }
    torch.save(
        {
            "checkpoint_schema_version": 1,
            "metadata": metadata,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": None,
        },
        destination,
    )
    metadata["artifact_sha256"] = file_sha256(destination)
    destination.with_suffix(".metadata.json").write_text(
        __import__("json").dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


class Torus9M137FiveChannelEvaluator:
    """Five-channel inference boundary, including legacy M137 conversions."""

    def __init__(
        self,
        model: Torus9M137FiveChannelGraphNet | ScratchGraphNet,
        *,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()
        self.nn_evaluations = 0

    def evaluate(
        self,
        state: GoldenState,
        *,
        legal_context: LegalActionContext | None = None,
    ) -> Evaluation:
        if self.model.architecture_id in KOMI_ARCHITECTURE_IDS and state.komi != self.model.board.komi:
            raise ValueError("V4/V5 evaluator requires a board view matching the game komi")
        observation = build_five_channel_observation(state, self.model.board, legal_context=legal_context).to(self.device)
        with torch.inference_mode():
            if self.model.board == TORUS9_RULES:
                policy_logits, value_logits = rule_search_logits(self.model, observation.unsqueeze(0))
            else:
                policy_logits, value_logits = self.model(observation.unsqueeze(0))
            policy = torch.softmax(policy_logits[0], dim=0)
            wdl = torch.softmax(value_logits[0], dim=0)
        self.nn_evaluations += 1
        policy_values = tuple(float(value) for value in policy.detach().cpu())
        wdl_values = tuple(float(value) for value in wdl.detach().cpu())
        if len(policy_values) != self.model.board.action_count or len(wdl_values) != self.model.board.wdl_classes:
            raise SearchError("Five-channel neural head shape drift")
        if any(not math.isfinite(value) or value < 0.0 for value in policy_values + wdl_values):
            raise SearchError("Five-channel neural output is non-finite")
        return Evaluation(policy=policy_values, wdl=wdl_values)


__all__ = [
    "BOARD_ARCHITECTURE_ID",
    "SCRATCH_ARCHITECTURE_ID",
    "SCRATCH_ARCHITECTURE_IDS",
    "SIZE_ARCHITECTURE_ID",
    "SIZE_ARCHITECTURE_IDS",
    "KOMI_ARCHITECTURE_ID",
    "KOMI_ARCHITECTURE_IDS",
    "MLV_ARCHITECTURE_ID",
    "MLV_ARCHITECTURE_IDS",
    "RESTNET_ARCHITECTURE_ID",
    "KATAGO_NBT_ARCHITECTURE_ID",
    "MultiValueGraphNet",
    "KomiConditionedGraphNet",
    "ScratchGraphNet",
    "SizeConditionedGraphNet",
    "build_five_channel_observation",
    "M137_FIVE_CHANNEL_ARCHITECTURE_ID",
    "M137_FIVE_CHANNEL_CHANNELS",
    "M137_FIVE_CHANNEL_FORMULA",
    "Torus9M137FiveChannelGraphNet",
    "Torus9M137FiveChannelEvaluator",
    "build_m137_five_channel_observation",
    "convert_m137_model",
    "load_canonical_m137",
    "save_converted_checkpoint",
]
