"""One strict construction and loading boundary for Golden five-channel models."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict

import torch

from .board_spec import BoardSpec, TORUS9, TORUS9_RULES
from .neural import model_hash
from .torus9_m137_5ch import (
    RULES_ARCHITECTURE_ID, RULE_CHANNELS, BOARD_ARCHITECTURE_ID, M137_FIVE_CHANNEL_ARCHITECTURE_ID, M137_FIVE_CHANNEL_CHANNELS,
    SCRATCH_ARCHITECTURE_ID, SCRATCH_ARCHITECTURE_IDS, SIZE_ARCHITECTURE_ID,
    MLV_ARCHITECTURE_ID, RESTNET_ARCHITECTURE_ID, KATAGO_NBT_ARCHITECTURE_ID, MultiValueGraphNet,
    KOMI_ARCHITECTURE_ID, KomiConditionedGraphNet, ScratchGraphNet, SizeConditionedGraphNet, Torus9M137FiveChannelGraphNet,
)


def new_model(*, hidden: int, blocks: int, board: BoardSpec = TORUS9, architecture_id: str | None = None):
    if architecture_id == RESTNET_ARCHITECTURE_ID:
        from .restnet import ResTNet
        return ResTNet(hidden=hidden, blocks=blocks, board=board)
    if architecture_id == KATAGO_NBT_ARCHITECTURE_ID:
        from .katago_nbt import KataGoNBT5Torus
        return KataGoNBT5Torus(hidden=hidden, blocks=blocks, board=board)
    if architecture_id == MLV_ARCHITECTURE_ID:
        return MultiValueGraphNet(hidden=hidden, blocks=blocks, board=board)
    if architecture_id == KOMI_ARCHITECTURE_ID:
        return KomiConditionedGraphNet(hidden=hidden, blocks=blocks, board=board)
    if architecture_id == SIZE_ARCHITECTURE_ID:
        return SizeConditionedGraphNet(hidden=hidden, blocks=blocks, board=board)
    model = ScratchGraphNet(hidden=hidden, blocks=blocks, board=board)
    if architecture_id is not None and architecture_id != model.architecture_id:
        raise ValueError("Invalid scratch architecture for selected board")
    return model


def channels(board):
    return list(RULE_CHANNELS if board == TORUS9_RULES else M137_FIVE_CHANNEL_CHANNELS)


def model_metadata(model, *, referee=None):
    board = model.board
    if board == TORUS9_RULES and referee is None:
        raise ValueError("Missing rule-conditioned referee")
    return {
        "architecture_id": model.architecture_id, "architecture_config": model.architecture_config,
        "board_spec": asdict(board), "observation_channels": channels(board),
        "observation_shape": list(board.observation_shape), "komi": board.komi,
        "target_fingerprint": board.target_fingerprint(referee), "model_hash": model_hash(model),
        "training_ready": True, **({"referee": referee} if referee is not None else {}),
    }


def board_from_metadata(meta):
    # Both historical IDs have an unambiguous, fixed geometry. Never infer a
    # topology from tensor dimensions or silently default a new architecture.
    if "board_spec" not in meta:
        if meta.get("architecture_id") not in (M137_FIVE_CHANNEL_ARCHITECTURE_ID, SCRATCH_ARCHITECTURE_ID):
            raise ValueError("Missing board_spec for five-channel architecture")
        return TORUS9
    try:
        board = BoardSpec(**meta["board_spec"])
    except TypeError as exc:
        raise ValueError("Malformed board_spec") from exc
    if asdict(board) != meta["board_spec"]:
        raise ValueError("Incomplete board_spec")
    return board


def model_from_metadata(meta, *, expected_board=None):
    board = board_from_metadata(meta)
    if expected_board is not None and board != expected_board:
        raise ValueError("Checkpoint board differs from the requested board")
    config = meta.get("architecture_config")
    if not isinstance(config, Mapping):
        raise ValueError("Missing architecture_config")
    architecture = meta.get("architecture_id")
    if architecture == M137_FIVE_CHANNEL_ARCHITECTURE_ID and board == TORUS9:
        if config.get("training_contract") is None:
            model = Torus9M137FiveChannelGraphNet()
        else:
            from .torus9_adaptation import AdaptationModel
            model = AdaptationModel()
    elif architecture in (*SCRATCH_ARCHITECTURE_IDS, BOARD_ARCHITECTURE_ID, RULES_ARCHITECTURE_ID):
        model = new_model(hidden=config.get("hidden"), blocks=config.get("blocks"), board=board,
                          architecture_id=architecture)
    else:
        raise ValueError("Unknown five-channel architecture")
    bind_checkpoint_search(model, meta)
    validate_metadata(model, meta)
    return model


def bind_checkpoint_search(model, meta):
    """Bind a newly constructed NBT5 before strict config and hash validation."""
    if model.architecture_id != KATAGO_NBT_ARCHITECTURE_ID:
        return
    config = meta.get("architecture_config")
    multi = config.get("multi_value") if isinstance(config, Mapping) else None
    mode = multi.get("search") if isinstance(multi, Mapping) else None
    if mode not in (MultiValueGraphNet.search_mode, type(model).search_mode):
        raise ValueError("Incompatible checkpoint search mode")
    model.search_mode = mode


def validate_metadata(model, meta):
    board = model.board
    config = meta.get("architecture_config")
    if board == TORUS9_RULES and (meta.get("referee") is None or meta.get("observation_channels") != channels(board)):
        raise ValueError("Missing rule-conditioned checkpoint metadata")
    if (board_from_metadata(meta) != board or meta.get("architecture_id") != model.architecture_id
            or config != model.architecture_config
            or meta.get("observation_shape") != list(board.observation_shape)
            or meta.get("observation_channels", channels(board)) != channels(board)
            or meta.get("topology_fingerprint", board.graph.fingerprint) != board.graph.fingerprint
            or meta.get("topology_id", board.graph.topology_id) != board.graph.topology_id):
        raise ValueError("Incompatible checkpoint architecture, topology or observation metadata")
    if config.get("training_ready") and not meta.get("diagnostic_only"):
        if (meta.get("komi") != board.komi or meta.get("training_ready", True) is not True
                or meta.get("target_fingerprint") != board.target_fingerprint(meta.get("referee"))):
            raise ValueError("Checkpoint target/komi mismatch")


def restore_weights(model, state, expected_hash):
    # A persisted adjacency is part of historical hashes, but is never an
    # authority for the graph, even when its tensor shape happens to match.
    for name, value in model.named_buffers():
        if name.endswith(".neighbors"):
            stored = state.get(name)
            if (not isinstance(stored, torch.Tensor) or stored.dtype != value.dtype
                    or not torch.equal(stored.cpu(), value.cpu())):
                raise ValueError("Checkpoint neighbors differ from canonical topology")
    model.load_state_dict(state, strict=True)
    if not torch.isfinite(torch.cat([p.detach().flatten() for p in model.parameters()])).all():
        raise ValueError("Nonfinite checkpoint parameters")
    if model_hash(model) != expected_hash:
        raise ValueError("Checkpoint model hash mismatch")
    return model


def load_model(raw, *, device="cpu", expected_board=None, metadata=None):
    meta = metadata if metadata is not None else raw["metadata"]
    if metadata is not None and any(meta.get(k) != v for k, v in raw.get("metadata", {}).items()):
        raise ValueError("Checkpoint payload disagrees with metadata")
    model = model_from_metadata(meta, expected_board=expected_board)
    digest = meta.get("model_hash", meta.get("converted_model_hash"))
    return restore_weights(model, raw["model_state_dict"], digest).to(device)


def restore_model(model, raw):
    """Load in place so the optimizer keeps its original parameter references."""
    meta = raw["metadata"]
    validate_metadata(model, meta)
    return restore_weights(model, raw["model_state_dict"], meta["model_hash"])


def transfer_model(source, board: BoardSpec):
    """Explicit size change. Copy all learned tensors and rebuild graph buffers."""
    if not source.architecture_config.get("training_ready"):
        raise ValueError("Board transfer requires a training-ready model")
    return _copy_to_board(source, board)


def inference_board_model(source, board: BoardSpec):
    """Also allow the inference-only, folded M137 weights for Arena."""
    if (not isinstance(source, (ScratchGraphNet, Torus9M137FiveChannelGraphNet))
            or not source.board.is_torus9_5ch or board.input_channels != 5):
        raise ValueError("Arena transfer requires a five-channel Torus9 network")
    return _copy_to_board(source, board, inference_only=True).eval().requires_grad_(False)


def _copy_to_board(source, board, *, inference_only=False):
    architecture = source.architecture_id if isinstance(source, SizeConditionedGraphNet) else None
    if inference_only and architecture == MLV_ARCHITECTURE_ID:
        target = MultiValueGraphNet(hidden=source.hidden, blocks=source.blocks_count,
                                    board=board, inference_only=True)
    elif inference_only and architecture == RESTNET_ARCHITECTURE_ID:
        from .restnet import ResTNet
        target = ResTNet(hidden=source.hidden, blocks=source.blocks_count, board=board, inference_only=True)
    elif inference_only and architecture == KATAGO_NBT_ARCHITECTURE_ID:
        from .katago_nbt import KataGoNBT5Torus
        target = KataGoNBT5Torus(hidden=source.hidden, blocks=source.blocks_count, board=board, inference_only=True)
    else:
        target = new_model(hidden=source.hidden, blocks=source.blocks_count, board=board,
                           architecture_id=architecture)
    if architecture == KATAGO_NBT_ARCHITECTURE_ID:
        target.search_mode = source.search_mode
    parameters = dict(source.named_parameters())
    if parameters.keys() != dict(target.named_parameters()).keys():
        raise ValueError("Incompatible parameter names for board transfer")
    # Keep only the target's persistent buffers. Derived geometry stays local.
    learned_buffers = _shared_statistics(source)
    target.load_state_dict({**target.state_dict(), **parameters, **learned_buffers}, strict=True)
    return target.to(next(source.parameters()).device)


def _shared_statistics(source):
    # BatchNorm running statistics are learned state, not board geometry.
    return {name: buf for name, buf in source.named_buffers()
            if source.architecture_id == RESTNET_ARCHITECTURE_ID
            and name.endswith((".running_mean", ".running_var", ".num_batches_tracked"))}


def shared_board_model(source, board: BoardSpec):
    """Keep canonical graph buffers per size and one set of live Adam parameters."""
    if not isinstance(source, ScratchGraphNet) or not source.board.is_torus9_5ch or board.input_channels != 5:
        raise ValueError("Expected a five-channel Torus9 scratch model")
    if board == source.board:
        return source
    # A new geometry view copies all learned state. Its temporary random
    # initialization must not advance the learner RNG (e.g. after resume).
    # Preserve the established V5 contract and isolate only NBT5.
    if source.architecture_id == KATAGO_NBT_ARCHITECTURE_ID:
        with torch.random.fork_rng(devices=[]):
            target = transfer_model(source, board)
    else:
        target = transfer_model(source, board)
    parameters = dict(source.named_parameters())
    target.load_state_dict({**target.state_dict(), **parameters, **_shared_statistics(source)}, strict=True, assign=True)
    if any(p is not parameters[name] for name, p in target.named_parameters()):
        raise RuntimeError("Board view lost shared parameters")
    return target


def extend_rule_inputs(source):
    """Zero-initialize only the additional input columns for a fresh lineage."""
    if (not isinstance(source, ScratchGraphNet) or source.board != TORUS9
            or source.architecture_id != SCRATCH_ARCHITECTURE_ID):
        raise ValueError("Rule conditioning requires a Torus9 scratch or derived ordinary parent")
    target = new_model(hidden=source.hidden, blocks=source.blocks_count, board=TORUS9_RULES)
    state = source.state_dict()
    key = "input_projection.weight"
    state[key] = torch.nn.functional.pad(state[key], (0, TORUS9_RULES.input_channels - TORUS9.input_channels))
    target.load_state_dict(state, strict=True)
    return target.to(next(source.parameters()).device)
