"""Fail-closed observation policy for the Torus9 ``new_komi`` training line.

V4 reads the referee komi separately from BoardSpec. It must never be
encoded as a neural-network observation channel again. The historical M137
6-channel model is permitted only as a read-only conversion source.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .neural_observation_policy import (
    NO_KOMI_NEURAL_OBSERVATION_POLICY_ID,
    assert_no_komi_neural_observation_channels,
)
from .torus9_m137_5ch import (
    M137_FIVE_CHANNEL_ARCHITECTURE_ID, SCRATCH_ARCHITECTURE_IDS, BOARD_ARCHITECTURE_ID,
    M137_FIVE_CHANNEL_CHANNELS, RULES_ARCHITECTURE_ID, RULE_CHANNELS,
    KATAGO_NBT_ARCHITECTURE_ID,
)


NO_KOMI_OBSERVATION_POLICY_ID = "torus9-no-komi-observation-channel-v1"


def assert_new_komi_training_observation_contract(
    *,
    architecture_id: object,
    input_channels: object,
    observation_channels: Sequence[object],
) -> dict[str, object]:
    """Reject any trainable Torus9 contract with a komi observation plane."""
    channels = assert_no_komi_neural_observation_channels(
        observation_channels,
        context="Torus9 new_komi training observation",
    )
    if architecture_id == RULES_ARCHITECTURE_ID:
        if channels != RULE_CHANNELS or input_channels != len(RULE_CHANNELS):
            raise ValueError("Torus9 rule observation contract mismatch")
        return {"policy_id": NO_KOMI_OBSERVATION_POLICY_ID, "global_policy_id": NO_KOMI_NEURAL_OBSERVATION_POLICY_ID,
                "architecture_id": architecture_id, "input_channels": len(channels),
                "observation_channels": list(channels), "komi_channel": False}
    if int(input_channels) != 5 or len(channels) != 5:
        raise ValueError(
            "Torus9 new_komi training requires exactly 5 neural observation channels; "
            "legacy 6-channel networks are conversion-source only"
        )
    expected_channels = assert_no_komi_neural_observation_channels(
        M137_FIVE_CHANNEL_CHANNELS,
        context="canonical Torus9 5CH observation",
    )
    if channels != expected_channels:
        raise ValueError(
            "Torus9 new_komi training observation channels differ from the canonical 5CH contract"
        )
    if architecture_id not in (M137_FIVE_CHANNEL_ARCHITECTURE_ID, *SCRATCH_ARCHITECTURE_IDS, BOARD_ARCHITECTURE_ID):
        raise ValueError(
            "Torus9 new_komi training requires a known 5CH architecture; "
            "legacy architecture selection is forbidden"
        )
    return {
        "policy_id": NO_KOMI_OBSERVATION_POLICY_ID,
        "global_policy_id": NO_KOMI_NEURAL_OBSERVATION_POLICY_ID,
        "architecture_id": architecture_id,
        "input_channels": 5,
        "observation_channels": list(M137_FIVE_CHANNEL_CHANNELS),
        "komi_channel": False,
    }


def assert_new_komi_training_model(model: Any) -> dict[str, object]:
    """Validate a model before it can be used by the ``new_komi`` training path."""
    config = getattr(model, "architecture_config", None)
    if not isinstance(config, Mapping):
        raise ValueError("Torus9 training model has no architecture_config mapping")
    projection = getattr(model, "input_projection", None)
    in_features = getattr(projection, "in_features", None)
    if config.get("architecture_id") == KATAGO_NBT_ARCHITECTURE_ID:
        from torch.nn import Conv2d
        if not isinstance(projection, Conv2d) or projection.padding_mode != "circular":
            raise ValueError("KataGo NBT5 requires the circular input convolution")
        in_features = projection.in_channels
    if in_features is None:
        raise ValueError("Torus9 training model has no input projection width")
    channels = config.get("observation_channels", M137_FIVE_CHANNEL_CHANNELS)
    if isinstance(channels, (str, bytes)) or not isinstance(channels, Sequence):
        raise ValueError("Torus9 training observation_channels must be an ordered sequence")
    declared_input_channels = config.get("input_channels", in_features)
    if int(declared_input_channels) != int(in_features):
        raise ValueError("Torus9 training model input-channel metadata disagrees with the network")
    return assert_new_komi_training_observation_contract(
        architecture_id=config.get("architecture_id"),
        input_channels=in_features,
        observation_channels=channels,
    )


def assert_new_komi_training_checkpoint_metadata(
    metadata: Mapping[str, object],
) -> dict[str, object]:
    """Validate the bootstrap checkpoint before any future training binding uses it."""
    architecture = metadata.get("architecture_config")
    if not isinstance(architecture, Mapping):
        raise ValueError("Torus9 training checkpoint has no architecture_config mapping")
    from .model_factory import board_from_metadata
    board = board_from_metadata(metadata)
    shape = metadata.get("observation_shape")
    if (
        isinstance(shape, (str, bytes))
        or not isinstance(shape, Sequence)
        or tuple(shape) != board.observation_shape
    ):
        raise ValueError(
            f"Training checkpoint must declare observation shape {board.observation_shape}; "
            "legacy 6-channel checkpoints are forbidden"
        )
    channels = metadata.get(
        "observation_channels",
        architecture.get("observation_channels", M137_FIVE_CHANNEL_CHANNELS),
    )
    if isinstance(channels, (str, bytes)) or not isinstance(channels, Sequence):
        raise ValueError("Torus9 training checkpoint observation_channels must be an ordered sequence")
    return assert_new_komi_training_observation_contract(
        architecture_id=metadata.get("architecture_id", architecture.get("architecture_id")),
        input_channels=architecture.get("input_channels", shape[0]),
        observation_channels=channels,
    )


__all__ = [
    "NO_KOMI_OBSERVATION_POLICY_ID",
    "assert_new_komi_training_checkpoint_metadata",
    "assert_new_komi_training_model",
    "assert_new_komi_training_observation_contract",
]
