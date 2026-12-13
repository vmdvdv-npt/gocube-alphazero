"""Geometry and target semantics for five-channel graph networks."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import cached_property
from typing import ClassVar

from .provenance import sha256_fingerprint
from .state import validate_komi
from .topology import GoldenTopology, torus


@dataclass(frozen=True)
class BoardSpec:
    width: int
    height: int
    komi: float
    topology: str = "torus"
    input_channels: int = 5
    score_normalization: str = "points-plus-half-v1"

    ownership_classes: ClassVar[int] = 3
    wdl_classes: ClassVar[int] = 3

    def __post_init__(self):
        if self.topology != "torus" or any(type(n) is not int or n < 3 for n in (self.width, self.height)):
            raise ValueError("Expected a four-neighbor torus with integer dimensions >= 3")
        conditioned = (self.input_channels == 12 and self.width == self.height == 9 and self.komi == 1.5)
        if type(self.input_channels) is not int or (self.input_channels != 5 and not conditioned):
            raise ValueError("Expected five channels or Torus9 rules channels without komi")
        if self.score_normalization != "points-plus-half-v1":
            raise ValueError("Unknown score normalization")
        object.__setattr__(self, "komi", validate_komi(self.komi))

    @cached_property
    def graph(self) -> GoldenTopology:
        return torus(self.width, self.height)

    @property
    def name(self):
        size = str(self.width) if self.width == self.height else f"{self.width}x{self.height}"
        return self.topology + size

    @property
    def is_torus9_5ch(self):
        return self.width == self.height == 9 and self.input_channels == 5

    @property
    def point_count(self):
        return self.width * self.height

    @property
    def action_count(self):
        return self.point_count + 1

    @property
    def observation_shape(self):
        return (self.input_channels, self.point_count)

    @property
    def heads(self):
        return {"policy": [self.action_count], "value": [self.wdl_classes],
                "ownership": [self.point_count, self.ownership_classes], "score": [1]}

    @property
    def score_scale(self):
        return self.point_count + 0.5

    def target_contract(self):
        # Preserve the historical SHA byte-for-byte for existing learner shards.
        contract = {
            "schema": "torus9-komi15-adaptation-targets-v1", "komi": self.komi,
            "observation_shape": list(self.observation_shape), "score_normalization": self.score_scale,
            "policy": "fresh-mcts-visits", "wdl": "terminal-side-to-move",
            "ownership": "terminal-area-side-to-move", "replay": "fresh-only",
        }
        if self != TORUS9:
            contract.update(schema="torus-5ch-targets-v2", board=asdict(self),
                            topology_fingerprint=self.graph.fingerprint, heads=self.heads)
        if self == TORUS9_RULES:
            contract.update(schema="torus9-rules-targets-v1", ownership="formal-area-side-to-move",
                            score="formal-area-minus-white-bonus-and-komi-side-to-move")
        return contract

    def target_fingerprint(self, referee=None):
        targets = self.target_contract()
        if referee is not None:
            if self == TORUS9_RULES:
                from .torus9_rules import contract
                if referee != contract(referee.get("mode")):
                    raise ValueError("Rule-conditioned referee mismatch")
            elif referee.get("id") == "golden-2":
                from . import golden2
                if referee != golden2.referee_contract(self.komi):
                    raise ValueError("Golden-2 referee mismatch")
                targets["rules_fingerprint"] = golden2.rules_fingerprint(self.graph, self.komi)
            elif self != TORUS9:
                raise ValueError("Daoqi is only available for the Torus9 training contract")
            targets = {"targets": targets, "referee": referee}
        return sha256_fingerprint(targets)


TORUS9 = BoardSpec(width=9, height=9, komi=1.5)
TORUS9_RULES = BoardSpec(width=9, height=9, komi=1.5, input_channels=12)
