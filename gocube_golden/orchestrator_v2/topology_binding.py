"""Topology-specific composition for Orchestrator V2.

Lifecycle remains topology-neutral. Topology bindings select scientific
bridges/profiles/startsets, while run-owned execution values remain parameters.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from tools.arena_profiles import LARGE_TORI, arena_move_limit
from ..artifact_graph import EffectiveConfig
from .contracts import ArtifactRef, StartsetRef

TORUS_TRAINING = ("torus9", "torus13", "torus16", "torus19")
TORUS_ARENA = ("torus9", *LARGE_TORI)
SUPPORTED_TOPOLOGIES = (*TORUS_ARENA, "cube2", "cube3", "cube4", "cube5", "cube6", "cube7")


def _required(mapping: Mapping[str, object], names: tuple[str, ...], label: str) -> object:
    for name in names:
        if name in mapping:
            return mapping[name]
    raise ValueError(f"{label} must be explicit in the resolved effective config")


def _cube_size(topology: str) -> int:
    if topology.startswith("cube") and topology[4:].isdigit():
        size = int(topology[4:])
        if 2 <= size <= 7:
            return size
    raise ValueError(f"unsupported Cube topology: {topology}")


def _cube_arena_search(config: EffectiveConfig):
    from ..cube_arena_contract_v2 import CubeArenaSearchConfig

    arena = config.arena
    return CubeArenaSearchConfig(
        simulations=int(_required(arena, ("simulations", "mcts_simulations"), "Cube Arena simulations")),
        cpuct=float(_required(arena, ("cpuct",), "Cube Arena cpuct")),
        fpu=float(_required(arena, ("fpu",), "Cube Arena fpu")),
        watchdog=int(_required(arena, ("watchdog", "technical_move_limit"), "Cube Arena watchdog")),
        tree_reuse=arena.get("tree_reuse", False),
    )


def profile_komi(value: float) -> str:
    """Preserve existing profile IDs without rounding a configured komi."""
    short = f"{value:g}"
    return short if float(short) == value else repr(value)


def _torus_profile_id(config: EffectiveConfig) -> str:
    arena = config.arena
    simulations = int(arena.get("simulations", arena.get("mcts_simulations", 64)))
    if simulations <= 0:
        raise ValueError("Torus9 Arena simulations must be a positive integer")
    size = arena.get("board_size", LARGE_TORI.get(config.topology, 9))
    if type(size) is not int or size not in (9, *LARGE_TORI.values()):
        raise ValueError("Unsupported Arena board_size")
    komi = float(arena.get("komi", config.self_play.get("komi", 0.5 if size == 9 else 1.5)))
    cpuct = float(arena.get("cpuct", 1.25))
    fpu = float(arena.get("fpu", 0.0))
    watchdog = int(arena.get("watchdog", arena.get("technical_move_limit", 500 if size == 9 else arena_move_limit(size))))
    compatibility = config.compatibility
    channels = compatibility.get("input_channels")
    if channels is None:
        shape = compatibility.get("observation_shape")
        if isinstance(shape, (list, tuple)) and shape:
            channels = shape[0]
    referee = arena.get("referee")
    rules = config.self_play["rules"] if channels == 12 else "golden-2"
    if channels == 5 and isinstance(referee, Mapping):
        rules = referee.get("id", rules)
    return torus_profile(size=size, komi=komi, simulations=simulations, cpuct=cpuct, fpu=fpu,
                         watchdog=watchdog, five_channel=channels == 5,
                         reuse=arena.get("tree_reuse", False), referee=rules if channels in (5, 12) else None)


def torus_profile(*, size, komi, simulations, five_channel, referee, reuse=False,
                  cpuct=1.25, fpu=0.0, watchdog=None, wdl_only=False, backends=None):
    """Serialize one Torus Arena contract, including the referee used for search."""
    if type(reuse) is not bool:
        raise ValueError("arena.tree_reuse must be a boolean")
    if backends is None and five_channel and referee == "golden-2":
        from .. import gns
        backends = dict.fromkeys(("candidate", "reference"), gns.BACKEND)
    if watchdog is None:
        watchdog = arena_move_limit(size)
    return (
        f"torus{size}|komi={profile_komi(komi)}|simulations={simulations}"
        f"|cpuct={cpuct:g}|fpu={fpu:g}|watchdog={watchdog}"
        + ("|5ch" if five_channel else "")
        + ("|tree_reuse=true" if reuse else "")
        + (f"|referee={referee}" if referee and referee != "golden" else "")
        + ("|utility=wdl" if wdl_only else "")
        + ("|backends=" + ",".join(backends[role] for role in ("candidate", "reference")) if backends else "")
    )


@dataclass(frozen=True)
class TopologyBinding:
    topology: str
    cube_size: int | None = None

    def production_path(self):
        if self.topology in TORUS_TRAINING:
            from .torus9_production import Torus9ProductionGenerationPath
            return Torus9ProductionGenerationPath(topology=self.topology)
        if self.topology in TORUS_ARENA:
            raise ValueError(f"No training path for {self.topology}")
        from .cube_production_recovery import CubeProductionGenerationPath
        return CubeProductionGenerationPath(size=int(self.cube_size))

    def default_arena_profile(self, config: EffectiveConfig) -> str:
        if config.topology != self.topology:
            raise ValueError("topology binding received an effective config for another topology")
        if self.topology in TORUS_ARENA:
            return self.validate_arena_profile(_torus_profile_id(config), config)
        from tools.arena_profiles.cube_v2 import CubeV2ArenaProfile
        return CubeV2ArenaProfile(size=int(self.cube_size), search_config=_cube_arena_search(config)).profile_id

    def validate_arena_profile(self, profile: str, config: EffectiveConfig) -> str:
        from tools.arena_profiles import get_profile

        if not isinstance(profile, str) or not profile:
            raise ValueError("arena_profile must be a non-empty string")
        resolved = get_profile(profile)
        if self.topology in TORUS_ARENA and hasattr(resolved, "board"):
            if (self.topology not in ("torus9", resolved.board.name) or config.topology != self.topology
                    or config.compatibility.get("input_channels") != 5):
                raise ValueError("Arena requires matching native or Torus9 five-channel checkpoints")
            return profile
        if self.topology in LARGE_TORI:
            raise ValueError(f"Arena profile is not compatible with topology={self.topology}")
        if self.topology == "torus9":
            if profile == "torus9" or profile.startswith("torus9|") or profile.startswith("torus9-komi-calibration|"):
                # Search/rules values are owned by this evaluation run.  The
                # effective training config is used only for model-format and
                # lineage compatibility; it is not an Arena whitelist.
                return profile
            raise ValueError("Arena profile is not compatible with topology=torus9")
        if getattr(resolved, "size", None) != self.cube_size:
            raise ValueError(
                "Cube Arena profile size does not match topology; profile is not compatible"
            )
        # Arena search/execution is owned by this evaluation, not by the
        # checkpoint's training profile.  The Cube profile parser and the
        # Arena engine still enforce the concrete model/rules contracts; this
        # boundary only checks the compatibility facts available before model
        # loading (size, channels and declared architecture).
        compatibility = config.compatibility
        declared_size = compatibility.get("size", compatibility.get("cube_size"))
        if declared_size is not None and int(declared_size) != int(self.cube_size):
            raise ValueError("Cube Arena profile size conflicts with effective-config topology")
        declared_channels = compatibility.get("input_channels")
        if declared_channels is not None and int(declared_channels) != int(resolved.observation_shape[0]):
            raise ValueError("Cube Arena input-channel contract is incompatible")
        declared_architecture = compatibility.get("architecture_id", compatibility.get("architecture"))
        if declared_architecture is not None:
            from ..cube_network_v2 import ARCHITECTURE_ID
            if str(declared_architecture) != ARCHITECTURE_ID:
                raise ValueError("Cube Arena architecture contract is incompatible")
        return profile

    def arena_startset(self, *, master_seed: int, games: int) -> StartsetRef:
        if games <= 0 or games % 2:
            raise ValueError("Arena games must be a positive even number")
        if self.topology in TORUS_ARENA:
            from ._arena_runner_core import _paired_starts
            return _paired_starts(self.topology, master_seed, games)
        from ..cube_arena_startset_v1 import build_cube_arena_startset

        startset = build_cube_arena_startset(
            size=int(self.cube_size),
            master_seed=int(master_seed),
            pairs=int(games) // 2,
        )
        fingerprint = startset.fingerprint
        identity = f"{self.topology}-evaluation-starts-v1"
        return StartsetRef(
            id=identity,
            artifact=ArtifactRef(
                f"startsets/{identity}-{fingerprint.removeprefix('sha256:')[:16]}.json",
                fingerprint,
            ),
            fingerprint=fingerprint,
        )


def evaluation_topology(profile: str, source: str) -> str:
    """Torus9 checkpoints can play on a larger graph without changing ownership."""
    name = profile.partition("|")[0]
    return name if name in LARGE_TORI else source


def get_topology_binding(topology: str) -> TopologyBinding:
    value = str(topology)
    if value in TORUS_ARENA:
        return TopologyBinding(value, None)
    if value in SUPPORTED_TOPOLOGIES:
        return TopologyBinding(value, _cube_size(value))
    raise ValueError(f"unsupported Orchestrator V2 topology: {value}")


def production_path_for(topology: str):
    return get_topology_binding(topology).production_path()


__all__ = ["SUPPORTED_TOPOLOGIES", "TopologyBinding", "get_topology_binding", "production_path_for"]
