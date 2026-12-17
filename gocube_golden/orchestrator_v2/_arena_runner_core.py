"""Thin Orchestrator V2 boundary for the existing production Arena engine.

Checkpoint discovery and ancestry belong to ``ArtifactResolver``.  This
runner accepts resolver-produced checkpoint nodes and only coordinates
identity, canonical evaluation storage, and the already-qualified Arena
engine.  It intentionally has no checkpoint lookup or copying logic.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Callable, Mapping

from .workflow import evaluation_lock, supervised_popen
from .. import run_storage
from ..arena_identity import (
    EVALUATION_IDENTITY_HASH_PREFIX,
    evaluation_fingerprint,
    evaluation_id,
    load_reusable_evaluation,
    write_evaluation_identity,
)
from ..provenance import sha256_fingerprint
from ..run_storage import evaluation_dir
from .artifact_resolver import ResolvedCheckpointNode
from .contracts import (
    ArtifactRef,
    CheckpointRef,
    EvaluationIdentity,
    StartsetRef,
)
from .immutable_runtime import (
    ImmutableRuntime,
    ImmutableRuntimeManager,
    execution_commit_from_lineage,
)
from .version import require_v2_process
from .topology_binding import evaluation_topology, get_topology_binding
from .supervisor import SupervisorAction, SupervisorPolicy, SupervisorV2
from ..process_supervision import atomic_write_json, process_group_exists

from tools.arena import (
    ARENA_RESULT_PROVENANCE_SCHEMA,
    normalize_arena_validity,
    run_arena as production_arena,
)
from tools.arena_engine import ArenaExecutionConfig
from tools.arena_daoqi import DaoqiPlayer
from tools.arena_profiles import LARGE_TORI, get_profile


def torus9_startset_ref(*, master_seed: int, games: int) -> StartsetRef:
    """Describe the deterministic paired Torus9 start corpus used by the engine.

    The production engine deterministically regenerates this corpus from the
    seed and pair count.  The artifact reference is an identity descriptor,
    not a checkpoint or a file to be copied into the run.
    """
    return _paired_starts("torus9", master_seed, games)


def _paired_starts(topology, master_seed, games):
    if games <= 0 or games % 2:
        raise ValueError("Arena games must be a positive even number")
    descriptor = {
        "generator": f"{topology}-evaluation-starts-v2",
        "master_seed": int(master_seed),
        "pairs": int(games) // 2,
        "schema": "golden-evaluation-startset-v2",
    }
    fingerprint = sha256_fingerprint(descriptor)
    return StartsetRef(
        id=f"{topology}-evaluation-starts-v2",
        artifact=ArtifactRef(f"startsets/{topology}-evaluation-starts-v2.json", fingerprint),
        fingerprint=fingerprint,
    )


_UNIVERSAL_EXECUTION_DEFAULTS = {
    "prefetch_batches": False,
    "prefetch_h2d": False,
    "inference_profile": "auto",
}
_ARENA_CHILD_OPTIONAL_DEFAULTS = {
    **_UNIVERSAL_EXECUTION_DEFAULTS,
    "strict_performance": False,
    "cuda_graphs": False,
    "inference_device_timing": False,
}


def _arena_execution_config(config: ArenaExecutionConfig, *, for_child: bool = False) -> dict[str, object]:
    """Keep older pinned runtimes/identities compatible with additive defaults."""
    defaults = _ARENA_CHILD_OPTIONAL_DEFAULTS if for_child else _UNIVERSAL_EXECUTION_DEFAULTS
    return {key: value for key, value in asdict(config).items()
            if key not in defaults or value != defaults[key]}


@dataclass(frozen=True)
class ArenaRunRequest:
    """Inputs already selected and verified by the caller/resolver."""

    candidate: ResolvedCheckpointNode
    reference: ResolvedCheckpointNode | DaoqiPlayer
    master_seed: int
    startset: StartsetRef
    config: ArenaExecutionConfig
    profile: str = "torus9"
    workload: Mapping[str, object] = field(default_factory=dict)
    scientific_contract: Mapping[str, object] | None = None
    execution_contract: Mapping[str, object] | None = None
    candidate_label: str | None = None
    reference_label: str | None = None
    comparison: str | None = None
    # Cross-lineage evaluations stay in the canonical evaluations namespace.
    # A coordinator may opt a same-lineage evaluation into its owning lineage
    # without changing the Arena identity or execution semantics.
    output_dir: Path | None = None
    execution_code_commit: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.candidate, ResolvedCheckpointNode):
            raise TypeError("candidate must be resolved by ArtifactResolver")
        if not isinstance(self.reference, (ResolvedCheckpointNode, DaoqiPlayer)):
            raise TypeError("reference must be a resolved checkpoint or pinned external player")
        if self.profile == "torus16":
            from tools.arena_profiles.torus16 import TORUS16_SOURCES
            if (not isinstance(self.reference, DaoqiPlayer) or self.reference.topology != "torus16"
                    or self.candidate.topology != "torus9" or self.candidate.ref.sha256 not in TORUS16_SOURCES
                    or self.reference.options.visits != 64 or self.reference.options.precision != "fp32"
                    or self.scientific_contract is not None):
                raise ValueError("Torus16 requires a Torus9 source and Daoqi16")
        elif not isinstance(self.reference, DaoqiPlayer) and self.candidate.topology != self.reference.topology:
            raise ValueError("Arena players must share topology")
        if self.profile != "torus16" and self.evaluation_topology in LARGE_TORI:
            for player in (self.candidate, self.reference):
                if isinstance(player, DaoqiPlayer):
                    continue
                binding = get_topology_binding(player.topology)
                binding.validate_arena_profile(self.profile, player.effective_config.config)
            if self.startset != _paired_starts(self.evaluation_topology, self.master_seed, self.config.games):
                raise ValueError("Large-board Arena startset mismatch")
            if self.scientific_contract is not None and self.scientific_contract != get_profile(self.profile).scientific_contract(self.config):
                raise ValueError("Large-board Arena scientific contract mismatch")
        if isinstance(self.reference, DaoqiPlayer):
            profile = get_profile(self.profile)
            if (self.output_dir is not None or profile.referee not in ("daoqi", "golden-2")
                    or self.reference.topology != self.evaluation_topology or self.config.device not in ("cuda", "cuda:0")):
                raise ValueError("External Daoqi requires canonical CUDA Arena with matching board and supported referee")
        if int(self.config.games) <= 0 or int(self.config.games) % 2:
            raise ValueError("Arena games must be a positive even number")
        if self.output_dir is not None:
            if not isinstance(self.reference, ResolvedCheckpointNode) or self.candidate.lineage_id != self.reference.lineage_id:
                raise ValueError(
                    "custom Arena output_dir is allowed only for same-lineage evaluations"
                )
            candidate_root = Path(self.candidate.owner_root).resolve()
            reference_root = Path(self.reference.owner_root).resolve()
            if candidate_root != reference_root:
                raise ValueError(
                    "custom Arena output_dir requires one shared lineage owner root"
                )
            arena_root = (candidate_root / "arena").resolve()
            output_root = Path(self.output_dir).resolve()
            if output_root == arena_root:
                raise ValueError("custom Arena output_dir must be inside the lineage arena directory")
            try:
                output_root.relative_to(arena_root)
            except ValueError as exc:
                raise ValueError(
                    "custom Arena output_dir must be inside the lineage arena directory"
                ) from exc

    @property
    def evaluation_topology(self) -> str:
        return evaluation_topology(self.profile, self.candidate.topology)

    @property
    def reference_name(self) -> str:
        if self.reference_label:
            return self.reference_label
        return self.reference.name if isinstance(self.reference, DaoqiPlayer) else self.reference.checkpoint_id

    @property
    def reference_lineage(self) -> str | None:
        return self.reference.lineage_id if isinstance(self.reference, ResolvedCheckpointNode) else None

    @property
    def reference_identity(self) -> CheckpointRef | Mapping[str, object]:
        return self.reference.to_dict() if isinstance(self.reference, DaoqiPlayer) else self.reference.ref

    @property
    def reference_sha256(self) -> str:
        return self.reference.artifact_sha256 if isinstance(self.reference, DaoqiPlayer) else self.reference.ref.sha256


@dataclass(frozen=True)
class ArenaRunResult:
    evaluation_id: str
    evaluation_fingerprint: str
    output_dir: Path
    identity: EvaluationIdentity
    summary: Mapping[str, object]
    validity: str
    execution_code_commit: str | None = None

    @property
    def wld(self) -> tuple[int, int, int]:
        value = self.summary.get("W/L/D")
        if not isinstance(value, list) or len(value) != 3:
            raise ValueError("Arena summary is missing W/L/D")
        return int(value[0]), int(value[1]), int(value[2])


class ArenaRunner:
    """Run one V2 Arena evaluation through the existing production engine."""

    def __init__(
        self,
        engine: Callable[..., Mapping[str, object]] | None = None,
        *,
        supervisor_policy: SupervisorPolicy | None = None,
        runs_root: str | Path | None = None,
    ) -> None:
        self.runs_root = Path(runs_root).resolve() if runs_root is not None else None
        self.engine = engine or production_arena
        self._repo_root = Path(__file__).resolve().parents[2]
        self._runtime_manager = ImmutableRuntimeManager(self._repo_root)
        self._python_executable = sys.executable
        self.supervisor_policy = supervisor_policy

    def _production_summary(
        self,
        *,
        request: ArenaRunRequest,
        output: Path,
        engine_kwargs: Mapping[str, object],
    ) -> tuple[dict[str, object], ImmutableRuntime]:
        pinned = request.execution_code_commit or execution_commit_from_lineage(
            request.candidate.owner_root
        )
        runtime = self._runtime_manager.ensure(pinned)
        request_path = output / ".arena-child-request.json"
        result_path = output / ".arena-child-result.json"
        payload = {
            "schema": "gocube-orchestrator-v2-arena-request-v1",
            "execution_code_commit": runtime.commit,
            "candidate_path": str(engine_kwargs["candidate_path"]),
            "reference_path": str(engine_kwargs["reference_path"]),
            "profile_name": str(engine_kwargs["profile_name"]),
            "output_dir": str(output),
            "candidate_label": str(engine_kwargs["candidate_label"]),
            "reference_label": str(engine_kwargs["reference_label"]),
            "run_id": str(engine_kwargs["run_id"]),
            "comparison": str(engine_kwargs["comparison"]),
            "master_seed": int(engine_kwargs["master_seed"]),
            # Default feature fields are additive: omit them so older
            # immutable runtimes can still consume supported requests. An
            # explicit non-default feature is not silently downgraded.
            "config": _arena_execution_config(request.config, for_child=True),
            "expected_candidate_artifact_sha256": str(
                engine_kwargs["expected_candidate_artifact_sha256"]
            ),
            "expected_reference_artifact_sha256": str(
                engine_kwargs["expected_reference_artifact_sha256"]
            ),
            "evaluation_identity": engine_kwargs["evaluation_identity"],
            "evaluation_fingerprint": str(engine_kwargs["evaluation_fingerprint"]),
            "workload": dict(request.workload),
            "allowed_lineage_arena_root": (
                None
                if engine_kwargs.get("allowed_lineage_arena_root") is None
                else str(engine_kwargs["allowed_lineage_arena_root"])
            ),
            # The coordinator has already selected this output directory from
            # the configured Run Storage root.  The runtime checkout has its
            # own source-tree-relative ``runs`` directory, so carry the
            # coordinator's verified evaluation root across the process
            # boundary without copying or rediscovering artifacts.
            "allowed_evaluation_root": str(output.parent),
            "liveness_path": str(output / "runtime" / "arena-liveness.json"),
            "progress_path": str(output / "runtime" / "arena-progress.json"),
        }
        request_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        command = (
            self._python_executable,
            "-m",
            "gocube_golden.orchestrator_v2.arena_child",
            "--request",
            str(request_path),
            "--result",
            str(result_path),
        )
        from ..process_supervision import start_owned_child
        from .execution_permit import _child_execution_permit

        def completion_check() -> bool:
            # A reattached supervisor cannot reap an orphaned child, so a
            # successful child must leave a domain-validated durable result
            # marker before exiting.  This avoids rerunning a complete Arena
            # merely because its original controller disappeared.
            try:
                completed = json.loads(result_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                return False
            if not isinstance(completed, Mapping):
                return False
            if int(completed.get("games", -1)) != int(request.config.games):
                return False
            validity = str(completed.get("validity", "")).upper()
            if validity not in {"VALID", "TECHNICAL", "CRITICAL", "INVALID"}:
                return False
            wld = completed.get("W/L/D")
            return isinstance(wld, list) and len(wld) == 3

        def launch(child_request):
            # Mint inside the launcher, not around SupervisorV2.run_once().
            # Supervisor calls this once for every actual spawn, so a retry
            # receives a fresh PID-bound, signed capability even when the
            # original attempt outlived the historical 24-hour TTL.
            # Keep the durable child request aligned with the attempt that
            # SupervisorV2 is actually starting; this makes progress records
            # and incident evidence unambiguous across retries/reattaches.
            payload["attempt"] = int(child_request.attempt)
            atomic_write_json(request_path, payload)
            env = runtime.environment(os.environ)
            env["AZ_ORCHESTRATOR_VERSION"] = "V2"
            with _child_execution_permit(
                action_type="arena",
                topology=request.candidate.topology,
                run_id=str(engine_kwargs["run_id"]),
                code_identity=runtime.commit,
                attempt=int(child_request.attempt),
            ) as permit:
                env["AZ_V2_EXECUTION_PERMIT"] = json.dumps(dict(permit), sort_keys=True)
                # The key is deliberately copied from the current parent
                # environment only while the permit context is active.
                import os as _os

                env["AZ_V2_EXECUTION_PERMIT_KEY"] = _os.environ["AZ_V2_EXECUTION_PERMIT_KEY"]
                return start_owned_child(
                    command,
                    cwd=runtime.path,
                    env=env,
                    popen=supervised_popen,
                )

        supervisor = SupervisorV2(
            output,
            execution_id=f"{engine_kwargs['run_id']}:arena",
            liveness_path=Path(str(payload["liveness_path"])),
            progress_path=Path(str(payload["progress_path"])),
            launcher=launch,
            command=command,
            cwd=runtime.path,
            completion_check=completion_check,
            wait_for_descendants=True,
            policy=self.supervisor_policy,
        )
        result = supervisor.run_once()
        if not result.success:
            raise RuntimeError(
                "immutable production Arena child was stopped by SupervisorV2: "
                f"{result.reason or result.returncode} (execution commit {runtime.commit})"
            )
        try:
            summary = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("immutable production Arena child returned no summary") from exc
        if not isinstance(summary, dict):
            raise RuntimeError("immutable production Arena child returned a non-object summary")
        return summary, runtime

    @staticmethod
    def _identity(request: ArenaRunRequest) -> EvaluationIdentity:
        profile = get_profile(request.profile)
        scientific = dict(
            request.scientific_contract
            or profile.scientific_contract(request.config)
        )
        if request.candidate.topology.startswith("cube"):
            scientific.update(
                {
                    "startset_id": request.startset.id,
                    "startset_fingerprint": request.startset.fingerprint,
                    "startset_master_seed": int(request.master_seed),
                    "startset_pairs": int(request.config.games) // 2,
                    "startset_paired_colors": True,
                    "startset_empty_control": True,
                }
            )
        execution = dict(
            request.execution_contract
            or {
                "engine": "process-central-inference-v1",
                "workers": int(request.config.workers),
                "contexts": int(request.config.workers)
                * int(request.config.games_per_worker),
                "inference_batch_cap": int(request.config.inference_batch_rows),
                "inference_batch_wait_ms": float(request.config.inference_batch_wait_ms),
                "monitoring_acceptance": bool(request.config.monitoring_acceptance),
                "config": _arena_execution_config(request.config),
            }
        )
        workload = dict(request.workload)
        workload.setdefault("pairs", int(request.config.games) // 2)
        workload.setdefault("paired_starts", True)
        workload.setdefault("color_swap", True)
        workload.setdefault("startset_fingerprint", request.startset.fingerprint)
        workload.setdefault("startset_id", request.startset.id)
        return EvaluationIdentity(
            candidate=request.candidate.ref,
            reference=request.reference_identity,
            games=int(request.config.games),
            master_seed=int(request.master_seed),
            startset=request.startset,
            scientific_contract=scientific,
            execution_contract=execution,
            workload=workload,
        )

    @staticmethod
    def _boundary_validity(summary: Mapping[str, object]) -> str:
        """Read the status already normalized by the production Arena.

        The default production boundary always supplies this field.  The
        missing-field compatibility fallback is limited to injected legacy
        synthetic engines used by older unit tests; it delegates to the same
        production boundary classifier instead of maintaining local rules.
        """
        value = summary.get("validity")
        if value is None:
            return normalize_arena_validity(summary)
        normalized = str(value).upper()
        if normalized in {"VALID", "TECHNICAL", "CRITICAL", "INVALID"}:
            return normalized
        return "INVALID"

    @staticmethod
    def _reclaim_stale_supervision(
        output: Path,
        run_id: str,
        policy: SupervisorPolicy | None = None,
    ) -> bool:
        """Clear a dead child marker before retrying incomplete Arena output.

        A coordinator can disappear after the child has already exited.  In
        that case the durable ``active-child`` and supervisor result records
        outlive the process and must not be mistaken for a live reattachable
        execution.  A live process group, malformed ownership record, or
        explicit durable stop remains fail-closed.
        """
        supervisor = SupervisorV2(
            output,
            execution_id=f"{run_id}:arena",
            liveness_path=output / "runtime" / "arena-liveness.json",
            progress_path=output / "runtime" / "arena-progress.json",
            policy=policy,
        )
        if supervisor.stop_path.is_file():
            return False
        plan = supervisor.plan()
        active = plan.active_child
        if active is None or process_group_exists(active.process_group):
            return False

        # Revalidate and clear only the supervisor-owned identity records.
        # Keep execution-intent.json so the replacement supervisor starts the
        # next bounded attempt instead of silently resetting to attempt 1.
        supervisor.reclaim_dead_child()
        return True

    @staticmethod
    def _clear_incomplete_evaluation(output: Path) -> None:
        # Standalone entrypoints attach their notifier before Arena creates its
        # identity. Recovery must not erase pending messages or sent receipts.
        # The new structured service owns ``output/notifications`` directly;
        # it is deliberately outside the engine's disposable products.
        retained = {
            "notifications": None,
            "runtime": {
                "execution-intent.json",
                "incident-evidence-20260926.json",
                "recovery-evidence-20260926.json",
                "supervisor-attempts.jsonl",
                "telegram-outbox",
                "telegram-notifications.jsonl",
            },
            "logs": {"telegram-notifier-errors.jsonl"},
        }

        def remove(path: Path) -> None:
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)

        def retained_runtime_file(name: str) -> bool:
            return (
                name in retained["runtime"]
                or name.startswith("incident-evidence-")
                or name.startswith("recovery-evidence-")
            )

        for path in output.iterdir():
            if path.name == "notifications" and path.is_dir() and not path.is_symlink():
                continue
            if path.name in retained and retained[path.name] is not None and path.is_dir() and not path.is_symlink():
                for child in path.iterdir():
                    if path.name == "runtime":
                        if not retained_runtime_file(child.name):
                            remove(child)
                    elif child.name not in retained[path.name]:
                        remove(child)
            else:
                remove(path)

    @staticmethod
    def _evaluation_id(request: ArenaRunRequest, fingerprint: str) -> str:
        if isinstance(request.reference, DaoqiPlayer):
            return (
                f"{request.candidate.lineage_id}-M{request.candidate.generation:04d}"
                f"-vs-daoqi-{fingerprint[:EVALUATION_IDENTITY_HASH_PREFIX]}"
            )
        return evaluation_id(
            candidate_lineage_id=request.candidate.lineage_id,
            candidate_generation=request.candidate.generation,
            reference_lineage_id=request.reference.lineage_id,
            reference_generation=request.reference.generation,
            fingerprint=fingerprint,
        )

    def run(self, request: ArenaRunRequest) -> ArenaRunResult:
        """Run exactly one evaluation for the supplied explicit refs."""
        if self.engine is production_arena:
            require_v2_process("gocube_golden.orchestrator_v2.ArenaRunnerV2")
        config = request.config
        config.validate_base()
        identity = self._identity(request)
        # Use the shared V1/staged canonical identity primitive for the
        # persisted/reuse key.  ``EvaluationIdentity.fingerprint`` is the
        # contract-layer ``sha256:...`` form; staged Arena IDs intentionally
        # use the bare digest and the shared primitive preserves that format.
        fingerprint = evaluation_fingerprint(identity.to_dict())
        run_id = ArenaRunner._evaluation_id(request, fingerprint)
        if request.output_dir is not None:
            requested_output = request.output_dir.resolve()
            # A coordinator may provide either a concrete run directory or a
            # lineage-owned generation directory.  The latter gets the same
            # identity-derived leaf name used by canonical evaluations.
            output = (
                requested_output
                if requested_output.name == run_id
                else requested_output / run_id
            )
        else:
            if self.runs_root is None:
                output = evaluation_dir(request.evaluation_topology, run_id).resolve()
            else:
                output = run_storage.evaluation_dir(
                    request.evaluation_topology, run_id, runs_root=self.runs_root,
                ).resolve()

        with evaluation_lock(output):
            return self._run_locked(request, output, identity, fingerprint, run_id)

    def _run_locked(self, request, output, identity, fingerprint, run_id):
        config = request.config
        reclaimed_output = False
        supervised_runtime = output / "runtime"
        active_supervision = (
            supervised_runtime / "active-child.json"
        ).is_file()
        stopped_supervision = (
            supervised_runtime / "supervisor-stop.json"
        ).is_file()
        if output.exists() and not active_supervision and (supervised_runtime / "execution-intent.json").is_file():
            # A crash may leave only the intent. Do not erase an unreadable or
            # foreign ownership record while reclaiming incomplete products.
            plan = SupervisorV2(
                output,
                execution_id=f"{run_id}:arena",
                liveness_path=supervised_runtime / "arena-liveness.json",
                progress_path=supervised_runtime / "arena-progress.json",
                policy=self.supervisor_policy,
            ).plan()
            if plan.action is SupervisorAction.STOP:
                raise RuntimeError(f"Arena supervision cannot be reclaimed: {plan.reason}")
        if output.exists() and active_supervision:
            active_supervision = not self._reclaim_stale_supervision(
                output,
                run_id,
                self.supervisor_policy,
            )
        if output.exists():
            try:
                existing = load_reusable_evaluation(
                    output,
                    identity.to_dict(),
                    fingerprint,
                    allow_legacy_synthetic=self.engine is not production_arena,
                    allow_completed_non_valid=True,
                )
            except RuntimeError:
                # A directory left by a coordinator crash before the
                # identity marker was atomically published is incomplete
                # output, not a reusable evaluation. It is safe to reclaim
                # only this marker-less case; malformed or mismatching
                # persisted identities remain fail-closed and are re-raised.
                if (output / "evaluation-identity.json").is_file():
                    raise
                existing = None
            if existing is not None:
                if active_supervision:
                    raise RuntimeError("Arena completion still has unresolved child ownership")
                # Reuse reports the code that produced the stored result, not
                # the coordinator's newly requested execution revision.
                provenance_path = output / "provenance.json"
                provenance = (
                    json.loads(provenance_path.read_text(encoding="utf-8"))
                    if provenance_path.is_file() else {}
                )
                stored_commit = provenance.get("execution_code_commit")
                return ArenaRunResult(
                    evaluation_id=run_id,
                    evaluation_fingerprint=fingerprint,
                    output_dir=output,
                    identity=identity,
                    summary=existing,
                    validity=self._boundary_validity(existing),
                    execution_code_commit=stored_commit if isinstance(stored_commit, str) else None,
                )
            if stopped_supervision:
                raise RuntimeError(
                    "Arena has a durable SupervisorV2 stop; acknowledge it before retrying: "
                    f"{supervised_runtime / 'supervisor-stop.json'}"
                )
            if not active_supervision:
                # The identity marker is already checked above; only
                # incomplete Arena output is removable. Checkpoints are in
                # lineage storage and are never children of this evaluation.
                self._clear_incomplete_evaluation(output)
                reclaimed_output = True

        if not active_supervision:
            write_evaluation_identity(
                output, run_id, identity.to_dict(), fingerprint,
                allow_existing_directory=reclaimed_output,
            )
        engine_kwargs: dict[str, object] = {
            "candidate_path": request.candidate.path,
            "reference_path": request.reference.path,
            "profile_name": request.profile,
            "output_dir": output,
            "candidate_label": request.candidate_label or request.candidate.checkpoint_id,
            "reference_label": request.reference_name,
            "run_id": run_id,
            "comparison": request.comparison
            or f"{request.candidate.checkpoint_id}-vs-{request.reference_name}",
            "master_seed": int(request.master_seed),
            "config": config,
            "expected_candidate_artifact_sha256": request.candidate.ref.sha256,
            "expected_reference_artifact_sha256": request.reference_sha256,
            "evaluation_identity": identity.to_dict(),
            "evaluation_fingerprint": fingerprint,
            "workload": dict(request.workload),
        }
        if request.output_dir is not None:
            # The production engine enforces canonical evaluation storage. A
            # same-lineage coordinator is the one explicit exception: it has
            # already validated the path against this checkpoint owner's
            # lineage arena, so pass that narrow allowance through the engine
            # boundary without changing cross-lineage storage policy.
            engine_kwargs["allowed_lineage_arena_root"] = (
                Path(request.candidate.owner_root).resolve() / "arena"
            )
        runtime: ImmutableRuntime | None = None
        try:
            if self.engine is production_arena:
                summary, runtime = self._production_summary(
                    request=request,
                    output=output,
                    engine_kwargs=engine_kwargs,
                )
            else:
                summary = dict(self.engine(**engine_kwargs))
        except Exception:
            # Keep the identity marker for fail-closed diagnosis/retry, just as
            # the staged V1 mechanism does for interrupted Arenas.
            raise

        return ArenaRunResult(
            evaluation_id=run_id,
            evaluation_fingerprint=fingerprint,
            output_dir=output,
            identity=identity,
            summary=summary,
            validity=self._boundary_validity(summary),
            execution_code_commit=(None if runtime is None else runtime.commit),
        )


ArenaRunnerV2 = ArenaRunner


__all__ = [
    "ARENA_RESULT_PROVENANCE_SCHEMA",
    "ArenaRunRequest",
    "ArenaRunResult",
    "ArenaRunner",
    "ArenaRunnerV2",
    "torus9_startset_ref",
]
