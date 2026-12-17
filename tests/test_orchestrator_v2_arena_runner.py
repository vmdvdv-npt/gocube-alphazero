from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from gocube_golden.arena_identity import evaluation_fingerprint, write_evaluation_identity
from gocube_golden.process_supervision import atomic_write_json, process_group_exists
from gocube_golden.orchestrator_v2 import (
    ArenaRunRequest,
    ArenaRunner,
    ResolvedCheckpointNode,
    torus9_startset_ref,
)
from gocube_golden.orchestrator_v2.contracts import (
    ArtifactRef,
    CheckpointNode,
    CheckpointRef,
    EffectiveConfigRef,
)
from tools.arena import _canonical_evaluation_output
from tools.arena_engine import ArenaExecutionConfig
from gocube_golden.orchestrator_v2.supervisor import (
    ACTIVE_CHILD_SCHEMA,
    SUPERVISOR_SCHEMA,
)


SHA_A = "sha256:" + "a" * 64
SHA_B = "sha256:" + "b" * 64


def _resolved(tmp_path: Path, lineage: str, generation: int, sha: str) -> ResolvedCheckpointNode:
    path = tmp_path / lineage / "checkpoints" / f"M{generation}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f"checkpoint-{lineage}-{generation}".encode())
    checkpoint = CheckpointRef(
        "torus9",
        lineage,
        f"M{generation}",
        generation,
        f"checkpoints/M{generation}.pt",
        sha,
    )
    node = CheckpointNode(
        checkpoint=checkpoint,
        genesis=True,
        parent=None,
        fresh_replay=None,
        effective_config=EffectiveConfigRef(
            ArtifactRef("metadata/effective.json", SHA_A),
            SHA_B,
        ),
        provenance=ArtifactRef("metadata/provenance.json", SHA_A),
    )
    return ResolvedCheckpointNode(
        node=node,
        checkpoint=SimpleNamespace(path=path),  # type: ignore[arg-type]
        effective_config=SimpleNamespace(),  # type: ignore[arg-type]
        provenance=SimpleNamespace(),  # type: ignore[arg-type]
        owner_root=path.parents[1],
        owner_status="ACTIVE",
    )


def _config() -> ArenaExecutionConfig:
    return ArenaExecutionConfig(
        games=16,
        workers=16,
        games_per_worker=4,
        inference_batch_rows=64,
        inference_batch_wait_ms=1.0,
        device="cpu",
        strict_production=False,
        min_mean_inference_batch_rows=0.0,
        min_effective_cpu_cores=0.0,
        early_gate_enabled=False,
    )


def _request(tmp_path: Path) -> ArenaRunRequest:
    return ArenaRunRequest(
        candidate=_resolved(tmp_path, "candidate", 95, SHA_A),
        reference=_resolved(tmp_path, "reference", 90, SHA_B),
        master_seed=202609131004,
        startset=torus9_startset_ref(master_seed=202609131004, games=16),
        config=_config(),
    )


def _fake_engine(**kwargs: object) -> dict[str, object]:
    output = kwargs["output_dir"]
    assert isinstance(output, Path)
    run_id = str(kwargs["run_id"])
    summary = {
        "games": 16,
        "W/L/D": [8, 8, 0],
        "telemetry": {
            "technical_games": 0,
            "performance_status": "HEALTHY",
            "performance_failures": [],
        },
    }
    (output / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
    return summary


def test_runner_forwards_resolved_paths_and_persists_full_identity(
    tmp_path: Path, monkeypatch
) -> None:
    captured: dict[str, object] = {}

    def engine(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return _fake_engine(**kwargs)

    monkeypatch.setattr(
        "gocube_golden.orchestrator_v2.arena_runner.evaluation_dir",
        lambda _topology, run_id: tmp_path / "evaluations" / run_id,
    )
    request = _request(tmp_path)
    result = ArenaRunner(engine=engine).run(request)

    assert captured["candidate_path"] == request.candidate.path
    assert captured["reference_path"] == request.reference.path
    assert result.wld == (8, 8, 0)
    assert result.validity == "VALID"
    assert result.identity.candidate.to_dict() == request.candidate.ref.to_dict()
    assert result.identity.reference.to_dict() == request.reference.ref.to_dict()
    assert result.identity.startset.to_dict() == request.startset.to_dict()
    assert result.identity.games == 16
    assert (result.output_dir / "evaluation-identity.json").is_file()
    assert not (result.output_dir / "checkpoints").exists()


def test_runner_reuses_only_matching_complete_result(tmp_path: Path, monkeypatch) -> None:
    calls: list[int] = []

    def engine(**kwargs: object) -> dict[str, object]:
        calls.append(1)
        return _fake_engine(**kwargs)

    monkeypatch.setattr(
        "gocube_golden.orchestrator_v2.arena_runner.evaluation_dir",
        lambda _topology, run_id: tmp_path / "evaluations" / run_id,
    )
    runner = ArenaRunner(engine=engine)
    request = _request(tmp_path)
    first = runner.run(request)
    second = runner.run(request)

    assert calls == [1]
    assert first.evaluation_id == second.evaluation_id
    assert second.validity == "VALID"


def test_runner_reclaims_markerless_stale_directory(tmp_path: Path, monkeypatch) -> None:
    calls: list[int] = []

    def engine(**kwargs: object) -> dict[str, object]:
        calls.append(1)
        return _fake_engine(**kwargs)

    monkeypatch.setattr(
        "gocube_golden.orchestrator_v2.arena_runner.evaluation_dir",
        lambda _topology, run_id: tmp_path / "evaluations" / run_id,
    )
    runner = ArenaRunner(engine=engine)
    request = _request(tmp_path)
    stale = tmp_path / "evaluations" / runner._evaluation_id(request)
    stale.mkdir(parents=True)
    (stale / "runtime").mkdir()
    receipt = stale / "runtime" / "telegram-notifications.jsonl"
    receipt.write_text('{"key":"arena-start:test"}\n', encoding="utf-8")
    pending = stale / "runtime" / "telegram-outbox" / "pending.json"
    atomic_write_json(pending, {"key": "start", "text": "Arena started"})
    stale_result = stale / "runtime" / "supervisor-result.json"
    stale_result.write_text('{"status":"FAILURE"}')

    result = runner.run(request)

    assert calls == [1]
    assert result.validity == "VALID"
    assert (result.output_dir / "evaluation-identity.json").is_file()
    assert json.loads(receipt.read_text())["key"] == "arena-start:test"
    assert json.loads(pending.read_text())["text"] == "Arena started"
    assert not stale_result.exists()


def test_runner_reclaims_dead_active_child_and_old_supervisor_result(
    tmp_path: Path, monkeypatch
) -> None:
    calls: list[int] = []

    def engine(**kwargs: object) -> dict[str, object]:
        calls.append(1)
        return _fake_engine(**kwargs)

    monkeypatch.setattr(
        "gocube_golden.orchestrator_v2.arena_runner.evaluation_dir",
        lambda _topology, run_id: tmp_path / "evaluations" / run_id,
    )
    runner = ArenaRunner(engine=engine)
    request = _request(tmp_path)
    stale = tmp_path / "evaluations" / runner._evaluation_id(request)
    identity = runner._identity(request).to_dict()
    write_evaluation_identity(
        stale,
        stale.name,
        identity,
        evaluation_fingerprint(identity),
    )
    runtime = stale / "runtime"
    runtime.mkdir()
    stale_group = 10_000_000
    while process_group_exists(stale_group):
        stale_group += 1
    atomic_write_json(
        runtime / "active-child.json",
        {
            "schema": ACTIVE_CHILD_SCHEMA,
            "supervisor_schema": SUPERVISOR_SCHEMA,
            "execution_id": f"{runner._evaluation_id(request)}:arena",
            "attempt": 3,
            "pid": stale_group,
            "process_group": stale_group,
            "started_at": 1.0,
            "liveness_path": "runtime/arena-liveness.json",
            "progress_path": "runtime/arena-progress.json",
        },
    )
    atomic_write_json(
        runtime / "execution-intent.json",
        {
            "schema": "gocube-orchestrator-v2-execution-intent-v1",
            "supervisor_schema": SUPERVISOR_SCHEMA,
            "execution_id": f"{runner._evaluation_id(request)}:arena",
            "attempt": 3,
            "updated_at": 1.0,
        },
    )
    atomic_write_json(
        runtime / "supervisor-result.json",
        {
            "schema": "gocube-orchestrator-supervisor-result-v1",
            "execution_id": f"{runner._evaluation_id(request)}:arena",
            "status": "FAILURE",
            "attempts": 0,
        },
    )

    result = runner.run(request)

    assert calls == [1]
    assert result.validity == "VALID"
    assert not (result.output_dir / "runtime" / "supervisor-result.json").exists()


def test_runner_can_store_same_lineage_result_under_generation_directory(
    tmp_path: Path, monkeypatch
) -> None:
    calls: list[int] = []
    captured: dict[str, object] = {}

    def engine(**kwargs: object) -> dict[str, object]:
        calls.append(1)
        captured.update(kwargs)
        return _fake_engine(**kwargs)

    monkeypatch.setattr(
        "gocube_golden.orchestrator_v2.arena_runner.evaluation_dir",
        lambda *_args: (_ for _ in ()).throw(AssertionError("same-lineage Arena must not use evaluations/")),
    )
    request = replace(
        _request(tmp_path),
        reference=_resolved(tmp_path, "candidate", 94, SHA_B),
        output_dir=tmp_path / "candidate" / "arena" / "generation-0095",
    )
    runner = ArenaRunner(engine=engine)

    first = runner.run(request)
    second = runner.run(request)

    assert calls == [1]
    assert first.output_dir.parent == request.output_dir
    assert first.output_dir.name == first.evaluation_id
    assert second.output_dir == first.output_dir
    assert captured["allowed_lineage_arena_root"] == (
        request.candidate.owner_root / "arena"
    ).resolve()


def test_runner_rejects_custom_output_for_cross_lineage_evaluation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="same-lineage"):
        ArenaRunner(engine=_fake_engine).run(
            replace(
                _request(tmp_path),
                output_dir=tmp_path / "candidate" / "arena" / "generation-0095",
            )
        )


def test_runner_rejects_same_lineage_output_outside_lineage_arena(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="inside the lineage arena directory"):
        ArenaRunner(engine=_fake_engine).run(
            replace(
                _request(tmp_path),
                reference=_resolved(tmp_path, "candidate", 94, SHA_B),
                output_dir=tmp_path / "outside-arena",
            )
        )


def test_production_arena_boundary_allows_only_explicit_lineage_arena_root(
    tmp_path: Path,
) -> None:
    lineage_arena = tmp_path / "active" / "lineage" / "arena"
    same_lineage_output = lineage_arena / "generation-0095" / "evaluation-id"

    assert _canonical_evaluation_output(
        "torus9",
        same_lineage_output,
        allowed_lineage_arena_root=lineage_arena,
    ) == same_lineage_output.resolve()

    with pytest.raises(ValueError, match="canonical runs"):
        _canonical_evaluation_output(
            "torus9",
            tmp_path / "active" / "other-lineage" / "arena" / "evaluation-id",
            allowed_lineage_arena_root=lineage_arena,
        )


def test_runner_reuses_completed_non_valid_arena_and_preserves_boundary_status(
    tmp_path: Path, monkeypatch
) -> None:
    calls: list[str] = []

    def engine(**kwargs: object) -> dict[str, object]:
        calls.append(str(kwargs["run_id"]))
        output = kwargs["output_dir"]
        assert isinstance(output, Path)
        identity = kwargs["evaluation_identity"]
        assert isinstance(identity, dict)
        status = str(kwargs["comparison"])
        summary = {
            "games": 16,
            "W/L/D": [7, 8, 1],
            "validity": status,
            "telemetry": {"technical_games": 1 if status == "TECHNICAL" else 0},
        }
        (output / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (output / "manifest.json").write_text(
            json.dumps({"run_id": str(kwargs["run_id"])}), encoding="utf-8"
        )
        (output / "provenance.json").write_text(
            json.dumps(
                {
                    "candidate": identity["candidate"],
                    "reference": identity["reference"],
                    "profile": "torus9",
                    "master_seed": identity["master_seed"],
                }
            ),
            encoding="utf-8",
        )
        return summary

    monkeypatch.setattr(
        "gocube_golden.orchestrator_v2.arena_runner.evaluation_dir",
        lambda _topology, run_id: tmp_path / "evaluations" / run_id,
    )
    request = _request(tmp_path)
    runner = ArenaRunner(engine=engine)

    for offset, status in enumerate(("TECHNICAL", "CRITICAL", "INVALID"), start=1):
        variant = replace(
            request,
            master_seed=request.master_seed + offset,
            startset=torus9_startset_ref(
                master_seed=request.master_seed + offset,
                games=request.config.games,
            ),
            comparison=status,
        )
        first = runner.run(variant)
        second = runner.run(variant)
        assert first.validity == second.validity == status

    assert len(calls) == 3


def test_identity_changes_for_seed_startset_and_full_arena_contract(tmp_path: Path) -> None:
    request = _request(tmp_path)
    base = ArenaRunner._identity(request).fingerprint
    assert ArenaRunner._identity(replace(request, master_seed=request.master_seed + 1)).fingerprint != base
    assert ArenaRunner._identity(
        replace(request, startset=torus9_startset_ref(master_seed=7, games=16))
    ).fingerprint != base
    changed = dict(request.execution_contract or {})
    changed["inference_batch_wait_ms"] = 2.0
    assert ArenaRunner._identity(replace(request, execution_contract=changed)).fingerprint != base


def test_completed_arena_notifies_and_reuse_recovers_missing_delivery(tmp_path, monkeypatch):
    from gocube_golden import telegram_notifier as tg

    monkeypatch.setattr(tg, "load_config", lambda: ("test-token", "test-chat"))
    monkeypatch.setattr(tg.TelegramNotifier, "_ensure_worker", lambda self: None, raising=False)
    monkeypatch.setattr(
        "gocube_golden.orchestrator_v2.arena_runner.evaluation_dir",
        lambda _topology, run_id: tmp_path / "evaluations" / run_id,
    )
    paths = SimpleNamespace(runtime=tmp_path / "notifications", logs=tmp_path / "logs")
    notifier = tg.TelegramNotifier(paths)
    calls = []
    def engine(**kwargs):
        calls.append(1)
        return _fake_engine(**kwargs)
    def unavailable(*args):
        raise tg.TelegramError("HTTP 429", safe_to_retry=True)
    monkeypatch.setattr(tg, "_send", unavailable)
    request = _request(tmp_path)
    result = ArenaRunner(engine=engine, notifier=notifier).run(request)
    assert result.wld == (8, 8, 0)
    assert list((paths.runtime / "telegram-outbox").glob("*.json"))
    sent = []
    monkeypatch.setattr(tg, "_send", lambda _token, _chat, text: sent.append(text))
    # A new coordinator must recover notification of an already completed run.
    resumed = ArenaRunner(engine=engine, notifier=tg.TelegramNotifier(paths))
    resumed.run(request)
    resumed.run(request)
    assert calls == [1]
    assert len(sent) == 1
    for expected in ("ARENA COMPLETED", "Candidate: M95", "Reference: M90", "W/L/D: 8/8/0", "Validity: VALID"):
        assert expected in sent[0]


def test_arena_does_not_report_completion_on_engine_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "gocube_golden.orchestrator_v2.arena_runner.evaluation_dir",
        lambda _topology, run_id: tmp_path / "evaluations" / run_id,
    )
    sent = []
    def engine(**kwargs):
        raise RuntimeError("worker failed")
    runner = ArenaRunner(engine=engine, notifier=SimpleNamespace(send_now=lambda *args: sent.append(args)))
    with pytest.raises(RuntimeError, match="worker failed"):
        runner.run(_request(tmp_path))
    assert len(sent) == 1
    assert "ARENA FAILED" in sent[0][1]
    assert "ARENA COMPLETED" not in sent[0][1]


def test_production_arena_rejects_legacy_golden(tmp_path):
    from gocube_golden.orchestrator_v2.execution_permit import _test_authority

    request = replace(_request(tmp_path), profile="torus9|5ch")
    with _test_authority(), pytest.raises(ValueError, match="УСТАРЕВШИЙ GOLDEN"):
        ArenaRunner().run(request)


def test_production_arena_path_emits_completion(tmp_path, monkeypatch):
    from gocube_golden.orchestrator_v2.execution_permit import _test_authority

    monkeypatch.setattr(
        "gocube_golden.orchestrator_v2.arena_runner.evaluation_dir",
        lambda _topology, run_id: tmp_path / "evaluations" / run_id,
    )
    sent = []
    runner = ArenaRunner(notifier=SimpleNamespace(send_now=lambda *args: sent.append(args)))
    def production_summary(*, request, output, engine_kwargs):
        return _fake_engine(**engine_kwargs), SimpleNamespace(commit="executed-commit")
    monkeypatch.setattr(runner, "_production_summary", production_summary)
    request = replace(_request(tmp_path), profile="torus9|5ch|referee=golden-2", execution_code_commit="test-commit")
    with _test_authority():
        result = runner.run(request)
    assert result.execution_code_commit == "executed-commit"
    assert len(sent) == 1
    assert "ARENA COMPLETED" in sent[0][1]
    assert "Execution commit: executed-commit" in sent[0][1]


def test_reused_result_preserves_actual_execution_commit(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "gocube_golden.orchestrator_v2.arena_runner.evaluation_dir",
        lambda _topology, run_id: tmp_path / "evaluations" / run_id,
    )
    runner = ArenaRunner(engine=_fake_engine)
    request = _request(tmp_path)
    first = runner.run(request)
    (first.output_dir / "provenance.json").write_text(json.dumps({
        "candidate": request.candidate.ref.to_dict(),
        "reference": request.reference.ref.to_dict(),
        "profile": "torus9", "master_seed": request.master_seed,
        "execution_code_commit": "original-execution-commit",
    }))
    reused = runner.run(replace(request, execution_code_commit="new-requested-commit"))
    assert reused.execution_code_commit == "original-execution-commit"


@pytest.mark.parametrize("blocked", ["live", "stopped", "malformed", "foreign", "foreign-intent"])
def test_stale_recovery_preserves_untrusted_or_active_supervision(tmp_path, monkeypatch, blocked):
    from gocube_golden.orchestrator_v2 import _arena_runner_core as core
    from gocube_golden.orchestrator_v2 import supervisor as supervision

    root = tmp_path / "evaluation"
    runtime = root / "runtime"
    runtime.mkdir(parents=True)
    active = {
        "schema": ACTIVE_CHILD_SCHEMA,
        "execution_id": "evaluation:arena",
        "attempt": 3,
        "pid": 10_000_000,
        "process_group": 10_000_000,
        "started_at": 1.0,
        "liveness_path": "runtime/arena-liveness.json",
        "progress_path": "runtime/arena-progress.json",
    }
    if blocked == "malformed":
        active = {"schema": "broken"}
    if blocked == "foreign":
        active["execution_id"] = "another-evaluation:arena"
    atomic_write_json(runtime / "active-child.json", active)
    atomic_write_json(runtime / "supervisor-result.json", {"status": "FAILURE"})
    if blocked == "stopped":
        atomic_write_json(runtime / "supervisor-stop.json", {"reason": "operator stop"})
    if blocked == "foreign-intent":
        atomic_write_json(runtime / "execution-intent.json", {
            "schema": "gocube-orchestrator-v2-execution-intent-v1",
            "execution_id": "another-evaluation:arena", "attempt": 3,
        })
    before = {path.name: path.read_bytes() for path in runtime.iterdir()}
    monkeypatch.setattr(core, "process_group_exists", lambda _group: blocked == "live")
    monkeypatch.setattr(supervision, "process_group_exists", lambda _group: blocked == "live")
    monkeypatch.setattr(supervision, "process_group_owned_by", lambda *_args: True)
    assert not core.ArenaRunner._reclaim_stale_supervision(root, "evaluation")
    assert {path.name: path.read_bytes() for path in runtime.iterdir()} == before


@pytest.mark.parametrize("intent", ["not-json", '{"schema":"wrong"}', '{"schema":"gocube-orchestrator-v2-execution-intent-v1","execution_id":"foreign:arena","attempt":1}'])
def test_incomplete_output_preserves_invalid_intent_without_child(tmp_path, monkeypatch, intent):
    monkeypatch.setattr(
        "gocube_golden.orchestrator_v2.arena_runner.evaluation_dir",
        lambda _topology, run_id: tmp_path / "evaluations" / run_id,
    )
    runner = ArenaRunner(engine=lambda **kwargs: pytest.fail("must not launch"))
    request = _request(tmp_path)
    output = tmp_path / "evaluations" / runner._evaluation_id(request)
    runtime = output / "runtime"
    runtime.mkdir(parents=True)
    intent_path = runtime / "execution-intent.json"
    intent_path.write_text(intent)
    with pytest.raises(RuntimeError, match="intent is malformed"):
        runner.run(request)
    assert intent_path.read_text() == intent


@pytest.mark.parametrize("action", ["continuous_training", "experiment"])
def test_nested_arena_stop_reuses_committed_result(tmp_path, action):
    from gocube_golden.orchestrator_v2 import operator_job
    from gocube_golden.orchestrator_v2.operator_pause import arena_control
    from gocube_golden.orchestrator_v2.workflow import WorkflowRunner, WorkflowSpec

    payload = {"schema": operator_job.SCHEMA, "run_id": "nested", "parent": "source/M1"}
    plan = {"workflow_id": "nested", "topology": "torus9",
            "steps": [{"step_id": "owner", "action": action, "config": {}}]}
    base = tmp_path / "torus9" / "orchestration"
    registration = base / "jobs" / "nested"
    registration.mkdir(parents=True)
    (registration / "parameters.json").write_text(json.dumps(operator_job.parse_job(payload)))
    (registration / "resolved.json").write_text(json.dumps({"workflow": plan}))
    calls = []

    def engine(**kwargs):
        calls.append("engine")
        assert arena_control(payload, tmp_path, request_stop=True)["stop_requested"]
        return _fake_engine(**kwargs)

    runner = ArenaRunner(engine=engine, runs_root=tmp_path)
    request = replace(_request(tmp_path), profile="torus9|5ch|referee=golden-2")

    def owner(**kwargs):
        result = runner.run(request)
        calls.append("after")
        return {"evaluation_id": result.evaluation_id}

    workflow = WorkflowRunner(WorkflowSpec.from_dict(plan), root=base / "workflows" / "nested",
                              handlers={action: owner})
    assert workflow.run()["state"] == "SOFT_STOPPED"
    assert calls == ["engine"]
    assert workflow.run()["state"] == "COMPLETED"
    assert calls == ["engine", "after"]
    assert arena_control(payload, tmp_path)["completed_comparisons"] == 1


def test_same_evaluation_excludes_second_writer_before_result(tmp_path):
    from gocube_golden.orchestrator_v2.workflow import WorkflowError

    request = _request(tmp_path)
    calls = []

    def engine(**kwargs):
        calls.append(kwargs["run_id"])
        with pytest.raises(WorkflowError, match="already running"):
            other.run(request)
        return _fake_engine(**kwargs)

    other = ArenaRunner(engine=lambda **kw: pytest.fail("duplicate evaluation"), runs_root=tmp_path)
    first = ArenaRunner(engine=engine, runs_root=tmp_path).run(request)
    assert other.run(request).evaluation_id == first.evaluation_id
    assert calls == [first.evaluation_id]


def test_immutable_arena_child_keeps_execution_defaults_additive() -> None:
    from gocube_golden.orchestrator_v2._arena_runner_core import _arena_execution_config

    default = ArenaExecutionConfig()
    legacy_payload = _arena_execution_config(default, for_child=True)
    assert set(vars(default)) - set(legacy_payload) == {
        "strict_performance", "cuda_graphs", "inference_device_timing",
        "prefetch_batches", "prefetch_h2d", "inference_profile",
    }
    assert default == ArenaExecutionConfig(**legacy_payload)

    experimental = replace(default, prefetch_batches=True, prefetch_h2d=True, cuda_graphs=True)
    experimental_payload = _arena_execution_config(experimental, for_child=True)
    assert experimental == ArenaExecutionConfig(**experimental_payload)
    assert experimental_payload["prefetch_batches"] is True
    assert experimental_payload["prefetch_h2d"] is True
    assert experimental_payload["cuda_graphs"] is True

    previous_identity_config = _arena_execution_config(default)
    assert set(vars(default)) - set(previous_identity_config) == {
        "prefetch_batches", "prefetch_h2d", "inference_profile",
    }
    assert _arena_execution_config(replace(default, inference_profile="baseline"))["inference_profile"] == "baseline"
