from __future__ import annotations

import inspect
import json
import logging
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

import pytest

from gocube_golden.artifact_graph import (
    ArtifactRef,
    CheckpointNode,
    CheckpointRef,
    EffectiveConfig,
    EffectiveConfigRef,
)
from gocube_golden.artifact_resolver import ResolvedArtifact, ResolvedCheckpointNode, ResolvedEffectiveConfig
from gocube_golden.process_supervision import atomic_write_json
from gocube_golden.orchestrator_v2 import (
    ArenaRunResult,
    ArenaRunner,
    ContinuousTrainingRunnerV2,
    EXECUTION_INTENT_SCHEMA,
    ProductionTrainOne,
    STOP_SCHEMA,
    SupervisorAction,
    SupervisorPolicy,
    SupervisorV2,
)
import gocube_golden.orchestrator_v2.continuous_training as continuous_training
import gocube_golden.orchestrator_v2._continuous_training_core as training_core
from gocube_golden.provenance import sha256_fingerprint
from gocube_golden import telegram_notifier
from tools.arena_engine import ArenaExecutionConfig


SHA = "sha256:" + "a" * 64


def _config(*, learning_rate: float = 0.0003, sims: int = 128, games: int = 128) -> EffectiveConfig:
    return EffectiveConfig(
        topology="torus9",
        compatibility={"topology": "torus9", "rules": "positional-superko"},
        self_play={"mcts_simulations": sims, "games_per_iteration": games},
        training={"learning_rate": learning_rate, "optimizer_steps": 160},
        replay={"window": 6, "cap": 40000},
        arena={"reference_gap": 1},
    )


def _arena_config() -> ArenaExecutionConfig:
    return ArenaExecutionConfig(
        games=4,
        workers=1,
        games_per_worker=2,
        inference_batch_rows=2,
        inference_batch_wait_ms=0.0,
        device="cpu",
        strict_production=False,
        min_mean_inference_batch_rows=0.0,
        min_effective_cpu_cores=0.0,
        early_gate_enabled=False,
    )


class FakeResolver:
    def __init__(self, runs_root: Path, parent: ResolvedCheckpointNode) -> None:
        self.runs_root = runs_root
        self.nodes = {parent.ref: parent}

    def add(self, node: ResolvedCheckpointNode) -> None:
        self.nodes[node.ref] = node

    def checkpoint(self, value):
        ref = value if isinstance(value, CheckpointRef) else CheckpointRef.from_dict(value)
        return self.nodes[ref]

    def ancestor(self, node: ResolvedCheckpointNode, count: int) -> ResolvedCheckpointNode:
        current = node
        for _ in range(count):
            current = self.nodes[current.node.parent]
        return current


class FakeLineageFactory:
    def __init__(self, runs_root: Path, config: EffectiveConfig) -> None:
        self.runs_root = runs_root
        self.config = config
        self.calls: list[dict[str, object]] = []

    def prepare(self, **kwargs):
        self.calls.append(kwargs)
        root = self.runs_root / "torus9" / "active" / str(kwargs["lineage_id"])
        (root / "metadata").mkdir(parents=True, exist_ok=True)
        (root / "manifest.json").write_text(
            json.dumps(
                {
                    "lineage_id": kwargs["lineage_id"],
                    "topology": "torus9",
                    "status": "ACTIVE",
                    "parent_checkpoint": kwargs["parent"].ref.to_dict(),
                    "git_commit": "test",
                    "config_fingerprint": self.config.fingerprint,
                    "created_at": "now",
                    "checkpoint_hashes": {},
                }
            ),
            encoding="utf-8",
        )
        config_ref = EffectiveConfigRef(
            ArtifactRef("metadata/effective.json", SHA),
            self.config.fingerprint,
        )
        resolved = ResolvedEffectiveConfig(
            config_ref,
            ResolvedArtifact(
                config_ref.artifact,
                root / "metadata/effective.json",
                root,
                "torus9",
                str(kwargs["lineage_id"]),
                "ACTIVE",
                {"immutable_verified": True},
            ),
            self.config,
        )
        return root, resolved


def _node(
    root: Path,
    config: EffectiveConfig,
    lineage: str,
    generation: int,
    parent: CheckpointRef | None,
    checkpoint_id: str | None = None,
) -> ResolvedCheckpointNode:
    checkpoint_id = checkpoint_id or f"M{generation}"
    checkpoint = CheckpointRef(
        "torus9",
        lineage,
        checkpoint_id,
        generation,
        f"checkpoints/{checkpoint_id}.pt",
        SHA,
    )
    node = CheckpointNode(
        checkpoint=checkpoint,
        genesis=parent is None,
        parent=parent,
        fresh_replay=None if parent is None else ArtifactRef("replay/fresh.jsonl", SHA),
        effective_config=EffectiveConfigRef(
            ArtifactRef("metadata/effective.json", SHA), config.fingerprint
        ),
        provenance=ArtifactRef("metadata/provenance.json", SHA),
    )
    physical = SimpleNamespace(path=root / lineage / checkpoint.path)
    return ResolvedCheckpointNode(
        node=node,
        checkpoint=physical,  # type: ignore[arg-type]
        effective_config=SimpleNamespace(ref=node.effective_config, config=config),  # type: ignore[arg-type]
        provenance=SimpleNamespace(),  # type: ignore[arg-type]
        owner_root=root / lineage,
        owner_status="ACTIVE",
    )


class FakeTrainOne:
    def __init__(self, resolver: FakeResolver, root: Path, config: EffectiveConfig) -> None:
        self.resolver = resolver
        self.root = root
        self.config = config
        self.parents: list[CheckpointRef] = []
        self.calls: list[int] = []
        self.stop_runner: ContinuousTrainingRunnerV2 | None = None
        self.stop_at: int | None = None
        self.stop_once = True

    def __call__(self, *, parent, config, output_lineage):
        generation = parent.generation + 1
        self.parents.append(parent.ref)
        self.calls.append(generation)
        child = _node(
            self.root / "torus9" / "active",
            self.config,
            output_lineage.lineage_id,
            generation,
            parent.ref,
        )
        self.resolver.add(child)
        if self.stop_runner is not None and self.stop_at == generation and self.stop_once:
            self.stop_runner.request_soft_stop(reason="test")
            self.stop_once = False
        return child


class FakeArena:
    def __init__(self) -> None:
        self.requests = []

    def run(self, request):
        self.requests.append(request)
        identity = ArenaRunner._identity(request)
        return ArenaRunResult(
            evaluation_id=f"fake-{request.candidate.generation}",
            evaluation_fingerprint=sha256_fingerprint(identity.to_dict()),
            output_dir=request.output_dir or Path("/tmp/canonical-evaluation"),
            identity=identity,
            summary={"games": 4, "W/L/D": [3, 1, 0]},
            validity="VALID",
        )


class FakeNotifier:
    def __init__(self, *, fail: bool = False) -> None:
        self.events: list[tuple[str, str]] = []
        self.fail = fail

    def send_now(self, key: str, text: str) -> None:
        if self.fail:
            raise RuntimeError("synthetic Telegram failure")
        self.events.append((key, text))


def _runner(
    tmp_path: Path,
    *,
    generations: int | None,
    cadence: int = 5,
    effective_config: EffectiveConfig | None = None,
    notifier: object | None = None,
    self_play_concurrency_sweep=None,
):
    config = effective_config or _config()
    parent_root = tmp_path / "parent"
    parent = _node(parent_root, config, "parent-lineage", 20, None)
    resolver = FakeResolver(tmp_path / "runs", parent)
    lineage = FakeLineageFactory(resolver.runs_root, config)
    train = FakeTrainOne(resolver, resolver.runs_root, config)
    arena = FakeArena()
    runner = ContinuousTrainingRunnerV2(
        parent_checkpoint=parent.ref,
        lineage_id="continuous-lineage",
        effective_config=config,
        generations=generations,
        arena_cadence=cadence,
        arena_config=_arena_config(),
        resolver=resolver,  # type: ignore[arg-type]
        lineage_factory=lineage,  # type: ignore[arg-type]
        train_one=train,  # type: ignore[arg-type]
        arena_runner=arena,  # type: ignore[arg-type]
        reporter=lambda *_args: None,
        notifier=notifier,
        self_play_concurrency_sweep=self_play_concurrency_sweep,
    )
    train.stop_runner = runner
    return runner, train, arena, resolver, parent


def test_continuous_runner_trains_sequentially_and_chains_parent(tmp_path: Path) -> None:
    runner, train, _arena, _resolver, parent = _runner(tmp_path, generations=3)

    result = runner.run()

    assert train.calls == [21, 22, 23]
    assert [ref.generation for ref in train.parents] == [20, 21, 22]
    assert result.final_checkpoint.generation == 23
    assert result.state == "COMPLETED"


def test_resume_reuses_committed_generations_and_soft_stop_is_safe(tmp_path: Path) -> None:
    runner, train, _arena, _resolver, _parent = _runner(tmp_path, generations=None)
    train.stop_at = 22

    first = runner.run()
    assert first.state == "SOFT_STOPPED"
    assert train.calls == [21, 22]
    assert json.loads(runner.state_path.read_text())['soft_stop_requested'] is True

    train.stop_at = 23
    train.stop_once = True
    second = runner.run()
    assert second.state == "SOFT_STOPPED"
    assert train.calls == [21, 22, 23]
    assert second.final_checkpoint.generation == 23


def test_soft_stop_finishes_current_generation_without_starting_next_or_arena(
    tmp_path: Path,
) -> None:
    runner, train, arena, _resolver, _parent = _runner(tmp_path, generations=None, cadence=1)
    train.stop_at = 21

    result = runner.run()

    assert result.state == "SOFT_STOPPED"
    assert train.calls == [21]
    assert arena.requests == []
    assert json.loads(runner.state_path.read_text())["state"] == "SOFT_STOPPED"


def test_sigterm_becomes_soft_stop_after_current_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    installed: dict[int, object] = {}

    def capture_handler(signum: int, handler: object) -> None:
        installed[signum] = handler

    monkeypatch.setattr(training_core.signal, "signal", capture_handler)
    runner, train, arena, _resolver, _parent = _runner(tmp_path, generations=None, cadence=1)
    original_train = train

    def train_and_signal(*, parent, config, output_lineage):
        child = original_train(parent=parent, config=config, output_lineage=output_lineage)
        handler = installed[signal.SIGTERM]
        assert callable(handler)
        handler(signal.SIGTERM, None)
        return child

    runner.train_one = train_and_signal  # type: ignore[assignment]

    result = runner.run()

    assert result.state == "SOFT_STOPPED"
    assert train.calls == [21]
    assert arena.requests == []
    stop_request = json.loads(runner.soft_stop_path.read_text())
    assert stop_request["requested_by"] == f"signal-{signal.SIGTERM}"


def test_arena_runs_exactly_on_relative_cadence_and_is_lineage_owned(tmp_path: Path) -> None:
    runner, train, arena, _resolver, _parent = _runner(tmp_path, generations=5, cadence=2)

    result = runner.run()

    assert result.state == "COMPLETED"
    assert [request.candidate.generation for request in arena.requests] == [22, 24]
    assert all(request.candidate.lineage_id == request.reference.lineage_id for request in arena.requests)
    assert all(request.output_dir == runner.lineage_root / "arena" / f"generation-{request.candidate.generation:04d}" for request in arena.requests)
    assert (runner.lineage_root / "arena" / "generation-0022" / "result.json").is_file()
    assert not (runner.lineage_root / "arena" / "generation-0022" / "checkpoints").exists()


def test_resume_preserves_arena_cadence_without_rerunning_completed_arena(tmp_path: Path) -> None:
    runner, train, arena, _resolver, _parent = _runner(tmp_path, generations=None, cadence=2)
    train.stop_at = 21
    runner.run()
    assert [request.candidate.generation for request in arena.requests] == []

    train.stop_at = 25
    train.stop_once = True
    runner.run()
    assert [request.candidate.generation for request in arena.requests] == [22, 24]


def test_parent_checkpoint_is_referenced_but_not_copied(tmp_path: Path) -> None:
    runner, _train, _arena, _resolver, parent = _runner(tmp_path, generations=1)

    runner.run()

    assert not (runner.lineage_root / parent.ref.path).exists()
    manifest = json.loads((runner.lineage_root / "manifest.json").read_text())
    assert manifest["parent_checkpoint"] == parent.ref.to_dict()
    state = json.loads(runner.state_path.read_text())
    assert state["parent_checkpoint"] == parent.ref.to_dict()


def test_cross_lineage_arena_uses_canonical_evaluation_scope(tmp_path: Path) -> None:
    base = _config()
    config = EffectiveConfig(
        topology=base.topology,
        compatibility=base.compatibility,
        self_play=base.self_play,
        training=base.training,
        replay=base.replay,
        arena={"reference_gap": 5},
    )
    runner, _train, arena, _resolver, _parent = _runner(
        tmp_path, generations=1, cadence=1, effective_config=config
    )

    runner.run()

    assert len(arena.requests) == 1
    assert arena.requests[0].candidate.lineage_id != arena.requests[0].reference.lineage_id
    assert arena.requests[0].output_dir is None


def test_scratch_parent_keeps_its_step_in_the_periodic_arena(tmp_path: Path) -> None:
    parent_config = EffectiveConfig(topology="torus9", compatibility={"input_channels": 5},
                                    training={"training_seed": 12345},
                                    extensions={"training_driver": "offline_scratch"})
    parent = _node(tmp_path, parent_config, "offline", 20, None, checkpoint_id="S92000")
    resolver = FakeResolver(tmp_path / "runs", parent)
    arena = FakeArena()
    reports = []
    config = _config()
    runner = ContinuousTrainingRunnerV2(
        parent_checkpoint=parent.ref, lineage_id="online", effective_config=config,
        generations=1, arena_cadence=1, arena_reference_parent=True, arena_config=_arena_config(),
        resolver=resolver, lineage_factory=FakeLineageFactory(resolver.runs_root, config),
        train_one=FakeTrainOne(resolver, resolver.runs_root, config), arena_runner=arena,
        reporter=lambda message, *_: reports.append(message), notifier=FakeNotifier())
    runner.run()
    request, = arena.requests
    assert request.reference.ref == parent.ref and request.reference_label == "S92000"
    assert request.comparison == "M21-vs-S92000"
    assert "Parent training seed: 12345" in reports[0]
    assert any("Arena M21 vs S92000" in line for line in reports)


def test_start_report_contains_resolved_operator_values(tmp_path: Path) -> None:
    runner, _train, _arena, _resolver, _parent = _runner(tmp_path, generations=0)
    messages: list[str] = []
    runner.reporter = lambda message, *_details: messages.append(str(message))

    runner.run()

    assert messages and "LR=0.0003" in messages[0]
    assert "replay=6 generations / 40000 positions" in messages[0]
    assert "self-play MCTS=128 sims" in messages[0]
    assert "games/generation=128" in messages[0]
    assert "Arena cadence=every 5 generations" in messages[0]


def test_injected_notifier_gets_operator_events_without_generation_log_spam(tmp_path: Path) -> None:
    notifier = FakeNotifier()
    runner, _train, _arena, _resolver, _parent = _runner(
        tmp_path, generations=5, cadence=2, notifier=notifier
    )

    runner.run()

    events = [text.split(" — ", 1)[0] for _key, text in notifier.events]
    assert events == [
        "START",
        "ARENA_COMPLETED",
        "ARENA_COMPLETED",
        "COMPLETED",
    ]
    start = notifier.events[0][1]
    assert "LR=0.0003" in start
    assert "replay=6 generations / 40000 positions" in start
    assert "self-play MCTS=128 sims" in start
    assert "games/generation=128" in start
    assert "Arena cadence=every 2 generations" in start


def test_notifier_none_never_constructs_telegram_or_sends_network(tmp_path: Path, monkeypatch) -> None:
    calls: list[object] = []

    class ForbiddenTelegram:
        def __init__(self, *_args, **_kwargs):
            calls.append("constructed")
            raise AssertionError("runner must not construct TelegramNotifier")

    monkeypatch.setattr(continuous_training, "TelegramNotifier", ForbiddenTelegram, raising=False)
    monkeypatch.setattr(
        telegram_notifier,
        "_send",
        lambda *_args: calls.append("network send"),
    )
    runner, _train, _arena, _resolver, _parent = _runner(tmp_path, generations=1)
    result = runner.run()

    assert result.state == "COMPLETED"
    assert calls == []


def test_telegram_failure_is_fail_open_for_continuous_training(tmp_path: Path) -> None:
    notifier = FakeNotifier(fail=True)
    runner, _train, _arena, _resolver, _parent = _runner(
        tmp_path, generations=1, notifier=notifier
    )

    result = runner.run()

    assert result.state == "COMPLETED"


def test_soft_stop_operator_events_are_durable_and_resumable(tmp_path: Path) -> None:
    notifier = FakeNotifier()
    runner, train, _arena, _resolver, _parent = _runner(
        tmp_path, generations=None, cadence=1, notifier=notifier
    )
    train.stop_at = 21

    result = runner.run()

    events = [text.split(" — ", 1)[0] for _key, text in notifier.events]
    assert result.state == "SOFT_STOPPED"
    assert events == ["START", "SOFT_STOP_REQUESTED", "SOFT_STOPPED"]


def test_resume_launch_sends_a_new_start_event(tmp_path: Path) -> None:
    notifier = FakeNotifier()
    runner, train, _arena, _resolver, _parent = _runner(
        tmp_path, generations=None, notifier=notifier
    )
    train.stop_at = 21

    first = runner.run()
    assert first.state == "SOFT_STOPPED"

    train.stop_at = 22
    train.stop_once = True
    second = runner.run()

    assert second.state == "SOFT_STOPPED"
    starts = [(key, text) for key, text in notifier.events if text.startswith("START —")]
    assert len(starts) == 2
    assert starts[0][0] != starts[1][0]


def test_non_golden_operator_values_are_reported_not_rejected(tmp_path: Path) -> None:
    config = _config(learning_rate=0.0002, sims=256, games=90)
    runner, _train, _arena, _resolver, _parent = _runner(
        tmp_path, generations=0, effective_config=config
    )

    result = runner.run()

    assert result.state == "COMPLETED"
    manifest = json.loads((runner.lineage_root / "manifest.json").read_text())
    assert manifest["operator_tunables"]["learning_rate"] == 0.0002
    assert manifest["operator_tunables"]["self_play_mcts_simulations"] == 256
    assert manifest["operator_tunables"]["games_per_generation"] == 90


def test_sweep_reporting_verifies_actual_execution_values(tmp_path: Path) -> None:
    sweep = continuous_training.SelfPlayConcurrencySweep(
        start_after_generation=0,
        workers=16,
        baseline=continuous_training.SelfPlayConcurrencyMode("baseline", 4, 64),
        modes=(continuous_training.SelfPlayConcurrencyMode("six-by-96", 6, 96),),
    )
    mode = sweep.modes[0]
    runner = object.__new__(ContinuousTrainingRunnerV2)
    runner.config = SimpleNamespace(
        effective_config=SimpleNamespace(self_play={"games_per_iteration": 384, "mcts_simulations": 200}),
        self_play_concurrency_sweep=sweep,
    )
    runner._lineage_root = tmp_path
    runner.logger = logging.getLogger(__name__)

    summary_path = runner._summary_path(7)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "orchestrator_selfplay": {
            "games": 384,
            "moves": 100,
            "games_per_hour": 1382400.0,
            "selfplay_time_sec": 1.0,
            "execution": {
                "workers": 16,
                "active_games_per_worker": 6,
                "total_active_contexts": 96,
            },
            "inference": {},
            "timing": {},
        }
    }
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    observation = runner._load_sweep_observation(7, mode, role="sweep")

    assert observation is not None
    assert observation["actual_execution"] == {
        "workers": 16,
        "active_games_per_worker": 6,
        "total_active_contexts": 96,
    }
    assert observation["stable"] is True

    summary["orchestrator_selfplay"]["execution"]["total_active_contexts"] = 64  # type: ignore[index]
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    mismatched = runner._load_sweep_observation(7, mode, role="sweep")

    assert mismatched is not None
    assert mismatched["stable"] is False
    assert "do not match the selected mode" in str(mismatched["stability_reasons"])


def test_failed_sweep_mode_retries_same_generation_at_baseline_after_durable_stop(
    tmp_path: Path,
):
    base = _config()
    config = EffectiveConfig(
        topology=base.topology,
        compatibility=base.compatibility,
        self_play=base.self_play,
        training=base.training,
        replay=base.replay,
        execution={"workers": 16, "active_contexts": 64, "active_games_per_worker": 4},
        arena=base.arena,
    )
    sweep = continuous_training.SelfPlayConcurrencySweep(
        start_after_generation=20,
        workers=16,
        baseline=continuous_training.SelfPlayConcurrencyMode("baseline", 4, 64),
        modes=(continuous_training.SelfPlayConcurrencyMode("six-by-96", 6, 96),),
    )
    runner, _unused_train, _arena, resolver, parent = _runner(
        tmp_path,
        generations=1,
        effective_config=config,
        self_play_concurrency_sweep=sweep,
    )

    class RecordingProductionTrainOne(ProductionTrainOne):
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []
            self.supervisor_actions: list[SupervisorAction] = []
            self.failed = False

        def __call__(
            self,
            *,
            parent,
            config,
            output_lineage,
            execution_overrides=None,
            acknowledge_stopped_execution=False,
        ):
            generation = parent.generation + 1
            self.calls.append(
                {
                    "generation": generation,
                    "parent": parent.ref,
                    "overrides": dict(execution_overrides or {}),
                    "acknowledge": acknowledge_stopped_execution,
                }
            )
            execution_id = f"{output_lineage.lineage_id}:generation:{generation}"
            runtime = output_lineage.root / "runtime"
            if not self.failed:
                self.failed = True
                atomic_write_json(
                    runtime / "execution-intent.json",
                    {
                        "schema": EXECUTION_INTENT_SCHEMA,
                        "execution_id": execution_id,
                        "attempt": 1,
                    },
                )
                atomic_write_json(
                    runtime / "supervisor-stop.json",
                    {
                        "schema": STOP_SCHEMA,
                        "execution_id": execution_id,
                        "attempt": 1,
                        "reason": "test mode technical failure",
                    },
                )
                raise RuntimeError("production generation stopped after supervisor failure")

            supervisor = SupervisorV2(
                output_lineage.root,
                execution_id=execution_id,
                liveness_path=runtime / "heartbeats" / f"generation-{generation:04d}.json",
                progress_path=runtime / "heartbeats" / f"generation-{generation:04d}.json",
                command=[sys.executable, "-c", "pass"],
                policy=SupervisorPolicy(max_retries=0, poll_interval_seconds=0.001),
            )
            assert acknowledge_stopped_execution is True
            assert supervisor.acknowledge_stopped_execution().success
            assert not supervisor.stop_path.exists()
            plan = supervisor.plan()
            self.supervisor_actions.append(plan.action)
            assert plan.action is SupervisorAction.START
            assert supervisor.run_once().success
            child = _node(
                resolver.runs_root / "torus9" / "active",
                config.config if isinstance(config, ResolvedEffectiveConfig) else config,
                output_lineage.lineage_id,
                generation,
                parent.ref,
            )
            resolver.add(child)
            return child

    train = RecordingProductionTrainOne()
    runner.train_one = train

    result = runner.run()

    assert result.state == "COMPLETED"
    assert [call["generation"] for call in train.calls] == [21, 21]
    assert [call["parent"] for call in train.calls] == [parent.ref, parent.ref]
    assert train.calls[0]["overrides"] == {
        "active_games_per_worker": 6,
        "total_active_contexts": 96,
    }
    assert train.calls[0]["acknowledge"] is False
    assert train.calls[1]["overrides"] == {
        "active_games_per_worker": 4,
        "total_active_contexts": 64,
    }
    assert train.calls[1]["acknowledge"] is True
    assert train.supervisor_actions == [SupervisorAction.START]
    assert result.final_checkpoint.generation == 21
    assert json.loads(runner.state_path.read_text())["performance_sweep"]["retry_baseline_generation"] is None


def test_runner_is_a_coordinator_and_does_not_import_training_engine(tmp_path: Path) -> None:
    del tmp_path
    source = inspect.getsource(continuous_training)
    assert "ProductionTrainOne" in source
    assert "ArenaRunnerV2" in source
    assert "torus9_run_driver" not in source
    assert "torch" not in source
    assert "run_generation_v2" not in source


def test_terminal_events_include_stop_reason_and_checkpoint(tmp_path: Path) -> None:
    from gocube_golden.notifications import RecordingEventSink, format_event

    sink = RecordingEventSink()
    runner, train, arena, _resolver, _parent = _runner(
        tmp_path, generations=None, cadence=1
    )
    runner._event_sink = sink
    train.stop_at = 21
    result = runner.run()
    stopped = [event for event in sink.events if event.event_type == "RUN_STOPPED"]
    assert result.state == "SOFT_STOPPED"
    assert arena.requests == []
    assert len(stopped) == 1
    assert stopped[0].payload["reason"] == "soft stop: test"
    assert stopped[0].payload["checkpoint"] == "M21"
    assert format_event(stopped[0]).startswith("🛑 ALL STOPPED — GoCube AlphaZero\n")
    assert "Reason: soft stop: test" in format_event(stopped[0])

    # Stop a second launch at the same safe boundary.
    original_report_start = runner._report_start

    def stop_on_start(*args):
        original_report_start(*args)
        runner.request_soft_stop(reason="operator")

    runner._report_start = stop_on_start
    runner.run()
    stopped = [event for event in sink.events if event.event_type == "RUN_STOPPED"]
    assert len(stopped) == 2
    assert stopped[0].event_id != stopped[1].event_id
    assert stopped[1].payload["reason"] == "soft stop: operator"


def test_completion_reports_reason_on_each_launch(tmp_path: Path) -> None:
    from gocube_golden.notifications import RecordingEventSink, format_event

    sink = RecordingEventSink()
    runner, _train, _arena, _resolver, _parent = _runner(tmp_path, generations=0)
    runner._event_sink = sink
    runner.run()
    runner.run()
    completed = [event for event in sink.events if event.event_type == "RUN_COMPLETED"]
    assert len(completed) == 2
    assert completed[0].event_id != completed[1].event_id
    for event in completed:
        assert event.payload["reason"] == "iteration limit reached"
        assert event.payload["checkpoint"] == "M20"
        assert "🛑 ALL STOPPED" in format_event(event)


@pytest.mark.parametrize("generations", [None, 1, 3])
def test_soft_stop_during_arena_stops_before_next_generation_or_completion(
    tmp_path: Path, generations: int | None,
) -> None:
    from gocube_golden.notifications import RecordingEventSink, format_event

    sink = RecordingEventSink()
    runner, train, arena, _resolver, _parent = _runner(
        tmp_path, generations=generations, cadence=1
    )
    runner._event_sink = sink
    # Bound the regression case where the runner incorrectly starts M22.
    train.stop_at = 22
    original_arena_run = arena.run

    def stop_during_arena(request):
        result = original_arena_run(request)
        runner.request_soft_stop(reason="operator during Arena")
        return result

    arena.run = stop_during_arena
    result = runner.run()

    assert result.state == "SOFT_STOPPED"
    assert result.final_checkpoint.generation == 21
    assert train.calls == [21]
    assert len(arena.requests) == 1
    assert len(result.arenas) == 1
    state = json.loads(runner.state_path.read_text())
    assert state["state"] == "SOFT_STOPPED"
    assert state["soft_stop_requested"] is True
    assert state["active_generation"] is None
    assert state["active_phase"] is None
    assert state["arena_generations"] == [21]
    assert state["arena_results"][0]["evaluation_id"] == result.arenas[0].evaluation_id
    assert state["arena_results"][0]["summary"] == dict(result.arenas[0].summary)
    stopped = [event for event in sink.events if event.event_type == "RUN_STOPPED"]
    assert len(stopped) == 1
    assert stopped[0].payload["checkpoint"] == "M21"
    assert "Reason: soft stop: operator during Arena" in format_event(stopped[0])
    assert not any(event.event_type == "RUN_COMPLETED" for event in sink.events)

    # The persisted Arena result is reused after an explicit resume.
    resumed = runner.resume()
    assert len(arena.requests) == 1
    if generations == 1:
        assert resumed.state == "COMPLETED"
        assert train.calls == [21]
    else:
        assert resumed.state == "SOFT_STOPPED"
        assert train.calls == [21, 22]


def test_online_start_preserves_offline_parent_provenance_in_durable_event(tmp_path):
    from gocube_golden.notifications.formatter import format_event

    class Sink:
        structured = True
        def __init__(self):
            self.events = []
        def publish(self, event):
            self.events.append(event)

    runner, _, _, _, parent = _runner(tmp_path, generations=None)
    parent_config = _config().to_dict()
    parent_config['execution']['training_master_seed'] = 2026092702
    parent_config['replay']['sampling'] = {'mode': 'policy_surprise', 'weight': .5}
    parent.effective_config.config = EffectiveConfig.from_dict(parent_config)
    parent.owner_root.mkdir(parents=True)
    (parent.owner_root / 'manifest.json').write_text(json.dumps({'experiment': {'arm': 'C2560'}}))
    online = _config().to_dict()
    online['training'].update(learning_rate=.0001, batch_size=64, optimizer_steps_per_iteration=2560, gradient_clip=8)
    online['self_play'].update(games_per_iteration=1536, search_mode='pcr', tree_reuse=True,
        pcr={'cheap_simulations': 100, 'full_simulations': 400, 'full_probability': .33})
    online['replay'] = {'generations': 5, 'cap': None}
    online['arena']['simulations'] = 200
    sink = Sink()
    runner._event_sink = sink
    runner._launch_id = "test-start"
    reports = []
    runner.reporter = lambda message, details: reports.append(message)
    runner._report_start(parent, SimpleNamespace(config=EffectiveConfig.from_dict(online)))
    event = sink.events[0]
    # Formatting the persisted payload, rather than a custom message, must keep provenance.
    restored = type(event).from_dict(json.loads(json.dumps(event.to_dict())))
    text = format_event(restored)
    for message in (reports[0], text):
        for expected in ('ONLINE TRAINING STARTED', 'Parent: parent-lineage/M20',
                         f'Parent SHA256: {SHA}', 'Next generation: M21',
                         'Parent training seed: 2026092702', 'Tree reuse: ON',
                         'LR=0.0001', 'Steps: 2560', 'Batch: 64', 'Gradient clip: 8',
                         'replay=5 generations / no position cap', 'MCTS: 200 sims',
                         'Replay sampling: uniform (online); parent C2560 trained offline with Policy Surprise 0.5',
                         'Stop: operator request'):
            assert expected in message
    assert event.payload['replay'].get('sampling', {'mode': 'uniform'}) == {'mode': 'uniform'}


def test_restart_with_pending_stop_reconciles_admitted_child(tmp_path):
    runner, train, arena, _, _ = _runner(tmp_path, generations=2, cadence=1)

    def interrupted(*, parent, config, output_lineage):
        runner.request_soft_stop(reason="test")
        raise SystemExit("lost owner before child receipt")

    runner.train_one = interrupted
    with pytest.raises(SystemExit):
        runner.run()
    assert json.loads(runner.state_path.read_text())["active_phase"] == "generation"
    runner.train_one = train
    result = runner.run()
    assert result.state == "SOFT_STOPPED"
    assert train.calls == [21] and not arena.requests
    assert result.final_checkpoint.generation == 21


def test_technical_arena_blocks_next_generation(tmp_path, monkeypatch):
    from dataclasses import replace
    runner, train, arena, _, _ = _runner(tmp_path, generations=2, cadence=1)
    evaluate = arena.run
    monkeypatch.setattr(arena, "run", lambda request: replace(evaluate(request), validity="INVALID"))
    with pytest.raises((ValueError, RuntimeError), match="invalid Arena|validity"):
        runner.run()
    assert train.calls == [21]


def test_pause_at_generation_commit_precedes_arena_without_poll_delay(tmp_path):
    import time
    from gocube_golden.process_supervision import atomic_write_json
    from gocube_golden.orchestrator_v2.pause import PausePaths

    runner, train, arena, _, _ = _runner(tmp_path, generations=2, cadence=1)

    def pause_at_commit(*, parent, config, output_lineage):
        child = train(parent=parent, config=config, output_lineage=output_lineage)
        atomic_write_json(PausePaths(output_lineage.root).request, {"id": "now", "requested_at": time.time()})
        return child

    runner.train_one = pause_at_commit
    assert runner.run().state == "PAUSED"
    assert train.calls == [21] and not arena.requests
