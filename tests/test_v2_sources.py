import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from conftest import operator_entry
from gocube_golden.notifications import NotificationDispatcher, NotificationStore
from gocube_golden.orchestrator_v2 import execution_permit as permits
from gocube_golden.orchestrator_v2 import frozen_collection, operator_job, replay_sources
from tools.arena_daoqi import analysis_query, visit_target, DaoqiPlayerError


def test_native_default_and_explicit_legacy():
    raw = {"schema": operator_job.SCHEMA, "run_id": "native", "parent": "model/S1",
           "training": {"iterations": 1}}
    policy = operator_job.execution_policy(operator_job.parse_job(raw))
    assert policy["self_play_backend"] == "daoqi-native-v1"
    assert policy["referee_default"] == "golden-2"
    raw["self_play"] = {"search_backend": "golden-python"}
    for extra in ({}, {"override_reason": "control"}, {"allow_legacy_mcts": True}):
        with pytest.raises(ValueError, match="allow_legacy_mcts"):
            operator_job.execution_policy(operator_job.parse_job({**raw, **extra}))
    raw.update(allow_legacy_mcts=True, override_reason="control")
    assert operator_job.execution_policy(operator_job.parse_job(raw))["legacy_mcts"]


@pytest.mark.parametrize("size", [9, 13, 16, 19])
def test_visit_targets(size):
    query = analysis_query("test", [size - 1], 10, size, 6.5)
    assert query["komi"] == 6.5
    reply = {"id": "test", "isDuringSearch": False, "turnNumber": 1,
             "rootInfo": {"visits": 10, "currentPlayer": "W"},
             "moveInfos": [{"move": "pass", "order": 0, "visits": 3},
                           {"move": query["moves"][0][1][0] + "1", "order": 1, "visits": 6}]}
    assert visit_target(reply, query) == [0] * (size * size - 1) + [6, 3]
    reply["moveInfos"][1]["visits"] = 4
    with pytest.raises(DaoqiPlayerError):
        visit_target(reply, query)


@pytest.mark.skipif(not os.getenv("DAOQI_TEST_INSTALLATION") or not torch.cuda.is_available(), reason="Daoqi CUDA")
def test_cuda_collection(tmp_path, monkeypatch):
    raw = {"schema": operator_job.SCHEMA, "run_id": "dao-test",
           "self_play": {"generate_only": True, "komi": 4.5, "external_player": {
               "engine": "daoqi", "installation": os.environ["DAOQI_TEST_INSTALLATION"],
               "capacity": 4, "analysis_workers": 4}},
           "training": {"iterations": 1, "games_per_iteration": 2, "mcts_simulations": 4},
           "execution": {"workers": 1}}
    resolver = SimpleNamespace(runs_root=tmp_path)
    plan = operator_job.compile_job(raw, resolver=resolver)["workflow"]["steps"][0]["config"]
    monkeypatch.setattr(frozen_collection, "create_telegram_dispatcher", lambda root:
                        NotificationDispatcher(NotificationStore(root), background=False,
                                               transport=SimpleNamespace(send=lambda msg: {})))
    with operator_entry(), permits._production_authority(
            mode="generate-only", topology="torus9", run_id="dao-test", code_identity="commit"):
        result = frozen_collection.collect(dict(plan, workflow_id="dao-test"), resolver=resolver, resume=False)
    assert result["games"] == 2 and result["training_updates"] == 0
    root = Path(result["output"])
    assert not list((root / "checkpoints").glob("*"))
    catalog = json.loads((root / "runtime/artifact-catalog.json").read_text())
    refs = [{"path": k, "sha256": v["sha256"]} for k, v in catalog["entries"].items() if k.endswith(".pt")]
    dataset = dict(id="dao", topology="torus9", lineage_id=root.name, weight=3, shards=refs,
                   target="golden-2", komi=4.5, board_size=9)
    spec = replay_sources.normalize({"online": 1, "datasets": [dataset]}, 4)
    board, train, val = replay_sources.load_sources(spec, tmp_path, [], [])["dao"]
    assert board.komi == train[0]["komi"] == 4.5
    assert train[0]["game_id"] != val[0]["game_id"]
    assert (train[0]["visits"].sum(1) == 3).all()
    from test_five_channel_boards import scratch_parent
    from gocube_golden.torus9_five_channel_training import OrdinaryTrainer
    from gocube_golden.orchestrator_v2.scratch_benchmark import synthetic_window
    with operator_entry(), permits._test_authority():
        path = tmp_path / "synthetic.pt"
        scratch_parent(path, operator_job.MLV_ARCHITECTURE_ID)
        trainer = OrdinaryTrainer(path, learning_rate=.0001, seed=7, batch_size=2, device="cuda")
        history = synthetic_window()
        for name, _ in replay_sources.schedule(spec, 4, None):
            if name == "dao":
                trainer.step(train, board=board)
            else:
                trainer.step(history)
        assert all(state["step"] == 5 for state in trainer.optimizer.state.values())
        assert trainer.evaluate(val, batches=1, board=board)
    with pytest.raises(ValueError, match="overlap"):
        replay_sources.load_sources(spec, tmp_path, val, [])


@pytest.mark.parametrize("size", [9, 13, 16, 19])
def test_daoqi_arena_pipeline(tmp_path, monkeypatch, size):
    from test_orchestrator_v2_arena_runner import _resolved, SHA_A
    from gocube_golden.orchestrator_v2.production_entrypoint import _standalone_arena_request
    from gocube_golden.orchestrator_v2.arena_runner import ArenaRunnerV2
    from tools.arena_daoqi import DaoqiPlayer
    from tools.arena_profiles import get_profile
    node = _resolved(tmp_path, "fixture", 1, SHA_A)
    node.effective_config.config = SimpleNamespace(topology="torus9", extensions={},
        compatibility={"input_channels": 5, "architecture_id": operator_job.MLV_ARCHITECTURE_ID})
    monkeypatch.setattr(operator_job, "resolve_checkpoint", lambda *a, **kw: node)
    monkeypatch.setattr(DaoqiPlayer, "resolve", lambda options: DaoqiPlayer(options, SHA_A, SHA_A, "CUDA"))
    raw = {"schema": operator_job.SCHEMA, "run_id": "test", "arenas": [{
        "id": "vs", "candidate": "fixture/M1", "board_size": size, "komi": 5.5, "games": 2,
        "mcts_simulations": 4, "external_player": {"engine": "daoqi", "installation": "/fixture"}}]}
    plan = operator_job.compile_job(raw, runs_root=tmp_path)
    config = plan["workflow"]["steps"][0]["config"]
    request = _standalone_arena_request(config, SimpleNamespace(checkpoint=lambda raw: node))
    assert request.evaluation_topology == f"torus{size}"
    assert get_profile(request.profile).referee == "golden-2"
    assert get_profile(request.profile).search_backends["candidate"] == "daoqi-native-v1"
    assert ArenaRunnerV2._identity(request).to_dict()["reference"]["kind"] == "external_player"


def test_daoqi_generation_cycle_and_noise(tmp_path):
    from gocube_golden.orchestrator_v2.daoqi_collection import NoisyCollectionOptions
    from tools.arena_daoqi import DaoqiOptions
    raw = {"schema": operator_job.SCHEMA, "run_id": "cycle-test",
           "training": {"iterations": None, "games_per_iteration": 64, "mcts_simulations": 256},
           "self_play": {"generate_only": True, "board_mix": {"16": 1}, "root_noise": True,
                         "komi_cycle": [5.5, 4.5, 3.5],
                         "external_player": {"engine": "daoqi", "installation": str(tmp_path)}}}
    play = operator_job.parse_job(raw)["self_play"]
    for generation, expected in enumerate([5.5, 4.5, 3.5, 5.5], 1):
        mix = frozen_collection.generation_mix(dict(play, games_per_iteration=64), generation)
        [(offset, games, board, _)] = list(mix.shards())
        assert (offset, games, board.width, board.komi) == (0, 64, 16, expected)
    del raw["self_play"]["root_noise"]
    assert operator_job.parse_job(raw)["self_play"]["root_noise"] is True
    options = play["external_player"]
    assert DaoqiOptions.from_dict(options).settings(tmp_path)["rootNoiseEnabled"] == "false"
    noisy = NoisyCollectionOptions.from_dict(options).settings(tmp_path)
    assert noisy["rootNoiseEnabled"] == "true" and noisy["rootDirichletNoiseWeight"] == 0.25
    for invalid in ({"komi": 5.5}, {"komi_mix": {"3.5": 1, "4.5": 1}}, {"root_noise": 1}, {"root_noise": False},
                    {"komi_cycle": [5.5]}, {"komi_cycle": [5.5, 8.5]}):
        with pytest.raises(ValueError):
            operator_job.parse_job({**raw, "self_play": {**raw["self_play"], **invalid}})


def test_v5_frozen_cycle_uses_one_full_worker_pool_per_generation():
    from gocube_golden.orchestrator_v2.board_mix import run_wave
    cycle = [1.5, 2.5, 3.5, 4.5, 5.5, 6.5]
    raw = {"schema": operator_job.SCHEMA, "run_id": "v5-cycle", "parent": "source/S92000",
           "training": {"iterations": None, "games_per_iteration": 128, "mcts_simulations": 64},
           "execution": {"workers": 16},
           "self_play": {"generate_only": True, "komi_cycle": cycle, "board_mix": {"9": 1}}}
    job = operator_job.parse_job(raw)
    play = dict(job["self_play"], games_per_iteration=job["training"]["games_per_iteration"])
    for generation, expected in enumerate(cycle + cycle[:1], 1):
        wave, = frozen_collection.generation_mix(play, generation).waves()
        assert run_wave(lambda item, workers: (item[1], item[2].komi, workers),
                        wave, job["execution"]["workers"]) == [(128, expected, 16)]
    with pytest.raises(ValueError, match="komi_cycle"):
        operator_job.parse_job(dict(raw, self_play={"komi_cycle": cycle}))
