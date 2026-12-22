from copy import deepcopy
from pathlib import Path

import pytest

from gocube_golden.orchestrator_v2.operator_job import parse_job
from gocube_golden.state import PASS
from tools.arena_daoqi import DaoqiOptions, DaoqiPlayerError, analysis_query, selected_action
from tools.arena_profiles.daoqi_report import external_report


def test_analysis_preserves_start_and_game_history_with_passes_and_seams():
    query = analysis_query("game:4", [0, 80, PASS, 8], 64)
    assert query["moves"] == [("B", "A9"), ("W", "J1"), ("B", "pass"), ("W", "J9")]
    assert query["analyzeTurns"] == [4]
    assert query["initialPlayer"] == "B"
    assert (query["boardXSize"], query["boardYSize"], query["komi"]) == (9, 9, 1.5)
    assert query["rules"]["ko"] == "POSITIONAL"
    assert not query["rules"]["suicide"]


def _response():
    return {
        "id": "game:4", "turnNumber": 4, "isDuringSearch": False,
        "rootInfo": {"visits": 64, "currentPlayer": "B"},
        "moveInfos": [
            {"move": "J9", "order": 1, "visits": 40, "prior": 0.8},
            {"move": "pass", "order": 0, "visits": 23, "prior": 0.1},
        ],
    }


def test_uses_engine_mcts_rank_even_if_other_move_has_more_visits_and_prior():
    query = analysis_query("game:4", [0, 80, PASS, 8], 64)
    response = _response()
    assert selected_action(response, query) == (PASS, 64)
    response["moveInfos"][1]["move"] = "J1"
    assert selected_action(response, query) == (80, 64)


@pytest.mark.parametrize("change", [
    {"id": "game:5"}, {"turnNumber": 3}, {"isDuringSearch": True},
    {"rootInfo": {"visits": 63, "currentPlayer": "B"}},
    {"rootInfo": {"visits": 64, "currentPlayer": "W"}},
    {"warning": "incompatible history"}, {"error": "engine error"},
    {"moveInfos": [{"move": "I9", "order": 0}]},
    {"moveInfos": [{"move": "A1", "order": 1}]},
    {"moveInfos": [{"move": "A1", "order": 0}, {"move": "pass", "order": 0}]},
])
def test_unusable_response_is_technical_instead_of_playing_a_fallback(change):
    with pytest.raises(DaoqiPlayerError):
        selected_action({**_response(), **change}, analysis_query("game:4", [0, 80, PASS, 8], 64))


def _job():
    return {"schema": "gocube-operator-job-v1", "run_id": "arena-external", "arenas": [{
        "id": "diagnostic", "candidate": "production/M313", "referee": "daoqi",
        "games": 16, "mcts_simulations": 64, "master_seed": 1234,
        "external_player": {"engine": "daoqi", "installation": "/opt/daoqi", "visits": 64},
        "execution": {"workers": 4, "games_per_worker": 4},
    }]}


def test_operator_external_arena_is_standalone_and_has_independent_budgets():
    raw = _job()
    item = parse_job(raw)["arenas"][0]
    assert item["execution"]["inference_batch_wait_ms"] == 4
    assert "reference" not in item
    assert item["external_player"]["analysis_workers"] == 64
    assert DaoqiOptions.from_dict(item["external_player"]).installation == Path("/opt/daoqi")
    with pytest.raises(ValueError, match="Arena-only"):
        parse_job({**raw, "training": {"iterations": 1}, "parent": "production/M313"})
    both = deepcopy(raw)
    both["arenas"][0]["reference"] = "production/M312"
    with pytest.raises(ValueError, match="replaces reference"):
        parse_job(both)


def test_report_keeps_official_results_and_uses_start_pairs_for_ci():
    records = [
        {"pair_id": "same", "technical_termination": None, "mapped_result": "A_WIN",
         "candidate_black": True, "golden_rescore": "WHITE", "start_trace": [1],
         "action_trace": [{"legal": True, "player": "reference", "visits": 64}], "wall_time_sec": 5},
        {"pair_id": "same", "technical_termination": None, "mapped_result": "B_WIN",
         "candidate_black": False, "golden_rescore": "BLACK", "start_trace": [1],
         "action_trace": [{"legal": True, "player": "candidate"}], "wall_time_sec": 7},
    ]
    kwargs = dict(wall_time=10, simulations=64, go_rows=64, daoqi={"nn_rows": 64},
                  gpu_memory={"max": 1000}, gpu_utilization={"mean": 50})
    result = external_report(records, **kwargs)
    assert result["gocube_win_rate"] == 0.5
    assert result["gocube_elo_vs_daoqi"] == 0
    assert result["gocube_win_rate_ci95"] == [0, 1]
    assert result["golden_rescore"]["wld_delta"] == {"wins": -1, "losses": 1, "draws": 0}
    records[0]["technical_termination"] = "ERROR_EXTERNAL_SEARCH"
    result = external_report(records, **kwargs)
    assert result["technical_games"] == 1
    assert result["gocube_win_rate_ci95"] is None


def test_async_transport_routes_out_of_order_replies_and_times_out(tmp_path):
    import asyncio
    import json

    from tools.arena_daoqi import DaoqiAnalysis, DaoqiPlayer

    async def exercise():
        class MockProcess:
            def __init__(self):
                self.requests = asyncio.Queue()
                self.stdout = asyncio.StreamReader()
                self.stdin = self
                self.returncode = None

            def write(self, data):
                self.requests.put_nowait(json.loads(data))

            async def drain(self):
                pass

            def kill(self):
                self.returncode = -9
                self.stdout.feed_eof()

        options = DaoqiOptions(tmp_path, timeout_seconds=0.1)
        client = DaoqiAnalysis(DaoqiPlayer(options, "", "", ""), tmp_path)
        client.loop.close()
        client.loop = asyncio.get_running_loop()
        process = client.process = MockProcess()
        reader = asyncio.create_task(client._read())
        actions = [0, 80, PASS, 8]
        first = asyncio.create_task(client._request("first", actions))
        second = asyncio.create_task(client._request("second", actions))
        await process.requests.get()
        await process.requests.get()
        for request_id in ("second", "first"):
            process.stdout.feed_data((json.dumps({**_response(), "id": request_id}) + "\n").encode())
        assert await first == (PASS, 64)
        assert await second == (PASS, 64)
        with pytest.raises(DaoqiPlayerError, match="transport failure"):
            await client._request("timeout", actions)
        assert process.returncode == -9
        await reader
        with pytest.raises(DaoqiPlayerError, match="transport failure"):
            await client._request("next", actions)

    asyncio.run(exercise())


def test_cooperative_worker_records_an_illegal_daoqi_move_as_technical():
    # Production workers start with a fresh CUDA context even when earlier
    # tests in the parent process have already used the GPU.
    import multiprocessing

    process = multiprocessing.get_context("spawn").Process(target=_check_illegal_external_action)
    process.start()
    try:
        process.join(timeout=45)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join()


def _check_illegal_external_action():
    from unittest.mock import patch

    with patch("tools.arena_profiles.daoqi_referee.installed_oracle", return_value="unused"):
        _run_illegal_external_action()


def _run_illegal_external_action():
    from queue import Queue
    from threading import Event, Thread

    import torch

    from gocube_golden.rules import apply_action
    from gocube_golden.state import initial_state
    from gocube_golden.topology import TORUS_9X9
    from gocube_golden.torus9 import torus9_state_identity
    from tools.arena_profiles.torus9 import Torus9ArenaProfile

    state = apply_action(initial_state(topology=TORUS_9X9, komi=1.5), 0).after
    tasks, requests, responses = Queue(), Queue(), Queue()
    tasks.put({
        "run_id": "run", "comparison": "comparison", "pair_id": "pair", "game_id": "game",
        "start_id": "start", "worker_id": 0, "state": torus9_state_identity(state), "trace": [0],
        "candidate_black": True, "candidate_hash": "candidate", "reference_hash": "external",
        "external_reference": True, "referee": {"id": "daoqi"}, "komi": 1.5, "game_seed": 42,
    })
    start = Event()
    start.set()
    profile = Torus9ArenaProfile(komi=1.5, referee="daoqi", five_channel=True)
    worker = Thread(target=profile.worker_main, daemon=True, args=(
        0, tasks, 1, 0.0, "candidate", "external",
        torch.empty((1, 5, 81)), torch.empty((1, 82)), torch.empty((1, 3)),
        requests, [responses], start,
    ))
    worker.start()

    while (message := requests.get(timeout=10))["kind"] != "external_search":
        assert message["kind"] in {"ready", "activity"}
    assert message.pop("history") == [0]
    responses.put({**message, "action": 0, "visits": 64})
    while (message := requests.get(timeout=10))["kind"] != "done":
        assert message["kind"] == "activity"
    row, = message["records"]
    assert row["technical_termination"] == "ERROR_ILLEGAL_PLAYER_ACTION"
    assert row["mapped_result"] is None
    assert row["action_trace"] == [{
        "ply": 1, "side_to_move": "WHITE", "player": "reference",
        "action": 0, "visits": 64, "legal": False, "error": row["error"],
    }]
    worker.join(timeout=2)
    assert not worker.is_alive()

def test_tree_reuse_collection_contract_and_slot_codec():
    import torch
    from gocube_golden.orchestrator_v2.daoqi_collection import write_reuse_trace, decode_reuse_visits
    raw = {"schema":"gocube-operator-job-v1","run_id":"reuse16",
           "self_play":{"generate_only":True,"tree_reuse":True,"root_noise":True,
                        "board_mix":{"16":1},"komi_cycle":[5.5,4.5,3.5],
                        "external_player":{"engine":"daoqi","installation":"/opt/daoqi",
                                           "capacity":64,"analysis_workers":64}},
           "training":{"iterations":None,"games_per_iteration":64,"mcts_simulations":256},
           "execution":{"workers":16}}
    job = parse_job(raw)
    assert parse_job(job) == job
    opts = DaoqiOptions.from_dict(job["self_play"]["external_player"])
    assert opts.tree_reuse and opts.executable == Path("/opt/daoqi/build/cuda-reuse/katago")
    raw["training"]["games_per_iteration"] = 128
    with pytest.raises(ValueError, match="exclusive slot"):
        parse_job(raw)
    dest = torch.zeros(10)
    write_reuse_trace((7, [0, PASS, 255]), dest)
    assert dest[:5].tolist() == [7,3,0,-1,255]
    assert decode_reuse_visits(torch.tensor([1,2]), torch.tensor([23])) == ((1,2),23)
    arena = _job()
    arena["arenas"][0]["external_player"]["tree_reuse"] = True
    with pytest.raises(ValueError, match="collection-only"):
        parse_job(arena)


def test_reuse_request_validates_inherited_budget(tmp_path):
    import asyncio
    import json
    from tools.arena_daoqi import DaoqiAnalysis, DaoqiPlayer
    async def exercise():
        class MockProcess:
            def __init__(self):
                self.requests = asyncio.Queue()
                self.stdout = asyncio.StreamReader()
                self.stdin = self
                self.returncode = None
            def write(self, data): self.requests.put_nowait(json.loads(data))
            async def drain(self): pass
        options = DaoqiOptions(tmp_path, timeout_seconds=1, tree_reuse=True)
        client = DaoqiAnalysis(DaoqiPlayer(options,"","",""), tmp_path, targets=True)
        client.loop.close()
        client.loop = asyncio.get_running_loop()
        process = client.process = MockProcess()
        reader = asyncio.create_task(client._read())
        for inherited in [17,None,64]:
            task = asyncio.create_task(client._request("game:4", [0,80,PASS,8], slot=3))
            query = await process.requests.get()
            assert query["gocubeReuseSlot"] == 3
            reply = _response()
            if inherited is not None:
                reply["gocubeInheritedRootVisits"] = inherited
            process.stdout.feed_data((json.dumps(reply)+"\n").encode())
            if inherited == 17:
                counts, measured = await task
                assert sum(counts) == 63 and measured == 17
            else:
                with pytest.raises(DaoqiPlayerError, match="inherited"):
                    await task
        process.stdout.feed_eof()
        await reader
    asyncio.run(exercise())
