"""No production games, models, GPU or notification transport."""
import gc
import io
import pickle
import random
import weakref

import pytest
import torch

from gocube_golden import gns, golden2
from gocube_golden.board_spec import BoardSpec
from gocube_golden.gns_build import library
from gocube_golden.model_factory import new_model
from gocube_golden.orchestrator_v2.operator_job import parse_job
from gocube_golden.rules import apply_action, prepare_legal_actions
from gocube_golden.search import Evaluation, SearchSettings, SequentialPUCTSession
from gocube_golden.state import PASS, initial_state, research_state_from_stones
from gocube_golden.topology import torus
from gocube_golden.torus9_adaptation import _GameUnpickler
from gocube_golden.torus9_m137_5ch import MLV_ARCHITECTURE_ID, build_five_channel_observation
from tools.arena_profiles import get_profile

pytestmark = pytest.mark.skipif(not library().exists(), reason="build native/gns first")


def evaluation(n, a):
    return Evaluation(tuple(float(i == a) for i in range(n*n + 1)), (.7, .1, .2))


@pytest.mark.parametrize("n", [9, 13, 16, 19])
def test_torus_differential(n):
    graph = torus(n, n)
    for target in (n-1, n*(n-1)):
        stones = [0] * (n*n)
        stones[target] = 2
        for point in set(graph.neighbors(target)) - {0}:
            stones[point] = 1
        stones[1] = stones[n] = 1
        state = research_state_from_stones(stones, topology=graph)
        expected = apply_action(state, 0).after
        session = gns.NativeSession(state, SearchSettings(simulations=1))
        assert session.pending.legal_context == prepare_legal_actions(state)
        leaf = session.resume(evaluation(n, 0))
        assert leaf.state == expected and not leaf.state.stones[target]
        assert leaf.legal_context == prepare_legal_actions(expected)
        assert target not in leaf.legal_context.actions  # suicide
        result = session.resume(evaluation(n, n*n))
        assert result.action == 0 and result.root_q[0] == pytest.approx(-.5)
        assert sum(result.pi) == 1 and result.evaluator_calls == 2
        repeated = research_state_from_stones(stones, topology=graph,
                                               superko_history=[expected.board_key, state.board_key])
        ctx = gns.NativeSession(repeated, SearchSettings(simulations=1)).pending.legal_context
        assert 0 not in ctx.actions and ctx == prepare_legal_actions(repeated)
    rng = random.Random(n)
    state = initial_state(topology=graph, komi=1.5)
    for _ in range(n*n):
        legal = prepare_legal_actions(state)
        session = gns.NativeSession(state, SearchSettings(simulations=1))
        assert session.pending.legal_context == legal
        if len(legal.actions) == 1:
            break
        a = rng.choice(legal.actions[:-1])
        state = apply_action(state, a).after
        assert session.resume(evaluation(n, a)).state == state


@pytest.mark.parametrize("adapter", [gns.GoldenSearchAdapter(), golden2.Golden2SearchAdapter()])
@pytest.mark.parametrize("komi", [1.5, 2.5, 3.5, 4.5, 5.5, 6.5])
def test_double_pass_and_utility(komi, adapter):
    state = initial_state(topology=torus(9, 9), komi=komi)
    root = apply_action(state, PASS).after
    terminal = apply_action(root, PASS).after
    session = gns.NativeSession(root, SearchSettings(simulations=10), adapter=adapter)
    result = session.resume(evaluation(9, 81))
    assert result.action == PASS and result.root_visits[-1] == 10
    assert result.root_q[-1] == -adapter.terminal_utility(terminal)
    assert result.evaluator_calls == 1


def test_reuse_pause_and_release():
    root = initial_state(topology=torus(9, 9), komi=1.5)
    tree = gns.NativeTree(True)
    settings = SearchSettings(simulations=12, tree_reuse=True)
    def play(state, owner):
        session = gns.NativeSession(state, settings, tree=owner)
        while session.pending:
            session.resume(evaluation(9, session.pending.legal_context.actions[0]))
        return session.result
    first = play(root, tree)
    state = apply_action(root, first.action).after
    assert tree.advance(first.action, state)
    restored = _GameUnpickler.load_snapshot(io.BytesIO(pickle.dumps(tree)))
    second = play(state, tree)
    assert play(state, restored) == second
    assert sum(second.root_visits) > 12 and second.evaluator_calls == 12
    assert play(root, gns.NativeTree(True)) == first
    assert not tree.advance(second.action, root)
    ref = weakref.ref(root)
    del tree, root, restored
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize("komi", [1.5, 5.5])
@pytest.mark.parametrize("size", [9, 16])
def test_v5_interleaved_requests(komi, size):
    board = BoardSpec(size, size, komi)
    model = new_model(board=board, hidden=16, blocks=2, architecture_id=MLV_ARCHITECTURE_ID).eval()
    profile = get_profile(f"torus{size}|komi={komi}|5ch|backends=daoqi-native-v1,golden-python")
    state = initial_state(topology=board.graph, komi=komi)
    sessions = [gns.NativeSession(x, SearchSettings(simulations=3))
                for x in (state, apply_action(state, 8).after)]
    while any(s.pending for s in sessions):
        active = [s for s in sessions if s.pending]
        observations = []
        for session in active:
            req = session.pending
            ref = SequentialPUCTSession(req.state, SearchSettings(simulations=1)).pending
            obs = build_five_channel_observation(req.state, board, legal_context=req.legal_context)
            torch.testing.assert_close(obs, build_five_channel_observation(ref.state, board, legal_context=ref.legal_context))
            observations.append(obs)
        batch = torch.stack(observations)
        policy, wdl = profile.infer_batch(model, batch, torch.device("cpu"))
        with torch.no_grad():
            p, v, *_ = model(batch)
        torch.testing.assert_close(policy, p.softmax(1))
        torch.testing.assert_close(wdl, v.softmax(1))
        for s, pol, value in zip(active, policy, wdl):
            s.resume(Evaluation(pol.tolist(), tuple(value.tolist())))
    assert all(sum(s.result.root_visits) == 3 for s in sessions)
    assert sessions[1].result.root_visits[8] == 0


def test_profile_and_operator():
    pair = {"candidate": gns.BACKEND, "reference": gns.PYTHON}
    raw = dict(schema="gocube-operator-job-v1", run_id="gns-test", topology="torus9",
               arenas=[dict(id="a", candidate="test/M1", reference="test/M1",
                            search_backends=pair, referee="golden-2")])
    assert parse_job(raw)["arenas"][0]["search_backends"] == pair
    for n in (9, 13, 16, 19):
        profile = get_profile(f"torus{n}|komi=1.5|5ch|backends=daoqi-native-v1,golden-python")
        assert profile.search_backends == pair
    pair["candidate"] = "unknown"
    with pytest.raises(ValueError):
        parse_job(raw)


@pytest.mark.parametrize("size", [9, 16])
def test_two_lanes_same_hash_swapped_roles(size):
    from queue import SimpleQueue
    from threading import Event

    profile = get_profile(f"torus{size}|komi=1.5|simulations=3|5ch|tree_reuse=true|backends=daoqi-native-v1,golden-python")
    tasks, replies = SimpleQueue(), [SimpleQueue(), SimpleQueue()]
    start = next(iter(profile.select_starts(77, 1, komi=1.5)))
    for i in range(2):
        tasks.put(dict(start, game_id=str(i), run_id="test", candidate_black=bool(i), comparison="test",
                       pair_id="p", candidate_hash="h", reference_hash="h", komi=1.5, game_seed=i))
    policy = torch.zeros(2, size**2 + 1)
    policy[:, -1] = 1
    event = Event()
    event.set()

    class Broker:
        def put(self, msg):
            if msg["kind"] == "inference":
                replies[msg["lane_id"]].put(msg)
            if msg["kind"] in ("done", "error"):
                self.last = msg

    broker = Broker()
    profile.worker_main(0, tasks, 2, 0., "h", "h", torch.empty(2, 5, size**2),
                        policy, torch.tensor([[0., 1., 0.]]*2), broker, replies, event)
    assert broker.last["kind"] == "done", broker.last
    records = broker.last["records"]
    assert len(records) == 2
    for row in records:
        assert not row["technical_termination"], row["error"]
        assert {move["backend"] for move in row["action_trace"]} == {gns.BACKEND, gns.PYTHON}
    summary = profile.summarize(records, candidate_label="gns", reference_label="python", pairs=1)
    assert summary["search_stats"]["candidate"]["simulations"] == 6
    assert summary["search_stats"]["reference"]["simulations"] == 6


@pytest.mark.parametrize("size", [9, 16])
def test_selfplay_pause_at_move_with_noise(size):
    from gocube_golden import torus9_monolith as core, torus9_selfplay as sp
    from gocube_golden.provenance import CodeIdentity
    from gocube_golden.torus9_adaptation import AdaptationSearchContract

    board = BoardSpec(size, size, 1.5)
    ctx = sp.Torus9SelfPlayWorkerContext(
        board=board,
        run_id="test", model_checkpoint_label="M0", checkpoint_artifact_hash="test",
        master_seed=1, profile_fingerprint="test", code_identity=CodeIdentity("a"*40, "b"*40, True),
        contract=AdaptationSearchContract(simulations=8, komi=1.5, tree_reuse=True),
        profile_id=core.TORUS9_CURRENT_PROFILE_ID, expected_model_hash="test",
        referee=golden2.referee_contract(1.5), search_backend=gns.BACKEND)
    game = sp._Torus9CooperativeGame(ctx, "g1", None)

    def step(game):
        need = game.advance()
        while isinstance(need, sp.InferenceNeed):
            game.resume(Evaluation((1.,)*board.action_count, (0., 1., 0.)))
            need = game.advance(pause_at_move=True)
        assert isinstance(need, sp.GameSuspended), game.error
        assert sum(game.positions[-1].pi) == pytest.approx(1)
    step(game)
    copy = _GameUnpickler.load_snapshot(io.BytesIO(pickle.dumps(game)))
    step(game)
    step(copy)
    assert game.positions == copy.positions and len(game.trace) == 2


@pytest.mark.parametrize("name", ["gns-v1-s114000", "gns-v1-timing"])
def test_registered_match_templates_use_the_common_golden2_pipeline(name, monkeypatch, tmp_path):
    import json
    from pathlib import Path
    from gocube_golden.orchestrator_v2 import operator_job
    from gocube_golden.orchestrator_v2.production_entrypoint import _torus_profile_with_search
    from test_orchestrator_operator_arena_job import _node

    raw = json.loads(Path("configs/operator", name + ".json").read_text())
    node = _node("synthetic", "S1", 1, "a")
    monkeypatch.setattr(operator_job, "resolve_checkpoint", lambda *args, **kwargs: node)
    plan = operator_job.compile_job(raw, runs_root=tmp_path, execution_commit="a" * 40)
    assert plan["execution_policy"]["legacy_mcts"]
    assert len(plan["workflow"]["steps"]) == len(raw["arenas"])
    for step, item in zip(plan["workflow"]["steps"], raw["arenas"]):
        assert step["action"] == "arena"
        config = step["config"]
        profile = get_profile(_torus_profile_with_search(config["profile"], {}))
        assert profile.referee == "golden-2"
        assert profile.search_backends == item["search_backends"]
        assert config["arena_config"]["workers"] == item["execution"]["workers"]
    del raw["override_reason"]
    with pytest.raises(ValueError, match="override_reason"):
        operator_job.compile_job(raw, runs_root=tmp_path)
    del raw["allow_legacy_mcts"]
    raw["arenas"][0]["referee"] = "golden"
    with pytest.raises(ValueError, match="GOLDEN"):
        parse_job(raw)


def test_pcr_switches_add_new_visits_and_policy_uses_total_edges():
    state = initial_state(topology=torus(9, 9), komi=5.5)
    tree = gns.NativeTree(True)
    inherited = (0,) * 82
    for ply, budget in enumerate((100, 400, 100)):
        session = gns.NativeSession(
            state, SearchSettings(simulations=budget, tree_reuse=True), tree=tree,
            adapter=golden2.Golden2SearchAdapter())
        assert session.reused_root == (ply > 0)
        assert session.inherited_visits == sum(inherited)
        while session.pending:
            actions = session.pending.legal_context.actions
            policy = tuple(float(i in actions and i < 4) for i in range(81)) + (.01,)
            session.resume(Evaluation(policy, (.4, .2, .4)))
        result = session.result
        delta = [n - old for n, old in zip(result.root_visits, inherited)]
        assert min(delta) >= 0 and sum(delta) == budget
        assert result.pi == pytest.approx([n / sum(result.root_visits) for n in result.root_visits])
        if budget == 400:
            assert result.pi != pytest.approx([n / budget for n in delta])
        state = apply_action(state, result.action).after
        assert tree.advance(result.action, state)
        inherited = tuple(tree.core.result()[0])
        assert sum(inherited) == max(result.root_visits) - 1 > 0

    # A missing child cannot leak the old root into a new search.
    missing = next(i for i in prepare_legal_actions(state).actions if i != PASS and not inherited[i])
    state = apply_action(state, missing).after
    assert not tree.advance(missing, state)
    fresh = gns.NativeSession(state, SearchSettings(simulations=100, tree_reuse=True), tree=tree)
    assert not fresh.reused_root and fresh.inherited_visits == 0
