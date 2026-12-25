"""Real native GNS and five-channel inference adapters, using only scratch CPU data."""
import io
import json
import pickle

import pytest
import torch

from gocube_golden import gns, golden2
from gocube_golden.board_spec import BoardSpec
from gocube_golden.gns_build import library
from gocube_golden.model_factory import model_metadata, new_model
from gocube_golden.provenance import file_sha256
from gocube_golden.rules import apply_action, prepare_legal_actions
from gocube_golden.search import Evaluation, SearchSettings
from gocube_golden.state import PASS, initial_state, research_state_from_stones
from gocube_golden.torus9_adaptation import AdaptationSelfPlayAdapter, _GameUnpickler
from gocube_golden.torus9_m137_5ch import (
    KATAGO_NBT_ARCHITECTURE_ID, build_five_channel_observation,
)
from gocube_golden.torus9_selfplay import GameSuspended, InferenceNeed
from tools.arena_profiles import get_profile

pytestmark = pytest.mark.skipif(not library().exists(), reason="build native/gns first")


@pytest.fixture
def checkpoint(tmp_path):
    """Independent scratch weights saved with the actual production metadata contract."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(150)
            model = new_model(hidden=192, blocks=5, board=BoardSpec(9, 9, 1.5),
                              architecture_id=KATAGO_NBT_ARCHITECTURE_ID).eval()
        # Force PASS in the finite CPU smoke only. Other outputs remain genuine
        # model predictions; no mocked logits are sent into native search.
        with torch.no_grad():
            model.point_policy.weight.zero_()
            model.point_policy.bias.zero_()
            model.pass_policy.weight.zero_()
            model.pass_policy.bias.fill_(12.)
        meta = model_metadata(model)
        path = tmp_path / "S0.pt"
        torch.save({"metadata": meta, "model_state_dict": model.state_dict()}, path)
        path.with_suffix(".metadata.json").write_text(
            json.dumps({**meta, "artifact_sha256": file_sha256(path)}), encoding="utf-8",
        )
        yield path
    finally:
        torch.set_num_threads(threads)


def checked_batch(profile, model, observations):
    policy, wdl = profile.infer_batch(model, observations, torch.device("cpu"))
    with torch.no_grad():
        logits, values = model(observations)
    torch.testing.assert_close(policy, logits.softmax(1))
    torch.testing.assert_close(wdl, values.softmax(1))
    for head in (policy, wdl):
        assert torch.isfinite(head).all()
        torch.testing.assert_close(head.sum(1), torch.ones(head.shape[0]))
    return policy, wdl


@pytest.mark.parametrize("size,komi", [(9, 1.5), (13, 5.5), (16, 5.5), (19, 1.5)])
def test_native_arena_checkpoint_broker_wrapped_legal_and_pass(size, komi, checkpoint):
    board = BoardSpec(size, size, komi)
    profile = get_profile(
        f"torus{size}|komi={komi}|5ch|referee=golden-2|backends=daoqi-native-v1,golden-python",
    )
    identity = profile.load_identity(checkpoint)
    model = profile.load_parent_model(identity, torch.device("cpu"))
    assert model.architecture_id == KATAGO_NBT_ARCHITECTURE_ID
    assert model.board == board

    # A white stone next to both horizontal edges has one liberty,
    # point 0 (across the wrap). Native legal-context generation must agree
    # with independent Python rules, including occupied points and PASS.
    target = size - 1
    stones = [0] * board.point_count
    stones[target] = 2
    for point in set(board.graph.neighbors(target)) - {0}:
        stones[point] = 1
    stones[1] = stones[size] = 1
    wrapped = research_state_from_stones(stones, topology=board.graph, komi=komi)
    legal = prepare_legal_actions(wrapped)
    assert 0 in legal.actions and target not in legal.actions
    assert PASS in legal.actions
    assert not apply_action(wrapped, 0).after.stones[target]

    # A legal root immediately following one PASS tests terminal handling
    # using the same model/CPU inference broker but a different game state.
    once_passed = apply_action(initial_state(topology=board.graph, komi=komi), PASS).after
    roots = [wrapped, once_passed]
    sessions = [gns.NativeSession(root, SearchSettings(simulations=2),
                                 adapter=golden2.Golden2SearchAdapter()) for root in roots]
    batches = 0
    while any(session.pending for session in sessions):
        active = [session for session in sessions if session.pending]
        observations = []
        for session in active:
            req = session.pending
            assert req.legal_context == prepare_legal_actions(req.state)
            observations.append(build_five_channel_observation(
                req.state, board, legal_context=req.legal_context,
            ))
        policy, wdl = checked_batch(profile, model, torch.stack(observations))
        assert policy.shape == (len(active), board.action_count)
        assert wdl.shape == (len(active), 3)
        for session, pol, val in zip(active, policy, wdl):
            session.resume(Evaluation(tuple(pol.tolist()), tuple(val.tolist())))
        batches += 1

    assert batches >= 1
    for session, root in zip(sessions, roots):
        result = session.result
        assert result.action == PASS
        assert sum(result.root_visits) == 2
        assert sum(result.pi) == pytest.approx(1.)
        legal = prepare_legal_actions(root)
        assert all(v == 0 for v, ok in zip(result.root_visits, legal.action_mask) if not ok)
        assert result.root_visits[-1] == 2
    assert sessions[1].result.evaluator_calls == 1
    terminal = apply_action(once_passed, PASS).after
    expected = -golden2.Golden2SearchAdapter().terminal_utility(terminal)
    assert sessions[1].result.root_q[-1] == pytest.approx(expected)


@pytest.mark.parametrize("size,komi", [(9, 1.5), (16, 5.5)])
def test_native_selfplay_adapter_shared_codec_and_pause(size, komi, checkpoint):
    board = BoardSpec(size, size, komi)
    profile = get_profile(f"torus{size}|komi={komi}|5ch|referee=golden-2")
    model = profile.load_parent_model(profile.load_identity(checkpoint), torch.device("cpu"))
    adapter = AdaptationSelfPlayAdapter(
        model, run_id="katago-nbt-native-test", checkpoint=checkpoint, seed=13,
        device="cpu", simulations=2, tree_reuse=True, search_backend=gns.BACKEND,
        referee=golden2.referee_contract(komi),
    )
    transport = adapter.shared_memory
    transport.validate()
    game = adapter.worker_game_factory(adapter.worker_context, "g1", None)

    def one_move(game):
        step = game.advance()
        while isinstance(step, InferenceNeed):
            obs = torch.empty((1, *transport.observation_shape))
            transport.write_input(step.payload, obs[0])
            inferred = adapter.infer_shared_batch(obs)
            assert inferred.policy.shape == (1, board.action_count)
            assert inferred.wdl.shape == (1, board.wdl_classes)
            game.resume(transport.decode_output(inferred.policy[0], inferred.wdl[0]))
            step = game.advance(pause_at_move=True)
        assert isinstance(step, GameSuspended), game.error

    one_move(game)
    assert len(game.trace) == len(game.positions) == 1
    assert game.trace[0] == PASS
    assert sum(game.positions[0].pi) == pytest.approx(1.)
    assert sum(game.positions[0].root_visits) == 2
    assert game.positions[0].root_visits[-1] == 2
    restored = _GameUnpickler.load_snapshot(io.BytesIO(pickle.dumps(game)))
    assert restored.trace == game.trace and restored.positions == game.positions
    assert restored.state == game.state
