"""Rust 엔진(wallgo_core)이 Python 기준 엔진과 같은 결과를 내는지 무작위 대국으로 확인한다."""

import numpy as np
import pytest

wallgo_core = pytest.importorskip("wallgo_core")

from wallgo.engine import EMPTY, FOUR_STONE, NUM_ACTIONS, State
from wallgo.features import encode
from wallgo.heuristic import estimate


def random_game(mode: str, rng: np.random.Generator) -> list[int]:
    state = State.initial(mode)
    actions = []
    while not state.is_terminal():
        legal = state.legal_actions()
        action = int(legal[rng.integers(len(legal))])
        actions.append(action)
        state = state.play(action)
    return actions


@pytest.mark.parametrize("mode", [FOUR_STONE, EMPTY])
def test_every_position_matches(mode):
    rng = np.random.default_rng(7)
    four = mode == FOUR_STONE
    checked = 0
    for _ in range(40):
        actions = random_game(mode, rng)
        state = State.initial(mode)
        for ply in range(len(actions) + 1):
            info = wallgo_core.state_info(four, actions[:ply])
            assert info["legal"] == state.legal_actions()
            assert info["terminal"] == state.is_terminal()
            assert info["totals"] == state.scores()
            assert info["winner"] == (-1 if state.winner() is None else state.winner())
            assert info["ownership"] == [float(o) for o in state.ownership()]
            assert info["to_move"] == state.to_move
            assert info["estimate"] == pytest.approx(estimate(state)[0])
            np.testing.assert_array_equal(wallgo_core.encode_state(four, actions[:ply]), encode(state))
            checked += 1
            if ply < len(actions):
                state = state.play(actions[ply])
    assert checked > 1000


def test_illegal_move_rejected():
    with pytest.raises(ValueError):
        wallgo_core.state_info(True, [0])


def test_runner_selfplay_produces_consistent_games():
    runner = wallgo_core.Runner(games=6, sims=16, leaves=4, seed=3)
    rng = np.random.default_rng(0)
    finished = []
    while len(finished) < 6:
        planes = runner.collect()
        n = len(planes)
        runner.feed(rng.standard_normal((n, NUM_ACTIONS)).astype(np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32))
        finished.extend(runner.take_finished())
    for game in finished[:6]:
        mode = FOUR_STONE if game["four_stone"] else EMPTY
        state = State.initial(mode)
        for i, action in enumerate(game["actions"]):
            np.testing.assert_array_equal(game["planes"][i], encode(state))
            assert game["players"][i] == state.to_move
            a, b = game["offsets"][i], game["offsets"][i + 1]
            assert set(game["policy_actions"][a:b].tolist()) <= set(state.legal_actions())
            assert game["policy_probs"][a:b].sum() == pytest.approx(1.0, abs=1e-5)
            state = state.play(action)
        assert state.is_terminal()
        assert game["totals"] == state.scores()
        assert game["winner"] == (-1 if state.winner() is None else state.winner())


def test_runner_eval_mode_stops_after_requested_games():
    runner = wallgo_core.Runner(games=4, sims=8, leaves=4, seed=1, eval_games=4, opening_random=2)
    finished = []
    while True:
        planes = runner.collect()
        finished.extend(runner.take_finished())
        if len(planes) == 0:
            break
        n = len(planes)
        runner.feed(np.zeros((n, NUM_ACTIONS), np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32))
    assert len(finished) == 4
    assert sorted(g["net_color"] for g in finished) == [0, 0, 1, 1]
    assert all(len(g["players"]) == 0 for g in finished)
