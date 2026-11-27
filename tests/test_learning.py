import random

import numpy as np
import torch

from wallgo.engine import EMPTY, FOUR_STONE, NUM_ACTIONS, State
from wallgo.features import encode, transform_actions, transform_planes
from wallgo.net import WallGoNet
from wallgo.selfplay import SelfPlayEngine, evaluate_vs_greedy, evaluate_vs_model


def random_states(count, seed=0):
    rng = random.Random(seed)
    out = []
    for i in range(count):
        state = State.initial(EMPTY if i % 2 else FOUR_STONE)
        for _ in range(rng.randrange(0, 30)):
            if state.is_terminal():
                break
            state = state.play(rng.choice(state.legal_actions()))
        out.append(state)
    return out


def test_feature_symmetry_matches_state_symmetry():
    for state in random_states(30):
        planes = encode(state)
        for sym in range(8):
            assert np.array_equal(transform_planes(planes, sym), encode(state.transform(sym)))


def test_policy_layout_matches_action_ids():
    torch.manual_seed(0)
    model = WallGoNet(16, 1).eval()
    state = random_states(1, seed=3)[0]
    x = torch.from_numpy(encode(state)[None])
    logits, _, _, _ = model(x)
    assert logits.shape == (1, NUM_ACTIONS)
    for sym in (1, 4):
        moved = state.transform(sym)
        assert sorted(transform_actions(np.array(state.legal_actions()), sym).tolist()) == sorted(moved.legal_actions())


def test_selfplay_produces_consistent_samples():
    torch.manual_seed(0)
    model = WallGoNet(16, 1).eval()
    engine = SelfPlayEngine("cpu", games=6, sims=12, seed=1, dtype=torch.float32)
    samples, records = engine.play(model, 3)
    assert len(records) >= 3
    assert len(samples) == sum(len(r.actions) for r in records)
    for s in samples:
        assert abs(float(s.policy.astype(np.float32).sum()) - 1.0) < 1e-2
        assert s.value_class in (0, 1, 2)
        assert s.ownership.shape == (49,)
    for r in records:
        final = State.initial(r.mode)
        for a in r.actions:
            final = final.play(a)
        assert final.is_terminal() and final.winner() == r.winner and final.scores() == r.scores
    start = 0
    for r in records:
        state = State.initial(r.mode)
        for a, s in zip(r.actions, samples[start:start + len(r.actions)]):
            assert np.array_equal(s.planes.astype(np.float32), encode(state))
            sign = 1.0 if s.player == 0 else -1.0
            assert s.score == sign * (r.scores[0] - r.scores[1])
            state = state.play(a)
        start += len(r.actions)


def test_eval_vs_greedy_counts_every_game():
    torch.manual_seed(0)
    res = evaluate_vs_greedy(WallGoNet(16, 1).eval(), "cpu", games=4, sims=8, seed=2)
    assert res.games == 4


def test_eval_vs_model_routes_each_side_to_its_network():
    torch.manual_seed(0)
    a, b = WallGoNet(16, 1).eval(), WallGoNet(16, 1).eval()
    res = evaluate_vs_model(a, b, "cpu", games=4, sims=8, seed=2, dtype=torch.float32)
    assert res.games == 4
    import wallgo_core
    runner = wallgo_core.Runner(games=1, sims=4, seed=0, eval_games=1, opening_random=2, versus_net=True)
    seen = set()
    while True:
        planes = runner.collect()
        if len(planes) == 0:
            break
        sides = runner.sides()
        assert len(sides) == len(planes) and len(set(sides.tolist())) == 1
        seen.update(sides.tolist())
        n = len(planes)
        runner.feed(np.zeros((n, NUM_ACTIONS), np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32))
    assert seen == {0, 1}


def test_fit_elo_orders_by_results():
    from league import fit_elo
    results = {("a", "b"): {"score": 0.25, "games": 100}, ("a", "c"): {"score": 0.1, "games": 100}, ("b", "c"): {"score": 0.3, "games": 100}}
    elo = fit_elo(["a", "b", "c"], results)
    assert elo["a"] == 0 and elo["a"] < elo["b"] < elo["c"]
