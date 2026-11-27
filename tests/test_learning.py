import random

import numpy as np
import torch

from wallgo.engine import EMPTY, FOUR_STONE, NUM_ACTIONS, State
from wallgo.features import encode, transform_actions, transform_planes
from wallgo.net import NetEvaluator, WallGoNet
from wallgo.selfplay import SelfPlayConfig, play_games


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
    evaluator = NetEvaluator(WallGoNet(16, 1))
    cfg = SelfPlayConfig(simulations=12, concurrent_games=3, leaves_per_tree=4)
    samples, records = play_games(evaluator, 3, cfg, seed=1)
    assert len(records) == 3
    assert len(samples) == sum(len(r[1]) for r in records)
    for s in samples:
        assert abs(float(s.policy.astype(np.float32).sum()) - 1.0) < 1e-2
        assert s.value_class in (0, 1, 2)
        assert s.ownership.shape == (49,)
    for mode, actions, winner, scores in records:
        final = State.initial(mode)
        for a in actions:
            final = final.play(a)
        assert final.is_terminal() and final.winner() == winner and final.scores() == scores
