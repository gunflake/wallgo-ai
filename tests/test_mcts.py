import numpy as np

from wallgo.engine import BLUE, FOUR_STONE, RED, State, parse_action
from wallgo.mcts import MCTS, Evaluation
from wallgo.players import GreedyPlayer, RandomPlayer, heuristic_player, match


class ConstantEvaluator:
    def __init__(self, value):
        self.value = value

    def evaluate(self, states):
        return [Evaluation(np.full(len(s.legal_actions()), 1.0 / len(s.legal_actions()), dtype=np.float32), self.value, 3.0) for s in states]


def started():
    state = State.initial(FOUR_STONE)
    for cell in ["D4", "A7", "G1", "D1"]:
        state = state.play(parse_action(cell))
    return state


def test_visit_count_matches_simulations():
    tree = MCTS(started(), ConstantEvaluator(0.0))
    tree.run(64, batch_size=8)
    assert tree.root.N.sum() == 64
    assert all(s.action in tree.root.state.legal_actions() for s in tree.stats())


def test_values_are_seen_from_player_to_move_even_in_setup():
    setup_blue = State.initial(FOUR_STONE).play(parse_action("D4"))
    assert setup_blue.to_move == BLUE
    tree = MCTS(setup_blue, ConstantEvaluator(1.0))
    tree.run(40)
    assert all(s.q < 0 for s in tree.stats())
    assert tree.root_value()[0] > 0.9

    red_root = started()
    assert red_root.to_move == RED
    tree = MCTS(red_root, ConstantEvaluator(1.0))
    tree.run(40)
    assert all(s.q > 0 for s in tree.stats())
    assert all(s.score > 0 for s in tree.stats())


def test_virtual_loss_is_fully_reverted():
    tree = MCTS(started(), ConstantEvaluator(0.5))
    tree.run(100, batch_size=16)
    root = tree.root
    q = root.W / np.maximum(root.N, 1)
    assert np.allclose(q[root.N > 0], 0.5)


def test_advance_reuses_subtree():
    tree = MCTS(started(), ConstantEvaluator(0.0))
    tree.run(50)
    best = tree.stats()[0]
    tree.advance(best.action)
    assert tree.root.expanded and tree.root.N.sum() == best.visits - 1


def test_greedy_beats_random():
    assert match(GreedyPlayer(1), RandomPlayer(2), 6).score >= 0.9


def test_heuristic_mcts_beats_random():
    assert match(heuristic_player(60, "uniform"), RandomPlayer(2), 4).score >= 0.75
