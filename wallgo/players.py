"""대국용 플레이어와 대국장."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .engine import BLUE, EMPTY, FOUR_STONE, RED, State
from .heuristic import HeuristicEvaluator, greedy_action
from .mcts import MCTS


class RandomPlayer:
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def choose(self, state: State) -> int:
        legal = state.legal_actions()
        return int(legal[self.rng.integers(len(legal))])


class GreedyPlayer:
    name = "greedy"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def choose(self, state: State) -> int:
        return greedy_action(state, self.rng)


class MCTSPlayer:
    """평가 함수를 받아 MCTS로 수를 고르는 플레이어."""

    def __init__(self, evaluator, simulations: int, name: str = "mcts", batch_size: int = 8, seed: int = 0):
        self.evaluator = evaluator
        self.simulations = simulations
        self.name = name
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)

    def choose(self, state: State) -> int:
        tree = MCTS(state, self.evaluator)
        tree.run(self.simulations, self.batch_size)
        actions, policy = tree.visit_policy()
        best = np.flatnonzero(policy == policy.max())
        return int(actions[best[self.rng.integers(len(best))]])


def heuristic_player(simulations: int = 200, prior_mode: str = "onestep", seed: int = 0) -> MCTSPlayer:
    """휴리스틱 평가 MCTS 기준 플레이어."""
    return MCTSPlayer(HeuristicEvaluator(prior_mode=prior_mode), simulations, name=f"heuristic-{prior_mode}-{simulations}", seed=seed)


def play_game(red, blue, mode: str = FOUR_STONE, opening_random: int = 0, rng: np.random.Generator | None = None) -> tuple[State, list[int]]:
    """두 플레이어로 한 판을 두고 (마지막 국면, 기보)를 돌려준다. opening_random만큼 처음 수는 무작위로 둔다."""
    state = State.initial(mode)
    actions = []
    players = {RED: red, BLUE: blue}
    while not state.is_terminal():
        if len(actions) < opening_random and rng is not None:
            legal = state.legal_actions()
            action = int(legal[rng.integers(len(legal))])
        else:
            action = players[state.to_move].choose(state)
        actions.append(action)
        state = state.play(action)
    return state, actions


@dataclass
class MatchResult:
    wins: int = 0
    draws: int = 0
    losses: int = 0
    margin: float = 0.0

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def score(self) -> float:
        return (self.wins + 0.5 * self.draws) / max(self.games, 1)

    def __str__(self) -> str:
        return f"{self.wins}승 {self.draws}무 {self.losses}패 (승점 {self.score:.1%}, 평균 점수 차 {self.margin / max(self.games, 1):+.1f})"


def match(a, b, games: int, opening_random: int = 2, seed: int = 0) -> MatchResult:
    """a와 b가 색과 모드를 번갈아 games판 둔 결과(a 기준)."""
    rng = np.random.default_rng(seed)
    result = MatchResult()
    for g in range(games):
        mode = FOUR_STONE if (g // 2) % 2 == 0 else EMPTY
        a_color = RED if g % 2 == 0 else BLUE
        red, blue = (a, b) if a_color == RED else (b, a)
        final, _ = play_game(red, blue, mode, opening_random, rng)
        winner = final.winner()
        red_total, blue_total = final.scores()
        diff = red_total - blue_total if a_color == RED else blue_total - red_total
        result.margin += diff
        if winner is None:
            result.draws += 1
        elif winner == a_color:
            result.wins += 1
        else:
            result.losses += 1
    return result
