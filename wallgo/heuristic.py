"""신경망 없이 쓰는 기준 평가 함수와 간단한 상대."""

from __future__ import annotations

import math

import numpy as np

from .engine import BLUE, EDGE, NEIGHBOR, NUM_CELLS, RED, State
from .mcts import Evaluation, terminal_evaluation

INF = 1 << 20


def distances(state: State, player: int) -> list[int]:
    """player의 말에서 각 칸까지 벽을 피해 가는 최단 칸 수(상대 말은 지나갈 수 없음)."""
    dist = [INF] * NUM_CELLS
    frontier = list(state.stones[player])
    blockers = 0
    for c in state.stones[1 - player]:
        blockers |= 1 << c
    for c in frontier:
        dist[c] = 0
    walls = state.walls
    step = 0
    while frontier:
        step += 1
        nxt = []
        for cell in frontier:
            for d in range(4):
                e = EDGE[cell][d]
                if e < 0 or (walls >> e) & 1:
                    continue
                n = NEIGHBOR[cell][d]
                if dist[n] <= step or (blockers >> n) & 1:
                    continue
                dist[n] = step
                nxt.append(n)
        frontier = nxt
    return dist


def estimate(state: State) -> tuple[float, np.ndarray]:
    """확정 영역 + 섞인 영역의 보로노이 분할로 (빨강 기준 예상 점수 차, 칸별 소유 예측)."""
    regions = state.regions()
    red_dist = distances(state, RED)
    blue_dist = distances(state, BLUE)
    tempo = 0.5 if state.to_move == RED else -0.5
    own = np.zeros(NUM_CELLS, dtype=np.float32)
    for cell in range(NUM_CELLS):
        owner = regions.owners[regions.label[cell]]
        if owner == RED:
            own[cell] = 1.0
        elif owner == BLUE:
            own[cell] = -1.0
        elif owner == 2:
            gap = blue_dist[cell] - red_dist[cell] + tempo
            own[cell] = 0.0 if gap == 0 else math.copysign(1.0, gap) if abs(gap) >= 1 else gap
    return float(own.sum()), own


class HeuristicEvaluator:
    """보로노이 추정 점수로 값을 매기는 평가 함수. 사전확률은 균등 또는 한 수 앞 평가로 정한다."""

    def __init__(self, scale: float = 6.0, prior_mode: str = "uniform", prior_temperature: float = 2.0):
        self.scale = scale
        self.prior_mode = prior_mode
        self.prior_temperature = prior_temperature

    def value_of(self, state: State) -> tuple[float, float, np.ndarray]:
        if state.is_terminal():
            ev = terminal_evaluation(state)
            return ev.value, ev.score, ev.ownership
        score, own = estimate(state)
        return math.tanh(score / self.scale), score, own

    def evaluate(self, states: list[State]) -> list[Evaluation]:
        out = []
        for state in states:
            value, score, own = self.value_of(state)
            legal = state.legal_actions()
            if self.prior_mode == "onestep" and legal:
                sign = 1.0 if state.to_move == RED else -1.0
                child_scores = np.array([sign * self.value_of(state.play(a))[1] for a in legal], dtype=np.float64)
                logits = (child_scores - child_scores.max()) / self.prior_temperature
                priors = np.exp(logits)
                priors /= priors.sum()
            else:
                priors = np.full(len(legal), 1.0 / max(len(legal), 1))
            out.append(Evaluation(priors.astype(np.float32), value, score, own))
        return out


def greedy_action(state: State, rng: np.random.Generator | None = None) -> int:
    """한 수 앞 추정 점수가 가장 좋은 수(같으면 무작위)."""
    sign = 1.0 if state.to_move == RED else -1.0
    legal = state.legal_actions()
    best, best_score = [], -INF
    for a in legal:
        nxt = state.play(a)
        score = sign * (terminal_evaluation(nxt).score * 10 if nxt.is_terminal() else estimate(nxt)[0])
        if score > best_score + 1e-9:
            best, best_score = [a], score
        elif abs(score - best_score) <= 1e-9:
            best.append(a)
    if rng is None:
        return best[0]
    return int(best[rng.integers(len(best))])
