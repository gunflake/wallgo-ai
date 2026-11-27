"""Rust 실행기(wallgo_core.Runner)로 자가대국과 평가 대국을 돌리고 신경망 평가를 이어 준다."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np
import torch
import wallgo_core

from .engine import EMPTY, FOUR_STONE, NUM_ACTIONS, RED
from .net import SCORE_SCALE


@dataclass
class Sample:
    """학습 표본 하나. 목표는 둘 차례인 사람 기준이다."""

    planes: np.ndarray
    actions: np.ndarray
    policy: np.ndarray
    player: int
    value_class: int
    score: float
    ownership: np.ndarray


@dataclass
class Record:
    mode: str
    actions: list[int]
    winner: int | None
    scores: tuple[int, int]


@torch.inference_mode()
def infer(model, planes: np.ndarray, device: str, dtype: torch.dtype = torch.float32):
    """입력 평면 묶음의 (정책 로짓, 둘 차례 기준 값, 둘 차례 기준 점수 차)."""
    x = torch.from_numpy(planes).to(device, dtype)
    logits, wdl, score, _ = model(x)
    probs = torch.softmax(wdl.float(), dim=1)
    values = probs[:, 0] - probs[:, 2]
    return logits.float().cpu().numpy(), values.cpu().numpy(), (score.float() * SCORE_SCALE).cpu().numpy()


def to_samples(games: list[dict]) -> tuple[list[Sample], list[Record]]:
    """실행기가 돌려준 끝난 판을 학습 표본과 기보로 바꾼다."""
    samples, records = [], []
    for g in games:
        winner = None if g["winner"] < 0 else g["winner"]
        red_total, blue_total = g["totals"]
        planes = g["planes"].astype(np.float16)
        offsets = g["offsets"]
        for k, player in enumerate(g["players"].tolist()):
            sign = 1.0 if player == RED else -1.0
            a, b = offsets[k], offsets[k + 1]
            samples.append(Sample(
                planes[k],
                g["policy_actions"][a:b].astype(np.int16),
                g["policy_probs"][a:b].astype(np.float16),
                player,
                1 if winner is None else (0 if winner == player else 2),
                sign * (red_total - blue_total),
                (sign * g["ownership"]).astype(np.float32),
            ))
        records.append(Record(FOUR_STONE if g["four_stone"] else EMPTY, g["actions"], winner, (red_total, blue_total)))
    return samples, records


def _feed_and_collect(runner, outputs):
    runner.feed(*outputs)
    return runner.collect()


class SelfPlayEngine:
    """실행기 두 개를 번갈아 돌려 GPU가 한쪽을 계산하는 동안 CPU가 다른 쪽을 진행한다. 판은 반복 사이에도 이어진다."""

    def __init__(self, device: str, games: int = 1024, sims: int = 100, seed: int = 0, dtype: torch.dtype = torch.float16, **runner_kwargs):
        self.device = device
        self.dtype = dtype
        self.runners = [wallgo_core.Runner(games=games // 2, sims=sims, seed=seed * 2 + i, **runner_kwargs) for i in range(2)]
        self.pool = ThreadPoolExecutor(1)
        self.planes = [r.collect() for r in self.runners]
        self.evaluated = 0

    def play(self, model, min_games: int) -> tuple[list[Sample], list[Record]]:
        """끝난 판이 min_games개 이상 모일 때까지 둔다."""
        games = []
        future = None
        i = 0
        while len(games) < min_games:
            outputs = infer(model, self.planes[i], self.device, self.dtype)
            self.evaluated += len(self.planes[i])
            if future is not None:
                self.planes[1 - i] = future.result()
                games.extend(self.runners[1 - i].take_finished())
            future = self.pool.submit(_feed_and_collect, self.runners[i], outputs)
            i = 1 - i
        self.planes[1 - i] = future.result()
        games.extend(self.runners[1 - i].take_finished())
        return to_samples(games)


@dataclass
class EvalResult:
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

    @property
    def elo(self) -> float:
        """승점으로 환산한 Elo 차이(전승·전패는 ±800으로 자른다)."""
        p = min(max(self.score, 0.01), 0.99)
        return -400.0 * math.log10(1.0 / p - 1.0)

    def as_dict(self) -> dict:
        return {**asdict(self), "games": self.games, "score": self.score, "elo": round(self.elo, 1)}


def _tally(finished: list[dict]) -> EvalResult:
    result = EvalResult()
    for g in finished:
        red_total, blue_total = g["totals"]
        net = g["net_color"]
        result.margin += red_total - blue_total if net == RED else blue_total - red_total
        if g["winner"] < 0:
            result.draws += 1
        elif g["winner"] == net:
            result.wins += 1
        else:
            result.losses += 1
    return result


def evaluate_vs_greedy(model, device: str, games: int, sims: int, seed: int = 0, dtype: torch.dtype = torch.float32) -> EvalResult:
    """신경망 MCTS가 greedy 기준 AI와 색과 모드를 번갈아 games판 둔 결과(신경망 기준)."""
    runner = wallgo_core.Runner(games=games, sims=sims, seed=seed, eval_games=games, opening_random=2)
    finished = []
    while True:
        planes = runner.collect()
        finished.extend(runner.take_finished())
        if len(planes) == 0:
            break
        runner.feed(*infer(model, planes, device, dtype))
    return _tally(finished)


def evaluate_vs_model(model, rival, device: str, games: int, sims: int, seed: int = 0, dtype: torch.dtype = torch.float16) -> EvalResult:
    """두 신경망이 같은 탐색 횟수로 색과 모드를 번갈아 games판 둔 결과(model 기준). 처음 두 수는 무작위로 둔다."""
    runner = wallgo_core.Runner(games=games, sims=sims, seed=seed, eval_games=games, opening_random=2, versus_net=True)
    finished = []
    while True:
        planes = runner.collect()
        finished.extend(runner.take_finished())
        if len(planes) == 0:
            break
        sides = runner.sides()
        logits = np.empty((len(planes), NUM_ACTIONS), dtype=np.float32)
        values = np.empty(len(planes), dtype=np.float32)
        scores = np.empty(len(planes), dtype=np.float32)
        for side, net in ((0, model), (1, rival)):
            idx = np.flatnonzero(sides == side)
            if len(idx):
                logits[idx], values[idx], scores[idx] = infer(net, planes[idx], device, dtype)
        runner.feed(logits, values, scores)
    return _tally(finished)
