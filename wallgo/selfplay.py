"""여러 판을 동시에 두며 잎 노드를 모아 신경망에 한 번에 넣는 자가 대국."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .engine import EMPTY, FOUR_STONE, RED, State
from .features import encode
from .mcts import MCTS


@dataclass
class Sample:
    """학습 표본 하나. 목표는 둘 차례인 사람 기준이다."""

    planes: np.ndarray
    actions: np.ndarray
    policy: np.ndarray
    player: int
    value_class: int = 1
    score: float = 0.0
    ownership: np.ndarray | None = None


@dataclass
class SelfPlayConfig:
    simulations: int = 100
    leaves_per_tree: int = 4
    concurrent_games: int = 32
    temperature_plies: int = 10
    empty_mode_ratio: float = 0.3
    c_puct: float = 1.5


@dataclass
class _Game:
    tree: MCTS
    mode: str
    target: float = 0.0
    samples: list = field(default_factory=list)
    actions: list = field(default_factory=list)


def _finish_game(game: _Game, final: State) -> None:
    red_total, blue_total = final.scores()
    winner = final.winner()
    own_red = np.array(final.ownership(), dtype=np.float32)
    for s in game.samples:
        sign = 1.0 if s.player == RED else -1.0
        s.value_class = 1 if winner is None else (0 if winner == s.player else 2)
        s.score = sign * (red_total - blue_total)
        s.ownership = sign * own_red


def play_games(evaluator, num_games: int, cfg: SelfPlayConfig, seed: int = 0):
    """num_games판을 자가 대국해서 (표본 목록, [(모드, 기보, 승자, 점수)] 목록)을 돌려준다."""
    rng = np.random.default_rng(seed)
    started = 0
    active: list[_Game] = []
    samples, records = [], []

    def new_game():
        mode = EMPTY if rng.random() < cfg.empty_mode_ratio else FOUR_STONE
        tree = MCTS(State.initial(mode), evaluator, c_puct=cfg.c_puct)
        return _Game(tree, mode)

    def begin_search(game: _Game):
        game.tree.add_noise(rng)
        game.target = game.tree.root.N.sum() + cfg.simulations

    while started < num_games or active:
        while len(active) < cfg.concurrent_games and started < num_games:
            game = new_game()
            started += 1
            active.append(game)
        fresh = [g for g in active if not g.tree.root.expanded]
        if fresh:
            for g, ev in zip(fresh, evaluator.evaluate([g.tree.root.state for g in fresh])):
                g.tree.root.expand(ev)
                begin_search(g)

        pending = []
        for g in active:
            budget = int(min(cfg.leaves_per_tree, g.target - g.tree.root.N.sum()))
            if budget > 0:
                pending.extend((g, path, leaf) for path, leaf in g.tree.gather(budget))
        if pending:
            evals = evaluator.evaluate([leaf.state for _, _, leaf in pending])
            for (g, path, leaf), ev in zip(pending, evals):
                g.tree.finish_leaf(path, leaf, ev)

        still = []
        for g in active:
            if g.tree.root.N.sum() < g.target:
                still.append(g)
                continue
            if _play_move(g, cfg, rng):
                begin_search(g)
                still.append(g)
                continue
            _finish_game(g, g.tree.root.state)
            samples.extend(g.samples)
            final = g.tree.root.state
            records.append((g.mode, g.actions, final.winner(), final.scores()))
        active = still
    return samples, records


def _play_move(game: _Game, cfg: SelfPlayConfig, rng: np.random.Generator) -> bool:
    """탐색이 끝난 판에서 한 수를 두고, 판이 계속되면 True."""
    tree = game.tree
    root = tree.root
    actions, policy = tree.visit_policy()
    game.samples.append(Sample(encode(root.state).astype(np.float16), actions.astype(np.int16), policy.astype(np.float16), root.player))
    if len(game.actions) < cfg.temperature_plies:
        idx = int(rng.choice(len(actions), p=policy))
    else:
        best = np.flatnonzero(root.N == root.N.max())
        idx = int(best[rng.integers(len(best))])
    action = int(actions[idx])
    game.actions.append(action)
    tree.advance(action)
    if tree.root.terminal:
        return False
    if not tree.root.expanded:
        tree.ensure_root()
    return True
