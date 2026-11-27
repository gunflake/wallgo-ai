"""국면 분석과 기보 전체 분석."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import torch

from .engine import BLUE, EDGE_CELLS, NUM_EDGES, RED, State, action_to_str, cell_name, replay
from .heuristic import HeuristicEvaluator
from .mcts import MCTS
from .net import NetEvaluator, load_model

MISTAKE = 0.08
BLUNDER = 0.20


def winrate(value: float) -> float:
    """[-1, 1] 값을 승률(무승부는 절반)로 바꾼다."""
    return (value + 1.0) / 2.0


def state_json(state: State) -> dict:
    """화면에 그릴 국면 정보."""
    regions = state.regions()
    owner_names = {RED: "red", BLUE: "blue", -1: "none", 2: "mixed"}
    walls = [[cell_name(a), cell_name(b)] for e, (a, b) in enumerate(EDGE_CELLS) if (state.walls >> e) & 1]
    terminal = state.is_terminal()
    winner = state.winner() if terminal else None
    red_total, blue_total = state.scores()
    return {
        "red": [cell_name(c) for c in state.stones[RED]],
        "blue": [cell_name(c) for c in state.stones[BLUE]],
        "walls": walls,
        "toMove": "red" if state.to_move == RED else "blue",
        "inSetup": state.in_setup,
        "terminal": terminal,
        "winner": None if winner is None else ("red" if winner == RED else "blue"),
        "scores": {"red": red_total, "blue": blue_total},
        "regionOwner": [owner_names[regions.owners[regions.label[c]]] for c in range(49)],
        "legal": [action_to_str(a) for a in state.legal_actions()],
        "wallCount": bin(state.walls).count("1"),
        "maxWalls": NUM_EDGES,
    }


class Analyzer:
    """체크포인트가 바뀌면 다시 읽어 최신 모델로 분석한다. 체크포인트가 없으면 휴리스틱을 쓴다."""

    def __init__(self, checkpoint: Path | None, device: str | None = None):
        self.checkpoint = checkpoint
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.lock = threading.Lock()
        self.evaluator = HeuristicEvaluator(prior_mode="uniform")
        self.loaded_mtime = None
        self.info = {"kind": "heuristic", "iteration": None, "checkpoint": None}
        self.refresh()

    def refresh(self) -> None:
        if self.checkpoint is None or not self.checkpoint.exists():
            return
        mtime = self.checkpoint.stat().st_mtime
        if mtime == self.loaded_mtime:
            return
        model, ckpt = load_model(self.checkpoint, self.device)
        self.evaluator = NetEvaluator(model, self.device)
        self.loaded_mtime = mtime
        self.info = {"kind": "network", "iteration": ckpt.get("iteration"), "checkpoint": str(self.checkpoint), **model.config}

    def _search(self, states: list[State], simulations: int) -> list[MCTS]:
        """여러 국면을 동시에 탐색하며 잎 노드를 모아 한 번에 평가한다."""
        trees = [MCTS(s, self.evaluator) for s in states]
        for t in trees:
            if t.root.terminal:
                t.ensure_root()
        live = [t for t in trees if not t.root.terminal]
        if live:
            for t, ev in zip(live, self.evaluator.evaluate([t.root.state for t in live])):
                t.root.expand(ev)
        per_round = 8 if len(live) < 4 else 4
        while True:
            pending = []
            for t in live:
                left = int(simulations - t.root.N.sum())
                if left > 0:
                    pending.extend((t, path, leaf) for path, leaf in t.gather(min(per_round, left)))
            unfinished = [t for t in live if t.root.N.sum() < simulations]
            if not pending and not unfinished:
                break
            if not pending:
                continue
            evals = self.evaluator.evaluate([leaf.state for _, _, leaf in pending])
            for (t, path, leaf), ev in zip(pending, evals):
                t.finish_leaf(path, leaf, ev)
        return trees

    def analyze_position(self, mode: str, actions: list[int], simulations: int = 400, top: int = 8) -> dict:
        """마지막 국면의 후보 수와 승률, 영역 예측."""
        with self.lock:
            self.refresh()
            state = replay(mode, actions)[-1]
            tree = self._search([state], simulations)[0]
        value, score = tree.root_value()
        sign = 1.0 if state.to_move == RED else -1.0
        own = tree.root.ownership
        candidates = []
        if not tree.root.terminal:
            for st in tree.stats(top):
                candidates.append({
                    "move": action_to_str(st.action),
                    "visits": st.visits,
                    "prior": st.prior,
                    "winrate": winrate(st.q),
                    "score": st.score,
                    "pv": [action_to_str(a) for a in st.pv],
                })
        return {
            "state": state_json(state),
            "engine": self.info,
            "simulations": simulations,
            "redWinrate": winrate(value),
            "redScore": score,
            "moverWinrate": winrate(sign * value),
            "candidates": candidates,
            "ownership": None if own is None else [float(x) for x in np.asarray(own, dtype=np.float32)],
        }

    def analyze_game(self, mode: str, actions: list[int], simulations: int = 200) -> dict:
        """기보의 모든 국면을 분석해 수마다 승률 변화와 실수를 표시한다."""
        with self.lock:
            self.refresh()
            states = replay(mode, actions)
            trees = self._search(states, simulations)
        points = []
        for i, (state, tree) in enumerate(zip(states, trees)):
            value, score = tree.root_value()
            best = tree.stats(1)
            points.append({
                "ply": i,
                "redWinrate": winrate(value),
                "redScore": score,
                "toMove": "red" if state.to_move == RED else "blue",
                "best": action_to_str(best[0].action) if best else None,
                "bestWinrate": winrate(best[0].q) if best else None,
            })
        moves = []
        for i, action in enumerate(actions):
            mover = states[i].to_move
            sign = 1.0 if mover == RED else -1.0
            before = points[i]["bestWinrate"] if points[i]["bestWinrate"] is not None else points[i]["redWinrate"]
            after_red = points[i + 1]["redWinrate"]
            after = after_red if mover == RED else 1.0 - after_red
            loss = max(0.0, before - after)
            label = "blunder" if loss >= BLUNDER else "mistake" if loss >= MISTAKE else None
            played = action_to_str(action)
            moves.append({
                "ply": i + 1,
                "move": played,
                "player": "red" if mover == RED else "blue",
                "winrateAfter": after,
                "loss": loss,
                "label": label,
                "best": points[i]["best"],
                "isBest": points[i]["best"] == played,
                "scoreAfter": sign * points[i + 1]["redScore"],
            })
        return {"engine": self.info, "simulations": simulations, "points": points, "moves": moves}
