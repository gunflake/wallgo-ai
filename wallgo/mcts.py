"""평가 함수와 분리된 PUCT 몬테카를로 트리 탐색."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .engine import RED, State


@dataclass
class Evaluation:
    """국면 평가 결과. 값과 점수는 모두 빨강 기준이다."""

    priors: np.ndarray
    value: float
    score: float
    ownership: np.ndarray | None = None


def terminal_evaluation(state: State) -> Evaluation:
    """끝난 국면의 정확한 결과."""
    red_total, blue_total = state.scores()
    winner = state.winner()
    value = 0.0 if winner is None else (1.0 if winner == RED else -1.0)
    return Evaluation(np.zeros(0, dtype=np.float32), value, float(red_total - blue_total), np.array(state.ownership(), dtype=np.float32))


class Node:
    """탐색 트리의 노드. 자식 통계는 부모(이 노드) 쪽 배열에 둔다."""

    __slots__ = ("state", "player", "actions", "prior", "N", "W", "S", "children", "value", "score", "ownership", "expanded", "pending", "terminal")

    def __init__(self, state: State):
        self.state = state
        self.player = state.to_move
        self.terminal = state.is_terminal()
        self.actions = None
        self.prior = None
        self.N = None
        self.W = None
        self.S = None
        self.children = {}
        self.value = 0.0
        self.score = 0.0
        self.ownership = None
        self.expanded = False
        self.pending = False

    def expand(self, ev: Evaluation) -> None:
        """평가 결과로 자식 자리를 만든다."""
        self.value, self.score, self.ownership = ev.value, ev.score, ev.ownership
        if self.terminal:
            self.expanded = True
            return
        self.actions = np.array(self.state.legal_actions(), dtype=np.int64)
        self.prior = ev.priors.astype(np.float64)
        size = len(self.actions)
        self.N = np.zeros(size, dtype=np.float64)
        self.W = np.zeros(size, dtype=np.float64)
        self.S = np.zeros(size, dtype=np.float64)
        self.expanded = True

    def sign(self) -> float:
        return 1.0 if self.player == RED else -1.0

    def select(self, c_puct: float, fpu_reduction: float) -> int:
        """PUCT 값이 가장 큰 자식 번호."""
        total = self.N.sum()
        visited = self.N > 0
        fpu = self.sign() * self.value - fpu_reduction
        q = np.where(visited, self.W / np.maximum(self.N, 1.0), fpu)
        u = c_puct * self.prior * math.sqrt(total + 1.0) / (1.0 + self.N)
        return int(np.argmax(q + u))

    def child(self, idx: int) -> Node:
        node = self.children.get(idx)
        if node is None:
            node = Node(self.state.play(int(self.actions[idx])))
            self.children[idx] = node
        return node


@dataclass
class MoveStat:
    """뿌리 국면에서 후보 수 하나의 분석 결과."""

    action: int
    visits: int
    prior: float
    q: float
    score: float
    pv: list[int] = field(default_factory=list)


class MCTS:
    """한 국면에 대한 탐색 트리."""

    def __init__(self, state: State, evaluator, c_puct: float = 1.5, fpu_reduction: float = 0.2):
        self.root = Node(state)
        self.evaluator = evaluator
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction

    def select_leaf(self):
        """가상 손실을 주며 잎 노드까지 내려간다. 다른 경로가 평가 중인 잎을 만나면 None."""
        path = []
        node = self.root
        while node.expanded and not node.terminal:
            idx = node.select(self.c_puct, self.fpu_reduction)
            node.N[idx] += 1
            node.W[idx] -= 1
            path.append((node, idx))
            node = node.child(idx)
        if node.pending:
            self.revert(path)
            return None
        return path, node

    def revert(self, path) -> None:
        """가상 손실을 되돌린다."""
        for node, idx in path:
            node.N[idx] -= 1
            node.W[idx] += 1

    def backup(self, path, value: float, score: float) -> None:
        """빨강 기준 값을 경로에 반영한다."""
        for node, idx in path:
            node.W[idx] += 1 + node.sign() * value
            node.S[idx] += score

    def finish_leaf(self, path, leaf: Node, ev: Evaluation | None) -> None:
        """평가된 잎을 펼치고 값을 역전파한다."""
        leaf.pending = False
        if not leaf.expanded:
            leaf.expand(ev if not leaf.terminal else terminal_evaluation(leaf.state))
        self.backup(path, leaf.value, leaf.score)

    def gather(self, max_leaves: int):
        """평가가 필요한 잎을 최대 max_leaves개 모은다. 끝난 국면은 바로 반영한다."""
        pending = []
        for _ in range(max_leaves):
            picked = self.select_leaf()
            if picked is None:
                break
            path, leaf = picked
            if leaf.terminal:
                self.finish_leaf(path, leaf, None)
                continue
            leaf.pending = True
            pending.append((path, leaf))
        return pending

    def ensure_root(self) -> None:
        if not self.root.expanded:
            self.root.expand(self.evaluator.evaluate([self.root.state])[0] if not self.root.terminal else terminal_evaluation(self.root.state))

    def add_noise(self, rng: np.random.Generator, epsilon: float = 0.25) -> None:
        """뿌리 사전확률에 Dirichlet 잡음을 섞는다."""
        self.ensure_root()
        root = self.root
        if root.terminal or len(root.actions) == 0:
            return
        alpha = min(1.0, 10.0 / len(root.actions))
        noise = rng.dirichlet([alpha] * len(root.actions))
        root.prior = (1 - epsilon) * root.prior + epsilon * noise

    def run(self, simulations: int, batch_size: int = 16) -> None:
        """뿌리 방문 수가 simulations만큼 늘 때까지 탐색한다."""
        self.ensure_root()
        if self.root.terminal:
            return
        target = self.root.N.sum() + simulations
        while self.root.N.sum() < target:
            want = int(min(batch_size, target - self.root.N.sum()))
            pending = self.gather(want)
            if not pending:
                continue
            evals = self.evaluator.evaluate([leaf.state for _, leaf in pending])
            for (path, leaf), ev in zip(pending, evals):
                self.finish_leaf(path, leaf, ev)

    def visit_policy(self) -> tuple[np.ndarray, np.ndarray]:
        """(수 번호 배열, 방문 비율 배열)."""
        root = self.root
        return root.actions, root.N / max(root.N.sum(), 1.0)

    def principal_variation(self, idx: int, depth: int = 8) -> list[int]:
        node = self.root
        pv = []
        while node.expanded and not node.terminal and len(pv) < depth:
            pv.append(int(node.actions[idx]))
            node = node.children.get(idx)
            if node is None or not node.expanded or node.terminal or node.N.sum() == 0:
                break
            idx = int(np.argmax(node.N))
        return pv

    def stats(self, top: int | None = None) -> list[MoveStat]:
        """방문 수 순으로 정렬한 후보 수 목록. q와 score는 뿌리에서 둘 차례인 사람 기준이다."""
        root = self.root
        if root.terminal:
            return []
        order = np.argsort(-root.N, kind="stable")
        sign = root.sign()
        out = []
        for idx in order[:top] if top else order:
            n = root.N[idx]
            if n <= 0:
                break
            out.append(MoveStat(int(root.actions[idx]), int(n), float(root.prior[idx]), float(root.W[idx] / n), float(sign * root.S[idx] / n), self.principal_variation(int(idx))))
        return out

    def root_value(self) -> tuple[float, float]:
        """뿌리 국면의 (빨강 기준 값, 빨강 기준 점수 차) 탐색 평균."""
        root = self.root
        if root.terminal:
            return root.value, root.score
        n = root.N.sum()
        if n == 0:
            return root.value, root.score
        sign = root.sign()
        return float(sign * root.W.sum() / n), float(root.S.sum() / n)

    def advance(self, action: int) -> None:
        """수를 두고 그 자식을 새 뿌리로 삼는다."""
        root = self.root
        if root.expanded and not root.terminal:
            where = np.nonzero(root.actions == action)[0]
            if len(where) and int(where[0]) in root.children:
                self.root = root.children[int(where[0])]
                return
        self.root = Node(root.state.play(action))
