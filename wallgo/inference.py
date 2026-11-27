"""작업 프로세스의 평가 요청을 모아 GPU에서 한 번에 계산하는 추론 서버."""

from __future__ import annotations

import queue

import numpy as np
import torch

from .engine import RED, State
from .features import encode
from .mcts import Evaluation, terminal_evaluation
from .net import SCORE_SCALE


class RemoteEvaluator:
    """요청 큐로 입력 평면을 보내고 응답 큐로 결과를 받는 평가 함수."""

    def __init__(self, worker_id: int, request_queue, response_queue):
        self.worker_id = worker_id
        self.request_queue = request_queue
        self.response_queue = response_queue

    def evaluate(self, states: list[State]) -> list[Evaluation]:
        live = [s for s in states if not s.is_terminal()]
        results = {}
        if live:
            planes = np.stack([encode(s) for s in live]).astype(np.float16)
            legal = [np.asarray(s.legal_actions(), dtype=np.int64) for s in live]
            self.request_queue.put((self.worker_id, planes, legal))
            priors, values, scores, owns = self.response_queue.get()
            for i, s in enumerate(live):
                sign = 1.0 if s.to_move == RED else -1.0
                results[id(s)] = Evaluation(priors[i], sign * float(values[i]), sign * float(scores[i]), sign * owns[i].astype(np.float32))
        return [results[id(s)] if id(s) in results else terminal_evaluation(s) for s in states]


class InferenceServer:
    """메인 프로세스에서 돌며 요청을 묶어 신경망을 실행한다."""

    def __init__(self, model, device: str, request_queue, response_queues, max_batch: int = 4096):
        self.model = model
        self.device = device
        self.request_queue = request_queue
        self.response_queues = response_queues
        self.max_batch = max_batch
        self.evaluated = 0

    def _drain(self):
        try:
            first = self.request_queue.get(timeout=0.02)
        except queue.Empty:
            return []
        requests = [first]
        total = len(first[1])
        while total < self.max_batch:
            try:
                req = self.request_queue.get_nowait()
            except queue.Empty:
                break
            requests.append(req)
            total += len(req[1])
        return requests

    @torch.inference_mode()
    def step(self) -> int:
        """쌓인 요청을 한 번 처리하고 처리한 국면 수를 돌려준다."""
        requests = self._drain()
        if not requests:
            return 0
        x = torch.from_numpy(np.concatenate([r[1] for r in requests])).to(self.device).float()
        logits, wdl, score, own = self.model(x)
        logits = logits.cpu().numpy()
        probs = torch.softmax(wdl, dim=1).cpu().numpy()
        values = probs[:, 0] - probs[:, 2]
        scores = score.cpu().numpy() * SCORE_SCALE
        owns = own.cpu().numpy().astype(np.float16)
        offset = 0
        for worker_id, planes, legal in requests:
            priors = []
            for j, actions in enumerate(legal):
                lg = logits[offset + j, actions]
                p = np.exp(lg - lg.max())
                priors.append((p / p.sum()).astype(np.float32))
            n = len(legal)
            self.response_queues[worker_id].put((priors, values[offset:offset + n], scores[offset:offset + n], owns[offset:offset + n]))
            offset += n
        self.evaluated += offset
        return offset
