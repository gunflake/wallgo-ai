"""정책·가치·점수·영역 머리를 가진 작은 ResNet과 MCTS용 평가 함수."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .engine import MOVE_CHANNELS, RED, State
from .features import NUM_FEATURES, encode
from .mcts import Evaluation, terminal_evaluation

SCORE_SCALE = 20.0


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class WallGoNet(nn.Module):
    """입력 (B, 18, 7, 7) → 정책 로짓 (B, 2597), 승무패 로짓 (B, 3), 점수 (B,), 영역 (B, 49)."""

    def __init__(self, channels: int = 64, blocks: int = 6):
        super().__init__()
        self.config = {"channels": channels, "blocks": blocks}
        self.stem = nn.Sequential(nn.Conv2d(NUM_FEATURES, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU())
        self.trunk = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        self.policy = nn.Sequential(nn.Conv2d(channels, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(), nn.Conv2d(32, MOVE_CHANNELS + 1, 1))
        self.value_conv = nn.Sequential(nn.Conv2d(channels, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU())
        self.value_fc = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 4))
        self.ownership = nn.Conv2d(channels, 1, 1)

    def forward(self, x):
        h = self.trunk(self.stem(x))
        p = self.policy(h).flatten(2)
        move_logits = p[:, :MOVE_CHANNELS].transpose(1, 2).reshape(x.shape[0], -1)
        logits = torch.cat([move_logits, p[:, MOVE_CHANNELS]], dim=1)
        v = self.value_conv(h).flatten(2)
        pooled = torch.cat([v.mean(dim=2), v.amax(dim=2)], dim=1)
        head = self.value_fc(pooled)
        own = torch.tanh(self.ownership(h).flatten(1))
        return logits, head[:, :3], head[:, 3], own


def save_checkpoint(path: Path, model: WallGoNet, extra: dict | None = None) -> None:
    """모델 가중치와 구조 설정을 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"config": model.config, "state_dict": state_dict, **(extra or {})}, tmp)
    tmp.replace(path)


def load_model(path: Path | str, device: str = "cpu") -> tuple[WallGoNet, dict]:
    """체크포인트에서 모델을 읽는다."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = WallGoNet(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


class NetEvaluator:
    """MCTS가 쓰는 신경망 평가 함수. 출력은 빨강 기준으로 바꿔 돌려준다."""

    def __init__(self, model: WallGoNet, device: str = "cpu"):
        self.model = model.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def evaluate(self, states: list[State]) -> list[Evaluation]:
        live = [s for s in states if not s.is_terminal()]
        results = {}
        if live:
            x = torch.from_numpy(np.stack([encode(s) for s in live])).to(self.device)
            logits, wdl, score, own = self.model(x)
            logits = logits.float().cpu().numpy()
            probs = torch.softmax(wdl.float(), dim=1).cpu().numpy()
            score = score.float().cpu().numpy() * SCORE_SCALE
            own = own.float().cpu().numpy()
            for i, s in enumerate(live):
                legal = s.legal_actions()
                lg = logits[i, legal]
                pr = np.exp(lg - lg.max())
                pr /= pr.sum()
                sign = 1.0 if s.to_move == RED else -1.0
                value = float(probs[i, 0] - probs[i, 2])
                results[id(s)] = Evaluation(pr.astype(np.float32), sign * value, sign * float(score[i]), sign * own[i])
        return [results[id(s)] if id(s) in results else terminal_evaluation(s) for s in states]

    @torch.inference_mode()
    def raw(self, state: State) -> dict:
        """탐색 없이 신경망 출력만 본 결과(둘 차례 기준 승·무·패 확률 포함)."""
        x = torch.from_numpy(encode(state)[None]).to(self.device)
        _, wdl, score, own = self.model(x)
        probs = torch.softmax(wdl.float(), dim=1)[0].cpu().numpy()
        return {"win": float(probs[0]), "draw": float(probs[1]), "loss": float(probs[2]), "score": float(score[0]) * SCORE_SCALE, "ownership": own[0].cpu().numpy()}
