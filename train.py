"""AlphaZero 방식 학습 루프: 자가 대국 → 학습 → 체크포인트 → 평가를 반복한다."""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from wallgo.engine import NUM_ACTIONS, format_record, spatial_transform
from wallgo.features import transform_actions, transform_planes
from wallgo.net import SCORE_SCALE, WallGoNet, load_model, save_checkpoint
from wallgo.selfplay import SelfPlayEngine, evaluate_vs_model


def make_batch(buffer, batch_size: int, rng: random.Random):
    """재생 버퍼에서 대칭 변환을 무작위로 적용한 학습 배치를 만든다."""
    picked = rng.sample(range(len(buffer)), batch_size)
    planes = np.empty((batch_size,) + buffer[0].planes.shape, dtype=np.float32)
    policy = np.zeros((batch_size, NUM_ACTIONS), dtype=np.float32)
    value = np.empty(batch_size, dtype=np.int64)
    score = np.empty(batch_size, dtype=np.float32)
    own = np.empty((batch_size, 49), dtype=np.float32)
    for i, j in enumerate(picked):
        s = buffer[j]
        sym = rng.randrange(8)
        planes[i] = transform_planes(s.planes.astype(np.float32), sym)
        policy[i, transform_actions(s.actions.astype(np.int64), sym)] = s.policy.astype(np.float32)
        value[i] = s.value_class
        score[i] = s.score / SCORE_SCALE
        own[i] = spatial_transform(s.ownership.reshape(7, 7), sym).reshape(-1)
    policy /= policy.sum(axis=1, keepdims=True)
    return [torch.from_numpy(a) for a in (planes, policy, value, score, own)]


def train_steps(model, optimizer, buffer, steps: int, batch_size: int, device: str, rng: random.Random) -> dict:
    """steps번 경사 하강을 하고 평균 손실을 돌려준다."""
    model.train()
    totals = {"policy": 0.0, "value": 0.0, "score": 0.0, "own": 0.0}
    for _ in range(steps):
        planes, policy, value, score, own = (t.to(device) for t in make_batch(buffer, batch_size, rng))
        logits, wdl, score_pred, own_pred = model(planes)
        losses = {
            "policy": -(policy * F.log_softmax(logits, dim=1)).sum(dim=1).mean(),
            "value": F.cross_entropy(wdl, value),
            "score": F.smooth_l1_loss(score_pred, score),
            "own": F.mse_loss(own_pred, own),
        }
        loss = losses["policy"] + losses["value"] + 0.5 * losses["score"] + 0.5 * losses["own"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        for k, v in losses.items():
            totals[k] += float(v.detach())
    model.eval()
    return {k: v / max(steps, 1) for k, v in totals.items()}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="main")
    p.add_argument("--hours", type=float, default=4.0, help="이 시간이 지나면 현재 반복을 마치고 멈춘다")
    p.add_argument("--iterations", type=int, default=100000)
    p.add_argument("--games-per-iter", type=int, default=2000)
    p.add_argument("--sims", type=int, default=200)
    p.add_argument("--games", type=int, default=1024, help="동시에 두는 판 수")
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--blocks", type=int, default=6)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--steps", type=int, default=500, help="반복마다 경사 하강 횟수")
    p.add_argument("--buffer", type=int, default=500_000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--eval-gap", type=int, default=3, help="몇 반복 전 체크포인트와 대국할지")
    p.add_argument("--eval-games", type=int, default=100)
    p.add_argument("--save-every", type=int, default=1, help="몇 반복마다 model_XXXXX.pt를 따로 남길지")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--fp32-inference", action="store_true", help="자가대국 추론을 fp16 대신 fp32로 한다")
    return p.parse_args()


def load_or_create(args, latest: Path):
    if latest.exists():
        model, ckpt = load_model(latest, args.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        print(f"이어서 학습: {latest} (반복 {ckpt['iteration']})", flush=True)
        return model, optimizer, ckpt["iteration"]
    model = WallGoNet(args.channels, args.blocks).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    save_checkpoint(latest, model, {"iteration": 0})
    return model, optimizer, 0


def previous_checkpoint(run_dir: Path, max_iteration: int) -> Path | None:
    """max_iteration 이하에서 가장 최근에 따로 저장한 체크포인트."""
    found = [p for p in run_dir.glob("model_*.pt") if int(p.stem.split("_")[1]) <= max_iteration]
    return max(found, key=lambda p: int(p.stem.split("_")[1]), default=None)


def write_log(run_dir: Path, log: dict) -> None:
    with open(run_dir / "log.jsonl", "a") as f:
        f.write(json.dumps(log, ensure_ascii=False) + "\n")
    losses = log["losses"]
    ev = log.get("eval")
    ev_text = f" | 반복 {ev['rival']} 상대 {ev['wins']}승 {ev['draws']}무 {ev['losses']}패 승점 {ev['score']:.0%} (Elo {ev['elo']:+.0f})" if ev else ""
    print(
        f"[{log['iteration']:4d}] 대국 {log['games']} 표본 {log['samples']} 버퍼 {log['buffer']} 평균 {log['avg_plies']:.1f}수 "
        f"빨강승 {log['red_win_share']:.0%} | 손실 p {losses['policy']:.3f} v {losses['value']:.3f} s {losses['score']:.3f} o {losses['own']:.3f} "
        f"| 자가대국 {log['time_selfplay']:.0f}s ({log['evals_per_sec']}/s) 학습 {log['time_train']:.0f}s{ev_text}",
        flush=True,
    )


def main():
    args = parse_args()
    run_dir = Path("runs") / args.run
    (run_dir / "games").mkdir(parents=True, exist_ok=True)
    latest = run_dir / "latest.pt"
    rng = random.Random(1234)
    model, optimizer, iteration = load_or_create(args, latest)
    selfplay_kwargs = {"leaves": 4, "temperature_plies": 10, "empty_ratio": 0.3, "c_puct": 1.5, "fpu_reduction": 0.2, "noise": 0.25}
    (run_dir / "config.json").write_text(json.dumps({"args": vars(args), "selfplay": selfplay_kwargs}, ensure_ascii=False, indent=2))
    buffer = deque(maxlen=args.buffer)
    deadline = time.time() + args.hours * 3600
    dtype = torch.float32 if args.fp32_inference or args.device == "cpu" else torch.float16
    engine = SelfPlayEngine(args.device, args.games, args.sims, seed=iteration, dtype=dtype, **selfplay_kwargs)
    while iteration < args.iterations and time.time() < deadline:
        iteration += 1
        t0 = time.time()
        evaluated = engine.evaluated
        infer_model = copy.deepcopy(model).eval().to(dtype)
        new_samples, records = engine.play(infer_model, args.games_per_iter)
        buffer.extend(new_samples)
        t_play = time.time() - t0

        steps = args.steps
        losses = train_steps(model, optimizer, buffer, steps, min(args.batch, len(buffer)), args.device, rng)
        t_train = time.time() - t0 - t_play

        save_checkpoint(latest, model, {"iteration": iteration, "optimizer": optimizer.state_dict()})
        if iteration % args.save_every == 0:
            save_checkpoint(run_dir / f"model_{iteration:05d}.pt", model, {"iteration": iteration})
        with open(run_dir / "games" / f"iter_{iteration:05d}.txt", "w") as f:
            for r in records[:4]:
                f.write(format_record(r.mode, r.actions) + "\n\n")

        log = {
            "iteration": iteration,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "games": len(records),
            "samples": len(new_samples),
            "buffer": len(buffer),
            "avg_plies": float(np.mean([len(r.actions) for r in records])),
            "steps": steps,
            "losses": losses,
            "time_selfplay": round(t_play, 1),
            "evals_per_sec": round((engine.evaluated - evaluated) / t_play),
            "time_train": round(t_train, 1),
            "red_win_share": float(np.mean([r.winner == 0 for r in records])),
            "draw_share": float(np.mean([r.winner is None for r in records])),
        }
        rival_path = previous_checkpoint(run_dir, iteration - args.eval_gap)
        if iteration % args.eval_every == 0 and rival_path is not None:
            t1 = time.time()
            rival, rival_ckpt = load_model(rival_path, args.device)
            res = evaluate_vs_model(copy.deepcopy(model).eval().to(dtype), rival.to(dtype), args.device, args.eval_games, args.sims, seed=iteration, dtype=dtype)
            log["eval"] = {**res.as_dict(), "rival": rival_ckpt["iteration"], "time": round(time.time() - t1, 1)}
        write_log(run_dir, log)


if __name__ == "__main__":
    main()
