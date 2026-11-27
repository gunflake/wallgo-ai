"""AlphaZero 방식 학습 루프: 자가 대국 → 학습 → 체크포인트 → 평가를 반복한다."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import queue
import random
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from wallgo.engine import NUM_ACTIONS, format_record, spatial_transform
from wallgo.features import transform_actions, transform_planes
from wallgo.inference import InferenceServer, RemoteEvaluator
from wallgo.net import SCORE_SCALE, WallGoNet, load_model, save_checkpoint
from wallgo.players import GreedyPlayer, MCTSPlayer, heuristic_player, match
from wallgo.selfplay import SelfPlayConfig, play_games


def worker_main(worker_id, task_queue, request_queue, response_queue, result_queue):
    """작업 프로세스: 탐색과 입력 특징 계산만 하고 신경망 계산은 추론 서버에 맡긴다."""
    torch.set_num_threads(1)
    evaluator = RemoteEvaluator(worker_id, request_queue, response_queue)
    while True:
        task = task_queue.get()
        if task is None:
            return
        if task[0] == "selfplay":
            _, num_games, cfg, seed = task
            samples, records = play_games(evaluator, num_games, cfg, seed)
            result_queue.put(("selfplay", samples, records))
            continue
        _, opponent, games, sims, seed = task
        net_player = MCTSPlayer(evaluator, sims, name="net", seed=seed)
        rival = GreedyPlayer(seed) if opponent == "greedy" else heuristic_player(100, "onestep", seed)
        result_queue.put(("eval", opponent, match(net_player, rival, games, opening_random=2, seed=seed)))


class WorkerPool:
    """작업 프로세스 묶음. 작업을 돌리는 동안 메인 프로세스가 추론 서버 노릇을 한다."""

    def __init__(self, num_workers: int):
        ctx = mp.get_context("spawn")
        self.task_queue = ctx.Queue()
        self.request_queue = ctx.Queue()
        self.result_queue = ctx.Queue()
        self.response_queues = [ctx.Queue() for _ in range(num_workers)]
        self.procs = [
            ctx.Process(target=worker_main, args=(w, self.task_queue, self.request_queue, self.response_queues[w], self.result_queue), daemon=True)
            for w in range(num_workers)
        ]
        for proc in self.procs:
            proc.start()

    def run(self, model, device: str, tasks: list) -> list:
        """작업을 나눠 주고, 모두 끝날 때까지 추론 요청을 처리한 뒤 결과 목록을 돌려준다."""
        server = InferenceServer(model.eval(), device, self.request_queue, self.response_queues)
        for task in tasks:
            self.task_queue.put(task)
        results = []
        while len(results) < len(tasks):
            server.step()
            try:
                while True:
                    results.append(self.result_queue.get_nowait())
            except queue.Empty:
                pass
        return results

    def close(self) -> None:
        for _ in self.procs:
            self.task_queue.put(None)
        for proc in self.procs:
            proc.join(timeout=10)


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


def evaluate_vs_greedy(pool: WorkerPool, model, args, iteration: int) -> dict:
    """신경망 MCTS와 greedy 기준 AI의 대국 결과."""
    per = max(2, args.eval_games // args.workers)
    tasks = [("eval", "greedy", per, args.sims, iteration * 7 + w) for w in range(args.workers)]
    total = {"wins": 0, "draws": 0, "losses": 0, "margin": 0.0}
    for _, _, res in pool.run(model, args.device, tasks):
        total["wins"] += res.wins
        total["draws"] += res.draws
        total["losses"] += res.losses
        total["margin"] += res.margin
    games = total["wins"] + total["draws"] + total["losses"]
    return {**total, "games": games, "score": (total["wins"] + 0.5 * total["draws"]) / games}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="main")
    p.add_argument("--hours", type=float, default=4.0, help="이 시간이 지나면 현재 반복을 마치고 멈춘다")
    p.add_argument("--iterations", type=int, default=100000)
    p.add_argument("--games-per-iter", type=int, default=384)
    p.add_argument("--sims", type=int, default=100)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--blocks", type=int, default=6)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--reuse", type=float, default=4.0, help="새 표본 하나당 학습에 쓰는 횟수")
    p.add_argument("--buffer", type=int, default=300_000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--eval-games", type=int, default=48)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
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


def write_log(run_dir: Path, log: dict) -> None:
    with open(run_dir / "log.jsonl", "a") as f:
        f.write(json.dumps(log, ensure_ascii=False) + "\n")
    losses = log["losses"]
    ev = log.get("eval_vs_greedy")
    ev_text = f" | greedy 상대 {ev['wins']}승 {ev['draws']}무 {ev['losses']}패 (평균 {ev['margin'] / ev['games']:+.1f}칸)" if ev else ""
    print(
        f"[{log['iteration']:4d}] 대국 {log['games']} 표본 {log['samples']} 버퍼 {log['buffer']} 평균 {log['avg_plies']:.1f}수 "
        f"빨강승 {log['red_win_share']:.0%} | 손실 p {losses['policy']:.3f} v {losses['value']:.3f} s {losses['score']:.3f} o {losses['own']:.3f} "
        f"| 자가대국 {log['time_selfplay']:.0f}s 학습 {log['time_train']:.0f}s{ev_text}",
        flush=True,
    )


def main():
    args = parse_args()
    run_dir = Path("runs") / args.run
    (run_dir / "games").mkdir(parents=True, exist_ok=True)
    latest = run_dir / "latest.pt"
    rng = random.Random(1234)
    model, optimizer, iteration = load_or_create(args, latest)
    cfg = SelfPlayConfig(simulations=args.sims)
    (run_dir / "config.json").write_text(json.dumps({"args": vars(args), "selfplay": asdict(cfg)}, ensure_ascii=False, indent=2))
    buffer = deque(maxlen=args.buffer)
    deadline = time.time() + args.hours * 3600
    pool = WorkerPool(args.workers)
    try:
        while iteration < args.iterations and time.time() < deadline:
            iteration += 1
            t0 = time.time()
            per_task = max(1, args.games_per_iter // args.workers)
            tasks = [("selfplay", per_task, cfg, iteration * 1000 + w) for w in range(args.workers)]
            new_samples, records = [], []
            for _, samples, recs in pool.run(model, args.device, tasks):
                new_samples.extend(samples)
                records.extend(recs)
            buffer.extend(new_samples)
            t_play = time.time() - t0

            steps = max(1, int(len(new_samples) * args.reuse / args.batch))
            losses = train_steps(model, optimizer, buffer, steps, min(args.batch, len(buffer)), args.device, rng)
            t_train = time.time() - t0 - t_play

            save_checkpoint(latest, model, {"iteration": iteration, "optimizer": optimizer.state_dict()})
            if iteration % 10 == 0:
                save_checkpoint(run_dir / f"model_{iteration:05d}.pt", model, {"iteration": iteration})
            with open(run_dir / "games" / f"iter_{iteration:05d}.txt", "w") as f:
                for mode, actions, _, _ in records[:4]:
                    f.write(format_record(mode, actions) + "\n\n")

            log = {
                "iteration": iteration,
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "games": len(records),
                "samples": len(new_samples),
                "buffer": len(buffer),
                "avg_plies": float(np.mean([len(r[1]) for r in records])),
                "steps": steps,
                "losses": losses,
                "time_selfplay": round(t_play, 1),
                "time_train": round(t_train, 1),
                "red_win_share": float(np.mean([r[2] == 0 for r in records])),
                "draw_share": float(np.mean([r[2] is None for r in records])),
            }
            if iteration % args.eval_every == 0:
                log["eval_vs_greedy"] = evaluate_vs_greedy(pool, model, args, iteration)
            write_log(run_dir, log)
    finally:
        pool.close()


if __name__ == "__main__":
    main()
