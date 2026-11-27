"""체크포인트끼리 리그전을 붙여 강도를 비교한다. 실행: uv run python league.py --iters 50 100 150 [--games 100 --sims 200]"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import torch

from wallgo.net import load_model
from wallgo.selfplay import evaluate_vs_model


def fit_elo(names: list[str], results: dict, rounds: int = 2000) -> dict[str, float]:
    """쌍별 승점으로 Bradley–Terry 모델을 맞춰 첫 모델을 0으로 둔 Elo를 구한다."""
    strength = dict.fromkeys(names, 1.0)
    for _ in range(rounds):
        for a in names:
            won = sum(r["score"] * r["games"] for (x, _), r in results.items() if x == a)
            won += sum((1 - r["score"]) * r["games"] for (_, y), r in results.items() if y == a)
            expected = sum(r["games"] / (strength[a] + strength[b]) for (x, b), r in results.items() if x == a)
            expected += sum(r["games"] / (strength[a] + strength[x]) for (x, y), r in results.items() if y == a)
            strength[a] = max(won, 0.5) / expected
    base = strength[names[0]]
    return {n: 400 * math.log10(strength[n] / base) for n in names}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="main")
    p.add_argument("--iters", type=int, nargs="+", required=True, help="비교할 model_XXXXX.pt의 반복 번호(latest는 0)")
    p.add_argument("--games", type=int, default=100, help="한 쌍이 두는 판 수(색과 모드를 번갈아 둔다)")
    p.add_argument("--sims", type=int, default=200)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()
    run_dir = Path("runs") / args.run
    dtype = torch.float16 if args.device != "cpu" else torch.float32
    models = {}
    for it in args.iters:
        path = run_dir / ("latest.pt" if it == 0 else f"model_{it:05d}.pt")
        model, ckpt = load_model(path, args.device)
        models[f"반복 {ckpt['iteration']}"] = model.to(dtype)
    names = list(models)
    results = {}
    for i, (a, b) in enumerate(itertools.combinations(names, 2)):
        t0 = time.time()
        res = evaluate_vs_model(models[a], models[b], args.device, args.games, args.sims, seed=1000 + i, dtype=dtype)
        results[(a, b)] = res.as_dict()
        print(f"{a} vs {b}: {res.wins}승 {res.draws}무 {res.losses}패 승점 {res.score:.0%} 평균 {res.margin / res.games:+.1f}칸 ({time.time() - t0:.0f}s)", flush=True)
    elo = fit_elo(names, results)
    print("\nElo (첫 모델 기준)")
    for n in names:
        print(f"  {n}: {elo[n]:+.0f}")
    out = {"sims": args.sims, "games_per_pair": args.games, "pairs": [{"a": a, "b": b, **r} for (a, b), r in results.items()], "elo": elo}
    (run_dir / "league.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
