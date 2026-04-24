from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import ttest_ind

from marl.comms import CommMode
from marl.trainer import TrainConfig, train


def read_metrics(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def avg_last_n(rows: list[dict[str, Any]], key: str, n: int = 20) -> float:
    tail = rows[-n:] if len(rows) >= n else rows
    return float(np.mean([float(r.get(key, 0.0)) for r in tail]))


def collect_curve(rows: list[dict[str, Any]], episode_len: int) -> list[dict[str, float]]:
    pts: list[dict[str, float]] = []
    for r in rows:
        ep = int(float(r["episode"]))
        step = (ep + 1) * int(episode_len)
        pts.append(
            {
                "episode": float(ep),
                "step": float(step),
                "return_mean": float(r.get("return_mean", 0.0)),
                "comm_l2_mean": float(r.get("comm_l2_mean", 0.0)),
            }
        )
    return pts


def fmt(x: float, decimals: int = 3) -> str:
    return f"{x:.{decimals}f}"


def run_main_methods(
    *,
    env_id: str,
    n_agents: int,
    max_n_agents: int,
    seeds: list[int],
    episodes: int,
    episode_len: int,
) -> list[dict[str, Any]]:
    methods = [
        {"method": "fully_connected", "comm_mode": CommMode.FULLY_CONNECTED, "tau": 1.0, "lambda_entropy": 0.0},
        {"method": "weighted_tau1", "comm_mode": CommMode.WEIGHTED, "tau": 1.0, "lambda_entropy": 0.0},
        {"method": "selective_tau0p5", "comm_mode": CommMode.WEIGHTED, "tau": 0.5, "lambda_entropy": 0.01},
    ]

    run_meta: list[dict[str, Any]] = []
    for seed in seeds:
        for m in methods:
            cfg = TrainConfig(
                env_id=env_id,
                n_agents=n_agents,
                max_n_agents=max_n_agents,
                episodes=episodes,
                episode_len=episode_len,
                seed=seed,
                comm_mode=m["comm_mode"],
                learnable_comm_weights=(m["comm_mode"] == CommMode.WEIGHTED),
                lambda_sparse=0.0,
                tau=float(m["tau"]),
                lambda_entropy=float(m["lambda_entropy"]),
            )
            run_dir = Path(train(cfg))
            run_meta.append({"method": m["method"], "seed": seed, "run_dir": str(run_dir)})
    return run_meta


def run_ablation(
    *,
    env_id: str,
    n_agents: int,
    max_n_agents: int,
    seeds: list[int],
    episodes: int,
    episode_len: int,
) -> list[dict[str, Any]]:
    taus = [1.0, 0.5, 0.25]
    lambdas = [0.0, 0.01]

    run_meta: list[dict[str, Any]] = []
    for seed in seeds:
        for tau in taus:
            for le in lambdas:
                cfg = TrainConfig(
                    env_id=env_id,
                    n_agents=n_agents,
                    max_n_agents=max_n_agents,
                    episodes=episodes,
                    episode_len=episode_len,
                    seed=seed,
                    comm_mode=CommMode.WEIGHTED,
                    learnable_comm_weights=True,
                    lambda_sparse=0.0,
                    tau=float(tau),
                    lambda_entropy=float(le),
                )
                run_dir = Path(train(cfg))
                run_meta.append({"tau": tau, "lambda_entropy": le, "seed": seed, "run_dir": str(run_dir)})
    return run_meta


def aggregate_main(
    run_meta: list[dict[str, Any]],
    episode_len: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    per_seed: list[dict[str, Any]] = []
    raw_curves: list[dict[str, Any]] = []

    for rm in run_meta:
        run_dir = Path(rm["run_dir"])
        cfg = json.loads((run_dir / "config.json").read_text())
        rows = read_metrics(run_dir / "metrics.csv")
        per_seed.append(
            {
                "method": rm["method"],
                "seed": int(rm["seed"]),
                "return_mean": avg_last_n(rows, "return_mean", 20),
                "comm_l2_mean": avg_last_n(rows, "comm_l2_mean", 20),
            }
        )
        for pt in collect_curve(rows, episode_len=int(cfg["episode_len"])):
            raw_curves.append({"method": rm["method"], "seed": int(rm["seed"]), **pt})

    # summary mean±std across seeds
    methods = sorted(set(r["method"] for r in per_seed))
    summary: list[dict[str, Any]] = []
    for m in methods:
        xs = [r for r in per_seed if r["method"] == m]
        ret = np.array([r["return_mean"] for r in xs], dtype=float)
        com = np.array([r["comm_l2_mean"] for r in xs], dtype=float)
        summary.append(
            {
                "method": m,
                "return_mean_mean": float(ret.mean()),
                "return_mean_std": float(ret.std(ddof=1)) if len(ret) > 1 else 0.0,
                "comm_l2_mean_mean": float(com.mean()),
                "comm_l2_mean_std": float(com.std(ddof=1)) if len(com) > 1 else 0.0,
                "n_seeds": len(xs),
            }
        )

    # learning curve mean/std across seeds per (method, step)
    curve_rows: list[dict[str, Any]] = []
    for m in methods:
        pts = [c for c in raw_curves if c["method"] == m]
        steps = sorted(set(int(p["step"]) for p in pts))
        for step in steps:
            sub = [p for p in pts if int(p["step"]) == step]
            ret = np.array([p["return_mean"] for p in sub], dtype=float)
            com = np.array([p["comm_l2_mean"] for p in sub], dtype=float)
            curve_rows.append(
                {
                    "method": m,
                    "step": int(step),
                    "episode": int(step // episode_len - 1),
                    "return_mean_mean": float(ret.mean()),
                    "return_mean_std": float(ret.std(ddof=1)) if len(ret) > 1 else 0.0,
                    "comm_l2_mean_mean": float(com.mean()),
                    "comm_l2_mean_std": float(com.std(ddof=1)) if len(com) > 1 else 0.0,
                }
            )

    return per_seed, summary, curve_rows


def significance(per_seed_rows: list[dict[str, Any]]) -> str:
    def vals(method: str) -> np.ndarray:
        return np.array([r["return_mean"] for r in per_seed_rows if r["method"] == method], dtype=float)

    a = vals("selective_tau0p5")
    b = vals("fully_connected")
    c = vals("weighted_tau1")

    p1 = float(ttest_ind(a, b, equal_var=False).pvalue)
    p2 = float(ttest_ind(a, c, equal_var=False).pvalue)

    def line(name: str, p: float) -> str:
        return f"{name}: p={p:.6f} ({'p<0.05' if p < 0.05 else 'n.s.'})"

    return "\n".join([line("selective vs fully_connected", p1), line("selective vs weighted (tau=1)", p2)]) + "\n"


def aggregate_ablation(run_meta: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rm in run_meta:
        run_dir = Path(rm["run_dir"])
        metrics = read_metrics(run_dir / "metrics.csv")
        rows.append(
            {
                "tau": float(rm["tau"]),
                "lambda_entropy": float(rm["lambda_entropy"]),
                "seed": int(rm["seed"]),
                "return_mean": avg_last_n(metrics, "return_mean", 20),
                "comm_l2_mean": avg_last_n(metrics, "comm_l2_mean", 20),
                "entropy": avg_last_n(metrics, "attn_row_entropy", 20),
            }
        )

    out: list[dict[str, Any]] = []
    keys = sorted(set((r["tau"], r["lambda_entropy"]) for r in rows))
    for tau, le in keys:
        sub = [r for r in rows if r["tau"] == tau and r["lambda_entropy"] == le]
        out.append(
            {
                "tau": tau,
                "lambda_entropy": le,
                "return_mean": float(np.mean([r["return_mean"] for r in sub])),
                "comm_l2_mean": float(np.mean([r["comm_l2_mean"] for r in sub])),
                "entropy": float(np.mean([r["entropy"] for r in sub])),
            }
        )
    out.sort(key=lambda r: (r["tau"], r["lambda_entropy"]))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--env_id", type=str, default="simple_spread_v3", choices=["simple_spread_v3", "simple_reference_v3"])
    p.add_argument("--n_agents", type=int, default=3)
    p.add_argument("--max_n_agents", type=int, default=7)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--episode_len", type=int, default=32)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = p.parse_args()

    runs_dir = Path("runs")
    runs_dir.mkdir(exist_ok=True)

    main_runs = run_main_methods(
        env_id=args.env_id,
        n_agents=args.n_agents,
        max_n_agents=args.max_n_agents,
        seeds=list(args.seeds),
        episodes=args.episodes,
        episode_len=args.episode_len,
    )
    ablation_runs = run_ablation(
        env_id=args.env_id,
        n_agents=args.n_agents,
        max_n_agents=args.max_n_agents,
        seeds=list(args.seeds),
        episodes=args.episodes,
        episode_len=args.episode_len,
    )

    per_seed, summary, curve_rows = aggregate_main(main_runs, episode_len=int(args.episode_len))

    # Save learning curves (mean/std across seeds)
    lc_path = runs_dir / "learning_curves.csv"
    with lc_path.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "method",
                "step",
                "episode",
                "return_mean_mean",
                "return_mean_std",
                "comm_l2_mean_mean",
                "comm_l2_mean_std",
            ],
        )
        w.writeheader()
        for r in curve_rows:
            w.writerow(r)

    # Significance tests
    sig_txt = significance(per_seed)
    (runs_dir / "significance_tests.txt").write_text(sig_txt)

    # Ablation results
    ablation = aggregate_ablation(ablation_runs)
    abl_path = runs_dir / "ablation.csv"
    with abl_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["tau", "lambda_entropy", "return_mean", "comm_l2_mean", "entropy"])
        w.writeheader()
        for r in ablation:
            w.writerow(r)

    # Clean console tables
    print("method | return_mean (mean±std) | comm_l2_mean (mean±std)")
    print("---|---:|---:")
    for r in sorted(summary, key=lambda x: x["method"]):
        print(
            f"{r['method']} | {fmt(r['return_mean_mean'])} ± {fmt(r['return_mean_std'])} | {fmt(r['comm_l2_mean_mean'])} ± {fmt(r['comm_l2_mean_std'])}"
        )

    print("\ntau | lambda_entropy | return_mean | comm_l2_mean | entropy")
    print("---:|---:|---:|---:|---:")
    for r in ablation:
        print(f"{fmt(r['tau'],2)} | {fmt(r['lambda_entropy'],2)} | {fmt(r['return_mean'])} | {fmt(r['comm_l2_mean'])} | {fmt(r['entropy'])}")

    print("\nsignificance")
    for line in sig_txt.strip().splitlines():
        print(line)


if __name__ == "__main__":
    main()

