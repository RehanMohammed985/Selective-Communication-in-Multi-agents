from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt

from marl.comms import CommMode
from marl.trainer import TrainConfig, train


def run_sweep(
    *,
    env_id: str,
    n_agents_list: List[int],
    seeds: List[int],
    episodes: int,
    episode_len: int,
) -> None:
    settings: List[Dict[str, Any]] = [
        {"mode": CommMode.NONE, "tau": None, "lambda_entropy": None},
        {"mode": CommMode.FULLY_CONNECTED, "tau": None, "lambda_entropy": None},
        {"mode": CommMode.FIXED_SPARSE, "tau": None, "lambda_entropy": None},
        {"mode": CommMode.WEIGHTED, "tau": 1.0, "lambda_entropy": 0.0},
        {"mode": CommMode.WEIGHTED, "tau": 0.5, "lambda_entropy": 0.01},
        {"mode": CommMode.WEIGHTED, "tau": 0.25, "lambda_entropy": 0.01},
    ]

    for n_agents in n_agents_list:
        for seed in seeds:
            for s in settings:
                mode: CommMode = s["mode"]
                tau = s["tau"]
                lambda_entropy = s["lambda_entropy"]

                cfg = TrainConfig(
                    env_id=env_id,
                    n_agents=n_agents,
                    episodes=episodes,
                    episode_len=episode_len,
                    seed=seed,
                    comm_mode=mode,
                    learnable_comm_weights=(mode == CommMode.WEIGHTED),
                    lambda_sparse=0.0,
                    tau=float(tau) if tau is not None else 1.0,
                    lambda_entropy=float(lambda_entropy) if lambda_entropy is not None else 0.0,
                )
                train(cfg)


def _avg_last_n(metrics_path: Path, keys: List[str], n: int = 20) -> Dict[str, float]:
    with metrics_path.open() as f:
        rows = list(csv.DictReader(f))
    tail = rows[-n:] if len(rows) >= n else rows
    out: Dict[str, float] = {}
    for k in keys:
        out[k] = sum(float(r.get(k, 0.0)) for r in tail) / len(tail)
    return out


def aggregate_runs(
    *,
    runs_dir: Path,
    env_id: str,
    n_agents_list: List[int],
    seeds: List[int],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Returns:
      - per_run_rows: each individual run (one seed)
      - summary_rows: aggregated mean±std by (mode,tau,lambda_entropy,N_agents)
    """
    per_run_rows: List[Dict[str, Any]] = []
    metric_keys = ["return_mean", "comm_l2_mean", "attn_row_entropy"]

    for cfg_path in sorted(runs_dir.glob("*/config.json")):
        run_dir = cfg_path.parent
        metrics_path = run_dir / "metrics.csv"
        if not metrics_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text())
        if cfg.get("env_id") != env_id:
            continue
        if int(cfg.get("seed", -999)) not in seeds:
            continue
        if int(cfg.get("n_agents", -1)) not in n_agents_list:
            continue

        mode = cfg.get("comm_mode")
        tau = cfg.get("tau", None)
        lambda_entropy = cfg.get("lambda_entropy", None)

        avgs = _avg_last_n(metrics_path, metric_keys, n=20)
        per_run_rows.append(
            {
                "mode": mode,
                "tau": tau if mode == "weighted" else None,
                "lambda_entropy": lambda_entropy if mode == "weighted" else None,
                "N_agents": int(cfg["n_agents"]),
                "seed": int(cfg["seed"]),
                **avgs,
            }
        )

    # group + mean/std across seeds
    import math

    def mean(xs: List[float]) -> float:
        return sum(xs) / len(xs)

    def std(xs: List[float]) -> float:
        if len(xs) <= 1:
            return 0.0
        m = mean(xs)
        return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))

    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for r in per_run_rows:
        key = (r["mode"], r["tau"], r["lambda_entropy"], r["N_agents"])
        groups.setdefault(key, []).append(r)

    summary_rows: List[Dict[str, Any]] = []
    for (mode, tau, le, N), rows in sorted(groups.items(), key=lambda k: (k[0][0], k[0][3], k[0][1] or 0, k[0][2] or 0)):
        summary_rows.append(
            {
                "mode": mode,
                "tau": tau,
                "lambda_entropy": le,
                "N_agents": N,
                "return_mean": mean([r["return_mean"] for r in rows]),
                "return_std": std([r["return_mean"] for r in rows]),
                "comm_l2_mean": mean([r["comm_l2_mean"] for r in rows]),
                "comm_l2_std": std([r["comm_l2_mean"] for r in rows]),
                "attn_row_entropy": mean([r["attn_row_entropy"] for r in rows]),
            }
        )

    return per_run_rows, summary_rows


def save_outputs(
    *,
    runs_dir: Path,
    summary_rows: List[Dict[str, Any]],
) -> None:
    csv_path = runs_dir / "final_results.csv"
    json_path = runs_dir / "final_results.json"
    plot_path = runs_dir / "performance_vs_communication.png"

    cols = [
        "mode",
        "tau",
        "lambda_entropy",
        "N_agents",
        "return_mean",
        "return_std",
        "comm_l2_mean",
        "comm_l2_std",
        "attn_row_entropy",
    ]
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in summary_rows:
            w.writerow(
                {
                    "mode": r["mode"],
                    "tau": "N/A" if r["mode"] != "weighted" else f"{float(r['tau']):.10g}",
                    "lambda_entropy": "N/A" if r["mode"] != "weighted" else f"{float(r['lambda_entropy']):.10g}",
                    "N_agents": int(r["N_agents"]),
                    "return_mean": f"{r['return_mean']:.10g}",
                    "return_std": f"{r['return_std']:.10g}",
                    "comm_l2_mean": f"{r['comm_l2_mean']:.10g}",
                    "comm_l2_std": f"{r['comm_l2_std']:.10g}",
                    "attn_row_entropy": f"{r['attn_row_entropy']:.10g}",
                }
            )

    json_path.write_text(json.dumps(summary_rows, indent=2) + "\n")

    # Plot: one point per setting (including N)
    xs = [r["comm_l2_mean"] for r in summary_rows]
    ys = [r["return_mean"] for r in summary_rows]
    labels = [
        f"{r['mode']},N={r['N_agents']}"
        + (f",tau={r['tau']},le={r['lambda_entropy']}" if r["mode"] == "weighted" else "")
        for r in summary_rows
    ]

    plt.figure(figsize=(9, 6))
    plt.scatter(xs, ys)
    for x, y, lab in zip(xs, ys, labels):
        plt.annotate(lab, (x, y), textcoords="offset points", xytext=(5, 5), fontsize=7)
    plt.xlabel("comm_l2_mean")
    plt.ylabel("return_mean")
    plt.title("Performance vs Communication")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=200)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--env_id", type=str, default="simple_spread_v3", choices=["simple_spread_v3", "simple_reference_v3"])
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--episode_len", type=int, default=32)
    p.add_argument("--n_agents", type=int, nargs="+", default=[3, 5, 7])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--skip_run", action="store_true", default=False)
    args = p.parse_args()

    runs_dir = Path("runs")
    if not args.skip_run:
        run_sweep(
            env_id=args.env_id,
            n_agents_list=list(args.n_agents),
            seeds=list(args.seeds),
            episodes=args.episodes,
            episode_len=args.episode_len,
        )

    _, summary_rows = aggregate_runs(
        runs_dir=runs_dir,
        env_id=args.env_id,
        n_agents_list=list(args.n_agents),
        seeds=list(args.seeds),
    )
    save_outputs(runs_dir=runs_dir, summary_rows=summary_rows)

    print(f"Wrote {runs_dir/'final_results.csv'}")
    print(f"Wrote {runs_dir/'final_results.json'}")
    print(f"Wrote {runs_dir/'performance_vs_communication.png'}")


if __name__ == "__main__":
    main()

