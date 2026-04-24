from __future__ import annotations

import argparse

import torch

from marl.comms import CommMode
from marl.trainer import TrainConfig, train


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", type=str, default="fully_connected", choices=[m.value for m in CommMode])
    p.add_argument("--env_id", type=str, default="simple_spread_v3", choices=["simple_spread_v3", "simple_reference_v3", "toy"])
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--n_agents", type=int, default=4)
    p.add_argument("--max_n_agents", type=int, default=7)
    p.add_argument("--include_self", action="store_true", default=False)
    p.add_argument("--exclude_self", action="store_true", default=False)
    p.add_argument("--learnable_weights", action="store_true", default=False)
    p.add_argument("--lambda_sparse", type=float, default=0.0)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--lambda_entropy", type=float, default=0.0)
    p.add_argument("--fixed_sparse_p", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    include_self = args.include_self and not args.exclude_self

    cfg = TrainConfig(
        comm_mode=CommMode(args.mode),
        env_id=args.env_id,
        episodes=args.episodes,
        n_agents=args.n_agents,
        max_n_agents=args.max_n_agents,
        include_self=include_self,
        learnable_comm_weights=args.learnable_weights,
        lambda_sparse=args.lambda_sparse,
        tau=args.tau,
        lambda_entropy=args.lambda_entropy,
        fixed_sparse_p=args.fixed_sparse_p,
        seed=args.seed,
        device=args.device,
    )

    run_dir = train(cfg)
    print(f"Wrote metrics to {run_dir}/metrics.csv")


if __name__ == "__main__":
    main()

