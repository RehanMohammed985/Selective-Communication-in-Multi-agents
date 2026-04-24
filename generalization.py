from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

from marl.agent import Agent
from marl.comms import CommMode, Communication
from marl.envs import MPEParallelAdapter
from marl.trainer import TrainConfig, train


@torch.no_grad()
def evaluate_checkpoint(
    *,
    ckpt_path: Path,
    env_id: str,
    test_n_agents: int,
    seed: int,
    episode_len: int,
    eval_episodes: int,
    device: str,
) -> Dict[str, float]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt["cfg"]
    msg_dim = int(cfg["msg_dim"])
    hidden_dim = int(cfg["hidden_dim"])
    include_self = bool(cfg["include_self"])

    max_n = int(cfg.get("max_n_agents", 7))
    env = MPEParallelAdapter(
        env_id=env_id, n_agents=test_n_agents, episode_len=episode_len, seed=seed, pad_to_n=max_n
    )
    obs_dim = env._pad_obs_dim
    action_dim = env.action_dim

    dev = torch.device(device)
    agents = torch.nn.ModuleList(
        [Agent(obs_dim, msg_dim, action_dim, hidden_dim=hidden_dim).to(dev) for _ in range(test_n_agents)]
    )

    # Load agent params from N=3 checkpoint: copy agent0 weights to all agents.
    state = ckpt["agents"]
    base_keys = [k for k in state.keys() if k.startswith("0.")]
    if not base_keys:
        raise RuntimeError("Checkpoint agent state_dict does not look like ModuleList indexed by '0.' keys")
    # Build a new state dict matching current N by duplicating agent0 weights.
    new_state = {}
    for k, v in state.items():
        if k.startswith("0."):
            suffix = k[len("0.") :]
            for i in range(test_n_agents):
                new_state[f"{i}.{suffix}"] = v
    agents.load_state_dict(new_state, strict=False)
    agents.eval()

    comm = Communication(
        mode=CommMode(cfg["comm_mode"]),
        n_agents=test_n_agents,
        learnable_weights=(cfg["comm_mode"] == "weighted"),
        include_self=include_self,
        tau=float(cfg["tau"]),
        fixed_sparse_p=float(cfg.get("fixed_sparse_p", 0.5)),
        fixed_sparse_seed=int(cfg.get("seed", 0)),
        attn_dim=int(cfg.get("attn_dim", 32)),
    ).to(dev)
    # Load comm params; skip N-dependent buffers like _no_self_mask.
    comm_sd = comm.state_dict()
    filtered = {}
    for k, v in ckpt["comm"].items():
        if k in comm_sd and getattr(comm_sd[k], "shape", None) == getattr(v, "shape", None):
            filtered[k] = v
    comm.load_state_dict(filtered, strict=False)
    comm.eval()

    ret_means = []
    comm_means = []
    ent_means = []

    for ep in range(eval_episodes):
        obs = env.reset().to(dev)
        comm_i = torch.zeros(test_n_agents, msg_dim, device=dev)
        ep_ret = torch.zeros(test_n_agents, device=dev)
        comm_l2_sum = 0.0
        ent_sum = 0.0

        for t in range(episode_len):
            outs = [agents[i](obs[i], comm_i[i]) for i in range(test_n_agents)]
            logits = torch.stack([o.action_logits for o in outs], dim=0)
            messages = torch.stack([o.message for o in outs], dim=0)
            dist = torch.distributions.Categorical(logits=logits)
            actions = dist.sample()

            step = env.step(actions.detach().cpu())
            obs = step.obs.to(dev)
            reward = step.reward.to(dev)
            ep_ret += reward

            next_comm, stats = comm(messages)
            comm_l2_sum += stats.comm_l2_mean

            if cfg["comm_mode"] == "weighted":
                w = comm.effective_weights(messages).clamp_min(1e-12)
                ent = -(w * w.log()).sum(dim=1).mean()
                ent_sum += float(ent.item())

            comm_i = next_comm

        ret_means.append(float(ep_ret.mean().item()))
        comm_means.append(comm_l2_sum / episode_len)
        ent_means.append(ent_sum / episode_len if cfg["comm_mode"] == "weighted" else 0.0)

    env.close()
    return {
        "return_mean": sum(ret_means) / len(ret_means),
        "comm_l2_mean": sum(comm_means) / len(comm_means),
        "attn_row_entropy": sum(ent_means) / len(ent_means),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--env_id", type=str, default="simple_spread_v3", choices=["simple_spread_v3", "simple_reference_v3"])
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--episode_len", type=int, default=32)
    p.add_argument("--eval_episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    train_N = 3
    test_Ns = [3, 5, 7]

    train_settings = [
        ("fully_connected", {"comm_mode": CommMode.FULLY_CONNECTED, "tau": 1.0, "lambda_entropy": 0.0}),
        ("weighted_tau1", {"comm_mode": CommMode.WEIGHTED, "tau": 1.0, "lambda_entropy": 0.0}),
        ("selective_tau0p5", {"comm_mode": CommMode.WEIGHTED, "tau": 0.5, "lambda_entropy": 0.01}),
    ]

    results: List[Dict[str, Any]] = []
    for name, s in train_settings:
        cfg = TrainConfig(
            env_id=args.env_id,
            n_agents=train_N,
            max_n_agents=7,
            episodes=args.episodes,
            episode_len=args.episode_len,
            seed=args.seed,
            comm_mode=s["comm_mode"],
            learnable_comm_weights=(s["comm_mode"] == CommMode.WEIGHTED),
            lambda_sparse=0.0,
            tau=float(s["tau"]),
            lambda_entropy=float(s["lambda_entropy"]),
        )
        run_dir = Path(train(cfg))
        ckpt_path = run_dir / "checkpoint.pt"

        for test_N in test_Ns:
            out = evaluate_checkpoint(
                ckpt_path=ckpt_path,
                env_id=args.env_id,
                test_n_agents=test_N,
                seed=args.seed,
                episode_len=args.episode_len,
                eval_episodes=args.eval_episodes,
                device=args.device,
            )
            results.append(
                {
                    "mode": "weighted" if s["comm_mode"] == CommMode.WEIGHTED else "fully_connected",
                    "tau": float(s["tau"]) if s["comm_mode"] == CommMode.WEIGHTED else "N/A",
                    "lambda_entropy": float(s["lambda_entropy"]) if s["comm_mode"] == CommMode.WEIGHTED else "N/A",
                    "train_N": train_N,
                    "test_N": test_N,
                    **out,
                }
            )

    out_path = Path("runs") / "generalization.csv"
    out_path.parent.mkdir(exist_ok=True)
    cols = ["mode", "tau", "lambda_entropy", "train_N", "test_N", "return_mean", "comm_l2_mean", "attn_row_entropy"]
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in results:
            w.writerow(r)

    print("mode | train_N | test_N | return_mean | comm_l2_mean | attn_row_entropy")
    print("---|---:|---:|---:|---:|---:")
    for r in results:
        print(
            f"{r['mode']} | {r['train_N']} | {r['test_N']} | {r['return_mean']:.6g} | {r['comm_l2_mean']:.6g} | {r['attn_row_entropy']:.6g}"
        )
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()

