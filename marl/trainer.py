from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

import torch

from .agent import Agent
from .comms import Communication, CommMode
from .envs import MPEParallelAdapter, ToyMAEnv
from .logging import CSVLogger, make_run_dir


@dataclass(frozen=True)
class TrainConfig:
    n_agents: int = 4
    obs_dim: int = 16
    msg_dim: int = 8
    action_dim: int = 5
    hidden_dim: int = 128
    episode_len: int = 32
    episodes: int = 200
    lr: float = 3e-4
    gamma: float = 0.99
    env_id: str = "simple_spread_v3"
    max_n_agents: int = 7
    comm_mode: CommMode = CommMode.FULLY_CONNECTED
    include_self: bool = False
    learnable_comm_weights: bool = False
    lambda_sparse: float = 0.0
    tau: float = 1.0
    lambda_entropy: float = 0.0
    fixed_sparse_p: float = 0.5
    attn_dim: int = 32
    seed: int = 0
    device: str = "cpu"


def train(cfg: TrainConfig) -> str:
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)

    # Environment (default: PettingZoo MPE)
    if cfg.env_id == "toy":
        env = ToyMAEnv(
            n_agents=cfg.n_agents,
            obs_dim=cfg.obs_dim,
            action_dim=cfg.action_dim,
            episode_len=cfg.episode_len,
            seed=cfg.seed,
        )
        obs_dim = cfg.obs_dim
        action_dim = cfg.action_dim
    else:
        env = MPEParallelAdapter(
            env_id=cfg.env_id,
            n_agents=cfg.n_agents,
            episode_len=cfg.episode_len,
            seed=cfg.seed,
            pad_to_n=cfg.max_n_agents,
        )
        obs_dim = env._pad_obs_dim
        action_dim = env.action_dim

    agents = torch.nn.ModuleList(
        [
            Agent(obs_dim, cfg.msg_dim, action_dim, hidden_dim=cfg.hidden_dim).to(device)
            for _ in range(cfg.n_agents)
        ]
    )

    comm = Communication(
        mode=cfg.comm_mode,
        n_agents=cfg.n_agents,
        learnable_weights=cfg.learnable_comm_weights,
        include_self=cfg.include_self,
        tau=cfg.tau,
        fixed_sparse_p=cfg.fixed_sparse_p,
        fixed_sparse_seed=cfg.seed,
        attn_dim=cfg.attn_dim,
    ).to(device)

    optimizer = torch.optim.Adam(list(agents.parameters()) + list(comm.parameters()), lr=cfg.lr)

    paths = make_run_dir()
    (paths.run_dir / "config.json").write_text(
        json.dumps(
            {
                "env_id": cfg.env_id,
                "max_n_agents": int(cfg.max_n_agents),
                "comm_mode": cfg.comm_mode.value,
                "lambda_sparse": float(cfg.lambda_sparse),
                "tau": float(cfg.tau),
                "lambda_entropy": float(cfg.lambda_entropy),
                "fixed_sparse_p": float(cfg.fixed_sparse_p),
                "attn_dim": int(cfg.attn_dim),
                "seed": int(cfg.seed),
                "episode_len": int(cfg.episode_len),
                "episodes": int(cfg.episodes),
                "n_agents": int(cfg.n_agents),
                "obs_dim": int(obs_dim),
                "msg_dim": int(cfg.msg_dim),
                "action_dim": int(action_dim),
                "hidden_dim": int(cfg.hidden_dim),
                "lr": float(cfg.lr),
                "gamma": float(cfg.gamma),
                "include_self": bool(cfg.include_self),
                "learnable_comm_weights": bool(cfg.learnable_comm_weights),
                "device": str(cfg.device),
                "torch_version": torch.__version__,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    with CSVLogger(paths.metrics_csv) as logger:
        for ep in range(cfg.episodes):
            obs = env.reset().to(device)  # (n_agents, obs_dim)
            comm_i = torch.zeros(cfg.n_agents, cfg.msg_dim, device=device)

            ep_return = torch.zeros(cfg.n_agents, device=device)
            ep_policy_loss = 0.0
            ep_value_loss = 0.0
            ep_entropy = 0.0
            msg_l2_sum = 0.0
            comm_l2_sum = 0.0
            weight_abs_sum_sum = 0.0
            active_edges_sum = 0.0
            attn_row_entropy_sum = 0.0
            attn_top1_sum = 0.0
            attn_top2_sum = 0.0

            for t in range(cfg.episode_len):
                # Agent forward pass (produces m_i from (o_i, c_i))
                outputs = [agents[i](obs[i], comm_i[i]) for i in range(cfg.n_agents)]

                logits = torch.stack([o.action_logits for o in outputs], dim=0)  # (n_agents, action_dim)
                values = torch.stack([o.value for o in outputs], dim=0)  # (n_agents,)
                messages = torch.stack([o.message for o in outputs], dim=0)  # (n_agents, msg_dim)

                dist = torch.distributions.Categorical(logits=logits)
                actions = dist.sample()  # (n_agents,)
                logp = dist.log_prob(actions)  # (n_agents,)
                entropy = dist.entropy().mean()

                step = env.step(actions.detach().cpu())
                next_obs = step.obs.to(device)
                reward = step.reward.to(device)
                ep_return += reward

                next_comm, stats = comm(messages)
                msg_l2_sum += stats.msg_l2_mean
                comm_l2_sum += stats.comm_l2_mean

                if cfg.comm_mode == CommMode.WEIGHTED:
                    w = comm.effective_weights(messages.detach())
                    weight_abs_sum_sum += float(w.abs().sum().item())
                    active_edges_sum += float((w > 0.1).sum().item())
                    # Row entropy: mean_i H(w_i)
                    w_clamped = w.clamp_min(1e-12)
                    row_entropy = -(w_clamped * w_clamped.log()).sum(dim=1).mean()
                    attn_row_entropy_sum += float(row_entropy.item())
                    # Top-k edges per agent (values, not indices)
                    top_vals, _ = torch.topk(w, k=min(2, w.size(1)), dim=1)
                    attn_top1_sum += float(top_vals[:, 0].mean().item())
                    attn_top2_sum += float(top_vals[:, 1].mean().item()) if top_vals.size(1) > 1 else 0.0
                elif cfg.comm_mode == CommMode.FIXED_SPARSE:
                    m = comm.fixed_mask
                    weight_abs_sum_sum += float(m.abs().sum().item())
                    active_edges_sum += float((m > 0.1).sum().item())

                # Minimal REINFORCE-with-baseline (toy): advantage = r - V(o)
                advantage = (reward - values).detach()
                policy_loss = -(logp * advantage).mean()
                value_loss = 0.5 * (reward - values).pow(2).mean()

                loss = policy_loss + value_loss - 0.01 * entropy
                if cfg.comm_mode == CommMode.WEIGHTED and cfg.lambda_sparse > 0.0:
                    w = comm.effective_weights(messages)
                    loss = loss + float(cfg.lambda_sparse) * w.abs().sum()
                if cfg.comm_mode == CommMode.WEIGHTED and cfg.lambda_entropy > 0.0:
                    # Encourage low-entropy (sharper) attention.
                    w_for_ent = comm.effective_weights(messages).clamp_min(1e-12)
                    mean_row_entropy = -(w_for_ent * w_for_ent.log()).sum(dim=1).mean()
                    loss = loss + float(cfg.lambda_entropy) * mean_row_entropy

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                ep_policy_loss += float(policy_loss.item())
                ep_value_loss += float(value_loss.item())
                ep_entropy += float(entropy.item())

                obs = next_obs
                comm_i = next_comm.detach()  # keep comm as input, stop grads through time (minimal)

            logger.log(
                {
                    "episode": ep,
                    "mode": str(cfg.comm_mode.value),
                    "return_mean": float(ep_return.mean().item()),
                    "return_sum": float(ep_return.sum().item()),
                    "policy_loss": ep_policy_loss / cfg.episode_len,
                    "value_loss": ep_value_loss / cfg.episode_len,
                    "entropy": ep_entropy / cfg.episode_len,
                    "msg_l2_mean": msg_l2_sum / cfg.episode_len,
                    "comm_l2_mean": comm_l2_sum / cfg.episode_len,
                    "weight_abs_sum": (weight_abs_sum_sum / cfg.episode_len)
                    if cfg.comm_mode in (CommMode.WEIGHTED, CommMode.FIXED_SPARSE)
                    else 0.0,
                    "active_edges": (active_edges_sum / cfg.episode_len)
                    if cfg.comm_mode in (CommMode.WEIGHTED, CommMode.FIXED_SPARSE)
                    else 0.0,
                    "attn_row_entropy": (attn_row_entropy_sum / cfg.episode_len)
                    if cfg.comm_mode == CommMode.WEIGHTED
                    else 0.0,
                    "attn_top1": (attn_top1_sum / cfg.episode_len) if cfg.comm_mode == CommMode.WEIGHTED else 0.0,
                    "attn_top2": (attn_top2_sum / cfg.episode_len) if cfg.comm_mode == CommMode.WEIGHTED else 0.0,
                }
            )

    ckpt = {
        "agents": agents.state_dict(),
        "comm": comm.state_dict(),
        "cfg": {
            "env_id": cfg.env_id,
            "comm_mode": cfg.comm_mode.value,
            "tau": float(cfg.tau),
            "lambda_entropy": float(cfg.lambda_entropy),
            "lambda_sparse": float(cfg.lambda_sparse),
            "fixed_sparse_p": float(cfg.fixed_sparse_p),
            "attn_dim": int(cfg.attn_dim),
            "max_n_agents": int(cfg.max_n_agents),
            "seed": int(cfg.seed),
            "episode_len": int(cfg.episode_len),
            "msg_dim": int(cfg.msg_dim),
            "hidden_dim": int(cfg.hidden_dim),
            "include_self": bool(cfg.include_self),
        },
    }
    torch.save(ckpt, paths.run_dir / "checkpoint.pt")

    if hasattr(env, "close"):
        env.close()
    return str(paths.run_dir)

