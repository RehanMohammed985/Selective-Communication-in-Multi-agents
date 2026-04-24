from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class AgentOutput:
    action_logits: torch.Tensor  # (action_dim,)
    message: torch.Tensor  # (msg_dim,)
    value: torch.Tensor  # scalar


class Agent(torch.nn.Module):
    """
    Minimal agent that maps (o_i, c_i) -> action distribution + message.
    Swap this with your own policy network.
    """

    def __init__(self, obs_dim: int, msg_dim: int, action_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.msg_dim = int(msg_dim)
        self.action_dim = int(action_dim)

        inp = self.obs_dim + self.msg_dim
        self.trunk = torch.nn.Sequential(
            torch.nn.Linear(inp, hidden_dim),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.Tanh(),
        )
        self.pi = torch.nn.Linear(hidden_dim, self.action_dim)
        self.msg = torch.nn.Linear(hidden_dim, self.msg_dim)
        self.v = torch.nn.Linear(hidden_dim, 1)

    def forward(self, obs_i: torch.Tensor, comm_i: torch.Tensor) -> AgentOutput:
        x = torch.cat([obs_i, comm_i], dim=-1)
        h = self.trunk(x)
        logits = self.pi(h)
        message = torch.tanh(self.msg(h))
        value = self.v(h).squeeze(-1)
        return AgentOutput(action_logits=logits, message=message, value=value)

