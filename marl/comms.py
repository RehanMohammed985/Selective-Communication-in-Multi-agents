from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import torch


class CommMode(str, Enum):
    FULLY_CONNECTED = "fully_connected"
    NONE = "none"
    WEIGHTED = "weighted"
    FIXED_SPARSE = "fixed_sparse"


@dataclass(frozen=True)
class CommStats:
    msg_l2_mean: float
    comm_l2_mean: float


class Communication(torch.nn.Module):
    """
    Aggregates messages m_j into per-agent communication vectors c_i.

    Shapes:
      - messages: (n_agents, msg_dim) OR (batch, n_agents, msg_dim)
      - weights (weighted mode): (n_agents, n_agents)
    """

    def __init__(
        self,
        mode: CommMode,
        n_agents: int,
        *,
        weights: Optional[torch.Tensor] = None,
        learnable_weights: bool = False,
        include_self: bool = False,
        tau: float = 1.0,
        fixed_sparse_p: float = 0.5,
        fixed_sparse_seed: int = 0,
        attn_dim: int = 32,
    ) -> None:
        super().__init__()
        self.mode = CommMode(mode)
        self.n_agents = int(n_agents)
        self.include_self = bool(include_self)
        self.tau = float(tau)
        diag_mask = torch.ones(self.n_agents, self.n_agents, dtype=torch.float32)
        diag_mask.fill_diagonal_(0.0)
        self.register_buffer("_no_self_mask", diag_mask)

        if self.mode == CommMode.WEIGHTED:
            # N-agnostic attention: scores are computed from messages via shared parameters.
            # This makes checkpoints trainable at N=3 and evaluable at N>3.
            if weights is not None:
                raise ValueError("weights init tensor is not supported for WEIGHTED attention network")
            self.attn_dim = int(attn_dim)
            self.q_proj: torch.nn.Module = torch.nn.Identity()
            self.k_proj: torch.nn.Module = torch.nn.Identity()
            # msg_dim is unknown here; projections are created lazily on first call.
            self._lazy_attn = True

        if self.mode == CommMode.FIXED_SPARSE:
            g = torch.Generator()
            g.manual_seed(int(fixed_sparse_seed))
            m = (torch.rand(self.n_agents, self.n_agents, generator=g) < float(fixed_sparse_p)).float()
            if not self.include_self:
                m = m * self._no_self_mask
            self.register_buffer("fixed_mask", m)

    def effective_weights(self, messages: torch.Tensor) -> torch.Tensor:
        """
        Compute attention weights w_ij from messages.
        messages: (n_agents, msg_dim)
        returns: (n_agents, n_agents) with row-wise softmax over j
        """
        if messages.dim() != 2:
            raise ValueError(f"effective_weights expects (n_agents, msg_dim), got {tuple(messages.shape)}")

        if getattr(self, "_lazy_attn", False):
            msg_dim = int(messages.size(-1))
            self.q_proj = torch.nn.Linear(msg_dim, self.attn_dim, bias=False).to(messages.device)
            self.k_proj = torch.nn.Linear(msg_dim, self.attn_dim, bias=False).to(messages.device)
            self._lazy_attn = False

        q = self.q_proj(messages)  # (n_agents, attn_dim)
        k = self.k_proj(messages)  # (n_agents, attn_dim)
        scores = (q @ k.t()) / (self.attn_dim ** 0.5)  # (n_agents, n_agents)
        if not self.include_self:
            # Mask before softmax so self-edge gets ~0 probability.
            scores = scores.masked_fill(self._no_self_mask == 0, -1e9)
        tau = max(self.tau, 1e-8)
        return torch.softmax(scores / tau, dim=1)

    def forward(self, messages: torch.Tensor) -> tuple[torch.Tensor, CommStats]:
        if messages.dim() == 2:
            # (n_agents, msg_dim)
            msg_l2 = messages.norm(p=2, dim=-1)  # (n_agents,)
            comm = self._aggregate(messages)  # (n_agents, msg_dim)
            comm_l2 = comm.norm(p=2, dim=-1)
            stats = CommStats(
                msg_l2_mean=float(msg_l2.mean().item()),
                comm_l2_mean=float(comm_l2.mean().item()),
            )
            return comm, stats

        if messages.dim() == 3:
            # (batch, n_agents, msg_dim)
            msg_l2 = messages.norm(p=2, dim=-1)  # (batch, n_agents)
            comm = self._aggregate(messages)  # (batch, n_agents, msg_dim)
            comm_l2 = comm.norm(p=2, dim=-1)
            stats = CommStats(
                msg_l2_mean=float(msg_l2.mean().item()),
                comm_l2_mean=float(comm_l2.mean().item()),
            )
            return comm, stats

        raise ValueError(f"messages must be rank-2 or rank-3, got shape {tuple(messages.shape)}")

    def _aggregate(self, messages: torch.Tensor) -> torch.Tensor:
        if self.mode == CommMode.NONE:
            return torch.zeros_like(messages)

        # Sum over senders j into each receiver i
        if self.mode == CommMode.FULLY_CONNECTED:
            if messages.dim() == 2:
                total = messages.sum(dim=0, keepdim=True)  # (1, msg_dim)
                comm = total.expand_as(messages)  # (n_agents, msg_dim)
            else:
                total = messages.sum(dim=1, keepdim=True)  # (batch, 1, msg_dim)
                comm = total.expand_as(messages)  # (batch, n_agents, msg_dim)

            if not self.include_self:
                comm = comm - messages
            return comm

        if self.mode == CommMode.WEIGHTED:
            # messages: (n_agents, msg_dim) or (batch, n_agents, msg_dim)
            if messages.dim() == 2:
                w = self.effective_weights(messages)
                return w @ messages
            # batch: compute attention per batch element
            # (b, n, d) -> (b, n, n) then apply
            b, n, d = messages.shape
            # compute scores with shared projections
            if getattr(self, "_lazy_attn", False):
                self.q_proj = torch.nn.Linear(d, self.attn_dim, bias=False).to(messages.device)
                self.k_proj = torch.nn.Linear(d, self.attn_dim, bias=False).to(messages.device)
                self._lazy_attn = False
            q = self.q_proj(messages)  # (b,n,attn_dim)
            k = self.k_proj(messages)  # (b,n,attn_dim)
            scores = torch.einsum("bid,bjd->bij", q, k) / (self.attn_dim ** 0.5)
            if not self.include_self:
                scores = scores.masked_fill(self._no_self_mask == 0, -1e9)
            tau = max(self.tau, 1e-8)
            w = torch.softmax(scores / tau, dim=2)  # softmax over j
            return torch.einsum("bij,bjd->bid", w, messages)

        if self.mode == CommMode.FIXED_SPARSE:
            m = self.fixed_mask
            if messages.dim() == 2:
                return m @ messages
            return torch.einsum("ij,bjd->bid", m, messages)

        raise ValueError(f"Unknown mode {self.mode}")

