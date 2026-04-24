from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class StepOutput:
    obs: torch.Tensor  # (n_agents, obs_dim)
    reward: torch.Tensor  # (n_agents,)
    done: bool


class MPEParallelAdapter:
    """
    Thin adapter around PettingZoo MPE parallel_env to match:
      reset() -> obs: Tensor (n_agents, obs_dim)
      step(actions: Tensor[n_agents]) -> StepOutput(obs, reward, done)
    """

    def __init__(self, env_id: str, n_agents: int, episode_len: int, seed: int, *, pad_to_n: int | None = None) -> None:
        self.env_id = str(env_id)
        self.n_agents = int(n_agents)
        self.episode_len = int(episode_len)
        self.seed = int(seed)
        self.pad_to_n = int(pad_to_n) if pad_to_n is not None else None

        # Lazy import so core project stays lightweight unless used.
        if self.env_id == "simple_spread_v3":
            from pettingzoo.mpe import simple_spread_v3

            self._env = simple_spread_v3.parallel_env(
                N=self.n_agents,
                max_cycles=self.episode_len,
                continuous_actions=False,
            )
        elif self.env_id == "simple_reference_v3":
            from pettingzoo.mpe import simple_reference_v3

            self._env = simple_reference_v3.parallel_env(
                N=self.n_agents,
                max_cycles=self.episode_len,
                continuous_actions=False,
            )
        else:
            raise ValueError(f"Unknown MPE env_id: {self.env_id}")

        self._agents = list(self._env.possible_agents)
        # Seed environment (PettingZoo/Gymnasium-style)
        self._env.reset(seed=self.seed)

        # Infer dims from spaces
        obs0 = self._env.observation_space(self._agents[0]).shape
        if obs0 is None or len(obs0) != 1:
            raise ValueError(f"Expected flat obs vector, got shape {obs0}")
        self.obs_dim = int(obs0[0])
        self._pad_obs_dim = self.obs_dim

        # If asked, pad observations to the dimensionality of a larger-N env.
        if self.pad_to_n is not None and self.pad_to_n != self.n_agents:
            self._pad_obs_dim = self._infer_obs_dim_for_n(self.pad_to_n)

        act_space = self._env.action_space(self._agents[0])
        if not hasattr(act_space, "n"):
            raise ValueError(
                f"Expected discrete action space for {self.env_id} with continuous_actions=False, got {act_space}"
            )
        self.action_dim = int(act_space.n)

    def reset(self) -> torch.Tensor:
        obs_dict, _ = self._env.reset(seed=self.seed)
        return self._stack_obs(obs_dict)

    def step(self, actions: torch.Tensor) -> StepOutput:
        # actions: (n_agents,) long/int
        actions = actions.detach().cpu()
        act_dict = {agent: int(actions[i].item()) for i, agent in enumerate(self._agents)}
        obs, rewards, terminations, truncations, infos = self._env.step(act_dict)
        obs_t = self._stack_obs(obs)
        rew_t = torch.tensor([float(rewards[a]) for a in self._agents], dtype=torch.float32)
        done = all(bool(terminations[a]) or bool(truncations[a]) for a in self._agents)
        return StepOutput(obs=obs_t, reward=rew_t, done=done)

    def close(self) -> None:
        self._env.close()

    def _stack_obs(self, obs_dict) -> torch.Tensor:
        # obs_dict values are typically numpy arrays
        import numpy as np

        arr = np.asarray([obs_dict[a] for a in self._agents], dtype=np.float32)
        if arr.shape[1] < self._pad_obs_dim:
            pad = np.zeros((arr.shape[0], self._pad_obs_dim - arr.shape[1]), dtype=np.float32)
            arr = np.concatenate([arr, pad], axis=1)
        elif arr.shape[1] > self._pad_obs_dim:
            arr = arr[:, : self._pad_obs_dim]
        return torch.from_numpy(arr)

    def _infer_obs_dim_for_n(self, n: int) -> int:
        if self.env_id == "simple_spread_v3":
            from pettingzoo.mpe import simple_spread_v3

            tmp = simple_spread_v3.parallel_env(N=int(n), max_cycles=self.episode_len, continuous_actions=False)
        elif self.env_id == "simple_reference_v3":
            from pettingzoo.mpe import simple_reference_v3

            tmp = simple_reference_v3.parallel_env(N=int(n), max_cycles=self.episode_len, continuous_actions=False)
        else:
            raise ValueError(f"Unknown MPE env_id: {self.env_id}")
        agents = list(tmp.possible_agents)
        tmp.reset(seed=self.seed)
        dim = int(tmp.observation_space(agents[0]).shape[0])
        tmp.close()
        return dim


class ToyMAEnv:
    """
    Toy multi-agent environment (bandit-like).

    - Each agent observes a random vector o_i ~ N(0,1)
    - Each agent picks an action a_i in {0..action_dim-1}
    - Reward is higher when a_i matches argmax of a linear score of o_i

    This exists to make the framework runnable end-to-end.
    Replace with your own environment API.
    """

    def __init__(self, n_agents: int, obs_dim: int, action_dim: int, episode_len: int = 32, seed: int = 0):
        self.n_agents = int(n_agents)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.episode_len = int(episode_len)
        self._t = 0
        g = torch.Generator()
        g.manual_seed(int(seed))
        self._g = g
        self._w = torch.randn(self.action_dim, self.obs_dim, generator=self._g)

    def reset(self) -> torch.Tensor:
        self._t = 0
        return self._obs()

    def step(self, actions: torch.Tensor) -> StepOutput:
        """
        actions: (n_agents,) long
        """
        obs = self._obs()
        with torch.no_grad():
            scores = obs @ self._w.t()  # (n_agents, action_dim)
            targets = scores.argmax(dim=-1)  # (n_agents,)
            reward = (actions == targets).float()
        self._t += 1
        done = self._t >= self.episode_len
        return StepOutput(obs=obs, reward=reward, done=done)

    def _obs(self) -> torch.Tensor:
        return torch.randn(self.n_agents, self.obs_dim, generator=self._g)

