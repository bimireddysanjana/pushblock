"""
PPO Agent for PushBlock
=======================
Proximal Policy Optimisation with:
  - Shared MLP backbone  (Actor-Critic)
  - GAE advantage estimation
  - Clipped surrogate objective
  - Entropy bonus
  - Value-function clipping
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()

        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
        )

        self.actor  = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, 1)

        # Orthogonal init (common for PPO)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def forward(self, x: torch.Tensor):
        feat   = self.backbone(x)
        logits = self.actor(feat)
        value  = self.critic(feat).squeeze(-1)
        return logits, value

    def get_action_and_value(self, x, action=None):
        logits, value = self.forward(x)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value


# ---------------------------------------------------------------------------
# Rollout buffer
# ---------------------------------------------------------------------------

class RolloutBuffer:
    def __init__(self, n_steps: int, obs_dim: int, device: torch.device):
        self.n_steps = n_steps
        self.device  = device

        self.obs      = torch.zeros(n_steps, obs_dim,  device=device)
        self.actions  = torch.zeros(n_steps,           device=device, dtype=torch.long)
        self.log_probs= torch.zeros(n_steps,           device=device)
        self.rewards  = torch.zeros(n_steps,           device=device)
        self.dones    = torch.zeros(n_steps,           device=device)
        self.values   = torch.zeros(n_steps,           device=device)
        self.ptr      = 0

    def add(self, obs, action, log_prob, reward, done, value):
        self.obs[self.ptr]       = obs
        self.actions[self.ptr]   = action
        self.log_probs[self.ptr] = log_prob
        self.rewards[self.ptr]   = reward
        self.dones[self.ptr]     = done
        self.values[self.ptr]    = value
        self.ptr += 1

    def full(self):
        return self.ptr >= self.n_steps

    def reset(self):
        self.ptr = 0

    def compute_returns(self, last_value: float, gamma: float, gae_lambda: float):
        """Generalised Advantage Estimation."""
        advantages = torch.zeros_like(self.rewards)
        last_gae   = 0.0
        for t in reversed(range(self.n_steps)):
            if t == self.n_steps - 1:
                next_non_terminal = 1.0 - self.dones[t].item()
                next_value        = last_value
            else:
                next_non_terminal = 1.0 - self.dones[t + 1].item()
                next_value        = self.values[t + 1].item()
            delta    = (self.rewards[t].item()
                        + gamma * next_value * next_non_terminal
                        - self.values[t].item())
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae
        returns = advantages + self.values
        return advantages, returns


# ---------------------------------------------------------------------------
# PPO Trainer
# ---------------------------------------------------------------------------

class PPOAgent:
    def __init__(
        self,
        obs_dim:      int   = 70,
        n_actions:    int   = 7,
        lr:           float = 3e-4,
        gamma:        float = 0.99,
        gae_lambda:   float = 0.95,
        clip_eps:     float = 0.2,
        entropy_coef: float = 0.01,
        value_coef:   float = 0.5,
        max_grad_norm:float = 0.5,
        n_steps:      int   = 2048,
        batch_size:   int   = 64,
        n_epochs:     int   = 10,
        hidden:       int   = 256,
        device:       str   = "auto",
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.gamma        = gamma
        self.gae_lambda   = gae_lambda
        self.clip_eps     = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef   = value_coef
        self.max_grad_norm= max_grad_norm
        self.n_steps      = n_steps
        self.batch_size   = batch_size
        self.n_epochs     = n_epochs

        self.policy    = ActorCritic(obs_dim, n_actions, hidden).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr, eps=1e-5)
        self.buffer    = RolloutBuffer(n_steps, obs_dim, self.device)

    # ------------------------------------------------------------------

    def select_action(self, obs: np.ndarray):
        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device)
            action, log_prob, _, value = self.policy.get_action_and_value(obs_t)
        return action.item(), log_prob.item(), value.item()

    def select_action_greedy(self, obs: np.ndarray) -> int:
        """Deterministic action for evaluation / play."""
        with torch.no_grad():
            obs_t  = torch.tensor(obs, dtype=torch.float32, device=self.device)
            logits, _ = self.policy(obs_t)
            return int(logits.argmax().item())

    # ------------------------------------------------------------------

    def update(self, last_value: float):
        advantages, returns = self.buffer.compute_returns(
            last_value, self.gamma, self.gae_lambda
        )
        # Normalise advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        obs_b       = self.buffer.obs
        actions_b   = self.buffer.actions
        old_lp_b    = self.buffer.log_probs
        returns_b   = returns
        values_b    = self.buffer.values

        total_loss_val = 0.0
        for _ in range(self.n_epochs):
            # Mini-batch indices
            idx = torch.randperm(self.n_steps, device=self.device)
            for start in range(0, self.n_steps, self.batch_size):
                mb = idx[start: start + self.batch_size]

                _, new_lp, entropy, new_val = self.policy.get_action_and_value(
                    obs_b[mb], actions_b[mb]
                )

                # Policy loss
                ratio      = torch.exp(new_lp - old_lp_b[mb])
                adv_mb     = advantages[mb]
                pg_loss1   = -adv_mb * ratio
                pg_loss2   = -adv_mb * torch.clamp(ratio, 1 - self.clip_eps,
                                                            1 + self.clip_eps)
                pg_loss    = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss (clipped)
                v_clipped  = (values_b[mb]
                              + torch.clamp(new_val - values_b[mb],
                                            -self.clip_eps, self.clip_eps))
                v_loss1    = (new_val    - returns_b[mb]).pow(2)
                v_loss2    = (v_clipped  - returns_b[mb]).pow(2)
                v_loss     = 0.5 * torch.max(v_loss1, v_loss2).mean()

                # Entropy
                entropy_loss = entropy.mean()

                loss = (pg_loss
                        + self.value_coef  * v_loss
                        - self.entropy_coef * entropy_loss)

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()
                total_loss_val += loss.item()

        self.buffer.reset()
        return total_loss_val

    # ------------------------------------------------------------------

    def save(self, path: str):
        torch.save({"policy": self.policy.state_dict(),
                    "optimizer": self.optimizer.state_dict()}, path)
        print(f"Saved checkpoint → {path}")

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(ckpt["policy"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        print(f"Loaded checkpoint ← {path}")
