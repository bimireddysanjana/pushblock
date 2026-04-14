"""
train.py  –  Train the PPO agent on PushBlock
==============================================
Usage:
    python train.py                          # default settings
    python train.py --total_steps 2_000_000  # longer run
    python train.py --render                  # watch training (slow)

Outputs:
    checkpoints/pushblock_<step>.pt   – periodic checkpoints
    checkpoints/pushblock_best.pt     – best mean-reward checkpoint
    logs/train_log.csv                – per-update metrics
"""

import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

# Make local imports work regardless of working directory
sys.path.insert(0, os.path.dirname(__file__))
from env.push_block_env import PushBlockEnv
from agent.ppo_agent import PPOAgent


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Train PPO on PushBlock")

    # Environment
    p.add_argument("--block_scale",      type=float, default=2.0)
    p.add_argument("--dynamic_friction", type=float, default=0.0)
    p.add_argument("--static_friction",  type=float, default=0.0)
    p.add_argument("--block_drag",       type=float, default=0.5)
    p.add_argument("--max_steps",        type=int,   default=1000,
                   help="Max episode steps")

    # PPO hyper-parameters
    p.add_argument("--total_steps",  type=int,   default=1_000_000)
    p.add_argument("--n_steps",      type=int,   default=2048,
                   help="Steps collected before each PPO update")
    p.add_argument("--batch_size",   type=int,   default=64)
    p.add_argument("--n_epochs",     type=int,   default=10)
    p.add_argument("--lr",           type=float, default=3e-4)
    p.add_argument("--gamma",        type=float, default=0.99)
    p.add_argument("--gae_lambda",   type=float, default=0.95)
    p.add_argument("--clip_eps",     type=float, default=0.2)
    p.add_argument("--entropy_coef", type=float, default=0.01)
    p.add_argument("--value_coef",   type=float, default=0.5)
    p.add_argument("--hidden",       type=int,   default=256)

    # Misc
    p.add_argument("--seed",          type=int,  default=42)
    p.add_argument("--eval_interval", type=int,  default=10,
                   help="Evaluate every N updates")
    p.add_argument("--eval_episodes", type=int,  default=20)
    p.add_argument("--save_interval", type=int,  default=50,
                   help="Save checkpoint every N updates")
    p.add_argument("--render",   action="store_true",
                   help="Render the environment during training (requires pygame)")
    p.add_argument("--log_dir",  type=str,  default="logs")
    p.add_argument("--ckpt_dir", type=str,  default="checkpoints")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def evaluate(env: PushBlockEnv, agent: PPOAgent, n_episodes: int) -> float:
    rewards = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        ep_reward = 0.0
        done = False
        while not done:
            action = agent.select_action_greedy(obs)
            obs, r, terminated, truncated, _ = env.step(action)
            ep_reward += r
            done = terminated or truncated
        rewards.append(ep_reward)
    return float(np.mean(rewards))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    os.makedirs(args.log_dir,  exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    render_mode = "human" if args.render else None
    env = PushBlockEnv(
        block_scale=args.block_scale,
        dynamic_friction=args.dynamic_friction,
        static_friction=args.static_friction,
        block_drag=args.block_drag,
        render_mode=render_mode,
        max_steps=args.max_steps,
    )
    eval_env = PushBlockEnv(
        block_scale=args.block_scale,
        dynamic_friction=args.dynamic_friction,
        static_friction=args.static_friction,
        block_drag=args.block_drag,
        max_steps=args.max_steps,
    )

    agent = PPOAgent(
        obs_dim=env.observation_space.shape[0],
        n_actions=int(env.action_space.n),
        lr=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps,
        entropy_coef=args.entropy_coef,
        value_coef=args.value_coef,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        hidden=args.hidden,
    )

    print(f"Device : {agent.device}")
    print(f"Policy : {sum(p.numel() for p in agent.policy.parameters()):,} params")
    print(f"Target : {args.total_steps:,} env steps\n")

    # CSV logger
    log_path = os.path.join(args.log_dir, "train_log.csv")
    log_file = open(log_path, "w", newline="")
    writer   = csv.writer(log_file)
    writer.writerow(["update", "env_steps", "mean_reward", "loss", "elapsed_s"])

    obs, _ = env.reset(seed=args.seed)
    ep_reward  = 0.0
    ep_rewards = []

    best_mean  = -np.inf
    update_num = 0
    global_steps = 0
    t0 = time.time()

    while global_steps < args.total_steps:
        # ---- collect rollout ----
        for _ in range(args.n_steps):
            action, log_prob, value = agent.select_action(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            ep_reward += reward

            obs_t = torch.tensor(obs, dtype=torch.float32, device=agent.device)
            agent.buffer.add(obs_t, action, log_prob, reward, float(done), value)

            obs = next_obs
            global_steps += 1

            if done:
                ep_rewards.append(ep_reward)
                ep_reward = 0.0
                obs, _ = env.reset()

            if agent.buffer.full():
                break

        # ---- PPO update ----
        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32, device=agent.device)
            _, last_value = agent.policy(obs_t)
        loss = agent.update(last_value.item())
        update_num += 1

        # ---- Logging ----
        if ep_rewards:
            recent = float(np.mean(ep_rewards[-20:]))
        else:
            recent = 0.0

        elapsed = time.time() - t0

        if update_num % args.eval_interval == 0:
            eval_mean = evaluate(eval_env, agent, args.eval_episodes)
            print(
                f"Update {update_num:5d} | "
                f"Steps {global_steps:>10,} | "
                f"EvalReward {eval_mean:+.4f} | "
                f"TrainReward {recent:+.4f} | "
                f"Loss {loss:.4f} | "
                f"Elapsed {elapsed:.0f}s"
            )
            writer.writerow([update_num, global_steps, eval_mean, loss, f"{elapsed:.1f}"])
            log_file.flush()

            if eval_mean > best_mean:
                best_mean = eval_mean
                agent.save(os.path.join(args.ckpt_dir, "pushblock_best.pt"))
        else:
            print(
                f"Update {update_num:5d} | "
                f"Steps {global_steps:>10,} | "
                f"TrainReward {recent:+.4f} | "
                f"Loss {loss:.4f}",
                end="\r",
            )

        if update_num % args.save_interval == 0:
            ckpt = os.path.join(args.ckpt_dir, f"pushblock_{global_steps}.pt")
            agent.save(ckpt)

    # Final save
    agent.save(os.path.join(args.ckpt_dir, "pushblock_final.pt"))
    log_file.close()
    env.close()
    eval_env.close()
    print(f"\nTraining complete. Best eval reward: {best_mean:.4f}")
    print(f"Log saved → {log_path}")


if __name__ == "__main__":
    main()
