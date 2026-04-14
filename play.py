"""
play.py  –  Watch the trained PPO agent play PushBlock
=======================================================
Usage:
    python play.py                                   # load best checkpoint
    python play.py --ckpt checkpoints/pushblock_final.pt
    python play.py --episodes 10 --no_render         # headless eval
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from env.push_block_env import PushBlockEnv
from agent.ppo_agent import PPOAgent


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt",       type=str, default="checkpoints/pushblock_best.pt")
    p.add_argument("--episodes",   type=int, default=5)
    p.add_argument("--max_steps",  type=int, default=1000)
    p.add_argument("--no_render",  action="store_true")

    # Float properties
    p.add_argument("--block_scale",      type=float, default=2.0)
    p.add_argument("--dynamic_friction", type=float, default=0.0)
    p.add_argument("--static_friction",  type=float, default=0.0)
    p.add_argument("--block_drag",       type=float, default=0.5)
    return p.parse_args()


def main():
    args  = parse_args()
    render_mode = None if args.no_render else "human"

    env = PushBlockEnv(
        block_scale=args.block_scale,
        dynamic_friction=args.dynamic_friction,
        static_friction=args.static_friction,
        block_drag=args.block_drag,
        render_mode=render_mode,
        max_steps=args.max_steps,
    )

    agent = PPOAgent(
        obs_dim=env.observation_space.shape[0],
        n_actions=int(env.action_space.n),
    )
    agent.load(args.ckpt)
    agent.policy.eval()

    total_rewards = []
    for ep in range(args.episodes):
        obs, _ = env.reset()
        ep_reward = 0.0
        done = False
        step = 0
        while not done:
            action = agent.select_action_greedy(obs)
            obs, r, terminated, truncated, _ = env.step(action)
            ep_reward += r
            done = terminated or truncated
            step += 1
        total_rewards.append(ep_reward)
        solved = ep_reward > 0.5   # got the +1 bonus
        print(f"Episode {ep + 1:3d} | Steps {step:4d} | "
              f"Reward {ep_reward:+.4f} | {'✓ SOLVED' if solved else '✗'}")

    print(f"\nMean reward over {args.episodes} episodes: {np.mean(total_rewards):.4f}")
    env.close()


if __name__ == "__main__":
    main()
