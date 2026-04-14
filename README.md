# PushBlock — PPO Agent

A self-contained implementation of the **PushBlock** environment and a
**Proximal Policy Optimisation (PPO)** agent that trains to solve it.

---

## Environment

| Property | Value |
|---|---|
| Observation space | 70 continuous floats (14 ray-casts × 5 features) |
| Action space | Discrete(7) — move ±X, ±Z, turn CW/CCW, do nothing |
| Step reward | −0.0025 |
| Goal reward | +1.0 (block touches goal) |
| Benchmark mean reward | 4.5 |

Each ray returns: `[hit_wall, hit_goal, hit_block, dist_norm, nothing]`.

### Float Properties

| Property | Default | Min | Max |
|---|---|---|---|
| `block_scale` | 2.0 | 0.5 | 4.0 |
| `dynamic_friction` | 0.0 | 0.0 | 1.0 |
| `static_friction` | 0.0 | 0.0 | 1.0 |
| `block_drag` | 0.5 | 0.0 | 2000.0 |

---

## Project Structure

```
pushblock/
├── env/
│   ├── __init__.py
│   └── push_block_env.py   # Gymnasium environment
├── agent/
│   ├── __init__.py
│   └── ppo_agent.py        # ActorCritic network + PPO trainer
├── config/
│   └── ppo_pushblock.yaml  # Hyper-parameter reference
├── train.py                # Training entry-point
├── play.py                 # Visualise / evaluate a checkpoint
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> `pygame` is optional — only needed if you want to render the environment.

### 2. Train

```bash
python train.py
```

Key flags:

```
--total_steps 1000000   total environment steps (default: 1 000 000)
--n_steps 2048          rollout length before each PPO update
--lr 3e-4               learning rate
--render                watch the agent train (requires pygame, slows training)
--block_scale 2.0       environment float property
```

Checkpoints are saved to `checkpoints/` and a CSV training log to `logs/`.

### 3. Watch the trained agent

```bash
python play.py                                      # uses best checkpoint
python play.py --ckpt checkpoints/pushblock_final.pt
python play.py --episodes 10 --no_render            # headless evaluation
```

---

## PPO Implementation Details

- **Network**: shared MLP backbone (256 → 256, LayerNorm + ReLU) with separate actor and critic heads.
- **Orthogonal initialisation** for all linear layers.
- **GAE** (Generalised Advantage Estimation, λ = 0.95).
- **Clipped surrogate objective** (ε = 0.2).
- **Value function clipping** to stabilise critic updates.
- **Entropy bonus** (coef = 0.01) to encourage exploration.
- **Gradient clipping** (max norm = 0.5).

---

## Tuning Tips

| Goal | Suggestion |
|---|---|
| Faster convergence | Increase `--n_steps` to 4096, add parallel envs |
| Higher final reward | Lower `--lr` to `1e-4` after ~500 k steps |
| Larger block harder | Increase `--block_drag` or `--static_friction` |
| Reproduce benchmark (4.5) | Run for ~2 M steps with default hypers |

---

## License

Bimireddy sanjana
