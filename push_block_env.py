"""
PushBlock Environment
=====================
A 2D top-down simulation of the ML-Agents PushBlock task.

Observation space : 70 floats  (14 ray-casts × 5 values each)
  Each ray returns: [hit_wall, hit_goal, hit_block, distance, nothing]
Action space      : Discrete(7)
  0 = do nothing
  1 = move +X   2 = move -X
  3 = move +Z   4 = move -Z
  5 = turn CW   6 = turn CCW

Reward            : -0.0025 / step   +1.0 when block touches goal
"""

import numpy as np
import math
import gymnasium as gym
from gymnasium import spaces


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rot(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s], [s, c]])


def _seg_circle_intersect(ro, rd, center, radius):
    """
    Ray-circle intersection.
    ro : ray origin  (2,)
    rd : ray direction unit vector (2,)
    Returns t (distance) or None.
    """
    oc = ro - center
    b = 2.0 * np.dot(oc, rd)
    c = np.dot(oc, oc) - radius * radius
    disc = b * b - 4.0 * c
    if disc < 0:
        return None
    t = (-b - math.sqrt(disc)) / 2.0
    return t if t > 1e-4 else None


def _seg_aabb_intersect(ro, rd, lo, hi):
    """
    Ray-AABB intersection (2-D axis-aligned box).
    lo, hi : corners of the box.
    Returns t or None.
    """
    tmin, tmax = -np.inf, np.inf
    for i in range(2):
        if abs(rd[i]) < 1e-8:
            if ro[i] < lo[i] or ro[i] > hi[i]:
                return None
        else:
            t1 = (lo[i] - ro[i]) / rd[i]
            t2 = (hi[i] - ro[i]) / rd[i]
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return None
    t = tmin if tmin > 1e-4 else tmax
    return t if t > 1e-4 else None


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class PushBlockEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    # Arena half-extents
    ARENA_W = 10.0
    ARENA_H = 10.0

    # Agent / block radii
    AGENT_R = 0.5
    GOAL_R  = 1.0

    # Movement / turn speeds
    MOVE_SPEED  = 0.25
    TURN_SPEED  = math.radians(15)

    # Ray-cast
    N_RAYS      = 14
    RAY_LEN     = 20.0
    OBS_PER_RAY = 5   # [wall, goal, block, dist_norm, nothing]

    def __init__(
        self,
        block_scale: float    = 2.0,
        dynamic_friction: float = 0.0,
        static_friction: float  = 0.0,
        block_drag: float       = 0.5,
        render_mode: str | None = None,
        max_steps: int          = 1000,
    ):
        super().__init__()

        # Float properties
        self.block_scale      = np.clip(block_scale,      0.5,    4.0)
        self.dynamic_friction = np.clip(dynamic_friction, 0.0,    1.0)
        self.static_friction  = np.clip(static_friction,  0.0,    1.0)
        self.block_drag       = np.clip(block_drag,       0.0, 2000.0)
        self.max_steps        = max_steps
        self.render_mode      = render_mode

        obs_dim = self.N_RAYS * self.OBS_PER_RAY  # 70
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(7)

        # Internal state (initialised in reset)
        self.agent_pos    = np.zeros(2)
        self.agent_angle  = 0.0
        self.block_pos    = np.zeros(2)
        self.block_vel    = np.zeros(2)
        self.goal_pos     = np.zeros(2)
        self._step_count  = 0

        # Rendering
        self._viewer = None

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random

        half_w = self.ARENA_W - 1.5
        half_h = self.ARENA_H - 1.5

        def rand_pos():
            return rng.uniform([-half_w, -half_h], [half_w, half_h]).astype(np.float32)

        # Keep agent / block / goal well-separated
        while True:
            ap = rand_pos()
            bp = rand_pos()
            gp = rand_pos()
            if (np.linalg.norm(ap - bp) > 2.5 and
                    np.linalg.norm(bp - gp) > 3.0 and
                    np.linalg.norm(ap - gp) > 2.5):
                break

        self.agent_pos   = ap
        self.agent_angle = rng.uniform(0, 2 * math.pi)
        self.block_pos   = bp
        self.block_vel   = np.zeros(2, dtype=np.float32)
        self.goal_pos    = gp
        self._step_count = 0

        return self._get_obs(), {}

    def step(self, action: int):
        assert self.action_space.contains(action), f"Invalid action {action}"
        self._step_count += 1

        # --- Agent movement ---
        if action == 5:
            self.agent_angle -= self.TURN_SPEED
        elif action == 6:
            self.agent_angle += self.TURN_SPEED
        else:
            move_dirs = {
                1: np.array([ 1,  0], dtype=np.float32),
                2: np.array([-1,  0], dtype=np.float32),
                3: np.array([ 0,  1], dtype=np.float32),
                4: np.array([ 0, -1], dtype=np.float32),
            }
            if action in move_dirs:
                delta = _rot(self.agent_angle) @ move_dirs[action] * self.MOVE_SPEED
                new_pos = self.agent_pos + delta

                # Wall clamp
                new_pos = np.clip(
                    new_pos,
                    [-self.ARENA_W + self.AGENT_R, -self.ARENA_H + self.AGENT_R],
                    [ self.ARENA_W - self.AGENT_R,  self.ARENA_H - self.AGENT_R],
                )

                # Agent → block push
                half_bs = self.block_scale / 2.0
                block_lo = self.block_pos - half_bs
                block_hi = self.block_pos + half_bs

                # Simple AABB push: if agent would overlap block, push block
                if (block_lo[0] - self.AGENT_R < new_pos[0] < block_hi[0] + self.AGENT_R and
                        block_lo[1] - self.AGENT_R < new_pos[1] < block_hi[1] + self.AGENT_R):
                    push = delta / (np.linalg.norm(delta) + 1e-8)
                    self.block_vel += push * self.MOVE_SPEED

                self.agent_pos = new_pos

        # --- Block physics ---
        block_speed = np.linalg.norm(self.block_vel)
        # Friction
        friction = self.static_friction if block_speed < 0.01 else self.dynamic_friction
        drag_coef = 1.0 + self.block_drag * 0.001

        if block_speed > 0:
            friction_force = friction * 0.1
            new_speed = max(0.0, block_speed - friction_force)
            self.block_vel = (self.block_vel / block_speed) * new_speed / drag_coef

        self.block_pos = self.block_pos + self.block_vel

        # Block wall bounce
        half_bs = self.block_scale / 2.0
        for i in range(2):
            limit = (self.ARENA_W if i == 0 else self.ARENA_H) - half_bs
            if self.block_pos[i] < -limit:
                self.block_pos[i] = -limit
                self.block_vel[i] *= -0.5
            elif self.block_pos[i] > limit:
                self.block_pos[i] = limit
                self.block_vel[i] *= -0.5

        # --- Reward ---
        reward = -0.0025
        terminated = False

        dist_block_goal = np.linalg.norm(self.block_pos - self.goal_pos)
        if dist_block_goal < (self.GOAL_R + self.block_scale / 2.0):
            reward += 1.0
            terminated = True

        truncated = self._step_count >= self.max_steps

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), reward, terminated, truncated, {}

    # ------------------------------------------------------------------
    # Observations  (14 ray-casts × 5 features = 70)
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros(self.N_RAYS * self.OBS_PER_RAY, dtype=np.float32)
        half_bs = self.block_scale / 2.0

        angles = np.linspace(0, 2 * math.pi, self.N_RAYS, endpoint=False)
        for i, a in enumerate(angles):
            world_angle = self.agent_angle + a
            rd = np.array([math.cos(world_angle), math.sin(world_angle)], dtype=np.float32)
            ro = self.agent_pos.copy()

            best_t    = self.RAY_LEN
            hit_wall  = 0.0
            hit_goal  = 0.0
            hit_block = 0.0

            # Wall intersections (4 walls)
            walls = [
                (np.array([-self.ARENA_W, -self.ARENA_H]),
                 np.array([-self.ARENA_W,  self.ARENA_H])),
                (np.array([ self.ARENA_W, -self.ARENA_H]),
                 np.array([ self.ARENA_W,  self.ARENA_H])),
                (np.array([-self.ARENA_W, -self.ARENA_H]),
                 np.array([ self.ARENA_W, -self.ARENA_H])),
                (np.array([-self.ARENA_W,  self.ARENA_H]),
                 np.array([ self.ARENA_W,  self.ARENA_H])),
            ]
            wall_lo = np.array([-self.ARENA_W - 0.1, -self.ARENA_H - 0.1])
            wall_hi = np.array([ self.ARENA_W + 0.1,  self.ARENA_H + 0.1])

            # Wall (treat arena boundary as a box)
            t_wall = _seg_aabb_intersect(
                ro, rd,
                np.array([-self.ARENA_W, -self.ARENA_H]),
                np.array([ self.ARENA_W,  self.ARENA_H]),
            )
            if t_wall and t_wall < best_t:
                best_t   = t_wall
                hit_wall = 1.0

            # Goal (circle)
            t_goal = _seg_circle_intersect(ro, rd, self.goal_pos, self.GOAL_R)
            if t_goal and t_goal < best_t:
                best_t   = t_goal
                hit_wall = 0.0
                hit_goal = 1.0
                hit_block = 0.0

            # Block (AABB)
            t_block = _seg_aabb_intersect(
                ro, rd,
                self.block_pos - half_bs,
                self.block_pos + half_bs,
            )
            if t_block and t_block < best_t:
                best_t    = t_block
                hit_wall  = 0.0
                hit_goal  = 0.0
                hit_block = 1.0

            dist_norm = min(best_t / self.RAY_LEN, 1.0)
            nothing   = 1.0 if (hit_wall + hit_goal + hit_block) == 0.0 else 0.0

            base = i * self.OBS_PER_RAY
            obs[base]     = hit_wall
            obs[base + 1] = hit_goal
            obs[base + 2] = hit_block
            obs[base + 3] = dist_norm
            obs[base + 4] = nothing

        return obs

    # ------------------------------------------------------------------
    # Rendering  (requires pygame)
    # ------------------------------------------------------------------

    def render(self):
        try:
            import pygame
        except ImportError:
            print("Install pygame for rendering:  pip install pygame")
            return

        SCALE  = 40
        W = int(self.ARENA_W * 2 * SCALE)
        H = int(self.ARENA_H * 2 * SCALE)

        def w2s(pos):
            return (
                int((pos[0] + self.ARENA_W) * SCALE),
                int((self.ARENA_H - pos[1]) * SCALE),
            )

        if self._viewer is None:
            pygame.init()
            self._viewer = pygame.display.set_mode((W, H))
            pygame.display.set_caption("PushBlock")
            self._clock = pygame.time.Clock()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return

        surf = self._viewer
        surf.fill((30, 30, 30))

        # Goal
        pygame.draw.circle(surf, (0, 200, 0), w2s(self.goal_pos),
                           int(self.GOAL_R * SCALE))

        # Block
        half_bs = self.block_scale / 2.0
        bl = w2s(self.block_pos + np.array([-half_bs,  half_bs]))
        rect = pygame.Rect(bl[0], bl[1],
                           int(self.block_scale * SCALE),
                           int(self.block_scale * SCALE))
        pygame.draw.rect(surf, (200, 150, 50), rect)

        # Agent
        agent_screen = w2s(self.agent_pos)
        pygame.draw.circle(surf, (100, 150, 255), agent_screen,
                           int(self.AGENT_R * SCALE))
        # Facing direction
        fwd = np.array([math.cos(self.agent_angle), math.sin(self.agent_angle)])
        tip = w2s(self.agent_pos + fwd * self.AGENT_R * 1.5)
        pygame.draw.line(surf, (255, 255, 255), agent_screen, tip, 2)

        pygame.display.flip()
        self._clock.tick(self.metadata["render_fps"])

    def close(self):
        if self._viewer is not None:
            import pygame
            pygame.quit()
            self._viewer = None
