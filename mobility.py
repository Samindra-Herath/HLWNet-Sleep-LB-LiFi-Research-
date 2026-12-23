# hlwnet_sleep_lb/mobility.py
import numpy as np
from config import SimConfig


class MobilityModel:
    """
    2D Random Waypoint indoor mobility with three modes:
      - 'constant'      : fixed walking speed
      - 'varying'       : new speed drawn in [v_min, v_max] at each waypoint
      - 'varying_pause' : varying speed + random sit/stop pauses (switches h_r)
    """

    def __init__(
        self,
        num_users: int,
        cfg: SimConfig,
        mode: str = "varying_pause",
        v_min: float = 0.5,
        v_max: float = 2.5,
        pause_prob: float = 0.35,
        pause_range_s: tuple[float, float] = (1.5, 4.0),
        wall_margin_m: float = 0.35,
        seed: int = 42,
    ):
        assert mode in {"constant", "varying", "varying_pause"}
        self.num_users = num_users
        self.cfg = cfg
        self.mode = mode
        self.v_min = v_min
        self.v_max = v_max
        self.pause_prob = pause_prob
        self.pause_range_s = pause_range_s
        self.margin = wall_margin_m
        self.rng = np.random.default_rng(seed)

        # Initial positions (U, 3) and waypoints (U, 2)
        xy = self._sample_points(num_users)
        z = np.full(num_users, cfg.room.ue_height_walk_m, dtype=float)
        self.pos = np.column_stack([xy, z])
        self.target = self._sample_points(num_users)

        # Speeds, headings, and pause state
        self.speed = self._sample_speeds(num_users)
        diff = self.target - self.pos[:, :2]
        self.heading = np.arctan2(diff[:, 1], diff[:, 0])
        self.is_paused = np.zeros(num_users, dtype=bool)
        self.pause_timer = np.zeros(num_users, dtype=float)

    def _sample_points(self, count: int) -> np.ndarray:
        x = self.rng.uniform(self.margin, self.cfg.room.width_m - self.margin, size=count)
        y = self.rng.uniform(self.margin, self.cfg.room.length_m - self.margin, size=count)
        return np.column_stack([x, y])

    def _sample_speeds(self, count: int) -> np.ndarray:
        if self.mode == "constant":
            return np.full(count, 0.5 * (self.v_min + self.v_max), dtype=float)
        return self.rng.uniform(self.v_min, self.v_max, size=count)

    def step(self, dt_s: float | None = None) -> np.ndarray:
        """Advance all users by dt_s (default 10 ms) in-place and return (U, 3) positions."""
        dt = self.cfg.dt_s if dt_s is None else dt_s

        # 1. Tick down pause timers
        paused_idx = np.where(self.is_paused)[0]
        if paused_idx.size > 0:
            self.pause_timer[paused_idx] -= dt
            woke = paused_idx[self.pause_timer[paused_idx] <= 0.0]
            if woke.size > 0:
                self.is_paused[woke] = False
                self.target[woke] = self._sample_points(woke.size)
                self.speed[woke] = self._sample_speeds(woke.size)
                self.pos[woke, 2] = self.cfg.room.ue_height_walk_m

        # 2. Move active users toward their current waypoint
        moving_idx = np.where(~self.is_paused)[0]
        if moving_idx.size > 0:
            vec = self.target[moving_idx] - self.pos[moving_idx, :2]
            dist = np.linalg.norm(vec, axis=1)
            step_dist = self.speed[moving_idx] * dt

            arrived_mask = dist <= step_dist
            continuing = moving_idx[~arrived_mask]
            arrived = moving_idx[arrived_mask]

            if continuing.size > 0:
                c_vec = self.target[continuing] - self.pos[continuing, :2]
                c_dist = np.linalg.norm(c_vec, axis=1, keepdims=True)
                self.pos[continuing, :2] += (c_vec / c_dist) * (self.speed[continuing] * dt)[:, None]
                self.heading[continuing] = np.arctan2(c_vec[:, 1], c_vec[:, 0])

            if arrived.size > 0:
                self.pos[arrived, :2] = self.target[arrived]
                for u in arrived:
                    if self.mode == "varying_pause" and self.rng.random() < self.pause_prob:
                        self.is_paused[u] = True
                        self.pause_timer[u] = self.rng.uniform(*self.pause_range_s)
                        self.pos[u, 2] = self.cfg.room.ue_height_sit_m
                    else:
                        self.target[u] = self._sample_points(1)[0]
                        self.speed[u] = self._sample_speeds(1)[0]
                        self.pos[u, 2] = self.cfg.room.ue_height_walk_m

        return self.pos