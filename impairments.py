# hlwnet_sleep_lb/impairments.py
import numpy as np
from config import SimConfig
from channel import ue_normal_from_angles


class ImpairmentModel:
    """
    Time-correlated 3D UE orientation (Soltani 2019 AR(1)) +
    2-state Markov optical link blockage per (AP, UE) pair.
    """

    def __init__(
        self,
        num_users: int,
        cfg: SimConfig,
        initial_heading: np.ndarray,
        enable_tilt: bool = True,
        enable_blockage: bool = True,
        seed: int = 123,
    ):
        self.num_users = num_users
        self.num_aps = cfg.room.num_lifi_aps
        self.cfg = cfg
        self.enable_tilt = enable_tilt
        self.enable_blockage = enable_blockage
        self.rng = np.random.default_rng(seed)

        # Initialize polar tilt (deg) and azimuth (facing user -> heading + pi)
        if enable_tilt:
            self.theta_deg = np.full(num_users, cfg.orientation.walk_mean_deg, dtype=float)
        else:
            self.theta_deg = np.zeros(num_users, dtype=float)
        self.omega_rad = (initial_heading + np.pi) % (2.0 * np.pi)

        # Initialize 2-state Markov blockage from steady-state distribution (1=unblocked, 0=blocked)
        lam = cfg.blockage.lambda_b
        t_bar = cfg.blockage.mean_blockage_dur_s
        if enable_blockage and lam > 0.0 and t_bar > 0.0:
            p_blocked_ss = (lam * t_bar) / (1.0 + lam * t_bar)
            self.blockage_mask = (self.rng.random((self.num_aps, num_users)) >= p_blocked_ss).astype(float)
        else:
            self.blockage_mask = np.ones((self.num_aps, num_users), dtype=float)

    def step(
        self,
        is_paused: np.ndarray,
        heading: np.ndarray,
        dt_s: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Advance orientation and blockage by dt_s.
        Returns:
          ue_normal     : (U, 3) unit normal vectors
          blockage_mask : (N, U) binary {0.0, 1.0} unblocked link indicator
        """
        dt = self.cfg.dt_s if dt_s is None else dt_s
        ori = self.cfg.orientation

        # 1. AR(1) polar tilt update: theta[n] = c0 + c1*theta[n-1] + w[n]
        if self.enable_tilt:
            for u in range(self.num_users):
                if is_paused[u]:
                    mean_deg, std_deg, tc = ori.sit_mean_deg, ori.sit_std_deg, ori.sit_coherence_s
                    c1 = 0.05 ** (dt / tc)
                    c0 = (1.0 - c1) * mean_deg
                    sigma_w = np.sqrt(max(1.0 - c1 ** 2, 0.0)) * std_deg
                    # Laplace innovation with variance sigma_w^2 -> scale b = sigma_w / sqrt(2)
                    w = self.rng.laplace(0.0, sigma_w / np.sqrt(2.0))
                else:
                    mean_deg, std_deg, tc = ori.walk_mean_deg, ori.walk_std_deg, ori.walk_coherence_s
                    c1 = 0.05 ** (dt / tc)
                    c0 = (1.0 - c1) * mean_deg
                    sigma_w = np.sqrt(max(1.0 - c1 ** 2, 0.0)) * std_deg
                    w = self.rng.normal(0.0, sigma_w)

                self.theta_deg[u] = np.clip(c0 + c1 * self.theta_deg[u] + w, 0.0, 89.0)

            # Smoothly align phone azimuth with walking direction + small wrist jitter
            target_omega = (heading + np.pi) % (2.0 * np.pi)
            delta = (target_omega - self.omega_rad + np.pi) % (2.0 * np.pi) - np.pi
            self.omega_rad = (self.omega_rad + 0.15 * delta + self.rng.normal(0.0, 0.02, self.num_users)) % (2.0 * np.pi)
        else:
            self.theta_deg[:] = 0.0

        # 2. 2-State Markov blockage update per (AP, UE) link
        lam = self.cfg.blockage.lambda_b
        t_bar = self.cfg.blockage.mean_blockage_dur_s
        if self.enable_blockage and lam > 0.0 and t_bar > 0.0:
            p_block = 1.0 - np.exp(-lam * dt)         # Unblocked (1) -> Blocked (0)
            p_unblock = 1.0 - np.exp(-dt / t_bar)     # Blocked (0) -> Unblocked (1)
            u_rand = self.rng.random((self.num_aps, self.num_users))
            self.blockage_mask = np.where(
                self.blockage_mask == 1.0,
                (u_rand >= p_block).astype(float),
                (u_rand < p_unblock).astype(float),
            )
        else:
            self.blockage_mask[:] = 1.0

        ue_normal = ue_normal_from_angles(np.deg2rad(self.theta_deg), self.omega_rad)
        return ue_normal, self.blockage_mask