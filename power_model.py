"""
power_model.py
Decoupled LED illumination power, 4-tier LiFi communication sleep model,
transition penalties, Wi-Fi/backhaul/UE power, and HHO/VHO delay tracking.
"""
import config
from dataclasses import dataclass
from enum import IntEnum
import numpy as np

import config


class SleepTier(IntEnum):
    DOZE = 0
    LISTEN_CCA = 1
    REDUCED_CAP = 2
    FULL_ACTIVE = 3


@dataclass
class StepPowerBreakdown:
    """Instantaneous power breakdown (Watts) for a single physics tick."""
    p_illum: float
    p_comm: float
    p_trans: float
    p_wifi: float
    p_backhaul: float
    p_ue: float
    p_total: float
    n_flips: int


class PowerModel:
    """Computes total HLWNet system power with decoupled illumination and sleep tiers."""

    def __init__(self, n_lifi_aps: int = 16, dt: float = 0.01):
        self.n_lifi_aps = n_lifi_aps
        self.dt = dt

        # Fast NumPy lookup tables for vectorized per-tick evaluation
        self.comm_power_lut = np.array(
            [config.LIFI_COMM_POWER_W[t] for t in range(4)], dtype=np.float64
        )
        self.cap_factor_lut = np.array(
            [config.LIFI_TIER_CAPACITY_FACTOR[t] for t in range(4)], dtype=np.float64
        )
        self.trans_energy_mat = np.array(
            config.LIFI_TRANSITION_ENERGY_J, dtype=np.float64
        )

    def get_capacity_factors(self, ap_states: np.ndarray) -> np.ndarray:
        """Return per-AP downlink capacity scaling factor in [0.0, 1.0]."""
        return self.cap_factor_lut[ap_states]

    def compute_step_power(
        self,
        ap_states: np.ndarray,
        prev_ap_states: np.ndarray,
        lighting_mode: str,
        ue_associations: np.ndarray,
        wifi_utilization: float,
    ) -> StepPowerBreakdown:
        """
        Compute P_total(t) for one tick of duration self.dt.

        Parameters
        ----------
        ap_states : np.ndarray of shape (N_lifi,), dtype int
            Current sleep tier (0..3) for each LiFi AP.
        prev_ap_states : np.ndarray of shape (N_lifi,), dtype int
            Previous tick sleep tier (0..3) for each LiFi AP.
        lighting_mode : str
            One of {"daylight", "partial_dimming", "nighttime"}.
        ue_associations : np.ndarray of shape (U,), dtype int
            0..(N_lifi-1) for LiFi AP index, -1 for Wi-Fi AP, -2 for unserved/outage.
        wifi_utilization : float
            Fraction of Wi-Fi airtime currently utilized in [0.0, 1.0].
        """
        if lighting_mode not in config.ILLUM_POWER_W:
            raise ValueError(
                f"Unknown lighting_mode '{lighting_mode}'. "
                f"Expected one of {list(config.ILLUM_POWER_W.keys())}."
            )

        # 1. Decoupled LED illumination power (independent of comm sleep tier)
        p_illum = self.n_lifi_aps * config.ILLUM_POWER_W[lighting_mode]

        # 2. LiFi communication sleep-tier power
        p_comm = float(np.sum(self.comm_power_lut[ap_states]))

        # 3. Sleep-state transition energy converted to equivalent tick power
        e_trans = float(np.sum(self.trans_energy_mat[prev_ap_states, ap_states]))
        p_trans = e_trans / self.dt
        n_flips = int(np.sum(ap_states != prev_ap_states))

        # 4. Wi-Fi AP power
        n_wifi_ues = int(np.sum(ue_associations == -1))
        if n_wifi_ues == 0:
            p_wifi = config.WIFI_IDLE_POWER_W
        else:
            util = float(np.clip(wifi_utilization, 0.0, 1.0))
            p_wifi = config.WIFI_BASE_POWER_W + config.WIFI_DYNAMIC_POWER_W * util

        # 5. Backhaul power
        n_serving_lifi = int(np.sum(ap_states >= SleepTier.REDUCED_CAP))
        p_backhaul = (
            config.BACKHAUL_BASE_POWER_W
            + config.BACKHAUL_PER_ACTIVE_AP_W * n_serving_lifi
        )

        # 6. User equipment (UE) power
        n_lifi_ues = int(np.sum(ue_associations >= 0))
        n_outage_ues = int(np.sum(ue_associations == -2))
        p_ue = (
            n_lifi_ues * config.UE_LIFI_POWER_W
            + n_wifi_ues * config.UE_WIFI_POWER_W
            + n_outage_ues * config.UE_IDLE_POWER_W
        )

        p_total = p_illum + p_comm + p_trans + p_wifi + p_backhaul + p_ue

        return StepPowerBreakdown(
            p_illum=p_illum,
            p_comm=p_comm,
            p_trans=p_trans,
            p_wifi=p_wifi,
            p_backhaul=p_backhaul,
            p_ue=p_ue,
            p_total=p_total,
            n_flips=n_flips,
        )


class HandoverDelayTracker:
    """
    Tracks horizontal (LiFi-LiFi), vertical (LiFi-WiFi), and AP wake-up
    interruption delays across 10 ms physics ticks.
    """

    def __init__(
        self,
        n_users: int,
        n_lifi_aps: int = 16,
        dt: float = 0.01,
        rng: np.random.Generator | None = None,
        serial_wake_stacking: bool = False,
    ):
        self.n_users = n_users
        self.n_lifi_aps = n_lifi_aps
        self.dt = dt
        self.rng = rng if rng is not None else np.random.default_rng()
        self.serial_wake_stacking = bool(serial_wake_stacking)

        self.ue_ho_remaining_s = np.zeros(n_users, dtype=np.float64)
        self.ap_wakeup_remaining_s = np.zeros(n_lifi_aps, dtype=np.float64)

    def _sample_vho_delay(self) -> float:
        if not config.VHO_STOCHASTIC:
            return config.VHO_DELAY_MEAN_S
        # Truncated exponential around 500 ms mean (clipped to [100 ms, 1500 ms])
        return float(np.clip(self.rng.exponential(config.VHO_DELAY_MEAN_S), 0.1, 1.5))

    def apply_ap_transitions(
        self, prev_ap_states: np.ndarray, new_ap_states: np.ndarray
    ) -> None:
        """Start wake-up timers for LiFi APs stepping up into a serving tier."""
        changed = np.where(prev_ap_states != new_ap_states)[0]
        for ap_idx in changed:
            pair = (int(prev_ap_states[ap_idx]), int(new_ap_states[ap_idx]))
            delay = config.LIFI_WAKEUP_DELAY_S.get(pair, 0.0)
            if delay > 0.0:
                self.ap_wakeup_remaining_s[ap_idx] = max(
                    self.ap_wakeup_remaining_s[ap_idx], delay
                )

    def apply_ue_handovers(
        self, prev_assoc: np.ndarray, new_assoc: np.ndarray
    ) -> tuple[int, int]:
        """
        Detect HHO/VHO events and start per-UE interruption timers.

        Returns
        -------
        (n_hho, n_vho) : tuple[int, int]
            Count of horizontal and vertical handovers triggered on this step.
        """
        n_hho = 0
        n_vho = 0

        for u in range(self.n_users):
            old_ap = int(prev_assoc[u])
            new_ap = int(new_assoc[u])

            if old_ap == new_ap or old_ap == -2 or new_ap == -2:
                continue

            # Horizontal handover: LiFi AP -> different LiFi AP
            if old_ap >= 0 and new_ap >= 0:
                self.ue_ho_remaining_s[u] = max(
                    self.ue_ho_remaining_s[u], config.HHO_DELAY_S
                )
                n_hho += 1
            # Vertical handover: LiFi <-> Wi-Fi
            elif (old_ap >= 0 and new_ap == -1) or (old_ap == -1 and new_ap >= 0):
                self.ue_ho_remaining_s[u] = max(
                    self.ue_ho_remaining_s[u], self._sample_vho_delay()
                )
                n_vho += 1

        return n_hho, n_vho

    def get_interrupted_mask(self, ue_associations: np.ndarray) -> np.ndarray:
        """
        Return boolean mask of shape (U,) where True means the UE receives 0 Mbps
        on the current tick due to an active handover or target AP wake-up delay.
        """
        interrupted = self.ue_ho_remaining_s > 1e-12
        lifi_mask = ue_associations >= 0
        if np.any(lifi_mask):
            lifi_aps = ue_associations[lifi_mask]
            interrupted[lifi_mask] |= self.ap_wakeup_remaining_s[lifi_aps] > 1e-12
        return interrupted

    def advance_timers(self, ue_associations: np.ndarray | None = None) -> None:
        """
        Decrement active handover and wake-up timers by one physics tick.

        When serial_wake_stacking=True, a UE whose associated LiFi AP is still
        waking up (ap_wakeup_remaining_s[ap] > 0) pauses its handover countdown
        until the AP finishes waking, yielding serial blackout = T_wake + T_handover.
        """
        if self.serial_wake_stacking:
            if ue_associations is None:
                raise ValueError(
                    "ue_associations must be passed to advance_timers() when "
                    "serial_wake_stacking=True."
                )
            waking_ue = np.zeros(self.n_users, dtype=bool)
            lifi_mask = ue_associations >= 0
            if np.any(lifi_mask):
                waking_ue[lifi_mask] = (
                    self.ap_wakeup_remaining_s[ue_associations[lifi_mask]] > 1e-12
                )
            self.ue_ho_remaining_s = np.where(
                waking_ue,
                self.ue_ho_remaining_s,
                np.maximum(0.0, self.ue_ho_remaining_s - self.dt),
            )
        else:
            self.ue_ho_remaining_s = np.maximum(0.0, self.ue_ho_remaining_s - self.dt)
        self.ap_wakeup_remaining_s = np.maximum(
            0.0, self.ap_wakeup_remaining_s - self.dt
        )