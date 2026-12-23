"""
metrics.py
Memory-efficient streaming accumulators for HLWNet AP-sleep load balancing.
"""
 
import numpy as np

import config
from power_model import StepPowerBreakdown


class StreamingMetrics:
    """Accumulates throughput, energy, fairness, outage, and stability metrics in O(U) RAM."""

    def __init__(
        self,
        n_users: int,
        n_lifi_aps: int = 16,
        dt: float = 0.01,
        min_rate_mbps: float | None = None,
    ):
        self.n_users = n_users
        self.n_lifi_aps = n_lifi_aps
        self.dt = dt
        self.min_rate_mbps = (
            config.MIN_USER_RATE_MBPS if min_rate_mbps is None else min_rate_mbps
        )

        self.total_ticks = 0

        # Throughput & offload accumulators
        self.user_bits = np.zeros(n_users, dtype=np.float64)
        self.lifi_bits = 0.0
        self.wifi_bits = 0.0
        self.wifi_user_ticks = 0
        self.outage_user_ticks = 0

        # Stability accumulators
        self.total_flips = 0
        self.total_hho = 0
        self.total_vho = 0
        self.wifi_cap_enforced_count = 0

        # Energy accumulators (Joules)
        self.e_illum = 0.0
        self.e_comm = 0.0
        self.e_trans = 0.0
        self.e_wifi = 0.0
        self.e_backhaul = 0.0
        self.e_ue = 0.0
        self.e_total = 0.0

    def update(
        self,
        delivered_rate_mbps: np.ndarray,
        ue_associations: np.ndarray,
        power: StepPowerBreakdown,
        n_hho: int = 0,
        n_vho: int = 0,
        wifi_cap_enforced: int = 0,
    ) -> None:
        """Record one physics tick of duration self.dt."""
        self.total_ticks += 1

        # Bits delivered per user during this tick
        bits_tick = delivered_rate_mbps * 1e6 * self.dt
        self.user_bits += bits_tick

        wifi_mask = ue_associations == -1
        lifi_mask = ue_associations >= 0
        self.wifi_bits += float(np.sum(bits_tick[wifi_mask]))
        self.lifi_bits += float(np.sum(bits_tick[lifi_mask]))
        self.wifi_user_ticks += int(np.sum(wifi_mask))

        # Outage ticks (user falls below minimum required throughput, incl. HO blackouts)
        self.outage_user_ticks += int(np.sum(delivered_rate_mbps < self.min_rate_mbps))

        # Stability counters
        self.total_flips += power.n_flips
        self.total_hho += n_hho
        self.total_vho += n_vho
        self.wifi_cap_enforced_count += int(wifi_cap_enforced)

        # Energy integration (Power in Watts * dt in seconds = Joules)
        self.e_illum += power.p_illum * self.dt
        self.e_comm += power.p_comm * self.dt
        self.e_trans += power.p_trans * self.dt
        self.e_wifi += power.p_wifi * self.dt
        self.e_backhaul += power.p_backhaul * self.dt
        self.e_ue += power.p_ue * self.dt
        self.e_total += power.p_total * self.dt

    @staticmethod
    def _jains_fairness(values: np.ndarray) -> float:
        denom = len(values) * float(np.sum(values ** 2))
        if denom <= 0.0:
            return 0.0
        return float((np.sum(values) ** 2) / denom)

    def summary(self) -> dict[str, float]:
        """Compute final summary dictionary suitable for CSV logging."""
        sim_time_s = self.total_ticks * self.dt
        if sim_time_s <= 0.0:
            raise RuntimeError("No ticks recorded in StreamingMetrics.")

        per_user_avg_mbps = (self.user_bits / sim_time_s) / 1e6
        total_bits = float(np.sum(self.user_bits))
        total_user_ticks = self.total_ticks * self.n_users

        ee_bits_per_joule = total_bits / self.e_total if self.e_total > 0.0 else 0.0
        wifi_traffic_pct = (
            100.0 * self.wifi_bits / total_bits if total_bits > 0.0 else 0.0
        )
        wifi_time_pct = 100.0 * self.wifi_user_ticks / total_user_ticks
        illum_share_pct = (
            100.0 * self.e_illum / self.e_total if self.e_total > 0.0 else 0.0
        )

        sim_time_min = sim_time_s / 60.0
        total_ho = self.total_hho + self.total_vho

        return {
            "sim_duration_s": sim_time_s,
            "energy_efficiency_bits_per_joule": ee_bits_per_joule,
            "energy_efficiency_mbits_per_joule": ee_bits_per_joule / 1e6,
            "avg_user_throughput_mbps": float(np.mean(per_user_avg_mbps)),
            "p5_user_throughput_mbps": float(np.percentile(per_user_avg_mbps, 5)),
            "jains_fairness_index": self._jains_fairness(per_user_avg_mbps),
            "outage_probability": self.outage_user_ticks / total_user_ticks,
            "sleep_flip_rate_per_min": self.total_flips / sim_time_min,
            "sleep_flip_rate_per_ap_min": (
                self.total_flips / (self.n_lifi_aps * sim_time_min)
            ),
            "handover_rate_per_s": total_ho / sim_time_s,
            "hho_count": float(self.total_hho),
            "vho_count": float(self.total_vho),
            "wifi_offload_time_ratio_pct": wifi_time_pct,
            "wifi_offload_traffic_ratio_pct": wifi_traffic_pct,
            "wifi_cap_enforced_count": float(self.wifi_cap_enforced_count),
            "total_energy_j": self.e_total,
            "illum_energy_j": self.e_illum,
            "comm_energy_j": self.e_comm,
            "trans_energy_j": self.e_trans,
            "wifi_energy_j": self.e_wifi,
            "backhaul_energy_j": self.e_backhaul,
            "ue_energy_j": self.e_ue,
            "illum_energy_share_pct": illum_share_pct,
        }