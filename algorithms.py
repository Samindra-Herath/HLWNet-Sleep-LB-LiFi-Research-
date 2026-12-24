"""
algorithms.py
AP-sleep and load-balancing controllers for the hlwnet_sleep_lb simulator:
  - Shared ProposedAssociator (EWMA SINR/rate smoothing, blockage-persistence
    ride-through, stricter VHO margins, and Wi-Fi airtime cap)
  - Vanilla & fair baselines:
      1. AlwaysOnBaseline             (Always-On & Always-On (+Prop. Assoc))
      2. RandomSleepBaseline          (Random-Sleep lower bound)
      3. BlockageBlindTrafficBaseline (Blockage-Blind half-cap & full-cap)
      4. GreedyEEBaseline             (Myopic centralized O(N^2) checks / O(N^3 U)
                                       work Greedy-EE & Greedy-EE (+Prop. Assoc + Guards))
  - Proposed controllers:
      5. HysteresisSleepLBController       (Proposed-Hyst, O(N * U))
      6. TabularQLearningSleepLBController (Proposed-QL, O(N * U), 243x4 Q-table)
"""

from collections import deque
from dataclasses import dataclass
import os
import numpy as np

import config
from power_model import PowerModel, SleepTier


@dataclass
class ControlDecision:
    """Output returned by any baseline controller at each control interval."""
    ap_states: np.ndarray        # shape (N_lifi,), dtype int (SleepTier 0..3)
    ue_associations: np.ndarray  # shape (U,), dtype int (0..N_lifi-1, -1=Wi-Fi, -2=Outage)
    checks_performed: int = 0    # Complexity counter (especially for Greedy O(N^2))
    wifi_cap_enforced: int = 0   # Count of Wi-Fi congestion-cap enforcement events this step


def compute_effective_rates(
    lifi_rate_full_mbps: np.ndarray,
    wifi_rate_single_mbps: np.ndarray,
    ap_states: np.ndarray,
    ue_associations: np.ndarray,
    power_model: PowerModel,
) -> tuple[np.ndarray, float]:
    """
    Compute per-UE delivered throughput (Mbps) under equal time-sharing
    per AP and return (delivered_rates_mbps, wifi_utilization).

    Parameters
    ----------
    lifi_rate_full_mbps : (N_lifi, U) array
        Full-active achievable LiFi rate from AP i to UE u (0 if blocked/out of FOV).
    wifi_rate_single_mbps : (U,) array
        Achievable Wi-Fi rate for UE u if it had 100% of Wi-Fi airtime.
    ap_states : (N_lifi,) int array
        SleepTier (0..3) for each LiFi AP.
    ue_associations : (U,) int array
        0..N_lifi-1 for LiFi AP, -1 for Wi-Fi, -2 for outage.
    """
    n_lifi, n_ues = lifi_rate_full_mbps.shape
    delivered = np.zeros(n_ues, dtype=np.float64)
    cap_factors = power_model.get_capacity_factors(ap_states)

    # LiFi AP equal time-sharing
    for ap_idx in range(n_lifi):
        if cap_factors[ap_idx] <= 0.0:
            continue
        users_on_ap = np.where(ue_associations == ap_idx)[0]
        n_on_ap = len(users_on_ap)
        if n_on_ap > 0:
            delivered[users_on_ap] = (
                cap_factors[ap_idx] * lifi_rate_full_mbps[ap_idx, users_on_ap] / n_on_ap
            )

    # Central Wi-Fi AP shared airtime
    wifi_users = np.where(ue_associations == -1)[0]
    n_wifi = len(wifi_users)
    if n_wifi > 0:
        delivered[wifi_users] = wifi_rate_single_mbps[wifi_users] / n_wifi
        # Airtime utilization ramps toward 1.0 as Wi-Fi load increases
        wifi_utilization = min(1.0, n_wifi / 4.0)
    else:
        wifi_utilization = 0.0

    return delivered, wifi_utilization


def associate_users_load_aware(
    lifi_sinr_db: np.ndarray,
    lifi_rate_full_mbps: np.ndarray,
    wifi_rate_single_mbps: np.ndarray,
    ap_states: np.ndarray,
    power_model: PowerModel,
    sinr_threshold_db: float = 20.0,
    prev_assoc: np.ndarray | None = None,
    ho_margin: float = 1.25,
) -> np.ndarray:
    """
    Standard HLWNet load-aware user association with basic ping-pong margin:
    1. Users with no valid serving LiFi link (>= sinr_threshold_db) fall back to Wi-Fi first.
    2. Remaining users pick the serving LiFi AP (or Wi-Fi) maximizing effective shared rate,
       staying on their previous valid link unless another AP beats it by > ho_margin.
    """
    n_lifi, n_ues = lifi_rate_full_mbps.shape
    cap_factors = power_model.get_capacity_factors(ap_states)
    serving_mask = cap_factors > 0.0

    assoc = np.full(n_ues, -1, dtype=int)
    lifi_load = np.zeros(n_lifi, dtype=int)

    # Pass 1: Mandatory Wi-Fi fallback for users with no valid serving LiFi AP
    valid_matrix = serving_mask[:, None] & (lifi_sinr_db >= sinr_threshold_db)
    has_lifi = np.any(valid_matrix, axis=0)
    wifi_load = int(np.sum(~has_lifi))

    # Pass 2: Assign LiFi-capable users (strongest optical SINR first)
    masked_sinr = np.where(valid_matrix, lifi_sinr_db, -np.inf)
    lifi_ues = np.where(has_lifi)[0]
    ue_order = lifi_ues[np.argsort(-np.max(masked_sinr[:, lifi_ues], axis=0))]

    for u in ue_order:
        valid_aps = np.where(valid_matrix[:, u])[0]
        prev_ap = int(prev_assoc[u]) if prev_assoc is not None else -2

        wifi_est = wifi_rate_single_mbps[u] / (wifi_load + 1)
        best_choice = -1
        best_rate = wifi_est

        for ap_idx in valid_aps:
            est_rate = (
                cap_factors[ap_idx]
                * lifi_rate_full_mbps[ap_idx, u]
                / (lifi_load[ap_idx] + 1)
            )
            if est_rate > best_rate:
                best_rate = est_rate
                best_choice = int(ap_idx)

        # Stay on current valid link unless the best alternative beats it by ho_margin
        if prev_ap >= 0 and valid_matrix[prev_ap, u]:
            stay_rate = (
                cap_factors[prev_ap]
                * lifi_rate_full_mbps[prev_ap, u]
                / (lifi_load[prev_ap] + 1)
            )
            if best_choice != prev_ap and best_rate <= ho_margin * stay_rate:
                best_choice = prev_ap
        elif prev_ap == -1:
            if best_choice != -1 and best_rate <= ho_margin * wifi_est:
                best_choice = -1

        assoc[u] = best_choice
        if best_choice >= 0:
            lifi_load[best_choice] += 1
        else:
            wifi_load += 1

    return assoc


class BaseSleepLBController:
    """Common interface for all Week 3 baselines and Week 4 proposed policies."""

    name: str = "base"

    def __init__(self, n_lifi_aps: int = 16, sinr_threshold_db: float = 20.0):
        self.n_lifi_aps = n_lifi_aps
        self.sinr_threshold_db = sinr_threshold_db

    def reset(self) -> None:
        """Reset any internal controller state before a new episode."""
        pass

    def decide(
        self,
        lifi_sinr_db: np.ndarray,
        lifi_rate_full_mbps: np.ndarray,
        wifi_rate_single_mbps: np.ndarray,
        prev_ap_states: np.ndarray,
        prev_assoc: np.ndarray,
        lighting_mode: str,
        power_model: PowerModel,
    ) -> ControlDecision:
        raise NotImplementedError


# =============================================================================
# SHARED ASSOCIATION ENGINE (MECHANISMS 1, 2 & 4 FROM PROPOSED CONTROLLERS)
# =============================================================================
class ProposedAssociator:
    """
    Shared orientation- and blockage-aware user association engine implementing
    Mechanisms 1, 2, and 4 using locked config.py parameters (including
    config.HYST_HO_MARGIN = 1.28 vs. vanilla baseline 1.25):
      - Mechanism 1: Sliding-window EWMA optical SINR smoothing + unblocked-
                     conditioned rate smoothing + per-link drop-streak tracking.
      - Mechanism 2: Blockage-persistence ride-through (0.40 s HHO / 0.60 s VHO).
      - Mechanism 4: Load-aware descending association with HHO hysteresis,
                     Wi-Fi offload penalty, VHO return gate, and Wi-Fi cap.

    Supports explicit pending-UE ordering:
      - order_by="smoothed_rate": matches Proposed-Hyst (default for fair baselines)
      - order_by="inst_sinr":     matches Proposed-QL (preserves exact parity)
    """

    def __init__(
        self,
        n_lifi_aps: int = 16,
        sinr_threshold_db: float = 20.0,
        control_interval_s: float | None = None,
        sinr_window_steps: int | None = None,
        sinr_ewma_alpha: float | None = None,
        sinr_clip_floor_db: float | None = None,
        hho_persist_s: float | None = None,
        vho_persist_s: float | None = None,
        wifi_util_cap: float | None = None,
        ho_margin: float | None = None,
        wifi_offload_penalty: float | None = None,
        vho_return_margin: float | None = None,
        vho_return_sinr_db: float | None = None,
        order_by: str = "smoothed_rate",
    ):
        if order_by not in {"smoothed_rate", "inst_sinr"}:
            raise ValueError(
                f"order_by must be 'smoothed_rate' or 'inst_sinr', got '{order_by}'"
            )
        self.n_lifi_aps = int(n_lifi_aps)
        self.sinr_threshold_db = float(sinr_threshold_db)
        self.control_interval_s = (
            config.CONTROL_INTERVAL_S
            if control_interval_s is None
            else float(control_interval_s)
        )
        self.sinr_window_steps = max(
            1,
            int(
                config.HYST_SINR_WINDOW_STEPS
                if sinr_window_steps is None
                else sinr_window_steps
            ),
        )
        self.sinr_ewma_alpha = float(
            config.HYST_SINR_EWMA_ALPHA
            if sinr_ewma_alpha is None
            else sinr_ewma_alpha
        )
        self.sinr_clip_floor_db = float(
            config.HYST_SINR_CLIP_FLOOR_DB
            if sinr_clip_floor_db is None
            else sinr_clip_floor_db
        )
        self.hho_persist_s = float(
            config.HYST_HHO_PERSIST_S if hho_persist_s is None else hho_persist_s
        )
        self.vho_persist_s = float(
            config.HYST_VHO_PERSIST_S if vho_persist_s is None else vho_persist_s
        )
        self.wifi_util_cap = float(
            config.HYST_WIFI_UTIL_CAP if wifi_util_cap is None else wifi_util_cap
        )
        self.ho_margin = float(
            config.HYST_HO_MARGIN if ho_margin is None else ho_margin
        )
        self.wifi_offload_penalty = float(
            config.HYST_WIFI_OFFLOAD_PENALTY
            if wifi_offload_penalty is None
            else wifi_offload_penalty
        )
        self.vho_return_margin = float(
            config.HYST_VHO_RETURN_MARGIN
            if vho_return_margin is None
            else vho_return_margin
        )
        self.vho_return_sinr_db = float(
            config.HYST_VHO_RETURN_SINR_DB
            if vho_return_sinr_db is None
            else vho_return_sinr_db
        )
        self.order_by = order_by
        self.reset()

    def reset(self) -> None:
        self.sinr_history: deque[np.ndarray] = deque(maxlen=self.sinr_window_steps)
        self.rate_history: deque[np.ndarray] = deque(maxlen=self.sinr_window_steps)
        self.link_drop_streak_s: np.ndarray | None = None
        self.blockage_ridethrough_count = 0
        self.wifi_cap_enforced_count = 0

    def update_sliding_window(
        self, lifi_sinr_db: np.ndarray, lifi_rate_full_mbps: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Mechanism 1: EWMA sliding-window SINR + unblocked-conditioned rate smoothing."""
        clipped_sinr = np.clip(lifi_sinr_db, self.sinr_clip_floor_db, 60.0)
        self.sinr_history.append(clipped_sinr)
        self.rate_history.append(lifi_rate_full_mbps.copy())

        k = len(self.sinr_history)
        if k == 1 or self.sinr_ewma_alpha >= 1.0:
            return clipped_sinr.copy(), lifi_rate_full_mbps.copy()

        exponents = np.arange(k - 1, -1, -1, dtype=np.float64)
        weights = (1.0 - self.sinr_ewma_alpha) ** exponents
        weights /= np.sum(weights)

        sinr_stack = np.stack(list(self.sinr_history), axis=0)
        smoothed_sinr = np.tensordot(weights, sinr_stack, axes=(0, 0))

        rate_stack = np.stack(list(self.rate_history), axis=0)
        valid_stack = (rate_stack > 0.0).astype(np.float64)
        w_3d = weights[:, None, None] * valid_stack
        w_sum = np.sum(w_3d, axis=0)
        cond_smoothed_rate = np.where(
            w_sum > 1e-9,
            np.sum(w_3d * rate_stack, axis=0) / np.maximum(w_sum, 1e-9),
            0.0,
        )
        return smoothed_sinr, cond_smoothed_rate

    def update_channel_state(
        self,
        lifi_sinr_db: np.ndarray,
        lifi_rate_full_mbps: np.ndarray,
        step_idx: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Advance drop streaks and sliding-window buffers once per control step.
        Returns (inst_valid, smoothed_sinr_db, cond_smoothed_rate, eff_full_rate).
        """
        n_lifi, n_ues = lifi_rate_full_mbps.shape
        inst_valid = lifi_sinr_db >= self.sinr_threshold_db

        if (
            step_idx == 0
            or self.link_drop_streak_s is None
            or self.link_drop_streak_s.shape != (n_lifi, n_ues)
        ):
            self.link_drop_streak_s = np.where(inst_valid, 0.0, self.vho_persist_s)
        else:
            self.link_drop_streak_s = np.where(
                inst_valid, 0.0, self.link_drop_streak_s + self.control_interval_s
            )

        smoothed_sinr_db, cond_smoothed_rate = self.update_sliding_window(
            lifi_sinr_db, lifi_rate_full_mbps
        )
        eff_full_rate = np.where(inst_valid, cond_smoothed_rate, 0.0)
        return inst_valid, smoothed_sinr_db, cond_smoothed_rate, eff_full_rate

    def should_ridethrough(
        self,
        u: int,
        prev_ap: int,
        serving_mask: np.ndarray,
        inst_valid: np.ndarray,
    ) -> bool:
        """Mechanism 2: Check whether UE u should hold its dropped serving LiFi AP."""
        if (
            prev_ap >= 0
            and serving_mask[prev_ap]
            and not inst_valid[prev_ap, u]
            and self.link_drop_streak_s is not None
        ):
            drop_s = float(self.link_drop_streak_s[prev_ap, u])
            alt_serving = bool(
                np.any(
                    serving_mask
                    & inst_valid[:, u]
                    & (np.arange(self.n_lifi_aps) != prev_ap)
                )
            )
            persist_thresh = (
                self.hho_persist_s if alt_serving else self.vho_persist_s
            )
            return drop_s < persist_thresh - 1e-9
        return False

    def choose_lifi_or_wifi(
        self,
        u: int,
        prev_ap: int,
        chosen_lifi_ap: int,
        chosen_lifi_rate: float,
        smoothed_sinr_db: np.ndarray,
        wifi_rate_single_mbps: np.ndarray,
        wifi_load: int,
        remaining_prev_wifi: int,
    ) -> tuple[int, int]:
        """
        Mechanism 4: Decide between chosen_lifi_ap and Wi-Fi (-1) using VHO
        hysteresis margins and the concurrent Wi-Fi airtime cap.
        Returns (final_choice, wifi_cap_enforced_inc).
        """
        max_wifi_users = max(1, int(np.floor(self.wifi_util_cap * 4.0 + 1e-9)))
        proj_wifi_users = wifi_load + remaining_prev_wifi + 1
        wifi_would_exceed_cap = proj_wifi_users > max_wifi_users
        wifi_est = wifi_rate_single_mbps[u] / max(proj_wifi_users, 1)
        cap_inc = 0

        if prev_ap == -1:
            if wifi_would_exceed_cap and chosen_lifi_ap >= 0:
                cap_inc = 1
                final_choice = chosen_lifi_ap
            elif (
                chosen_lifi_ap >= 0
                and smoothed_sinr_db[chosen_lifi_ap, u] >= self.vho_return_sinr_db
                and chosen_lifi_rate > self.vho_return_margin * wifi_est
            ):
                final_choice = chosen_lifi_ap
            else:
                final_choice = -1
        else:
            if chosen_lifi_ap >= 0:
                if (not wifi_would_exceed_cap) and (
                    wifi_est
                    > self.wifi_offload_penalty * self.ho_margin * chosen_lifi_rate
                ):
                    final_choice = -1
                else:
                    if wifi_would_exceed_cap and wifi_est > chosen_lifi_rate:
                        cap_inc = 1
                    final_choice = chosen_lifi_ap
            else:
                final_choice = -1

        return final_choice, cap_inc

    def peek_associate(
        self,
        lifi_sinr_db: np.ndarray,
        eff_full_rate: np.ndarray,
        smoothed_sinr_db: np.ndarray,
        inst_valid: np.ndarray,
        wifi_rate_single_mbps: np.ndarray,
        ap_states: np.ndarray,
        prev_assoc: np.ndarray,
        power_model: PowerModel,
        step_idx: int,
    ) -> tuple[np.ndarray, int, int, int]:
        """
        Side-effect-free user association for a candidate ap_states vector using
        the current step's already-updated channel state.
        Returns (assoc, checks_performed, ridethrough_inc, wifi_cap_inc).
        """
        n_lifi, n_ues = eff_full_rate.shape
        cap_factors = power_model.get_capacity_factors(ap_states)
        serving_mask = cap_factors > 0.0

        assoc = np.full(n_ues, -1, dtype=int)
        lifi_load = np.zeros(n_lifi, dtype=int)
        wifi_load = 0
        checks = n_lifi
        ridethrough_inc = 0
        wifi_cap_inc = 0

        pending_ues: list[int] = []
        for u in range(n_ues):
            prev_ap = int(prev_assoc[u]) if step_idx > 0 else -2

            if self.should_ridethrough(u, prev_ap, serving_mask, inst_valid):
                assoc[u] = prev_ap
                lifi_load[prev_ap] += 1
                ridethrough_inc += 1
                continue

            if not np.any(serving_mask & inst_valid[:, u]):
                assoc[u] = -1
                wifi_load += 1
            else:
                pending_ues.append(u)

        if pending_ues:
            pend_arr = np.array(pending_ues, dtype=int)
            valid_mat = serving_mask[:, None] & inst_valid
            if self.order_by == "inst_sinr":
                best_key = np.max(
                    np.where(valid_mat[:, pend_arr], lifi_sinr_db[:, pend_arr], -np.inf),
                    axis=0,
                )
            else:
                best_key = np.max(
                    np.where(valid_mat[:, pend_arr], eff_full_rate[:, pend_arr], -1.0),
                    axis=0,
                )
            ordered_pending = pend_arr[np.argsort(-best_key)]

            remaining_prev_wifi = int(
                np.sum((prev_assoc[ordered_pending] == -1) if step_idx > 0 else 0)
            )

            for u in ordered_pending:
                prev_ap = int(prev_assoc[u]) if step_idx > 0 else -2
                if prev_ap == -1:
                    remaining_prev_wifi = max(0, remaining_prev_wifi - 1)

                valid_aps = np.where(serving_mask & inst_valid[:, u])[0]
                checks += int(len(valid_aps))

                best_ap = -1
                best_rate = -1.0
                for ap_idx in valid_aps:
                    est = (
                        cap_factors[ap_idx]
                        * eff_full_rate[ap_idx, u]
                        / (lifi_load[ap_idx] + 1)
                    )
                    if est > best_rate:
                        best_rate = est
                        best_ap = int(ap_idx)

                if prev_ap >= 0 and prev_ap in valid_aps:
                    stay_rate = (
                        cap_factors[prev_ap]
                        * eff_full_rate[prev_ap, u]
                        / (lifi_load[prev_ap] + 1)
                    )
                    if best_ap != prev_ap and best_rate <= self.ho_margin * stay_rate:
                        best_ap = prev_ap
                        best_rate = stay_rate

                final_choice, cap_inc = self.choose_lifi_or_wifi(
                    u=u,
                    prev_ap=prev_ap,
                    chosen_lifi_ap=best_ap,
                    chosen_lifi_rate=best_rate,
                    smoothed_sinr_db=smoothed_sinr_db,
                    wifi_rate_single_mbps=wifi_rate_single_mbps,
                    wifi_load=wifi_load,
                    remaining_prev_wifi=remaining_prev_wifi,
                )
                wifi_cap_inc += cap_inc

                assoc[u] = final_choice
                if final_choice >= 0:
                    lifi_load[final_choice] += 1
                else:
                    wifi_load += 1

        return assoc, checks, ridethrough_inc, wifi_cap_inc

    def commit_counters(self, ridethrough_inc: int, wifi_cap_inc: int) -> None:
        self.blockage_ridethrough_count += int(ridethrough_inc)
        self.wifi_cap_enforced_count += int(wifi_cap_inc)

    def associate(
        self,
        lifi_sinr_db: np.ndarray,
        eff_full_rate: np.ndarray,
        smoothed_sinr_db: np.ndarray,
        inst_valid: np.ndarray,
        wifi_rate_single_mbps: np.ndarray,
        ap_states: np.ndarray,
        prev_assoc: np.ndarray,
        power_model: PowerModel,
        step_idx: int,
    ) -> tuple[np.ndarray, int, int]:
        """Run association and commit mechanism counters once for this step."""
        assoc, checks, rt_inc, wc_inc = self.peek_associate(
            lifi_sinr_db=lifi_sinr_db,
            eff_full_rate=eff_full_rate,
            smoothed_sinr_db=smoothed_sinr_db,
            inst_valid=inst_valid,
            wifi_rate_single_mbps=wifi_rate_single_mbps,
            ap_states=ap_states,
            prev_assoc=prev_assoc,
            power_model=power_model,
            step_idx=step_idx,
        )
        self.commit_counters(rt_inc, wc_inc)
        return assoc, checks, wc_inc


# =============================================================================
# BASELINE 1: ALWAYS-ON (NO SLEEP) HLWNET LOAD BALANCING
# =============================================================================
class AlwaysOnBaseline(BaseSleepLBController):
    name = "Always-On"

    def __init__(
        self,
        n_lifi_aps: int = 16,
        sinr_threshold_db: float = 20.0,
        use_blockage_ride_through: bool = False,
        use_proposed_assoc: bool = False,
        control_interval_s: float | None = None,
        hho_persist_s: float | None = None,
        vho_persist_s: float | None = None,
        name: str | None = None,
    ):
        super().__init__(n_lifi_aps=n_lifi_aps, sinr_threshold_db=sinr_threshold_db)
        self.use_blockage_ride_through = bool(use_blockage_ride_through)
        self.use_proposed_assoc = bool(use_proposed_assoc)
        if name is not None:
            self.name = name
        elif self.use_proposed_assoc:
            self.name = "Always-On (+Prop. Assoc)"
        self.control_interval_s = (
            config.CONTROL_INTERVAL_S
            if control_interval_s is None
            else float(control_interval_s)
        )
        self.hho_persist_s = float(
            config.HYST_HHO_PERSIST_S if hho_persist_s is None else hho_persist_s
        )
        self.vho_persist_s = float(
            config.HYST_VHO_PERSIST_S if vho_persist_s is None else vho_persist_s
        )
        self.associator: ProposedAssociator | None = (
            ProposedAssociator(
                n_lifi_aps=self.n_lifi_aps,
                sinr_threshold_db=self.sinr_threshold_db,
                control_interval_s=self.control_interval_s,
                hho_persist_s=self.hho_persist_s,
                vho_persist_s=self.vho_persist_s,
                order_by="smoothed_rate",
            )
            if self.use_proposed_assoc
            else None
        )
        self.reset()

    def reset(self) -> None:
        self.step_idx = 0
        self.link_drop_streak_s: np.ndarray | None = None
        self.blockage_ridethrough_count = 0
        self.wifi_cap_enforced_count = 0
        if self.associator is not None:
            self.associator.reset()

    def decide(
        self,
        lifi_sinr_db: np.ndarray,
        lifi_rate_full_mbps: np.ndarray,
        wifi_rate_single_mbps: np.ndarray,
        prev_ap_states: np.ndarray,
        prev_assoc: np.ndarray,
        lighting_mode: str,
        power_model: PowerModel,
    ) -> ControlDecision:
        ap_states = np.full(self.n_lifi_aps, SleepTier.FULL_ACTIVE, dtype=int)
        if self.use_proposed_assoc and self.associator is not None:
            inst_valid, smoothed_sinr_db, _, eff_full_rate = (
                self.associator.update_channel_state(
                    lifi_sinr_db, lifi_rate_full_mbps, step_idx=self.step_idx
                )
            )
            assoc, checks, wc_inc = self.associator.associate(
                lifi_sinr_db=lifi_sinr_db,
                eff_full_rate=eff_full_rate,
                smoothed_sinr_db=smoothed_sinr_db,
                inst_valid=inst_valid,
                wifi_rate_single_mbps=wifi_rate_single_mbps,
                ap_states=ap_states,
                prev_assoc=prev_assoc,
                power_model=power_model,
                step_idx=self.step_idx,
            )
            self.link_drop_streak_s = self.associator.link_drop_streak_s
            self.blockage_ridethrough_count = self.associator.blockage_ridethrough_count
            self.wifi_cap_enforced_count = self.associator.wifi_cap_enforced_count
            self.step_idx += 1
            return ControlDecision(
                ap_states=ap_states,
                ue_associations=assoc,
                checks_performed=checks,
                wifi_cap_enforced=wc_inc,
            )

        if not self.use_blockage_ride_through:
            assoc = associate_users_load_aware(
                lifi_sinr_db,
                lifi_rate_full_mbps,
                wifi_rate_single_mbps,
                ap_states,
                power_model,
                self.sinr_threshold_db,
                prev_assoc=prev_assoc,
            )
            self.step_idx += 1
            return ControlDecision(
                ap_states=ap_states, ue_associations=assoc, checks_performed=1
            )

        # Optional Week 5 ablation mode: apply identical blockage-persistence
        # ride-through hold timers (< hho_persist_s / < vho_persist_s) while
        # keeping all 16 LiFi APs strictly FULL_ACTIVE.
        n_lifi, n_ues = lifi_rate_full_mbps.shape
        inst_valid = lifi_sinr_db >= self.sinr_threshold_db
        cap_factors = power_model.get_capacity_factors(ap_states)

        if (
            self.step_idx == 0
            or self.link_drop_streak_s is None
            or self.link_drop_streak_s.shape != (n_lifi, n_ues)
        ):
            self.link_drop_streak_s = np.where(inst_valid, 0.0, self.vho_persist_s)
        else:
            self.link_drop_streak_s = np.where(
                inst_valid, 0.0, self.link_drop_streak_s + self.control_interval_s
            )

        assoc = np.full(n_ues, -1, dtype=int)
        lifi_load = np.zeros(n_lifi, dtype=int)
        wifi_load = 0
        pending_lifi_ues: list[int] = []

        for u in range(n_ues):
            prev_ap = int(prev_assoc[u]) if self.step_idx > 0 else -2
            if prev_ap >= 0 and not inst_valid[prev_ap, u]:
                drop_s = float(self.link_drop_streak_s[prev_ap, u])
                alt_active_lifi = bool(
                    np.any(inst_valid[:, u] & (np.arange(n_lifi) != prev_ap))
                )
                persist_thresh = (
                    self.hho_persist_s if alt_active_lifi else self.vho_persist_s
                )
                if drop_s < persist_thresh - 1e-9:
                    assoc[u] = prev_ap
                    lifi_load[prev_ap] += 1
                    self.blockage_ridethrough_count += 1
                    continue

            if not np.any(inst_valid[:, u]):
                assoc[u] = -1
                wifi_load += 1
            else:
                pending_lifi_ues.append(u)

        if pending_lifi_ues:
            pend_arr = np.array(pending_lifi_ues, dtype=int)
            masked_sinr = np.where(inst_valid, lifi_sinr_db, -np.inf)
            ue_order = pend_arr[np.argsort(-np.max(masked_sinr[:, pend_arr], axis=0))]
            ho_margin = 1.25

            for u in ue_order:
                valid_aps = np.where(inst_valid[:, u])[0]
                prev_ap = int(prev_assoc[u]) if self.step_idx > 0 else -2

                wifi_est = wifi_rate_single_mbps[u] / (wifi_load + 1)
                best_choice = -1
                best_rate = wifi_est

                for ap_idx in valid_aps:
                    est_rate = (
                        cap_factors[ap_idx]
                        * lifi_rate_full_mbps[ap_idx, u]
                        / (lifi_load[ap_idx] + 1)
                    )
                    if est_rate > best_rate:
                        best_rate = est_rate
                        best_choice = int(ap_idx)

                if prev_ap >= 0 and inst_valid[prev_ap, u]:
                    stay_rate = (
                        cap_factors[prev_ap]
                        * lifi_rate_full_mbps[prev_ap, u]
                        / (lifi_load[prev_ap] + 1)
                    )
                    if best_choice != prev_ap and best_rate <= ho_margin * stay_rate:
                        best_choice = prev_ap
                elif prev_ap == -1:
                    if best_choice != -1 and best_rate <= ho_margin * wifi_est:
                        best_choice = -1

                assoc[u] = best_choice
                if best_choice >= 0:
                    lifi_load[best_choice] += 1
                else:
                    wifi_load += 1

        self.step_idx += 1
        return ControlDecision(
            ap_states=ap_states, ue_associations=assoc, checks_performed=1
        )


# =============================================================================
# BASELINE 2: RANDOM AP-SLEEP (LOWER BOUND)
# =============================================================================
class RandomSleepBaseline(BaseSleepLBController):
    name = "Random-Sleep"

    def __init__(
        self,
        n_lifi_aps: int = 16,
        sinr_threshold_db: float = 20.0,
        sleep_prob: float = 0.5,
        seed: int = 42,
    ):
        super().__init__(n_lifi_aps, sinr_threshold_db)
        self.sleep_prob = sleep_prob
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def decide(
        self,
        lifi_sinr_db: np.ndarray,
        lifi_rate_full_mbps: np.ndarray,
        wifi_rate_single_mbps: np.ndarray,
        prev_ap_states: np.ndarray,
        prev_assoc: np.ndarray,
        lighting_mode: str,
        power_model: PowerModel,
    ) -> ControlDecision:
        # Count current users per AP from previous association
        ap_counts = np.array(
            [int(np.sum(prev_assoc == i)) for i in range(self.n_lifi_aps)], dtype=int
        )
        ap_states = np.full(self.n_lifi_aps, SleepTier.FULL_ACTIVE, dtype=int)

        # Randomly sleep idle or low-load (<= 1 UE) LiFi APs
        for i in range(self.n_lifi_aps):
            if ap_counts[i] <= 1:
                if self.rng.random() < self.sleep_prob:
                    ap_states[i] = int(
                        self.rng.choice([SleepTier.DOZE, SleepTier.LISTEN_CCA])
                    )
                else:
                    ap_states[i] = int(
                        self.rng.choice([SleepTier.REDUCED_CAP, SleepTier.FULL_ACTIVE])
                    )

        assoc = associate_users_load_aware(
            lifi_sinr_db,
            lifi_rate_full_mbps,
            wifi_rate_single_mbps,
            ap_states,
            power_model,
            self.sinr_threshold_db,
            prev_assoc=prev_assoc,
        )
        return ControlDecision(
            ap_states=ap_states,
            ue_associations=assoc,
            checks_performed=self.n_lifi_aps,
        )


# =============================================================================
# BASELINE 3: BLOCKAGE-BLIND TRAFFIC-BASED AP-SLEEP
# =============================================================================
class BlockageBlindTrafficBaseline(BaseSleepLBController):
    """
    Standard threshold/greedy controller reacting directly to instantaneous
    SINR and user counts with NO dwell timers and NO idle-grace hold.

    Supports three modes:
      - use_reduced_cap=True,  use_proposed_assoc=False : legacy half-cap variant
      - use_reduced_cap=False, use_proposed_assoc=False : full-cap variant (vanilla assoc)
      - use_reduced_cap=False, use_proposed_assoc=True  : full-cap + ProposedAssociator
        (differs from Proposed-Hyst ONLY in sleep policy: 0 UEs -> DOZE, >=1 UE -> FULL_ACTIVE,
        all APs remain association candidates, wake-up delay & energy still apply).
    """

    name = "Blockage-Blind"

    def __init__(
        self,
        n_lifi_aps: int = 16,
        sinr_threshold_db: float = 20.0,
        use_reduced_cap: bool = True,
        use_proposed_assoc: bool = False,
        control_interval_s: float | None = None,
        name: str | None = None,
    ):
        super().__init__(n_lifi_aps=n_lifi_aps, sinr_threshold_db=sinr_threshold_db)
        self.use_reduced_cap = bool(use_reduced_cap)
        self.use_proposed_assoc = bool(use_proposed_assoc)
        self.control_interval_s = (
            config.CONTROL_INTERVAL_S
            if control_interval_s is None
            else float(control_interval_s)
        )
        if name is not None:
            self.name = name
        elif self.use_proposed_assoc and not self.use_reduced_cap:
            self.name = "Blockage-Blind (full-cap, +Prop. Assoc)"
        elif self.use_proposed_assoc:
            self.name = "Blockage-Blind (half-cap, +Prop. Assoc)"
        elif not self.use_reduced_cap:
            self.name = "Blockage-Blind (full-cap)"

        self.associator: ProposedAssociator | None = (
            ProposedAssociator(
                n_lifi_aps=self.n_lifi_aps,
                sinr_threshold_db=self.sinr_threshold_db,
                control_interval_s=self.control_interval_s,
                order_by="smoothed_rate",
            )
            if self.use_proposed_assoc
            else None
        )
        self.reset()

    def reset(self) -> None:
        self.step_idx = 0
        self.blockage_ridethrough_count = 0
        self.wifi_cap_enforced_count = 0
        if self.associator is not None:
            self.associator.reset()

    def decide(
        self,
        lifi_sinr_db: np.ndarray,
        lifi_rate_full_mbps: np.ndarray,
        wifi_rate_single_mbps: np.ndarray,
        prev_ap_states: np.ndarray,
        prev_assoc: np.ndarray,
        lighting_mode: str,
        power_model: PowerModel,
    ) -> ControlDecision:
        all_active = np.full(self.n_lifi_aps, SleepTier.FULL_ACTIVE, dtype=int)

        if self.use_proposed_assoc and self.associator is not None:
            # Same association engine & ride-through as Proposed-Hyst; all 16 APs
            # remain candidate serving APs (no sleep-dwell wake locks).
            inst_valid, smoothed_sinr_db, _, eff_full_rate = (
                self.associator.update_channel_state(
                    lifi_sinr_db, lifi_rate_full_mbps, step_idx=self.step_idx
                )
            )
            assoc, checks, wc_inc = self.associator.associate(
                lifi_sinr_db=lifi_sinr_db,
                eff_full_rate=eff_full_rate,
                smoothed_sinr_db=smoothed_sinr_db,
                inst_valid=inst_valid,
                wifi_rate_single_mbps=wifi_rate_single_mbps,
                ap_states=all_active,
                prev_assoc=prev_assoc,
                power_model=power_model,
                step_idx=self.step_idx,
            )
            ap_states = np.full(self.n_lifi_aps, SleepTier.DOZE, dtype=int)
            for i in range(self.n_lifi_aps):
                ues = np.where(assoc == i)[0]
                if len(ues) == 0:
                    ap_states[i] = SleepTier.DOZE
                elif len(ues) == 1 and self.use_reduced_cap:
                    if 0.5 * lifi_rate_full_mbps[i, ues[0]] >= config.MIN_USER_RATE_MBPS:
                        ap_states[i] = SleepTier.REDUCED_CAP
                    else:
                        ap_states[i] = SleepTier.FULL_ACTIVE
                else:
                    ap_states[i] = SleepTier.FULL_ACTIVE

            self.blockage_ridethrough_count = self.associator.blockage_ridethrough_count
            self.wifi_cap_enforced_count = self.associator.wifi_cap_enforced_count
            self.step_idx += 1
            return ControlDecision(
                ap_states=ap_states,
                ue_associations=assoc,
                checks_performed=checks,
                wifi_cap_enforced=wc_inc,
            )

        # Step 1: Evaluate instantaneous demand assuming all APs could serve
        inst_assoc = associate_users_load_aware(
            lifi_sinr_db,
            lifi_rate_full_mbps,
            wifi_rate_single_mbps,
            all_active,
            power_model,
            self.sinr_threshold_db,
            prev_assoc=prev_assoc,
        )

        # Step 2: Immediately step APs purely from instantaneous UE counts
        #   0 UEs -> DOZE (causes thrashing during 0.2-1.0 s blockages/tilt dips)
        #   1 UE  -> REDUCED_CAP (if use_reduced_cap and 0.5*r >= min rate) else FULL_ACTIVE
        #  >=2 UEs -> FULL_ACTIVE
        ap_states = np.full(self.n_lifi_aps, SleepTier.DOZE, dtype=int)
        for i in range(self.n_lifi_aps):
            ues = np.where(inst_assoc == i)[0]
            if len(ues) == 0:
                ap_states[i] = SleepTier.DOZE
            elif len(ues) == 1 and self.use_reduced_cap:
                if 0.5 * lifi_rate_full_mbps[i, ues[0]] >= config.MIN_USER_RATE_MBPS:
                    ap_states[i] = SleepTier.REDUCED_CAP
                else:
                    ap_states[i] = SleepTier.FULL_ACTIVE
            else:
                ap_states[i] = SleepTier.FULL_ACTIVE

        # Re-check final association under chosen tiers
        final_assoc = associate_users_load_aware(
            lifi_sinr_db,
            lifi_rate_full_mbps,
            wifi_rate_single_mbps,
            ap_states,
            power_model,
            self.sinr_threshold_db,
            prev_assoc=prev_assoc,
        )
        self.step_idx += 1
        return ControlDecision(
            ap_states=ap_states,
            ue_associations=final_assoc,
            checks_performed=self.n_lifi_aps,
        )


# =============================================================================
# BASELINE 4: GREEDY EE-ORDERED AP-SLEEP (MYOPIC CENTRALIZED BASELINE)
# =============================================================================
class GreedyEEBaseline(BaseSleepLBController):
    """
    Myopic centralized greedy EE-ordered AP-sleep baseline (not an upper bound).
    Worst-case complexity per control tick: O(N^2) candidate checks (at most
    N*(N+1)/2 = 136 checks for N=16 APs) and O(N^3 * U) total association work.

    Amortizes one-off AP transition energy over CONTROL_INTERVAL_S (200 ms),
    matching Proposed-Hyst and Proposed-QL.

    When use_proposed_assoc_and_guards=True, equips Greedy-EE with the shared
    ProposedAssociator (order_by="smoothed_rate") plus identical minimum dwell
    timers (2.0 s wake / 1.2 s sleep) and strict 1.0 s empty-AP idle-grace
    (forbidding evicting users off a busy AP to bypass the idle timer).
    """

    name = "Greedy-EE"

    def __init__(
        self,
        n_lifi_aps: int = 16,
        sinr_threshold_db: float = 20.0,
        control_interval_s: float | None = None,
        use_proposed_assoc_and_guards: bool = False,
        ap_idle_persist_s: float | None = None,
        min_wake_dwell_s: float | None = None,
        min_sleep_dwell_s: float | None = None,
        name: str | None = None,
    ):
        super().__init__(n_lifi_aps=n_lifi_aps, sinr_threshold_db=sinr_threshold_db)
        self.control_interval_s = (
            config.CONTROL_INTERVAL_S
            if control_interval_s is None
            else float(control_interval_s)
        )
        self.use_proposed_assoc_and_guards = bool(use_proposed_assoc_and_guards)
        self.ap_idle_persist_s = float(
            config.HYST_AP_IDLE_PERSIST_S
            if ap_idle_persist_s is None
            else ap_idle_persist_s
        )
        self.min_wake_dwell_s = float(
            config.HYST_MIN_WAKE_DWELL_S
            if min_wake_dwell_s is None
            else min_wake_dwell_s
        )
        self.min_sleep_dwell_s = float(
            config.HYST_MIN_SLEEP_DWELL_S
            if min_sleep_dwell_s is None
            else min_sleep_dwell_s
        )
        if name is not None:
            self.name = name
        elif self.use_proposed_assoc_and_guards:
            self.name = "Greedy-EE (+Prop. Assoc + Guards)"

        self.associator: ProposedAssociator | None = (
            ProposedAssociator(
                n_lifi_aps=self.n_lifi_aps,
                sinr_threshold_db=self.sinr_threshold_db,
                control_interval_s=self.control_interval_s,
                order_by="smoothed_rate",
            )
            if self.use_proposed_assoc_and_guards
            else None
        )
        self.reset()

    def reset(self) -> None:
        self.step_idx = 0
        self.ap_idle_streak_s = np.zeros(self.n_lifi_aps, dtype=np.float64)
        init_dwell = max(self.min_wake_dwell_s, self.min_sleep_dwell_s) + 1.0
        self.ap_dwell_elapsed_s = np.full(
            self.n_lifi_aps, init_dwell, dtype=np.float64
        )
        self.sub_timer_flips_count = 0
        self.dwell_suppressed_sleep_count = 0
        self.dwell_suppressed_wake_count = 0
        self.blockage_ridethrough_count = 0
        self.wifi_cap_enforced_count = 0
        if self.associator is not None:
            self.associator.reset()

    def _compute_ctrl_ee_and_outage(
        self,
        lifi_rate_full_mbps: np.ndarray,
        wifi_rate_single_mbps: np.ndarray,
        cand_states: np.ndarray,
        assoc: np.ndarray,
        prev_ap_states: np.ndarray,
        lighting_mode: str,
        power_model: PowerModel,
    ) -> tuple[float, int]:
        rates_mbps, wifi_util = compute_effective_rates(
            lifi_rate_full_mbps, wifi_rate_single_mbps, cand_states, assoc, power_model
        )
        eff_prev = prev_ap_states if self.step_idx > 0 else cand_states
        p_break = power_model.compute_step_power(
            ap_states=cand_states,
            prev_ap_states=eff_prev,
            lighting_mode=lighting_mode,
            ue_associations=assoc,
            wifi_utilization=wifi_util,
        )
        # Amortize one-off transition energy over the full control interval (200 ms)
        ctrl_power_w = (
            (p_break.p_total - p_break.p_trans)
            + (p_break.p_trans * power_model.dt) / max(self.control_interval_s, 1e-6)
        )
        total_bps = float(np.sum(rates_mbps)) * 1e6
        ee = total_bps / ctrl_power_w if ctrl_power_w > 0.0 else 0.0
        n_outage = int(np.sum(rates_mbps < config.MIN_USER_RATE_MBPS))
        return ee, n_outage

    def _eval_ee_and_outage(
        self,
        lifi_sinr_db: np.ndarray,
        lifi_rate_full_mbps: np.ndarray,
        wifi_rate_single_mbps: np.ndarray,
        cand_states: np.ndarray,
        prev_ap_states: np.ndarray,
        prev_assoc: np.ndarray,
        lighting_mode: str,
        power_model: PowerModel,
    ) -> tuple[float, int, np.ndarray]:
        assoc = associate_users_load_aware(
            lifi_sinr_db,
            lifi_rate_full_mbps,
            wifi_rate_single_mbps,
            cand_states,
            power_model,
            self.sinr_threshold_db,
            prev_assoc=prev_assoc,
        )
        ee, n_outage = self._compute_ctrl_ee_and_outage(
            lifi_rate_full_mbps=lifi_rate_full_mbps,
            wifi_rate_single_mbps=wifi_rate_single_mbps,
            cand_states=cand_states,
            assoc=assoc,
            prev_ap_states=prev_ap_states,
            lighting_mode=lighting_mode,
            power_model=power_model,
        )
        return ee, n_outage, assoc

    def _decide_guarded(
        self,
        lifi_sinr_db: np.ndarray,
        lifi_rate_full_mbps: np.ndarray,
        wifi_rate_single_mbps: np.ndarray,
        prev_ap_states: np.ndarray,
        prev_assoc: np.ndarray,
        lighting_mode: str,
        power_model: PowerModel,
    ) -> ControlDecision:
        assert self.associator is not None
        n_lifi = self.n_lifi_aps
        dt_ctrl = self.control_interval_s

        if self.step_idx > 0:
            self.ap_dwell_elapsed_s += dt_ctrl

        # Advance channel smoothing & drop streaks exactly once per control step
        inst_valid, smoothed_sinr_db, _, eff_full_rate = (
            self.associator.update_channel_state(
                lifi_sinr_db, lifi_rate_full_mbps, step_idx=self.step_idx
            )
        )

        if self.step_idx == 0:
            prev_serving = np.zeros(n_lifi, dtype=bool)
            prev_sleeping = np.ones(n_lifi, dtype=bool)
            locked_awake = np.zeros(n_lifi, dtype=bool)
            locked_asleep = np.zeros(n_lifi, dtype=bool)
        else:
            prev_serving = prev_ap_states >= SleepTier.REDUCED_CAP
            prev_sleeping = ~prev_serving
            locked_awake = prev_serving & (
                self.ap_dwell_elapsed_s < self.min_wake_dwell_s - 1e-9
            )
            locked_asleep = prev_sleeping & (
                self.ap_dwell_elapsed_s < self.min_sleep_dwell_s - 1e-9
            )

        def eval_cand(
            cand_states: np.ndarray,
        ) -> tuple[float, int, np.ndarray, int, int, np.ndarray]:
            states_eval = cand_states.copy()
            assoc_c, _, rt_c, wc_c = self.associator.peek_associate(
                lifi_sinr_db=lifi_sinr_db,
                eff_full_rate=eff_full_rate,
                smoothed_sinr_db=smoothed_sinr_db,
                inst_valid=inst_valid,
                wifi_rate_single_mbps=wifi_rate_single_mbps,
                ap_states=states_eval,
                prev_assoc=prev_assoc,
                power_model=power_model,
                step_idx=self.step_idx,
            )
            # Immediate multi-UE load promotion REDUCED_CAP -> FULL_ACTIVE for locked_awake APs
            if self.step_idx > 0 and np.any(locked_awake):
                loads_c = np.bincount(assoc_c[assoc_c >= 0], minlength=n_lifi)
                promo = (
                    locked_awake
                    & (states_eval == SleepTier.REDUCED_CAP)
                    & (loads_c >= 2)
                )
                if np.any(promo):
                    states_eval[promo] = SleepTier.FULL_ACTIVE
                    assoc_c, _, rt_c, wc_c = self.associator.peek_associate(
                        lifi_sinr_db=lifi_sinr_db,
                        eff_full_rate=eff_full_rate,
                        smoothed_sinr_db=smoothed_sinr_db,
                        inst_valid=inst_valid,
                        wifi_rate_single_mbps=wifi_rate_single_mbps,
                        ap_states=states_eval,
                        prev_assoc=prev_assoc,
                        power_model=power_model,
                        step_idx=self.step_idx,
                    )
            ee_c, out_c = self._compute_ctrl_ee_and_outage(
                lifi_rate_full_mbps=lifi_rate_full_mbps,
                wifi_rate_single_mbps=wifi_rate_single_mbps,
                cand_states=states_eval,
                assoc=assoc_c,
                prev_ap_states=prev_ap_states,
                lighting_mode=lighting_mode,
                power_model=power_model,
            )
            return ee_c, out_c, assoc_c, rt_c, wc_c, states_eval

        # Initial candidate vector: lock dwell-constrained APs to prev_ap_states;
        # initialize unlocked APs to FULL_ACTIVE for greedy step-down search.
        best_states = np.full(n_lifi, SleepTier.FULL_ACTIVE, dtype=int)
        remaining: list[int] = []
        for i in range(n_lifi):
            if locked_asleep[i]:
                best_states[i] = int(prev_ap_states[i])
                if np.any(inst_valid[i, :]):
                    self.dwell_suppressed_wake_count += 1
            elif locked_awake[i]:
                best_states[i] = int(prev_ap_states[i])
            else:
                remaining.append(i)

        best_ee, base_outages, best_assoc, best_rt, best_wc, best_states = eval_cand(
            best_states
        )

        # Hold any unlocked empty prev_serving AP at prev_ap_states if its
        # prospective idle duration (including this step) has not yet reached
        # ap_idle_persist_s (1.0 s = 5 consecutive empty 200 ms steps).
        if self.step_idx > 0:
            init_loads = np.bincount(best_assoc[best_assoc >= 0], minlength=n_lifi)
            pinned_idle_hold = False
            next_remaining: list[int] = []
            for ap_idx in remaining:
                if prev_serving[ap_idx] and init_loads[ap_idx] == 0:
                    prospective_idle_s = self.ap_idle_streak_s[ap_idx] + dt_ctrl
                    if prospective_idle_s < self.ap_idle_persist_s - 1e-9:
                        best_states[ap_idx] = int(prev_ap_states[ap_idx])
                        self.dwell_suppressed_sleep_count += 1
                        pinned_idle_hold = True
                        continue
                next_remaining.append(ap_idx)
            remaining = next_remaining
            if pinned_idle_hold:
                best_ee, base_outages, best_assoc, best_rt, best_wc, best_states = (
                    eval_cand(best_states)
                )

        checks = 0
        while remaining:
            curr_loads = np.bincount(best_assoc[best_assoc >= 0], minlength=n_lifi)
            round_best_ap = None
            round_best_states = None
            round_best_ee = best_ee
            round_best_assoc = best_assoc
            round_best_rt = best_rt
            round_best_wc = best_wc

            for ap_idx in remaining:
                if self.step_idx == 0 or prev_sleeping[ap_idx]:
                    # Initial placement or keeping an unlocked sleeping AP asleep
                    allow_doze = True
                    allow_red = True
                else:
                    # Unlocked prev_serving AP:
                    # Busy APs (curr_loads >= 1) are NOT idle and cannot jump to DOZE
                    # by evicting their users to bypass the 1.0 s idle grace.
                    if curr_loads[ap_idx] >= 2:
                        allow_doze = False
                        allow_red = False
                    elif curr_loads[ap_idx] == 1:
                        allow_doze = False
                        allow_red = True
                    else:
                        prospective_idle_s = self.ap_idle_streak_s[ap_idx] + dt_ctrl
                        if prospective_idle_s >= self.ap_idle_persist_s - 1e-9:
                            allow_doze = True
                            allow_red = True
                        else:
                            allow_doze = False
                            allow_red = False

                if not (allow_doze or allow_red):
                    continue

                checks += 1
                improved_with_doze = False
                if allow_doze:
                    cand_doze = best_states.copy()
                    cand_doze[ap_idx] = SleepTier.DOZE
                    ee_d, out_d, assoc_d, rt_d, wc_d, states_d = eval_cand(cand_doze)
                    if out_d <= base_outages and ee_d > round_best_ee:
                        round_best_ee = ee_d
                        round_best_ap = ap_idx
                        round_best_states = states_d
                        round_best_assoc = assoc_d
                        round_best_rt = rt_d
                        round_best_wc = wc_d
                        improved_with_doze = True

                if allow_red and not improved_with_doze:
                    cand_red = best_states.copy()
                    cand_red[ap_idx] = SleepTier.REDUCED_CAP
                    ee_r, out_r, assoc_r, rt_r, wc_r, states_r = eval_cand(cand_red)
                    if out_r <= base_outages and ee_r > round_best_ee:
                        round_best_ee = ee_r
                        round_best_ap = ap_idx
                        round_best_states = states_r
                        round_best_assoc = assoc_r
                        round_best_rt = rt_r
                        round_best_wc = wc_r

            if round_best_ap is None or round_best_states is None:
                break

            best_states = round_best_states
            best_ee = round_best_ee
            best_assoc = round_best_assoc
            best_rt = round_best_rt
            best_wc = round_best_wc
            remaining.remove(round_best_ap)

        # Commit association counters once for the chosen decision
        self.associator.commit_counters(best_rt, best_wc)
        self.blockage_ridethrough_count = self.associator.blockage_ridethrough_count
        self.wifi_cap_enforced_count = self.associator.wifi_cap_enforced_count

        # Update idle streaks from final committed associations
        final_loads = np.bincount(best_assoc[best_assoc >= 0], minlength=n_lifi)
        for i in range(n_lifi):
            if final_loads[i] > 0:
                self.ap_idle_streak_s[i] = 0.0
            else:
                self.ap_idle_streak_s[i] += dt_ctrl

        # Reset dwell timers on transitions and verify zero sub-timer flips invariant
        if self.step_idx > 0:
            flipped_aps = np.where(best_states != prev_ap_states)[0]
            for ap_idx in flipped_aps:
                prev_t = int(prev_ap_states[ap_idx])
                new_t = int(best_states[ap_idx])
                is_load_promotion = (
                    prev_t == SleepTier.REDUCED_CAP
                    and new_t == SleepTier.FULL_ACTIVE
                    and final_loads[ap_idx] >= 2
                )
                if not is_load_promotion:
                    req_dwell = (
                        self.min_wake_dwell_s
                        if prev_t >= SleepTier.REDUCED_CAP
                        else self.min_sleep_dwell_s
                    )
                    if self.ap_dwell_elapsed_s[ap_idx] < req_dwell - 1e-9:
                        self.sub_timer_flips_count += 1
                self.ap_dwell_elapsed_s[ap_idx] = 0.0
        else:
            self.ap_dwell_elapsed_s[:] = (
                max(self.min_wake_dwell_s, self.min_sleep_dwell_s) + 1.0
            )

        self.step_idx += 1
        return ControlDecision(
            ap_states=best_states,
            ue_associations=best_assoc,
            checks_performed=checks,
            wifi_cap_enforced=best_wc,
        )

    def decide(
        self,
        lifi_sinr_db: np.ndarray,
        lifi_rate_full_mbps: np.ndarray,
        wifi_rate_single_mbps: np.ndarray,
        prev_ap_states: np.ndarray,
        prev_assoc: np.ndarray,
        lighting_mode: str,
        power_model: PowerModel,
    ) -> ControlDecision:
        if self.use_proposed_assoc_and_guards:
            return self._decide_guarded(
                lifi_sinr_db=lifi_sinr_db,
                lifi_rate_full_mbps=lifi_rate_full_mbps,
                wifi_rate_single_mbps=wifi_rate_single_mbps,
                prev_ap_states=prev_ap_states,
                prev_assoc=prev_assoc,
                lighting_mode=lighting_mode,
                power_model=power_model,
            )

        # Start from all LiFi APs FULL_ACTIVE
        best_states = np.full(self.n_lifi_aps, SleepTier.FULL_ACTIVE, dtype=int)
        best_ee, base_outages, best_assoc = self._eval_ee_and_outage(
            lifi_sinr_db,
            lifi_rate_full_mbps,
            wifi_rate_single_mbps,
            best_states,
            prev_ap_states,
            prev_assoc,
            lighting_mode,
            power_model,
        )

        # Remaining active AP candidates (each outer round locks at least 1 AP)
        remaining = list(range(self.n_lifi_aps))
        checks = 0

        while remaining:
            round_best_ap = None
            round_best_tier = None
            round_best_ee = best_ee
            round_best_assoc = best_assoc

            for ap_idx in remaining:
                checks += 1
                # Choose target tier: DOZE if AP is idle or all its UEs can offload;
                # try DOZE first, falling back to REDUCED_CAP if DOZE hurts outage
                cand_doze = best_states.copy()
                cand_doze[ap_idx] = SleepTier.DOZE
                ee_d, out_d, assoc_d = self._eval_ee_and_outage(
                    lifi_sinr_db,
                    lifi_rate_full_mbps,
                    wifi_rate_single_mbps,
                    cand_doze,
                    prev_ap_states,
                    prev_assoc,
                    lighting_mode,
                    power_model,
                )

                if out_d <= base_outages and ee_d > round_best_ee:
                    round_best_ee = ee_d
                    round_best_ap = ap_idx
                    round_best_tier = SleepTier.DOZE
                    round_best_assoc = assoc_d
                else:
                    # Try stepping down gently to REDUCED_CAP instead
                    cand_red = best_states.copy()
                    cand_red[ap_idx] = SleepTier.REDUCED_CAP
                    ee_r, out_r, assoc_r = self._eval_ee_and_outage(
                        lifi_sinr_db,
                        lifi_rate_full_mbps,
                        wifi_rate_single_mbps,
                        cand_red,
                        prev_ap_states,
                        prev_assoc,
                        lighting_mode,
                        power_model,
                    )
                    if out_r <= base_outages and ee_r > round_best_ee:
                        round_best_ee = ee_r
                        round_best_ap = ap_idx
                        round_best_tier = SleepTier.REDUCED_CAP
                        round_best_assoc = assoc_r

            if round_best_ap is None:
                # No single AP step-down improves EE without adding outage
                break

            best_states[round_best_ap] = round_best_tier
            best_ee = round_best_ee
            best_assoc = round_best_assoc
            remaining.remove(round_best_ap)

        self.step_idx += 1
        return ControlDecision(
            ap_states=best_states,
            ue_associations=best_assoc,
            checks_performed=checks,
        )


def get_week3_baselines(n_lifi_aps: int = 16, seed: int = 42) -> list[BaseSleepLBController]:
    """Convenience factory returning all 4 Week 3 comparison baselines."""
    return [
        AlwaysOnBaseline(n_lifi_aps=n_lifi_aps),
        RandomSleepBaseline(n_lifi_aps=n_lifi_aps, seed=seed),
        BlockageBlindTrafficBaseline(n_lifi_aps=n_lifi_aps),
        GreedyEEBaseline(n_lifi_aps=n_lifi_aps),
    ]


# =============================================================================
# WEEK 4 PROPOSED: ORIENTATION- & BLOCKAGE-AWARE HYSTERESIS AP-SLEEP LB
# =============================================================================
class HysteresisSleepLBController(BaseSleepLBController):
    """
    Lightweight O(N * U) Orientation- and Blockage-Aware Hysteresis AP-Sleep
    Load-Balancing Controller incorporating four coupled mechanisms:
      1. Sliding-window optical SINR & unblocked-conditioned rate smoothing
         (filters AR(1) tilt jitter without penalizing newly recovered links).
      2. Blockage-persistence estimation (rides through short transient optical
         drops before triggering 200 ms HHO, 500 ms VHO, or AP sleep).
      3. Minimum AP sleep/wake dwell (hold) timers (eliminates sub-timer flips).
      4. Wi-Fi congestion-aware load-balancing check (enforces airtime cap).

    Note on transition-energy sensitivity (Phase 2.1 audit):
      This controller intentionally tracks achieved system EE via an EWMA
      (`self.running_sys_ee`) using control-interval amortized power
      `ctrl_power_w = (p_total - p_trans) + (p_trans * dt) / T_ctrl` to gate
      marginal-EE AP wakes and FULL_ACTIVE -> REDUCED_CAP transitions. Because
      `p_trans` scales with `power_model.trans_energy_mat`, scaling transition
      energy in Diagnostic B slightly lowers `ref_sys_ee` in Daylight (~0.2%
      throughput shift from 1x to 50x), making Proposed-Hyst mildly cost-aware
      in Daylight (and constant in Nighttime where illumination dominates).
      Switching-cost break-even k* for Proposed-Hyst is therefore computed via
      empirical grid interpolation (with the 1x analytical k* labelled approximate).
    """

    name = "Proposed-Hyst"

    def __init__(
        self,
        n_lifi_aps: int = 16,
        sinr_threshold_db: float = 20.0,
        control_interval_s: float | None = None,
        sinr_window_steps: int | None = None,
        sinr_ewma_alpha: float | None = None,
        sinr_clip_floor_db: float | None = None,
        hho_persist_s: float | None = None,
        vho_persist_s: float | None = None,
        ap_idle_persist_s: float | None = None,
        min_wake_dwell_s: float | None = None,
        min_sleep_dwell_s: float | None = None,
        wifi_util_cap: float | None = None,
        ho_margin: float | None = None,
        wake_gain_factor: float | None = None,
        wifi_offload_penalty: float | None = None,
        vho_return_margin: float | None = None,
        vho_return_sinr_db: float | None = None,
        sys_ee_ewma_alpha: float | None = None,
        reduced_cap_ee_factor: float | None = None,
        listen_standby_sinr_db: float | None = None,
        enable_listen_standby: bool | None = None,
    ):
        super().__init__(n_lifi_aps=n_lifi_aps, sinr_threshold_db=sinr_threshold_db)

        self.control_interval_s = (
            config.CONTROL_INTERVAL_S
            if control_interval_s is None
            else float(control_interval_s)
        )
        self.sinr_window_steps = max(
            1,
            int(
                config.HYST_SINR_WINDOW_STEPS
                if sinr_window_steps is None
                else sinr_window_steps
            ),
        )
        self.sinr_ewma_alpha = float(
            config.HYST_SINR_EWMA_ALPHA
            if sinr_ewma_alpha is None
            else sinr_ewma_alpha
        )
        self.sinr_clip_floor_db = float(
            config.HYST_SINR_CLIP_FLOOR_DB
            if sinr_clip_floor_db is None
            else sinr_clip_floor_db
        )
        self.hho_persist_s = float(
            config.HYST_HHO_PERSIST_S if hho_persist_s is None else hho_persist_s
        )
        self.vho_persist_s = float(
            config.HYST_VHO_PERSIST_S if vho_persist_s is None else vho_persist_s
        )
        self.ap_idle_persist_s = float(
            config.HYST_AP_IDLE_PERSIST_S
            if ap_idle_persist_s is None
            else ap_idle_persist_s
        )
        self.min_wake_dwell_s = float(
            config.HYST_MIN_WAKE_DWELL_S
            if min_wake_dwell_s is None
            else min_wake_dwell_s
        )
        self.min_sleep_dwell_s = float(
            config.HYST_MIN_SLEEP_DWELL_S
            if min_sleep_dwell_s is None
            else min_sleep_dwell_s
        )
        self.wifi_util_cap = float(
            config.HYST_WIFI_UTIL_CAP if wifi_util_cap is None else wifi_util_cap
        )
        self.ho_margin = float(
            config.HYST_HO_MARGIN if ho_margin is None else ho_margin
        )
        self.wake_gain_factor = float(
            config.HYST_WAKE_GAIN_FACTOR
            if wake_gain_factor is None
            else wake_gain_factor
        )
        self.wifi_offload_penalty = float(
            config.HYST_WIFI_OFFLOAD_PENALTY
            if wifi_offload_penalty is None
            else wifi_offload_penalty
        )
        self.vho_return_margin = float(
            config.HYST_VHO_RETURN_MARGIN
            if vho_return_margin is None
            else vho_return_margin
        )
        self.vho_return_sinr_db = float(
            config.HYST_VHO_RETURN_SINR_DB
            if vho_return_sinr_db is None
            else vho_return_sinr_db
        )
        self.sys_ee_ewma_alpha = float(
            config.HYST_SYS_EE_EWMA_ALPHA
            if sys_ee_ewma_alpha is None
            else sys_ee_ewma_alpha
        )
        self.reduced_cap_ee_factor = float(
            config.HYST_REDUCED_CAP_EE_FACTOR
            if reduced_cap_ee_factor is None
            else reduced_cap_ee_factor
        )
        self.listen_standby_sinr_db = float(
            config.HYST_LISTEN_STANDBY_SINR_DB
            if listen_standby_sinr_db is None
            else listen_standby_sinr_db
        )
        self.enable_listen_standby = bool(
            config.HYST_ENABLE_LISTEN_STANDBY
            if enable_listen_standby is None
            else enable_listen_standby
        )

        self.associator = ProposedAssociator(
            n_lifi_aps=self.n_lifi_aps,
            sinr_threshold_db=self.sinr_threshold_db,
            control_interval_s=self.control_interval_s,
            sinr_window_steps=self.sinr_window_steps,
            sinr_ewma_alpha=self.sinr_ewma_alpha,
            sinr_clip_floor_db=self.sinr_clip_floor_db,
            hho_persist_s=self.hho_persist_s,
            vho_persist_s=self.vho_persist_s,
            wifi_util_cap=self.wifi_util_cap,
            ho_margin=self.ho_margin,
            wifi_offload_penalty=self.wifi_offload_penalty,
            vho_return_margin=self.vho_return_margin,
            vho_return_sinr_db=self.vho_return_sinr_db,
            order_by="smoothed_rate",
        )

        self.reset()

    @property
    def sinr_history(self) -> deque[np.ndarray]:
        return self.associator.sinr_history

    @property
    def rate_history(self) -> deque[np.ndarray]:
        return self.associator.rate_history

    @property
    def link_drop_streak_s(self) -> np.ndarray | None:
        return self.associator.link_drop_streak_s

    @link_drop_streak_s.setter
    def link_drop_streak_s(self, value: np.ndarray | None) -> None:
        self.associator.link_drop_streak_s = value

    @property
    def blockage_ridethrough_count(self) -> int:
        return self.associator.blockage_ridethrough_count

    @blockage_ridethrough_count.setter
    def blockage_ridethrough_count(self, value: int) -> None:
        self.associator.blockage_ridethrough_count = int(value)

    @property
    def wifi_cap_enforced_count(self) -> int:
        return self.associator.wifi_cap_enforced_count

    @wifi_cap_enforced_count.setter
    def wifi_cap_enforced_count(self, value: int) -> None:
        self.associator.wifi_cap_enforced_count = int(value)

    def reset(self) -> None:
        """Clear sliding windows, persistence counters, dwell timers, and diagnostics."""
        self.step_idx = 0
        self.associator.reset()
        self.ap_idle_streak_s = np.zeros(self.n_lifi_aps, dtype=np.float64)
        init_dwell = max(self.min_wake_dwell_s, self.min_sleep_dwell_s) + 1.0
        self.ap_dwell_elapsed_s = np.full(
            self.n_lifi_aps, init_dwell, dtype=np.float64
        )
        self.running_sys_ee: float | None = None

        # Mechanism verification counters
        self.dwell_suppressed_sleep_count = 0
        self.dwell_suppressed_wake_count = 0
        self.sub_timer_flips_count = 0

    def _update_sliding_window(
        self, lifi_sinr_db: np.ndarray, lifi_rate_full_mbps: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Delegate Mechanism 1 sliding-window smoothing to ProposedAssociator."""
        return self.associator.update_sliding_window(
            lifi_sinr_db, lifi_rate_full_mbps
        )

    def decide(
        self,
        lifi_sinr_db: np.ndarray,
        lifi_rate_full_mbps: np.ndarray,
        wifi_rate_single_mbps: np.ndarray,
        prev_ap_states: np.ndarray,
        prev_assoc: np.ndarray,
        lighting_mode: str,
        power_model: PowerModel,
    ) -> ControlDecision:
        n_lifi, n_ues = lifi_rate_full_mbps.shape
        dt_ctrl = self.control_interval_s
        wifi_cap_before = self.wifi_cap_enforced_count

        # Advance AP dwell clocks (Mechanism 3) and shared channel state (Mechanism 1)
        if self.step_idx > 0:
            self.ap_dwell_elapsed_s += dt_ctrl

        inst_valid, smoothed_sinr_db, cond_smoothed_rate, eff_full_rate = (
            self.associator.update_channel_state(
                lifi_sinr_db, lifi_rate_full_mbps, step_idx=self.step_idx
            )
        )

        # Mechanism 3: Determine per-AP wake/sleep dwell-timer locks
        if self.step_idx == 0:
            prev_serving = np.zeros(n_lifi, dtype=bool)
            prev_sleeping = np.ones(n_lifi, dtype=bool)
            locked_awake = np.zeros(n_lifi, dtype=bool)
            locked_asleep = np.zeros(n_lifi, dtype=bool)
            can_wake = np.ones(n_lifi, dtype=bool)
        else:
            prev_serving = prev_ap_states >= SleepTier.REDUCED_CAP
            prev_sleeping = ~prev_serving
            locked_awake = prev_serving & (
                self.ap_dwell_elapsed_s < self.min_wake_dwell_s - 1e-9
            )
            locked_asleep = prev_sleeping & (
                self.ap_dwell_elapsed_s < self.min_sleep_dwell_s - 1e-9
            )
            can_wake = prev_sleeping & (~locked_asleep)

        # Max allowed concurrent Wi-Fi users under Mechanism 4 airtime cap
        # (matches compute_effective_rates: wifi_utilization = min(1.0, n_wifi / 4.0))
        max_wifi_users = max(1, int(np.floor(self.wifi_util_cap * 4.0 + 1e-9)))

        assoc = np.full(n_ues, -2, dtype=int)
        lifi_load = np.zeros(n_lifi, dtype=int)
        ap_full_rate_sum = np.zeros(n_lifi, dtype=np.float64)
        woken_now = np.zeros(n_lifi, dtype=bool)
        wifi_load = 0
        checks = n_lifi

        # Marginal power deltas (Watts) for waking DOZE -> FULL_ACTIVE and
        # stepping FULL_ACTIVE -> REDUCED_CAP
        wake_delta_p_w = (
            config.LIFI_COMM_POWER_W[int(SleepTier.FULL_ACTIVE)]
            - config.LIFI_COMM_POWER_W[int(SleepTier.DOZE)]
            + config.BACKHAUL_PER_ACTIVE_AP_W
        )
        reduced_cap_delta_p_w = max(
            config.LIFI_COMM_POWER_W[int(SleepTier.FULL_ACTIVE)]
            - config.LIFI_COMM_POWER_W[int(SleepTier.REDUCED_CAP)],
            1e-6,
        )

        # Reference system EE (Mbits/Joule): tracked via EWMA of achieved system EE,
        # seeded cleanly on step 0 from compute_effective_rates & compute_step_power
        if self.running_sys_ee is None:
            seed_assoc = associate_users_load_aware(
                lifi_sinr_db=lifi_sinr_db,
                lifi_rate_full_mbps=lifi_rate_full_mbps,
                wifi_rate_single_mbps=wifi_rate_single_mbps,
                ap_states=np.full(n_lifi, SleepTier.FULL_ACTIVE, dtype=int),
                power_model=power_model,
                sinr_threshold_db=self.sinr_threshold_db,
            )
            seed_counts = np.bincount(
                seed_assoc[seed_assoc >= 0], minlength=n_lifi
            )
            seed_states = np.where(
                seed_counts > 0, SleepTier.FULL_ACTIVE, SleepTier.DOZE
            ).astype(int)
            seed_rates, seed_wf_util = compute_effective_rates(
                lifi_rate_full_mbps=lifi_rate_full_mbps,
                wifi_rate_single_mbps=wifi_rate_single_mbps,
                ap_states=seed_states,
                ue_associations=seed_assoc,
                power_model=power_model,
            )
            seed_pwr = power_model.compute_step_power(
                ap_states=seed_states,
                prev_ap_states=seed_states,
                lighting_mode=lighting_mode,
                ue_associations=seed_assoc,
                wifi_utilization=seed_wf_util,
            )
            ref_sys_ee = float(np.sum(seed_rates)) / max(seed_pwr.p_total, 1e-6)
        else:
            ref_sys_ee = self.running_sys_ee

        avail_ap_mask = prev_serving | can_wake
        valid_avail_matrix = avail_ap_mask[:, None] & inst_valid

        # ---------------------------------------------------------------------
        # Pass 1 (Mechanism 2): Blockage-Persistence Ride-Through & Mandatory Wi-Fi
        # ---------------------------------------------------------------------
        pending_ues: list[int] = []
        for u in range(n_ues):
            prev_ap = int(prev_assoc[u]) if self.step_idx > 0 else -2

            # Ride through transient drops on the current serving LiFi AP
            if self.associator.should_ridethrough(u, prev_ap, prev_serving, inst_valid):
                assoc[u] = prev_ap
                lifi_load[prev_ap] += 1
                ap_full_rate_sum[prev_ap] += cond_smoothed_rate[prev_ap, u]
                self.blockage_ridethrough_count += 1
                continue

            # Fall back to Wi-Fi only if no serving or wakeable LiFi AP is valid
            if not np.any(valid_avail_matrix[:, u]):
                if np.any(locked_asleep & inst_valid[:, u]):
                    self.dwell_suppressed_wake_count += 1
                assoc[u] = -1
                wifi_load += 1
            else:
                pending_ues.append(u)

        # ---------------------------------------------------------------------
        # Pass 2: Hysteresis & Wi-Fi Congestion-Aware Association for LiFi-Capable UEs
        # ---------------------------------------------------------------------
        if pending_ues:
            pend_arr = np.array(pending_ues, dtype=int)
            best_avail_rate = np.max(
                np.where(valid_avail_matrix[:, pend_arr], eff_full_rate[:, pend_arr], -1.0),
                axis=0,
            )
            ordered_pending = pend_arr[np.argsort(-best_avail_rate)]

            remaining_prev_wifi = int(
                np.sum((prev_assoc[ordered_pending] == -1) if self.step_idx > 0 else 0)
            )

            for u in ordered_pending:
                prev_ap = int(prev_assoc[u]) if self.step_idx > 0 else -2
                if prev_ap == -1:
                    remaining_prev_wifi = max(0, remaining_prev_wifi - 1)

                currently_active_mask = prev_serving | woken_now
                active_cands = np.where(currently_active_mask & inst_valid[:, u])[0]
                wake_cands = np.where(
                    can_wake & (~woken_now) & inst_valid[:, u]
                )[0]
                checks += int(len(active_cands) + len(wake_cands))

                # Best already-active LiFi candidate
                # (note: adding a 2nd+ user promotes REDUCED_CAP -> FULL_ACTIVE immediately)
                best_act_ap = -1
                best_act_rate = -1.0
                for ap_idx in active_cands:
                    new_load = lifi_load[ap_idx] + 1
                    cap_f = (
                        0.5
                        if (
                            new_load == 1
                            and prev_serving[ap_idx]
                            and locked_awake[ap_idx]
                            and prev_ap_states[ap_idx] == SleepTier.REDUCED_CAP
                        )
                        else 1.0
                    )
                    est = cap_f * eff_full_rate[ap_idx, u] / new_load
                    if est > best_act_rate:
                        best_act_rate = est
                        best_act_ap = int(ap_idx)

                # Apply LiFi-to-LiFi HHO hysteresis if prev_ap is still valid & active
                if prev_ap >= 0 and prev_ap in active_cands:
                    new_load_prev = lifi_load[prev_ap] + 1
                    cap_prev = (
                        0.5
                        if (
                            new_load_prev == 1
                            and locked_awake[prev_ap]
                            and prev_ap_states[prev_ap] == SleepTier.REDUCED_CAP
                        )
                        else 1.0
                    )
                    stay_rate = cap_prev * eff_full_rate[prev_ap, u] / new_load_prev
                    if best_act_ap != prev_ap and best_act_rate <= self.ho_margin * stay_rate:
                        best_act_ap = prev_ap
                        best_act_rate = stay_rate

                # Evaluate waking a sleeping AP when no active AP covers UE u or
                # when a sleeping overhead AP yields sufficient marginal EE & rate gain
                chosen_lifi_ap = best_act_ap
                chosen_lifi_rate = best_act_rate

                if len(wake_cands) > 0:
                    best_wake_ap = -1
                    best_wake_rate = -1.0
                    for ap_idx in wake_cands:
                        est = eff_full_rate[ap_idx, u] / (lifi_load[ap_idx] + 1)
                        if est > best_wake_rate:
                            best_wake_rate = est
                            best_wake_ap = int(ap_idx)

                    if best_wake_ap >= 0:
                        if best_act_ap == -1:
                            chosen_lifi_ap = best_wake_ap
                            chosen_lifi_rate = best_wake_rate
                        else:
                            cur_load = lifi_load[best_act_ap]
                            if cur_load == 0:
                                net_act_sys_gain = best_act_rate
                            else:
                                cur_cap = (
                                    0.5
                                    if (
                                        cur_load == 1
                                        and prev_serving[best_act_ap]
                                        and locked_awake[best_act_ap]
                                        and prev_ap_states[best_act_ap] == SleepTier.REDUCED_CAP
                                    )
                                    else 1.0
                                )
                                prev_sum = ap_full_rate_sum[best_act_ap]
                                prev_delivered = cur_cap * (prev_sum / cur_load)
                                # Adding UE u gives load >= 2 -> FULL_ACTIVE (cap = 1.0)
                                new_delivered = (
                                    prev_sum + eff_full_rate[best_act_ap, u]
                                ) / (cur_load + 1)
                                net_act_sys_gain = new_delivered - prev_delivered

                            net_wake_gain = best_wake_rate - net_act_sys_gain
                            marginal_ee = net_wake_gain / max(wake_delta_p_w, 1e-6)
                            req_factor = (
                                self.wake_gain_factor
                                if best_act_ap == prev_ap
                                else max(1.15, self.wake_gain_factor - 0.10)
                            )
                            if (
                                best_wake_rate > req_factor * best_act_rate
                                and marginal_ee >= ref_sys_ee
                            ):
                                chosen_lifi_ap = best_wake_ap
                                chosen_lifi_rate = best_wake_rate

                # Mechanism 4: Wi-Fi congestion-aware offload & return-VHO gate
                final_choice, cap_inc = self.associator.choose_lifi_or_wifi(
                    u=u,
                    prev_ap=prev_ap,
                    chosen_lifi_ap=chosen_lifi_ap,
                    chosen_lifi_rate=chosen_lifi_rate,
                    smoothed_sinr_db=smoothed_sinr_db,
                    wifi_rate_single_mbps=wifi_rate_single_mbps,
                    wifi_load=wifi_load,
                    remaining_prev_wifi=remaining_prev_wifi,
                )
                if cap_inc:
                    self.wifi_cap_enforced_count += cap_inc

                assoc[u] = final_choice
                if final_choice >= 0:
                    lifi_load[final_choice] += 1
                    ap_full_rate_sum[final_choice] += eff_full_rate[final_choice, u]
                    if prev_sleeping[final_choice]:
                        woken_now[final_choice] = True
                else:
                    wifi_load += 1

        # ---------------------------------------------------------------------
        # Step 3 (Mechanisms 2, 3 & 4): AP Sleep-Tier Selection
        # ---------------------------------------------------------------------
        ap_states = np.full(n_lifi, SleepTier.DOZE, dtype=int)
        wifi_ues = np.where(assoc == -1)[0]
        cur_wifi_util = min(1.0, len(wifi_ues) / 4.0)

        for i in range(n_lifi):
            ues_on_i = np.where(assoc == i)[0]
            n_on_i = len(ues_on_i)

            if n_on_i > 0:
                self.ap_idle_streak_s[i] = 0.0
                if n_on_i >= 2:
                    # Immediate capacity promotion REDUCED_CAP -> FULL_ACTIVE under multi-UE load
                    ap_states[i] = SleepTier.FULL_ACTIVE
                elif (
                    self.step_idx > 0
                    and locked_awake[i]
                    and prev_ap_states[i] >= SleepTier.REDUCED_CAP
                ):
                    ap_states[i] = int(prev_ap_states[i])
                else:
                    # Unified marginal-EE rule for FULL_ACTIVE vs. REDUCED_CAP (no lighting_mode
                    # string branching): step down only when half-rate clears MIN_USER_RATE_MBPS
                    # and rate lost per Watt saved (0.5 * rate_i / 2.2 W) < running system EE.
                    u0 = int(ues_on_i[0])
                    half_rate = 0.5 * float(cond_smoothed_rate[i, u0])
                    loss_per_watt = half_rate / reduced_cap_delta_p_w
                    if (
                        inst_valid[i, u0]
                        and half_rate >= config.MIN_USER_RATE_MBPS
                        and loss_per_watt < self.reduced_cap_ee_factor * ref_sys_ee
                    ):
                        ap_states[i] = SleepTier.REDUCED_CAP
                    else:
                        ap_states[i] = SleepTier.FULL_ACTIVE
            else:
                self.ap_idle_streak_s[i] += dt_ctrl
                if self.step_idx == 0:
                    ap_states[i] = SleepTier.DOZE
                elif prev_sleeping[i]:
                    if self.enable_listen_standby and not locked_asleep[i] and n_ues > 0:
                        max_prox = float(np.max(smoothed_sinr_db[i, :]))
                        ap_states[i] = (
                            SleepTier.LISTEN_CCA
                            if max_prox >= self.listen_standby_sinr_db
                            else SleepTier.DOZE
                        )
                    else:
                        ap_states[i] = int(prev_ap_states[i])
                else:
                    if locked_awake[i]:
                        self.dwell_suppressed_sleep_count += 1
                        ap_states[i] = int(prev_ap_states[i])
                    elif self.ap_idle_streak_s[i] < self.ap_idle_persist_s - 1e-9:
                        ap_states[i] = int(prev_ap_states[i])
                    else:
                        hold_for_wifi = False
                        if len(wifi_ues) > max_wifi_users:
                            if (
                                float(np.max(smoothed_sinr_db[i, wifi_ues]))
                                >= self.sinr_threshold_db - 1.5
                            ):
                                hold_for_wifi = True
                                self.wifi_cap_enforced_count += 1

                        if hold_for_wifi:
                            ap_states[i] = int(prev_ap_states[i])
                        elif (
                            self.enable_listen_standby
                            and n_ues > 0
                            and float(np.max(smoothed_sinr_db[i, :]))
                            >= self.listen_standby_sinr_db
                        ):
                            ap_states[i] = SleepTier.LISTEN_CCA
                        else:
                            ap_states[i] = SleepTier.DOZE

        # Reset per-AP dwell timers on state transitions (step > 0) and verify invariant
        if self.step_idx > 0:
            flipped_aps = np.where(ap_states != prev_ap_states)[0]
            for ap_idx in flipped_aps:
                prev_t = int(prev_ap_states[ap_idx])
                new_t = int(ap_states[ap_idx])
                is_load_promotion = (
                    prev_t == SleepTier.REDUCED_CAP
                    and new_t == SleepTier.FULL_ACTIVE
                    and lifi_load[ap_idx] >= 2
                )
                if not is_load_promotion:
                    req_dwell = (
                        self.min_wake_dwell_s
                        if prev_t >= SleepTier.REDUCED_CAP
                        else self.min_sleep_dwell_s
                    )
                    if self.ap_dwell_elapsed_s[ap_idx] < req_dwell - 1e-9:
                        self.sub_timer_flips_count += 1
                self.ap_dwell_elapsed_s[ap_idx] = 0.0
        else:
            self.ap_dwell_elapsed_s[:] = (
                max(self.min_wake_dwell_s, self.min_sleep_dwell_s) + 1.0
            )

        # Update running EWMA of achieved system EE (Mbits/Joule)
        step_rates_mbps, step_wf_util = compute_effective_rates(
            lifi_rate_full_mbps=lifi_rate_full_mbps,
            wifi_rate_single_mbps=wifi_rate_single_mbps,
            ap_states=ap_states,
            ue_associations=assoc,
            power_model=power_model,
        )
        step_pwr = power_model.compute_step_power(
            ap_states=ap_states,
            prev_ap_states=prev_ap_states if self.step_idx > 0 else ap_states,
            lighting_mode=lighting_mode,
            ue_associations=assoc,
            wifi_utilization=step_wf_util,
        )
        ctrl_power_w = (
            (step_pwr.p_total - step_pwr.p_trans)
            + (step_pwr.p_trans * power_model.dt) / max(dt_ctrl, 1e-6)
        )
        inst_sys_ee = float(np.sum(step_rates_mbps)) / max(ctrl_power_w, 1e-6)
        if self.running_sys_ee is None:
            self.running_sys_ee = inst_sys_ee
        else:
            self.running_sys_ee = (
                self.sys_ee_ewma_alpha * inst_sys_ee
                + (1.0 - self.sys_ee_ewma_alpha) * self.running_sys_ee
            )

        self.step_idx += 1
        return ControlDecision(
            ap_states=ap_states,
            ue_associations=assoc,
            checks_performed=checks,
            wifi_cap_enforced=self.wifi_cap_enforced_count - wifi_cap_before,
        )


def get_week4_controllers(
    n_lifi_aps: int = 16, seed: int = 42
) -> list[BaseSleepLBController]:
    """Return all 4 Week 3 baselines plus the Week 4 Proposed Hysteresis controller."""
    return get_week3_baselines(n_lifi_aps=n_lifi_aps, seed=seed) + [
        HysteresisSleepLBController(n_lifi_aps=n_lifi_aps)
    ]


# =============================================================================
# WEEK 4 AI STRETCH: PARAMETER-SHARING PER-AP TABULAR Q-LEARNING CONTROLLER
# =============================================================================
class TabularQLearningSleepLBController(BaseSleepLBController):
    """
    Lightweight CPU-only Parameter-Sharing Per-AP Tabular Q-Learning controller
    (Proposed-QL). All 16 LiFi APs share a compact (243, 4) Q-table over five
    strictly observable local discrete features:
      (local_users_bin, sinr_tier_bin, wifi_load_bin, blockage_bin, lighting_bin).

    AP sleep-tier selection is decoupled from user association, which reuses
    blockage-persistence ride-through + load-aware association with prev_assoc
    hysteresis and the Wi-Fi airtime utilization cap in O(N * U) per tick.
    """

    name = "Proposed-QL"
    STATE_SHAPE = (3, 3, 3, 3, 3)
    NUM_STATES = 243
    NUM_ACTIONS = 4
    LIGHTING_TO_BIN = {
        "daylight": 0,
        "partial_dimming": 1,
        "nighttime": 2,
    }

    def __init__(
        self,
        n_lifi_aps: int = 16,
        sinr_threshold_db: float = 20.0,
        training: bool = False,
        q_table: np.ndarray | None = None,
        qtable_path: str | None = None,
        seed: int = 42,
        alpha: float | None = None,
        alpha_min: float | None = None,
        gamma: float | None = None,
        epsilon: float | None = None,
        epsilon_start: float | None = None,
        epsilon_end: float | None = None,
        epsilon_decay: float | None = None,
        w_ee: float | None = None,
        ee_scale: float | None = None,
        w_outage: float | None = None,
        w_flip: float | None = None,
        w_wifi_cap: float | None = None,
        use_dwell_guard: bool | None = None,
        control_interval_s: float | None = None,
        sinr_window_steps: int | None = None,
        sinr_ewma_alpha: float | None = None,
        sinr_clip_floor_db: float | None = None,
        hho_persist_s: float | None = None,
        vho_persist_s: float | None = None,
        ap_idle_persist_s: float | None = None,
        min_wake_dwell_s: float | None = None,
        min_sleep_dwell_s: float | None = None,
        wifi_util_cap: float | None = None,
        ho_margin: float | None = None,
        wake_gain_factor: float | None = None,
        wifi_offload_penalty: float | None = None,
        vho_return_margin: float | None = None,
        vho_return_sinr_db: float | None = None,
    ):
        super().__init__(n_lifi_aps=n_lifi_aps, sinr_threshold_db=sinr_threshold_db)
        self.training = bool(training)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        # RL hyperparameters
        self.alpha = float(config.QL_ALPHA if alpha is None else alpha)
        self.alpha_min = float(
            config.QL_ALPHA_MIN if alpha_min is None else alpha_min
        )
        self.gamma = float(config.QL_GAMMA if gamma is None else gamma)
        self.epsilon_start = float(
            config.QL_EPSILON_START if epsilon_start is None else epsilon_start
        )
        self.epsilon_end = float(
            config.QL_EPSILON_END if epsilon_end is None else epsilon_end
        )
        self.epsilon_decay = float(
            config.QL_EPSILON_DECAY if epsilon_decay is None else epsilon_decay
        )
        if not self.training:
            self.epsilon = 0.0
        elif epsilon is not None:
            self.epsilon = float(epsilon)
        else:
            self.epsilon = self.epsilon_start

        self.w_ee = float(config.QL_REWARD_W_EE if w_ee is None else w_ee)
        self.ee_scale = float(
            config.QL_REWARD_EE_SCALE if ee_scale is None else ee_scale
        )
        self.w_outage = float(
            config.QL_REWARD_W_OUTAGE if w_outage is None else w_outage
        )
        self.w_flip = float(config.QL_REWARD_W_FLIP if w_flip is None else w_flip)
        self.w_wifi_cap = float(
            config.QL_REWARD_W_WIFI_CAP if w_wifi_cap is None else w_wifi_cap
        )
        self.use_dwell_guard = bool(
            config.QL_USE_DWELL_GUARD if use_dwell_guard is None else use_dwell_guard
        )

        # Shared observable-state & association parameters (matching Proposed-Hyst)
        self.control_interval_s = (
            config.CONTROL_INTERVAL_S
            if control_interval_s is None
            else float(control_interval_s)
        )
        self.sinr_window_steps = max(
            1,
            int(
                config.HYST_SINR_WINDOW_STEPS
                if sinr_window_steps is None
                else sinr_window_steps
            ),
        )
        self.sinr_ewma_alpha = float(
            config.HYST_SINR_EWMA_ALPHA
            if sinr_ewma_alpha is None
            else sinr_ewma_alpha
        )
        self.sinr_clip_floor_db = float(
            config.HYST_SINR_CLIP_FLOOR_DB
            if sinr_clip_floor_db is None
            else sinr_clip_floor_db
        )
        self.hho_persist_s = float(
            config.HYST_HHO_PERSIST_S if hho_persist_s is None else hho_persist_s
        )
        self.vho_persist_s = float(
            config.HYST_VHO_PERSIST_S if vho_persist_s is None else vho_persist_s
        )
        self.ap_idle_persist_s = float(
            config.HYST_AP_IDLE_PERSIST_S
            if ap_idle_persist_s is None
            else ap_idle_persist_s
        )
        self.min_wake_dwell_s = float(
            config.HYST_MIN_WAKE_DWELL_S
            if min_wake_dwell_s is None
            else min_wake_dwell_s
        )
        self.min_sleep_dwell_s = float(
            config.HYST_MIN_SLEEP_DWELL_S
            if min_sleep_dwell_s is None
            else min_sleep_dwell_s
        )
        self.wifi_util_cap = float(
            config.HYST_WIFI_UTIL_CAP if wifi_util_cap is None else wifi_util_cap
        )
        self.ho_margin = float(
            config.HYST_HO_MARGIN if ho_margin is None else ho_margin
        )
        self.wake_gain_factor = float(
            config.HYST_WAKE_GAIN_FACTOR
            if wake_gain_factor is None
            else wake_gain_factor
        )
        self.wifi_offload_penalty = float(
            config.HYST_WIFI_OFFLOAD_PENALTY
            if wifi_offload_penalty is None
            else wifi_offload_penalty
        )
        self.vho_return_margin = float(
            config.HYST_VHO_RETURN_MARGIN
            if vho_return_margin is None
            else vho_return_margin
        )
        self.vho_return_sinr_db = float(
            config.HYST_VHO_RETURN_SINR_DB
            if vho_return_sinr_db is None
            else vho_return_sinr_db
        )

        # Shared parameter-sharing Q-table: shape (243, 4)
        if q_table is not None:
            q_arr = np.asarray(q_table, dtype=np.float64)
            if q_arr.shape != (self.NUM_STATES, self.NUM_ACTIONS):
                raise ValueError(
                    f"Expected q_table shape {(self.NUM_STATES, self.NUM_ACTIONS)}, got {q_arr.shape}"
                )
            self.q_table = q_arr.copy()
        elif qtable_path is not None:
            self.q_table = np.zeros(
                (self.NUM_STATES, self.NUM_ACTIONS), dtype=np.float64
            )
            self.load_qtable(qtable_path)
        else:
            self.q_table = np.zeros(
                (self.NUM_STATES, self.NUM_ACTIONS), dtype=np.float64
            )

        self.visit_counts = np.zeros(
            (self.NUM_STATES, self.NUM_ACTIONS), dtype=np.int64
        )
        # Empirical expected immediate reward R_hat(s,a) and next-state value V_next(s)
        # for synchronized Rao-Blackwellized TD(0) updates (eliminates stale-bootstrap lock-in)
        self.r_est = np.zeros((self.NUM_STATES, self.NUM_ACTIONS), dtype=np.float64)
        self.v_next_avg = np.zeros(self.NUM_STATES, dtype=np.float64)
        self.v_next_cnt = np.zeros(self.NUM_STATES, dtype=np.int64)
        self.associator = ProposedAssociator(
            n_lifi_aps=self.n_lifi_aps,
            sinr_threshold_db=self.sinr_threshold_db,
            control_interval_s=self.control_interval_s,
            sinr_window_steps=self.sinr_window_steps,
            sinr_ewma_alpha=self.sinr_ewma_alpha,
            sinr_clip_floor_db=self.sinr_clip_floor_db,
            hho_persist_s=self.hho_persist_s,
            vho_persist_s=self.vho_persist_s,
            wifi_util_cap=self.wifi_util_cap,
            ho_margin=self.ho_margin,
            wifi_offload_penalty=self.wifi_offload_penalty,
            vho_return_margin=self.vho_return_margin,
            vho_return_sinr_db=self.vho_return_sinr_db,
            order_by="inst_sinr",
        )
        self.reset()

    @property
    def sinr_history(self) -> deque[np.ndarray]:
        return self.associator.sinr_history

    @property
    def rate_history(self) -> deque[np.ndarray]:
        return self.associator.rate_history

    @property
    def link_drop_streak_s(self) -> np.ndarray | None:
        return self.associator.link_drop_streak_s

    @link_drop_streak_s.setter
    def link_drop_streak_s(self, value: np.ndarray | None) -> None:
        self.associator.link_drop_streak_s = value

    @property
    def blockage_ridethrough_count(self) -> int:
        return self.associator.blockage_ridethrough_count

    @blockage_ridethrough_count.setter
    def blockage_ridethrough_count(self, value: int) -> None:
        self.associator.blockage_ridethrough_count = int(value)

    @property
    def wifi_cap_enforced_count(self) -> int:
        return self.associator.wifi_cap_enforced_count

    @wifi_cap_enforced_count.setter
    def wifi_cap_enforced_count(self, value: int) -> None:
        self.associator.wifi_cap_enforced_count = int(value)

    def reset(self) -> None:
        """
        Reset per-episode sliding windows, drop streaks, dwell timers, and step
        trackers while preserving learned Q-table weights, visits, and epsilon.
        """
        self.step_idx = 0
        self.associator.reset()
        self.ap_idle_streak_s = np.zeros(self.n_lifi_aps, dtype=np.float64)
        self.ap_stepdown_streak_s = np.zeros(self.n_lifi_aps, dtype=np.float64)
        init_dwell = max(self.min_wake_dwell_s, self.min_sleep_dwell_s) + 1.0
        self.ap_dwell_elapsed_s = np.full(
            self.n_lifi_aps, init_dwell, dtype=np.float64
        )
        self._prev_states_enc: np.ndarray | None = None
        self._prev_actions: np.ndarray | None = None
        self._prev_prev_ap_states: np.ndarray | None = None
        self._prev_local_masks: np.ndarray | None = None
        self._prev_pref_masks: np.ndarray | None = None
        self._obs_ue_ho_rem_s: np.ndarray | None = None
        self._obs_ap_wake_rem_s = np.zeros(self.n_lifi_aps, dtype=np.float64)
        self._explore_action = np.full(self.n_lifi_aps, -1, dtype=int)
        self._explore_hold_steps = np.zeros(self.n_lifi_aps, dtype=int)

        # Per-episode logging & diagnostics
        self.episode_rewards: list[float] = []
        self.dwell_suppressed_sleep_count = 0
        self.dwell_suppressed_wake_count = 0
        self.sub_timer_flips_count = 0

    def decay_epsilon(self) -> float:
        """Decay training exploration rate once per completed training episode."""
        if self.training:
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        else:
            self.epsilon = 0.0
        return self.epsilon

    def save_qtable(self, path: str | None = None) -> str:
        """Save the learned (243, 4) Q-table to disk as a NumPy .npy artifact."""
        target = config.QL_QTABLE_PATH if path is None else path
        parent = os.path.dirname(target)
        if parent:
            os.makedirs(parent, exist_ok=True)
        np.save(target, self.q_table)
        return target

    def load_qtable(self, path: str | None = None) -> np.ndarray:
        """Load a saved (243, 4) Q-table from disk."""
        target = config.QL_QTABLE_PATH if path is None else path
        loaded = np.load(target)
        if loaded.shape != (self.NUM_STATES, self.NUM_ACTIONS):
            raise ValueError(
                f"Invalid Q-table shape in '{target}': expected {(self.NUM_STATES, self.NUM_ACTIONS)}, got {loaded.shape}"
            )
        self.q_table = loaded.astype(np.float64, copy=True)
        return self.q_table

    @property
    def reachable_state_action_coverage(self) -> float:
        """
        Fraction of structurally reachable state-action entries visited at least once.
        Note: states with local_users_bin == 0 cannot have previously attached UEs
        with blockage_bin > 0, leaving 189 reachable states (756 state-action pairs).
        """
        u_grid, _, _, blk_grid, _ = np.meshgrid(
            np.arange(3), np.arange(3), np.arange(3), np.arange(3), np.arange(3),
            indexing="ij",
        )
        reachable = (~((u_grid == 0) & (blk_grid > 0))).ravel()
        return float(np.sum(self.visit_counts[reachable] > 0)) / float(
            np.sum(reachable) * self.NUM_ACTIONS
        )

    @property
    def total_state_action_coverage(self) -> float:
        """Fraction of all 243 * 4 = 972 Q-table entries visited at least once."""
        return float(np.sum(self.visit_counts > 0)) / float(
            self.NUM_STATES * self.NUM_ACTIONS
        )

    def _encode_states(
        self,
        smoothed_sinr_db: np.ndarray,
        eff_full_rate: np.ndarray,
        inst_valid: np.ndarray,
        wifi_rate_single_mbps: np.ndarray,
        prev_ap_states: np.ndarray,
        prev_assoc: np.ndarray,
        lighting_mode: str,
        locked_asleep: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Encode all N LiFi APs into discrete flat state indices in [0, 242] using
        only strictly observable channel inputs.
        Returns (state_indices, u_bins, local_masks, pref_masks).
        """
        if lighting_mode not in self.LIGHTING_TO_BIN:
            raise ValueError(
                f"Unknown lighting_mode '{lighting_mode}'. Expected one of {list(self.LIGHTING_TO_BIN.keys())}."
            )
        light_bin = self.LIGHTING_TO_BIN[lighting_mode]
        n_lifi, n_ues = smoothed_sinr_db.shape

        # Feature 3: Wi-Fi load bin from prev_assoc == -1
        if self.step_idx > 0:
            n_wifi_prev = int(np.sum(prev_assoc == -1))
        else:
            n_wifi_prev = int(np.sum(~np.any(inst_valid, axis=0)))
        wf_bin = 0 if n_wifi_prev <= 1 else (1 if n_wifi_prev <= 3 else 2)
        max_wifi_users = max(1, int(np.floor(self.wifi_util_cap * 4.0 + 1e-9)))

        prev_assoc_active = (
            prev_assoc if self.step_idx > 0 else np.full(n_ues, -2, dtype=int)
        )
        prev_serving = (
            (prev_ap_states >= SleepTier.REDUCED_CAP)
            if self.step_idx > 0
            else np.zeros(n_lifi, dtype=bool)
        )
        # During dwell-guarded eval, exclude sleep-locked APs that cannot wake on this tick
        usable_ap_mask = (
            (~locked_asleep)
            if (locked_asleep is not None and not self.training and self.use_dwell_guard)
            else np.ones(n_lifi, dtype=bool)
        )

        # Determine each UE's TDMA load-aware preferred valid LiFi AP using only
        # observable rates/SINR and prev_assoc + ho_margin. This aligns state
        # demand with Step 5 association, preventing both phantom wakeups and
        # TDMA overcrowding.
        if n_ues > 0:
            pref_ap = np.full(n_ues, -1, dtype=int)
            pref_load = np.zeros(n_lifi, dtype=int)

            # Anchor UEs riding through a transient drop on their current serving AP
            unassigned: list[int] = []
            for u in range(n_ues):
                p_ap = int(prev_assoc_active[u])
                if (
                    self.step_idx > 0
                    and p_ap >= 0
                    and prev_serving[p_ap]
                    and not inst_valid[p_ap, u]
                    and self.link_drop_streak_s is not None
                ):
                    alt_serving = bool(
                        np.any(
                            prev_serving
                            & inst_valid[:, u]
                            & (np.arange(n_lifi) != p_ap)
                        )
                    )
                    persist_thresh = (
                        self.hho_persist_s if alt_serving else self.vho_persist_s
                    )
                    if float(self.link_drop_streak_s[p_ap, u]) < persist_thresh - 1e-9:
                        pref_ap[u] = p_ap
                        pref_load[p_ap] += 1
                        continue
                unassigned.append(u)

            if unassigned:
                un_arr = np.array(unassigned, dtype=int)
                valid_usable = inst_valid & usable_ap_mask[:, None]
                max_rate_u = np.max(
                    np.where(valid_usable[:, un_arr], eff_full_rate[:, un_arr], 0.0),
                    axis=0,
                )
                order_u = un_arr[np.argsort(-max_rate_u)]
                for u in order_u:
                    valid_u = np.where(valid_usable[:, u])[0]
                    if len(valid_u) == 0:
                        continue
                    est_rates = eff_full_rate[valid_u, u] / (pref_load[valid_u] + 1)

                    # Prefer reusing already-serving APs unless a sleeping AP beats
                    # the best active AP by > wake_gain_factor (avoids marginal wakes)
                    active_pos = np.where(prev_serving[valid_u])[0]
                    best_all_pos = int(np.argmax(est_rates))
                    if len(active_pos) > 0:
                        best_act_pos = int(active_pos[np.argmax(est_rates[active_pos])])
                        if (
                            best_all_pos != best_act_pos
                            and est_rates[best_all_pos]
                            > self.wake_gain_factor * est_rates[best_act_pos]
                        ):
                            best_pos = best_all_pos
                        else:
                            best_pos = best_act_pos
                    else:
                        best_pos = best_all_pos

                    best_ap_u = int(valid_u[best_pos])
                    best_r_u = float(est_rates[best_pos])

                    p_ap = int(prev_assoc_active[u])
                    if p_ap >= 0 and valid_usable[p_ap, u]:
                        stay_r = float(eff_full_rate[p_ap, u] / (pref_load[p_ap] + 1))
                        req_margin = (
                            self.ho_margin
                            if prev_serving[best_ap_u]
                            else self.wake_gain_factor
                        )
                        if best_ap_u != p_ap and best_r_u <= req_margin * stay_r:
                            best_ap_u = p_ap
                            best_r_u = stay_r
                    elif p_ap == -1 and n_wifi_prev <= max_wifi_users:
                        wifi_est_u = float(
                            wifi_rate_single_mbps[u] / max(n_wifi_prev, 1)
                        )
                        if (
                            smoothed_sinr_db[best_ap_u, u] < self.vho_return_sinr_db
                            or best_r_u <= self.vho_return_margin * wifi_est_u
                        ):
                            # Do not wake a phantom AP for a Wi-Fi UE that Step 5 keeps on Wi-Fi
                            continue

                    pref_ap[u] = best_ap_u
                    pref_load[best_ap_u] += 1
        else:
            pref_ap = np.empty(0, dtype=int)

        # Vectorized 5-feature discrete state encoding
        ap_ids = np.arange(n_lifi, dtype=int)[:, None]
        if n_ues > 0:
            prev_on_mask = prev_assoc_active[None, :] == ap_ids
            if self.link_drop_streak_s is not None:
                prev_dropping = prev_on_mask & (self.link_drop_streak_s > 1e-9)
                max_drop = np.max(
                    np.where(prev_on_mask, self.link_drop_streak_s, 0.0), axis=1
                )
            else:
                prev_dropping = np.zeros((n_lifi, n_ues), dtype=bool)
                max_drop = np.zeros(n_lifi, dtype=np.float64)

            # pref_masks: UEs that this AP can actively serve or hold in transient
            # ride-through; local_masks also keeps prev_dropping so blk_bin in {1, 2}
            # always maps to u_bin >= 1 while clean HHO departures immediately vacate.
            pref_masks = pref_ap[None, :] == ap_ids
            local_masks = pref_masks | prev_dropping
            u_bins = np.minimum(np.sum(local_masks, axis=1), 2).astype(int)
            best_sinr = np.max(smoothed_sinr_db, axis=1)
            sinr_bins = np.where(
                best_sinr < 20.0, 0, np.where(best_sinr <= 30.0, 1, 2)
            ).astype(int)

            blk_bins = np.where(
                max_drop <= 1e-9,
                0,
                np.where(max_drop < self.vho_persist_s - 1e-9, 1, 2),
            ).astype(int)
        else:
            pref_masks = np.zeros((n_lifi, 0), dtype=bool)
            local_masks = np.zeros((n_lifi, 0), dtype=bool)
            u_bins = np.zeros(n_lifi, dtype=int)
            sinr_bins = np.zeros(n_lifi, dtype=int)
            blk_bins = np.zeros(n_lifi, dtype=int)

        state_indices = (
            (((u_bins * 3 + sinr_bins) * 3 + wf_bin) * 3 + blk_bins) * 3 + light_bin
        ).astype(int)

        return state_indices, u_bins, local_masks, pref_masks

    def _select_eval_action(self, state_idx: int, u_bin: int) -> int:
        """Greedy argmax over allowed actions with deterministic tie-breaking."""
        allowed = [2, 3] if u_bin == 2 else [0, 1, 2, 3]
        q_vals = self.q_table[state_idx, allowed]
        max_q = float(np.max(q_vals))
        # Deterministic fallback for completely unvisited states (all zeros)
        if np.all(np.abs(q_vals) < 1e-12):
            return int(SleepTier.FULL_ACTIVE if u_bin >= 1 else SleepTier.DOZE)
        best_pos = int(np.argmax(q_vals))
        return int(allowed[best_pos])

    def decide(
        self,
        lifi_sinr_db: np.ndarray,
        lifi_rate_full_mbps: np.ndarray,
        wifi_rate_single_mbps: np.ndarray,
        prev_ap_states: np.ndarray,
        prev_assoc: np.ndarray,
        lighting_mode: str,
        power_model: PowerModel,
    ) -> ControlDecision:
        n_lifi, n_ues = lifi_rate_full_mbps.shape
        dt_ctrl = self.control_interval_s
        inst_valid = lifi_sinr_db >= self.sinr_threshold_db
        wifi_cap_before = self.wifi_cap_enforced_count

        # Step 1: Update smoothed SINR, conditioned rate, drop streaks, and dwell clocks
        if (
            self.step_idx == 0
            or self.link_drop_streak_s is None
            or self.link_drop_streak_s.shape != (n_lifi, n_ues)
        ):
            self._obs_ue_ho_rem_s = np.zeros(n_ues, dtype=np.float64)
            self._obs_ap_wake_rem_s = np.zeros(n_lifi, dtype=np.float64)
        else:
            self.ap_dwell_elapsed_s += dt_ctrl

        inst_valid, smoothed_sinr_db, cond_smoothed_rate, eff_full_rate = (
            self.associator.update_channel_state(
                lifi_sinr_db, lifi_rate_full_mbps, step_idx=self.step_idx
            )
        )

        prev_serving = (
            (prev_ap_states >= SleepTier.REDUCED_CAP)
            if self.step_idx > 0
            else np.zeros(n_lifi, dtype=bool)
        )
        locked_awake = (
            prev_serving & (self.ap_dwell_elapsed_s < self.min_wake_dwell_s - 1e-9)
            if self.step_idx > 0
            else np.zeros(n_lifi, dtype=bool)
        )
        locked_asleep = (
            (~prev_serving) & (self.ap_dwell_elapsed_s < self.min_sleep_dwell_s - 1e-9)
            if self.step_idx > 0
            else np.zeros(n_lifi, dtype=bool)
        )

        # Step 2: Encode 16 local AP states s_t in [0, 242]
        curr_states_enc, u_bins, curr_local_masks, curr_pref_masks = self._encode_states(
            smoothed_sinr_db=smoothed_sinr_db,
            eff_full_rate=eff_full_rate,
            inst_valid=inst_valid,
            wifi_rate_single_mbps=wifi_rate_single_mbps,
            prev_ap_states=prev_ap_states,
            prev_assoc=prev_assoc,
            lighting_mode=lighting_mode,
            locked_asleep=locked_asleep,
        )
        if self.step_idx > 0:
            self.ap_idle_streak_s = np.where(
                u_bins > 0, 0.0, self.ap_idle_streak_s + dt_ctrl
            )

        # Step 3: Off-policy TD(0) Q-table update from previous step's realized outcome
        if (
            self.training
            and self.step_idx > 0
            and self._prev_states_enc is not None
            and self._prev_actions is not None
            and self._prev_prev_ap_states is not None
            and self._prev_local_masks is not None
            and self._prev_pref_masks is not None
            and self._obs_ue_ho_rem_s is not None
        ):
            nom_rates, realized_wf_util = compute_effective_rates(
                lifi_rate_full_mbps=lifi_rate_full_mbps,
                wifi_rate_single_mbps=wifi_rate_single_mbps,
                ap_states=prev_ap_states,
                ue_associations=prev_assoc,
                power_model=power_model,
            )
            ap_wake_per_ue = np.where(
                prev_assoc >= 0,
                self._obs_ap_wake_rem_s[np.maximum(prev_assoc, 0)],
                0.0,
            )
            wake_active_frac = np.clip(1.0 - ap_wake_per_ue / max(dt_ctrl, 1e-6), 0.0, 1.0)
            serving_rates = nom_rates * wake_active_frac

            interrupted_s = np.maximum(self._obs_ue_ho_rem_s, ap_wake_per_ue)
            active_frac = np.clip(1.0 - interrupted_s / max(dt_ctrl, 1e-6), 0.0, 1.0)
            realized_rates = nom_rates * active_frac
            ho_rem_snapshot = self._obs_ue_ho_rem_s.copy()

            self._obs_ue_ho_rem_s = np.maximum(0.0, self._obs_ue_ho_rem_s - dt_ctrl)
            self._obs_ap_wake_rem_s = np.maximum(0.0, self._obs_ap_wake_rem_s - dt_ctrl)

            p_break = power_model.compute_step_power(
                ap_states=prev_ap_states,
                prev_ap_states=self._prev_prev_ap_states,
                lighting_mode=lighting_mode,
                ue_associations=prev_assoc,
                wifi_utilization=realized_wf_util,
            )
            ctrl_power_w = (
                (p_break.p_total - p_break.p_trans)
                + (p_break.p_trans * power_model.dt) / max(dt_ctrl, 1e-6)
            )
            total_rate_mbps = float(np.sum(serving_rates))
            ee_step = total_rate_mbps / max(ctrl_power_w, 1e-6)
            ue_outage_mask = realized_rates < config.MIN_USER_RATE_MBPS
            n_outage_ues = int(np.sum(ue_outage_mask))
            outage_frac = n_outage_ues / max(n_ues, 1) if n_ues > 0 else 0.0
            n_wifi_ues = int(np.sum(prev_assoc == -1))
            wifi_excess = max(0.0, realized_wf_util - self.wifi_util_cap)

            # Pre-aggregate per-AP rates and served counts strictly for UEs in each
            # AP's own local footprint (so an empty u_bin==0 AP never gets fake credit
            # for stealing an already-served neighbor UE off another active AP).
            local_served_mask = (
                (prev_assoc[None, :] == np.arange(n_lifi, dtype=int)[:, None])
                & self._prev_local_masks
            )
            ap_ue_counts = np.sum(local_served_mask, axis=1)
            ap_rate_sums = local_served_mask.astype(np.float64) @ serving_rates
            ap_served_cnts = (
                local_served_mask.astype(np.float64)
                @ (serving_rates >= config.MIN_USER_RATE_MBPS).astype(np.float64)
            )
            # Multi-tick VHO/HHO weighted outage per UE for sleeping-AP attribution
            # Only attribute outages of UEs this AP could serve or ride through (pref_masks),
            # not UEs whose persistent blockage (>= vho_persist_s) already forced a handoff.
            ue_sleep_out_weight = np.where(
                ue_outage_mask,
                1.0 + ho_rem_snapshot / max(dt_ctrl, 1e-6),
                0.0,
            )
            ap_local_sleep_out = self._prev_pref_masks.astype(np.float64) @ ue_sleep_out_weight

            doze_comm_w = float(power_model.comm_power_lut[int(SleepTier.DOZE)])
            max_trans_j = max(float(np.max(power_model.trans_energy_mat)), 1e-6)
            max_q_curr = np.max(self.q_table[curr_states_enc], axis=1)

            step_rewards = np.empty(n_lifi, dtype=np.float64)
            for i in range(n_lifi):
                a_prev = int(self._prev_actions[i])
                prev_prev_t = int(self._prev_prev_ap_states[i])
                if self.step_idx > 1 and a_prev != prev_prev_t:
                    # Full flip penalty for all serving-tier transitions (suppresses
                    # FULL<->REDC thrashing on transient blockages); gentle save-state
                    # cost for LISTEN_CCA -> DOZE so empty APs never lock into LISTEN_CCA.
                    if prev_prev_t == SleepTier.LISTEN_CCA and a_prev == SleepTier.DOZE:
                        flip_i = float(
                            power_model.trans_energy_mat[prev_prev_t, a_prev] / max_trans_j
                        )
                    else:
                        flip_i = 1.0
                else:
                    flip_i = 0.0

                delta_p_i = (
                    float(power_model.comm_power_lut[a_prev]) - doze_comm_w
                    + (
                        config.BACKHAUL_PER_ACTIVE_AP_W
                        if a_prev >= SleepTier.REDUCED_CAP
                        else 0.0
                    )
                )
                ap_rate_i = float(ap_rate_sums[i])
                k_served_i = int(ap_served_cnts[i])

                ee_without_i = max(0.0, total_rate_mbps - ap_rate_i) / max(
                    ctrl_power_w - delta_p_i, 1e-6
                )
                wf_util_without_i = min(1.0, (n_wifi_ues + int(ap_ue_counts[i])) / 4.0)

                ee_ref = max(ee_step, ee_without_i, 1.0)
                d_ee_i = n_lifi * (ee_step - ee_without_i) / ee_ref

                if a_prev >= SleepTier.REDUCED_CAP:
                    out_without_i = (
                        min(1.0, (n_outage_ues + k_served_i) / max(n_ues, 1))
                        if n_ues > 0
                        else 0.0
                    )
                    d_out_i = outage_frac - out_without_i
                else:
                    d_out_i = (
                        min(1.0, float(ap_local_sleep_out[i]) / max(n_ues, 1))
                        if n_ues > 0
                        else 0.0
                    )

                d_wf_i = wifi_excess - max(0.0, wf_util_without_i - self.wifi_util_cap)

                r_i = (
                    self.w_ee * d_ee_i
                    - self.w_outage * d_out_i
                    - self.w_wifi_cap * d_wf_i
                    - self.w_flip * flip_i
                )
                step_rewards[i] = r_i

                s_prev = int(self._prev_states_enc[i])
                v_curr_i = float(max_q_curr[i])
                alpha_eff = max(
                    self.alpha_min,
                    self.alpha / (1.0 + 0.02 * self.visit_counts[s_prev, a_prev]),
                )
                if self.visit_counts[s_prev, a_prev] == 0:
                    self.r_est[s_prev, a_prev] = r_i
                else:
                    self.r_est[s_prev, a_prev] += alpha_eff * (
                        r_i - self.r_est[s_prev, a_prev]
                    )
                self.visit_counts[s_prev, a_prev] += 1

                self.v_next_cnt[s_prev] += 1
                v_lr = max(self.alpha_min, 1.0 / float(self.v_next_cnt[s_prev]))
                self.v_next_avg[s_prev] += v_lr * (v_curr_i - self.v_next_avg[s_prev])

                visited_a = self.visit_counts[s_prev] > 0
                self.q_table[s_prev, visited_a] = (
                    self.r_est[s_prev, visited_a] + self.gamma * self.v_next_avg[s_prev]
                )

            self.episode_rewards.append(float(np.mean(step_rewards)))

        # Step 4: Select 16 AP sleep tiers via shared Q-table (+ eval safety & dwell guards)
        ap_states = np.zeros(n_lifi, dtype=int)

        for i in range(n_lifi):
            s_i = int(curr_states_enc[i])
            u_bin_i = int(u_bins[i])

            if self.training:
                # Ensure each reached (s, a) gets a small minimum sample floor during
                # early/mid exploration (prevents Bernoulli starvation on blk=1 states)
                # while keeping late-training episodes smoothly greedy (epsilon -> 0.02).
                min_v = 4 if self.epsilon > 0.05 else 1
                under_explored = np.where(self.visit_counts[s_i] < min_v)[0]
                if len(under_explored) > 0:
                    ap_states[i] = int(self.rng.choice(under_explored))
                elif self.rng.random() < self.epsilon:
                    ap_states[i] = int(self.rng.integers(0, self.NUM_ACTIONS))
                else:
                    q_row = self.q_table[s_i]
                    best_val = float(np.max(q_row))
                    best_actions = np.where(np.abs(q_row - best_val) < 1e-12)[0]
                    ap_states[i] = int(self.rng.choice(best_actions))
            else:
                greedy_action = self._select_eval_action(s_i, u_bin_i)
                if self.use_dwell_guard and self.step_idx > 0:
                    prev_t = int(prev_ap_states[i])
                    if prev_serving[i] and greedy_action < prev_t:
                        self.ap_stepdown_streak_s[i] += dt_ctrl
                    else:
                        self.ap_stepdown_streak_s[i] = 0.0

                    if locked_awake[i]:
                        if prev_t == SleepTier.REDUCED_CAP and u_bin_i == 2:
                            ap_states[i] = int(SleepTier.FULL_ACTIVE)
                        else:
                            if greedy_action < prev_t:
                                self.dwell_suppressed_sleep_count += 1
                            ap_states[i] = prev_t
                    elif locked_asleep[i]:
                        if greedy_action >= SleepTier.REDUCED_CAP:
                            self.dwell_suppressed_wake_count += 1
                        ap_states[i] = prev_t
                    elif (
                        prev_serving[i]
                        and greedy_action < SleepTier.REDUCED_CAP
                        and self.ap_idle_streak_s[i] < self.ap_idle_persist_s - 1e-9
                    ):
                        self.dwell_suppressed_sleep_count += 1
                        ap_states[i] = prev_t
                    elif (
                        prev_serving[i]
                        and greedy_action < prev_t
                        and self.ap_stepdown_streak_s[i] < self.ap_idle_persist_s - 1e-9
                    ):
                        self.dwell_suppressed_sleep_count += 1
                        ap_states[i] = prev_t
                    else:
                        ap_states[i] = greedy_action
                else:
                    ap_states[i] = greedy_action

        # Step 5: Associate UEs on selected ap_states via shared ProposedAssociator
        assoc, checks, _ = self.associator.associate(
            lifi_sinr_db=lifi_sinr_db,
            eff_full_rate=eff_full_rate,
            smoothed_sinr_db=smoothed_sinr_db,
            inst_valid=inst_valid,
            wifi_rate_single_mbps=wifi_rate_single_mbps,
            ap_states=ap_states,
            prev_assoc=prev_assoc,
            power_model=power_model,
            step_idx=self.step_idx,
        )

        # Step 6: Update dwell timers & transition history buffers
        if self.step_idx > 0:
            flipped_aps = np.where(ap_states != prev_ap_states)[0]
            for ap_idx in flipped_aps:
                prev_t = int(prev_ap_states[ap_idx])
                new_t = int(ap_states[ap_idx])
                is_load_promotion = (
                    prev_t == SleepTier.REDUCED_CAP
                    and new_t == SleepTier.FULL_ACTIVE
                    and u_bins[ap_idx] == 2
                )
                if (not self.training) and not is_load_promotion:
                    req_dwell = (
                        self.min_wake_dwell_s
                        if prev_t >= SleepTier.REDUCED_CAP
                        else self.min_sleep_dwell_s
                    )
                    if self.ap_dwell_elapsed_s[ap_idx] < req_dwell - 1e-9:
                        self.sub_timer_flips_count += 1
                self.ap_dwell_elapsed_s[ap_idx] = 0.0
                # Record observable AP wake-up delay for next training reward step
                wake_d = config.LIFI_WAKEUP_DELAY_S.get((prev_t, new_t), 0.0)
                if wake_d > 0.0:
                    self._obs_ap_wake_rem_s[ap_idx] = max(
                        self._obs_ap_wake_rem_s[ap_idx], wake_d
                    )
            # Record observable HHO/VHO delays triggered by assoc transition
            if self._obs_ue_ho_rem_s is not None:
                for u in range(n_ues):
                    old_a, new_a = int(prev_assoc[u]), int(assoc[u])
                    if old_a == new_a or old_a == -2 or new_a == -2:
                        continue
                    if old_a >= 0 and new_a >= 0:
                        self._obs_ue_ho_rem_s[u] = max(
                            self._obs_ue_ho_rem_s[u], config.HHO_DELAY_S
                        )
                    elif (old_a >= 0 and new_a == -1) or (old_a == -1 and new_a >= 0):
                        self._obs_ue_ho_rem_s[u] = max(
                            self._obs_ue_ho_rem_s[u], config.VHO_DELAY_MEAN_S
                        )
            self._prev_prev_ap_states = prev_ap_states.copy()
        else:
            self.ap_dwell_elapsed_s[:] = (
                max(self.min_wake_dwell_s, self.min_sleep_dwell_s) + 1.0
            )
            self._prev_prev_ap_states = ap_states.copy()

        self._prev_states_enc = curr_states_enc.copy()
        self._prev_actions = ap_states.copy()
        self._prev_local_masks = curr_local_masks.copy()
        self._prev_pref_masks = curr_pref_masks.copy()
        self.step_idx += 1

        return ControlDecision(
            ap_states=ap_states,
            ue_associations=assoc,
            checks_performed=checks,
            wifi_cap_enforced=self.wifi_cap_enforced_count - wifi_cap_before,
        )


def get_week4_all_controllers(
    n_lifi_aps: int = 16,
    seed: int = 42,
    qtable_path: str | None = None,
) -> list[BaseSleepLBController]:
    """
    Return all 6 Week 4 controllers:
    4 Week 3 baselines + Proposed-Hyst + Proposed-QL (frozen eval mode).
    Raises FileNotFoundError if the required frozen Q-table file is missing.
    """
    target_path = config.QL_QTABLE_PATH if qtable_path is None else qtable_path
    if not os.path.exists(target_path):
        raise FileNotFoundError(
            f"Required frozen Q-table not found: '{target_path}'. "
            "Refusing to fall back silently to an all-zero Q-table."
        )
    return get_week4_controllers(n_lifi_aps=n_lifi_aps, seed=seed) + [
        TabularQLearningSleepLBController(
            n_lifi_aps=n_lifi_aps,
            training=False,
            epsilon=0.0,
            qtable_path=target_path,
            seed=seed,
        )
    ]


def get_week6_hardened_controllers(
    n_lifi_aps: int = 16,
    seed: int = 42,
    qtable_path: str | None = None,
) -> list[BaseSleepLBController]:
    """
    Return the exact 10-controller Week 6 hardened evaluation roster:
      1. Always-On
      2. Always-On (+Prop. Assoc)
      3. Random-Sleep
      4. Blockage-Blind (half-cap)
      5. Blockage-Blind (full-cap)
      6. Blockage-Blind (full-cap, +Prop. Assoc)
      7. Greedy-EE
      8. Greedy-EE (+Prop. Assoc + Guards)
      9. Proposed-Hyst
     10. Proposed-QL
    Raises FileNotFoundError if the required frozen Q-table file is missing.
    """
    target_path = config.QL_QTABLE_PATH if qtable_path is None else qtable_path
    if not os.path.exists(target_path):
        raise FileNotFoundError(
            f"Required frozen Q-table not found: '{target_path}'. "
            "Refusing to fall back silently to an all-zero Q-table."
        )
    return [
        AlwaysOnBaseline(n_lifi_aps=n_lifi_aps),
        AlwaysOnBaseline(
            n_lifi_aps=n_lifi_aps,
            use_proposed_assoc=True,
            name="Always-On (+Prop. Assoc)",
        ),
        RandomSleepBaseline(n_lifi_aps=n_lifi_aps, seed=seed),
        BlockageBlindTrafficBaseline(
            n_lifi_aps=n_lifi_aps,
            use_reduced_cap=True,
            use_proposed_assoc=False,
            name="Blockage-Blind (half-cap)",
        ),
        BlockageBlindTrafficBaseline(
            n_lifi_aps=n_lifi_aps,
            use_reduced_cap=False,
            use_proposed_assoc=False,
            name="Blockage-Blind (full-cap)",
        ),
        BlockageBlindTrafficBaseline(
            n_lifi_aps=n_lifi_aps,
            use_reduced_cap=False,
            use_proposed_assoc=True,
            name="Blockage-Blind (full-cap, +Prop. Assoc)",
        ),
        GreedyEEBaseline(
            n_lifi_aps=n_lifi_aps,
            use_proposed_assoc_and_guards=False,
            name="Greedy-EE",
        ),
        GreedyEEBaseline(
            n_lifi_aps=n_lifi_aps,
            use_proposed_assoc_and_guards=True,
            name="Greedy-EE (+Prop. Assoc + Guards)",
        ),
        HysteresisSleepLBController(n_lifi_aps=n_lifi_aps),
        TabularQLearningSleepLBController(
            n_lifi_aps=n_lifi_aps,
            training=False,
            epsilon=0.0,
            qtable_path=target_path,
            use_dwell_guard=True,
            seed=seed,
        ),
    ]


if __name__ == "__main__":
    # Quick standalone sanity test on synthetic 16-AP x 8-UE channel snapshot
    rng = np.random.default_rng(7)
    n_aps, n_ues = 16, 8
    pm = PowerModel(n_lifi_aps=n_aps, dt=0.01)

    sinr_db = rng.uniform(5.0, 18.0, size=(n_aps, n_ues))
    # Give each UE 1-2 strong LiFi APs
    for u in range(n_ues):
        ap_main = (u * 2) % n_aps
        sinr_db[ap_main, u] = rng.uniform(25.0, 36.0)
    lifi_rates = np.where(sinr_db >= 20.0, 20.0 * np.log2(1.0 + (np.e / (2 * np.pi)) * (10 ** (sinr_db / 10.0))), 0.0)
    wifi_rates = np.full(n_ues, 60.0)

    prev_states = np.full(n_aps, SleepTier.FULL_ACTIVE, dtype=int)
    prev_assoc = np.zeros(n_ues, dtype=int)

    print(f"{'Controller':<16} | {'Active APs':>10} | {'Wi-Fi UEs':>9} | {'Checks':>6} | {'Avg Mbps':>8} | {'P_tot (W)':>9}")
    print("-" * 74)
    for ctrl in get_week4_controllers(n_lifi_aps=n_aps):
        dec = ctrl.decide(sinr_db, lifi_rates, wifi_rates, prev_states, prev_assoc, "daylight", pm)
        rates, w_util = compute_effective_rates(lifi_rates, wifi_rates, dec.ap_states, dec.ue_associations, pm)
        pwr = pm.compute_step_power(dec.ap_states, prev_states, "daylight", dec.ue_associations, w_util)
        n_serving = int(np.sum(dec.ap_states >= SleepTier.REDUCED_CAP))
        n_wifi = int(np.sum(dec.ue_associations == -1))
        print(
            f"{ctrl.name:<16} | {n_serving:>10d} | {n_wifi:>9d} | {dec.checks_performed:>6d} | "
            f"{np.mean(rates):>8.2f} | {pwr.p_total:>9.2f}"
        )