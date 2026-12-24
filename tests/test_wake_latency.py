"""
tests/test_wake_latency.py
Phase 1 wake-latency verification suite for hlwnet_sleep_lb:
  1. Forces an AP DOZE -> FULL_ACTIVE transition at tick t under multiple real
     controllers (Blockage-Blind (full-cap, +Prop. Assoc), Proposed-Hyst,
     Proposed-QL) through the shared PowerModel + HandoverDelayTracker +
     StreamingMetrics environment layer, asserting delivered bits == 0 for
     exact ceil(T_wake / dt) = 5 ticks and > 0 immediately afterwards, plus
     exact transition energy charged once.
  2. Verifies all 5 upward tier wake latencies in config.LIFI_WAKEUP_DELAY_S
     and zero wake latency on step-downs.
  3. Verifies 200 ms HHO, 500 ms VHO, parallel max(T_ho, T_wake) stacking, and
     OutageCauseTracker attribution & conservation (< 1e-9).
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from power_model import HandoverDelayTracker, PowerModel, SleepTier
from metrics import StreamingMetrics
from algorithms import (
    BlockageBlindTrafficBaseline,
    HysteresisSleepLBController,
    TabularQLearningSleepLBController,
    compute_effective_rates,
)
from run_experiments import OutageCauseTracker


def _make_controller(ctrl_name: str):
    qtable_path = str(ROOT_DIR / config.QL_QTABLE_PATH)
    if ctrl_name == "Blockage-Blind (full-cap, +Prop. Assoc)":
        return BlockageBlindTrafficBaseline(
            n_lifi_aps=16, use_reduced_cap=False, use_proposed_assoc=True
        )
    if ctrl_name == "Proposed-Hyst":
        return HysteresisSleepLBController(n_lifi_aps=16)
    if ctrl_name == "Proposed-QL":
        return TabularQLearningSleepLBController(
            n_lifi_aps=16,
            training=False,
            epsilon=0.0,
            qtable_path=qtable_path,
            use_dwell_guard=True,
            seed=42,
        )
    raise ValueError(f"Unknown controller: {ctrl_name}")


@pytest.mark.parametrize(
    "ctrl_name",
    [
        "Blockage-Blind (full-cap, +Prop. Assoc)",
        "Proposed-Hyst",
        "Proposed-QL",
    ],
)
def test_doze_to_full_active_wake_latency_multi_controller(ctrl_name: str) -> None:
    """
    Force AP 0 to transition DOZE -> FULL_ACTIVE at control tick t_wake = 20
    under each real controller (with UE 0 already anchored to AP 0 so no UE
    handover masks the wake-up blackout). Assert:
      - controller transitions AP 0 from DOZE -> FULL_ACTIVE at tick t_wake;
      - delivered bits == 0 for exact ceil(T_wake / dt) = 5 ticks [t_wake .. t_wake+4];
      - delivered bits > 0 for every tick >= t_wake + 5;
      - exact 0.15 J DOZE -> FULL_ACTIVE transition energy charged once.
    """
    n_aps, n_ues, dt = 16, 1, 0.01
    t_wake_s = config.LIFI_WAKEUP_DELAY_S[(int(SleepTier.DOZE), int(SleepTier.FULL_ACTIVE))]
    expected_wake_ticks = math.ceil(t_wake_s / dt - 1e-12)
    assert expected_wake_ticks == 5
    expected_e_trans = config.LIFI_TRANSITION_ENERGY_J[int(SleepTier.DOZE)][int(SleepTier.FULL_ACTIVE)]
    assert expected_e_trans == pytest.approx(0.15, abs=1e-12)

    ctrl = _make_controller(ctrl_name)
    ctrl.reset()

    pm = PowerModel(n_lifi_aps=n_aps, dt=dt)
    ho = HandoverDelayTracker(n_users=n_ues, n_lifi_aps=n_aps, dt=dt, rng=np.random.default_rng(7))
    outage_causes = OutageCauseTracker(n_users=n_ues, dt=dt, sinr_threshold_db=20.0)
    metrics = StreamingMetrics(n_users=n_ues, n_lifi_aps=n_aps, dt=dt)

    # Tick 0: AP 0 has no valid link (all APs DOZE); prime controller at step 0
    sinr_off = np.zeros((n_aps, n_ues), dtype=float)
    rate_off = np.zeros((n_aps, n_ues), dtype=float)
    wifi_low = np.array([12.0], dtype=float)

    # Strong valid link on AP 0 for tick >= t_wake_tick
    sinr_on = np.zeros((n_aps, n_ues), dtype=float)
    sinr_on[0, 0] = 36.0
    rate_on = np.zeros((n_aps, n_ues), dtype=float)
    rate_on[0, 0] = 160.0

    # Prime tick 0 so AP 0 is DOZE and dwell timer is expired (> min_sleep_dwell_s)
    d0 = ctrl.decide(
        sinr_off,
        rate_off,
        wifi_low,
        np.full(n_aps, SleepTier.DOZE, dtype=int),
        np.array([-2], dtype=int),
        "daylight",
        pm,
    )
    assert d0.ap_states[0] == SleepTier.DOZE

    ap_states = d0.ap_states.copy()
    # Anchor UE 0 to AP 0 prior to tick 20 so the wake event at tick 20 has zero UE handover
    assoc = np.array([0], dtype=int)
    t_wake_tick = 20
    n_ticks = 40

    bits_per_tick: list[float] = []
    for t in range(1, n_ticks):
        prev_ap_states = ap_states.copy()
        prev_assoc = assoc.copy()
        n_hho, n_vho = 0, 0

        cur_sinr = sinr_on if t >= t_wake_tick else sinr_off
        cur_rate = rate_on if t >= t_wake_tick else rate_off

        if t == t_wake_tick:
            dec = ctrl.decide(
                cur_sinr,
                cur_rate,
                wifi_low,
                prev_ap_states,
                prev_assoc,
                "daylight",
                pm,
            )
            ap_states = dec.ap_states.copy()
            assoc = dec.ue_associations.copy()
            assert prev_ap_states[0] == SleepTier.DOZE
            assert ap_states[0] == SleepTier.FULL_ACTIVE, (
                f"{ctrl_name} did not wake AP 0 to FULL_ACTIVE (got {ap_states[0]})"
            )
            assert assoc[0] == 0, (
                f"{ctrl_name} did not associate UE 0 with woken AP 0 (got {assoc[0]})"
            )
            ho.apply_ap_transitions(prev_ap_states, ap_states)
            n_hho, n_vho = ho.apply_ue_handovers(prev_assoc, assoc)
            outage_causes.record_handovers(prev_assoc, assoc, ho_tracker=ho)
            assert n_hho == 0 and n_vho == 0

        nominal_rates, wifi_util = compute_effective_rates(
            cur_rate, wifi_low, ap_states, assoc, pm
        )
        interrupted = ho.get_interrupted_mask(assoc)
        delivered = np.where(interrupted, 0.0, nominal_rates)

        outage_causes.update(
            delivered_rates_mbps=delivered,
            ue_associations=assoc,
            ap_states=ap_states,
            actual_lifi_sinr_db=cur_sinr,
            ap_wakeup_remaining_s=ho.ap_wakeup_remaining_s,
        )
        p_step = pm.compute_step_power(
            ap_states=ap_states,
            prev_ap_states=prev_ap_states,
            lighting_mode="daylight",
            ue_associations=assoc,
            wifi_utilization=wifi_util,
        )
        metrics.update(delivered, assoc, p_step, n_hho=n_hho, n_vho=n_vho)
        ho.advance_timers()

        tick_bits = float(delivered[0]) * 1e6 * dt
        bits_per_tick.append(tick_bits)

        if t_wake_tick <= t < t_wake_tick + expected_wake_ticks:
            assert tick_bits == 0.0, (
                f"{ctrl_name}: expected 0 bits during wake tick {t}, got {tick_bits}"
            )
        elif t >= t_wake_tick + expected_wake_ticks:
            assert tick_bits > 0.0, (
                f"{ctrl_name}: expected positive bits after wake latency at tick {t}, got {tick_bits}"
            )

    summary = metrics.summary()
    cause_pcts = outage_causes.summary_pct()
    assert abs(summary["trans_energy_j"] - expected_e_trans) < 1e-9
    # Exact 5 wake-outage ticks out of (n_ticks - 1) ticks
    expected_wake_pct = 100.0 * expected_wake_ticks / (n_ticks - 1)
    assert abs(cause_pcts["outage_wakeup_pct"] - expected_wake_pct) < 1e-9
    assert abs(sum(cause_pcts.values()) - 100.0 * summary["outage_probability"]) < 1e-9


@pytest.mark.parametrize(
    "prev_tier,new_tier,expected_ticks",
    [
        (SleepTier.DOZE, SleepTier.REDUCED_CAP, 5),
        (SleepTier.DOZE, SleepTier.FULL_ACTIVE, 5),
        (SleepTier.LISTEN_CCA, SleepTier.REDUCED_CAP, 2),
        (SleepTier.LISTEN_CCA, SleepTier.FULL_ACTIVE, 2),
        (SleepTier.REDUCED_CAP, SleepTier.FULL_ACTIVE, 1),
        (SleepTier.FULL_ACTIVE, SleepTier.REDUCED_CAP, 0),
        (SleepTier.FULL_ACTIVE, SleepTier.DOZE, 0),
        (SleepTier.DOZE, SleepTier.LISTEN_CCA, 0),
    ],
)
def test_all_tier_transitions_exact_wake_ticks(
    prev_tier: SleepTier, new_tier: SleepTier, expected_ticks: int
) -> None:
    """Verify exact ceil(T_wake / dt) blackout ticks for every tier pair in config.py."""
    dt = 0.01
    ho = HandoverDelayTracker(n_users=1, n_lifi_aps=4, dt=dt, rng=np.random.default_rng(1))
    prev_s = np.full(4, int(prev_tier), dtype=int)
    new_s = prev_s.copy()
    new_s[0] = int(new_tier)
    ho.apply_ap_transitions(prev_s, new_s)

    assoc = np.array([0], dtype=int)
    blackout = 0
    for _ in range(15):
        if ho.get_interrupted_mask(assoc)[0]:
            blackout += 1
        ho.advance_timers()
    assert blackout == expected_ticks


def test_handover_and_wake_latency_parallel_stacking() -> None:
    """
    Verify HHO (200 ms = 20 ticks) and VHO (500 ms = 50 ticks) stack in parallel
    (max(T_ho, T_wake)) with AP DOZE -> FULL_ACTIVE wake latency (50 ms = 5 ticks).
    """
    dt = 0.01
    for prev_ap, expected_ho_ticks in [(1, 20), (-1, 50)]:
        ho = HandoverDelayTracker(n_users=1, n_lifi_aps=4, dt=dt, rng=np.random.default_rng(2))
        prev_s = np.array([int(SleepTier.DOZE), int(SleepTier.FULL_ACTIVE), 0, 0], dtype=int)
        new_s = np.array([int(SleepTier.FULL_ACTIVE), int(SleepTier.FULL_ACTIVE), 0, 0], dtype=int)
        prev_a = np.array([prev_ap], dtype=int)
        new_a = np.array([0], dtype=int)

        ho.apply_ap_transitions(prev_s, new_s)
        n_hho, n_vho = ho.apply_ue_handovers(prev_a, new_a)
        assert (n_hho, n_vho) == ((1, 0) if prev_ap == 1 else (0, 1))

        blackout = 0
        for _ in range(70):
            if ho.get_interrupted_mask(new_a)[0]:
                blackout += 1
            ho.advance_timers()
        # Parallel stacking: max(20, 5) == 20 for HHO, max(50, 5) == 50 for VHO
        assert blackout == expected_ho_ticks
