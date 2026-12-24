"""
tests/test_serial_wake_blackout.py
Exploratory branch unit tests verifying serial wake + handover blackout
(blackout = T_wake + T_handover) and exact outage-cause conservation (< 1e-9).
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from power_model import HandoverDelayTracker, SleepTier
from run_experiments import (
    OutageCauseTracker,
    OperatingPoint,
    _make_controller,
    run_week6_episode,
)


@pytest.mark.parametrize(
    "prev_ap,prev_tier,new_tier,expected_wake_ticks,expected_ho_ticks",
    [
        # HHO (200 ms) + DOZE -> FULL_ACTIVE (50 ms) = 250 ms (25 ticks)
        (1, SleepTier.DOZE, SleepTier.FULL_ACTIVE, 5, 20),
        # VHO Wi-Fi -> LiFi (500 ms) + DOZE -> FULL_ACTIVE (50 ms) = 550 ms (55 ticks)
        (-1, SleepTier.DOZE, SleepTier.FULL_ACTIVE, 5, 50),
        # HHO (200 ms) + LISTEN_CCA -> FULL_ACTIVE (20 ms) = 220 ms (22 ticks)
        (1, SleepTier.LISTEN_CCA, SleepTier.FULL_ACTIVE, 2, 20),
        # HHO (200 ms) + REDUCED_CAP -> FULL_ACTIVE (10 ms) = 210 ms (21 ticks)
        (1, SleepTier.REDUCED_CAP, SleepTier.FULL_ACTIVE, 1, 20),
        # HHO (200 ms) onto already-awake AP (0 ms wake) = 200 ms (20 ticks)
        (1, SleepTier.FULL_ACTIVE, SleepTier.FULL_ACTIVE, 0, 20),
        # No HO + DOZE -> FULL_ACTIVE (50 ms) = 50 ms (5 ticks)
        (0, SleepTier.DOZE, SleepTier.FULL_ACTIVE, 5, 0),
        # No HO + REDUCED_CAP -> FULL_ACTIVE (10 ms) = 10 ms (1 tick)
        (0, SleepTier.REDUCED_CAP, SleepTier.FULL_ACTIVE, 1, 0),
    ],
)
def test_serial_blackout_exact_ticks_and_cause_attribution(
    prev_ap: int,
    prev_tier: SleepTier,
    new_tier: SleepTier,
    expected_wake_ticks: int,
    expected_ho_ticks: int,
) -> None:
    dt = 0.01
    ho = HandoverDelayTracker(
        n_users=1,
        n_lifi_aps=4,
        dt=dt,
        rng=np.random.default_rng(1),
        serial_wake_stacking=True,
    )
    oc = OutageCauseTracker(
        n_users=1,
        dt=dt,
        sinr_threshold_db=20.0,
        serial_wake_stacking=True,
    )

    prev_s = np.array([int(prev_tier), int(SleepTier.FULL_ACTIVE), 0, 0], dtype=int)
    new_s = np.array([int(new_tier), int(SleepTier.FULL_ACTIVE), 0, 0], dtype=int)
    prev_a = np.array([prev_ap], dtype=int)
    new_a = np.array([0], dtype=int)

    ho.apply_ap_transitions(prev_s, new_s)
    ho.apply_ue_handovers(prev_a, new_a)
    oc.record_handovers(prev_a, new_a, ho_tracker=ho)

    sinr = np.full((4, 1), 35.0)
    blackout = 0
    for _ in range(70):
        interrupted = ho.get_interrupted_mask(new_a)
        if interrupted[0]:
            blackout += 1
        delivered = np.array([0.0 if interrupted[0] else 100.0])
        oc.update(
            delivered_rates_mbps=delivered,
            ue_associations=new_a,
            ap_states=new_s,
            actual_lifi_sinr_db=sinr,
            ap_wakeup_remaining_s=ho.ap_wakeup_remaining_s,
        )
        oc.advance_timers(
            ue_associations=new_a,
            ap_wakeup_remaining_s=ho.ap_wakeup_remaining_s,
        )
        ho.advance_timers(ue_associations=new_a)

    assert blackout == expected_wake_ticks + expected_ho_ticks
    assert oc.wakeup_ticks == expected_wake_ticks
    if prev_ap == 1:
        assert oc.hho_ticks == expected_ho_ticks
        assert oc.vho_ticks == 0
    elif prev_ap == -1:
        assert oc.vho_ticks == expected_ho_ticks
        assert oc.hho_ticks == 0
    else:
        assert oc.hho_ticks == 0 and oc.vho_ticks == 0

    causes = oc.summary_pct()
    expected_outage_pct = 100.0 * blackout / 70.0
    assert abs(sum(causes.values()) - expected_outage_pct) < 1e-9


def test_serial_vho_to_wifi_unchanged() -> None:
    """Handover from LiFi to Wi-Fi has T_wake = 0 -> exact 500 ms (50 ticks)."""
    dt = 0.01
    ho = HandoverDelayTracker(
        n_users=1,
        n_lifi_aps=4,
        dt=dt,
        rng=np.random.default_rng(1),
        serial_wake_stacking=True,
    )
    prev_s = np.full(4, int(SleepTier.FULL_ACTIVE), dtype=int)
    new_s = prev_s.copy()
    prev_a = np.array([0], dtype=int)
    new_a = np.array([-1], dtype=int)

    ho.apply_ap_transitions(prev_s, new_s)
    ho.apply_ue_handovers(prev_a, new_a)

    blackout = 0
    for _ in range(70):
        if ho.get_interrupted_mask(new_a)[0]:
            blackout += 1
        ho.advance_timers(ue_associations=new_a)
    assert blackout == 50


def test_always_on_pa_bit_identical_and_sleepers_show_serial_wake_delta() -> None:
    """
    On a short dev episode:
      - Always-On (+Prop. Assoc) has zero AP wakes, so parallel and serial stacking
        must match bit-for-bit on EE and outage.
      - BB (full-cap, +Prop. Assoc) wakes DOZE -> FULL_ACTIVE frequently, so serial
        stacking must increase outage_wakeup_pct > 0, increase outage_pct, and
        keep flips_per_min / ho_per_s / p_total_avg_w bit-identical.
    """
    pt = OperatingPoint(
        sweep="lighting",
        setting_label="daylight",
        lighting_mode="daylight",
        blockage_level="nominal",
        orientation_mode="soltani_tilt",
        mobility_mode="varying_pause",
        speed_mps=1.5,
        n_ues=10,
    )
    qpath = str(ROOT_DIR / config.QL_QTABLE_PATH)

    ao_par = run_week6_episode(
        _make_controller("Always-On (+Prop. Assoc)", 16, 200, qpath),
        pt,
        duration_s=5.0,
        seed=200,
        serial_wake_stacking=False,
    )
    ao_ser = run_week6_episode(
        _make_controller("Always-On (+Prop. Assoc)", 16, 200, qpath),
        pt,
        duration_s=5.0,
        seed=200,
        serial_wake_stacking=True,
    )
    assert ao_par["ee_mbits_per_j"] == ao_ser["ee_mbits_per_j"]
    assert ao_par["outage_pct"] == ao_ser["outage_pct"]

    bb_par = run_week6_episode(
        _make_controller("Blockage-Blind (full-cap, +Prop. Assoc)", 16, 200, qpath),
        pt,
        duration_s=5.0,
        seed=200,
        serial_wake_stacking=False,
    )
    bb_ser = run_week6_episode(
        _make_controller("Blockage-Blind (full-cap, +Prop. Assoc)", 16, 200, qpath),
        pt,
        duration_s=5.0,
        seed=200,
        serial_wake_stacking=True,
    )
    assert bb_ser["flips_per_min"] == bb_par["flips_per_min"]
    assert bb_ser["ho_per_s"] == bb_par["ho_per_s"]
    assert bb_ser["p_total_avg_w"] == pytest.approx(bb_par["p_total_avg_w"], abs=1e-12)
    assert bb_ser["outage_wakeup_pct"] > bb_par["outage_wakeup_pct"]
    assert bb_ser["outage_pct"] > bb_par["outage_pct"]
    assert bb_ser["ee_mbits_per_j"] < bb_par["ee_mbits_per_j"]
