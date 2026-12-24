"""
tests/test_week6_hardening.py
Phase 1 (and expandable to Phase 2) automated verification suite for the
Week 6 Pre-Manuscript Hardening Pass.

Phase 1 coverage:
  1. Bit-exact (==) golden parity against outputs/golden/pre_refactor.json
     on ALL 18 golden cases (seed 7 x 3 lighting modes + seeds 200-202 x 5 stress pts)
     for Always-On, Random-Sleep, Blockage-Blind (half-cap), Proposed-Hyst, Proposed-QL:
       - Exact == on every StreamingMetrics.summary() float
       - Exact == on every internal controller counter
       - Exact == on per-control-step ap_states & ue_associations SHA-256 hashes
       - Exact Q-table SHA-256 invariance
  2. Direct unit verification of Greedy-EE 200 ms transition-power amortization
  3. Direct unit tests for Greedy-EE (+Prop. Assoc + Guards):
       - Idle grace requires full 1.0 s (5 consecutive empty 200 ms steps)
       - Busy AP (load >= 1) is NOT idle and cannot jump to DOZE via forced eviction
       - Dwell timers enforced with sub_timer_flips == 0 on realistic dynamic episode
  4. Unit tests for Always-On (+Prop. Assoc) and Blockage-Blind (full-cap)
  5. Fail-fast FileNotFoundError for missing Q-table in controller factories
  6. Stationary 0.0 m/s MobilityModel zero-displacement & finiteness check
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from config import SimConfig
from mobility import MobilityModel
from power_model import PowerModel, SleepTier
from algorithms import (
    AlwaysOnBaseline,
    BlockageBlindTrafficBaseline,
    GreedyEEBaseline,
    HysteresisSleepLBController,
    ProposedAssociator,
    RandomSleepBaseline,
    TabularQLearningSleepLBController,
    compute_effective_rates,
    get_week4_all_controllers,
    get_week6_hardened_controllers,
)
from capture_golden import GoldenCase, run_golden_episode

GOLDEN_PATH = ROOT_DIR / "outputs" / "golden" / "pre_refactor.json"
UNCHANGED_CONTROLLERS = [
    "Always-On",
    "Random-Sleep",
    "Blockage-Blind",
    "Proposed-Hyst",
    "Proposed-QL",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_refactored_unchanged_controller(
    name: str,
    n_lifi_aps: int,
    ctrl_seed: int,
    qtable_path: str,
):
    if name == "Always-On":
        return AlwaysOnBaseline(n_lifi_aps=n_lifi_aps)
    if name == "Random-Sleep":
        return RandomSleepBaseline(n_lifi_aps=n_lifi_aps, seed=ctrl_seed)
    if name == "Blockage-Blind":
        return BlockageBlindTrafficBaseline(
            n_lifi_aps=n_lifi_aps, use_reduced_cap=True
        )
    if name == "Proposed-Hyst":
        return HysteresisSleepLBController(n_lifi_aps=n_lifi_aps)
    if name == "Proposed-QL":
        return TabularQLearningSleepLBController(
            n_lifi_aps=n_lifi_aps,
            training=False,
            epsilon=0.0,
            qtable_path=qtable_path,
            use_dwell_guard=True,
            seed=ctrl_seed,
        )
    raise ValueError(f"Unknown controller: {name}")


def _replay_golden_case_worker(
    args: tuple[dict, str],
) -> tuple[str, dict[str, dict]]:
    spec_dict, qtable_path = args
    case = GoldenCase(**spec_dict)
    n_aps = SimConfig().room.num_lifi_aps
    out: dict[str, dict] = {}
    for cname in UNCHANGED_CONTROLLERS:
        ctrl = _make_refactored_unchanged_controller(
            name=cname,
            n_lifi_aps=n_aps,
            ctrl_seed=case.ctrl_seed,
            qtable_path=qtable_path,
        )
        q_before = (
            ctrl.q_table.copy()
            if isinstance(ctrl, TabularQLearningSleepLBController)
            else None
        )
        out[cname] = run_golden_episode(controller=ctrl, case=case)
        if q_before is not None:
            assert np.array_equal(q_before, ctrl.q_table), (
                f"In-memory Q-table mutated on {case.case_id}"
            )
    return case.case_id, out


class TestGoldenBitExactParity:
    """Verify exact == equality (0 ULP drift) against outputs/golden/pre_refactor.json."""

    def test_all_18_cases_bit_exact_metrics_counters_and_trajectories(self) -> None:
        assert GOLDEN_PATH.exists(), f"Golden snapshot missing: {GOLDEN_PATH}"
        with GOLDEN_PATH.open("r", encoding="utf-8") as f:
            golden = json.load(f)

        qtable_path = ROOT_DIR / config.QL_QTABLE_PATH
        assert _sha256_file(qtable_path) == golden["qtable_sha256"]

        case_items = [
            (cdata["spec"], str(qtable_path)) for cdata in golden["cases"].values()
        ]
        replayed: dict[str, dict[str, dict]] = {}
        with ProcessPoolExecutor(max_workers=4) as ex:
            for cid, res in ex.map(_replay_golden_case_worker, case_items):
                replayed[cid] = res

        assert _sha256_file(qtable_path) == golden["qtable_sha256"]

        for cid, cdata in golden["cases"].items():
            for cname in UNCHANGED_CONTROLLERS:
                exp = cdata["controllers"][cname]
                got = replayed[cid][cname]

                assert got["n_ctrl_steps"] == exp["n_ctrl_steps"], (
                    f"{cid}/{cname}: n_ctrl_steps mismatch"
                )
                assert got["ap_states_sha256"] == exp["ap_states_sha256"], (
                    f"{cid}/{cname}: ap_states trajectory SHA-256 diverged!"
                )
                assert got["ue_associations_sha256"] == exp["ue_associations_sha256"], (
                    f"{cid}/{cname}: ue_associations trajectory SHA-256 diverged!"
                )
                assert got["counters"] == exp["counters"], (
                    f"{cid}/{cname}: counters mismatch: got={got['counters']} exp={exp['counters']}"
                )
                assert set(got["summary"].keys()) == set(exp["summary"].keys())
                for k, exp_v in exp["summary"].items():
                    got_v = got["summary"][k]
                    assert got_v == exp_v, (
                        f"{cid}/{cname}: summary[{k}] drifted: got={got_v!r} vs exp={exp_v!r}"
                    )


class TestGreedyEEFixesAndGuards:
    """Verify Greedy-EE 200 ms amortization fix and strict guarded-Greedy invariants."""

    def test_greedy_ee_amortizes_transition_energy_over_control_interval(self) -> None:
        pm = PowerModel(n_lifi_aps=16, dt=0.01)
        greedy = GreedyEEBaseline(n_lifi_aps=16, control_interval_s=0.20)
        greedy.step_idx = 1  # Simulate t > 0 so prev_ap_states applies

        prev_states = np.full(16, SleepTier.DOZE, dtype=int)
        cand_states = prev_states.copy()
        cand_states[0] = SleepTier.FULL_ACTIVE  # Single DOZE -> FULL_ACTIVE wake (0.15 J)

        lifi_rate = np.zeros((16, 1), dtype=float)
        lifi_rate[0, 0] = 100.0
        wifi_rate = np.array([50.0], dtype=float)
        assoc = np.array([0], dtype=int)

        ee, n_out = greedy._compute_ctrl_ee_and_outage(
            lifi_rate_full_mbps=lifi_rate,
            wifi_rate_single_mbps=wifi_rate,
            cand_states=cand_states,
            assoc=assoc,
            prev_ap_states=prev_states,
            lighting_mode="daylight",
            power_model=pm,
        )
        assert n_out == 0

        p_step = pm.compute_step_power(
            ap_states=cand_states,
            prev_ap_states=prev_states,
            lighting_mode="daylight",
            ue_associations=assoc,
            wifi_utilization=0.0,
        )
        # p_step.p_trans is 0.15 / 0.01 = 15.0 W; amortized over 0.20 s is 0.75 W
        assert np.isclose(p_step.p_trans, 15.0, atol=1e-12)
        expected_power_w = (p_step.p_total - p_step.p_trans) + (0.15 / 0.20)
        expected_ee = 100.0e6 / expected_power_w
        wrong_legacy_ee = 100.0e6 / p_step.p_total

        assert np.isclose(ee, expected_ee, rtol=1e-12, atol=0.0)
        assert ee > 1.3 * wrong_legacy_ee

    def test_guarded_greedy_idle_grace_requires_full_1s_including_current_step(self) -> None:
        """
        Isolate idle-persist guard (min_wake_dwell_s=0.0, ap_idle_persist_s=1.0, dt_ctrl=0.2):
          - Step 0: UE 0 covered strongly by AP 0 -> AP 0 FULL_ACTIVE (streak = 0.0).
          - Steps 1..4: UE 0 loses LiFi coverage -> AP 0 has 0 UEs, prospective idle = 0.2..0.8 s < 1.0 s -> MUST stay FULL_ACTIVE!
          - Step 5: 5th consecutive empty step (prospective idle = 1.0 s) -> AP 0 may enter DOZE!
        """
        pm = PowerModel(n_lifi_aps=4, dt=0.01)
        ctrl = GreedyEEBaseline(
            n_lifi_aps=4,
            use_proposed_assoc_and_guards=True,
            control_interval_s=0.20,
            ap_idle_persist_s=1.00,
            min_wake_dwell_s=0.0,
            min_sleep_dwell_s=0.0,
        )

        # Step 0: UE 0 strongly under AP 0
        sinr_0 = np.full((4, 1), 0.0)
        rate_0 = np.zeros((4, 1))
        sinr_0[0, 0] = 35.0
        rate_0[0, 0] = 180.0
        wifi_rate = np.array([30.0])

        d0 = ctrl.decide(
            sinr_0,
            rate_0,
            wifi_rate,
            np.full(4, SleepTier.FULL_ACTIVE, dtype=int),
            np.array([-2]),
            "daylight",
            pm,
        )
        assert d0.ap_states[0] == SleepTier.FULL_ACTIVE
        assert d0.ue_associations[0] == 0
        assert ctrl.ap_idle_streak_s[0] == 0.0

        # Steps 1..8: AP 0 loses UE 0 completely (SINR = 0 dB).
        # Note: ride-through holds UE 0 on AP 0 for vho_persist_s=0.60 s (steps 1, 2: drop=0.2, 0.4 < 0.6),
        # so UE 0 actually vacates AP 0 at step 3 (drop=0.6 s -> Wi-Fi)!
        # Let's disable ride-through by setting hho/vho persist = 0.0 on the associator
        # so AP 0 becomes genuinely empty IMMEDIATELY on step 1!
        ctrl.associator.hho_persist_s = 0.0
        ctrl.associator.vho_persist_s = 0.0

        sinr_empty = np.full((4, 1), 0.0)
        rate_empty = np.zeros((4, 1))
        prev_s = d0.ap_states.copy()
        prev_a = d0.ue_associations.copy()

        for step in range(1, 5):
            dec = ctrl.decide(
                sinr_empty, rate_empty, wifi_rate, prev_s, prev_a, "daylight", pm
            )
            assert dec.ue_associations[0] == -1, f"Step {step}: UE should be on Wi-Fi"
            assert dec.ap_states[0] == SleepTier.FULL_ACTIVE, (
                f"Step {step} (prospective_idle={step * 0.2:.1f}s < 1.0s): "
                f"AP 0 slept prematurely! state={dec.ap_states[0]}"
            )
            assert np.isclose(ctrl.ap_idle_streak_s[0], step * 0.2, atol=1e-9)
            prev_s = dec.ap_states.copy()
            prev_a = dec.ue_associations.copy()

        # Step 5: 5th consecutive empty step (prospective_idle = 0.8 + 0.2 = 1.0 s) -> now sleeps!
        dec5 = ctrl.decide(
            sinr_empty, rate_empty, wifi_rate, prev_s, prev_a, "daylight", pm
        )
        assert dec5.ap_states[0] == SleepTier.DOZE, (
            f"Step 5 (prospective_idle=1.0s): expected AP 0 to sleep, got {dec5.ap_states[0]}"
        )
        assert ctrl.sub_timer_flips_count == 0

    def test_guarded_greedy_forbids_evicting_busy_ap_to_bypass_idle_grace(self) -> None:
        """
        A busy serving AP (curr_load == 1) is NOT idle: even if turning it to DOZE
        would push its UE onto another active AP or Wi-Fi with higher EE and 0 outage,
        Greedy-EE (+Prop. Assoc + Guards) must NOT jump that busy AP directly to DOZE!
        """
        pm = PowerModel(n_lifi_aps=4, dt=0.01)
        ctrl = GreedyEEBaseline(
            n_lifi_aps=4,
            use_proposed_assoc_and_guards=True,
            control_interval_s=0.20,
            ap_idle_persist_s=1.00,
            min_wake_dwell_s=0.0,
            min_sleep_dwell_s=0.0,
        )

        # Step 0: UE 0 strongly under AP 0, UE 1 strongly under AP 1 -> both AP 0 & AP 1 FULL_ACTIVE
        sinr = np.zeros((4, 2))
        rate = np.zeros((4, 2))
        sinr[0, 0] = 35.0
        rate[0, 0] = 160.0
        sinr[1, 1] = 35.0
        rate[1, 1] = 160.0
        wifi_rate = np.array([20.0, 20.0])

        d0 = ctrl.decide(
            sinr,
            rate,
            wifi_rate,
            np.full(4, SleepTier.FULL_ACTIVE, dtype=int),
            np.array([-2, -2]),
            "daylight",
            pm,
        )
        assert d0.ap_states[0] == SleepTier.FULL_ACTIVE
        assert d0.ap_states[1] == SleepTier.FULL_ACTIVE
        assert d0.ue_associations[0] == 0
        assert d0.ue_associations[1] == 1

        # Step 1: UE 0's link to AP 0 drops slightly to 22 Mbps (still valid > 20 dB),
        # while UE 0 also sees AP 1 at 21 Mbps (so HHO margin 1.28 keeps UE 0 on AP 0
        # when AP 0 is awake, BUT if AP 0 were turned to DOZE, UE 0 would move to AP 1
        # and save ~5 W with > 10 Mbps rate -> higher EE!).
        # Because AP 0 is serving UE 0 (curr_load == 1), it is NOT idle and MUST NOT enter DOZE!
        sinr1 = np.zeros((4, 2))
        rate1 = np.zeros((4, 2))
        sinr1[0, 0] = 21.0
        rate1[0, 0] = 22.0
        sinr1[1, 0] = 20.8
        rate1[1, 0] = 21.0
        sinr1[1, 1] = 35.0
        rate1[1, 1] = 160.0

        d1 = ctrl.decide(
            sinr1,
            rate1,
            wifi_rate,
            d0.ap_states,
            d0.ue_associations,
            "daylight",
            pm,
        )
        assert d1.ap_states[0] >= SleepTier.REDUCED_CAP, (
            f"Busy AP 0 was illegally forced to DOZE by user eviction! state={d1.ap_states[0]}"
        )
        assert ctrl.sub_timer_flips_count == 0

    def test_guarded_greedy_zero_sub_timer_flips_in_dynamic_episode(self) -> None:
        case = GoldenCase(
            case_id="guarded_greedy_smoke",
            lighting_mode="daylight",
            blockage_level="nominal",
            orientation_mode="soltani_tilt",
            mobility_mode="varying_pause",
            speed_mps=1.5,
            n_ues=10,
            duration_s=10.0,
            seed=299,
            ctrl_seed=3299,
        )
        ctrl = GreedyEEBaseline(n_lifi_aps=16, use_proposed_assoc_and_guards=True)
        res = run_golden_episode(controller=ctrl, case=case)
        assert res["counters"]["sub_timer_flips_count"] == 0
        assert res["counters"]["blockage_ridethrough_count"] > 0
        assert np.isfinite(res["summary"]["energy_efficiency_mbits_per_joule"])


class TestFairAndDeconfoundedBaselines:
    """Verify Always-On (+Prop. Assoc), Blockage-Blind (full-cap), factory hygiene, and 0 m/s mobility."""

    def test_always_on_proposed_assoc_keeps_all_aps_full_active_and_caps_wifi(self) -> None:
        case = GoldenCase(
            case_id="aon_prop_30ue",
            lighting_mode="daylight",
            blockage_level="nominal",
            orientation_mode="soltani_tilt",
            mobility_mode="varying_pause",
            speed_mps=1.5,
            n_ues=30,
            duration_s=5.0,
            seed=299,
            ctrl_seed=3299,
        )
        ctrl = AlwaysOnBaseline(n_lifi_aps=16, use_proposed_assoc=True)
        assert ctrl.name == "Always-On (+Prop. Assoc)"
        res = run_golden_episode(controller=ctrl, case=case)

        assert res["summary"]["sleep_flip_rate_per_min"] == 0.0
        p_comm_avg = res["summary"]["comm_energy_j"] / res["summary"]["sim_duration_s"]
        assert np.isclose(p_comm_avg, 16.0 * config.LIFI_COMM_POWER_W[3], atol=1e-6)
        assert res["counters"]["blockage_ridethrough_count"] > 0
        assert res["counters"]["wifi_cap_enforced_count"] > 0

    def test_blockage_blind_full_cap_never_uses_reduced_cap(self) -> None:
        pm = PowerModel(n_lifi_aps=16, dt=0.01)
        ctrl_full = BlockageBlindTrafficBaseline(n_lifi_aps=16, use_reduced_cap=False)
        ctrl_half = BlockageBlindTrafficBaseline(n_lifi_aps=16, use_reduced_cap=True)
        assert ctrl_full.name == "Blockage-Blind (full-cap)"
        assert ctrl_half.name == "Blockage-Blind"

        rng = np.random.default_rng(123)
        prev_states = np.full(16, SleepTier.FULL_ACTIVE, dtype=int)
        prev_assoc = np.full(10, -2, dtype=int)
        for _ in range(30):
            sinr = rng.uniform(0.0, 38.0, size=(16, 10))
            rates = np.where(sinr >= 20.0, 120.0, 0.0)
            wifi = np.full(10, 60.0)
            dec_full = ctrl_full.decide(
                sinr, rates, wifi, prev_states, prev_assoc, "nighttime", pm
            )
            assert not np.any(dec_full.ap_states == SleepTier.REDUCED_CAP)
            assert not np.any(dec_full.ap_states == SleepTier.LISTEN_CCA)
            assert set(np.unique(dec_full.ap_states)).issubset(
                {int(SleepTier.DOZE), int(SleepTier.FULL_ACTIVE)}
            )
            prev_states = dec_full.ap_states
            prev_assoc = dec_full.ue_associations

    def test_missing_qtable_raises_file_not_found(self, tmp_path: Path) -> None:
        missing = str(tmp_path / "does_not_exist.npy")
        with pytest.raises(FileNotFoundError):
            get_week4_all_controllers(qtable_path=missing)
        with pytest.raises(FileNotFoundError):
            get_week6_hardened_controllers(qtable_path=missing)

    def test_week6_hardened_roster_exact_names_and_order(self) -> None:
        ctrls = get_week6_hardened_controllers(
            n_lifi_aps=16,
            seed=42,
            qtable_path=str(ROOT_DIR / config.QL_QTABLE_PATH),
        )
        names = [c.name for c in ctrls]
        assert names == [
            "Always-On",
            "Always-On (+Prop. Assoc)",
            "Random-Sleep",
            "Blockage-Blind (half-cap)",
            "Blockage-Blind (full-cap)",
            "Blockage-Blind (full-cap, +Prop. Assoc)",
            "Greedy-EE",
            "Greedy-EE (+Prop. Assoc + Guards)",
            "Proposed-Hyst",
            "Proposed-QL",
        ]

    def test_blockage_blind_full_cap_proposed_assoc_pure_sleep_policy(self) -> None:
        """
        Verify Blockage-Blind (full-cap, +Prop. Assoc):
          - Uses ProposedAssociator(order_by="smoothed_rate") (triggers ride-through & Wi-Fi cap)
          - Sleeps 0-UE APs immediately to DOZE and sets >=1-UE APs to FULL_ACTIVE (never REDUCED_CAP)
          - Has NO dwell or idle-grace guards (sleeps immediately on first empty step)
          - Incurs real wake-up energy (p_trans > 0) in dynamic episodes.
        """
        from run_experiments import OperatingPoint, run_week6_episode

        ctrl = BlockageBlindTrafficBaseline(
            n_lifi_aps=16, use_reduced_cap=False, use_proposed_assoc=True
        )
        assert ctrl.name == "Blockage-Blind (full-cap, +Prop. Assoc)"
        assert ctrl.associator is not None and ctrl.associator.order_by == "smoothed_rate"

        # Verify immediate sleep with NO idle-grace or wake-dwell hold
        pm = PowerModel(n_lifi_aps=4, dt=0.01)
        c4 = BlockageBlindTrafficBaseline(
            n_lifi_aps=4, use_reduced_cap=False, use_proposed_assoc=True
        )
        c4.associator.hho_persist_s = 0.0
        c4.associator.vho_persist_s = 0.0
        sinr0 = np.zeros((4, 1)); sinr0[0, 0] = 35.0
        rate0 = np.zeros((4, 1)); rate0[0, 0] = 160.0
        d0 = c4.decide(sinr0, rate0, np.array([40.0]), np.full(4, 3), np.array([-2]), "daylight", pm)
        assert d0.ap_states[0] == SleepTier.FULL_ACTIVE
        assert np.all(d0.ap_states[1:] == SleepTier.DOZE)
        # Next tick AP 0 becomes empty -> sleeps immediately to DOZE (no dwell/idle hold)
        d1 = c4.decide(np.zeros((4, 1)), np.zeros((4, 1)), np.array([40.0]), d0.ap_states, d0.ue_associations, "daylight", pm)
        assert d1.ap_states[0] == SleepTier.DOZE

        # Dynamic 5 s episode at 30 UEs: verify ride-through, Wi-Fi cap, flips, and p_trans > 0
        pt = OperatingPoint(
            sweep="density",
            setting_label="day_30ue",
            lighting_mode="daylight",
            blockage_level="nominal",
            orientation_mode="soltani_tilt",
            mobility_mode="varying_pause",
            speed_mps=1.5,
            n_ues=30,
        )
        row = run_week6_episode(controller=ctrl, point=pt, duration_s=5.0, seed=299)
        assert ctrl.blockage_ridethrough_count > 0
        assert int(row["wifi_cap_enforced_count"]) > 0
        assert float(row["flips_per_min"]) > 0.0
        assert float(row["p_trans_avg_w"]) > 0.0

    def test_mobility_zero_speed_stationary_finite(self) -> None:
        cfg = SimConfig()
        mob = MobilityModel(
            num_users=10,
            cfg=cfg,
            mode="constant",
            v_min=0.0,
            v_max=0.0,
            seed=200,
        )
        pos_init = mob.pos.copy()
        for _ in range(3000):
            pos = mob.step()
            assert np.all(np.isfinite(pos))
        assert np.array_equal(mob.pos, pos_init)


class TestOutageCauseClassification:
    """Known-scenario unit tests verifying each of the 6 outage labels and priority order."""

    def test_each_of_six_causes_isolated(self) -> None:
        from run_experiments import OutageCauseTracker

        ap_states = np.full(4, SleepTier.FULL_ACTIVE, dtype=int)
        valid_sinr = np.full((4, 1), 35.0)
        no_wake = np.zeros(4)

        # 1. HHO blackout alone
        t1 = OutageCauseTracker(n_users=1, dt=0.01)
        t1.record_handovers(np.array([0]), np.array([1]))
        t1.update(np.array([0.0]), np.array([1]), ap_states, valid_sinr, no_wake)
        p1 = t1.summary_pct()
        assert p1["outage_hho_pct"] == 100.0
        assert sum(v for k, v in p1.items() if k != "outage_hho_pct") == 0.0

        # 2. VHO blackout alone
        t2 = OutageCauseTracker(n_users=1, dt=0.01)
        t2.record_handovers(np.array([0]), np.array([-1]))
        t2.update(np.array([0.0]), np.array([-1]), ap_states, valid_sinr, no_wake)
        p2 = t2.summary_pct()
        assert p2["outage_vho_pct"] == 100.0
        assert sum(v for k, v in p2.items() if k != "outage_vho_pct") == 0.0

        # 3. AP wake-up blackout alone
        t3 = OutageCauseTracker(n_users=1, dt=0.01)
        wake = np.array([0.05, 0.0, 0.0, 0.0])
        t3.update(np.array([0.0]), np.array([0]), ap_states, valid_sinr, wake)
        p3 = t3.summary_pct()
        assert p3["outage_wakeup_pct"] == 100.0
        assert sum(v for k, v in p3.items() if k != "outage_wakeup_pct") == 0.0

        # 4. LiFi link loss alone (serving AP blocked / below 20 dB SINR, no HO/wake)
        t4 = OutageCauseTracker(n_users=1, dt=0.01)
        low_sinr = np.full((4, 1), 5.0)
        t4.update(np.array([0.0]), np.array([0]), ap_states, low_sinr, no_wake)
        p4 = t4.summary_pct()
        assert p4["outage_lifi_link_loss_pct"] == 100.0
        assert sum(v for k, v in p4.items() if k != "outage_lifi_link_loss_pct") == 0.0

        # 5. Wi-Fi congestion/capacity shortfall alone (assoc == -1, rate = 6.0 < 10.0 Mbps)
        t5 = OutageCauseTracker(n_users=1, dt=0.01)
        t5.update(np.array([6.0]), np.array([-1]), ap_states, valid_sinr, no_wake)
        p5 = t5.summary_pct()
        assert p5["outage_wifi_cap_pct"] == 100.0
        assert sum(v for k, v in p5.items() if k != "outage_wifi_cap_pct") == 0.0

        # 6. LiFi TDMA / reduced-cap shortfall alone (valid SINR >= 20 dB, rate = 8.0 < 10.0 Mbps)
        t6 = OutageCauseTracker(n_users=1, dt=0.01)
        t6.update(np.array([8.0]), np.array([0]), ap_states, valid_sinr, no_wake)
        p6 = t6.summary_pct()
        assert p6["outage_lifi_cap_pct"] == 100.0
        assert sum(v for k, v in p6.items() if k != "outage_lifi_cap_pct") == 0.0
        assert t6.unassigned_outage_ticks == 0

        # 7. Non-outage (>= 10 Mbps) contributes 0 to all causes
        t7 = OutageCauseTracker(n_users=1, dt=0.01)
        t7.update(np.array([15.0]), np.array([0]), ap_states, valid_sinr, no_wake)
        assert sum(t7.summary_pct().values()) == 0.0

    def test_priority_precedence_on_simultaneous_conditions(self) -> None:
        from run_experiments import OutageCauseTracker

        ap_states = np.full(4, SleepTier.FULL_ACTIVE, dtype=int)
        low_sinr = np.full((4, 1), 5.0)
        wake = np.array([0.05, 0.05, 0.0, 0.0])

        # Priority 1 (HHO) beats Priority 2 (VHO), Priority 3 (Wake-up), Priority 4 (Link loss)
        t = OutageCauseTracker(n_users=1, dt=0.01)
        t.record_handovers(np.array([0]), np.array([-1]))  # starts VHO (0.5 s)
        t.record_handovers(np.array([0]), np.array([1]))   # starts HHO (0.2 s)
        t.update(np.array([0.0]), np.array([1]), ap_states, low_sinr, wake)
        assert t.summary_pct()["outage_hho_pct"] == 100.0

        # Priority 2 (VHO) beats Priority 5 (Wi-Fi cap)
        t2 = OutageCauseTracker(n_users=1, dt=0.01)
        t2.record_handovers(np.array([0]), np.array([-1]))
        t2.update(np.array([0.0]), np.array([-1]), ap_states, low_sinr, np.zeros(4))
        assert t2.summary_pct()["outage_vho_pct"] == 100.0

        # Priority 3 (Wake-up) beats Priority 4 (Link loss)
        t3 = OutageCauseTracker(n_users=1, dt=0.01)
        t3.update(np.array([0.0]), np.array([0]), ap_states, low_sinr, wake)
        assert t3.summary_pct()["outage_wakeup_pct"] == 100.0


class TestFreezeGuardAndStatsPipeline:
    """Verify source-only clean-tree guard, 31->27 deduplication, Holm, and TOST math."""

    def test_clean_tree_guard_excludes_generated_output_dirs(self) -> None:
        from run_experiments import check_source_tree_and_freeze_tag

        info = check_source_tree_and_freeze_tag(require_freeze=False)
        # outputs/golden/pre_refactor.json exists untracked right now and MUST be excluded
        for p in info["dirty_source_paths"]:
            assert not str(p).startswith("outputs/golden/"), (
                f"Generated outputs/golden/ should be excluded from dirty_source_paths, got {p}"
            )
            assert not str(p).startswith("outputs/week6_final/")
            assert not str(p).startswith("outputs/week6_dev/")
            assert not str(p).startswith("outputs/week6_smoke/")

    def test_deduplication_31_to_27_and_mismatch_detection(self) -> None:
        from run_experiments import build_sweep_matrix
        from analyze_week6_stats import deduplicate_raw_rows

        matrix = build_sweep_matrix()
        fake_rows: list[dict[str, float | int | str]] = []
        for s_name, pts in matrix.items():
            for pt in pts:
                # Deterministic value derived purely from physical key
                base_ee = 10.0 + (2.0 if pt.lighting_mode == "daylight" else 0.0) + 0.1 * pt.n_ues
                fake_rows.append(
                    {
                        "sweep": s_name,
                        "setting_label": pt.setting_label,
                        "lighting_mode": pt.lighting_mode,
                        "blockage_level": pt.blockage_level,
                        "orientation_mode": pt.orientation_mode,
                        "mobility_mode": pt.mobility_mode,
                        "speed_mps": pt.speed_mps,
                        "n_ues": pt.n_ues,
                        "controller": "Proposed-Hyst",
                        "seed": 200,
                        "ee_mbits_per_j": base_ee,
                        "avg_throughput_mbps": 80.0,
                        "outage_pct": 30.0,
                        "flips_per_min": 150.0,
                        "ho_per_s": 7.5,
                    }
                )
        assert len(fake_rows) == 31
        dedup, unique_keys, _ = deduplicate_raw_rows(fake_rows)
        assert len(unique_keys) == 27
        assert len(dedup) == 27

        # Corrupt one cross-sweep duplicate (density/day_10ue) -> must raise AssertionError
        for r in fake_rows:
            if r["sweep"] == "density" and r["setting_label"] == "day_10ue":
                r["ee_mbits_per_j"] = 999.0
        with pytest.raises(AssertionError):
            deduplicate_raw_rows(fake_rows)

    def test_holm_bonferroni_and_paired_tost_math(self) -> None:
        from analyze_week6_stats import holm_bonferroni, paired_test_stats, paired_tost_relative

        # Hand-verified Holm step-down on [0.01, 0.04, 0.03, 0.20]
        # Sorted: (0, 0.01)*4=0.04, (2, 0.03)*3=0.09, (1, 0.04)*2=0.08->max=0.09, (3, 0.20)*1=0.20
        adj = holm_bonferroni([0.01, 0.04, 0.03, 0.20])
        assert np.allclose(adj, [0.04, 0.09, 0.09, 0.20], atol=1e-12)

        # Paired TOST: tight +0.5% relative difference well within +/-3.0% -> equivalent=True
        rng = np.random.default_rng(7)
        b = np.full(15, 10.0) + rng.normal(0.0, 0.2, size=15)
        a_close = b * (1.0 + 0.005 + rng.normal(0.0, 0.003, size=15))
        res_eq = paired_tost_relative(a_close, b, margin=0.03, alpha=0.05)
        assert res_eq["equivalent"] is True
        assert res_eq["p_tost"] < 0.05

        # Paired TOST: +5.0% relative difference outside +/-3.0% -> equivalent=False
        a_far = b * (1.0 + 0.05 + rng.normal(0.0, 0.003, size=15))
        res_neq = paired_tost_relative(a_far, b, margin=0.03, alpha=0.05)
        assert res_neq["equivalent"] is False
        assert res_neq["p_tost"] > 0.5

        # Zero-variance paired_test_stats safe (no NaN)
        st0 = paired_test_stats(np.ones(10), np.ones(10))
        assert st0["diff_mean"] == 0.0 and st0["p_raw"] == 1.0 and np.isfinite(st0["t_stat"])


    def test_primary_holm_M216_unique_raw_p_per_hypothesis_and_metric(self) -> None:
        """
        Phase 2.2 check: verify each (claim_id, point_id) in primary_holm_M216.csv
        computes its own p_raw from its own metric column (and confirm P4 EE vs.
        P6 Outage NI at mobility_orient/tilt_5.0mps have distinct p_raw values,
        only sharing p_holm via standard Holm-Bonferroni monotonicity clamping).
        """
        import csv
        from analyze_week6_stats import run_analysis

        dev_dir = ROOT_DIR / "outputs" / "week6_dev"
        assert (dev_dir / "raw" / "week6_lighting_raw.csv").is_file()
        res = run_analysis(dev_dir)
        assert res["primary_family_M"] == 216

        rows = list(csv.DictReader((dev_dir / "stats" / "primary_holm_M216.csv").open("r", encoding="utf-8")))
        assert len(rows) == 216

        idx = {(r["claim_id"], r["point_id"]): r for r in rows}
        assert len(idx) == 216

        p4_tilt = idx[("P4", "mobility_orient/tilt_5.0mps")]
        p6_tilt = idx[("P6", "mobility_orient/tilt_5.0mps")]
        assert p4_tilt["metric"] == "ee_mbits_per_j"
        assert p6_tilt["metric"] == "outage_pct"
        assert float(p4_tilt["p_raw"]) != float(p6_tilt["p_raw"])
        assert float(p4_tilt["t_stat"]) > 0.0 and float(p6_tilt["t_stat"]) < 0.0

        # Across all 27 points, P4 (EE) and P6 (Outage NI) must have distinct raw p-values
        distinct_pairs = sum(
            1
            for pt in {r["point_id"] for r in rows}
            if float(idx[("P4", pt)]["p_raw"]) != float(idx[("P6", pt)]["p_raw"])
        )
        assert distinct_pairs == 27

    def test_breakeven_calculator_analytical_and_empirical(self, tmp_path: Path) -> None:
        """Phase 2.3 check: verify exact analytical formula and empirical grid interpolation."""
        import csv
        from analyze_week6_stats import compute_breakeven_table

        # Synthetic scale-invariant pair:
        # Controller A (QL Guard=ON): T=100, P0=60, p(1x)=0.5  -> EE(k) = 100 / (60 + 0.5k)
        # Controller B (BB+PA):       T=120, P0=50, p(1x)=2.0  -> EE(k) = 120 / (50 + 2.0k)
        # Exact k* = (100*50 - 120*60) / (120*0.5 - 100*2.0) = -2200 / -140 = 15.7142857x
        csv_path = tmp_path / "diag_switching_cost.csv"
        fieldnames = [
            "lighting_mode",
            "trans_energy_scale",
            "controller",
            "ee_mbits_per_j_mean",
            "avg_throughput_mbps_mean",
            "p_total_avg_w_mean",
            "p_trans_avg_w_mean",
            "flips_per_min_mean",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for k in (1.0, 5.0, 15.0, 25.0, 50.0, 100.0):
                p_tot_a = 60.0 + 0.5 * k
                p_tot_b = 50.0 + 2.0 * k
                w.writerow(
                    {
                        "lighting_mode": "daylight",
                        "trans_energy_scale": k,
                        "controller": "Proposed-QL (Guard=ON)",
                        "ee_mbits_per_j_mean": 100.0 / p_tot_a,
                        "avg_throughput_mbps_mean": 100.0,
                        "p_total_avg_w_mean": p_tot_a,
                        "p_trans_avg_w_mean": 0.5 * k,
                        "flips_per_min_mean": 150.0,
                    }
                )
                w.writerow(
                    {
                        "lighting_mode": "daylight",
                        "trans_energy_scale": k,
                        "controller": "Blockage-Blind (full-cap, +Prop. Assoc)",
                        "ee_mbits_per_j_mean": 120.0 / p_tot_b,
                        "avg_throughput_mbps_mean": 120.0,
                        "p_total_avg_w_mean": p_tot_b,
                        "p_trans_avg_w_mean": 2.0 * k,
                        "flips_per_min_mean": 400.0,
                    }
                )
        res = compute_breakeven_table(csv_path)
        assert len(res) == 1
        row = res[0]
        assert row["method"] == "analytical"
        assert row["bracketed_by_grid"] is True
        assert abs(float(row["k_star"]) - (2200.0 / 140.0)) < 1e-6

    def test_test_seed_freeze_lock_refuses_dirty_or_untagged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Section 4.2 check: test seeds 300-314 must be refused when tree is dirty or HEAD untagged."""
        import run_experiments

        # Simulate dirty source tree -> RuntimeError
        monkeypatch.setattr(
            run_experiments,
            "check_source_tree_and_freeze_tag",
            lambda require_freeze=False: (_ for _ in ()).throw(
                RuntimeError("TEST PARTITION FREEZE GATE BLOCKED EXECUTION")
            )
            if require_freeze
            else {"source_tree_clean": False},
        )
        with pytest.raises(RuntimeError, match="FREEZE GATE"):
            run_experiments.main(
                [
                    "--sweep", "lighting",
                    "--seeds", "1",
                    "--seed-start", "300",
                    "--partition", "test",
                    "--duration", "1.0",
                    "--workers", "1",
                    "--out-dir", str(tmp_path),
                ]
            )

    def test_real_git_freeze_lock_checks_dirty_and_untagged(self) -> None:
        """Verify actual check_source_tree_and_freeze_tag blocks untagged/dirty HEAD on require_freeze=True."""
        from run_experiments import check_source_tree_and_freeze_tag

        info = check_source_tree_and_freeze_tag(require_freeze=False)
        if (not info["source_tree_clean"]) or (not info["git_tag_annotated"]):
            with pytest.raises(RuntimeError, match="FREEZE GATE"):
                check_source_tree_and_freeze_tag(require_freeze=True)

    def test_plot_week6_figures_from_csvs_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Phase 5 / v0.6.2 check: figure script renders all 6 IEEE vector PDFs & PNGs from CSVs only."""
        import re
        import plot_week6_figures
        import run_experiments

        def _forbid_sim(*args, **kwargs):
            raise AssertionError("Figure generation must read CSVs only and never run simulations!")

        monkeypatch.setattr(run_experiments, "run_week6_episode", _forbid_sim)

        # Fix 4: verify single canonical display-name map and forbid plain "Proposed-QL"
        expected_display_names = {
            "Always-On",
            "Always-On (+PA)",
            "Random-Sleep",
            "BB (half-cap)",
            "BB (full-cap)",
            "BB (full-cap, +PA)",
            "Greedy-EE",
            "Greedy-EE (+PA+G)",
            "Proposed-Hyst",
            "Proposed-QL (Guard)",
            "Proposed-QL (No Guard)",
        }
        assert set(plot_week6_figures.CONTROLLER_DISPLAY_NAME.values()) == expected_display_names
        assert "Proposed-QL" not in plot_week6_figures.CONTROLLER_DISPLAY_NAME.values()
        assert plot_week6_figures.display_name("Proposed-QL") == "Proposed-QL (Guard)"

        # Fix 1: verify automatic manifest-driven provenance stamp (never hard-coded)
        dev_dir = ROOT_DIR / "outputs" / "week6_dev"
        dev_tag = plot_week6_figures.build_manifest_tag(dev_dir)
        assert "Dev seeds 200–214 (n=15)" in dev_tag

        synth_dir = tmp_path / "synth_test"
        synth_dir.mkdir()
        (synth_dir / "week6_run_manifest.json").write_text(
            '{"partition": "test", "seeds": [300, 301, 302], "git_tag": "v0.6.2-code-frozen", "git_commit": "abc1234"}',
            encoding="utf-8",
        )
        assert plot_week6_figures.build_manifest_tag(synth_dir) == "Test seeds 300–302 (n=3) | v0.6.2-code-frozen"

        # Render all 6 figures from dev CSVs only into tmp_path
        out_fig_dir = tmp_path / "figs"
        generated = plot_week6_figures.generate_all_figures(
            dev_dir, fig_dir=out_fig_dir, no_suptitle=True
        )
        expected_stems = [
            ("fig1_ee_vs_lighting", 7.15),
            ("fig2_ee_flip_tradeoff", 7.15),
            ("fig3_outage_p5_sweeps", 7.15),
            ("fig4_holm_heatmap", 7.15),
            ("fig5_appendix_switching_cost", 3.50),
            ("fig6_outage_causes", 7.15),
        ]
        assert len(generated) == 12  # 6 PDFs + 6 PNGs
        for stem, exp_w in expected_stems:
            pdf_p = out_fig_dir / f"{stem}.pdf"
            png_p = out_fig_dir / f"{stem}.png"
            assert pdf_p.is_file() and pdf_p.stat().st_size > 1000
            assert png_p.is_file() and png_p.stat().st_size > 1000
            raw_pdf = pdf_p.read_bytes()
            assert b"/Subtype /Type3" not in raw_pdf
            m = re.search(
                rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]",
                raw_pdf,
            )
            assert m is not None, f"Missing MediaBox in {pdf_p.name}"
            width_in = float(m.group(3)) / 72.0
            assert abs(width_in - exp_w) < 0.02, (
                f"{pdf_p.name}: expected IEEE width {exp_w:.2f} in, got {width_in:.2f} in"
            )
