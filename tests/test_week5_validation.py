"""
tests/test_week5_validation.py
Week 5 Formal Validation Unit-Test Suite for the hlwnet_sleep_lb simulator.

Covers:
  1. TestChannelBounds         - Lambertian LoS FoV cutoff, monotonicity, tilt & blockage
  2. TestEnergyConservation    - 6-bucket tick conservation, streaming integral, nighttime floor
  3. TestHandoverAndWakeDelays - 200 ms HHO, 500 ms VHO, AP wake-up transition energy & delay
  4. TestControllerInvariants  - Dwell timer zero violations, frozen Q-table bit-exactness,
                                 and metrics/controller Wi-Fi cap counter synchronization
"""

from pathlib import Path
import sys

import numpy as np
import pytest

# Ensure clean imports whether invoked via `pytest` or `python -m pytest`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from config import SimConfig
from channel import compute_lifi_los_gain, compute_lifi_metrics, compute_wifi_metrics, ue_normal_from_angles
from mobility import MobilityModel
from impairments import ImpairmentModel
from power_model import HandoverDelayTracker, PowerModel, SleepTier
from metrics import StreamingMetrics
from algorithms import (
    AlwaysOnBaseline,
    HysteresisSleepLBController,
    TabularQLearningSleepLBController,
    compute_effective_rates,
)
from verify_week3_baselines import run_episode


class TestChannelBounds:
    """Validate optical Lambertian LoS channel bounds, monotonicity, tilt, and blockage."""

    def test_fov_cutoff_exact_zero(self) -> None:
        """Incidence angle strictly greater than receiver FoV (psi > psi_c) yields exact 0.0."""
        cfg = SimConfig()
        psi_c_deg = cfg.optical.fov_half_deg
        ap_pos = np.array([[5.0, 5.0, cfg.room.ceiling_height_m]], dtype=float)

        # Case 1: UE directly below AP, polar tilt strictly > psi_c (so psi == theta > psi_c)
        tilts_deg = np.array([psi_c_deg + 1e-3, psi_c_deg + 1.0, 75.0, 89.0, 90.0, 120.0, 180.0])
        ue_pos = np.tile(np.array([5.0, 5.0, 1.4]), (len(tilts_deg), 1))
        ue_norm = ue_normal_from_angles(np.deg2rad(tilts_deg), np.zeros_like(tilts_deg))

        H_tilt = compute_lifi_los_gain(ue_pos, ue_norm, ap_pos, cfg)
        assert np.all(np.isfinite(H_tilt)), "Channel gain must not contain NaN or Inf"
        assert np.all(H_tilt >= 0.0), "Channel gain must never be negative"
        assert np.all(H_tilt == 0.0), f"Expected exact 0.0 for psi > psi_c, got {H_tilt}"

        # Case 2: Upward-facing UE horizontally displaced beyond FoV cone (arctan(r/dz) > psi_c)
        dz = 1.6
        r_out = dz * np.tan(np.deg2rad(psi_c_deg + 5.0))
        ue_pos_far = np.array([[5.0 + r_out, 5.0, cfg.room.ceiling_height_m - dz]])
        ue_norm_up = ue_normal_from_angles(np.array([0.0]), np.array([0.0]))
        H_far = compute_lifi_los_gain(ue_pos_far, ue_norm_up, ap_pos, cfg)
        assert float(H_far[0, 0]) == 0.0

        # Case 3: UE above AP plane (cos_phi <= 0) must also yield exact 0.0
        ue_above = np.array([[5.0, 5.0, cfg.room.ceiling_height_m + 0.5]])
        H_above = compute_lifi_los_gain(ue_above, ue_norm_up, ap_pos, cfg)
        assert float(H_above[0, 0]) == 0.0

        # Metrics downstream on full 16-AP grid (all APs outside FoV via downward UE normal)
        ap_grid = cfg.room.lifi_ap_positions()
        ue_center = np.array([[5.0, 5.0, 1.4]], dtype=float)
        ue_norm_down = ue_normal_from_angles(np.array([np.deg2rad(180.0)]), np.array([0.0]))
        H_grid_out = compute_lifi_los_gain(ue_center, ue_norm_down, ap_grid, cfg)
        assert np.all(H_grid_out == 0.0)
        m_out = compute_lifi_metrics(H_grid_out, cfg)
        assert np.all(np.isfinite(m_out["snr_db"]))
        assert np.all(np.isfinite(m_out["sinr_db"]))
        assert np.all(m_out["rate_mbps"] == 0.0)

    def test_valid_fov_positive_and_monotonic(self) -> None:
        """Within 0 <= psi <= psi_c, LoS gain is > 0, finite, and strictly decreases with distance."""
        cfg = SimConfig()
        ap_pos = np.array([[5.0, 5.0, cfg.room.ceiling_height_m]], dtype=float)
        ue_norm_up = ue_normal_from_angles(np.array([0.0]), np.array([0.0]))

        # Fixed angle ray (phi = psi = 30 deg < 60 deg) at increasing 3D distances
        angle_rad = np.deg2rad(30.0)
        distances = np.array([1.0, 1.5, 2.0, 2.5, 3.5, 5.0])
        ue_pos_ray = np.column_stack(
            [
                5.0 + distances * np.sin(angle_rad),
                np.full_like(distances, 5.0),
                cfg.room.ceiling_height_m - distances * np.cos(angle_rad),
            ]
        )
        ue_norm_ray = np.tile(ue_norm_up, (len(distances), 1))
        H_ray = compute_lifi_los_gain(ue_pos_ray, ue_norm_ray, ap_pos, cfg)[0]

        assert np.all(np.isfinite(H_ray))
        assert np.all(H_ray > 0.0), f"Expected strictly positive gains within FoV, got {H_ray}"
        assert np.all(np.diff(H_ray) < 0.0), f"Expected strictly decreasing gains with 3D distance, got {H_ray}"

        # Verify exact inverse-square scaling at fixed angles: H(d) * d^2 == const
        scaled = H_ray * (distances ** 2)
        assert np.allclose(scaled, scaled[0], rtol=1e-12, atol=0.0)

        # Increasing horizontal offset at fixed height (all within 60 deg FoV since arctan(2.0/2.0)=45 deg)
        dz = 2.0
        horiz = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
        ue_pos_h = np.column_stack(
            [5.0 + horiz, np.full_like(horiz, 5.0), np.full_like(horiz, cfg.room.ceiling_height_m - dz)]
        )
        H_horiz = compute_lifi_los_gain(ue_pos_h, np.tile(ue_norm_up, (len(horiz), 1)), ap_pos, cfg)[0]
        assert np.all(H_horiz > 0.0)
        assert np.all(np.diff(H_horiz) < 0.0)

        # Boundary check: psi == 0 and psi == psi_c - 1e-6 are strictly positive
        boundary_tilts = np.array([0.0, 15.0, 30.0, 45.0, cfg.optical.fov_half_deg - 1e-6])
        ue_under = np.tile(np.array([5.0, 5.0, 1.4]), (len(boundary_tilts), 1))
        ue_norm_b = ue_normal_from_angles(np.deg2rad(boundary_tilts), np.zeros_like(boundary_tilts))
        H_b = compute_lifi_los_gain(ue_under, ue_norm_b, ap_pos, cfg)[0]
        assert np.all(np.isfinite(H_b)) and np.all(H_b > 0.0)

    def test_tilt_and_blockage_attenuation(self) -> None:
        """45 deg receiver tilt attenuates LoS gain vs 0 deg; active blockage zeroes optical LoS."""
        cfg = SimConfig()
        ap_pos = cfg.room.lifi_ap_positions()
        # Place UE directly under AP 0
        ue_pos = np.array([[ap_pos[0, 0], ap_pos[0, 1], cfg.room.ue_height_walk_m]], dtype=float)

        norm_up = ue_normal_from_angles(np.array([0.0]), np.array([0.0]))
        norm_45 = ue_normal_from_angles(np.array([np.deg2rad(45.0)]), np.array([0.0]))

        H_up = compute_lifi_los_gain(ue_pos, norm_up, ap_pos, cfg)
        H_45 = compute_lifi_los_gain(ue_pos, norm_45, ap_pos, cfg)

        assert H_up[0, 0] > 0.0
        assert H_45[0, 0] > 0.0
        assert H_45[0, 0] < H_up[0, 0], "45 deg tilted receiver must have lower LoS gain than 0 deg"
        assert np.isclose(H_45[0, 0] / H_up[0, 0], np.cos(np.deg2rad(45.0)), rtol=1e-12)

        # Full blockage drives optical LoS SNR, SINR, and rate to exact 0.0
        unblocked = compute_lifi_metrics(H_up, cfg, blockage_mask=np.ones_like(H_up))
        blocked = compute_lifi_metrics(H_up, cfg, blockage_mask=np.zeros_like(H_up))
        assert unblocked["snr_lin"][0, 0] > 0.0
        assert unblocked["rate_mbps"][0, 0] > 0.0
        assert np.all(blocked["snr_lin"] == 0.0)
        assert np.all(blocked["sinr_lin"] == 0.0)
        assert np.all(blocked["rate_mbps"] == 0.0)

        # Single-link blockage drives only that AP's optical LoS contribution to zero
        partial_mask = np.ones_like(H_up)
        partial_mask[0, 0] = 0.0
        partial = compute_lifi_metrics(H_up, cfg, blockage_mask=partial_mask)
        assert partial["snr_lin"][0, 0] == 0.0
        assert partial["sinr_lin"][0, 0] == 0.0
        assert partial["rate_mbps"][0, 0] == 0.0


class TestEnergyConservation:
    """Validate 6-bucket power decomposition, streaming energy integration, and nighttime floor."""

    @pytest.mark.parametrize("lighting_mode", ["daylight", "partial_dimming", "nighttime"])
    def test_six_bucket_sum_matches_total_all_lighting_modes(self, lighting_mode: str) -> None:
        """At every tick across all lighting modes, sum of 6 power buckets equals P_total (< 1e-9)."""
        rng = np.random.default_rng(10)
        n_aps, n_ues, dt = 16, 10, 0.01
        pm = PowerModel(n_lifi_aps=n_aps, dt=dt)

        prev_states = np.full(n_aps, SleepTier.FULL_ACTIVE, dtype=int)
        for _ in range(200):
            ap_states = rng.integers(0, 4, size=n_aps)
            # Mix LiFi (0..15), Wi-Fi (-1), and outage (-2) associations
            ue_assoc = rng.integers(-2, n_aps, size=n_ues)
            n_wifi = int(np.sum(ue_assoc == -1))
            wifi_util = min(1.0, n_wifi / 4.0)

            p = pm.compute_step_power(
                ap_states=ap_states,
                prev_ap_states=prev_states,
                lighting_mode=lighting_mode,
                ue_associations=ue_assoc,
                wifi_utilization=wifi_util,
            )
            bucket_sum = p.p_illum + p.p_comm + p.p_trans + p.p_wifi + p.p_backhaul + p.p_ue
            assert abs(bucket_sum - p.p_total) < 1e-9, (
                f"6-bucket power mismatch in {lighting_mode}: sum={bucket_sum}, total={p.p_total}"
            )
            for val in (p.p_illum, p.p_comm, p.p_trans, p.p_wifi, p.p_backhaul, p.p_ue, p.p_total):
                assert np.isfinite(val) and val >= 0.0
            prev_states = ap_states

    @pytest.mark.parametrize("lighting_mode", ["daylight", "nighttime"])
    def test_streaming_energy_matches_tick_integral(self, lighting_mode: str) -> None:
        """5 s episode streaming total energy matches sum(P_total(t)*dt) within 1e-6 J and EE == bits/J."""
        cfg = SimConfig()
        ap_pos = cfg.room.lifi_ap_positions()
        n_aps = ap_pos.shape[0]
        n_ues = 10
        dt = cfg.dt_s
        duration_s = 5.0
        steps = int(round(duration_s / dt))
        ctrl_every = int(round(config.CONTROL_INTERVAL_S / dt))

        seed = 10
        mob = MobilityModel(num_users=n_ues, cfg=cfg, mode="varying_pause", seed=seed)
        imp = ImpairmentModel(num_users=n_ues, cfg=cfg, initial_heading=mob.heading, seed=seed + 1000)
        pm = PowerModel(n_lifi_aps=n_aps, dt=dt)
        ho = HandoverDelayTracker(n_users=n_ues, n_lifi_aps=n_aps, dt=dt, rng=np.random.default_rng(seed + 2000))
        metrics = StreamingMetrics(n_users=n_ues, n_lifi_aps=n_aps, dt=dt)
        ctrl = HysteresisSleepLBController(n_lifi_aps=n_aps)
        ctrl.reset()

        ap_states = np.full(n_aps, SleepTier.FULL_ACTIVE, dtype=int)
        assoc = np.full(n_ues, -2, dtype=int)

        manual_e_total = 0.0
        manual_total_bits = 0.0

        for t in range(steps):
            pos = mob.step()
            ue_norm, b_mask = imp.step(mob.is_paused, mob.heading)
            H_los = compute_lifi_los_gain(pos, ue_norm, ap_pos, cfg)
            wifi_single = compute_wifi_metrics(pos, cfg, num_wifi_users=1)["rate_mbps"]

            prev_ap_states = ap_states.copy()
            prev_assoc = assoc.copy()
            n_hho, n_vho, n_wifi_cap = 0, 0, 0

            if t == 0 or (t % ctrl_every == 0):
                pot_lifi = compute_lifi_metrics(H_los, cfg, blockage_mask=b_mask, active_ap_mask=None)
                pot_rates = np.where(pot_lifi["sinr_db"] >= cfg.optical.outage_snr_db, pot_lifi["rate_mbps"], 0.0)
                dec = ctrl.decide(
                    lifi_sinr_db=pot_lifi["sinr_db"],
                    lifi_rate_full_mbps=pot_rates,
                    wifi_rate_single_mbps=wifi_single,
                    prev_ap_states=prev_ap_states,
                    prev_assoc=prev_assoc,
                    lighting_mode=lighting_mode,
                    power_model=pm,
                )
                ap_states = dec.ap_states
                assoc = dec.ue_associations
                n_wifi_cap = dec.wifi_cap_enforced
                if t == 0:
                    prev_ap_states = ap_states.copy()
                    prev_assoc = assoc.copy()
                else:
                    ho.apply_ap_transitions(prev_ap_states, ap_states)
                    n_hho, n_vho = ho.apply_ue_handovers(prev_assoc, assoc)

            serving_mask = (ap_states >= SleepTier.REDUCED_CAP).astype(float)
            actual_lifi = compute_lifi_metrics(H_los, cfg, blockage_mask=b_mask, active_ap_mask=serving_mask)
            actual_rates = np.where(actual_lifi["sinr_db"] >= cfg.optical.outage_snr_db, actual_lifi["rate_mbps"], 0.0)
            nom_rates, wf_util = compute_effective_rates(actual_rates, wifi_single, ap_states, assoc, pm)
            delivered = np.where(ho.get_interrupted_mask(assoc), 0.0, nom_rates)

            p_step = pm.compute_step_power(ap_states, prev_ap_states, lighting_mode, assoc, wf_util)
            bucket_sum = (
                p_step.p_illum + p_step.p_comm + p_step.p_trans
                + p_step.p_wifi + p_step.p_backhaul + p_step.p_ue
            )
            assert abs(bucket_sum - p_step.p_total) < 1e-9

            manual_e_total += p_step.p_total * dt
            manual_total_bits += float(np.sum(delivered * 1e6 * dt))

            metrics.update(delivered, assoc, p_step, n_hho=n_hho, n_vho=n_vho, wifi_cap_enforced=n_wifi_cap)
            ho.advance_timers()

        summary = metrics.summary()
        assert abs(summary["total_energy_j"] - manual_e_total) < 1e-6

        e_bucket_sum = (
            summary["illum_energy_j"]
            + summary["comm_energy_j"]
            + summary["trans_energy_j"]
            + summary["wifi_energy_j"]
            + summary["backhaul_energy_j"]
            + summary["ue_energy_j"]
        )
        assert abs(summary["total_energy_j"] - e_bucket_sum) < 1e-9

        expected_ee_bpj = manual_total_bits / summary["total_energy_j"]
        assert abs(summary["energy_efficiency_bits_per_joule"] - expected_ee_bpj) < 1e-6
        assert abs(summary["energy_efficiency_mbits_per_joule"] - expected_ee_bpj / 1e6) < 1e-9

    def test_nighttime_illumination_floor_invariant(self) -> None:
        """All 16 LiFi APs in DOZE under nighttime retain the exact full nighttime illumination floor."""
        n_aps, dt = 16, 0.01
        pm = PowerModel(n_lifi_aps=n_aps, dt=dt)
        expected_illum_w = n_aps * config.ILLUM_POWER_W["nighttime"]  # 16 * 9.0 = 144.0 W
        assert expected_illum_w == pytest.approx(144.0, abs=1e-12)

        all_doze = np.full(n_aps, SleepTier.DOZE, dtype=int)
        all_full = np.full(n_aps, SleepTier.FULL_ACTIVE, dtype=int)
        assoc = np.full(4, -1, dtype=int)

        p_doze = pm.compute_step_power(all_doze, all_doze, "nighttime", assoc, wifi_utilization=1.0)
        p_full = pm.compute_step_power(all_full, all_full, "nighttime", assoc, wifi_utilization=1.0)
        p_stepdown = pm.compute_step_power(all_doze, all_full, "nighttime", assoc, wifi_utilization=1.0)

        assert abs(p_doze.p_illum - expected_illum_w) < 1e-12
        assert abs(p_full.p_illum - expected_illum_w) < 1e-12
        assert abs(p_stepdown.p_illum - expected_illum_w) < 1e-12

        # Verify over 1.0 s (100 ticks) in StreamingMetrics
        metrics = StreamingMetrics(n_users=4, n_lifi_aps=n_aps, dt=dt)
        for _ in range(100):
            p = pm.compute_step_power(all_doze, all_doze, "nighttime", assoc, wifi_utilization=1.0)
            metrics.update(np.full(4, 25.0), assoc, p)
        summary = metrics.summary()
        assert abs(summary["illum_energy_j"] - expected_illum_w * 1.0) < 1e-9
        assert summary["total_energy_j"] > summary["illum_energy_j"]


class TestHandoverAndWakeDelays:
    """Validate 200 ms HHO blackout, 500 ms VHO blackout, and AP wake-up transition energy/delay."""

    def test_hho_delay_enforced_200ms(self) -> None:
        """Horizontal LiFi->LiFi handover enforces 200 ms (20 ticks) zero-bit blackout and +1 HHO count."""
        n_aps, n_ues, dt = 16, 2, 0.01
        expected_ticks = int(round(config.HHO_DELAY_S / dt))
        assert expected_ticks == 20

        pm = PowerModel(n_lifi_aps=n_aps, dt=dt)
        ho = HandoverDelayTracker(n_users=n_ues, n_lifi_aps=n_aps, dt=dt, rng=np.random.default_rng(10))
        metrics = StreamingMetrics(n_users=n_ues, n_lifi_aps=n_aps, dt=dt)

        ap_states = np.full(n_aps, SleepTier.FULL_ACTIVE, dtype=int)
        assoc = np.array([0, 2], dtype=int)
        nominal = np.array([120.0, 100.0], dtype=float)

        ue0_blackout_ticks = 0
        ue1_blackout_ticks = 0
        n_ticks = 150  # 1.5 s

        for tick in range(n_ticks):
            prev_assoc = assoc.copy()
            if tick == 40:
                assoc[0] = 1  # Force HHO: LiFi AP 0 -> LiFi AP 1

            n_hho, n_vho = ho.apply_ue_handovers(prev_assoc, assoc)
            if tick == 40:
                assert n_hho == 1 and n_vho == 0
            else:
                assert n_hho == 0 and n_vho == 0

            interrupted = ho.get_interrupted_mask(assoc)
            delivered = np.where(interrupted, 0.0, nominal)

            if 40 <= tick < 40 + expected_ticks:
                assert interrupted[0] is np.True_ or interrupted[0] is True
                assert delivered[0] == 0.0
            else:
                assert not interrupted[0]
                assert delivered[0] == nominal[0]

            if interrupted[0]:
                ue0_blackout_ticks += 1
            if interrupted[1]:
                ue1_blackout_ticks += 1

            p = pm.compute_step_power(ap_states, ap_states, "daylight", assoc, wifi_utilization=0.0)
            metrics.update(delivered, assoc, p, n_hho=n_hho, n_vho=n_vho)
            ho.advance_timers()

        summary = metrics.summary()
        assert ue0_blackout_ticks == expected_ticks
        assert ue1_blackout_ticks == 0
        assert summary["hho_count"] == 1.0
        assert summary["vho_count"] == 0.0
        expected_ue0_bits = (n_ticks - expected_ticks) * nominal[0] * 1e6 * dt
        assert abs(metrics.user_bits[0] - expected_ue0_bits) < 1e-6

    def test_vho_delay_enforced_500ms(self) -> None:
        """Vertical LiFi<->Wi-Fi handovers enforce 500 ms (50 ticks) blackout with zero double-counting."""
        n_aps, n_ues, dt = 16, 2, 0.01
        expected_ticks = int(round(config.VHO_DELAY_MEAN_S / dt))
        assert expected_ticks == 50
        assert config.VHO_STOCHASTIC is False

        pm = PowerModel(n_lifi_aps=n_aps, dt=dt)
        ho = HandoverDelayTracker(n_users=n_ues, n_lifi_aps=n_aps, dt=dt, rng=np.random.default_rng(10))
        metrics = StreamingMetrics(n_users=n_ues, n_lifi_aps=n_aps, dt=dt)

        ap_states = np.full(n_aps, SleepTier.FULL_ACTIVE, dtype=int)
        assoc = np.array([0, 3], dtype=int)
        nominal = np.array([60.0, 110.0], dtype=float)

        ue0_vho1_ticks = 0
        ue0_vho2_ticks = 0
        n_ticks = 250  # 2.5 s

        for tick in range(n_ticks):
            prev_assoc = assoc.copy()
            if tick == 30:
                assoc[0] = -1  # LiFi AP 0 -> Wi-Fi VHO
            elif tick == 140:
                assoc[0] = 1   # Wi-Fi -> LiFi AP 1 VHO

            n_hho, n_vho = ho.apply_ue_handovers(prev_assoc, assoc)
            if tick in (30, 140):
                assert n_hho == 0 and n_vho == 1
            else:
                assert n_hho == 0 and n_vho == 0

            interrupted = ho.get_interrupted_mask(assoc)
            delivered = np.where(interrupted, 0.0, nominal)

            if 30 <= tick < 30 + expected_ticks:
                assert interrupted[0] and delivered[0] == 0.0
                ue0_vho1_ticks += 1
            elif 140 <= tick < 140 + expected_ticks:
                assert interrupted[0] and delivered[0] == 0.0
                ue0_vho2_ticks += 1
            else:
                assert not interrupted[0]
                assert delivered[0] == nominal[0]

            assert not interrupted[1]
            wifi_util = min(1.0, float(np.sum(assoc == -1)) / 4.0)
            p = pm.compute_step_power(ap_states, ap_states, "daylight", assoc, wifi_utilization=wifi_util)
            metrics.update(delivered, assoc, p, n_hho=n_hho, n_vho=n_vho)
            ho.advance_timers()

        summary = metrics.summary()
        assert ue0_vho1_ticks == expected_ticks
        assert ue0_vho2_ticks == expected_ticks
        assert summary["hho_count"] == 0.0
        assert summary["vho_count"] == 2.0

    def test_wakeup_transition_energy_and_delay(self) -> None:
        """DOZE -> FULL_ACTIVE charges transition energy exactly once and enforces 50 ms wake-up delay."""
        n_aps, n_ues, dt = 16, 1, 0.01
        expected_e_trans = config.LIFI_TRANSITION_ENERGY_J[int(SleepTier.DOZE)][int(SleepTier.FULL_ACTIVE)]
        expected_wake_ticks = int(round(config.LIFI_WAKEUP_DELAY_S[(int(SleepTier.DOZE), int(SleepTier.FULL_ACTIVE))] / dt))
        assert expected_e_trans == pytest.approx(0.15, abs=1e-12)
        assert expected_wake_ticks == 5

        pm = PowerModel(n_lifi_aps=n_aps, dt=dt)
        ho = HandoverDelayTracker(n_users=n_ues, n_lifi_aps=n_aps, dt=dt, rng=np.random.default_rng(10))
        metrics = StreamingMetrics(n_users=n_ues, n_lifi_aps=n_aps, dt=dt)

        ap_states = np.full(n_aps, SleepTier.DOZE, dtype=int)
        assoc = np.array([5], dtype=int)  # UE 0 anchored to AP 5 (no UE handover)
        wake_blackout_ticks = 0

        for tick in range(120):
            prev_ap_states = ap_states.copy()
            if tick == 50:
                ap_states[5] = SleepTier.FULL_ACTIVE

            ho.apply_ap_transitions(prev_ap_states, ap_states)
            interrupted = ho.get_interrupted_mask(assoc)
            nominal = np.array([150.0 if ap_states[5] == SleepTier.FULL_ACTIVE else 0.0])
            delivered = np.where(interrupted, 0.0, nominal)

            p = pm.compute_step_power(ap_states, prev_ap_states, "daylight", assoc, wifi_utilization=0.0)
            if tick == 50:
                assert abs(p.p_trans - expected_e_trans / dt) < 1e-9
                assert p.n_flips == 1
            else:
                assert p.p_trans == 0.0, f"Steady-state tick {tick} must not incur transition power"
                assert p.n_flips == 0

            if 50 <= tick < 50 + expected_wake_ticks:
                assert interrupted[0] and delivered[0] == 0.0
                wake_blackout_ticks += 1
            elif tick >= 50 + expected_wake_ticks:
                assert not interrupted[0] and delivered[0] == 150.0

            metrics.update(delivered, assoc, p)
            ho.advance_timers()

        summary = metrics.summary()
        assert wake_blackout_ticks == expected_wake_ticks
        assert abs(summary["trans_energy_j"] - expected_e_trans) < 1e-9


class TestControllerInvariants:
    """Validate dwell-timer invariance, frozen Q-table bit-exactness, and instrumentation hooks."""

    def test_dwell_timer_zero_violations(self) -> None:
        """Proposed-Hyst and frozen Proposed-QL maintain sub_timer_flips == 0 over 15 s (seed 10, 10 UEs)."""
        qtable_path = str(ROOT_DIR / config.QL_QTABLE_PATH)
        assert Path(qtable_path).is_file(), f"Missing frozen Q-table at {qtable_path}"

        hyst = HysteresisSleepLBController(n_lifi_aps=16)
        ql = TabularQLearningSleepLBController(
            n_lifi_aps=16,
            training=False,
            epsilon=0.0,
            qtable_path=qtable_path,
            use_dwell_guard=True,
            seed=42,
        )

        for mode in ("daylight", "nighttime"):
            res_h = run_episode(
                controller=hyst,
                lighting_mode=mode,
                duration_s=15.0,
                num_users=10,
                mobility_mode="varying_pause",
                control_interval_s=config.CONTROL_INTERVAL_S,
                seed=10,
            )
            assert hyst.sub_timer_flips_count == 0, (
                f"Proposed-Hyst had {hyst.sub_timer_flips_count} sub-timer flips in {mode}"
            )
            assert res_h["wifi_cap_enforced_count"] == float(hyst.wifi_cap_enforced_count)

            res_q = run_episode(
                controller=ql,
                lighting_mode=mode,
                duration_s=15.0,
                num_users=10,
                mobility_mode="varying_pause",
                control_interval_s=config.CONTROL_INTERVAL_S,
                seed=10,
            )
            assert ql.sub_timer_flips_count == 0, (
                f"Proposed-QL had {ql.sub_timer_flips_count} sub-timer flips in {mode}"
            )
            assert res_q["wifi_cap_enforced_count"] == float(ql.wifi_cap_enforced_count)

    def test_frozen_qtable_bit_exact(self) -> None:
        """Frozen Proposed-QL evaluation leaves Q-table bit-for-bit identical in RAM and on disk."""
        qtable_path = str(ROOT_DIR / config.QL_QTABLE_PATH)
        assert Path(qtable_path).is_file(), f"Missing frozen Q-table at {qtable_path}"
        q_disk_before = np.load(qtable_path).copy()

        for use_guard in (True, False):
            ql = TabularQLearningSleepLBController(
                n_lifi_aps=16,
                training=False,
                epsilon=0.0,
                qtable_path=qtable_path,
                use_dwell_guard=use_guard,
                seed=42,
            )
            assert ql.training is False
            assert ql.epsilon == 0.0
            q_before = ql.q_table.copy()

            run_episode(
                controller=ql,
                lighting_mode="daylight",
                duration_s=15.0,
                num_users=10,
                mobility_mode="varying_pause",
                control_interval_s=config.CONTROL_INTERVAL_S,
                seed=10,
            )

            assert np.array_equal(q_before, ql.q_table), (
                f"Frozen Q-table mutated in RAM during eval (use_dwell_guard={use_guard})!"
            )

        assert np.array_equal(q_disk_before, np.load(qtable_path)), (
            "Frozen Q-table mutated on disk during eval!"
        )

    def test_always_on_ride_through_keeps_all_aps_full_active(self) -> None:
        """Always-On (+Ride-Through) keeps all 16 APs FULL_ACTIVE (0 flips) while triggering ride-throughs."""
        ao_rt = AlwaysOnBaseline(n_lifi_aps=16, use_blockage_ride_through=True)
        res = run_episode(
            controller=ao_rt,
            lighting_mode="daylight",
            duration_s=15.0,
            num_users=10,
            mobility_mode="varying_pause",
            control_interval_s=config.CONTROL_INTERVAL_S,
            seed=10,
        )
        assert res["sleep_flip_rate_per_min"] == 0.0
        assert ao_rt.blockage_ridethrough_count > 0
