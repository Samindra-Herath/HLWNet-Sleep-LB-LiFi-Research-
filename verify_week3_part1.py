"""
verify_week3_part1.py
Sanity-check power_model.py and metrics.py before wiring Week 3 baselines.
"""

import numpy as np
from power_model import PowerModel, HandoverDelayTracker, SleepTier
from metrics import StreamingMetrics


def run_lighting_test(lighting_mode: str) -> dict[str, float]:
    n_aps, n_ues, dt = 16, 5, 0.01
    n_ticks = 1000  # 10 seconds

    pm = PowerModel(n_lifi_aps=n_aps, dt=dt)
    ho = HandoverDelayTracker(n_users=n_ues, n_lifi_aps=n_aps, dt=dt)
    metrics = StreamingMetrics(n_users=n_ues, n_lifi_aps=n_aps, dt=dt)

    # Start with 4 active LiFi APs and 12 sleeping APs
    ap_states = np.full(n_aps, SleepTier.DOZE, dtype=int)
    ap_states[:4] = SleepTier.FULL_ACTIVE
    prev_ap_states = ap_states.copy()

    assoc = np.array([0, 1, 2, 3, -1], dtype=int)  # 4 on LiFi, 1 on Wi-Fi
    prev_assoc = assoc.copy()

    ho_blackout_ticks_ue0 = 0
    vho_blackout_ticks_ue1 = 0

    for tick in range(n_ticks):
        prev_ap_states = ap_states.copy()
        prev_assoc = assoc.copy()

        # At t = 2.0 s: trigger an HHO for UE 0 (AP 0 -> AP 1)
        if tick == 200:
            assoc[0] = 1

        # At t = 4.0 s: trigger a VHO for UE 1 (AP 1 -> Wi-Fi)
        if tick == 400:
            assoc[1] = -1

        # At t = 6.0 s: wake AP 5 from DOZE -> FULL_ACTIVE (1 flip + 0.15 J transition)
        if tick == 600:
            ap_states[5] = SleepTier.FULL_ACTIVE

        ho.apply_ap_transitions(prev_ap_states, ap_states)
        n_hho, n_vho = ho.apply_ue_handovers(prev_assoc, assoc)

        # Synthetic nominal rates: 150 Mbps on LiFi, 40 Mbps on Wi-Fi
        nominal_rates = np.where(assoc >= 0, 150.0, 40.0)
        interrupted = ho.get_interrupted_mask(assoc)
        delivered_rates = np.where(interrupted, 0.0, nominal_rates)

        if interrupted[0]:
            ho_blackout_ticks_ue0 += 1
        if interrupted[1]:
            vho_blackout_ticks_ue1 += 1

        wifi_util = min(1.0, float(np.sum(assoc == -1)) / 5.0)
        p_step = pm.compute_step_power(
            ap_states=ap_states,
            prev_ap_states=prev_ap_states,
            lighting_mode=lighting_mode,
            ue_associations=assoc,
            wifi_utilization=wifi_util,
        )

        metrics.update(
            delivered_rate_mbps=delivered_rates,
            ue_associations=assoc,
            power=p_step,
            n_hho=n_hho,
            n_vho=n_vho,
        )
        ho.advance_timers()

    res = metrics.summary()

    # Strict assertions
    component_sum = (
        res["illum_energy_j"]
        + res["comm_energy_j"]
        + res["trans_energy_j"]
        + res["wifi_energy_j"]
        + res["backhaul_energy_j"]
        + res["ue_energy_j"]
    )
    assert abs(res["total_energy_j"] - component_sum) < 1e-9, "Energy conservation failed!"
    assert abs(res["trans_energy_j"] - 0.15) < 1e-9, f"Expected 0.15 J trans energy, got {res['trans_energy_j']}"
    assert ho_blackout_ticks_ue0 == 20, f"Expected 20 ticks (200 ms) HHO blackout, got {ho_blackout_ticks_ue0}"
    assert vho_blackout_ticks_ue1 == 50, f"Expected 50 ticks (500 ms) VHO blackout, got {vho_blackout_ticks_ue1}"
    assert res["hho_count"] == 1 and res["vho_count"] == 1

    return res


if __name__ == "__main__":
    print(f"{'Mode':<16} | {'Total E (J)':>11} | {'Illum %':>7} | {'EE (Mb/J)':>9} | {'Avg Mbps':>8} | {'Outage %':>8}")
    print("-" * 74)
    for mode in ["daylight", "partial_dimming", "nighttime"]:
        r = run_lighting_test(mode)
        print(
            f"{mode:<16} | {r['total_energy_j']:>11.2f} | {r['illum_energy_share_pct']:>6.1f}% | "
            f"{r['energy_efficiency_mbits_per_joule']:>9.2f} | {r['avg_user_throughput_mbps']:>8.2f} | "
            f"{100.0 * r['outage_probability']:>7.2f}%"
        )
    print("\nAll Week 3 Part 1 assertions passed.")