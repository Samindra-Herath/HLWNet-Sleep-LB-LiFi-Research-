"""
verify_week4_proposed.py
Week 4 End-to-End Verification:
Evaluates the proposed Orientation- and Blockage-Aware Hysteresis AP-Sleep
Load-Balancing controller (Proposed-Hyst) against all 4 Week 3 baselines
under identical physics and random seeds across all 3 ambient lighting modes.
Verifies mechanism invariants, quantitative targets, and saves summary plots.
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt

import config
from algorithms import (
    HysteresisSleepLBController,
    get_week4_controllers,
)
from verify_week3_baselines import run_episode


def save_week4_comparison_plot(
    results_by_mode: dict[str, dict[str, dict[str, float]]],
    controller_names: list[str],
    out_path: str = "outputs/week4_proposed_check.png",
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    modes = ["daylight", "partial_dimming", "nighttime"]
    mode_labels = ["Daylight", "Partial Dimming", "Nighttime"]
    colors = ["#2b6cb0", "#718096", "#dd6b20", "#2f855a", "#6b46c1"]

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), constrained_layout=True)

    # Panel 1: Energy Efficiency across Lighting Modes
    ax = axes[0, 0]
    x = np.arange(len(modes))
    n_c = len(controller_names)
    width = 0.15
    for idx, name in enumerate(controller_names):
        vals = [
            results_by_mode[m][name]["energy_efficiency_mbits_per_joule"]
            for m in modes
        ]
        offset = (idx - (n_c - 1) / 2.0) * width
        ax.bar(x + offset, vals, width, label=name, color=colors[idx % len(colors)])
    ax.set_xticks(x)
    ax.set_xticklabels(mode_labels)
    ax.set_ylabel("Energy Efficiency (Mbits / Joule)")
    ax.set_title("System Energy Efficiency vs. Ambient Lighting (RQ2)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.25)

    # Daylight detailed metrics for Panels 2-4
    day = results_by_mode["daylight"]
    bx = np.arange(len(controller_names))
    w2 = 0.34

    # Panel 2: Throughput (Avg vs 5th-Percentile) & Fairness
    ax = axes[0, 1]
    avg_tp = [day[n]["avg_user_throughput_mbps"] for n in controller_names]
    p5_tp = [day[n]["p5_user_throughput_mbps"] for n in controller_names]
    jfi = [day[n]["jains_fairness_index"] for n in controller_names]
    bars1 = ax.bar(bx - w2 / 2, avg_tp, w2, label="Avg Throughput", color="#3182ce")
    ax.bar(bx + w2 / 2, p5_tp, w2, label="5th-Pct Throughput", color="#90cdf4")
    for b, f in zip(bars1, jfi):
        ax.text(
            b.get_x() + w2,
            b.get_height() + 2.5,
            f"JFI={f:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xticks(bx)
    ax.set_xticklabels(controller_names, rotation=12)
    ax.set_ylabel("Throughput (Mbps)")
    ax.set_ylim(0, max(avg_tp) * 1.25)
    ax.set_title("User Throughput & Jain's Fairness (Daylight)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel 3: Outage Probability & Wi-Fi Offload Time Ratio
    ax = axes[1, 0]
    outage_pct = [100.0 * day[n]["outage_probability"] for n in controller_names]
    wifi_pct = [day[n]["wifi_offload_time_ratio_pct"] for n in controller_names]
    ax.bar(bx - w2 / 2, outage_pct, w2, label="Outage Prob (%)", color="#e53e3e")
    ax.bar(bx + w2 / 2, wifi_pct, w2, label="Wi-Fi Offload Time (%)", color="#805ad5")
    ax.set_xticks(bx)
    ax.set_xticklabels(controller_names, rotation=12)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Outage Probability & Wi-Fi Offload Ratio (Daylight)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel 4: Stability — Sleep-Flip Rate & Handover Rate (RQ1)
    ax = axes[1, 1]
    flips = [day[n]["sleep_flip_rate_per_min"] for n in controller_names]
    ho_rate = [day[n]["handover_rate_per_s"] for n in controller_names]
    ax_twin = ax.twinx()
    b_flips = ax.bar(
        bx - w2 / 2, flips, w2, label="Sleep Flips / min", color="#dd6b20"
    )
    b_ho = ax_twin.bar(
        bx + w2 / 2, ho_rate, w2, label="Handovers / s", color="#38a169"
    )
    ax.set_xticks(bx)
    ax.set_xticklabels(controller_names, rotation=12)
    ax.set_ylabel("Total Sleep Flips / min", color="#dd6b20")
    ax_twin.set_ylabel("Handover Rate (HO / s)", color="#38a169")
    ax.set_title("Control Stability: Sleep Thrashing & Handovers (RQ1)")
    ax.legend(
        [b_flips, b_ho],
        ["Sleep Flips / min", "Handovers / s"],
        fontsize=8,
        loc="upper left",
    )
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Week 4 Proposed Hysteresis Controller vs. Baselines (16 LiFi APs + 1 Wi-Fi AP, 10 Mobile/Tilting/Blocked UEs, 60 s)",
        fontsize=12,
        fontweight="bold",
    )
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"\nSaved Week 4 comparison figure to {out_path}")


def main() -> None:
    t0 = time.perf_counter()
    lighting_modes = ["daylight", "partial_dimming", "nighttime"]
    num_users = 10
    controllers = get_week4_controllers(n_lifi_aps=16, seed=42)
    controller_names = [c.name for c in controllers]

    results_by_mode: dict[str, dict[str, dict[str, float]]] = {}
    mech_stats_by_mode: dict[str, dict[str, int | float]] = {}

    for mode in lighting_modes:
        results_by_mode[mode] = {}
        for ctrl in controllers:
            res = run_episode(
                controller=ctrl,
                lighting_mode=mode,
                duration_s=60.0,
                num_users=num_users,
                mobility_mode="varying_pause",
                control_interval_s=config.CONTROL_INTERVAL_S,
                seed=7,
            )
            results_by_mode[mode][ctrl.name] = res

            if isinstance(ctrl, HysteresisSleepLBController):
                mech_stats_by_mode[mode] = {
                    "sub_timer_flips": ctrl.sub_timer_flips_count,
                    "dwell_suppressed_sleep": ctrl.dwell_suppressed_sleep_count,
                    "dwell_suppressed_wake": ctrl.dwell_suppressed_wake_count,
                    "blockage_ridethrough": ctrl.blockage_ridethrough_count,
                    "wifi_cap_enforced": ctrl.wifi_cap_enforced_count,
                    "final_running_ee": float(ctrl.running_sys_ee or 0.0),
                }

    elapsed = time.perf_counter() - t0

    # 1. Daylight Full Metrics Table
    print(
        "\n=== WEEK 4 END-TO-END COMPARISON (DAYLIGHT | 10 UEs | 60 s | T_ctrl=200 ms) ==="
    )
    header = (
        f"{'Controller':<15} | {'EE(Mb/J)':>8} | {'AvgMbps':>7} | {'P5Mbps':>6} | "
        f"{'JFI':>5} | {'Out%':>6} | {'Flips/m':>7} | {'HO/s':>5} | {'WiFi%':>5} | {'MaxChk':>6}"
    )
    print(header)
    print("-" * len(header))
    for name in controller_names:
        r = results_by_mode["daylight"][name]
        print(
            f"{name:<15} | {r['energy_efficiency_mbits_per_joule']:>8.2f} | "
            f"{r['avg_user_throughput_mbps']:>7.1f} | {r['p5_user_throughput_mbps']:>6.1f} | "
            f"{r['jains_fairness_index']:>5.3f} | {100.0 * r['outage_probability']:>5.2f}% | "
            f"{r['sleep_flip_rate_per_min']:>7.1f} | {r['handover_rate_per_s']:>5.2f} | "
            f"{r['wifi_offload_time_ratio_pct']:>5.1f} | {int(r['max_checks_per_ctrl']):>6d}"
        )

    # 2. RQ2 Lighting Mode Energy Efficiency Table
    print(
        "\n=== ENERGY EFFICIENCY (Mbits/Joule) ACROSS AMBIENT LIGHTING MODES (RQ2) ==="
    )
    print(
        f"{'Controller':<15} | {'Daylight':>10} | {'Partial Dim':>11} | {'Nighttime':>10} | {'Night Illum%':>12}"
    )
    print("-" * 68)
    for name in controller_names:
        d_ee = results_by_mode["daylight"][name]["energy_efficiency_mbits_per_joule"]
        p_ee = results_by_mode["partial_dimming"][name][
            "energy_efficiency_mbits_per_joule"
        ]
        n_ee = results_by_mode["nighttime"][name]["energy_efficiency_mbits_per_joule"]
        n_il = results_by_mode["nighttime"][name]["illum_energy_share_pct"]
        print(
            f"{name:<15} | {d_ee:>10.2f} | {p_ee:>11.2f} | {n_ee:>10.2f} | {n_il:>11.1f}%"
        )

    # 3. Proposed Controller Mechanism Diagnostics
    print("\n=== PROPOSED HYSTERESIS MECHANISM DIAGNOSTICS ===")
    for mode in lighting_modes:
        ms = mech_stats_by_mode[mode]
        wf_pct = results_by_mode[mode]["Proposed-Hyst"]["wifi_offload_time_ratio_pct"]
        print(
            f"  {mode:<16}: sub_timer_flips={ms['sub_timer_flips']}, "
            f"dwell_suppressed(sleep={ms['dwell_suppressed_sleep']}, wake={ms['dwell_suppressed_wake']}), "
            f"blockage_ridethroughs={ms['blockage_ridethrough']}, "
            f"wifi_cap_guards={ms['wifi_cap_enforced']}, wifi_offload={wf_pct:.1f}%, "
            f"running_ee={ms['final_running_ee']:.2f} Mb/J"
        )
        assert (
            ms["sub_timer_flips"] == 0
        ), f"Dwell timer violation in {mode}: {ms['sub_timer_flips']} sub-timer flips!"

    # 4. Quantitative Target Assertions vs. Week 3 Baselines
    prop_day = results_by_mode["daylight"]["Proposed-Hyst"]
    prop_dim = results_by_mode["partial_dimming"]["Proposed-Hyst"]
    prop_ngt = results_by_mode["nighttime"]["Proposed-Hyst"]
    ao_day = results_by_mode["daylight"]["Always-On"]
    gr_day = results_by_mode["daylight"]["Greedy-EE"]
    gr_dim = results_by_mode["partial_dimming"]["Greedy-EE"]
    gr_ngt = results_by_mode["nighttime"]["Greedy-EE"]
    bb_day = results_by_mode["daylight"]["Blockage-Blind"]

    max_wifi_users = int(np.floor(config.HYST_WIFI_UTIL_CAP * 4.0 + 1e-9))
    avg_wifi_users_day = (prop_day["wifi_offload_time_ratio_pct"] / 100.0) * num_users

    assert (
        prop_day["energy_efficiency_mbits_per_joule"]
        > gr_day["energy_efficiency_mbits_per_joule"]
    ), "Daylight EE did not beat Greedy-EE!"
    assert (
        prop_dim["energy_efficiency_mbits_per_joule"]
        > gr_dim["energy_efficiency_mbits_per_joule"]
    ), "Partial Dimming EE did not beat Greedy-EE!"
    assert (
        prop_ngt["energy_efficiency_mbits_per_joule"]
        > gr_ngt["energy_efficiency_mbits_per_joule"]
    ), "Nighttime EE did not beat Greedy-EE!"
    assert (
        prop_day["outage_probability"] < ao_day["outage_probability"]
    ), "Outage probability did not improve over Always-On!"
    assert (
        prop_day["sleep_flip_rate_per_min"] < bb_day["sleep_flip_rate_per_min"]
    ), "Sleep-flip rate did not improve over Blockage-Blind!"
    assert avg_wifi_users_day <= max_wifi_users, (
        f"Mean concurrent Wi-Fi users ({avg_wifi_users_day:.2f}) exceeded "
        f"configured cap ({max_wifi_users} users at {100 * config.HYST_WIFI_UTIL_CAP:.0f}% airtime)!"
    )

    save_week4_comparison_plot(results_by_mode, controller_names)
    print(
        f"All Week 4 mechanism checks & quantitative targets passed across 15 episodes in {elapsed:.1f} s."
    )


if __name__ == "__main__":
    main()
