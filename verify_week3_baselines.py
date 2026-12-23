"""
verify_week3_baselines.py
Week 3 End-of-Phase Integration & Verification:
Runs all 4 baselines end-to-end on the Week 2 physics engine across all 3
ambient lighting modes, prints comparison tables, and saves summary plots.
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt

import config
from config import SimConfig
from channel import compute_lifi_los_gain, compute_lifi_metrics, compute_wifi_metrics
from mobility import MobilityModel
from impairments import ImpairmentModel
from power_model import PowerModel, HandoverDelayTracker, SleepTier
from metrics import StreamingMetrics
from algorithms import (
    BaseSleepLBController,
    compute_effective_rates,
    get_week3_baselines,
)


def run_episode(
    controller: BaseSleepLBController,
    lighting_mode: str = "daylight",
    duration_s: float = 60.0,
    num_users: int = 10,
    mobility_mode: str = "varying_pause",
    control_interval_s: float | None = None,
    seed: int = 7,
) -> dict[str, float]:
    """
    Run one complete end-to-end HLWNet simulation episode for a given controller.
    Reusable in Week 4 (proposed algorithm) and Week 6 (Monte Carlo sweeps).
    """
    cfg = SimConfig()
    ap_pos = cfg.room.lifi_ap_positions()
    n_aps = ap_pos.shape[0]
    dt = cfg.dt_s
    steps = int(round(duration_s / dt))

    t_ctrl = (
        config.CONTROL_INTERVAL_S
        if control_interval_s is None
        else control_interval_s
    )
    ctrl_every = max(1, int(round(t_ctrl / dt)))

    # Same seeds ensure identical user paths, tilts, and blockages across baselines
    mob = MobilityModel(num_users=num_users, cfg=cfg, mode=mobility_mode, seed=seed)
    imp = ImpairmentModel(
        num_users=num_users, cfg=cfg, initial_heading=mob.heading, seed=seed + 1000
    )

    pm = PowerModel(n_lifi_aps=n_aps, dt=dt)
    ho = HandoverDelayTracker(
        n_users=num_users,
        n_lifi_aps=n_aps,
        dt=dt,
        rng=np.random.default_rng(seed + 2000),
    )
    metrics = StreamingMetrics(n_users=num_users, n_lifi_aps=n_aps, dt=dt)

    controller.reset()

    ap_states = np.full(n_aps, SleepTier.FULL_ACTIVE, dtype=int)
    assoc = np.full(num_users, -2, dtype=int)

    max_checks = 0
    total_checks = 0
    n_ctrl_calls = 0

    for t in range(steps):
        # 1. Advance 10 ms physical room state (position, 3D tilt, Markov blockage)
        pos = mob.step()
        ue_norm, b_mask = imp.step(mob.is_paused, mob.heading)

        # 2. Compute optical LoS gain and single-user Wi-Fi baseline rate
        H_los = compute_lifi_los_gain(pos, ue_norm, ap_pos, cfg)
        wifi_single_mbps = compute_wifi_metrics(pos, cfg, num_wifi_users=1)["rate_mbps"]

        prev_ap_states = ap_states.copy()
        prev_assoc = assoc.copy()
        n_hho, n_vho = 0, 0
        n_wifi_cap = 0

        # 3. Coarser-timescale AP-sleep & load-balancing control step
        if t == 0 or (t % ctrl_every == 0):
            # Evaluate potential channel quality (if APs were active) so sleeping
            # APs can be woken when users move under them
            pot_lifi = compute_lifi_metrics(
                H_los, cfg, blockage_mask=b_mask, active_ap_mask=None
            )
            pot_rates = np.where(
                pot_lifi["sinr_db"] >= cfg.optical.outage_snr_db,
                pot_lifi["rate_mbps"],
                0.0,
            )

            decision = controller.decide(
                lifi_sinr_db=pot_lifi["sinr_db"],
                lifi_rate_full_mbps=pot_rates,
                wifi_rate_single_mbps=wifi_single_mbps,
                prev_ap_states=prev_ap_states,
                prev_assoc=prev_assoc,
                lighting_mode=lighting_mode,
                power_model=pm,
            )

            ap_states = decision.ap_states
            assoc = decision.ue_associations
            n_wifi_cap = decision.wifi_cap_enforced
            max_checks = max(max_checks, decision.checks_performed)
            total_checks += decision.checks_performed
            n_ctrl_calls += 1

            if t == 0:
                # Initial placement on tick 0 does not count as flips or handovers
                prev_ap_states = ap_states.copy()
                prev_assoc = assoc.copy()
            else:
                ho.apply_ap_transitions(prev_ap_states, ap_states)
                n_hho, n_vho = ho.apply_ue_handovers(prev_assoc, assoc)

        # 4. Compute actual physical rates with sleeping APs turned off (zero interference)
        serving_mask = (ap_states >= SleepTier.REDUCED_CAP).astype(float)
        actual_lifi = compute_lifi_metrics(
            H_los, cfg, blockage_mask=b_mask, active_ap_mask=serving_mask
        )
        # Apply 20 dB optical decoding floor
        actual_lifi_rates = np.where(
            actual_lifi["sinr_db"] >= cfg.optical.outage_snr_db,
            actual_lifi["rate_mbps"],
            0.0,
        )

        nominal_rates_mbps, wifi_util = compute_effective_rates(
            lifi_rate_full_mbps=actual_lifi_rates,
            wifi_rate_single_mbps=wifi_single_mbps,
            ap_states=ap_states,
            ue_associations=assoc,
            power_model=pm,
        )

        # 5. Enforce HHO (200 ms), VHO (500 ms), and AP wake-up blackouts
        interrupted = ho.get_interrupted_mask(assoc)
        delivered_rates_mbps = np.where(interrupted, 0.0, nominal_rates_mbps)

        # 6. Compute total decoupled system power and update streaming metrics
        p_step = pm.compute_step_power(
            ap_states=ap_states,
            prev_ap_states=prev_ap_states,
            lighting_mode=lighting_mode,
            ue_associations=assoc,
            wifi_utilization=wifi_util,
        )
        metrics.update(
            delivered_rate_mbps=delivered_rates_mbps,
            ue_associations=assoc,
            power=p_step,
            n_hho=n_hho,
            n_vho=n_vho,
            wifi_cap_enforced=n_wifi_cap,
        )
        ho.advance_timers()

    summary = metrics.summary()
    summary["avg_checks_per_ctrl"] = total_checks / max(n_ctrl_calls, 1)
    summary["max_checks_per_ctrl"] = float(max_checks)
    return summary


def save_week3_comparison_plot(
    results_by_mode: dict[str, dict[str, dict[str, float]]],
    baseline_names: list[str],
    out_path: str = "outputs/week3_baselines_check.png",
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    modes = ["daylight", "partial_dimming", "nighttime"]
    mode_labels = ["Daylight", "Partial Dimming", "Nighttime"]
    colors = ["#2b6cb0", "#718096", "#dd6b20", "#2f855a"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)

    # Panel 1: Energy Efficiency across Lighting Modes (RQ2 preview)
    ax = axes[0, 0]
    x = np.arange(len(modes))
    width = 0.19
    for idx, name in enumerate(baseline_names):
        vals = [results_by_mode[m][name]["energy_efficiency_mbits_per_joule"] for m in modes]
        ax.bar(x + (idx - 1.5) * width, vals, width, label=name, color=colors[idx])
    ax.set_xticks(x)
    ax.set_xticklabels(mode_labels)
    ax.set_ylabel("Energy Efficiency (Mbits / Joule)")
    ax.set_title("System Energy Efficiency vs. Ambient Lighting (RQ2)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.25)

    # Daylight detailed metrics for Panels 2-4
    day = results_by_mode["daylight"]
    bx = np.arange(len(baseline_names))

    # Panel 2: Throughput (Avg vs 5th-Percentile) & Fairness
    ax = axes[0, 1]
    avg_tp = [day[n]["avg_user_throughput_mbps"] for n in baseline_names]
    p5_tp = [day[n]["p5_user_throughput_mbps"] for n in baseline_names]
    jfi = [day[n]["jains_fairness_index"] for n in baseline_names]
    w2 = 0.34
    bars1 = ax.bar(bx - w2 / 2, avg_tp, w2, label="Avg Throughput", color="#3182ce")
    ax.bar(bx + w2 / 2, p5_tp, w2, label="5th-Pct Throughput", color="#90cdf4")
    for b, f in zip(bars1, jfi):
        ax.text(
            b.get_x() + w2,
            b.get_height() + 3,
            f"JFI={f:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xticks(bx)
    ax.set_xticklabels(baseline_names, rotation=10)
    ax.set_ylabel("Throughput (Mbps)")
    ax.set_ylim(0, max(avg_tp) * 1.25)
    ax.set_title("User Throughput & Jain's Fairness (Daylight)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel 3: Outage Probability & Wi-Fi Offload Time Ratio
    ax = axes[1, 0]
    outage_pct = [100.0 * day[n]["outage_probability"] for n in baseline_names]
    wifi_pct = [day[n]["wifi_offload_time_ratio_pct"] for n in baseline_names]
    ax.bar(bx - w2 / 2, outage_pct, w2, label="Outage Prob (%)", color="#e53e3e")
    ax.bar(bx + w2 / 2, wifi_pct, w2, label="Wi-Fi Offload Time (%)", color="#805ad5")
    ax.set_xticks(bx)
    ax.set_xticklabels(baseline_names, rotation=10)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Outage Probability & Wi-Fi Offload Ratio (Daylight)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel 4: Stability — Sleep-Flip Rate & Handover Rate (RQ1 preview)
    ax = axes[1, 1]
    flips = [day[n]["sleep_flip_rate_per_min"] for n in baseline_names]
    ho_rate = [day[n]["handover_rate_per_s"] for n in baseline_names]
    ax_twin = ax.twinx()
    b_flips = ax.bar(bx - w2 / 2, flips, w2, label="Sleep Flips / min", color="#dd6b20")
    b_ho = ax_twin.bar(bx + w2 / 2, ho_rate, w2, label="Handovers / s", color="#38a169")
    ax.set_xticks(bx)
    ax.set_xticklabels(baseline_names, rotation=10)
    ax.set_ylabel("Total Sleep Flips / min", color="#dd6b20")
    ax_twin.set_ylabel("Handover Rate (HO / s)", color="#38a169")
    ax.set_title("Control Stability: Sleep Thrashing & Handovers (RQ1)")
    ax.legend([b_flips, b_ho], ["Sleep Flips / min", "Handovers / s"], fontsize=8, loc="upper left")
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Week 3 End-to-End Baseline Verification (16 LiFi APs + 1 Wi-Fi AP, 10 Mobile/Tilting/Blocked UEs, 60 s)",
        fontsize=12,
        fontweight="bold",
    )
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"\nSaved Week 3 baseline comparison figure to {out_path}")


def main() -> None:
    t0 = time.perf_counter()
    lighting_modes = ["daylight", "partial_dimming", "nighttime"]
    baselines = get_week3_baselines(n_lifi_aps=16, seed=42)
    baseline_names = [b.name for b in baselines]

    results_by_mode: dict[str, dict[str, dict[str, float]]] = {}

    for mode in lighting_modes:
        results_by_mode[mode] = {}
        for ctrl in baselines:
            res = run_episode(
                controller=ctrl,
                lighting_mode=mode,
                duration_s=60.0,
                num_users=10,
                mobility_mode="varying_pause",
                control_interval_s=config.CONTROL_INTERVAL_S,
                seed=7,
            )
            results_by_mode[mode][ctrl.name] = res

    elapsed = time.perf_counter() - t0

    # Print full Daylight comparison table
    print("\n=== WEEK 3 END-TO-END BASELINE VERIFICATION (DAYLIGHT | 10 UEs | 60 s | T_ctrl=200 ms) ===")
    header = (
        f"{'Baseline':<15} | {'EE(Mb/J)':>8} | {'AvgMbps':>7} | {'P5Mbps':>6} | "
        f"{'JFI':>5} | {'Out%':>6} | {'Flips/m':>7} | {'HO/s':>5} | {'WiFi%':>5} | {'MaxChk':>6}"
    )
    print(header)
    print("-" * len(header))
    for name in baseline_names:
        r = results_by_mode["daylight"][name]
        print(
            f"{name:<15} | {r['energy_efficiency_mbits_per_joule']:>8.2f} | "
            f"{r['avg_user_throughput_mbps']:>7.1f} | {r['p5_user_throughput_mbps']:>6.1f} | "
            f"{r['jains_fairness_index']:>5.3f} | {100.0 * r['outage_probability']:>5.2f}% | "
            f"{r['sleep_flip_rate_per_min']:>7.1f} | {r['handover_rate_per_s']:>5.2f} | "
            f"{r['wifi_offload_time_ratio_pct']:>5.1f} | {int(r['max_checks_per_ctrl']):>6d}"
        )

    # Print RQ2 Lighting Mode Energy Efficiency table
    print("\n=== ENERGY EFFICIENCY (Mbits/Joule) ACROSS AMBIENT LIGHTING MODES (RQ2) ===")
    print(f"{'Baseline':<15} | {'Daylight':>10} | {'Partial Dim':>11} | {'Nighttime':>10} | {'Night Illum%':>12}")
    print("-" * 68)
    for name in baseline_names:
        d_ee = results_by_mode["daylight"][name]["energy_efficiency_mbits_per_joule"]
        p_ee = results_by_mode["partial_dimming"][name]["energy_efficiency_mbits_per_joule"]
        n_ee = results_by_mode["nighttime"][name]["energy_efficiency_mbits_per_joule"]
        n_il = results_by_mode["nighttime"][name]["illum_energy_share_pct"]
        print(f"{name:<15} | {d_ee:>10.2f} | {p_ee:>11.2f} | {n_ee:>10.2f} | {n_il:>11.1f}%")

    # Complexity assertion for Greedy-EE O(N^2) bound
    greedy_max = results_by_mode["daylight"]["Greedy-EE"]["max_checks_per_ctrl"]
    assert greedy_max <= 136, f"Greedy-EE exceeded O(N^2) bound (136): {greedy_max}"

    save_week3_comparison_plot(results_by_mode, baseline_names)
    print(f"Completed 12 end-to-end episodes (4 baselines x 3 lighting modes) in {elapsed:.1f} s.")


if __name__ == "__main__":
    main()