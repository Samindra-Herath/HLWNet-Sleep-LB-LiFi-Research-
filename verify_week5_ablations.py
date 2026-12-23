"""
verify_week5_ablations.py
Week 5 Mechanism Ablations (5 unseen seeds: 10-14, 30 s, 10 UEs, varying_pause):
  Group A (QL Guardrail Ablation):
    1. Proposed-QL (Full, Guard=ON)   — frozen outputs/qtable_week4.npy, QL_USE_DWELL_GUARD=True
    2. Proposed-QL (No Dwell Guard)   — frozen outputs/qtable_week4.npy, QL_USE_DWELL_GUARD=False
  Group B (Ride-Through vs. Sleep-LB Ablation):
    3. Always-On (Vanilla)            — use_blockage_ride_through=False
    4. Always-On (+Ride-Through)      — use_blockage_ride_through=True
    5. Proposed-Hyst (Full)           — reference anchor

Outputs:
  - Formatted mean +/- std tables printed to stdout (Daylight & Nighttime)
  - outputs/week5_ablations.csv  (raw per-seed rows + summary mean/std rows)
  - outputs/week5_ablations.png  (2x2 publication-ready comparison with error bars)
"""

from concurrent.futures import ProcessPoolExecutor
import csv
import os
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from algorithms import (
    AlwaysOnBaseline,
    HysteresisSleepLBController,
    TabularQLearningSleepLBController,
)
from verify_week3_baselines import run_episode


ABLATION_SEEDS = [10, 11, 12, 13, 14]
LIGHTING_MODES = ["daylight", "nighttime"]
DURATION_S = 30.0
NUM_USERS = 10
MOBILITY_MODE = "varying_pause"

VARIANT_SPECS = [
    ("Group A: QL Guardrail", "Proposed-QL (Full, Guard=ON)"),
    ("Group A: QL Guardrail", "Proposed-QL (No Dwell Guard)"),
    ("Group B: Ride-Through vs Sleep-LB", "Always-On (Vanilla)"),
    ("Group B: Ride-Through vs Sleep-LB", "Always-On (+Ride-Through)"),
    ("Group B: Ride-Through vs Sleep-LB", "Proposed-Hyst (Full)"),
]


def _make_controller(variant: str, qtable_path: str):
    if variant == "Proposed-QL (Full, Guard=ON)":
        return TabularQLearningSleepLBController(
            n_lifi_aps=16,
            training=False,
            epsilon=0.0,
            qtable_path=qtable_path,
            use_dwell_guard=True,
            seed=42,
        )
    if variant == "Proposed-QL (No Dwell Guard)":
        return TabularQLearningSleepLBController(
            n_lifi_aps=16,
            training=False,
            epsilon=0.0,
            qtable_path=qtable_path,
            use_dwell_guard=False,
            seed=42,
        )
    if variant == "Always-On (Vanilla)":
        return AlwaysOnBaseline(n_lifi_aps=16, use_blockage_ride_through=False)
    if variant == "Always-On (+Ride-Through)":
        return AlwaysOnBaseline(n_lifi_aps=16, use_blockage_ride_through=True)
    if variant == "Proposed-Hyst (Full)":
        return HysteresisSleepLBController(n_lifi_aps=16)
    raise ValueError(f"Unknown ablation variant: {variant}")


def _run_ablation_worker(
    args: tuple[str, str, str, int, str],
) -> dict[str, float | int | str]:
    group, variant, mode, seed, qtable_path = args
    ctrl = _make_controller(variant, qtable_path)

    q_snap = (
        ctrl.q_table.copy()
        if isinstance(ctrl, TabularQLearningSleepLBController)
        else None
    )

    res = run_episode(
        controller=ctrl,
        lighting_mode=mode,
        duration_s=DURATION_S,
        num_users=NUM_USERS,
        mobility_mode=MOBILITY_MODE,
        control_interval_s=config.CONTROL_INTERVAL_S,
        seed=seed,
    )

    if isinstance(ctrl, TabularQLearningSleepLBController):
        assert ctrl.training is False and ctrl.epsilon == 0.0
        assert q_snap is not None and np.array_equal(ctrl.q_table, q_snap), (
            f"Zero-leakage violation: Q-table changed during ablation ({variant})!"
        )

    sub_timer_flips = int(getattr(ctrl, "sub_timer_flips_count", 0))
    ridethroughs = int(getattr(ctrl, "blockage_ridethrough_count", 0))
    wifi_cap_cnt = int(res.get("wifi_cap_enforced_count", 0.0))

    if variant in ("Proposed-QL (Full, Guard=ON)", "Proposed-Hyst (Full)"):
        assert sub_timer_flips == 0, (
            f"Dwell invariant violated for {variant} ({mode}, seed={seed}): {sub_timer_flips}"
        )
    if variant.startswith("Always-On"):
        assert res["sleep_flip_rate_per_min"] == 0.0, (
            f"{variant} must keep all 16 LiFi APs FULL_ACTIVE (0 flips)!"
        )

    return {
        "group": group,
        "variant": variant,
        "lighting_mode": mode,
        "seed": seed,
        "ee_mb_per_j": float(res["energy_efficiency_mbits_per_joule"]),
        "avg_mbps": float(res["avg_user_throughput_mbps"]),
        "p5_mbps": float(res["p5_user_throughput_mbps"]),
        "jfi": float(res["jains_fairness_index"]),
        "outage_pct": 100.0 * float(res["outage_probability"]),
        "flips_per_min": float(res["sleep_flip_rate_per_min"]),
        "sub_timer_flips": float(sub_timer_flips),
        "ho_per_s": float(res["handover_rate_per_s"]),
        "wifi_pct": float(res["wifi_offload_time_ratio_pct"]),
        "blockage_ridethrough_count": float(ridethroughs),
        "wifi_cap_enforced_count": float(wifi_cap_cnt),
    }


def save_ablation_csv(
    records: list[dict[str, float | int | str]],
    summary_stats: dict[tuple[str, str], dict[str, tuple[float, float]]],
    out_path: str,
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fieldnames = [
        "row_type",
        "group",
        "variant",
        "lighting_mode",
        "seed",
        "ee_mb_per_j",
        "ee_std",
        "avg_mbps",
        "avg_mbps_std",
        "p5_mbps",
        "p5_mbps_std",
        "jfi",
        "jfi_std",
        "outage_pct",
        "outage_pct_std",
        "flips_per_min",
        "flips_per_min_std",
        "sub_timer_flips",
        "sub_timer_flips_std",
        "ho_per_s",
        "ho_per_s_std",
        "wifi_pct",
        "wifi_pct_std",
        "blockage_ridethrough_count",
        "blockage_ridethrough_std",
        "wifi_cap_enforced_count",
        "wifi_cap_enforced_std",
    ]
    metric_cols = [
        ("ee_mb_per_j", "ee_std"),
        ("avg_mbps", "avg_mbps_std"),
        ("p5_mbps", "p5_mbps_std"),
        ("jfi", "jfi_std"),
        ("outage_pct", "outage_pct_std"),
        ("flips_per_min", "flips_per_min_std"),
        ("sub_timer_flips", "sub_timer_flips_std"),
        ("ho_per_s", "ho_per_s_std"),
        ("wifi_pct", "wifi_pct_std"),
        ("blockage_ridethrough_count", "blockage_ridethrough_std"),
        ("wifi_cap_enforced_count", "wifi_cap_enforced_std"),
    ]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        # Raw per-seed rows
        for rec in records:
            row: dict[str, object] = {
                "row_type": "per_seed",
                "group": rec["group"],
                "variant": rec["variant"],
                "lighting_mode": rec["lighting_mode"],
                "seed": rec["seed"],
            }
            for m_col, s_col in metric_cols:
                row[m_col] = f"{float(rec[m_col]):.6f}"
                row[s_col] = ""
            writer.writerow(row)

        # Summary mean +/- std rows
        for mode in LIGHTING_MODES:
            for group, variant in VARIANT_SPECS:
                st = summary_stats[(mode, variant)]
                row = {
                    "row_type": "summary",
                    "group": group,
                    "variant": variant,
                    "lighting_mode": mode,
                    "seed": "mean_std",
                }
                for m_col, s_col in metric_cols:
                    mean_v, std_v = st[m_col]
                    row[m_col] = f"{mean_v:.6f}"
                    row[s_col] = f"{std_v:.6f}"
                writer.writerow(row)

    print(f"Saved ablation CSV to {out_path}")


def save_ablation_plot(
    summary_stats: dict[tuple[str, str], dict[str, tuple[float, float]]],
    out_path: str,
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    variants = [v for _, v in VARIANT_SPECS]
    short_labels = [
        "Proposed-QL\n(Guard=ON)",
        "Proposed-QL\n(No Guard)",
        "Always-On\n(Vanilla)",
        "Always-On\n(+Ride-Through)",
        "Proposed-Hyst\n(Full)",
    ]

    x = np.arange(len(variants), dtype=float)
    width = 0.36
    c_day = "#2b6cb0"
    c_ngt = "#6b46c1"

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2), constrained_layout=True)

    panel_specs = [
        (axes[0, 0], "ee_mb_per_j", "Energy Efficiency (Mbits / Joule)", "System Energy Efficiency (Daylight vs. Nighttime)"),
        (axes[0, 1], "outage_pct", "Outage Probability (%)", "User Outage Probability (Daylight vs. Nighttime)"),
        (axes[1, 0], "flips_per_min", "Total Sleep Flips / min", "AP Sleep-State Thrashing (Flips/min)"),
        (axes[1, 1], "ho_per_s", "Handover Rate (HO / s)", "Handover Stability (HHO + VHO / s)"),
    ]

    for ax, metric_key, ylabel, title in panel_specs:
        day_m = [summary_stats[("daylight", v)][metric_key][0] for v in variants]
        day_s = [summary_stats[("daylight", v)][metric_key][1] for v in variants]
        ngt_m = [summary_stats[("nighttime", v)][metric_key][0] for v in variants]
        ngt_s = [summary_stats[("nighttime", v)][metric_key][1] for v in variants]

        b_day = ax.bar(
            x - width / 2.0,
            day_m,
            width,
            yerr=day_s,
            capsize=3.5,
            error_kw=dict(ecolor="#1a202c", lw=1.0),
            color=c_day,
            alpha=0.92,
            label="Daylight (0 W LED bias)",
        )
        b_ngt = ax.bar(
            x + width / 2.0,
            ngt_m,
            width,
            yerr=ngt_s,
            capsize=3.5,
            error_kw=dict(ecolor="#1a202c", lw=1.0),
            color=c_ngt,
            alpha=0.88,
            label="Nighttime (144 W LED bias)",
        )

        # Visual divider separating Group A (QL Guardrail) and Group B (Ride-Through vs Sleep-LB)
        ax.axvline(1.5, color="#718096", linestyle="--", linewidth=1.1, alpha=0.8)

        max_top = max(
            [m + s for m, s in zip(day_m, day_s)] + [m + s for m, s in zip(ngt_m, ngt_s)] + [1.0]
        )
        ax.set_ylim(0.0, max_top * 1.24)
        ax.text(
            0.5,
            max_top * 1.15,
            "Group A: QL Guardrail",
            ha="center",
            va="top",
            fontsize=8.5,
            fontweight="bold",
            color="#2d3748",
        )
        ax.text(
            3.0,
            max_top * 1.15,
            "Group B: Ride-Through vs. Sleep-LB",
            ha="center",
            va="top",
            fontsize=8.5,
            fontweight="bold",
            color="#2d3748",
        )

        # Value annotations on bars
        for bars, means, stds in [(b_day, day_m, day_s), (b_ngt, ngt_m, ngt_s)]:
            for bar, m_val, s_val in zip(bars, means, stds):
                fmt = f"{m_val:.1f}" if metric_key in ("flips_per_min", "outage_pct") else f"{m_val:.2f}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    m_val + s_val + max_top * 0.015,
                    fmt,
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color="#1a202c",
                )

        # Extra sub_timer_flips callout on Flips/min panel
        if metric_key == "flips_per_min":
            stf_on = summary_stats[("daylight", "Proposed-QL (Full, Guard=ON)")]["sub_timer_flips"][0]
            stf_off = summary_stats[("daylight", "Proposed-QL (No Dwell Guard)")]["sub_timer_flips"][0]
            ax.text(
                0.98,
                0.76,
                f"Daylight sub_timer_flips:\n"
                f"  Guard=ON: {stf_on:.1f}\n"
                f"  No Guard: {stf_off:.1f}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffaf0", edgecolor="#dd6b20", alpha=0.95),
            )

        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.25)
        if ax is axes[0, 0]:
            ax.legend(fontsize=8.5, loc="upper right", bbox_to_anchor=(1.0, 0.90))

    fig.suptitle(
        "Week 5 Controlled Mechanism Ablations (5 Unseen Seeds 10–14, 30 s, 10 UEs, varying_pause | Mean ± Std)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved ablation figure to {out_path}")


def main() -> None:
    t0 = time.perf_counter()
    qtable_path = str(ROOT_DIR / config.QL_QTABLE_PATH)
    assert os.path.isfile(qtable_path), f"Frozen Q-table not found at {qtable_path}"

    # Strict zero-leakage seed assertion
    train_seeds = set(range(100, 100 + config.QL_TRAIN_EPISODES))
    assert set(ABLATION_SEEDS).isdisjoint(train_seeds), "Seed leakage detected!"
    assert 7 not in ABLATION_SEEDS, "Ablation seeds should be disjoint from Week 4 eval seed 7!"

    q_disk_before = np.load(qtable_path).copy()

    jobs = [
        (group, variant, mode, seed, qtable_path)
        for mode in LIGHTING_MODES
        for group, variant in VARIANT_SPECS
        for seed in ABLATION_SEEDS
    ]

    n_workers = min(os.cpu_count() or 4, 6)
    records: list[dict[str, float | int | str]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for rec in pool.map(_run_ablation_worker, jobs):
            records.append(rec)

    assert np.array_equal(q_disk_before, np.load(qtable_path)), (
        "Zero-leakage violation: Q-table file modified during ablation!"
    )

    metric_keys = [
        "ee_mb_per_j",
        "avg_mbps",
        "p5_mbps",
        "jfi",
        "outage_pct",
        "flips_per_min",
        "sub_timer_flips",
        "ho_per_s",
        "wifi_pct",
        "blockage_ridethrough_count",
        "wifi_cap_enforced_count",
    ]
    summary_stats: dict[tuple[str, str], dict[str, tuple[float, float]]] = {}
    for mode in LIGHTING_MODES:
        for _, variant in VARIANT_SPECS:
            sub = [r for r in records if r["lighting_mode"] == mode and r["variant"] == variant]
            summary_stats[(mode, variant)] = {
                k: (
                    float(np.mean([float(r[k]) for r in sub])),
                    float(np.std([float(r[k]) for r in sub])),
                )
                for k in metric_keys
            }

    # Print formatted Mean +/- Std tables
    for mode in LIGHTING_MODES:
        print(
            f"\n=== WEEK 5 MECHANISM ABLATIONS — {mode.upper()} "
            f"(Seeds {ABLATION_SEEDS[0]}–{ABLATION_SEEDS[-1]}, {DURATION_S:.0f} s, {NUM_USERS} UEs | Mean ± Std) ==="
        )
        header = (
            f"{'Variant':<29} | {'EE (Mb/J)':>13} | {'Avg Mbps':>13} | {'P5 Mbps':>13} | "
            f"{'JFI':>11} | {'Outage %':>13} | {'Flips/min':>15} | {'SubTmr':>11} | "
            f"{'HO/s':>11} | {'Wi-Fi %':>11}"
        )
        print(header)
        print("-" * len(header))
        for idx, (_, variant) in enumerate(VARIANT_SPECS):
            if idx == 2:
                print("-" * len(header))
            st = summary_stats[(mode, variant)]
            print(
                f"{variant:<29} | "
                f"{st['ee_mb_per_j'][0]:6.2f}±{st['ee_mb_per_j'][1]:5.2f} | "
                f"{st['avg_mbps'][0]:6.1f}±{st['avg_mbps'][1]:5.1f} | "
                f"{st['p5_mbps'][0]:6.1f}±{st['p5_mbps'][1]:5.1f} | "
                f"{st['jfi'][0]:5.3f}±{st['jfi'][1]:5.3f} | "
                f"{st['outage_pct'][0]:5.2f}±{st['outage_pct'][1]:4.2f}% | "
                f"{st['flips_per_min'][0]:7.1f}±{st['flips_per_min'][1]:6.1f} | "
                f"{st['sub_timer_flips'][0]:5.1f}±{st['sub_timer_flips'][1]:4.1f} | "
                f"{st['ho_per_s'][0]:5.2f}±{st['ho_per_s'][1]:4.2f} | "
                f"{st['wifi_pct'][0]:5.1f}±{st['wifi_pct'][1]:4.1f}%"
            )

    csv_path = str(ROOT_DIR / "outputs" / "week5_ablations.csv")
    png_path = str(ROOT_DIR / "outputs" / "week5_ablations.png")
    save_ablation_csv(records, summary_stats, csv_path)
    save_ablation_plot(summary_stats, png_path)

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted {len(jobs)} ablation episodes in {elapsed:.1f} s.")


if __name__ == "__main__":
    main()
