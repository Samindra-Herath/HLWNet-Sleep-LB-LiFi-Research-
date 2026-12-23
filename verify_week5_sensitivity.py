"""
verify_week5_sensitivity.py
Week 5 One-at-a-Time (OAT) Hyperparameter Sensitivity Sweeps around Week 4 HYST_* defaults
across 3 unseen seeds (10, 11, 12), 30 s per episode, varying_pause mobility:

  Sweep 1 — Dwell Timers (10 UEs, Daylight & Nighttime):
    - HYST_MIN_WAKE_DWELL_S  (default 2.00 s): [0.4, 1.0, 2.0, 3.0, 4.0]
    - HYST_MIN_SLEEP_DWELL_S (default 1.20 s): [0.4, 0.8, 1.2, 2.0, 3.0]

  Sweep 2 — Blockage Ride-Through & Idle Grace (10 UEs, Daylight & Nighttime):
    - Ride-through scale on (0.40 s HHO / 0.60 s VHO) (default 1.0): [0.0, 0.5, 1.0, 1.5, 2.5]
    - HYST_AP_IDLE_PERSIST_S (default 1.00 s): [0.2, 0.6, 1.0, 1.6, 2.4]

  Sweep 3 — Wi-Fi Congestion Cap Stress Test (25 UEs & 30 UEs, Daylight):
    - Concurrent Wi-Fi cap (default 3): [2, 3, 4, 6, 999] (999 = uncapped)
    - Logs wifi_cap_enforced_count alongside EE, Avg Mbps, P5 Mbps, JFI, Outage %,
      Flips/min, HO/s, and Wi-Fi %.

Outputs:
  - Formatted summary tables to stdout (Week 4 defaults marked with `*`)
  - outputs/week5_sensitivity.csv  (raw per-seed rows + summary mean/std rows)
  - outputs/week5_sensitivity.png  (2x3 publication-ready sensitivity figure)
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
from algorithms import HysteresisSleepLBController
from verify_week3_baselines import run_episode


SENS_SEEDS = [10, 11, 12]
DURATION_S = 30.0
MOBILITY_MODE = "varying_pause"

SWEEP_DEFS = [
    {
        "sweep_id": "sweep1_wake_dwell",
        "title": "Sweep 1a: Wake Dwell Timer (HYST_MIN_WAKE_DWELL_S)",
        "param_name": "min_wake_dwell_s",
        "values": [0.4, 1.0, 2.0, 3.0, 4.0],
        "default": 2.0,
        "modes": ["daylight", "nighttime"],
        "densities": [10],
    },
    {
        "sweep_id": "sweep1_sleep_dwell",
        "title": "Sweep 1b: Sleep Dwell Timer (HYST_MIN_SLEEP_DWELL_S)",
        "param_name": "min_sleep_dwell_s",
        "values": [0.4, 0.8, 1.2, 2.0, 3.0],
        "default": 1.2,
        "modes": ["daylight", "nighttime"],
        "densities": [10],
    },
    {
        "sweep_id": "sweep2_ridethrough_scale",
        "title": "Sweep 2a: Blockage Ride-Through Scale (0.40s/0.60s * scale)",
        "param_name": "ridethrough_scale",
        "values": [0.0, 0.5, 1.0, 1.5, 2.5],
        "default": 1.0,
        "modes": ["daylight", "nighttime"],
        "densities": [10],
    },
    {
        "sweep_id": "sweep2_idle_grace",
        "title": "Sweep 2b: Empty-AP Idle Grace (HYST_AP_IDLE_PERSIST_S)",
        "param_name": "ap_idle_persist_s",
        "values": [0.2, 0.6, 1.0, 1.6, 2.4],
        "default": 1.0,
        "modes": ["daylight", "nighttime"],
        "densities": [10],
    },
    {
        "sweep_id": "sweep3_wifi_cap",
        "title": "Sweep 3: Wi-Fi Congestion Cap Stress Test (Max Concurrent Wi-Fi UEs)",
        "param_name": "wifi_cap_users",
        "values": [2, 3, 4, 6, 999],
        "default": 3,
        "modes": ["daylight"],
        "densities": [25, 30],
    },
]


def _build_hyst_controller(param_name: str, param_value: float) -> HysteresisSleepLBController:
    if param_name == "min_wake_dwell_s":
        return HysteresisSleepLBController(n_lifi_aps=16, min_wake_dwell_s=float(param_value))
    if param_name == "min_sleep_dwell_s":
        return HysteresisSleepLBController(n_lifi_aps=16, min_sleep_dwell_s=float(param_value))
    if param_name == "ridethrough_scale":
        scale = float(param_value)
        return HysteresisSleepLBController(
            n_lifi_aps=16,
            hho_persist_s=scale * config.HYST_HHO_PERSIST_S,
            vho_persist_s=scale * config.HYST_VHO_PERSIST_S,
        )
    if param_name == "ap_idle_persist_s":
        return HysteresisSleepLBController(n_lifi_aps=16, ap_idle_persist_s=float(param_value))
    if param_name == "wifi_cap_users":
        # compute_effective_rates maps 4 Wi-Fi users to utilization 1.0
        return HysteresisSleepLBController(n_lifi_aps=16, wifi_util_cap=float(param_value) / 4.0)
    raise ValueError(f"Unknown sensitivity parameter: {param_name}")


def _run_sens_worker(
    args: tuple[str, str, float, bool, str, int, int],
) -> dict[str, float | int | str | bool]:
    sweep_id, param_name, param_value, is_default, mode, num_users, seed = args
    ctrl = _build_hyst_controller(param_name, param_value)
    res = run_episode(
        controller=ctrl,
        lighting_mode=mode,
        duration_s=DURATION_S,
        num_users=num_users,
        mobility_mode=MOBILITY_MODE,
        control_interval_s=config.CONTROL_INTERVAL_S,
        seed=seed,
    )
    assert ctrl.sub_timer_flips_count == 0, (
        f"Dwell invariant broken in {sweep_id} ({param_name}={param_value}, {mode}, U={num_users}, seed={seed}): "
        f"{ctrl.sub_timer_flips_count}"
    )
    assert int(res["wifi_cap_enforced_count"]) == ctrl.wifi_cap_enforced_count

    return {
        "sweep_id": sweep_id,
        "param_name": param_name,
        "param_value": float(param_value),
        "is_default": is_default,
        "lighting_mode": mode,
        "num_users": num_users,
        "seed": seed,
        "ee_mb_per_j": float(res["energy_efficiency_mbits_per_joule"]),
        "avg_mbps": float(res["avg_user_throughput_mbps"]),
        "p5_mbps": float(res["p5_user_throughput_mbps"]),
        "jfi": float(res["jains_fairness_index"]),
        "outage_pct": 100.0 * float(res["outage_probability"]),
        "flips_per_min": float(res["sleep_flip_rate_per_min"]),
        "sub_timer_flips": float(ctrl.sub_timer_flips_count),
        "ho_per_s": float(res["handover_rate_per_s"]),
        "wifi_pct": float(res["wifi_offload_time_ratio_pct"]),
        "wifi_cap_enforced_count": float(res["wifi_cap_enforced_count"]),
        "blockage_ridethrough_count": float(ctrl.blockage_ridethrough_count),
    }


def _fmt_param_val(param_name: str, val: float, is_default: bool) -> str:
    if param_name == "wifi_cap_users":
        label = "999 (uncap)" if int(val) >= 999 else f"{int(val)}"
    else:
        label = f"{val:.1f}"
    return f"{label}*" if is_default else label


def save_sensitivity_csv(
    records: list[dict[str, float | int | str | bool]],
    summary_map: dict[tuple[str, str, int, float], dict[str, tuple[float, float]]],
    out_path: str,
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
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
        ("wifi_cap_enforced_count", "wifi_cap_enforced_std"),
        ("blockage_ridethrough_count", "blockage_ridethrough_std"),
    ]
    fieldnames = [
        "row_type",
        "sweep_id",
        "param_name",
        "param_value",
        "is_default",
        "lighting_mode",
        "num_users",
        "seed",
    ] + [c for pair in metric_cols for c in pair]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for rec in records:
            row: dict[str, object] = {
                "row_type": "per_seed",
                "sweep_id": rec["sweep_id"],
                "param_name": rec["param_name"],
                "param_value": rec["param_value"],
                "is_default": rec["is_default"],
                "lighting_mode": rec["lighting_mode"],
                "num_users": rec["num_users"],
                "seed": rec["seed"],
            }
            for m_col, s_col in metric_cols:
                row[m_col] = f"{float(rec[m_col]):.6f}"
                row[s_col] = ""
            writer.writerow(row)

        for sw in SWEEP_DEFS:
            sid = sw["sweep_id"]
            pname = sw["param_name"]
            default_v = float(sw["default"])
            for mode in sw["modes"]:
                for n_u in sw["densities"]:
                    for val in sw["values"]:
                        v_f = float(val)
                        st = summary_map[(sid, mode, n_u, v_f)]
                        row = {
                            "row_type": "summary",
                            "sweep_id": sid,
                            "param_name": pname,
                            "param_value": v_f,
                            "is_default": abs(v_f - default_v) < 1e-9,
                            "lighting_mode": mode,
                            "num_users": n_u,
                            "seed": "mean_std",
                        }
                        for m_col, s_col in metric_cols:
                            m_v, s_v = st[m_col]
                            row[m_col] = f"{m_v:.6f}"
                            row[s_col] = f"{s_v:.6f}"
                        writer.writerow(row)

    print(f"Saved sensitivity CSV to {out_path}")


def save_sensitivity_plot(
    summary_map: dict[tuple[str, str, int, float], dict[str, tuple[float, float]]],
    out_path: str,
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.4), constrained_layout=True)

    # Helper for Sweeps 1 & 2 (Daylight & Nighttime EE on left axis, secondary metric on right)
    def plot_dual_oat(
        ax,
        sweep_id: str,
        values: list[float],
        default_v: float,
        xlabel: str,
        title: str,
        right_key: str,
        right_label: str,
        right_color: str,
    ) -> None:
        xs = np.array(values, dtype=float)
        day_ee_m = [summary_map[(sweep_id, "daylight", 10, v)]["ee_mb_per_j"][0] for v in values]
        day_ee_s = [summary_map[(sweep_id, "daylight", 10, v)]["ee_mb_per_j"][1] for v in values]
        ngt_ee_m = [summary_map[(sweep_id, "nighttime", 10, v)]["ee_mb_per_j"][0] for v in values]
        ngt_ee_s = [summary_map[(sweep_id, "nighttime", 10, v)]["ee_mb_per_j"][1] for v in values]
        sec_m = [summary_map[(sweep_id, "daylight", 10, v)][right_key][0] for v in values]
        sec_s = [summary_map[(sweep_id, "daylight", 10, v)][right_key][1] for v in values]

        l1 = ax.errorbar(
            xs, day_ee_m, yerr=day_ee_s, fmt="o-", color="#2b6cb0", lw=2.0, capsize=3,
            label="Daylight EE (Mb/J)",
        )
        l2 = ax.errorbar(
            xs, ngt_ee_m, yerr=ngt_ee_s, fmt="s-", color="#6b46c1", lw=1.9, capsize=3,
            label="Nighttime EE (Mb/J)",
        )
        v_line = ax.axvline(default_v, color="#4a5568", linestyle="--", lw=1.3, alpha=0.85, label="Week 4 Default")
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel("Energy Efficiency (Mbits / Joule)", color="#2b6cb0", fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.25)

        ax2 = ax.twinx()
        l3 = ax2.errorbar(
            xs, sec_m, yerr=sec_s, fmt="^--", color=right_color, lw=1.8, capsize=3,
            label=f"Daylight {right_label}",
        )
        ax2.set_ylabel(right_label, color=right_color, fontsize=9)
        ax2.tick_params(axis="y", labelcolor=right_color)

        handles = [l1, l2, l3, v_line]
        labels = [h.get_label() for h in handles]
        ax.legend(handles, labels, fontsize=7.2, loc="best")

    # Panel (0, 0): Wake Dwell Timer
    plot_dual_oat(
        axes[0, 0],
        sweep_id="sweep1_wake_dwell",
        values=[0.4, 1.0, 2.0, 3.0, 4.0],
        default_v=2.0,
        xlabel="HYST_MIN_WAKE_DWELL_S (s)",
        title="Sweep 1a: Wake Dwell Timer (10 UEs)",
        right_key="flips_per_min",
        right_label="Sleep Flips / min",
        right_color="#dd6b20",
    )

    # Panel (0, 1): Sleep Dwell Timer
    plot_dual_oat(
        axes[0, 1],
        sweep_id="sweep1_sleep_dwell",
        values=[0.4, 0.8, 1.2, 2.0, 3.0],
        default_v=1.2,
        xlabel="HYST_MIN_SLEEP_DWELL_S (s)",
        title="Sweep 1b: Sleep Dwell Timer (10 UEs)",
        right_key="flips_per_min",
        right_label="Sleep Flips / min",
        right_color="#dd6b20",
    )

    # Panel (0, 2): Blockage Ride-Through Scale
    plot_dual_oat(
        axes[0, 2],
        sweep_id="sweep2_ridethrough_scale",
        values=[0.0, 0.5, 1.0, 1.5, 2.5],
        default_v=1.0,
        xlabel="Ride-Through Scale (× 0.40s HHO / 0.60s VHO)",
        title="Sweep 2a: Blockage Ride-Through Scale (10 UEs)",
        right_key="outage_pct",
        right_label="Outage Prob (%)",
        right_color="#e53e3e",
    )

    # Panel (1, 0): Empty-AP Idle Grace
    plot_dual_oat(
        axes[1, 0],
        sweep_id="sweep2_idle_grace",
        values=[0.2, 0.6, 1.0, 1.6, 2.4],
        default_v=1.0,
        xlabel="HYST_AP_IDLE_PERSIST_S (s)",
        title="Sweep 2b: Empty-AP Idle Grace (10 UEs)",
        right_key="flips_per_min",
        right_label="Sleep Flips / min",
        right_color="#dd6b20",
    )

    # Panel (1, 1): Sweep 3a — Wi-Fi Congestion Cap: P5 Mbps & EE at 25 / 30 UEs
    caps = [2, 3, 4, 6, 999]
    cap_labels = ["2", "3*", "4", "6", "Uncap"]
    cx = np.arange(len(caps), dtype=float)
    ax = axes[1, 1]
    ax2 = ax.twinx()

    p5_25_m = [summary_map[("sweep3_wifi_cap", "daylight", 25, float(c))]["p5_mbps"][0] for c in caps]
    p5_25_s = [summary_map[("sweep3_wifi_cap", "daylight", 25, float(c))]["p5_mbps"][1] for c in caps]
    p5_30_m = [summary_map[("sweep3_wifi_cap", "daylight", 30, float(c))]["p5_mbps"][0] for c in caps]
    p5_30_s = [summary_map[("sweep3_wifi_cap", "daylight", 30, float(c))]["p5_mbps"][1] for c in caps]
    ee_25_m = [summary_map[("sweep3_wifi_cap", "daylight", 25, float(c))]["ee_mb_per_j"][0] for c in caps]
    ee_30_m = [summary_map[("sweep3_wifi_cap", "daylight", 30, float(c))]["ee_mb_per_j"][0] for c in caps]

    h1 = ax.errorbar(cx, p5_25_m, yerr=p5_25_s, fmt="o-", color="#2f855a", lw=2.0, capsize=3, label="P5 Mbps (25 UEs)")
    h2 = ax.errorbar(cx, p5_30_m, yerr=p5_30_s, fmt="s-.", color="#38a169", lw=1.8, capsize=3, label="P5 Mbps (30 UEs)")
    ax.axvline(1.0, color="#4a5568", linestyle="--", lw=1.3, alpha=0.85)
    h3 = ax2.plot(cx, ee_25_m, "^--", color="#2b6cb0", lw=1.7, label="EE Mb/J (25 UEs)")[0]
    h4 = ax2.plot(cx, ee_30_m, "d:", color="#6b46c1", lw=1.7, label="EE Mb/J (30 UEs)")[0]

    ax.set_xticks(cx)
    ax.set_xticklabels(cap_labels)
    ax.set_xlabel("Concurrent Wi-Fi User Cap (3* = Week 4 Default)", fontsize=9)
    ax.set_ylabel("5th-Percentile Throughput (Mbps)", color="#2f855a", fontsize=9)
    ax2.set_ylabel("Energy Efficiency (Mbits / Joule)", color="#2b6cb0", fontsize=9)
    ax.set_title("Sweep 3a: Wi-Fi Cap Stress — P5 Rate & EE (Daylight)", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend([h1, h2, h3, h4], [h.get_label() for h in (h1, h2, h3, h4)], fontsize=7.5, loc="best")

    # Panel (1, 2): Sweep 3b — Wi-Fi Cap Enforced Count & Wi-Fi Offload % at 25 / 30 UEs
    ax = axes[1, 2]
    ax2 = ax.twinx()
    bw = 0.34

    enf_25_m = [summary_map[("sweep3_wifi_cap", "daylight", 25, float(c))]["wifi_cap_enforced_count"][0] for c in caps]
    enf_25_s = [summary_map[("sweep3_wifi_cap", "daylight", 25, float(c))]["wifi_cap_enforced_count"][1] for c in caps]
    enf_30_m = [summary_map[("sweep3_wifi_cap", "daylight", 30, float(c))]["wifi_cap_enforced_count"][0] for c in caps]
    enf_30_s = [summary_map[("sweep3_wifi_cap", "daylight", 30, float(c))]["wifi_cap_enforced_count"][1] for c in caps]
    wf_25_m = [summary_map[("sweep3_wifi_cap", "daylight", 25, float(c))]["wifi_pct"][0] for c in caps]
    wf_30_m = [summary_map[("sweep3_wifi_cap", "daylight", 30, float(c))]["wifi_pct"][0] for c in caps]

    b1 = ax.bar(cx - bw / 2, enf_25_m, bw, yerr=enf_25_s, capsize=2.5, color="#90cdf4", edgecolor="#2b6cb0", label="Cap Enforced (25 UEs)")
    b2 = ax.bar(cx + bw / 2, enf_30_m, bw, yerr=enf_30_s, capsize=2.5, color="#3182ce", edgecolor="#1a365d", label="Cap Enforced (30 UEs)")
    ax.axvline(1.0, color="#4a5568", linestyle="--", lw=1.3, alpha=0.85)

    w1 = ax2.plot(cx, wf_25_m, "o-", color="#805ad5", lw=1.9, label="Wi-Fi % (25 UEs)")[0]
    w2 = ax2.plot(cx, wf_30_m, "s--", color="#d53f8c", lw=1.9, label="Wi-Fi % (30 UEs)")[0]

    ax.set_xticks(cx)
    ax.set_xticklabels(cap_labels)
    ax.set_xlabel("Concurrent Wi-Fi User Cap (3* = Week 4 Default)", fontsize=9)
    ax.set_ylabel("wifi_cap_enforced_count (events / 30 s)", color="#2b6cb0", fontsize=9)
    ax2.set_ylabel("Wi-Fi Offload Time (%)", color="#805ad5", fontsize=9)
    ax.set_ylim(0.0, max(m + s for m, s in zip(enf_30_m, enf_30_s)) * 1.15)
    ax2.set_ylim(min(wf_30_m) - 0.3, max(wf_25_m) + 1.4)
    ax.set_title("Sweep 3b: Wi-Fi Cap Enforcement & Offload (Daylight)", fontsize=10, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend([b1, b2, w1, w2], ["Cap Enforced (25 UEs)", "Cap Enforced (30 UEs)", "Wi-Fi % (25 UEs)", "Wi-Fi % (30 UEs)"], fontsize=7.5, loc="upper right")

    fig.suptitle(
        "Week 5 Proposed-Hyst One-at-a-Time (OAT) Hyperparameter Sensitivity Sweeps (Seeds 10–12, 30 s, varying_pause | Mean ± Std)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved sensitivity figure to {out_path}")


def main() -> None:
    t0 = time.perf_counter()

    # Strict zero-leakage seed assertion
    train_seeds = set(range(100, 100 + config.QL_TRAIN_EPISODES))
    assert set(SENS_SEEDS).isdisjoint(train_seeds), "Seed leakage detected!"
    assert 7 not in SENS_SEEDS, "Sensitivity seeds should be disjoint from Week 4 eval seed 7!"

    jobs: list[tuple[str, str, float, bool, str, int, int]] = []
    for sw in SWEEP_DEFS:
        sid = sw["sweep_id"]
        pname = sw["param_name"]
        default_v = float(sw["default"])
        for mode in sw["modes"]:
            for n_u in sw["densities"]:
                for val in sw["values"]:
                    v_f = float(val)
                    is_def = abs(v_f - default_v) < 1e-9
                    for seed in SENS_SEEDS:
                        jobs.append((sid, pname, v_f, is_def, mode, n_u, seed))

    n_workers = min(os.cpu_count() or 4, 8)
    records: list[dict[str, float | int | str | bool]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for rec in pool.map(_run_sens_worker, jobs):
            records.append(rec)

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
        "wifi_cap_enforced_count",
        "blockage_ridethrough_count",
    ]
    summary_map: dict[tuple[str, str, int, float], dict[str, tuple[float, float]]] = {}
    for sw in SWEEP_DEFS:
        sid = sw["sweep_id"]
        for mode in sw["modes"]:
            for n_u in sw["densities"]:
                for val in sw["values"]:
                    v_f = float(val)
                    sub = [
                        r
                        for r in records
                        if r["sweep_id"] == sid
                        and r["lighting_mode"] == mode
                        and int(r["num_users"]) == n_u
                        and abs(float(r["param_value"]) - v_f) < 1e-9
                    ]
                    summary_map[(sid, mode, n_u, v_f)] = {
                        k: (
                            float(np.mean([float(r[k]) for r in sub])),
                            float(np.std([float(r[k]) for r in sub])),
                        )
                        for k in metric_keys
                    }

    # Print formatted tables per sweep (marking Week 4 defaults with '*')
    for sw in SWEEP_DEFS:
        sid = sw["sweep_id"]
        pname = sw["param_name"]
        default_v = float(sw["default"])
        print(f"\n=== {sw['title']} (Seeds {SENS_SEEDS[0]}–{SENS_SEEDS[-1]}, {DURATION_S:.0f} s) ===")

        for mode in sw["modes"]:
            for n_u in sw["densities"]:
                print(f"  [{mode.upper()} | {n_u} UEs] (* = Week 4 default)")
                if sid == "sweep3_wifi_cap":
                    hdr = (
                        f"  {'Cap':<12} | {'EE(Mb/J)':>12} | {'AvgMbps':>11} | {'P5Mbps':>11} | "
                        f"{'JFI':>9} | {'Out%':>11} | {'Flips/m':>12} | {'HO/s':>9} | "
                        f"{'WiFi%':>10} | {'CapEnfCnt':>12}"
                    )
                else:
                    hdr = (
                        f"  {'Value':<10} | {'EE(Mb/J)':>12} | {'AvgMbps':>11} | {'P5Mbps':>11} | "
                        f"{'JFI':>9} | {'Out%':>11} | {'Flips/m':>12} | {'HO/s':>9} | {'WiFi%':>10}"
                    )
                print(hdr)
                print("  " + "-" * (len(hdr) - 2))
                for val in sw["values"]:
                    v_f = float(val)
                    is_def = abs(v_f - default_v) < 1e-9
                    lbl = _fmt_param_val(pname, v_f, is_def)
                    st = summary_map[(sid, mode, n_u, v_f)]
                    if sid == "sweep3_wifi_cap":
                        print(
                            f"  {lbl:<12} | "
                            f"{st['ee_mb_per_j'][0]:5.2f}±{st['ee_mb_per_j'][1]:4.2f}   | "
                            f"{st['avg_mbps'][0]:5.1f}±{st['avg_mbps'][1]:4.1f}  | "
                            f"{st['p5_mbps'][0]:5.1f}±{st['p5_mbps'][1]:4.1f}  | "
                            f"{st['jfi'][0]:5.3f}±{st['jfi'][1]:3.3f} | "
                            f"{st['outage_pct'][0]:5.2f}±{st['outage_pct'][1]:4.2f} | "
                            f"{st['flips_per_min'][0]:6.1f}±{st['flips_per_min'][1]:5.1f} | "
                            f"{st['ho_per_s'][0]:4.2f}±{st['ho_per_s'][1]:4.2f} | "
                            f"{st['wifi_pct'][0]:4.1f}±{st['wifi_pct'][1]:4.1f}% | "
                            f"{st['wifi_cap_enforced_count'][0]:6.1f}±{st['wifi_cap_enforced_count'][1]:5.1f}"
                        )
                    else:
                        print(
                            f"  {lbl:<10} | "
                            f"{st['ee_mb_per_j'][0]:5.2f}±{st['ee_mb_per_j'][1]:4.2f}   | "
                            f"{st['avg_mbps'][0]:5.1f}±{st['avg_mbps'][1]:4.1f}  | "
                            f"{st['p5_mbps'][0]:5.1f}±{st['p5_mbps'][1]:4.1f}  | "
                            f"{st['jfi'][0]:5.3f}±{st['jfi'][1]:3.3f} | "
                            f"{st['outage_pct'][0]:5.2f}±{st['outage_pct'][1]:4.2f} | "
                            f"{st['flips_per_min'][0]:6.1f}±{st['flips_per_min'][1]:5.1f} | "
                            f"{st['ho_per_s'][0]:4.2f}±{st['ho_per_s'][1]:4.2f} | "
                            f"{st['wifi_pct'][0]:4.1f}±{st['wifi_pct'][1]:4.1f}%"
                        )

    # Verify Sweep 3 stress-test Wi-Fi cap enforcement invariant
    for n_u in (25, 30):
        for cap_val in (2, 3, 4):
            mean_enf = summary_map[("sweep3_wifi_cap", "daylight", n_u, float(cap_val))][
                "wifi_cap_enforced_count"
            ][0]
            assert mean_enf > 0.0, (
                f"Expected wifi_cap_enforced_count > 0 for {n_u} UEs at cap={cap_val}, got {mean_enf}"
            )
        mean_uncap = summary_map[("sweep3_wifi_cap", "daylight", n_u, 999.0)][
            "wifi_cap_enforced_count"
        ][0]
        assert mean_uncap == 0.0, (
            f"Expected wifi_cap_enforced_count == 0 when uncapped (999), got {mean_uncap}"
        )

    csv_path = str(ROOT_DIR / "outputs" / "week5_sensitivity.csv")
    png_path = str(ROOT_DIR / "outputs" / "week5_sensitivity.png")
    save_sensitivity_csv(records, summary_map, csv_path)
    save_sensitivity_plot(summary_map, png_path)

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted {len(jobs)} sensitivity sweep episodes in {elapsed:.1f} s.")


if __name__ == "__main__":
    main()
