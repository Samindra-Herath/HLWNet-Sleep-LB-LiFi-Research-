"""
run_week6_diagnostics.py
Phase 2 (dev seeds 200-214) & Phase 4 (locked test seeds 300-314) diagnostics:
  - Diagnostic A (Table A): Stationary (0.0 m/s) handover & 6-cause outage test
    testing whether 3D tilt jitter and Markov blockage drive handovers when UEs
    are stationary, comparing Always-On vs. Always-On (+Prop. Assoc) across 4
    impairment conditions plus the mobile nominal reference.
  - Diagnostic B: Dwell-guard switching-cost sensitivity across transition-energy
    scales {1x, 5x, 15x, 25x, 50x} on Daylight & Nighttime for 6 controllers:
    Blockage-Blind (full-cap), Greedy-EE, Greedy-EE (+Prop. Assoc + Guards),
    Proposed-Hyst, Proposed-QL (Guard=ON), and Proposed-QL (No Guard).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import sys
import time
from typing import Sequence

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from algorithms import (
    AlwaysOnBaseline,
    BaseSleepLBController,
    BlockageBlindTrafficBaseline,
    GreedyEEBaseline,
    HysteresisSleepLBController,
    TabularQLearningSleepLBController,
)
from run_experiments import (
    OUTAGE_CAUSE_COLS,
    OperatingPoint,
    check_source_tree_and_freeze_tag,
    generate_seeds,
    infer_partition,
    mean_std_ci95,
    run_week6_episode,
)

# =============================================================================
# DIAGNOSTIC A: STATIONARY (0.0 m/s) HANDOVER & OUTAGE CAUSE BREAKDOWN
# =============================================================================

DIAG_A_CONTROLLERS: list[str] = [
    "Always-On",
    "Always-On (+Prop. Assoc)",
]

DIAG_A_METRICS: list[str] = [
    "ee_mbits_per_j",
    "avg_throughput_mbps",
    "p5_throughput_mbps",
    "outage_pct",
    *OUTAGE_CAUSE_COLS,
    "ho_per_s",
    "hho_per_s",
    "vho_per_s",
    "wifi_offload_pct",
]

DIAG_A_RAW_COLS: list[str] = [
    "condition",
    "mobility_mode",
    "speed_mps",
    "enable_tilt",
    "enable_blockage",
    "controller",
    "seed",
    "duration_s",
    *DIAG_A_METRICS,
]


def build_diag_a_points() -> list[OperatingPoint]:
    """4 stationary (0.0 m/s) impairment conditions + mobile nominal reference."""
    return [
        OperatingPoint(
            sweep="diag_stationary",
            setting_label="stat_flat_no_blk",
            lighting_mode="daylight",
            blockage_level="none",
            orientation_mode="fixed_upward",
            mobility_mode="constant",
            speed_mps=0.0,
            n_ues=10,
            lambda_scale=0.0,
            dur_scale=1.0,
            enable_tilt=False,
            v_min=0.0,
            v_max=0.0,
        ),
        OperatingPoint(
            sweep="diag_stationary",
            setting_label="stat_tilt_only",
            lighting_mode="daylight",
            blockage_level="none",
            orientation_mode="soltani_tilt",
            mobility_mode="constant",
            speed_mps=0.0,
            n_ues=10,
            lambda_scale=0.0,
            dur_scale=1.0,
            enable_tilt=True,
            v_min=0.0,
            v_max=0.0,
        ),
        OperatingPoint(
            sweep="diag_stationary",
            setting_label="stat_blk_only",
            lighting_mode="daylight",
            blockage_level="nominal",
            orientation_mode="fixed_upward",
            mobility_mode="constant",
            speed_mps=0.0,
            n_ues=10,
            lambda_scale=1.0,
            dur_scale=1.0,
            enable_tilt=False,
            v_min=0.0,
            v_max=0.0,
        ),
        OperatingPoint(
            sweep="diag_stationary",
            setting_label="stat_tilt_and_blk",
            lighting_mode="daylight",
            blockage_level="nominal",
            orientation_mode="soltani_tilt",
            mobility_mode="constant",
            speed_mps=0.0,
            n_ues=10,
            lambda_scale=1.0,
            dur_scale=1.0,
            enable_tilt=True,
            v_min=0.0,
            v_max=0.0,
        ),
        OperatingPoint(
            sweep="diag_stationary",
            setting_label="mobile_nominal_ref",
            lighting_mode="daylight",
            blockage_level="nominal",
            orientation_mode="soltani_tilt",
            mobility_mode="varying_pause",
            speed_mps=1.5,
            n_ues=10,
            lambda_scale=1.0,
            dur_scale=1.0,
            enable_tilt=True,
            v_min=0.5,
            v_max=2.5,
        ),
    ]


def _make_diag_controller(
    name: str,
    seed: int,
    qtable_path: str,
) -> BaseSleepLBController:
    if name == "Always-On":
        return AlwaysOnBaseline(n_lifi_aps=16)
    if name == "Always-On (+Prop. Assoc)":
        return AlwaysOnBaseline(
            n_lifi_aps=16, use_proposed_assoc=True, name="Always-On (+Prop. Assoc)"
        )
    if name == "Blockage-Blind (full-cap)":
        return BlockageBlindTrafficBaseline(
            n_lifi_aps=16,
            use_reduced_cap=False,
            use_proposed_assoc=False,
            name="Blockage-Blind (full-cap)",
        )
    if name == "Blockage-Blind (full-cap, +Prop. Assoc)":
        return BlockageBlindTrafficBaseline(
            n_lifi_aps=16,
            use_reduced_cap=False,
            use_proposed_assoc=True,
            name="Blockage-Blind (full-cap, +Prop. Assoc)",
        )
    if name == "Greedy-EE":
        return GreedyEEBaseline(
            n_lifi_aps=16, use_proposed_assoc_and_guards=False, name="Greedy-EE"
        )
    if name == "Greedy-EE (+Prop. Assoc + Guards)":
        return GreedyEEBaseline(
            n_lifi_aps=16,
            use_proposed_assoc_and_guards=True,
            name="Greedy-EE (+Prop. Assoc + Guards)",
        )
    if name == "Proposed-Hyst":
        return HysteresisSleepLBController(n_lifi_aps=16)
    if name == "Proposed-QL (Guard=ON)":
        return TabularQLearningSleepLBController(
            n_lifi_aps=16,
            training=False,
            epsilon=0.0,
            qtable_path=qtable_path,
            use_dwell_guard=True,
            seed=seed + 3000,
        )
    if name == "Proposed-QL (No Guard)":
        ctrl = TabularQLearningSleepLBController(
            n_lifi_aps=16,
            training=False,
            epsilon=0.0,
            qtable_path=qtable_path,
            use_dwell_guard=False,
            seed=seed + 3000,
        )
        ctrl.name = "Proposed-QL (No Guard)"
        return ctrl
    raise ValueError(f"Unknown diagnostic controller: {name}")


def _diag_a_worker(
    args: tuple[OperatingPoint, int, float, str],
) -> list[dict[str, object]]:
    pt, seed, duration_s, qtable_path = args
    rows: list[dict[str, object]] = []
    for cname in DIAG_A_CONTROLLERS:
        ctrl = _make_diag_controller(cname, seed=seed, qtable_path=qtable_path)
        ep = run_week6_episode(
            controller=ctrl, point=pt, duration_s=duration_s, seed=seed
        )
        rec: dict[str, object] = {
            "condition": pt.setting_label,
            "mobility_mode": pt.mobility_mode,
            "speed_mps": float(pt.speed_mps),
            "enable_tilt": int(pt.enable_tilt),
            "enable_blockage": int(pt.lambda_scale > 0.0),
            "controller": cname,
            "seed": int(seed),
            "duration_s": float(ep["duration_s"]),
        }
        for m in DIAG_A_METRICS:
            rec[m] = float(ep[m])
        rows.append(rec)
    return rows


# =============================================================================
# DIAGNOSTIC B: SWITCHING-COST SENSITIVITY (1x, 5x, 15x, 25x, 50x)
# =============================================================================

DIAG_B_SCALES: list[float] = [1.0, 5.0, 15.0, 25.0, 50.0, 100.0]

DIAG_B_LIGHTING: list[str] = ["daylight", "nighttime"]

DIAG_B_CONTROLLERS: list[str] = [
    "Blockage-Blind (full-cap)",
    "Blockage-Blind (full-cap, +Prop. Assoc)",
    "Greedy-EE",
    "Greedy-EE (+Prop. Assoc + Guards)",
    "Proposed-Hyst",
    "Proposed-QL (Guard=ON)",
    "Proposed-QL (No Guard)",
]

DIAG_B_METRICS: list[str] = [
    "ee_mbits_per_j",
    "avg_throughput_mbps",
    "p5_throughput_mbps",
    "outage_pct",
    "flips_per_min",
    "sub_timer_flips",
    "ho_per_s",
    "p_total_avg_w",
    "p_trans_avg_w",
]

DIAG_B_RAW_COLS: list[str] = [
    "lighting_mode",
    "trans_energy_scale",
    "controller",
    "seed",
    "duration_s",
    *DIAG_B_METRICS,
]


def _diag_b_worker(
    args: tuple[str, float, int, float, str, list[str]],
) -> list[dict[str, object]]:
    lighting_mode, scale, seed, duration_s, qtable_path, controllers_to_run = args
    pt = OperatingPoint(
        sweep="diag_switching_cost",
        setting_label=f"{lighting_mode}_{scale:g}x",
        lighting_mode=lighting_mode,
        blockage_level="nominal",
        orientation_mode="soltani_tilt",
        mobility_mode="varying_pause",
        speed_mps=1.5,
        n_ues=10,
    )
    q_ref = np.load(qtable_path).copy()
    rows: list[dict[str, object]] = []
    for cname in controllers_to_run:
        ctrl = _make_diag_controller(cname, seed=seed, qtable_path=qtable_path)
        ep = run_week6_episode(
            controller=ctrl,
            point=pt,
            duration_s=duration_s,
            seed=seed,
            trans_energy_scale=scale,
        )
        if isinstance(ctrl, TabularQLearningSleepLBController):
            assert np.array_equal(q_ref, ctrl.q_table), "Q-table mutated in Diag B!"
            if cname == "Proposed-QL (Guard=ON)":
                assert int(ep["sub_timer_flips"]) == 0
        if cname in ("Proposed-Hyst", "Greedy-EE (+Prop. Assoc + Guards)"):
            assert int(ep["sub_timer_flips"]) == 0

        rec: dict[str, object] = {
            "lighting_mode": lighting_mode,
            "trans_energy_scale": float(scale),
            "controller": cname,
            "seed": int(seed),
            "duration_s": float(ep["duration_s"]),
        }
        for m in DIAG_B_METRICS:
            rec[m] = float(ep[m])
        rows.append(rec)
    return rows


# =============================================================================
# CSV AGGREGATION & RUNNER
# =============================================================================

def _aggregate_rows(
    rows: list[dict[str, object]],
    group_cols: list[str],
    metric_cols: list[str],
    order_key_fn,
) -> list[dict[str, object]]:
    groups: dict[tuple, list[dict[str, object]]] = {}
    for r in rows:
        k = tuple(r[c] for c in group_cols)
        groups.setdefault(k, []).append(r)

    summary_rows: list[dict[str, object]] = []
    for k in sorted(groups.keys(), key=order_key_fn):
        grp = groups[k]
        out: dict[str, object] = {c: v for c, v in zip(group_cols, k)}
        out["n_seeds"] = len(grp)
        for m in metric_cols:
            vals = np.array([float(r[m]) for r in grp], dtype=float)
            mean, std, hw, lo, hi = mean_std_ci95(vals)
            out[f"{m}_mean"] = mean
            out[f"{m}_std"] = std
            out[f"{m}_ci95_hw"] = hw
            out[f"{m}_ci95_low"] = lo
            out[f"{m}_ci95_high"] = hi
        summary_rows.append(out)
    return summary_rows


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            fmt = {}
            for col in fieldnames:
                v = r[col]
                if isinstance(v, float):
                    fmt[col] = f"{v:.6f}"
                else:
                    fmt[col] = v
            w.writerow(fmt)


def run_diagnostic_a(
    seeds: list[int],
    duration_s: float,
    workers: int,
    out_dir: Path,
    qtable_path: Path,
) -> list[dict[str, object]]:
    t0 = time.perf_counter()
    pts = build_diag_a_points()
    jobs = [(pt, s, duration_s, str(qtable_path)) for pt in pts for s in seeds]
    raw_rows: list[dict[str, object]] = []

    if workers <= 1:
        for idx, job in enumerate(jobs, start=1):
            raw_rows.extend(_diag_a_worker(job))
            if idx % 10 == 0 or idx == len(jobs):
                print(f"[diag_stationary] {idx}/{len(jobs)} jobs | {time.perf_counter() - t0:.1f}s")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_diag_a_worker, job) for job in jobs]
            done = 0
            for fut in as_completed(futs):
                raw_rows.extend(fut.result())
                done += 1
                if done % 15 == 0 or done == len(jobs):
                    print(f"[diag_stationary] {done}/{len(jobs)} jobs | {time.perf_counter() - t0:.1f}s")

    cond_order = {pt.setting_label: i for i, pt in enumerate(pts)}
    ctrl_order = {c: i for i, c in enumerate(DIAG_A_CONTROLLERS)}
    group_cols = ["condition", "mobility_mode", "speed_mps", "enable_tilt", "enable_blockage", "controller"]
    summary_rows = _aggregate_rows(
        raw_rows,
        group_cols=group_cols,
        metric_cols=DIAG_A_METRICS,
        order_key_fn=lambda k: (cond_order.get(str(k[0]), 99), ctrl_order.get(str(k[5]), 99)),
    )
    sum_cols = group_cols + ["n_seeds"] + [
        f"{m}_{s}" for m in DIAG_A_METRICS for s in ("mean", "std", "ci95_hw", "ci95_low", "ci95_high")
    ]
    _write_csv(out_dir / "diag_stationary_ho_raw.csv", DIAG_A_RAW_COLS, raw_rows)
    _write_csv(out_dir / "diag_stationary_ho.csv", sum_cols, summary_rows)
    return summary_rows


def _read_diag_b_raw(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        return []
    rows: list[dict[str, object]] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            parsed: dict[str, object] = {
                "lighting_mode": str(rec["lighting_mode"]),
                "trans_energy_scale": float(rec["trans_energy_scale"]),
                "controller": str(rec["controller"]),
                "seed": int(round(float(rec["seed"]))),
                "duration_s": float(rec["duration_s"]),
            }
            for m in DIAG_B_METRICS:
                parsed[m] = float(rec[m])
            rows.append(parsed)
    return rows


def run_diagnostic_b(
    seeds: list[int],
    duration_s: float,
    workers: int,
    out_dir: Path,
    qtable_path: Path,
    resume: bool = False,
) -> list[dict[str, object]]:
    t0 = time.perf_counter()
    raw_path = out_dir / "diag_switching_cost_raw.csv"
    raw_rows: list[dict[str, object]] = []
    completed: set[tuple[str, float, str, int]] = set()
    if resume and raw_path.is_file():
        raw_rows = _read_diag_b_raw(raw_path)
        for r in raw_rows:
            completed.add(
                (
                    str(r["lighting_mode"]),
                    round(float(r["trans_energy_scale"]), 6),
                    str(r["controller"]),
                    int(r["seed"]),
                )
            )

    jobs: list[tuple[str, float, int, float, str, list[str]]] = []
    for lm in DIAG_B_LIGHTING:
        for sc in DIAG_B_SCALES:
            for s in seeds:
                missing = [
                    c
                    for c in DIAG_B_CONTROLLERS
                    if (lm, round(float(sc), 6), c, int(s)) not in completed
                ]
                if missing:
                    jobs.append((lm, sc, s, duration_s, str(qtable_path), missing))

    if not jobs:
        print("[diag_switching_cost] resumed: 0 new jobs")
    elif workers <= 1:
        for idx, job in enumerate(jobs, start=1):
            raw_rows.extend(_diag_b_worker(job))
            if idx % 10 == 0 or idx == len(jobs):
                print(f"[diag_switching_cost] {idx}/{len(jobs)} jobs | {time.perf_counter() - t0:.1f}s")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_diag_b_worker, job) for job in jobs]
            done = 0
            for fut in as_completed(futs):
                raw_rows.extend(fut.result())
                done += 1
                if done % 15 == 0 or done == len(jobs):
                    elapsed = time.perf_counter() - t0
                    eta = (elapsed / done) * (len(jobs) - done)
                    print(
                        f"[diag_switching_cost] {done}/{len(jobs)} jobs | "
                        f"{elapsed:.1f}s elapsed | ETA {eta:.1f}s"
                    )

    lm_order = {lm: i for i, lm in enumerate(DIAG_B_LIGHTING)}
    ctrl_order = {c: i for i, c in enumerate(DIAG_B_CONTROLLERS)}
    group_cols = ["lighting_mode", "trans_energy_scale", "controller"]
    summary_rows = _aggregate_rows(
        raw_rows,
        group_cols=group_cols,
        metric_cols=DIAG_B_METRICS,
        order_key_fn=lambda k: (
            lm_order.get(str(k[0]), 99),
            float(k[1]),
            ctrl_order.get(str(k[2]), 99),
        ),
    )
    sum_cols = group_cols + ["n_seeds"] + [
        f"{m}_{s}" for m in DIAG_B_METRICS for s in ("mean", "std", "ci95_hw", "ci95_low", "ci95_high")
    ]
    _write_csv(raw_path, DIAG_B_RAW_COLS, raw_rows)
    _write_csv(out_dir / "diag_switching_cost.csv", sum_cols, summary_rows)
    return summary_rows


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_workers = min(4, max(1, (os.cpu_count() or 2) - 1))
    parser = argparse.ArgumentParser(
        description="Week 6 Hardening Diagnostics (Stationary HO + Switching-Cost Sensitivity)."
    )
    parser.add_argument(
        "--diag",
        choices=["stationary", "switching_cost", "all"],
        default="all",
        help="Diagnostic subset to run (default: all).",
    )
    parser.add_argument("--seeds", type=int, default=15)
    parser.add_argument("--seed-start", type=int, default=200)
    parser.add_argument("--partition", choices=["dev", "smoke", "test"], default=None)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--workers", type=int, default=default_workers)
    parser.add_argument("--out-dir", type=str, default="outputs/week6_dev/diagnostics")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume Diagnostic B by running only missing (mode, scale, controller, seed) rows.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    partition = args.partition or infer_partition(args.seed_start)
    seeds = generate_seeds(
        n_seeds=args.seeds, seed_start=args.seed_start, partition=partition
    )
    require_freeze = (partition == "test") or any(s >= 300 for s in seeds)
    git_info = check_source_tree_and_freeze_tag(require_freeze=require_freeze)

    qtable_path = ROOT_DIR / config.QL_QTABLE_PATH
    if not qtable_path.is_file():
        raise FileNotFoundError(f"Missing frozen Q-table: {qtable_path}")

    manifest: dict[str, object] = {
        "git_commit": git_info["git_commit"],
        "git_tag": git_info["git_tag"],
        "source_tree_clean": git_info["source_tree_clean"],
        "locked_files_clean": git_info["locked_files_clean"],
        "partition": partition,
        "seeds": seeds,
        "duration_s": float(args.duration),
    }

    if args.diag in ("stationary", "all"):
        res_a = run_diagnostic_a(
            seeds=seeds,
            duration_s=args.duration,
            workers=args.workers,
            out_dir=out_dir,
            qtable_path=qtable_path,
        )
        manifest["diag_stationary_rows"] = len(res_a)
        print("\n=== DIAGNOSTIC A: STATIONARY (0.0 m/s) HANDOVER & 6-CAUSE OUTAGE ===")
        print(
            f"{'Condition':<20} | {'Controller':<25} | {'HO/s':>5} | {'Out%':>5} | "
            f"{'HHO%':>5} | {'VHO%':>5} | {'Wake%':>5} | {'Link%':>5} | {'WiFiC%':>6} | {'LiFiC%':>6}"
        )
        print("-" * 105)
        for r in res_a:
            print(
                f"{str(r['condition']):<20} | {str(r['controller']):<25} | "
                f"{float(r['ho_per_s_mean']):>5.2f} | {float(r['outage_pct_mean']):>5.2f} | "
                f"{float(r['outage_hho_pct_mean']):>5.2f} | {float(r['outage_vho_pct_mean']):>5.2f} | "
                f"{float(r['outage_wakeup_pct_mean']):>5.2f} | {float(r['outage_lifi_link_loss_pct_mean']):>5.2f} | "
                f"{float(r['outage_wifi_cap_pct_mean']):>6.2f} | {float(r['outage_lifi_cap_pct_mean']):>6.2f}"
            )

    if args.diag in ("switching_cost", "all"):
        res_b = run_diagnostic_b(
            seeds=seeds,
            duration_s=args.duration,
            workers=args.workers,
            out_dir=out_dir,
            qtable_path=qtable_path,
            resume=args.resume,
        )
        manifest["diag_switching_cost_rows"] = len(res_b)
        print("\n=== DIAGNOSTIC B: SWITCHING-COST SENSITIVITY (EE & FLIPS/MIN) ===")
        print(
            f"{'Mode':<10} | {'Scale':>5} | {'Controller':<33} | {'EE (Mb/J)':>9} | {'Flips/m':>7} | {'P_trans(W)':>10} | {'Out%':>6}"
        )
        print("-" * 96)
        for r in res_b:
            print(
                f"{str(r['lighting_mode']):<10} | {float(r['trans_energy_scale']):>4.0f}x | "
                f"{str(r['controller']):<33} | {float(r['ee_mbits_per_j_mean']):>9.3f} | "
                f"{float(r['flips_per_min_mean']):>7.1f} | {float(r['p_trans_avg_w_mean']):>10.2f} | "
                f"{float(r['outage_pct_mean']):>6.2f}"
            )

    (out_dir / "diagnostics_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
