"""
run_exp_serial_wake.py
Exploratory-only sensitivity script (separate branch `exp/serial-wake-blackout`).
Evaluates serial wake + handover blackout (blackout = T_wake + T_handover)
on DEV seeds 200-214 across all 27 unique Week 6 operating points for:
  - Always-On (+Prop. Assoc)
  - Blockage-Blind (full-cap, +Prop. Assoc)
  - Proposed-Hyst

Compares serial results directly against the existing parallel max(T_ho, T_wake)
dev outputs in `outputs/week6_dev/raw/`.
NEVER runs test seeds 300-314 and NEVER touches `outputs/week6_final/`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from pathlib import Path
import sys
import time

import numpy as np
import scipy.stats

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from run_experiments import (
    OperatingPoint,
    RAW_COLUMNS,
    SWEEP_NAMES,
    _make_controller,
    _read_raw_csv,
    build_sweep_matrix,
    generate_seeds,
    mean_std_ci95,
    run_week6_episode,
)
from analyze_week6_stats import (
    FROZEN_DEDUP_MAPPING,
    physical_key_from_row,
)

EXP_CONTROLLERS: list[str] = [
    "Always-On (+Prop. Assoc)",
    "Blockage-Blind (full-cap, +Prop. Assoc)",
    "Proposed-Hyst",
]


def build_27_unique_points() -> list[tuple[str, OperatingPoint]]:
    """Return the exact 27 canonical unique operating points in frozen order."""
    matrix = build_sweep_matrix()
    by_key: dict[tuple[object, ...], OperatingPoint] = {}
    for sweep in SWEEP_NAMES:
        for pt in matrix[sweep]:
            k = (
                pt.lighting_mode,
                pt.blockage_level,
                pt.orientation_mode,
                pt.mobility_mode,
                round(float(pt.speed_mps), 6),
                int(pt.n_ues),
            )
            if k not in by_key:
                by_key[k] = pt

    ordered: list[tuple[str, OperatingPoint]] = []
    for entry in FROZEN_DEDUP_MAPPING:
        k = (
            str(entry["key"][0]),
            str(entry["key"][1]),
            str(entry["key"][2]),
            str(entry["key"][3]),
            round(float(entry["key"][4]), 6),
            int(entry["key"][5]),
        )
        ordered.append((str(entry["point_id"]), by_key[k]))
    assert len(ordered) == 27
    return ordered


def _run_job(
    point_id: str,
    pt: OperatingPoint,
    seed: int,
    duration_s: float,
    qtable_path: str,
) -> tuple[str, int, list[dict[str, float | int | str]]]:
    rows: list[dict[str, float | int | str]] = []
    for ctrl_name in EXP_CONTROLLERS:
        ctrl = _make_controller(ctrl_name, n_lifi_aps=16, seed=seed, qtable_path=qtable_path)
        row = run_week6_episode(
            controller=ctrl,
            point=pt,
            duration_s=duration_s,
            seed=seed,
            serial_wake_stacking=True,
        )
        row["point_id"] = point_id
        rows.append(row)
    return point_id, seed, rows


def load_parallel_dev_lookup(dev_dir: Path) -> dict[tuple[str, str, int], dict[str, float | int | str]]:
    """Load parallel max(T_ho, T_wake) dev baseline rows keyed by (point_id, controller, seed)."""
    frozen_key_to_id: dict[tuple[object, ...], str] = {
        (
            str(e["key"][0]),
            str(e["key"][1]),
            str(e["key"][2]),
            str(e["key"][3]),
            round(float(e["key"][4]), 6),
            int(e["key"][5]),
        ): str(e["point_id"])
        for e in FROZEN_DEDUP_MAPPING
    }
    lookup: dict[tuple[str, str, int], dict[str, float | int | str]] = {}
    for sweep in SWEEP_NAMES:
        raw_path = dev_dir / "raw" / f"week6_{sweep}_raw.csv"
        for r in _read_raw_csv(raw_path):
            ctrl = str(r["controller"])
            if ctrl not in EXP_CONTROLLERS:
                continue
            pkey = physical_key_from_row(r)
            pid = frozen_key_to_id[pkey]
            key = (pid, ctrl, int(r["seed"]))
            if key not in lookup:
                lookup[key] = r
    return lookup


def paired_stats(vals_a: np.ndarray, vals_b: np.ndarray) -> dict[str, float]:
    diff = np.asarray(vals_a, dtype=float) - np.asarray(vals_b, dtype=float)
    mean, std, hw, lo, hi = mean_std_ci95(diff)
    n = diff.size
    if std == 0.0:
        p_two = 0.0 if abs(mean) > 0.0 else 1.0
    else:
        t_stat = mean / (std / np.sqrt(n))
        p_two = float(2.0 * scipy.stats.t.sf(abs(t_stat), df=n - 1))
    mean_a = float(np.mean(vals_a))
    mean_b = float(np.mean(vals_b))
    rel_pct = 100.0 * (mean_a - mean_b) / mean_b if abs(mean_b) > 1e-12 else 0.0
    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "diff_mean": mean,
        "diff_ci95_hw": hw,
        "diff_ci95_low": lo,
        "diff_ci95_high": hi,
        "rel_pct": rel_pct,
        "p_two_sided": p_two,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Exploratory serial wake+HO dev sweep (200-214)")
    parser.add_argument("--seeds", type=int, default=15)
    parser.add_argument("--seed-start", type=int, default=200)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", type=str, default="outputs/exp_serial_wake")
    parser.add_argument("--dev-dir", type=str, default="outputs/week6_dev")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()

    # Strictly enforce DEV partition only (200..289)
    seeds = generate_seeds(args.seeds, seed_start=args.seed_start, partition="dev")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = out_dir / "raw_serial_27pts.csv"
    qtable_path = str(ROOT_DIR / config.QL_QTABLE_PATH)

    points = build_27_unique_points()
    jobs = [(pid, pt, s) for pid, pt in points for s in seeds]
    cols = ["point_id"] + RAW_COLUMNS

    all_rows: list[dict[str, float | int | str]] = []
    if args.analyze_only:
        with raw_csv.open("r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                all_rows.append(row)
        print(f"[exp-serial-wake] Loaded {len(all_rows)} rows from {raw_csv}", flush=True)
    else:
        print(
            f"[exp-serial-wake] Running {len(points)} unique points x {len(seeds)} dev seeds "
            f"({seeds[0]}..{seeds[-1]}) x {len(EXP_CONTROLLERS)} controllers = "
            f"{len(jobs) * len(EXP_CONTROLLERS)} episodes (workers={args.workers})",
            flush=True,
        )

        t0 = time.perf_counter()
        with raw_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=cols)
            writer.writeheader()
            fh.flush()

            if args.workers <= 1:
                for idx, (pid, pt, s) in enumerate(jobs, 1):
                    _, _, rows = _run_job(pid, pt, s, args.duration, qtable_path)
                    for r in rows:
                        writer.writerow(r)
                        all_rows.append(r)
                    fh.flush()
                    if idx % 25 == 0 or idx == len(jobs):
                        el = time.perf_counter() - t0
                        eta = el * (len(jobs) - idx) / idx
                        print(f"  {idx}/{len(jobs)} jobs | {el:.1f}s elapsed | ETA {eta:.1f}s", flush=True)
            else:
                with ProcessPoolExecutor(max_workers=args.workers) as ex:
                    futs = {
                        ex.submit(_run_job, pid, pt, s, args.duration, qtable_path): (pid, s)
                        for pid, pt, s in jobs
                    }
                    done = 0
                    for fut in as_completed(futs):
                        _, _, rows = fut.result()
                        for r in rows:
                            writer.writerow(r)
                            all_rows.append(r)
                        fh.flush()
                        done += 1
                        if done % 25 == 0 or done == len(jobs):
                            el = time.perf_counter() - t0
                            eta = el * (len(jobs) - done) / done
                            print(f"  {done}/{len(jobs)} jobs | {el:.1f}s elapsed | ETA {eta:.1f}s", flush=True)

        elapsed = time.perf_counter() - t0
        print(f"[exp-serial-wake] Completed {len(all_rows)} episodes in {elapsed:.1f}s.", flush=True)

    # Integrity checks
    for r in all_rows:
        for k in ("ee_mbits_per_j", "outage_pct", "outage_wakeup_pct", "p5_throughput_mbps"):
            v = float(r[k])
            if not np.isfinite(v):
                raise AssertionError(f"Non-finite {k}={v} in {r['point_id']} {r['controller']} seed={r['seed']}")
        if r["controller"] == "Proposed-Hyst" and int(r["sub_timer_flips"]) != 0:
            raise AssertionError(f"sub_timer_flips != 0 for Proposed-Hyst: {r}")

    # Index serial rows and load parallel dev baseline
    ser_lookup: dict[tuple[str, str, int], dict[str, float | int | str]] = {
        (str(r["point_id"]), str(r["controller"]), int(r["seed"])): r for r in all_rows
    }
    par_lookup = load_parallel_dev_lookup(Path(args.dev_dir))

    # Bit-exact CRN sanity check on Always-On (+Prop. Assoc)
    max_ao_ee_diff = 0.0
    max_ao_out_diff = 0.0
    for pid, _ in points:
        for s in seeds:
            sr = ser_lookup[(pid, "Always-On (+Prop. Assoc)", s)]
            pr = par_lookup[(pid, "Always-On (+Prop. Assoc)", s)]
            max_ao_ee_diff = max(max_ao_ee_diff, abs(float(sr["ee_mbits_per_j"]) - float(pr["ee_mbits_per_j"])))
            max_ao_out_diff = max(max_ao_out_diff, abs(float(sr["outage_pct"]) - float(pr["outage_pct"])))
    print(
        f"[CRN sanity] Always-On (+PA) max |serial - parallel| across 405 episodes: "
        f"EE={max_ao_ee_diff:.3e}, Outage={max_ao_out_diff:.3e}",
        flush=True,
    )
    if max_ao_ee_diff > 1e-7 or max_ao_out_diff > 1e-7:
        raise AssertionError("Always-On (+PA) did not match parallel dev baseline within CSV 8-decimal precision!")

    # Write paired comparison table (all 27 unique points, both serial and parallel side-by-side)
    comp_rows: list[dict[str, object]] = []
    for pid, _ in points:
        def vec(lookup, ctrl: str, metric: str) -> np.ndarray:
            return np.array([float(lookup[(pid, ctrl, s)][metric]) for s in seeds], dtype=float)

        h_ee_s = vec(ser_lookup, "Proposed-Hyst", "ee_mbits_per_j")
        h_out_s = vec(ser_lookup, "Proposed-Hyst", "outage_pct")
        h_wk_s = vec(ser_lookup, "Proposed-Hyst", "outage_wakeup_pct")
        b_ee_s = vec(ser_lookup, "Blockage-Blind (full-cap, +Prop. Assoc)", "ee_mbits_per_j")
        b_out_s = vec(ser_lookup, "Blockage-Blind (full-cap, +Prop. Assoc)", "outage_pct")
        b_wk_s = vec(ser_lookup, "Blockage-Blind (full-cap, +Prop. Assoc)", "outage_wakeup_pct")
        a_ee_s = vec(ser_lookup, "Always-On (+Prop. Assoc)", "ee_mbits_per_j")
        a_out_s = vec(ser_lookup, "Always-On (+Prop. Assoc)", "outage_pct")

        h_ee_p = vec(par_lookup, "Proposed-Hyst", "ee_mbits_per_j")
        h_out_p = vec(par_lookup, "Proposed-Hyst", "outage_pct")
        b_ee_p = vec(par_lookup, "Blockage-Blind (full-cap, +Prop. Assoc)", "ee_mbits_per_j")
        b_out_p = vec(par_lookup, "Blockage-Blind (full-cap, +Prop. Assoc)", "outage_pct")
        a_ee_p = vec(par_lookup, "Always-On (+Prop. Assoc)", "ee_mbits_per_j")
        a_out_p = vec(par_lookup, "Always-On (+Prop. Assoc)", "outage_pct")

        st_hb_ee_s = paired_stats(h_ee_s, b_ee_s)
        st_hb_out_s = paired_stats(h_out_s, b_out_s)
        st_hb_ee_p = paired_stats(h_ee_p, b_ee_p)
        st_hb_out_p = paired_stats(h_out_p, b_out_p)

        st_ha_ee_s = paired_stats(h_ee_s, a_ee_s)
        st_ha_out_s = paired_stats(h_out_s, a_out_s)
        st_ha_ee_p = paired_stats(h_ee_p, a_ee_p)
        st_ha_out_p = paired_stats(h_out_p, a_out_p)

        comp_rows.append(
            {
                "point_id": pid,
                "hyst_ee_ser": st_hb_ee_s["mean_a"],
                "bbpa_ee_ser": st_hb_ee_s["mean_b"],
                "aopa_ee_ser": st_ha_ee_s["mean_b"],
                "hyst_ee_shift_vs_par": float(np.mean(h_ee_s - h_ee_p)),
                "bbpa_ee_shift_vs_par": float(np.mean(b_ee_s - b_ee_p)),
                "hyst_vs_bbpa_ee_diff_ser": st_hb_ee_s["diff_mean"],
                "hyst_vs_bbpa_ee_ci95_hw_ser": st_hb_ee_s["diff_ci95_hw"],
                "hyst_vs_bbpa_ee_rel_pct_ser": st_hb_ee_s["rel_pct"],
                "hyst_vs_bbpa_ee_rel_pct_par": st_hb_ee_p["rel_pct"],
                "hyst_vs_bbpa_ee_p2_ser": st_hb_ee_s["p_two_sided"],
                "hyst_vs_aopa_ee_diff_ser": st_ha_ee_s["diff_mean"],
                "hyst_vs_aopa_ee_ci95_hw_ser": st_ha_ee_s["diff_ci95_hw"],
                "hyst_vs_aopa_ee_rel_pct_ser": st_ha_ee_s["rel_pct"],
                "hyst_vs_aopa_ee_rel_pct_par": st_ha_ee_p["rel_pct"],
                "hyst_out_ser": st_hb_out_s["mean_a"],
                "bbpa_out_ser": st_hb_out_s["mean_b"],
                "aopa_out_ser": st_ha_out_s["mean_b"],
                "hyst_wk_ser": float(np.mean(h_wk_s)),
                "bbpa_wk_ser": float(np.mean(b_wk_s)),
                "hyst_out_shift_vs_par": float(np.mean(h_out_s - h_out_p)),
                "bbpa_out_shift_vs_par": float(np.mean(b_out_s - b_out_p)),
                "hyst_vs_bbpa_out_diff_ser": st_hb_out_s["diff_mean"],
                "hyst_vs_bbpa_out_ci95_hw_ser": st_hb_out_s["diff_ci95_hw"],
                "hyst_vs_bbpa_out_diff_par": st_hb_out_p["diff_mean"],
                "hyst_vs_bbpa_out_p2_ser": st_hb_out_s["p_two_sided"],
                "hyst_vs_aopa_out_diff_ser": st_ha_out_s["diff_mean"],
                "hyst_vs_aopa_out_ci95_hw_ser": st_ha_out_s["diff_ci95_hw"],
                "hyst_vs_aopa_out_diff_par": st_ha_out_p["diff_mean"],
                "hyst_vs_aopa_out_ci95_high_ser": st_ha_out_s["diff_ci95_high"],
            }
        )

    comp_csv = out_dir / "paired_comparisons_serial.csv"
    with comp_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(comp_rows[0].keys()))
        w.writeheader()
        w.writerows(comp_rows)

    print(f"[exp-serial-wake] Wrote {comp_csv}", flush=True)


if __name__ == "__main__":
    main()
