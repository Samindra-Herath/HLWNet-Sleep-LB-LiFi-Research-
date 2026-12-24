"""
analyze_week6_stats.py
Frozen statistical analysis pipeline for Week 6 Pre-Freeze -> v0.6.1-code-frozen.
Executed on dev seeds 200-214 during pre-freeze verification, and untouched on
locked test seeds 300-314 after freeze.

Outputs under {in_dir}/stats/ (and {in_dir}/diagnostics/diag_breakeven.csv):
  - comparator_selection.csv     : Scale-invariant mean relative EE gain of Primary
                                   over all 5 comparator candidates (27 unique pts).
  - primary_holm_M216.csv        : Combined M = 8 x 27 = 216 primary Holm-Bonferroni
                                   family (P1-P8, one-sided paired Student-t, alpha=0.05,
                                   with paired Wilcoxon sensitivity check).
  - coprimary_ci.csv             : Two-sided paired 95% CIs (outside Holm) at all 27
                                   points for EE, Outage, and P5 Throughput of Primary
                                   vs. BB (full-cap, +Prop. Assoc) and BB (full-cap).
  - secondary_tost.csv           : Secondary (outside Holm) paired TOST (+/-3.0% EE)
                                   for Proposed-QL (Guard=ON) vs. Primary across 27 pts.
  - diag_breakeven.csv           : Switching-cost break-even k* (analytical for scale-
                                   invariant controllers; empirical linear interpolation
                                   for scale-reactive controllers) with bracketed_by_grid.
  - mechanism_attribution.csv    : Paired 95% CIs across 27 unique points isolating
                                   association, pure AP-sleep, sleep-guard, half-cap,
                                   and guarded-Greedy contrasts.
  - verified_claims_sheet.md     : Auto-generated audit-ready claims sheet with every
                                   failing point listed by name.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
import scipy.stats

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from run_experiments import SWEEP_NAMES, _read_raw_csv, mean_std_ci95

PRIMARY_CONTROLLER: str = "Proposed-Hyst"

COMPARATOR_CANDIDATES: list[str] = [
    "Always-On (+Prop. Assoc)",
    "Blockage-Blind (full-cap)",
    "Blockage-Blind (full-cap, +Prop. Assoc)",
    "Greedy-EE",
    "Greedy-EE (+Prop. Assoc + Guards)",
]

# Frozen canonical 27-point deduplication mapping:
# Maps canonical physical 6-tuple -> canonical point_id (and lists duplicate sweep slots).
# Every repeated physical setting across sweeps must match bit-exact on CRN metrics.
FROZEN_DEDUP_MAPPING: list[dict[str, object]] = [
    {"point_id": "lighting/daylight", "key": ["daylight", "nominal", "soltani_tilt", "varying_pause", 1.5, 10], "aliases": ["blockage/nominal", "mobility_mode/varying_pause", "density/day_10ue"]},
    {"point_id": "lighting/partial_dimming", "key": ["partial_dimming", "nominal", "soltani_tilt", "varying_pause", 1.5, 10], "aliases": []},
    {"point_id": "lighting/nighttime", "key": ["nighttime", "nominal", "soltani_tilt", "varying_pause", 1.5, 10], "aliases": ["density/night_10ue"]},
    {"point_id": "blockage/none", "key": ["daylight", "none", "soltani_tilt", "varying_pause", 1.5, 10], "aliases": []},
    {"point_id": "blockage/mild", "key": ["daylight", "mild", "soltani_tilt", "varying_pause", 1.5, 10], "aliases": []},
    {"point_id": "blockage/heavy", "key": ["daylight", "heavy", "soltani_tilt", "varying_pause", 1.5, 10], "aliases": []},
    {"point_id": "blockage/severe", "key": ["daylight", "severe", "soltani_tilt", "varying_pause", 1.5, 10], "aliases": []},
    {"point_id": "mobility_orient/fixed_0.1mps", "key": ["daylight", "nominal", "fixed_upward", "constant", 0.1, 10], "aliases": []},
    {"point_id": "mobility_orient/fixed_1.0mps", "key": ["daylight", "nominal", "fixed_upward", "constant", 1.0, 10], "aliases": []},
    {"point_id": "mobility_orient/fixed_2.5mps", "key": ["daylight", "nominal", "fixed_upward", "constant", 2.5, 10], "aliases": []},
    {"point_id": "mobility_orient/fixed_5.0mps", "key": ["daylight", "nominal", "fixed_upward", "constant", 5.0, 10], "aliases": []},
    {"point_id": "mobility_orient/tilt_0.1mps", "key": ["daylight", "nominal", "soltani_tilt", "constant", 0.1, 10], "aliases": []},
    {"point_id": "mobility_orient/tilt_1.0mps", "key": ["daylight", "nominal", "soltani_tilt", "constant", 1.0, 10], "aliases": []},
    {"point_id": "mobility_orient/tilt_2.5mps", "key": ["daylight", "nominal", "soltani_tilt", "constant", 2.5, 10], "aliases": []},
    {"point_id": "mobility_orient/tilt_5.0mps", "key": ["daylight", "nominal", "soltani_tilt", "constant", 5.0, 10], "aliases": []},
    {"point_id": "mobility_mode/constant", "key": ["daylight", "nominal", "soltani_tilt", "constant", 1.5, 10], "aliases": []},
    {"point_id": "mobility_mode/varying", "key": ["daylight", "nominal", "soltani_tilt", "varying", 1.5, 10], "aliases": []},
    {"point_id": "density/day_5ue", "key": ["daylight", "nominal", "soltani_tilt", "varying_pause", 1.5, 5], "aliases": []},
    {"point_id": "density/day_15ue", "key": ["daylight", "nominal", "soltani_tilt", "varying_pause", 1.5, 15], "aliases": []},
    {"point_id": "density/day_20ue", "key": ["daylight", "nominal", "soltani_tilt", "varying_pause", 1.5, 20], "aliases": []},
    {"point_id": "density/day_25ue", "key": ["daylight", "nominal", "soltani_tilt", "varying_pause", 1.5, 25], "aliases": []},
    {"point_id": "density/day_30ue", "key": ["daylight", "nominal", "soltani_tilt", "varying_pause", 1.5, 30], "aliases": []},
    {"point_id": "density/night_5ue", "key": ["nighttime", "nominal", "soltani_tilt", "varying_pause", 1.5, 5], "aliases": []},
    {"point_id": "density/night_15ue", "key": ["nighttime", "nominal", "soltani_tilt", "varying_pause", 1.5, 15], "aliases": []},
    {"point_id": "density/night_20ue", "key": ["nighttime", "nominal", "soltani_tilt", "varying_pause", 1.5, 20], "aliases": []},
    {"point_id": "density/night_25ue", "key": ["nighttime", "nominal", "soltani_tilt", "varying_pause", 1.5, 25], "aliases": []},
    {"point_id": "density/night_30ue", "key": ["nighttime", "nominal", "soltani_tilt", "varying_pause", 1.5, 30], "aliases": []},
]

# Pre-registered Primary Holm-Bonferroni Hypothesis Family (M = 8 x 27 = 216)
PRIMARY_HYPOTHESES: list[dict[str, object]] = [
    {
        "id": "P1",
        "name": "Pure AP-sleep EE superiority",
        "ctrl_a": PRIMARY_CONTROLLER,
        "ctrl_b": "Always-On (+Prop. Assoc)",
        "metric": "ee_mbits_per_j",
        "test_type": "superiority_greater",
        "margin": 0.0,
        "min_pass_count": 27,
    },
    {
        "id": "P2",
        "name": "Pure AP-sleep outage non-inferiority",
        "ctrl_a": PRIMARY_CONTROLLER,
        "ctrl_b": "Always-On (+Prop. Assoc)",
        "metric": "outage_pct",
        "test_type": "non_inferiority_upper",
        "margin": 2.0,
        "min_pass_count": 25,
    },
    {
        "id": "P3",
        "name": "Sleep-guard flip suppression vs. same-assoc unguarded sleeper",
        "ctrl_a": PRIMARY_CONTROLLER,
        "ctrl_b": "Blockage-Blind (full-cap, +Prop. Assoc)",
        "metric": "flips_per_min",
        "test_type": "superiority_less",
        "margin": 0.0,
        "min_pass_count": 27,
    },
    {
        "id": "P4",
        "name": "EE superiority vs. guarded centralized Greedy",
        "ctrl_a": PRIMARY_CONTROLLER,
        "ctrl_b": "Greedy-EE (+Prop. Assoc + Guards)",
        "metric": "ee_mbits_per_j",
        "test_type": "superiority_greater",
        "margin": 0.0,
        "min_pass_count": 24,
    },
    {
        "id": "P5",
        "name": "Flip suppression vs. guarded centralized Greedy",
        "ctrl_a": PRIMARY_CONTROLLER,
        "ctrl_b": "Greedy-EE (+Prop. Assoc + Guards)",
        "metric": "flips_per_min",
        "test_type": "superiority_less",
        "margin": 0.0,
        "min_pass_count": 27,
    },
    {
        "id": "P6",
        "name": "Outage non-inferiority vs. guarded centralized Greedy",
        "ctrl_a": PRIMARY_CONTROLLER,
        "ctrl_b": "Greedy-EE (+Prop. Assoc + Guards)",
        "metric": "outage_pct",
        "test_type": "non_inferiority_upper",
        "margin": 2.0,
        "min_pass_count": 24,
    },
    {
        "id": "P7",
        "name": "Association outage reduction (walking <=2.5 m/s + 5-30 UEs)",
        "ctrl_a": "Always-On (+Prop. Assoc)",
        "ctrl_b": "Always-On",
        "metric": "outage_pct",
        "test_type": "superiority_less",
        "margin": 0.0,
        "min_pass_count": 25,
    },
    {
        "id": "P8",
        "name": "Association handover-rate reduction",
        "ctrl_a": "Always-On (+Prop. Assoc)",
        "ctrl_b": "Always-On",
        "metric": "ho_per_s",
        "test_type": "superiority_less",
        "margin": 0.0,
        "min_pass_count": 27,
    },
]

# Controllers whose sleep/association decisions depend on trans_energy_scale
SCALE_REACTIVE_CONTROLLERS: frozenset[str] = frozenset(
    {
        "Proposed-Hyst",
        "Greedy-EE",
        "Greedy-EE (+Prop. Assoc + Guards)",
    }
)

TOST_REL_MARGIN: float = 0.03      # +/- 3.0% relative EE equivalence margin
OUTAGE_NI_MARGIN_PP: float = 2.0   # +2.0 pp one-sided outage non-inferiority margin
ALPHA: float = 0.05


def dedup_mapping_sha256() -> str:
    """Deterministic SHA-256 of the frozen 27-point deduplication mapping."""
    canonical = json.dumps(FROZEN_DEDUP_MAPPING, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def physical_key_from_row(row: dict[str, object]) -> tuple[object, ...]:
    """Canonical 6-tuple physical configuration key for deduplicating 31 -> 27 points."""
    return (
        str(row["lighting_mode"]),
        str(row["blockage_level"]),
        str(row["orientation_mode"]),
        str(row["mobility_mode"]),
        round(float(row["speed_mps"]), 6),
        int(row["n_ues"]),
    )


def deduplicate_raw_rows(
    all_raw_rows: list[dict[str, float | int | str]],
    strict_duplicate_tol: float = 1e-5,
) -> tuple[list[dict[str, float | int | str]], list[tuple[object, ...]], dict[tuple[object, ...], str]]:
    """
    Deduplicate raw rows across sweeps by canonical physical operating point.
    Enforces the frozen 27-point mapping order when all 5 sweeps are present and
    asserts that any repeated physical point across sweeps has identical CRN metrics.
    """
    frozen_key_to_id: dict[tuple[object, ...], str] = {
        (
            str(entry["key"][0]),
            str(entry["key"][1]),
            str(entry["key"][2]),
            str(entry["key"][3]),
            round(float(entry["key"][4]), 6),
            int(entry["key"][5]),
        ): str(entry["point_id"])
        for entry in FROZEN_DEDUP_MAPPING
    }
    frozen_order = {k: i for i, k in enumerate(frozen_key_to_id.keys())}

    found_keys: list[tuple[object, ...]] = []
    key_to_label: dict[tuple[object, ...], str] = {}
    seen_records: dict[tuple[tuple[object, ...], str, int], dict[str, float | int | str]] = {}
    dedup_rows: list[dict[str, float | int | str]] = []

    check_metrics = (
        "ee_mbits_per_j",
        "avg_throughput_mbps",
        "outage_pct",
        "flips_per_min",
        "ho_per_s",
    )

    for row in all_raw_rows:
        pkey = physical_key_from_row(row)
        sweep = str(row["sweep"])
        label = str(row["setting_label"])
        ctrl = str(row["controller"])
        seed = int(row["seed"])

        if pkey not in key_to_label:
            found_keys.append(pkey)
            key_to_label[pkey] = frozen_key_to_id.get(pkey, f"{sweep}/{label}")

        rec_id = (pkey, ctrl, seed)
        if rec_id in seen_records:
            prev = seen_records[rec_id]
            for m in check_metrics:
                diff = abs(float(row[m]) - float(prev[m]))
                if diff > strict_duplicate_tol:
                    raise AssertionError(
                        f"Cross-sweep duplicate mismatch for {pkey} {ctrl} seed={seed} "
                        f"metric={m}: {sweep}/{label}={row[m]} vs {prev['sweep']}/{prev['setting_label']}={prev[m]}"
                    )
            continue

        seen_records[rec_id] = row
        dedup_rows.append(row)

    unique_keys = sorted(found_keys, key=lambda k: frozen_order.get(k, 9999))
    return dedup_rows, unique_keys, key_to_label


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Compute Holm-Bonferroni step-down adjusted p-values (clipped to [0, 1])."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: float(x[1]))
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        factor = m - rank
        val = min(1.0, max(running_max, float(p_val) * factor))
        running_max = val
        adj[orig_idx] = val
    return adj


def paired_test_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """
    Two-sided CRN paired Student-t test + Wilcoxon signed-rank sensitivity check
    on per-seed differences d = a - b. Handles zero-variance and n < 2 safely.
    """
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    assert arr_a.shape == arr_b.shape
    diff = arr_a - arr_b
    n = int(diff.size)
    mean_a = float(np.mean(arr_a))
    mean_b = float(np.mean(arr_b))
    d_mean, d_std, d_hw, d_lo, d_hi = mean_std_ci95(diff)
    rel_pct = (100.0 * d_mean / mean_b) if abs(mean_b) > 1e-12 else 0.0

    if n < 2:
        t_stat, p_t, p_w = 0.0, 1.0, 1.0
    elif d_std == 0.0:
        if abs(d_mean) < 1e-15:
            t_stat, p_t, p_w = 0.0, 1.0, 1.0
        else:
            t_stat = float(np.sign(d_mean) * 1e6)
            p_t = 0.0
            p_w = float(scipy.stats.wilcoxon(diff, alternative="two-sided").pvalue)
    else:
        res_t = scipy.stats.ttest_rel(arr_a, arr_b, alternative="two-sided")
        t_stat = float(res_t.statistic)
        p_t = float(res_t.pvalue)
        nz = diff[np.abs(diff) > 1e-15]
        if nz.size == 0:
            p_w = 1.0
        else:
            res_w = scipy.stats.wilcoxon(nz, alternative="two-sided")
            p_w = float(res_w.pvalue)

    return {
        "n_seeds": n,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "diff_mean": d_mean,
        "diff_std": d_std,
        "diff_ci95_hw": d_hw,
        "diff_ci95_low": d_lo,
        "diff_ci95_high": d_hi,
        "rel_diff_pct": rel_pct,
        "t_stat": t_stat,
        "p_raw": p_t,
        "p_wilcoxon": p_w,
    }


def paired_non_inferiority_upper(
    a: np.ndarray,
    b: np.ndarray,
    margin: float = OUTAGE_NI_MARGIN_PP,
    alpha: float = ALPHA,
) -> dict[str, float | bool]:
    """
    One-sided paired non-inferiority test for "lower is better" metrics (Outage %):
      H0: mu(a - b) >= +margin   vs   H1: mu(a - b) < +margin.
    Also computes one-sided Wilcoxon sensitivity check on (a - b - margin) < 0.
    """
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    shifted = diff - float(margin)
    n = int(diff.size)
    d_mean = float(np.mean(diff))
    if n < 2:
        return {
            "diff_mean": d_mean,
            "upper_ci95": d_mean,
            "t_ni": 0.0,
            "p_ni": 1.0,
            "p_wilcoxon_ni": 1.0,
            "non_inferior": False,
        }
    d_std = float(np.std(diff, ddof=1))
    se = d_std / np.sqrt(n)
    df = n - 1
    t_crit_95 = float(scipy.stats.t.ppf(1.0 - alpha, df=df))
    upper_95 = d_mean + t_crit_95 * se
    if se == 0.0:
        t_ni = float(np.sign(d_mean - margin) * 1e6)
        p_ni = 0.0 if d_mean < margin else 1.0
    else:
        t_ni = (d_mean - margin) / se
        p_ni = float(scipy.stats.t.cdf(t_ni, df=df))

    nz = shifted[np.abs(shifted) > 1e-15]
    if nz.size == 0:
        p_w = 1.0
    else:
        p_w = float(scipy.stats.wilcoxon(nz, alternative="less").pvalue)

    return {
        "diff_mean": d_mean,
        "upper_ci95": float(upper_95),
        "t_ni": float(t_ni),
        "p_ni": float(p_ni),
        "p_wilcoxon_ni": float(p_w),
        "non_inferior": bool(p_ni < alpha),
    }


def paired_directional_test(
    a: np.ndarray,
    b: np.ndarray,
    test_type: str,
    margin: float = 0.0,
) -> dict[str, float]:
    """
    Evaluate one-sided paired Student-t + one-sided Wilcoxon sensitivity check
    for superiority_greater, superiority_less, or non_inferiority_upper.
    """
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    diff = arr_a - arr_b
    n = int(diff.size)
    mean_a = float(np.mean(arr_a))
    mean_b = float(np.mean(arr_b))
    d_mean, d_std, d_hw, d_lo, d_hi = mean_std_ci95(diff)
    rel_pct = (100.0 * d_mean / mean_b) if abs(mean_b) > 1e-12 else 0.0

    if test_type == "non_inferiority_upper":
        ni = paired_non_inferiority_upper(arr_a, arr_b, margin=margin, alpha=ALPHA)
        t_stat = float(ni["t_ni"])
        p_raw = float(ni["p_ni"])
        p_w = float(ni["p_wilcoxon_ni"])
    elif test_type in ("superiority_greater", "superiority_less"):
        alt = "greater" if test_type == "superiority_greater" else "less"
        if n < 2:
            t_stat, p_raw, p_w = 0.0, 1.0, 1.0
        elif d_std == 0.0:
            if abs(d_mean) < 1e-15:
                t_stat, p_raw, p_w = 0.0, 1.0, 1.0
            else:
                good = (d_mean > 0) if alt == "greater" else (d_mean < 0)
                t_stat = float(np.sign(d_mean) * 1e6)
                p_raw = 0.0 if good else 1.0
                p_w = float(scipy.stats.wilcoxon(diff, alternative=alt).pvalue)
        else:
            res_t = scipy.stats.ttest_rel(arr_a, arr_b, alternative=alt)
            t_stat = float(res_t.statistic)
            p_raw = float(res_t.pvalue)
            nz = diff[np.abs(diff) > 1e-15]
            p_w = (
                1.0
                if nz.size == 0
                else float(scipy.stats.wilcoxon(nz, alternative=alt).pvalue)
            )
    else:
        raise ValueError(f"Unsupported test_type: {test_type}")

    return {
        "n_seeds": n,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "diff_mean": d_mean,
        "diff_std": d_std,
        "diff_ci95_hw": d_hw,
        "diff_ci95_low": d_lo,
        "diff_ci95_high": d_hi,
        "rel_diff_pct": rel_pct,
        "t_stat": t_stat,
        "p_raw": p_raw,
        "p_wilcoxon": p_w,
    }


def paired_tost_relative(
    a: np.ndarray,
    b: np.ndarray,
    margin: float = TOST_REL_MARGIN,
    alpha: float = ALPHA,
) -> dict[str, float | bool]:
    """
    Paired Two One-Sided Tests (TOST) on per-seed relative difference
    r_s = (a_s - b_s) / b_s against equivalence bounds [-margin, +margin].
    """
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    rel = (arr_a - arr_b) / np.maximum(np.abs(arr_b), 1e-12)
    n = int(rel.size)
    mean_r = float(np.mean(rel))
    if n < 2:
        return {
            "n_seeds": n,
            "rel_mean_pct": 100.0 * mean_r,
            "rel_ci90_low_pct": 100.0 * mean_r,
            "rel_ci90_high_pct": 100.0 * mean_r,
            "t_low": 0.0,
            "p_low": 1.0,
            "t_high": 0.0,
            "p_high": 1.0,
            "p_tost": 1.0,
            "equivalent": False,
        }

    std_r = float(np.std(rel, ddof=1))
    se_r = std_r / np.sqrt(n)
    df = n - 1
    t_crit_90 = float(scipy.stats.t.ppf(1.0 - alpha, df=df))
    ci90_lo = mean_r - t_crit_90 * se_r
    ci90_hi = mean_r + t_crit_90 * se_r

    if se_r == 0.0:
        p_low = 0.0 if mean_r > -margin else 1.0
        p_high = 0.0 if mean_r < margin else 1.0
        t_low = float(np.sign(mean_r + margin) * 1e6)
        t_high = float(np.sign(mean_r - margin) * 1e6)
    else:
        t_low = (mean_r - (-margin)) / se_r
        p_low = float(scipy.stats.t.sf(t_low, df=df))
        t_high = (mean_r - margin) / se_r
        p_high = float(scipy.stats.t.cdf(t_high, df=df))

    p_tost = max(p_low, p_high)
    return {
        "n_seeds": n,
        "rel_mean_pct": 100.0 * mean_r,
        "rel_ci90_low_pct": 100.0 * ci90_lo,
        "rel_ci90_high_pct": 100.0 * ci90_hi,
        "t_low": float(t_low),
        "p_low": float(p_low),
        "t_high": float(t_high),
        "p_high": float(p_high),
        "p_tost": float(p_tost),
        "equivalent": bool(p_tost < alpha),
    }


def compute_breakeven_table(diag_switching_csv: Path) -> list[dict[str, object]]:
    """
    Compute switching-cost break-even multiplier k* from diag_switching_cost.csv:
      - Scale-invariant controller pairs: exact analytical formula
          k* = (T_A * P0_B - T_B * P0_A) / (T_B * p_A - T_A * p_B)
        where P0 = P_total(1x) - P_trans(1x) and p = P_trans(1x).
      - Scale-reactive controller pairs (Proposed-Hyst, Greedy-EE variants):
        empirical piecewise-linear interpolation between simulated grid scales
        (labelled method='empirical'), alongside k_star_analytical_approx for reference.
    """
    if not diag_switching_csv.is_file():
        return []

    rows = list(csv.DictReader(diag_switching_csv.open("r", encoding="utf-8")))
    idx: dict[tuple[str, float, str], dict[str, str]] = {}
    lighting_modes: list[str] = []
    scales_set: set[float] = set()
    controllers_set: set[str] = set()
    for r in rows:
        lm = str(r["lighting_mode"])
        sc = float(r["trans_energy_scale"])
        cn = str(r["controller"])
        idx[(lm, sc, cn)] = r
        if lm not in lighting_modes:
            lighting_modes.append(lm)
        scales_set.add(sc)
        controllers_set.add(cn)

    scales = sorted(scales_set)
    min_sc, max_sc = scales[0], scales[-1]

    pairs = [
        ("Proposed-Hyst", "Blockage-Blind (full-cap, +Prop. Assoc)"),
        ("Proposed-Hyst", "Blockage-Blind (full-cap)"),
        ("Proposed-Hyst", "Greedy-EE"),
        ("Proposed-Hyst", "Proposed-QL (No Guard)"),
        ("Proposed-QL (Guard=ON)", "Blockage-Blind (full-cap, +Prop. Assoc)"),
        ("Proposed-QL (Guard=ON)", "Blockage-Blind (full-cap)"),
        ("Proposed-QL (Guard=ON)", "Proposed-QL (No Guard)"),
    ]

    out: list[dict[str, object]] = []
    for lm in lighting_modes:
        for ctrl_a, ctrl_b in pairs:
            if ctrl_a not in controllers_set or ctrl_b not in controllers_set:
                continue
            r_a1 = idx[(lm, min_sc, ctrl_a)]
            r_b1 = idx[(lm, min_sc, ctrl_b)]
            r_am = idx[(lm, max_sc, ctrl_a)]
            r_bm = idx[(lm, max_sc, ctrl_b)]

            ee_a1 = float(r_a1["ee_mbits_per_j_mean"])
            ee_b1 = float(r_b1["ee_mbits_per_j_mean"])
            ee_am = float(r_am["ee_mbits_per_j_mean"])
            ee_bm = float(r_bm["ee_mbits_per_j_mean"])

            # Analytical 1x steady-policy formula:
            t_a = float(r_a1["avg_throughput_mbps_mean"])
            p0_a = float(r_a1["p_total_avg_w_mean"]) - float(r_a1["p_trans_avg_w_mean"])
            p_a = float(r_a1["p_trans_avg_w_mean"])
            t_b = float(r_b1["avg_throughput_mbps_mean"])
            p0_b = float(r_b1["p_total_avg_w_mean"]) - float(r_b1["p_trans_avg_w_mean"])
            p_b = float(r_b1["p_trans_avg_w_mean"])
            denom = t_b * p_a - t_a * p_b
            num = t_a * p0_b - t_b * p0_a
            if abs(denom) > 1e-12:
                k_analyt = num / denom
                if k_analyt < 0.0:
                    k_analyt = 0.0 if ee_a1 >= ee_b1 else float("nan")
            else:
                k_analyt = float("nan")

            # Empirical grid linear interpolation:
            diffs = [
                float(idx[(lm, sc, ctrl_a)]["ee_mbits_per_j_mean"])
                - float(idx[(lm, sc, ctrl_b)]["ee_mbits_per_j_mean"])
                for sc in scales
            ]
            k_emp = float("nan")
            bracketed = False
            if diffs[0] >= 0.0:
                k_emp = min_sc
                bracketed = True
            else:
                for i in range(len(scales) - 1):
                    if diffs[i] < 0.0 and diffs[i + 1] >= 0.0:
                        s0, s1 = scales[i], scales[i + 1]
                        d0, d1 = diffs[i], diffs[i + 1]
                        k_emp = s0 + (0.0 - d0) * (s1 - s0) / (d1 - d0)
                        bracketed = True
                        break

            # Determine whether either controller changes policy with scale
            scale_reactive = (
                ctrl_a in SCALE_REACTIVE_CONTROLLERS
                or ctrl_b in SCALE_REACTIVE_CONTROLLERS
            )
            # Note: Proposed-Hyst is scale-invariant in Nighttime (zero policy change)
            if scale_reactive and ctrl_a == "Proposed-Hyst" and ctrl_b not in SCALE_REACTIVE_CONTROLLERS:
                th_vals = [float(idx[(lm, sc, ctrl_a)]["avg_throughput_mbps_mean"]) for sc in scales]
                fl_vals = [float(idx[(lm, sc, ctrl_a)]["flips_per_min_mean"]) for sc in scales]
                if max(th_vals) - min(th_vals) < 1e-9 and max(fl_vals) - min(fl_vals) < 1e-9:
                    scale_reactive = False

            if scale_reactive:
                method = "empirical"
                k_star = k_emp
                note = (
                    "Empirical linear interpolation across grid; 1x analytical k* is approximate "
                    "due to mild scale-reactive policy adaptation"
                )
            else:
                method = "analytical"
                k_star = k_analyt
                note = "Exact analytical break-even from 1x steady & transition power (scale-invariant policies)"

            out.append(
                {
                    "lighting_mode": lm,
                    "controller_a": ctrl_a,
                    "controller_b": ctrl_b,
                    "method": method,
                    "k_star": k_star,
                    "k_star_empirical": k_emp,
                    "k_star_analytical_approx": k_analyt,
                    "bracketed_by_grid": bracketed,
                    "ee_a_1x": ee_a1,
                    "ee_b_1x": ee_b1,
                    "ee_a_max_scale": ee_am,
                    "ee_b_max_scale": ee_bm,
                    "max_grid_scale": max_sc,
                    "note": note,
                }
            )
    return out


def _extract_paired_arrays(
    lookup: dict[tuple[tuple[object, ...], str], dict[int, dict[str, float | int | str]]],
    pkey: tuple[object, ...],
    ctrl_a: str,
    ctrl_b: str,
    metric: str,
) -> tuple[np.ndarray, np.ndarray]:
    map_a = lookup[(pkey, ctrl_a)]
    map_b = lookup[(pkey, ctrl_b)]
    common_seeds = sorted(set(map_a.keys()) & set(map_b.keys()))
    if not common_seeds:
        raise ValueError(f"No common seeds for {pkey}: {ctrl_a} vs {ctrl_b}")
    a_vals = np.array([float(map_a[s][metric]) for s in common_seeds], dtype=float)
    b_vals = np.array([float(map_b[s][metric]) for s in common_seeds], dtype=float)
    return a_vals, b_vals


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            fmt = {}
            for col in fieldnames:
                v = r[col]
                if isinstance(v, bool):
                    fmt[col] = str(v)
                elif isinstance(v, float):
                    if np.isnan(v):
                        fmt[col] = "NaN"
                    elif col.startswith("p_"):
                        fmt[col] = f"{v:.6g}"
                    else:
                        fmt[col] = f"{v:.6f}"
                else:
                    fmt[col] = v
            w.writerow(fmt)


def run_analysis(
    in_dir: Path,
    tost_margin: float = TOST_REL_MARGIN,
) -> dict[str, object]:
    """Run full deduplicated paired statistical analysis on {in_dir}/raw/*.csv."""
    raw_dir = in_dir / "raw"
    stats_dir = in_dir / "stats"
    diag_dir = in_dir / "diagnostics"
    stats_dir.mkdir(parents=True, exist_ok=True)

    all_raw: list[dict[str, float | int | str]] = []
    loaded_sweeps: list[str] = []
    for s_name in SWEEP_NAMES:
        p = raw_dir / f"week6_{s_name}_raw.csv"
        if p.is_file():
            all_raw.extend(_read_raw_csv(p))
            loaded_sweeps.append(s_name)
    if not all_raw:
        raise FileNotFoundError(f"No raw CSVs found in {raw_dir}")

    dedup_rows, unique_keys, key_to_label = deduplicate_raw_rows(all_raw)
    if len(loaded_sweeps) == len(SWEEP_NAMES):
        assert len(unique_keys) == 27, (
            f"Expected exact 27 unique physical operating points across 5 sweeps, got {len(unique_keys)}"
        )

    lookup: dict[tuple[tuple[object, ...], str], dict[int, dict[str, float | int | str]]] = {}
    for row in dedup_rows:
        pkey = physical_key_from_row(row)
        lookup.setdefault((pkey, str(row["controller"])), {})[int(row["seed"])] = row

    # -------------------------------------------------------------------------
    # 1. Scale-Invariant Comparator Selection (all 5 candidates)
    # -------------------------------------------------------------------------
    comp_rows: list[dict[str, object]] = []
    for cand in COMPARATOR_CANDIDATES:
        rel_gains: list[float] = []
        raw_diffs: list[float] = []
        wins_prim = 0
        for pkey in unique_keys:
            a, b = _extract_paired_arrays(lookup, pkey, PRIMARY_CONTROLLER, cand, "ee_mbits_per_j")
            m_a, m_b = float(np.mean(a)), float(np.mean(b))
            rel_g = (m_a - m_b) / m_b if m_b > 0 else 0.0
            rel_gains.append(rel_g)
            raw_diffs.append(m_a - m_b)
            if m_a > m_b:
                wins_prim += 1
        comp_rows.append(
            {
                "comparator": cand,
                "n_unique_points": len(unique_keys),
                "mean_rel_ee_gain_pct": 100.0 * float(np.mean(rel_gains)),
                "median_rel_ee_gain_pct": 100.0 * float(np.median(rel_gains)),
                "min_rel_ee_gain_pct": 100.0 * float(np.min(rel_gains)),
                "max_rel_ee_gain_pct": 100.0 * float(np.max(rel_gains)),
                "mean_abs_ee_diff_mb_per_j": float(np.mean(raw_diffs)),
                "hyst_higher_ee_points": wins_prim,
            }
        )
    comp_rows.sort(key=lambda r: float(r["mean_rel_ee_gain_pct"]))
    selected_best_overall = str(comp_rows[0]["comparator"])

    _write_csv(
        stats_dir / "comparator_selection.csv",
        [
            "comparator",
            "n_unique_points",
            "mean_rel_ee_gain_pct",
            "median_rel_ee_gain_pct",
            "min_rel_ee_gain_pct",
            "max_rel_ee_gain_pct",
            "mean_abs_ee_diff_mb_per_j",
            "hyst_higher_ee_points",
        ],
        comp_rows,
    )

    # -------------------------------------------------------------------------
    # 2. Combined Primary Holm-Bonferroni Family (M = 8 x 27 = 216 tests)
    # -------------------------------------------------------------------------
    primary_rows: list[dict[str, object]] = []
    for hyp in PRIMARY_HYPOTHESES:
        hid = str(hyp["id"])
        hname = str(hyp["name"])
        ca = str(hyp["ctrl_a"])
        cb = str(hyp["ctrl_b"])
        metric = str(hyp["metric"])
        test_type = str(hyp["test_type"])
        margin = float(hyp["margin"])
        min_pass = int(hyp["min_pass_count"])

        for pkey in unique_keys:
            a, b = _extract_paired_arrays(lookup, pkey, ca, cb, metric)
            st = paired_directional_test(a, b, test_type=test_type, margin=margin)
            primary_rows.append(
                {
                    "claim_id": hid,
                    "claim_name": hname,
                    "ctrl_a": ca,
                    "ctrl_b": cb,
                    "metric": metric,
                    "test_type": test_type,
                    "margin": margin,
                    "point_id": key_to_label[pkey],
                    "lighting_mode": pkey[0],
                    "blockage_level": pkey[1],
                    "orientation_mode": pkey[2],
                    "mobility_mode": pkey[3],
                    "speed_mps": pkey[4],
                    "n_ues": pkey[5],
                    "min_pass_count": min_pass,
                    **st,
                }
            )

    p_holm_all = holm_bonferroni([float(r["p_raw"]) for r in primary_rows])
    p_holm_wilcox_all = holm_bonferroni([float(r["p_wilcoxon"]) for r in primary_rows])
    for r, ph, pw_h in zip(primary_rows, p_holm_all, p_holm_wilcox_all):
        r["p_holm"] = ph
        r["p_wilcoxon_holm"] = pw_h
        r["decision"] = "PASS" if ph < ALPHA else "FAIL"

    primary_cols = [
        "claim_id",
        "claim_name",
        "ctrl_a",
        "ctrl_b",
        "metric",
        "test_type",
        "margin",
        "point_id",
        "lighting_mode",
        "blockage_level",
        "orientation_mode",
        "mobility_mode",
        "speed_mps",
        "n_ues",
        "n_seeds",
        "mean_a",
        "mean_b",
        "diff_mean",
        "diff_std",
        "diff_ci95_hw",
        "diff_ci95_low",
        "diff_ci95_high",
        "rel_diff_pct",
        "t_stat",
        "p_raw",
        "p_holm",
        "p_wilcoxon",
        "p_wilcoxon_holm",
        "decision",
        "min_pass_count",
    ]
    _write_csv(stats_dir / "primary_holm_M216.csv", primary_cols, primary_rows)

    # -------------------------------------------------------------------------
    # 3. Co-Primary Estimands (Outside Holm, Always Reported): Primary vs BB+PA & BB(full)
    # -------------------------------------------------------------------------
    coprim_comparators = [
        "Blockage-Blind (full-cap, +Prop. Assoc)",
        "Blockage-Blind (full-cap)",
    ]
    coprim_metrics = ["ee_mbits_per_j", "outage_pct", "p5_throughput_mbps"]
    coprim_rows: list[dict[str, object]] = []
    for comp in coprim_comparators:
        for metric in coprim_metrics:
            for pkey in unique_keys:
                a, b = _extract_paired_arrays(lookup, pkey, PRIMARY_CONTROLLER, comp, metric)
                st = paired_test_stats(a, b)
                coprim_rows.append(
                    {
                        "primary": PRIMARY_CONTROLLER,
                        "comparator": comp,
                        "metric": metric,
                        "point_id": key_to_label[pkey],
                        "lighting_mode": pkey[0],
                        "blockage_level": pkey[1],
                        "n_ues": pkey[5],
                        **st,
                    }
                )
    coprim_cols = [
        "primary",
        "comparator",
        "metric",
        "point_id",
        "lighting_mode",
        "blockage_level",
        "n_ues",
        "n_seeds",
        "mean_a",
        "mean_b",
        "diff_mean",
        "diff_ci95_hw",
        "diff_ci95_low",
        "diff_ci95_high",
        "rel_diff_pct",
        "t_stat",
        "p_raw",
        "p_wilcoxon",
    ]
    _write_csv(stats_dir / "coprimary_ci.csv", coprim_cols, coprim_rows)

    # -------------------------------------------------------------------------
    # 4. Secondary Paired TOST Equivalence (Outside Primary Holm): QL vs Primary
    # -------------------------------------------------------------------------
    tost_rows: list[dict[str, object]] = []
    for pkey in unique_keys:
        a, b = _extract_paired_arrays(lookup, pkey, "Proposed-QL", PRIMARY_CONTROLLER, "ee_mbits_per_j")
        tr = paired_tost_relative(a, b, margin=tost_margin, alpha=ALPHA)
        tost_rows.append(
            {
                "point_id": key_to_label[pkey],
                "lighting_mode": pkey[0],
                "blockage_level": pkey[1],
                "n_ues": pkey[5],
                "ee_ql_mean": float(np.mean(a)),
                "ee_primary_mean": float(np.mean(b)),
                "margin_pct": 100.0 * tost_margin,
                **tr,
            }
        )
    tost_cols = [
        "point_id",
        "lighting_mode",
        "blockage_level",
        "n_ues",
        "n_seeds",
        "ee_ql_mean",
        "ee_primary_mean",
        "margin_pct",
        "rel_mean_pct",
        "rel_ci90_low_pct",
        "rel_ci90_high_pct",
        "t_low",
        "p_low",
        "t_high",
        "p_high",
        "p_tost",
        "equivalent",
    ]
    _write_csv(stats_dir / "secondary_tost.csv", tost_cols, tost_rows)
    _write_csv(stats_dir / "tost_hyst_vs_ql.csv", tost_cols, tost_rows)

    # -------------------------------------------------------------------------
    # 5. Mechanism Attribution Contrasts (27 unique points)
    # -------------------------------------------------------------------------
    contrasts = [
        ("Association_Gain", "Always-On (+Prop. Assoc)", "Always-On"),
        ("Pure_AP_Sleep_Gain", PRIMARY_CONTROLLER, "Always-On (+Prop. Assoc)"),
        ("Pure_Sleep_Guards_Effect", PRIMARY_CONTROLLER, "Blockage-Blind (full-cap, +Prop. Assoc)"),
        ("HalfCap_Confound", "Blockage-Blind (full-cap)", "Blockage-Blind (half-cap)"),
        ("Hyst_vs_GuardedGreedy", PRIMARY_CONTROLLER, "Greedy-EE (+Prop. Assoc + Guards)"),
        ("Hyst_vs_BlkBlindFull", PRIMARY_CONTROLLER, "Blockage-Blind (full-cap)"),
    ]
    attr_metrics = ["ee_mbits_per_j", "outage_pct", "ho_per_s", "flips_per_min", "p5_throughput_mbps"]
    attr_rows: list[dict[str, object]] = []
    for cname, ca, cb in contrasts:
        for pkey in unique_keys:
            row_out: dict[str, object] = {
                "contrast": cname,
                "ctrl_a": ca,
                "ctrl_b": cb,
                "point_id": key_to_label[pkey],
            }
            for m in attr_metrics:
                a, b = _extract_paired_arrays(lookup, pkey, ca, cb, m)
                st = paired_test_stats(a, b)
                row_out[f"{m}_diff"] = st["diff_mean"]
                row_out[f"{m}_ci95_hw"] = st["diff_ci95_hw"]
                row_out[f"{m}_rel_pct"] = st["rel_diff_pct"]
            attr_rows.append(row_out)

    attr_cols = ["contrast", "ctrl_a", "ctrl_b", "point_id"] + [
        f"{m}_{s}" for m in attr_metrics for s in ("diff", "ci95_hw", "rel_pct")
    ]
    _write_csv(stats_dir / "mechanism_attribution.csv", attr_cols, attr_rows)

    # -------------------------------------------------------------------------
    # 6. Switching-Cost Break-Even Table (diagnostics/diag_breakeven.csv)
    # -------------------------------------------------------------------------
    be_rows = compute_breakeven_table(diag_dir / "diag_switching_cost.csv")
    be_cols = [
        "lighting_mode",
        "controller_a",
        "controller_b",
        "method",
        "k_star",
        "k_star_empirical",
        "k_star_analytical_approx",
        "bracketed_by_grid",
        "ee_a_1x",
        "ee_b_1x",
        "ee_a_max_scale",
        "ee_b_max_scale",
        "max_grid_scale",
        "note",
    ]
    if be_rows:
        _write_csv(diag_dir / "diag_breakeven.csv", be_cols, be_rows)
        _write_csv(stats_dir / "diag_breakeven.csv", be_cols, be_rows)

    # -------------------------------------------------------------------------
    # 7. Auto-Generated Verified Claims Sheet (Every Failing Point Named)
    # -------------------------------------------------------------------------
    m_total = len(primary_rows)
    lines: list[str] = [
        f"# Week 6 Verified Claims Sheet (`{in_dir.as_posix()}`)",
        "",
        f"- **Primary controller:** `{PRIMARY_CONTROLLER}` (single pre-registered primary controller; `Proposed-QL` evaluated strictly as a secondary comparison outside the primary Holm family).",
        f"- **Unique physical operating points:** `{len(unique_keys)}` (deduplicated from 31 sweep slots; mapping SHA-256 `{dedup_mapping_sha256()[:16]}...`).",
        f"- **Combined primary Holm-Bonferroni family size:** `M = {m_total}` one-sided paired Student-$t$ tests ($\\alpha = {ALPHA}$).",
        f"- **Strongest raw-EE baseline by scale-invariant mean relative EE gain:** `{selected_best_overall}`.",
        "",
        "## 1. Scale-Invariant Comparator Ranking (27 Unique Points)",
        "",
        "| Comparator | Mean Rel. EE Gain (%) | Median (%) | Min (%) | Max (%) | Primary > Comp. |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in comp_rows:
        lines.append(
            f"| `{r['comparator']}` | {float(r['mean_rel_ee_gain_pct']):+.2f}% | "
            f"{float(r['median_rel_ee_gain_pct']):+.2f}% | {float(r['min_rel_ee_gain_pct']):+.2f}% | "
            f"{float(r['max_rel_ee_gain_pct']):+.2f}% | {int(r['hyst_higher_ee_points'])}/{int(r['n_unique_points'])} |"
        )

    lines.extend(
        [
            "",
            f"## 2. Combined Primary Holm-Bonferroni Family (`M = {m_total}`, $\\alpha = {ALPHA}$)",
            "",
            "| ID | Claim | Comparison | Metric | Pass (`p_holm < 0.05`) | Threshold | Summary | Wilcoxon Pass |",
            "| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    failure_blocks: list[str] = []
    for hyp in PRIMARY_HYPOTHESES:
        hid = str(hyp["id"])
        sub = [r for r in primary_rows if r["claim_id"] == hid]
        n_pass = sum(1 for r in sub if r["decision"] == "PASS")
        n_w_pass = sum(1 for r in sub if float(r["p_wilcoxon_holm"]) < ALPHA)
        thresh = int(hyp["min_pass_count"])
        status = "MET" if n_pass >= thresh else "NOT MET"
        lines.append(
            f"| **{hid}** | {hyp['name']} | `{hyp['ctrl_a']}` vs. `{hyp['ctrl_b']}` | `{hyp['metric']}` | "
            f"`{n_pass}/{len(sub)}` | `≥ {thresh}/{len(sub)}` | **{status}** | `{n_w_pass}/{len(sub)}` |"
        )
        fails = [r for r in sub if r["decision"] != "PASS"]
        if fails:
            failure_blocks.append(f"### Failing Points for {hid} ({hyp['name']})")
            for f_r in fails:
                failure_blocks.append(
                    f"- `{f_r['point_id']}`: diff=`{float(f_r['diff_mean']):+.4f}` "
                    f"(`{float(f_r['rel_diff_pct']):+.2f}%`), `p_raw={float(f_r['p_raw']):.5g}`, "
                    f"`p_holm={float(f_r['p_holm']):.5g}`"
                )

    if failure_blocks:
        lines.extend(["", "## 3. Explicit List of All Primary Family Failures", ""])
        lines.extend(failure_blocks)

    lines.extend(["", "## 4. Co-Primary Estimands (Outside Holm — Always Reported)", ""])
    for comp in coprim_comparators:
        lines.append(f"### `{PRIMARY_CONTROLLER}` vs. `{comp}`")
        for metric in coprim_metrics:
            sub = [r for r in coprim_rows if r["comparator"] == comp and r["metric"] == metric]
            diffs = [float(r["diff_mean"]) for r in sub]
            rels = [float(r["rel_diff_pct"]) for r in sub]
            lines.append(
                f"- **`{metric}`:** mean diff range `{min(diffs):+.3f}` to `{max(diffs):+.3f}` "
                f"(rel. `{min(rels):+.2f}%` to `{max(rels):+.2f}%`, mean rel. `{np.mean(rels):+.2f}%`)."
            )
        lines.append("")

    n_eq = sum(1 for r in tost_rows if r["equivalent"])
    rel_tost = [float(r["rel_mean_pct"]) for r in tost_rows]
    lines.extend(
        [
            f"## 5. Secondary Paired TOST Equivalence (Outside Primary Holm): `Proposed-QL` vs. `{PRIMARY_CONTROLLER}` (`±{100.0 * tost_margin:.1f}%` EE)",
            "",
            f"- **Points clearing TOST equivalence ($p_{{\\text{{TOST}}}} < 0.05$):** `{n_eq}/{len(tost_rows)}`.",
            f"- **Relative EE difference:** `{min(rel_tost):+.2f}%` to `{max(rel_tost):+.2f}%` (mean `{np.mean(rel_tost):+.2f}%`).",
        ]
    )
    for r in tost_rows:
        if not r["equivalent"]:
            lines.append(
                f"- **Non-equivalent point:** `{r['point_id']}` (rel=`{float(r['rel_mean_pct']):+.2f}%`, "
                f"90% CI `[{float(r['rel_ci90_low_pct']):+.2f}%, {float(r['rel_ci90_high_pct']):+.2f}%]`, "
                f"`p_tost={float(r['p_tost']):.4g}`)."
            )

    if be_rows:
        lines.extend(
            [
                "",
                "## 6. Switching-Cost Break-Even Sensitivity (`diag_breakeven.csv`)",
                "",
                "| Mode | Controller A | Comparator B | Method | `k*` | Analytical (approx) | Bracketed by Grid |",
                "| :--- | :--- | :--- | :--- | ---: | ---: | :---: |",
            ]
        )
        for r in be_rows:
            k_str = f"{float(r['k_star']):.2f}×" if np.isfinite(float(r["k_star"])) else "N/A"
            ka_str = (
                f"{float(r['k_star_analytical_approx']):.2f}×"
                if np.isfinite(float(r["k_star_analytical_approx"]))
                else "N/A"
            )
            lines.append(
                f"| `{r['lighting_mode']}` | `{r['controller_a']}` | `{r['controller_b']}` | "
                f"`{r['method']}` | `{k_str}` | `{ka_str}` | `{r['bracketed_by_grid']}` |"
            )

    md_text = "\n".join(lines) + "\n"
    (stats_dir / "verified_claims_sheet.md").write_text(md_text, encoding="utf-8")
    (stats_dir / "week6_verified_claims.md").write_text(md_text, encoding="utf-8")

    return {
        "n_unique_points": len(unique_keys),
        "primary_family_M": m_total,
        "selected_best_overall": selected_best_overall,
        "tost_equivalent_points": n_eq,
        "breakeven_rows": len(be_rows),
        "dedup_mapping_sha256": dedup_mapping_sha256(),
        "stats_dir": str(stats_dir),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Week 6 Frozen Paired Statistical Analysis (M=216 Primary Holm + Co-Primary CI + Secondary TOST + Break-Even)."
    )
    parser.add_argument(
        "--in-dir",
        type=str,
        default="outputs/week6_dev",
        help="Input directory containing raw/week6_*_raw.csv (and optional diagnostics/diag_switching_cost.csv).",
    )
    parser.add_argument(
        "--tost-margin",
        type=float,
        default=TOST_REL_MARGIN,
        help="Relative EE TOST equivalence margin (default: 0.03 for +/-3.0%).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    res = run_analysis(in_dir=Path(args.in_dir), tost_margin=args.tost_margin)
    print(
        f"Stats complete: unique_points={res['n_unique_points']}, "
        f"M={res['primary_family_M']}, best_overall={res['selected_best_overall']}, "
        f"TOST_eq={res['tost_equivalent_points']}/{res['n_unique_points']}, "
        f"breakeven_rows={res['breakeven_rows']}, dedup_sha={str(res['dedup_mapping_sha256'])[:12]}"
    )


if __name__ == "__main__":
    main()
