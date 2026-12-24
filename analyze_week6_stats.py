"""
analyze_week6_stats.py
Frozen statistical analysis pipeline for Week 6 Hardening (built & validated on
dev seeds 200-214, committed inside v0.6.1-code-frozen, executed untouched on
locked test seeds 300-314).

Outputs under {in_dir}/stats/:
  - comparator_selection.csv    : Scale-invariant mean relative EE gain of Proposed-Hyst
                                  over all 4 primary comparator candidates across the 27
                                  unique physical operating points.
  - paired_primary_ee.csv       : Two-sided CRN paired Student-t + Holm-Bonferroni (m=27)
                                  + Wilcoxon signed-rank on System EE for Proposed-Hyst &
                                  Proposed-QL vs. best_overall_ee_baseline,
                                  Greedy-EE (+Prop. Assoc + Guards), and Always-On (+Prop. Assoc).
  - paired_secondary_metrics.csv: Holm-corrected (m=27) paired tests on Outage (%),
                                  P5 Throughput (Mbps), HO/s, and Flips/min.
  - tost_hyst_vs_ql.csv         : Paired TOST equivalence (+/-3.0% relative EE margin,
                                  alpha=0.05 per one-sided test) across all 27 unique points.
  - mechanism_attribution.csv   : Paired 95% CIs across the 27 unique points isolating
                                  Association Gain, Pure AP-Sleep Gain, Half-Cap Confound,
                                  and Heuristic vs. Guarded Greedy.
  - week6_verified_claims.md    : Audit-ready quantitative claims sheet pinned to exact
                                  deduplicated rows and Holm-adjusted p-values.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
import scipy.stats

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from run_experiments import SWEEP_NAMES, _read_raw_csv, mean_std_ci95

COMPARATOR_CANDIDATES: list[str] = [
    "Always-On (+Prop. Assoc)",
    "Blockage-Blind (full-cap)",
    "Blockage-Blind (full-cap, +Prop. Assoc)",
    "Greedy-EE",
    "Greedy-EE (+Prop. Assoc + Guards)",
]

ALWAYS_INCLUDE_COMPARATORS: list[str] = [
    "Blockage-Blind (full-cap, +Prop. Assoc)",
    "Blockage-Blind (full-cap)",
    "Greedy-EE (+Prop. Assoc + Guards)",
    "Always-On (+Prop. Assoc)",
]

TOST_REL_MARGIN: float = 0.03  # +/- 3.0% relative EE equivalence margin
OUTAGE_NI_MARGIN_PP: float = 2.0  # +2.0 pp one-sided outage non-inferiority margin
ALPHA: float = 0.05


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
    Retains the first sweep's canonical label for each unique point and asserts
    that any repeated physical point across sweeps has identical CRN metrics.
    """
    unique_keys: list[tuple[object, ...]] = []
    key_to_label: dict[tuple[object, ...], str] = {}
    key_to_first_sweep: dict[tuple[object, ...], str] = {}
    seen_records: dict[tuple[tuple[object, ...], str, int], dict[str, float | int | str]] = {}
    dedup_rows: list[dict[str, float | int | str]] = []

    check_metrics = ("ee_mbits_per_j", "avg_throughput_mbps", "outage_pct", "flips_per_min", "ho_per_s")

    for row in all_raw_rows:
        pkey = physical_key_from_row(row)
        sweep = str(row["sweep"])
        label = str(row["setting_label"])
        ctrl = str(row["controller"])
        seed = int(row["seed"])

        if pkey not in key_to_first_sweep:
            unique_keys.append(pkey)
            key_to_first_sweep[pkey] = sweep
            key_to_label[pkey] = f"{sweep}/{label}"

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
    One-sided paired non-inferiority test for "lower is better" metrics (e.g., Outage %):
      H0: mu(a - b) >= +margin   vs   H1: mu(a - b) < +margin.
    Non-inferiority holds at level alpha iff p_ni < alpha (upper 1-alpha bound < +margin).
    """
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = int(diff.size)
    d_mean = float(np.mean(diff))
    if n < 2:
        return {
            "diff_mean": d_mean,
            "upper_ci95": d_mean,
            "t_ni": 0.0,
            "p_ni": 1.0,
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
    return {
        "diff_mean": d_mean,
        "upper_ci95": float(upper_95),
        "t_ni": float(t_ni),
        "p_ni": float(p_ni),
        "non_inferior": bool(p_ni < alpha),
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
    Rejects non-equivalence (declares equivalence) iff max(p_low, p_high) < alpha.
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
        # H0_low: mu <= -margin vs H1_low: mu > -margin
        t_low = (mean_r - (-margin)) / se_r
        p_low = float(scipy.stats.t.sf(t_low, df=df))
        # H0_high: mu >= +margin vs H1_high: mu < +margin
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
                    fmt[col] = f"{v:.6g}" if col.startswith("p_") else f"{v:.6f}"
                else:
                    fmt[col] = v
            w.writerow(fmt)


def run_analysis(
    in_dir: Path,
    locked_primary_comparator: str | None = None,
    tost_margin: float = TOST_REL_MARGIN,
) -> dict[str, object]:
    """Run full deduplicated paired statistical analysis on {in_dir}/raw/*.csv."""
    raw_dir = in_dir / "raw"
    stats_dir = in_dir / "stats"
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

    # Index dedup_rows by (pkey, controller) -> {seed: row}
    lookup: dict[tuple[tuple[object, ...], str], dict[int, dict[str, float | int | str]]] = {}
    for row in dedup_rows:
        pkey = physical_key_from_row(row)
        lookup.setdefault((pkey, str(row["controller"])), {})[int(row["seed"])] = row

    # -------------------------------------------------------------------------
    # 1. Scale-Invariant Primary Comparator Selection (all 4 candidates)
    # -------------------------------------------------------------------------
    comp_rows: list[dict[str, object]] = []
    for cand in COMPARATOR_CANDIDATES:
        rel_gains: list[float] = []
        raw_diffs: list[float] = []
        wins_hyst = 0
        for pkey in unique_keys:
            a, b = _extract_paired_arrays(lookup, pkey, "Proposed-Hyst", cand, "ee_mbits_per_j")
            m_a, m_b = float(np.mean(a)), float(np.mean(b))
            rel_g = (m_a - m_b) / m_b if m_b > 0 else 0.0
            rel_gains.append(rel_g)
            raw_diffs.append(m_a - m_b)
            if m_a > m_b:
                wins_hyst += 1
        comp_rows.append(
            {
                "comparator": cand,
                "n_unique_points": len(unique_keys),
                "mean_rel_ee_gain_pct": 100.0 * float(np.mean(rel_gains)),
                "median_rel_ee_gain_pct": 100.0 * float(np.median(rel_gains)),
                "min_rel_ee_gain_pct": 100.0 * float(np.min(rel_gains)),
                "max_rel_ee_gain_pct": 100.0 * float(np.max(rel_gains)),
                "mean_abs_ee_diff_mb_per_j": float(np.mean(raw_diffs)),
                "hyst_higher_ee_points": wins_hyst,
            }
        )
    comp_rows.sort(key=lambda r: float(r["mean_rel_ee_gain_pct"]))
    selected_best_overall = str(comp_rows[0]["comparator"])
    primary_comp = locked_primary_comparator or selected_best_overall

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
    # 2. Primary Paired EE Tests (Holm-corrected per (proposed, comparator) family over m unique pts)
    # -------------------------------------------------------------------------
    ee_comparators = []
    for c in [primary_comp, *ALWAYS_INCLUDE_COMPARATORS]:
        if c not in ee_comparators:
            ee_comparators.append(c)

    primary_ee_rows: list[dict[str, object]] = []
    for prop_ctrl in ("Proposed-Hyst", "Proposed-QL"):
        for comp_ctrl in ee_comparators:
            fam_rows: list[dict[str, object]] = []
            for pkey in unique_keys:
                a, b = _extract_paired_arrays(lookup, pkey, prop_ctrl, comp_ctrl, "ee_mbits_per_j")
                st = paired_test_stats(a, b)
                fam_rows.append(
                    {
                        "point_id": key_to_label[pkey],
                        "lighting_mode": pkey[0],
                        "blockage_level": pkey[1],
                        "orientation_mode": pkey[2],
                        "mobility_mode": pkey[3],
                        "speed_mps": pkey[4],
                        "n_ues": pkey[5],
                        "proposed": prop_ctrl,
                        "comparator": comp_ctrl,
                        **st,
                    }
                )
            p_adj = holm_bonferroni([float(r["p_raw"]) for r in fam_rows])
            for r, pa in zip(fam_rows, p_adj):
                r["p_holm"] = pa
                r["sig_holm_05"] = bool(pa < ALPHA)
            primary_ee_rows.extend(fam_rows)

    primary_cols = [
        "point_id",
        "lighting_mode",
        "blockage_level",
        "orientation_mode",
        "mobility_mode",
        "speed_mps",
        "n_ues",
        "proposed",
        "comparator",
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
        "sig_holm_05",
    ]
    _write_csv(stats_dir / "paired_primary_ee.csv", primary_cols, primary_ee_rows)

    # -------------------------------------------------------------------------
    # 3. Secondary Metrics Paired Tests (Outage, P5, HO/s, Flips/min)
    # -------------------------------------------------------------------------
    sec_metrics = ["outage_pct", "p5_throughput_mbps", "ho_per_s", "flips_per_min"]
    secondary_rows: list[dict[str, object]] = []
    for metric in sec_metrics:
        for prop_ctrl in ("Proposed-Hyst", "Proposed-QL"):
            for comp_ctrl in ee_comparators:
                fam_rows = []
                for pkey in unique_keys:
                    a, b = _extract_paired_arrays(lookup, pkey, prop_ctrl, comp_ctrl, metric)
                    st = paired_test_stats(a, b)
                    fam_rows.append(
                        {
                            "metric": metric,
                            "point_id": key_to_label[pkey],
                            "proposed": prop_ctrl,
                            "comparator": comp_ctrl,
                            **st,
                        }
                    )
                p_adj = holm_bonferroni([float(r["p_raw"]) for r in fam_rows])
                for r, pa in zip(fam_rows, p_adj):
                    r["p_holm"] = pa
                    r["sig_holm_05"] = bool(pa < ALPHA)
                secondary_rows.extend(fam_rows)

    sec_cols = [
        "metric",
        "point_id",
        "proposed",
        "comparator",
        "n_seeds",
        "mean_a",
        "mean_b",
        "diff_mean",
        "diff_ci95_hw",
        "rel_diff_pct",
        "t_stat",
        "p_raw",
        "p_holm",
        "p_wilcoxon",
        "sig_holm_05",
    ]
    _write_csv(stats_dir / "paired_secondary_metrics.csv", sec_cols, secondary_rows)

    # -------------------------------------------------------------------------
    # 4. Paired TOST Equivalence: Proposed-QL vs. Proposed-Hyst (+/- 3.0% EE)
    # -------------------------------------------------------------------------
    tost_rows: list[dict[str, object]] = []
    for pkey in unique_keys:
        a, b = _extract_paired_arrays(lookup, pkey, "Proposed-QL", "Proposed-Hyst", "ee_mbits_per_j")
        tr = paired_tost_relative(a, b, margin=tost_margin, alpha=ALPHA)
        tost_rows.append(
            {
                "point_id": key_to_label[pkey],
                "lighting_mode": pkey[0],
                "blockage_level": pkey[1],
                "n_ues": pkey[5],
                "ee_ql_mean": float(np.mean(a)),
                "ee_hyst_mean": float(np.mean(b)),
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
        "ee_hyst_mean",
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
    _write_csv(stats_dir / "tost_hyst_vs_ql.csv", tost_cols, tost_rows)

    # -------------------------------------------------------------------------
    # 5. Mechanism Attribution Table (Paired 95% CIs across 27 unique points)
    # -------------------------------------------------------------------------
    contrasts = [
        ("Association_Gain", "Always-On (+Prop. Assoc)", "Always-On"),
        ("Pure_AP_Sleep_Gain", "Proposed-Hyst", "Always-On (+Prop. Assoc)"),
        ("Pure_Sleep_Guards_Effect", "Proposed-Hyst", "Blockage-Blind (full-cap, +Prop. Assoc)"),
        ("HalfCap_Confound", "Blockage-Blind (full-cap)", "Blockage-Blind (half-cap)"),
        ("Hyst_vs_GuardedGreedy", "Proposed-Hyst", "Greedy-EE (+Prop. Assoc + Guards)"),
        ("Hyst_vs_BlkBlindFull", "Proposed-Hyst", "Blockage-Blind (full-cap)"),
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
    # 6. Audit-Ready Verified Claims Markdown Sheet
    # -------------------------------------------------------------------------
    lines: list[str] = [
        f"# Week 6 Verified Statistical Claims Sheet (`{in_dir.as_posix()}`)",
        "",
        f"- **Unique physical operating points analyzed:** `{len(unique_keys)}` (deduplicated from 31 sweep slots; cross-sweep duplicate CRN identity verified).",
        f"- **Strongest raw-EE baseline by scale-invariant mean relative EE gain ($G_{{rel}}$):** `{selected_best_overall}`.",
        f"- **Primary comparator evaluated:** `{primary_comp}` (alongside `Greedy-EE (+Prop. Assoc + Guards)` and `Always-On (+Prop. Assoc)`).",
        f"- **Multiple-testing correction:** Holm-Bonferroni across $m = {len(unique_keys)}$ unique operating points ($\\alpha = {ALPHA}$).",
        "",
        "## 1. Scale-Invariant Comparator Ranking (27 Unique Operating Points)",
        "",
        "| Comparator | Mean Rel. EE Gain of Hyst (%) | Median (%) | Min (%) | Max (%) | Hyst > Comp. (pts) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in comp_rows:
        lines.append(
            f"| `{r['comparator']}` | {float(r['mean_rel_ee_gain_pct']):+.2f}% | "
            f"{float(r['median_rel_ee_gain_pct']):+.2f}% | {float(r['min_rel_ee_gain_pct']):+.2f}% | "
            f"{float(r['max_rel_ee_gain_pct']):+.2f}% | {int(r['hyst_higher_ee_points'])}/{int(r['n_unique_points'])} |"
        )

    lines.extend(["", "## 2. Paired EE & Secondary Metric Summary (Holm-Corrected, $m = 27$)", ""])
    for comp_ctrl in ee_comparators:
        sub_ee = [
            r for r in primary_ee_rows
            if r["proposed"] == "Proposed-Hyst" and r["comparator"] == comp_ctrl
        ]
        n_sig_pos = sum(1 for r in sub_ee if r["sig_holm_05"] and float(r["diff_mean"]) > 0)
        n_sig_neg = sum(1 for r in sub_ee if r["sig_holm_05"] and float(r["diff_mean"]) < 0)
        rel_vals = [float(r["rel_diff_pct"]) for r in sub_ee]

        sub_out = [
            r for r in secondary_rows
            if r["metric"] == "outage_pct" and r["proposed"] == "Proposed-Hyst" and r["comparator"] == comp_ctrl
        ]
        out_diffs = [float(r["diff_mean"]) for r in sub_out]
        n_out_better = sum(1 for r in sub_out if r["sig_holm_05"] and float(r["diff_mean"]) < 0)
        n_out_worse = sum(1 for r in sub_out if r["sig_holm_05"] and float(r["diff_mean"]) > 0)

        sub_flips = [
            r for r in secondary_rows
            if r["metric"] == "flips_per_min" and r["proposed"] == "Proposed-Hyst" and r["comparator"] == comp_ctrl
        ]
        flip_rels = [float(r["rel_diff_pct"]) for r in sub_flips if float(r["mean_b"]) > 0]
        flip_summary = (
            f"{min(flip_rels):+.1f}% to {max(flip_rels):+.1f}%"
            if flip_rels
            else "N/A (0 baseline flips)"
        )

        lines.append(f"### `Proposed-Hyst` vs. `{comp_ctrl}`")
        lines.append(
            f"- **System EE:** rel. diff range `{min(rel_vals):+.2f}%` to `{max(rel_vals):+.2f}%` "
            f"(mean `{np.mean(rel_vals):+.2f}%`); Holm-significant higher: `{n_sig_pos}/{len(sub_ee)}`, "
            f"Holm-significant lower: `{n_sig_neg}/{len(sub_ee)}`."
        )
        lines.append(
            f"- **Outage (%):** diff range `{min(out_diffs):+.2f}` to `{max(out_diffs):+.2f}` pp "
            f"(Holm-sig lower outage: `{n_out_better}/{len(sub_out)}`, Holm-sig higher outage: `{n_out_worse}/{len(sub_out)}`)."
        )
        lines.append(f"- **Sleep-Flip Rate:** rel. diff range `{flip_summary}`.")
        lines.append("")

    n_eq = sum(1 for r in tost_rows if r["equivalent"])
    rel_tost = [float(r["rel_mean_pct"]) for r in tost_rows]
    lines.extend(
        [
            f"## 3. Paired TOST Equivalence: `Proposed-QL` vs. `Proposed-Hyst` (`±{100.0 * tost_margin:.1f}%` EE Margin)",
            "",
            f"- **Points clearing TOST equivalence ($p_{{\\text{{TOST}}}} < 0.05$):** `{n_eq}/{len(tost_rows)}`.",
            f"- **Relative EE difference (`QL` vs. `Hyst`):** `{min(rel_tost):+.2f}%` to `{max(rel_tost):+.2f}%` (mean `{np.mean(rel_tost):+.2f}%`).",
        ]
    )
    non_eq = [r for r in tost_rows if not r["equivalent"]]
    if non_eq:
        lines.append("- **Points NOT clearing TOST equivalence (do not claim tied/equivalent):**")
        for r in non_eq:
            lines.append(
                f"  - `{r['point_id']}`: rel={float(r['rel_mean_pct']):+.2f}% "
                f"(90% CI [{float(r['rel_ci90_low_pct']):+.2f}%, {float(r['rel_ci90_high_pct']):+.2f}%], p_tost={float(r['p_tost']):.4g})"
            )

    (stats_dir / "week6_verified_claims.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    return {
        "n_unique_points": len(unique_keys),
        "selected_best_overall": selected_best_overall,
        "primary_comparator": primary_comp,
        "tost_equivalent_points": n_eq,
        "stats_dir": str(stats_dir),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Week 6 Hardened Paired Statistical Analysis (deduplicated 27 unique points)."
    )
    parser.add_argument(
        "--in-dir",
        type=str,
        default="outputs/week6_dev",
        help="Input directory containing raw/week6_*_raw.csv.",
    )
    parser.add_argument(
        "--primary-comparator",
        type=str,
        default=None,
        help="Optional pre-registered primary comparator override (default: dev-selected smallest G_rel).",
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
    res = run_analysis(
        in_dir=Path(args.in_dir),
        locked_primary_comparator=args.primary_comparator,
        tost_margin=args.tost_margin,
    )
    print(
        f"Stats complete: unique_points={res['n_unique_points']}, "
        f"best_overall={res['selected_best_overall']}, "
        f"primary={res['primary_comparator']}, "
        f"TOST_eq={res['tost_equivalent_points']}/{res['n_unique_points']}, "
        f"dir={res['stats_dir']}"
    )


if __name__ == "__main__":
    main()
