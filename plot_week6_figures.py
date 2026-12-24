"""
plot_week6_figures.py
IEEE Transactions single- and double-column camera-ready vector figure generator
for Week 6 Pre-Freeze -> v0.6.2-code-frozen (and locked test seeds 300-314).

Reads EXCLUSIVELY from CSV and JSON manifest files in {out_dir}/ (zero simulator execution):
  - {out_dir}/week6_run_manifest.json (automatic partition, seed range & git tag stamp)
  - {out_dir}/summary/week6_*_summary.csv
  - {out_dir}/stats/primary_holm_M216.csv
  - {out_dir}/diagnostics/diag_switching_cost.csv
  - {out_dir}/diagnostics/diag_breakeven.csv

Generates 6 publication-grade figures (both embedded-TrueType vector .pdf and
600 dpi .png) into {fig_dir} (default: {out_dir}/figures/):
  1. fig1_ee_vs_lighting.{pdf,png}          [IEEE double-col 7.15 x 3.95 in]
  2. fig2_ee_flip_tradeoff.{pdf,png}        [IEEE double-col 7.15 x 3.65 in]
  3. fig3_outage_p5_sweeps.{pdf,png}        [IEEE double-col 7.15 x 5.10 in]
  4. fig4_holm_heatmap.{pdf,png}            [IEEE double-col 7.15 x 3.75 in]
  5. fig5_appendix_switching_cost.{pdf,png} [IEEE single-col 3.50 x 5.30 in]
  6. fig6_outage_causes.{pdf,png}           [IEEE double-col 7.15 x 5.35 in]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from analyze_week6_stats import FROZEN_DEDUP_MAPPING, PRIMARY_HYPOTHESES


# =============================================================================
# GLOBAL IEEE PUBLICATION STYLE & SINGLE SHARED CONTROLLER NAME MAP (FIX 4)
# =============================================================================

CONTROLLERS: list[str] = [
    "Always-On",
    "Always-On (+Prop. Assoc)",
    "Random-Sleep",
    "Blockage-Blind (half-cap)",
    "Blockage-Blind (full-cap)",
    "Blockage-Blind (full-cap, +Prop. Assoc)",
    "Greedy-EE",
    "Greedy-EE (+Prop. Assoc + Guards)",
    "Proposed-Hyst",
    "Proposed-QL",
]

# Single canonical display-name map shared across ALL 6 figures (no plain "Proposed-QL").
CONTROLLER_DISPLAY_NAME: dict[str, str] = {
    "Always-On":                              "Always-On",
    "Always-On (+Prop. Assoc)":               "Always-On (+PA)",
    "Random-Sleep":                           "Random-Sleep",
    "Blockage-Blind (half-cap)":              "BB (half-cap)",
    "Blockage-Blind (full-cap)":              "BB (full-cap)",
    "Blockage-Blind (full-cap, +Prop. Assoc)": "BB (full-cap, +PA)",
    "Greedy-EE":                              "Greedy-EE",
    "Greedy-EE (+Prop. Assoc + Guards)":      "Greedy-EE (+PA+G)",
    "Proposed-Hyst":                          "Proposed-Hyst",
    "Proposed-QL":                            "Proposed-QL (Guard)",
    "Proposed-QL (Guard=ON)":                 "Proposed-QL (Guard)",
    "Proposed-QL (No Guard)":                 "Proposed-QL (No Guard)",
}

CONTROLLER_STYLE: dict[str, dict[str, object]] = {
    "Always-On":                              {"color": "#74add1", "marker": "o", "linestyle": ":",  "linewidth": 1.15, "markersize": 3.8, "zorder": 3},
    "Always-On (+Prop. Assoc)":               {"color": "#1f77b4", "marker": "v", "linestyle": "-",  "linewidth": 1.35, "markersize": 4.0, "zorder": 4},
    "Random-Sleep":                           {"color": "#969696", "marker": "x", "linestyle": ":",  "linewidth": 1.10, "markersize": 4.2, "zorder": 2},
    "Blockage-Blind (half-cap)":              {"color": "#fdb863", "marker": "s", "linestyle": ":",  "linewidth": 1.15, "markersize": 3.7, "zorder": 3},
    "Blockage-Blind (full-cap)":              {"color": "#e66101", "marker": "s", "linestyle": "--", "linewidth": 1.30, "markersize": 3.9, "zorder": 4},
    "Blockage-Blind (full-cap, +Prop. Assoc)": {"color": "#b2182b", "marker": "P", "linestyle": "-.", "linewidth": 1.50, "markersize": 4.5, "zorder": 5},
    "Greedy-EE":                              {"color": "#66c2a5", "marker": "^", "linestyle": ":",  "linewidth": 1.20, "markersize": 4.0, "zorder": 3},
    "Greedy-EE (+Prop. Assoc + Guards)":      {"color": "#1b7837", "marker": "^", "linestyle": "-.", "linewidth": 1.45, "markersize": 4.2, "zorder": 5},
    "Proposed-Hyst":                          {"color": "#542788", "marker": "D", "linestyle": "-",  "linewidth": 1.85, "markersize": 4.2, "zorder": 6},
    "Proposed-QL":                            {"color": "#e7298a", "marker": "*", "linestyle": "--", "linewidth": 1.65, "markersize": 5.6, "zorder": 7},
    "Proposed-QL (Guard=ON)":                 {"color": "#e7298a", "marker": "*", "linestyle": "--", "linewidth": 1.50, "markersize": 5.3, "zorder": 7},
    "Proposed-QL (No Guard)":                 {"color": "#7f7f7f", "marker": "X", "linestyle": ":",  "linewidth": 1.25, "markersize": 4.3, "zorder": 4},
}

# Fixed stacking order and unified colorblind-safe palette for Fig. 6 (Fix 6)
OUTAGE_CAUSE_SPECS: list[tuple[str, str, str]] = [
    ("outage_hho_pct_mean",            "HHO",       "#3182bd"),
    ("outage_vho_pct_mean",            "VHO",       "#e6550d"),
    ("outage_wakeup_pct_mean",         "Wake",      "#756bb1"),
    ("outage_lifi_link_loss_pct_mean", "LiFi Link", "#31a354"),
    ("outage_wifi_cap_pct_mean",       "Wi-Fi Cap", "#fdae6b"),
    ("outage_lifi_cap_pct_mean",       "LiFi Cap",  "#969696"),
]

IEEE_DOUBLE_W = 7.15  # 181.6 mm IEEE Transactions two-column width
IEEE_SINGLE_W = 3.50  # 88.9 mm IEEE Transactions single-column width
BAR_EDGE_COLOR = "#222222"
BAR_EDGE_WIDTH = 0.45


def display_name(ctrl: str) -> str:
    """Return canonical display name from CONTROLLER_DISPLAY_NAME."""
    return CONTROLLER_DISPLAY_NAME.get(ctrl, ctrl)


def configure_ieee_style() -> None:
    """Configure Matplotlib rcParams for camera-ready IEEE Transactions figures."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.0,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.5,
            "legend.fontsize": 6.6,
            "xtick.labelsize": 7.1,
            "ytick.labelsize": 7.1,
            "axes.unicode_minus": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.axisbelow": True,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "grid.linewidth": 0.45,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "errorbar.capsize": 2.0,
        }
    )


# =============================================================================
# AUTOMATIC MANIFEST PROVENANCE LABEL (FIX 1 — NEVER HARD-CODED)
# =============================================================================

def build_manifest_tag(
    out_dir: Path,
    manifest_override: Path | None = None,
    fallback_n_seeds: int = 0,
) -> str:
    """
    Build automatic partition + seed-range + git-tag provenance label from
    {out_dir}/week6_run_manifest.json (or {out_dir}/diagnostics/diagnostics_manifest.json).
    Example: 'Dev seeds 200–214 (n=15) | commit 0a02060' or
             'Test seeds 300–314 (n=15) | v0.6.2-code-frozen'.
    """
    candidates: list[Path] = []
    if manifest_override is not None:
        candidates.append(manifest_override)
    candidates.extend(
        [
            out_dir / "week6_run_manifest.json",
            out_dir / "diagnostics" / "diagnostics_manifest.json",
        ]
    )
    data: dict[str, object] | None = None
    for path in candidates:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                break
            except (OSError, json.JSONDecodeError):
                continue

    if data is None:
        n = int(fallback_n_seeds)
        return f"n={n} seeds | manifest unavailable"

    part_raw = str(data.get("partition", "")).strip().lower()
    part_label = {"dev": "Dev", "test": "Test", "smoke": "Smoke"}.get(
        part_raw, part_raw.capitalize() if part_raw else "Run"
    )
    seeds_raw = data.get("seeds", [])
    seeds = sorted(int(s) for s in seeds_raw) if isinstance(seeds_raw, list) and seeds_raw else []
    n_seeds = len(seeds) if seeds else int(fallback_n_seeds)
    if not seeds:
        seed_part = f"{part_label} (n={n_seeds})"
    elif len(seeds) == 1:
        seed_part = f"{part_label} seed {seeds[0]} (n=1)"
    elif seeds == list(range(seeds[0], seeds[-1] + 1)):
        seed_part = f"{part_label} seeds {seeds[0]}–{seeds[-1]} (n={n_seeds})"
    else:
        seed_part = f"{part_label} seeds {seeds[0]}..{seeds[-1]} (n={n_seeds})"

    git_tag = str(data.get("git_tag", "") or "").strip()
    git_commit = str(data.get("git_commit", "") or "").strip()
    if git_tag:
        git_part = git_tag
    elif git_commit and git_commit != "unknown":
        git_part = f"untagged ({git_commit})"
    else:
        git_part = "untagged"

    return f"{seed_part} | {git_part}"


def _add_provenance_corner_tag(fig: plt.Figure, provenance_tag: str, y: float = 0.006) -> None:
    """Place automatic manifest partition & git-tag stamp unobtrusively at bottom-right."""
    fig.text(
        0.992,
        y,
        provenance_tag,
        ha="right",
        va="bottom",
        fontsize=5.6,
        color="#555555",
        fontstyle="italic",
    )


def _load_summary_csv(path: Path) -> list[dict[str, object]]:
    """Load a Week 6 summary CSV into typed dictionaries."""
    str_cols = {
        "sweep",
        "setting_label",
        "lighting_mode",
        "blockage_level",
        "orientation_mode",
        "mobility_mode",
        "controller",
    }
    int_cols = {"n_ues", "n_seeds"}
    rows: list[dict[str, object]] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            parsed: dict[str, object] = {}
            for k, v in rec.items():
                if k in str_cols:
                    parsed[k] = v
                elif k in int_cols:
                    parsed[k] = int(round(float(v)))
                else:
                    parsed[k] = float(v)
            rows.append(parsed)
    return rows


def _index_summary(rows: list[dict[str, object]]) -> dict[tuple[str, str], dict[str, object]]:
    return {(str(r["setting_label"]), str(r["controller"])): r for r in rows}


def _save_figure(fig: plt.Figure, fig_dir: Path, stem: str) -> list[Path]:
    """Save figure at exact IEEE dimensions as vector PDF + 600 dpi PNG."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = fig_dir / f"{stem}.pdf"
    png_path = fig_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=600)
    plt.close(fig)
    return [pdf_path, png_path]


# =============================================================================
# FIGURE 1: EE VS. AMBIENT LIGHTING & NIGHTTIME POWER DECOMPOSITION (DOUBLE-COL)
# =============================================================================

def plot_fig1_ee_vs_lighting(
    summary_path: Path,
    fig_dir: Path,
    provenance_tag: str,
    no_suptitle: bool = False,
) -> list[Path]:
    rows = _load_summary_csv(summary_path)
    idx = _index_summary(rows)
    present_ctrls = [c for c in CONTROLLERS if ("daylight", c) in idx]

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(IEEE_DOUBLE_W, 3.95),
        gridspec_kw={"width_ratios": [1.30, 1.0]},
        layout="constrained",
    )
    ax_a.set_axisbelow(True)
    ax_b.set_axisbelow(True)

    # (a) Grouped bars: EE vs. Lighting Mode (all 10 controllers, 95% CI)
    modes = ["daylight", "partial_dimming", "nighttime"]
    mode_labels = ["Daylight\n(0 W LED)", "Partial Dim.\n(72 W LED)", "Nighttime\n(144 W LED)"]
    xm = np.arange(len(modes), dtype=float)
    n_c = len(present_ctrls)
    bw = 0.80 / max(n_c, 1)

    ee_max = 0.0
    for c_i, ctrl in enumerate(present_ctrls):
        st = CONTROLLER_STYLE[ctrl]
        means = [float(idx[(m, ctrl)]["ee_mbits_per_j_mean"]) for m in modes]
        hws = [float(idx[(m, ctrl)]["ee_mbits_per_j_ci95_hw"]) for m in modes]
        ee_max = max(ee_max, max(m + h for m, h in zip(means, hws)))
        offset = (c_i - (n_c - 1) / 2.0) * bw
        hatch = "///" if ctrl == "Proposed-Hyst" else None
        ax_a.bar(
            xm + offset,
            means,
            bw,
            yerr=hws,
            capsize=1.4,
            error_kw=dict(ecolor="#222222", lw=0.55),
            color=str(st["color"]),
            edgecolor=BAR_EDGE_COLOR,
            linewidth=BAR_EDGE_WIDTH,
            hatch=hatch,
            label=display_name(ctrl),
        )
    ax_a.set_ylim(0.0, max(ee_max * 1.14, 18.5))
    ax_a.set_xticks(xm)
    ax_a.set_xticklabels(mode_labels)
    ax_a.set_ylabel("System EE (Mbits/J)")
    ax_a.set_title("(a) System EE vs. Ambient Lighting (All 10 Controllers)")
    ax_a.grid(True, axis="y")
    ax_a.grid(False, axis="x")

    # (b) Horizontal stacked bar chart: Nighttime Power Breakdown & LED Share %
    y_pos = np.arange(n_c, dtype=float)
    p_illum = np.array([float(idx[("nighttime", c)]["p_illum_avg_w_mean"]) for c in present_ctrls])
    p_comm = np.array([float(idx[("nighttime", c)]["p_comm_avg_w_mean"]) for c in present_ctrls])
    p_trans = np.array([float(idx[("nighttime", c)]["p_trans_avg_w_mean"]) for c in present_ctrls])
    p_total = np.array([float(idx[("nighttime", c)]["p_total_avg_w_mean"]) for c in present_ctrls])
    p_rem = np.maximum(0.0, p_total - p_illum - p_comm - p_trans)
    illum_share = [float(idx[("nighttime", c)]["illum_power_share_pct_mean"]) for c in present_ctrls]

    bh = 0.66
    b1 = ax_b.barh(y_pos, p_illum, bh, color="#f6ad55", edgecolor=BAR_EDGE_COLOR, lw=BAR_EDGE_WIDTH, label="LED Illum.")
    b2 = ax_b.barh(y_pos, p_comm, bh, left=p_illum, color="#4299e1", edgecolor=BAR_EDGE_COLOR, lw=BAR_EDGE_WIDTH, label="LiFi Comm.")
    b3 = ax_b.barh(y_pos, p_trans, bh, left=p_illum + p_comm, color="#e53e3e", edgecolor=BAR_EDGE_COLOR, lw=BAR_EDGE_WIDTH, label="Trans.")
    b4 = ax_b.barh(y_pos, p_rem, bh, left=p_illum + p_comm + p_trans, color="#a0aec0", edgecolor=BAR_EDGE_COLOR, lw=BAR_EDGE_WIDTH, label="Wi-Fi+BH+UE")

    max_p = float(np.max(p_total)) if p_total.size else 250.0
    ax_b.set_xlim(0.0, max_p * 1.24)
    for yi, ptot, sh in zip(y_pos, p_total, illum_share):
        ax_b.text(
            ptot + max_p * 0.015,
            yi,
            f"{sh:.1f}%",
            va="center",
            ha="left",
            fontsize=6.3,
            fontweight="bold",
            color="#1a202c",
        )
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([display_name(c) for c in present_ctrls], fontsize=6.4)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Avg. Power Consumption (W)")
    ax_b.set_title("(b) Nighttime Power Breakdown (LED Share %)")
    ax_b.grid(True, axis="x")
    ax_b.grid(False, axis="y")
    ax_b.legend(
        handles=[b1, b2, b3, b4],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.34),
        ncol=4,
        fontsize=6.0,
        frameon=True,
        framealpha=0.95,
        edgecolor="#bbbbbb",
        fancybox=False,
        handlelength=1.0,
        columnspacing=0.60,
        borderpad=0.24,
    )

    handles = [
        Patch(
            facecolor=str(CONTROLLER_STYLE[c]["color"]),
            edgecolor=BAR_EDGE_COLOR,
            linewidth=BAR_EDGE_WIDTH,
            hatch="///" if c == "Proposed-Hyst" else None,
            label=display_name(c),
        )
        for c in present_ctrls
    ]
    engine = fig.get_layout_engine()
    if no_suptitle:
        if engine is not None:
            engine.set(rect=(0.0, 0.030, 1.0, 0.860))
        legend_y = 0.985
    else:
        if engine is not None:
            engine.set(rect=(0.0, 0.030, 1.0, 0.815))
        fig.suptitle(
            "System Energy Efficiency vs. Ambient Lighting & Decoupled Power (10 UEs, 95% CI)",
            y=0.988,
            fontsize=8.6,
            fontweight="bold",
        )
        legend_y = 0.942

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, legend_y),
        ncol=5,
        fontsize=6.1,
        frameon=True,
        framealpha=0.96,
        edgecolor="#bbbbbb",
        fancybox=False,
        handlelength=1.25,
        columnspacing=0.70,
        borderpad=0.26,
    )
    _add_provenance_corner_tag(fig, provenance_tag)
    return _save_figure(fig, fig_dir, "fig1_ee_vs_lighting")


# =============================================================================
# FIGURE 2: EE-FLIP TRADE-OFF SCATTER ACROSS 27 DEDUPLICATED POINTS (DOUBLE-COL)
# =============================================================================

def _load_27_point_summary_lookup(
    summary_dir: Path,
) -> tuple[list[dict[str, object]], dict[tuple[str, str], dict[str, object]], int]:
    """Load summary CSVs across sweeps and index exact 27 deduplicated operating points."""
    phys_to_row: dict[tuple[tuple[object, ...], str], dict[str, object]] = {}
    n_seeds = 0
    for s_name in ("lighting", "blockage", "mobility_orient", "mobility_mode", "density"):
        p = summary_dir / f"week6_{s_name}_summary.csv"
        if not p.is_file():
            continue
        for r in _load_summary_csv(p):
            n_seeds = max(n_seeds, int(r["n_seeds"]))
            pkey = (
                str(r["lighting_mode"]),
                str(r["blockage_level"]),
                str(r["orientation_mode"]),
                str(r["mobility_mode"]),
                round(float(r["speed_mps"]), 6),
                int(r["n_ues"]),
            )
            phys_to_row[(pkey, str(r["controller"]))] = r

    pts: list[dict[str, object]] = []
    pt_lookup: dict[tuple[str, str], dict[str, object]] = {}
    for entry in FROZEN_DEDUP_MAPPING:
        k_list = entry["key"]
        pkey = (
            str(k_list[0]),
            str(k_list[1]),
            str(k_list[2]),
            str(k_list[3]),
            round(float(k_list[4]), 6),
            int(k_list[5]),
        )
        pid = str(entry["point_id"])
        if (pkey, "Proposed-Hyst") in phys_to_row:
            pts.append(entry)
            for c in CONTROLLERS:
                if (pkey, c) in phys_to_row:
                    pt_lookup[(pid, c)] = phys_to_row[(pkey, c)]
    return pts, pt_lookup, n_seeds


def plot_fig2_ee_flip_tradeoff(
    summary_dir: Path,
    fig_dir: Path,
    provenance_tag: str,
    holm_csv_path: Path | None = None,
    no_suptitle: bool = False,
) -> list[Path]:
    pts, pt_lookup, _ = _load_27_point_summary_lookup(summary_dir)
    if not pts:
        return []

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(IEEE_DOUBLE_W, 3.65),
        layout="constrained",
    )
    ax_a.set_axisbelow(True)
    ax_b.set_axisbelow(True)

    c_prim = "Proposed-Hyst"
    c_bbpa = "Blockage-Blind (full-cap, +Prop. Assoc)"
    c_grdg = "Greedy-EE (+Prop. Assoc + Guards)"

    # (a) Absolute space: Flips/min vs. System EE across all 27 points
    for entry in pts:
        pid = str(entry["point_id"])
        r_p = pt_lookup[(pid, c_prim)]
        r_b = pt_lookup[(pid, c_bbpa)]
        ax_a.plot(
            [float(r_b["flips_per_min_mean"]), float(r_p["flips_per_min_mean"])],
            [float(r_b["ee_mbits_per_j_mean"]), float(r_p["ee_mbits_per_j_mean"])],
            color="#cccccc",
            linewidth=0.6,
            zorder=1,
        )

    n_day = 0
    n_ngt = 0
    for ctrl in (c_bbpa, c_grdg, c_prim):
        st = CONTROLLER_STYLE[ctrl]
        x_day, y_day, x_ngt, y_ngt = [], [], [], []
        for entry in pts:
            pid = str(entry["point_id"])
            r = pt_lookup[(pid, ctrl)]
            if str(r["lighting_mode"]) == "nighttime":
                x_ngt.append(float(r["flips_per_min_mean"]))
                y_ngt.append(float(r["ee_mbits_per_j_mean"]))
            else:
                x_day.append(float(r["flips_per_min_mean"]))
                y_day.append(float(r["ee_mbits_per_j_mean"]))
        if ctrl == c_prim:
            n_day, n_ngt = len(x_day), len(x_ngt)
        ax_a.scatter(
            x_day,
            y_day,
            s=28 if ctrl == c_prim else 24,
            color=str(st["color"]),
            marker=str(st["marker"]),
            edgecolor="#222222",
            linewidth=0.45,
            zorder=int(st["zorder"]),
        )
        ax_a.scatter(
            x_ngt,
            y_ngt,
            s=26 if ctrl == c_prim else 22,
            facecolors="white",
            edgecolors=str(st["color"]),
            marker=str(st["marker"]),
            linewidth=1.0,
            zorder=int(st["zorder"]),
        )

    ax_a.set_xlabel("AP Sleep-State Flip Rate (flips/min)")
    ax_a.set_ylabel("System EE (Mbits/J)")
    ax_a.set_title(f"(a) Absolute EE vs. Flips ({len(pts)} Unique Points)")
    ax_a.set_xlim(30.0, 855.0)
    ax_a.set_ylim(1.5, 25.8)
    ax_a.annotate(
        "Better (↑EE, ↓Flips)",
        xy=(82.0, 24.3),
        xytext=(310.0, 24.3),
        fontsize=6.5,
        fontweight="bold",
        color="#222222",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#222222", lw=0.95),
    )
    ax_a.text(
        0.97,
        0.04,
        f"Filled: Daylight/Dimmed ({n_day} pts)\nHollow: Nighttime ({n_ngt} pts)\n"
        f"Gray links: {display_name(c_bbpa)} → {display_name(c_prim)}",
        transform=ax_a.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.7,
        bbox=dict(boxstyle="square,pad=0.24", facecolor="#ffffff", edgecolor="#bbbbbb", lw=0.55, alpha=0.94),
    )

    # (b) Relative paired trade-off: Proposed-Hyst vs. BB (full-cap, +PA) & Greedy-EE (+PA+G)
    ax_b.axhspan(0.0, 14.0, xmin=0.0, xmax=1.0, color="#edf7ed", alpha=0.72, zorder=0)
    ax_b.axhline(0.0, color="#333333", linestyle="--", linewidth=0.75, zorder=2)

    rel_stats: dict[str, tuple[list[float], list[float]]] = {}
    for comp in (c_grdg, c_bbpa):
        st = CONTROLLER_STYLE[comp]
        d_fl, d_ee = [], []
        for entry in pts:
            pid = str(entry["point_id"])
            rp = pt_lookup[(pid, c_prim)]
            rc = pt_lookup[(pid, comp)]
            fl_p, fl_c = float(rp["flips_per_min_mean"]), float(rc["flips_per_min_mean"])
            ee_p, ee_c = float(rp["ee_mbits_per_j_mean"]), float(rc["ee_mbits_per_j_mean"])
            d_fl.append(100.0 * (fl_p - fl_c) / fl_c if fl_c > 0 else 0.0)
            d_ee.append(100.0 * (ee_p - ee_c) / ee_c if ee_c > 0 else 0.0)
        rel_stats[comp] = (d_fl, d_ee)
        ax_b.scatter(
            d_fl,
            d_ee,
            s=28,
            color=str(st["color"]),
            marker=str(st["marker"]),
            edgecolor="#222222",
            linewidth=0.45,
            zorder=5,
        )

    # Fix 2: compute BOTH point-estimate count and P4 Holm-significant count from primary_holm_M216.csv
    g_fl, g_ee = rel_stats[c_grdg]
    b_fl, b_ee = rel_stats[c_bbpa]
    n_winwin = sum(1 for df, de in zip(g_fl, g_ee) if df < 0.0 and de > 0.0)
    p4_banner = f"vs. {display_name(c_grdg)}: {n_winwin}/{len(pts)} point estimates"
    if holm_csv_path is not None and holm_csv_path.is_file():
        with holm_csv_path.open("r", newline="", encoding="utf-8") as f:
            p4_rows = [r for r in csv.DictReader(f) if str(r["claim_id"]).strip() == "P4"]
        if p4_rows:
            n_p4_pass = sum(1 for r in p4_rows if str(r["decision"]).strip().upper() == "PASS")
            p4_banner = (
                f"{n_winwin}/{len(pts)} point estimates; "
                f"{n_p4_pass}/{len(p4_rows)} Holm-significant (P4)"
            )

    ee_lo, ee_hi = min(b_ee), max(b_ee)
    fl_lo, fl_hi = min(b_fl), max(b_fl)

    ax_b.set_xlim(-79.0, -30.0)
    ax_b.set_ylim(-35.5, 13.0)
    ax_b.set_xlabel(f"Relative Flip Change of {display_name(c_prim)} (%)")
    ax_b.set_ylabel(f"Relative EE Change of {display_name(c_prim)} (%)")
    ax_b.set_title(f"(b) Paired Relative Trade-Off (All {len(pts)} Points)")
    ax_b.text(
        -77.2,
        11.6,
        p4_banner,
        fontsize=6.1,
        fontweight="bold",
        color="#1b5e20",
        ha="left",
        va="top",
    )
    ax_b.text(
        -77.2,
        -34.2,
        f"Nominal 1× vs. {display_name(c_bbpa)}: {ee_hi:+.1f}% to {ee_lo:+.1f}% EE\n"
        f"for {fl_hi:+.1f}% to {fl_lo:+.1f}% AP flips (see Fig. 5 for break-even k*)",
        fontsize=5.7,
        color="#7f1d1d",
        ha="left",
        va="bottom",
        bbox=dict(boxstyle="square,pad=0.22", facecolor="#ffffff", edgecolor="#e2b4b4", lw=0.55, alpha=0.94),
    )

    leg_handles = [
        Line2D([0], [0], marker=str(CONTROLLER_STYLE[c_prim]["marker"]), color="none",
               markerfacecolor=str(CONTROLLER_STYLE[c_prim]["color"]), markeredgecolor="#222222",
               markeredgewidth=0.45, markersize=5.4, label=f"{display_name(c_prim)} (Primary)"),
        Line2D([0], [0], marker=str(CONTROLLER_STYLE[c_bbpa]["marker"]), color="none",
               markerfacecolor=str(CONTROLLER_STYLE[c_bbpa]["color"]), markeredgecolor="#222222",
               markeredgewidth=0.45, markersize=5.4, label=f"{display_name(c_bbpa)} [unguarded]"),
        Line2D([0], [0], marker=str(CONTROLLER_STYLE[c_grdg]["marker"]), color="none",
               markerfacecolor=str(CONTROLLER_STYLE[c_grdg]["color"]), markeredgecolor="#222222",
               markeredgewidth=0.45, markersize=5.4, label=f"{display_name(c_grdg)} [guarded]"),
    ]
    engine = fig.get_layout_engine()
    if no_suptitle:
        if engine is not None:
            engine.set(rect=(0.0, 0.032, 1.0, 0.895))
        legend_y = 0.985
    else:
        if engine is not None:
            engine.set(rect=(0.0, 0.032, 1.0, 0.840))
        fig.suptitle(
            f"Energy Efficiency vs. Sleep-Stability Trade-Off Across All {len(pts)} Operating Points",
            y=0.988,
            fontsize=8.6,
            fontweight="bold",
        )
        legend_y = 0.938

    fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, legend_y),
        ncol=3,
        fontsize=6.5,
        frameon=True,
        framealpha=0.96,
        edgecolor="#bbbbbb",
        fancybox=False,
        handletextpad=0.35,
        columnspacing=1.0,
        borderpad=0.26,
    )
    _add_provenance_corner_tag(fig, provenance_tag)
    return _save_figure(fig, fig_dir, "fig2_ee_flip_tradeoff")


# =============================================================================
# FIGURE 3: OUTAGE & P5 THROUGHPUT VS. BLOCKAGE & MOBILITY SWEEPS (FIX 5)
# =============================================================================

def plot_fig3_outage_p5_sweeps(
    blockage_summary_path: Path,
    orient_summary_path: Path,
    fig_dir: Path,
    provenance_tag: str,
    no_suptitle: bool = False,
) -> list[Path]:
    b_rows = _load_summary_csv(blockage_summary_path)
    o_rows = _load_summary_csv(orient_summary_path)
    b_idx = _index_summary(b_rows)
    o_idx = _index_summary(o_rows)

    plot_ctrls = [
        "Always-On",
        "Always-On (+Prop. Assoc)",
        "Blockage-Blind (full-cap)",
        "Blockage-Blind (full-cap, +Prop. Assoc)",
        "Greedy-EE",
        "Greedy-EE (+Prop. Assoc + Guards)",
        "Proposed-Hyst",
        "Proposed-QL",
    ]
    plot_ctrls = [c for c in plot_ctrls if ("nominal", c) in b_idx]

    levels = ["none", "mild", "nominal", "heavy", "severe"]
    lvl_labels = ["None\n(0×)", "Mild\n(0.5×)", "Nominal\n(1×)", "Heavy\n(2×)", "Severe\n(3×,1.5×)"]
    xb = np.arange(len(levels), dtype=float)

    speeds = [0.1, 1.0, 2.5, 5.0]
    xs = np.array(speeds, dtype=float)
    min_rate_mbps = float(config.MIN_USER_RATE_MBPS)

    fig, axes = plt.subplots(2, 2, figsize=(IEEE_DOUBLE_W, 5.10), layout="constrained")
    for a in axes.ravel():
        a.set_axisbelow(True)

    # Fix 5: exact metric-explicit y-axis labels
    outage_ylabel = "Outage (% user-ticks < 10 Mbps, incl. HO/wake)"
    p5_ylabel = "P5 of per-user mean rate (Mbps)"

    # (a) Outage vs. Blockage & (b) P5 Throughput vs. Blockage
    for ax, metric, ylabel, title in (
        (axes[0, 0], "outage_pct", outage_ylabel, "(a) Outage vs. Blockage Severity"),
        (axes[0, 1], "p5_throughput_mbps", p5_ylabel, "(b) P5 Rate vs. Blockage Severity"),
    ):
        for ctrl in plot_ctrls:
            st = CONTROLLER_STYLE[ctrl]
            ys = [float(b_idx[(lvl, ctrl)][f"{metric}_mean"]) for lvl in levels]
            yerr = [float(b_idx[(lvl, ctrl)][f"{metric}_ci95_hw"]) for lvl in levels]
            ax.errorbar(
                xb, ys, yerr=yerr,
                color=str(st["color"]), marker=str(st["marker"]),
                linestyle=str(st["linestyle"]), linewidth=float(st["linewidth"]),
                markersize=float(st["markersize"]), zorder=int(st["zorder"]),
            )
        ax.set_xticks(xb)
        ax.set_xticklabels(lvl_labels, fontsize=6.7)
        ax.set_ylabel(ylabel, fontsize=7.0)
        ax.set_title(title)

    axes[0, 1].axhline(min_rate_mbps, color="#c53030", linestyle=":", linewidth=0.95, alpha=0.85, zorder=2)
    axes[0, 1].set_ylim(0.0, 114.0)
    axes[0, 1].text(
        4.12, min_rate_mbps + 2.0, f"Min-rate req. ({min_rate_mbps:g} Mbps)",
        ha="right", va="bottom", fontsize=6.0, fontstyle="italic", color="#b82424",
    )

    # (c) Outage vs. Speed (3D Tilt) & (d) P5 Throughput vs. Speed (3D Tilt)
    for ax, metric, ylabel, title in (
        (axes[1, 0], "outage_pct", outage_ylabel, "(c) Outage vs. User Speed (3D Tilt)"),
        (axes[1, 1], "p5_throughput_mbps", p5_ylabel, "(d) P5 Rate vs. User Speed (3D Tilt)"),
    ):
        for ctrl in plot_ctrls:
            st = CONTROLLER_STYLE[ctrl]
            ys = [float(o_idx[(f"tilt_{s:.1f}mps", ctrl)][f"{metric}_mean"]) for s in speeds]
            yerr = [float(o_idx[(f"tilt_{s:.1f}mps", ctrl)][f"{metric}_ci95_hw"]) for s in speeds]
            ax.errorbar(
                xs, ys, yerr=yerr,
                color=str(st["color"]), marker=str(st["marker"]),
                linestyle=str(st["linestyle"]), linewidth=float(st["linewidth"]),
                markersize=float(st["markersize"]), zorder=int(st["zorder"]),
            )
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{s:.1f}" for s in speeds])
        ax.set_xlabel("User Speed (m/s)")
        ax.set_ylabel(ylabel, fontsize=7.0)
        ax.set_title(title)

    axes[1, 0].axvspan(3.75, 5.25, color="#fff5f5", alpha=0.65, zorder=0)
    axes[1, 0].text(
        5.12, 23.0, "High-speed\n5.0 m/s regime",
        ha="right", va="bottom", fontsize=5.9, color="#8b0000",
        bbox=dict(boxstyle="square,pad=0.22", facecolor="#ffffff", edgecolor="#e2b4b4", lw=0.5, alpha=0.92),
    )

    axes[1, 1].axhline(min_rate_mbps, color="#c53030", linestyle=":", linewidth=0.95, alpha=0.85, zorder=2)
    axes[1, 1].set_ylim(0.0, 106.0)
    axes[1, 1].text(
        5.05, min_rate_mbps + 2.0, f"Min-rate req. ({min_rate_mbps:g} Mbps)",
        ha="right", va="bottom", fontsize=6.0, fontstyle="italic", color="#b82424",
    )

    leg_handles = [
        Line2D(
            [0], [0],
            color=str(CONTROLLER_STYLE[c]["color"]),
            marker=str(CONTROLLER_STYLE[c]["marker"]),
            linestyle=str(CONTROLLER_STYLE[c]["linestyle"]),
            linewidth=float(CONTROLLER_STYLE[c]["linewidth"]),
            markersize=float(CONTROLLER_STYLE[c]["markersize"]),
            label=display_name(c),
        )
        for c in plot_ctrls
    ]
    engine = fig.get_layout_engine()
    if no_suptitle:
        if engine is not None:
            engine.set(rect=(0.0, 0.048, 1.0, 0.872))
        legend_y = 0.986
    else:
        if engine is not None:
            engine.set(rect=(0.0, 0.048, 1.0, 0.830))
        fig.suptitle(
            "User Outage & 5th-Percentile Throughput Across Blockage and Mobility Sweeps (Daylight, 10 UEs, 95% CI)",
            y=0.988,
            fontsize=8.5,
            fontweight="bold",
        )
        legend_y = 0.946

    fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, legend_y),
        ncol=4,
        fontsize=6.3,
        frameon=True,
        framealpha=0.96,
        edgecolor="#bbbbbb",
        fancybox=False,
        handlelength=1.75,
        columnspacing=0.80,
        borderpad=0.26,
    )
    # Fix 5: one-sentence sample-unit definitions in figure caption note
    fig.text(
        0.012,
        0.023,
        "Definitions: Outage is % of 10 ms user-ticks < 10 Mbps (incl. HHO/VHO/wake blackouts); "
        "P5 is 5th percentile of per-user 30 s episode mean rate (Mbps).",
        ha="left",
        va="bottom",
        fontsize=5.7,
        color="#333333",
    )
    _add_provenance_corner_tag(fig, provenance_tag, y=0.004)
    return _save_figure(fig, fig_dir, "fig3_outage_p5_sweeps")


# =============================================================================
# FIGURE 4: PRIMARY HOLM DECISION HEATMAP (P1-P8 x 27 POINTS, DOUBLE-COL)
# =============================================================================

POINT_SHORT_LABELS: dict[str, str] = {
    "lighting/daylight": "Day 10u",
    "lighting/partial_dimming": "Dim 10u",
    "lighting/nighttime": "Ngt 10u",
    "blockage/none": "Blk 0×",
    "blockage/mild": "Blk 0.5×",
    "blockage/heavy": "Blk 2×",
    "blockage/severe": "Blk 3×",
    "mobility_orient/fixed_0.1mps": "Fix 0.1",
    "mobility_orient/fixed_1.0mps": "Fix 1.0",
    "mobility_orient/fixed_2.5mps": "Fix 2.5",
    "mobility_orient/fixed_5.0mps": "Fix 5.0",
    "mobility_orient/tilt_0.1mps": "Tlt 0.1",
    "mobility_orient/tilt_1.0mps": "Tlt 1.0",
    "mobility_orient/tilt_2.5mps": "Tlt 2.5",
    "mobility_orient/tilt_5.0mps": "Tlt 5.0",
    "mobility_mode/constant": "Const",
    "mobility_mode/varying": "Vary",
    "density/day_5ue": "D 5u",
    "density/day_15ue": "D 15u",
    "density/day_20ue": "D 20u",
    "density/day_25ue": "D 25u",
    "density/day_30ue": "D 30u",
    "density/night_5ue": "N 5u",
    "density/night_15ue": "N 15u",
    "density/night_20ue": "N 20u",
    "density/night_25ue": "N 25u",
    "density/night_30ue": "N 30u",
}

HYP_ROW_LABELS: dict[str, str] = {
    "P1": "P1: EE > Always-On (+PA)",
    "P2": "P2: Out NI vs Always-On (+PA)",
    "P3": "P3: Flips < BB (full-cap, +PA)",
    "P4": "P4: EE > Greedy-EE (+PA+G)",
    "P5": "P5: Flips < Greedy-EE (+PA+G)",
    "P6": "P6: Out NI vs Greedy-EE (+PA+G)",
    "P7": "P7: Out < Always-On (Assoc)",
    "P8": "P8: HO < Always-On (Assoc)",
}


def plot_fig4_holm_heatmap(
    holm_csv_path: Path,
    fig_dir: Path,
    provenance_tag: str,
    no_suptitle: bool = False,
) -> list[Path]:
    with holm_csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return []

    idx = {(r["claim_id"], r["point_id"]): r for r in rows}

    claim_ids = [str(h["id"]) for h in PRIMARY_HYPOTHESES]
    thresholds = {str(h["id"]): int(h["min_pass_count"]) for h in PRIMARY_HYPOTHESES}
    point_ids = [str(e["point_id"]) for e in FROZEN_DEDUP_MAPPING if (claim_ids[0], str(e["point_id"])) in idx]
    n_rows = len(claim_ids)
    n_cols = len(point_ids)

    fig, ax = plt.subplots(figsize=(IEEE_DOUBLE_W, 3.75), layout="constrained")
    ax.grid(False)

    col_pass = "#2b83ba"
    col_fail = "#d7191c"

    pass_counts: dict[str, int] = {}
    for r_i, cid in enumerate(claim_ids):
        cnt = 0
        for c_i, pid in enumerate(point_ids):
            rec = idx[(cid, pid)]
            passed = str(rec["decision"]).strip().upper() == "PASS"
            if passed:
                cnt += 1
            ax.add_patch(
                Rectangle(
                    (c_i, r_i),
                    1.0,
                    1.0,
                    facecolor=col_pass if passed else col_fail,
                    edgecolor="#ffffff",
                    linewidth=0.85,
                )
            )
            ax.text(
                c_i + 0.5,
                r_i + 0.5,
                r"$\checkmark$" if passed else r"$\times$",
                ha="center",
                va="center",
                fontsize=7.6 if passed else 8.2,
                fontweight="bold",
                color="#ffffff",
            )
        pass_counts[cid] = cnt

    sweep_groups = [
        (0, 3, "Lighting"),
        (3, 7, "Blockage"),
        (7, 11, "Fixed 0°"),
        (11, 15, "3D Tilt"),
        (15, 17, "Mode"),
        (17, 22, "Day Density"),
        (22, 27, "Night Density"),
    ]
    for g_start, g_end, g_lbl in sweep_groups:
        if g_end <= n_cols:
            if g_start > 0:
                ax.axvline(g_start, color="#111111", linewidth=1.15, zorder=4)
            ax.text(
                0.5 * (g_start + g_end),
                -0.18,
                g_lbl,
                ha="center",
                va="bottom",
                fontsize=6.3,
                fontweight="bold",
                color="#222222",
            )

    ax.axvline(n_cols, color="#111111", linewidth=1.2, zorder=4)
    ax.text(
        n_cols + 1.95,
        -0.18,
        "Pass (Thresh.)",
        ha="center",
        va="bottom",
        fontsize=6.1,
        fontweight="bold",
        color="#222222",
    )
    for r_i, cid in enumerate(claim_ids):
        cnt = pass_counts[cid]
        thr = thresholds[cid]
        met = cnt >= thr
        ax.text(
            n_cols + 0.25,
            r_i + 0.5,
            f"{cnt}/{n_cols} (≥{thr})",
            ha="left",
            va="center",
            fontsize=6.2,
            fontweight="bold",
            color="#1b5e20" if met else "#b71c1c",
        )

    ax.set_xlim(0.0, n_cols + 3.95)
    ax.set_ylim(n_rows, -0.65)
    ax.set_xticks(np.arange(n_cols) + 0.5)
    ax.set_xticklabels(
        [POINT_SHORT_LABELS.get(pid, pid) for pid in point_ids],
        rotation=55,
        ha="right",
        fontsize=6.2,
    )
    ax.set_yticks(np.arange(n_rows) + 0.5)
    ax.set_yticklabels([HYP_ROW_LABELS.get(cid, cid) for cid in claim_ids], fontsize=6.4)
    ax.tick_params(axis="x", length=2.0, pad=1.5)
    ax.tick_params(axis="y", length=0.0, pad=3.0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    n_pass_total = sum(pass_counts.values())
    n_tot = n_rows * n_cols
    leg_handles = [
        Patch(facecolor=col_pass, edgecolor="#ffffff", label=rf"PASS: $p_{{\mathrm{{Holm}}}} < 0.05$ ({n_pass_total}/{n_tot})"),
        Patch(facecolor=col_fail, edgecolor="#ffffff", label=rf"FAIL: $p_{{\mathrm{{Holm}}}} \geq 0.05$ ({n_tot - n_pass_total}/{n_tot})"),
    ]
    ax.legend(
        handles=leg_handles,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.01),
        ncol=2,
        fontsize=6.3,
        frameon=True,
        framealpha=0.95,
        edgecolor="#bbbbbb",
        fancybox=False,
        borderpad=0.24,
    )

    engine = fig.get_layout_engine()
    if engine is not None:
        engine.set(rect=(0.0, 0.032, 1.0, 0.93 if not no_suptitle else 0.99))
    if not no_suptitle:
        fig.suptitle(
            f"Combined Primary Holm-Bonferroni Decision Matrix (M={n_tot}, α=0.05)",
            y=0.986,
            fontsize=8.6,
            fontweight="bold",
        )
    _add_provenance_corner_tag(fig, provenance_tag)
    return _save_figure(fig, fig_dir, "fig4_holm_heatmap")


# =============================================================================
# FIGURE 5 (APPENDIX): SWITCHING-COST CROSSOVER 1-100x (SINGLE-COL, FIX 3)
# =============================================================================

def _format_breakeven_box(
    rec: dict[str, str],
    comp_label: str,
) -> str:
    """
    Fix 3: format break-even label explicitly showing method matching diag_breakeven.csv;
    when both grid interpolation and analytical values are finite, display both.
    """
    method = str(rec.get("method", "")).strip().lower()
    k_emp = float(rec.get("k_star_empirical", "nan"))
    k_ana = float(rec.get("k_star_analytical_approx", "nan"))

    lines = [f"vs {comp_label}:"]
    if method == "empirical":
        if np.isfinite(k_emp):
            lines.append(f"$k^*={k_emp:.1f}\\times$ (grid interp.)")
        if np.isfinite(k_ana):
            lines.append(f"$k^*_{{\\mathrm{{ana}}}}={k_ana:.1f}\\times$ (approx.)")
    else:
        if np.isfinite(k_ana):
            lines.append(f"$k^*={k_ana:.1f}\\times$ (analytical)")
        if np.isfinite(k_emp):
            lines.append(f"$k^*_{{\\mathrm{{emp}}}}={k_emp:.1f}\\times$ (grid interp.)")
    return "\n".join(lines)


def plot_fig5_switching_cost_appendix(
    diag_switching_csv: Path,
    diag_breakeven_csv: Path | None,
    fig_dir: Path,
    provenance_tag: str,
    no_suptitle: bool = False,
) -> list[Path]:
    with diag_switching_csv.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return []

    scales = sorted({float(r["trans_energy_scale"]) for r in rows})
    idx = {(str(r["lighting_mode"]), float(r["trans_energy_scale"]), str(r["controller"])): r for r in rows}

    be_idx: dict[tuple[str, str, str], dict[str, str]] = {}
    if diag_breakeven_csv is not None and diag_breakeven_csv.is_file():
        with diag_breakeven_csv.open("r", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                be_idx[(str(r["lighting_mode"]), str(r["controller_a"]), str(r["controller_b"]))] = r

    diag_ctrls = [
        "Proposed-Hyst",
        "Proposed-QL (Guard=ON)",
        "Proposed-QL (No Guard)",
        "Blockage-Blind (full-cap, +Prop. Assoc)",
        "Blockage-Blind (full-cap)",
        "Greedy-EE (+Prop. Assoc + Guards)",
        "Greedy-EE",
    ]
    diag_ctrls = [c for c in diag_ctrls if ("daylight", scales[0], c) in idx]

    # Strict IEEE single-column width (3.50 in)
    fig, (ax_day, ax_ngt) = plt.subplots(
        2,
        1,
        figsize=(IEEE_SINGLE_W, 5.60),
        sharex=True,
        layout="constrained",
    )
    ax_day.set_axisbelow(True)
    ax_ngt.set_axisbelow(True)

    xs = np.array(scales, dtype=float)
    for ax, lm, title in (
        (ax_day, "daylight", "(a) Daylight (0 W LED) — Switching Sensitivity"),
        (ax_ngt, "nighttime", "(b) Nighttime (144 W LED) — Switching Sensitivity"),
    ):
        for ctrl in diag_ctrls:
            st = CONTROLLER_STYLE[ctrl]
            ys = [float(idx[(lm, sc, ctrl)]["ee_mbits_per_j_mean"]) for sc in scales]
            yerr = [float(idx[(lm, sc, ctrl)]["ee_mbits_per_j_ci95_hw"]) for sc in scales]
            ax.errorbar(
                xs,
                ys,
                yerr=yerr,
                color=str(st["color"]),
                marker=str(st["marker"]),
                linestyle=str(st["linestyle"]),
                linewidth=float(st["linewidth"]) * 0.88,
                markersize=float(st["markersize"]) * 0.82,
                capsize=1.4,
                zorder=int(st["zorder"]),
            )
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{sc:g}×" for sc in scales], fontsize=6.8)
        ax.minorticks_off()
        ax.set_xlim(0.86, 132.0)
        ax.set_ylabel("System EE (Mbits/J)", fontsize=7.6)
        ax.set_title(title, fontsize=7.6)

    # Fix 3: dynamic break-even annotations with explicit method (and both values when finite)
    ax_day.set_ylim(5.6, 18.2)
    be_day_bb = be_idx.get(("daylight", "Proposed-Hyst", "Blockage-Blind (full-cap)"))
    be_day_bbpa = be_idx.get(("daylight", "Proposed-Hyst", "Blockage-Blind (full-cap, +Prop. Assoc)"))
    if be_day_bb is not None and np.isfinite(float(be_day_bb["k_star"])):
        k_bb = float(be_day_bb["k_star"])
        ax_day.axvline(k_bb, color="#e66101", linestyle=":", linewidth=0.95, zorder=2)
        ax_day.text(
            k_bb * 0.90,
            6.05,
            _format_breakeven_box(be_day_bb, display_name("Blockage-Blind (full-cap)")),
            ha="right",
            va="bottom",
            multialignment="left",
            fontsize=5.0,
            linespacing=1.12,
            color="#9e3d00",
            fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.16", facecolor="#ffffff", edgecolor="#f0c8a8", lw=0.45, alpha=0.94),
        )
    if be_day_bbpa is not None and np.isfinite(float(be_day_bbpa["k_star"])):
        k_bp = float(be_day_bbpa["k_star"])
        ax_day.axvline(k_bp, color="#b2182b", linestyle="--", linewidth=1.0, zorder=3)
        ax_day.text(
            k_bp * 0.90,
            17.85,
            _format_breakeven_box(be_day_bbpa, display_name("Blockage-Blind (full-cap, +Prop. Assoc)")),
            ha="right",
            va="top",
            multialignment="left",
            fontsize=5.0,
            linespacing=1.12,
            color="#8b0000",
            fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.16", facecolor="#ffffff", edgecolor="#e2b4b4", lw=0.45, alpha=0.94),
        )

    ax_ngt.set_ylim(2.35, 5.45)
    be_ngt_bbpa = be_idx.get(("nighttime", "Proposed-Hyst", "Blockage-Blind (full-cap, +Prop. Assoc)"))
    if be_ngt_bbpa is not None and np.isfinite(float(be_ngt_bbpa["k_star"])):
        k_nbp = float(be_ngt_bbpa["k_star"])
        ax_ngt.axvline(k_nbp, color="#b2182b", linestyle="--", linewidth=1.0, zorder=3)
        ax_ngt.text(
            k_nbp * 0.88,
            5.33,
            _format_breakeven_box(be_ngt_bbpa, display_name("Blockage-Blind (full-cap, +Prop. Assoc)")),
            ha="right",
            va="top",
            multialignment="left",
            fontsize=5.0,
            linespacing=1.12,
            color="#8b0000",
            fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.16", facecolor="#ffffff", edgecolor="#e2b4b4", lw=0.45, alpha=0.94),
        )
    ax_ngt.set_xlabel("Transition-Energy Scale Multiplier (log scale)", fontsize=7.6)

    # Dynamic Phase 2.1 scale-dependence caption note
    tp_1x = float(idx[("daylight", scales[0], "Proposed-Hyst")]["avg_throughput_mbps_mean"])
    tp_mx = float(idx[("daylight", scales[-1], "Proposed-Hyst")]["avg_throughput_mbps_mean"])
    fig.text(
        0.020,
        0.024,
        f"Phase 2.1 note: Proposed-Hyst shows mild Daylight scale dependence\n"
        f"({tp_1x:.2f}→{tp_mx:.2f} Mbps over {scales[0]:g}–{scales[-1]:g}× via running_sys_ee); Nighttime is invariant.",
        ha="left",
        va="bottom",
        fontsize=5.1,
        linespacing=1.12,
        color="#333333",
    )

    leg_handles = [
        Line2D(
            [0], [0],
            color=str(CONTROLLER_STYLE[c]["color"]),
            marker=str(CONTROLLER_STYLE[c]["marker"]),
            linestyle=str(CONTROLLER_STYLE[c]["linestyle"]),
            linewidth=float(CONTROLLER_STYLE[c]["linewidth"]) * 0.88,
            markersize=float(CONTROLLER_STYLE[c]["markersize"]) * 0.82,
            label=display_name(c),
        )
        for c in diag_ctrls
    ]
    engine = fig.get_layout_engine()
    if no_suptitle:
        if engine is not None:
            engine.set(rect=(0.0, 0.068, 1.0, 0.818))
        legend_y = 0.990
    else:
        if engine is not None:
            engine.set(rect=(0.0, 0.068, 1.0, 0.778))
        fig.suptitle(
            f"Switching-Cost Sensitivity ({scales[0]:g}–{scales[-1]:g}×)",
            y=0.988,
            fontsize=8.2,
            fontweight="bold",
        )
        legend_y = 0.948

    fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, legend_y),
        ncol=2,
        fontsize=5.6,
        frameon=True,
        framealpha=0.96,
        edgecolor="#bbbbbb",
        fancybox=False,
        handlelength=1.45,
        columnspacing=0.60,
        labelspacing=0.25,
        borderpad=0.24,
    )
    _add_provenance_corner_tag(fig, provenance_tag, y=0.004)
    return _save_figure(fig, fig_dir, "fig5_appendix_switching_cost")


# =============================================================================
# FIGURE 6 (APPENDIX): MUTUALLY EXCLUSIVE 6-CAUSE OUTAGE BREAKDOWN (FIX 6)
# =============================================================================

def plot_fig6_outage_causes(
    summary_dir: Path,
    fig_dir: Path,
    provenance_tag: str,
    no_suptitle: bool = False,
) -> list[Path]:
    """
    Fix 6: 2x2 IEEE double-column stacked bar chart of the 6 mutually exclusive
    outage causes across all 10 controllers at Day 10u, Blk 0x, Tlt 0.1, and Tlt 5.0.
    Fixed stacking order: HHO, VHO, Wake, LiFi Link, Wi-Fi Cap, LiFi Cap.
    Shared y-axis 0-80% with total outage printed cleanly above each bar.
    """
    panel_sources = [
        (summary_dir / "week6_lighting_summary.csv",        "daylight",    "(a) Day 10u (Nominal, 1.5 m/s)"),
        (summary_dir / "week6_blockage_summary.csv",        "none",        "(b) Blk 0× (No Blockage, 1.5 m/s)"),
        (summary_dir / "week6_mobility_orient_summary.csv", "tilt_0.1mps", "(c) Tlt 0.1 (3D Tilt, 0.1 m/s)"),
        (summary_dir / "week6_mobility_orient_summary.csv", "tilt_5.0mps", "(d) Tlt 5.0 (3D Tilt, 5.0 m/s)"),
    ]
    if not all(p.is_file() for p, _, _ in panel_sources):
        return []

    loaded_idx: dict[Path, dict[tuple[str, str], dict[str, object]]] = {}
    for p, _, _ in panel_sources:
        if p not in loaded_idx:
            loaded_idx[p] = _index_summary(_load_summary_csv(p))

    present_ctrls = [c for c in CONTROLLERS if ("daylight", c) in loaded_idx[panel_sources[0][0]]]
    if not present_ctrls:
        return []

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(IEEE_DOUBLE_W, 5.40),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    ax_list = axes.ravel()
    xs = np.arange(len(present_ctrls), dtype=float)
    bw = 0.68

    for ax, (csv_path, setting_lbl, title) in zip(ax_list, panel_sources):
        ax.set_axisbelow(True)
        idx = loaded_idx[csv_path]
        bottom = np.zeros(len(present_ctrls), dtype=float)
        for col_name, cause_lbl, color_hex in OUTAGE_CAUSE_SPECS:
            vals = np.array([float(idx[(setting_lbl, c)][col_name]) for c in present_ctrls], dtype=float)
            ax.bar(
                xs,
                vals,
                bw,
                bottom=bottom,
                color=color_hex,
                edgecolor=BAR_EDGE_COLOR,
                linewidth=0.38,
                label=cause_lbl,
            )
            bottom += vals

        totals = [float(idx[(setting_lbl, c)]["outage_pct_mean"]) for c in present_ctrls]
        for xi, tot in zip(xs, totals):
            ax.text(
                xi,
                tot + 1.15,
                f"{tot:.1f}",
                ha="center",
                va="bottom",
                fontsize=5.5,
                fontweight="bold",
                color="#1a202c",
            )

        ax.set_title(title, fontsize=8.0)
        ax.set_ylim(0.0, 88.0)
        ax.set_yticks([0, 20, 40, 60, 80])
        ax.grid(True, axis="y")
        ax.grid(False, axis="x")

    for ax in (axes[0, 0], axes[1, 0]):
        ax.set_ylabel("Outage (% user-ticks < 10 Mbps)", fontsize=7.5)

    x_disp = [display_name(c) for c in present_ctrls]
    for ax in (axes[1, 0], axes[1, 1]):
        ax.set_xticks(xs)
        ax.set_xticklabels(x_disp, rotation=36, ha="right", fontsize=6.3)

    leg_handles = [
        Patch(facecolor=color_hex, edgecolor=BAR_EDGE_COLOR, linewidth=0.45, label=cause_lbl)
        for _, cause_lbl, color_hex in OUTAGE_CAUSE_SPECS
    ]
    engine = fig.get_layout_engine()
    if no_suptitle:
        if engine is not None:
            engine.set(rect=(0.0, 0.030, 1.0, 0.918))
        legend_y = 0.988
    else:
        if engine is not None:
            engine.set(rect=(0.0, 0.030, 1.0, 0.875))
        fig.suptitle(
            "Mutually Exclusive 6-Cause Outage Breakdown Across All 10 Controllers (Daylight, 10 UEs)",
            y=0.988,
            fontsize=8.6,
            fontweight="bold",
        )
        legend_y = 0.946

    fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, legend_y),
        ncol=6,
        fontsize=6.5,
        frameon=True,
        framealpha=0.96,
        edgecolor="#bbbbbb",
        fancybox=False,
        handlelength=1.25,
        columnspacing=0.90,
        borderpad=0.26,
    )
    _add_provenance_corner_tag(fig, provenance_tag)
    return _save_figure(fig, fig_dir, "fig6_outage_causes")


# =============================================================================
# ORCHESTRATOR & CLI
# =============================================================================

def generate_all_figures(
    out_dir: str | Path,
    fig_dir: str | Path | None = None,
    no_suptitle: bool = False,
) -> list[Path]:
    """
    Render all 6 IEEE Week 6 figures whose required CSVs exist in {out_dir}/,
    saving embedded-TrueType vector .pdf and 600 dpi .png into {fig_dir}
    (default: {out_dir}/figures/). Reads strictly from CSVs & JSON manifests only.
    """
    configure_ieee_style()
    base = Path(out_dir)
    summary_dir = base / "summary"
    stats_dir = base / "stats"
    diag_dir = base / "diagnostics"
    target_fig_dir = Path(fig_dir) if fig_dir is not None else (base / "figures")

    # Automatic partition, seed-range, and git-tag provenance stamp (Fix 1)
    provenance_tag = build_manifest_tag(base)
    diag_provenance_tag = build_manifest_tag(
        base, manifest_override=diag_dir / "diagnostics_manifest.json"
    )
    holm_csv = stats_dir / "primary_holm_M216.csv"

    generated: list[Path] = []

    lighting_csv = summary_dir / "week6_lighting_summary.csv"
    if lighting_csv.is_file():
        paths = plot_fig1_ee_vs_lighting(
            lighting_csv, target_fig_dir, provenance_tag=provenance_tag, no_suptitle=no_suptitle
        )
        generated.extend(paths)
        print(f"Generated {paths[0].name} & {paths[1].name}")

    if lighting_csv.is_file():
        paths = plot_fig2_ee_flip_tradeoff(
            summary_dir,
            target_fig_dir,
            provenance_tag=provenance_tag,
            holm_csv_path=holm_csv if holm_csv.is_file() else None,
            no_suptitle=no_suptitle,
        )
        if paths:
            generated.extend(paths)
            print(f"Generated {paths[0].name} & {paths[1].name}")

    blockage_csv = summary_dir / "week6_blockage_summary.csv"
    orient_csv = summary_dir / "week6_mobility_orient_summary.csv"
    if blockage_csv.is_file() and orient_csv.is_file():
        paths = plot_fig3_outage_p5_sweeps(
            blockage_csv,
            orient_csv,
            target_fig_dir,
            provenance_tag=provenance_tag,
            no_suptitle=no_suptitle,
        )
        generated.extend(paths)
        print(f"Generated {paths[0].name} & {paths[1].name}")

    if holm_csv.is_file():
        paths = plot_fig4_holm_heatmap(
            holm_csv, target_fig_dir, provenance_tag=provenance_tag, no_suptitle=no_suptitle
        )
        if paths:
            generated.extend(paths)
            print(f"Generated {paths[0].name} & {paths[1].name}")

    diag_sw_csv = diag_dir / "diag_switching_cost.csv"
    diag_be_csv = diag_dir / "diag_breakeven.csv"
    if diag_sw_csv.is_file():
        paths = plot_fig5_switching_cost_appendix(
            diag_sw_csv,
            diag_be_csv,
            target_fig_dir,
            provenance_tag=diag_provenance_tag,
            no_suptitle=no_suptitle,
        )
        if paths:
            generated.extend(paths)
            print(f"Generated {paths[0].name} & {paths[1].name}")

    if lighting_csv.is_file() and blockage_csv.is_file() and orient_csv.is_file():
        paths = plot_fig6_outage_causes(
            summary_dir, target_fig_dir, provenance_tag=provenance_tag, no_suptitle=no_suptitle
        )
        if paths:
            generated.extend(paths)
            print(f"Generated {paths[0].name} & {paths[1].name}")

    if not generated:
        print(f"No Week 6 summary/stats CSVs found in {base}; no figures generated.")
    return generated


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 6 camera-ready IEEE single- and double-column Week 6 figures from CSVs only."
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="outputs/week6_dev",
        help="Week 6 output directory containing summary/, stats/, and diagnostics/ (default: outputs/week6_dev).",
    )
    parser.add_argument(
        "--fig-dir",
        type=str,
        default=None,
        help="Optional override directory for saved figures (default: {out_dir}/figures).",
    )
    parser.add_argument(
        "--no-suptitle",
        action="store_true",
        help="Omit figure-level suptitle (for camera-ready LaTeX figures with captions).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> list[Path]:
    args = parse_args(argv)
    return generate_all_figures(
        args.out_dir,
        fig_dir=args.fig_dir,
        no_suptitle=args.no_suptitle,
    )


if __name__ == "__main__":
    main()
