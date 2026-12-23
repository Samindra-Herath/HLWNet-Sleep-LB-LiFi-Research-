"""
plot_week6_figures.py
IEEE Transactions two-column publication figure generator for Week 6
Monte Carlo sweeps of the hlwnet_sleep_lb Hybrid LiFi/Wi-Fi simulator.

Generates up to 4 figures (both vector .pdf and 600 dpi .png) into
{out_dir}/figures/ from existing summary CSVs in {out_dir}/summary/:
  1. fig1_ambient_lighting_rq2.{pdf,png}
  2. fig2_blockage_sweep_rq1.{pdf,png}
  3. fig3_orientation_mobility_rq1_rq3.{pdf,png}
  4. fig4_user_density_rq3.{pdf,png}
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


# =============================================================================
# GLOBAL IEEE PUBLICATION STYLE & FIXED CONTROLLER IDENTITY
# =============================================================================

CONTROLLERS: list[str] = [
    "Always-On",
    "Random-Sleep",
    "Blockage-Blind",
    "Greedy-EE",
    "Proposed-Hyst",
    "Proposed-QL",
]

SHORT_CTRL_LABELS: dict[str, str] = {
    "Always-On": "Always-\nOn",
    "Random-Sleep": "Random-\nSleep",
    "Blockage-Blind": "Blockage-\nBlind",
    "Greedy-EE": "Greedy-\nEE",
    "Proposed-Hyst": "Proposed-\nHyst",
    "Proposed-QL": "Proposed-\nQL",
}

CONTROLLER_STYLE: dict[str, dict[str, object]] = {
    "Always-On":      {"color": "#1f77b4", "marker": "o", "linestyle": "-",  "linewidth": 1.3, "markersize": 4.2, "zorder": 3},
    "Random-Sleep":   {"color": "#7f7f7f", "marker": "x", "linestyle": ":",  "linewidth": 1.3, "markersize": 4.6, "zorder": 3},
    "Blockage-Blind": {"color": "#d95f02", "marker": "s", "linestyle": "--", "linewidth": 1.3, "markersize": 4.0, "zorder": 4},
    "Greedy-EE":      {"color": "#1b9e77", "marker": "^", "linestyle": "-.", "linewidth": 1.3, "markersize": 4.4, "zorder": 4},
    "Proposed-Hyst":  {"color": "#7570b3", "marker": "D", "linestyle": "-",  "linewidth": 1.8, "markersize": 4.2, "zorder": 5},
    "Proposed-QL":    {"color": "#e7298a", "marker": "*", "linestyle": "--", "linewidth": 1.8, "markersize": 6.2, "zorder": 6},
}

FIGSIZE_IEEE = (7.15, 4.9)


def configure_ieee_style() -> None:
    """Configure Matplotlib rcParams for IEEE Transactions two-column figures."""
    plt.rcParams.update(
        {
            "figure.figsize": FIGSIZE_IEEE,
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.0,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "grid.linewidth": 0.5,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "errorbar.capsize": 2.2,
        }
    )


def _load_summary_csv(path: Path) -> list[dict[str, object]]:
    """Load a Week 6 summary CSV into a list of typed dictionaries."""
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
        reader = csv.DictReader(f)
        for rec in reader:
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


def _index_summary(
    rows: list[dict[str, object]],
) -> dict[tuple[str, str], dict[str, object]]:
    """Index summary rows by (setting_label, controller)."""
    return {(str(r["setting_label"]), str(r["controller"])): r for r in rows}


def _controller_legend_handles() -> list[Line2D]:
    """Create canonical 6-controller handles for shared figure-level legends."""
    handles: list[Line2D] = []
    for ctrl in CONTROLLERS:
        st = CONTROLLER_STYLE[ctrl]
        handles.append(
            Line2D(
                [0],
                [0],
                color=str(st["color"]),
                marker=str(st["marker"]),
                linestyle=str(st["linestyle"]),
                linewidth=float(st["linewidth"]),
                markersize=float(st["markersize"]),
                label=ctrl,
            )
        )
    return handles


def _seed_label(n_seeds: int) -> str:
    return f"n={n_seeds} seed" if n_seeds == 1 else f"n={n_seeds} seeds"


def _add_suptitle_and_shared_legend(fig: plt.Figure, title: str) -> None:
    """
    Place suptitle cleanly at the top and a 3x2 shared controller legend directly
    below it, reserving top margin in constrained layout so zero overlap occurs.
    """
    engine = fig.get_layout_engine()
    if engine is not None:
        engine.set(rect=(0.0, 0.0, 1.0, 0.855))
    fig.suptitle(title, y=0.985, fontsize=9.5, fontweight="bold")
    fig.legend(
        handles=_controller_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=3,
        frameon=True,
        framealpha=0.96,
        edgecolor="#cccccc",
        handlelength=2.2,
        columnspacing=1.4,
        borderpad=0.32,
    )


def _save_figure(fig: plt.Figure, fig_dir: Path, stem: str) -> list[Path]:
    """Save a figure as both vector PDF and 600 dpi PNG."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = fig_dir / f"{stem}.pdf"
    png_path = fig_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=600)
    plt.close(fig)
    return [pdf_path, png_path]


# =============================================================================
# FIGURE 1: AMBIENT LIGHTING & DECOUPLED ILLUMINATION (RQ2)
# =============================================================================

def plot_fig1_ambient_lighting(summary_path: Path, fig_dir: Path) -> list[Path]:
    rows = _load_summary_csv(summary_path)
    idx = _index_summary(rows)
    n_seeds = int(rows[0]["n_seeds"]) if rows else 0

    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE_IEEE, layout="constrained")
    x_ctrl = np.arange(len(CONTROLLERS), dtype=float)
    short_names = [SHORT_CTRL_LABELS[c] for c in CONTROLLERS]

    # (a) System Energy Efficiency vs. Lighting Mode
    ax = axes[0, 0]
    modes = ["daylight", "partial_dimming", "nighttime"]
    mode_labels = ["Daylight\n(0 W LED)", "Partial Dim.\n(72 W LED)", "Nighttime\n(144 W LED)"]
    xm = np.arange(len(modes), dtype=float)
    bw = 0.13
    for c_i, ctrl in enumerate(CONTROLLERS):
        st = CONTROLLER_STYLE[ctrl]
        means = [float(idx[(m, ctrl)]["ee_mbits_per_j_mean"]) for m in modes]
        hws = [float(idx[(m, ctrl)]["ee_mbits_per_j_ci95_hw"]) for m in modes]
        offset = (c_i - (len(CONTROLLERS) - 1) / 2.0) * bw
        ax.bar(
            xm + offset,
            means,
            bw,
            yerr=hws,
            capsize=1.8,
            error_kw=dict(ecolor="#222222", lw=0.7),
            color=str(st["color"]),
            edgecolor="#222222",
            linewidth=0.35,
            label=ctrl,
        )
    ax.set_xticks(xm)
    ax.set_xticklabels(mode_labels)
    ax.set_ylabel("System EE (Mbits/J)")
    ax.set_title("(a) System EE vs. Ambient Lighting")
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    ax.legend(ncol=2, loc="upper right", fontsize=6.4, frameon=True, framealpha=0.92, handlelength=1.2, columnspacing=0.8)

    # (b) Nighttime Power Decomposition & Illumination Share
    ax = axes[0, 1]
    p_illum = np.array([float(idx[("nighttime", c)]["p_illum_avg_w_mean"]) for c in CONTROLLERS])
    p_comm = np.array([float(idx[("nighttime", c)]["p_comm_avg_w_mean"]) for c in CONTROLLERS])
    p_trans = np.array([float(idx[("nighttime", c)]["p_trans_avg_w_mean"]) for c in CONTROLLERS])
    p_total = np.array([float(idx[("nighttime", c)]["p_total_avg_w_mean"]) for c in CONTROLLERS])
    p_rem = np.maximum(0.0, p_total - p_illum - p_comm - p_trans)
    illum_share = [float(idx[("nighttime", c)]["illum_power_share_pct_mean"]) for c in CONTROLLERS]

    bw_s = 0.54
    ax.bar(x_ctrl, p_illum, bw_s, color="#f6ad55", edgecolor="#222222", lw=0.35, label="LED Illum.")
    ax.bar(x_ctrl, p_comm, bw_s, bottom=p_illum, color="#4299e1", edgecolor="#222222", lw=0.35, label="LiFi Comm.")
    ax.bar(x_ctrl, p_trans, bw_s, bottom=p_illum + p_comm, color="#e53e3e", edgecolor="#222222", lw=0.35, label="Transition")
    ax.bar(x_ctrl, p_rem, bw_s, bottom=p_illum + p_comm + p_trans, color="#a0aec0", edgecolor="#222222", lw=0.35, label="Wi-Fi+BH+UE")

    max_p = float(np.max(p_total)) if p_total.size else 200.0
    ax.set_ylim(0.0, max_p * 1.28)
    for xi, ptot, share in zip(x_ctrl, p_total, illum_share):
        ax.text(
            xi,
            ptot + max_p * 0.02,
            f"{share:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold",
            color="#1a202c",
        )
    ax.set_xticks(x_ctrl)
    ax.set_xticklabels(short_names, fontsize=6.8)
    ax.set_ylabel("Avg. Power (W)")
    ax.set_title("(b) Nighttime Power Breakdown (LED %)")
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    ax.legend(ncol=2, loc="upper right", fontsize=6.3, frameon=True, framealpha=0.92, handlelength=1.1, columnspacing=0.7)

    # (c) Daylight Throughput & Fairness
    ax = axes[1, 0]
    w2 = 0.36
    avg_m = [float(idx[("daylight", c)]["avg_throughput_mbps_mean"]) for c in CONTROLLERS]
    avg_hw = [float(idx[("daylight", c)]["avg_throughput_mbps_ci95_hw"]) for c in CONTROLLERS]
    p5_m = [float(idx[("daylight", c)]["p5_throughput_mbps_mean"]) for c in CONTROLLERS]
    p5_hw = [float(idx[("daylight", c)]["p5_throughput_mbps_ci95_hw"]) for c in CONTROLLERS]
    jfis = [float(idx[("daylight", c)]["jfi_mean"]) for c in CONTROLLERS]

    ax.bar(
        x_ctrl - w2 / 2.0,
        avg_m,
        w2,
        yerr=avg_hw,
        capsize=1.8,
        error_kw=dict(ecolor="#222222", lw=0.7),
        color="#3182ce",
        edgecolor="#222222",
        lw=0.35,
        label="Avg. Throughput",
    )
    ax.bar(
        x_ctrl + w2 / 2.0,
        p5_m,
        w2,
        yerr=p5_hw,
        capsize=1.8,
        error_kw=dict(ecolor="#222222", lw=0.7),
        color="#90cdf4",
        edgecolor="#222222",
        lw=0.35,
        label="5th-Pct (P5)",
    )
    max_tp = max([m + h for m, h in zip(avg_m, avg_hw)] + [10.0])
    ax.set_ylim(0.0, max_tp * 1.28)
    for xi, am, ah, jf in zip(x_ctrl, avg_m, avg_hw, jfis):
        ax.text(
            xi,
            am + ah + max_tp * 0.02,
            f"JFI\n{jf:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.2,
            color="#1a202c",
            linespacing=0.95,
        )
    ax.set_xticks(x_ctrl)
    ax.set_xticklabels(short_names, fontsize=6.8)
    ax.set_ylabel("Throughput (Mbps)")
    ax.set_title("(c) Daylight Throughput & Jain's Fairness")
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    ax.legend(ncol=2, loc="upper left", fontsize=6.5, frameon=True, framealpha=0.92)

    # (d) Daylight Outage & Wi-Fi Offload
    ax = axes[1, 1]
    out_m = [float(idx[("daylight", c)]["outage_pct_mean"]) for c in CONTROLLERS]
    out_hw = [float(idx[("daylight", c)]["outage_pct_ci95_hw"]) for c in CONTROLLERS]
    wf_m = [float(idx[("daylight", c)]["wifi_offload_pct_mean"]) for c in CONTROLLERS]
    wf_hw = [float(idx[("daylight", c)]["wifi_offload_pct_ci95_hw"]) for c in CONTROLLERS]

    ax.bar(
        x_ctrl - w2 / 2.0,
        out_m,
        w2,
        yerr=out_hw,
        capsize=1.8,
        error_kw=dict(ecolor="#222222", lw=0.7),
        color="#e53e3e",
        edgecolor="#222222",
        lw=0.35,
        label="Outage Prob. (%)",
    )
    ax.bar(
        x_ctrl + w2 / 2.0,
        wf_m,
        w2,
        yerr=wf_hw,
        capsize=1.8,
        error_kw=dict(ecolor="#222222", lw=0.7),
        color="#805ad5",
        edgecolor="#222222",
        lw=0.35,
        label="Wi-Fi Offload (%)",
    )
    max_pct = max([m + h for m, h in zip(out_m, out_hw)] + [m + h for m, h in zip(wf_m, wf_hw)] + [10.0])
    ax.set_ylim(0.0, max_pct * 1.24)
    ax.set_xticks(x_ctrl)
    ax.set_xticklabels(short_names, fontsize=6.8)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(d) Daylight Outage & Wi-Fi Offload")
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    ax.legend(ncol=2, loc="upper right", fontsize=6.5, frameon=True, framealpha=0.92)

    fig.suptitle(
        f"Ambient Lighting & Decoupled Illumination Analysis (10 UEs, {_seed_label(n_seeds)}, 95% CI)",
        fontsize=9.5,
        fontweight="bold",
    )
    return _save_figure(fig, fig_dir, "fig1_ambient_lighting_rq2")


# =============================================================================
# FIGURE 2: BLOCKAGE SEVERITY SWEEP (RQ1)
# =============================================================================

def plot_fig2_blockage_sweep(summary_path: Path, fig_dir: Path) -> list[Path]:
    rows = _load_summary_csv(summary_path)
    idx = _index_summary(rows)
    n_seeds = int(rows[0]["n_seeds"]) if rows else 0

    levels = ["none", "mild", "nominal", "heavy", "severe"]
    x_labels = ["None\n(0×)", "Mild\n(0.5×)", "Nominal\n(1×)", "Heavy\n(2×)", "Severe\n(3×,1.5×)"]
    xs = np.arange(len(levels), dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE_IEEE, layout="constrained")

    panel_specs = [
        (axes[0, 0], "ee_mbits_per_j", "System EE (Mbits/J)", "(a) System Energy Efficiency"),
        (axes[0, 1], "outage_pct", "Outage Probability (%)", "(b) User Outage Probability"),
        (axes[1, 0], "flips_per_min", "Sleep Flips / min", "(c) AP Sleep-State Flip Rate"),
        (axes[1, 1], "ho_per_s", "Handover Rate (HO/s)", "(d) Handover Rate & Wi-Fi Shift"),
    ]

    for ax, metric, ylabel, title in panel_specs:
        for ctrl in CONTROLLERS:
            st = CONTROLLER_STYLE[ctrl]
            ys = [float(idx[(lvl, ctrl)][f"{metric}_mean"]) for lvl in levels]
            yerr = [float(idx[(lvl, ctrl)][f"{metric}_ci95_hw"]) for lvl in levels]
            ax.errorbar(
                xs,
                ys,
                yerr=yerr,
                color=str(st["color"]),
                marker=str(st["marker"]),
                linestyle=str(st["linestyle"]),
                linewidth=float(st["linewidth"]),
                markersize=float(st["markersize"]),
                zorder=int(st["zorder"]),
                label=ctrl,
            )
        ax.set_xticks(xs)
        ax.set_xticklabels(x_labels, fontsize=7.0)
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    # Subtle callout in panel (d) summarizing Wi-Fi offload shift from None -> Severe
    ax_d = axes[1, 1]
    ho_max = max(
        float(idx[(lvl, c)]["ho_per_s_mean"]) + float(idx[(lvl, c)]["ho_per_s_ci95_hw"])
        for lvl in levels
        for c in CONTROLLERS
    )
    ax_d.set_ylim(0.0, max(ho_max * 1.12, 1.0))
    ao_n = float(idx[("none", "Always-On")]["wifi_offload_pct_mean"])
    ao_s = float(idx[("severe", "Always-On")]["wifi_offload_pct_mean"])
    hy_n = float(idx[("none", "Proposed-Hyst")]["wifi_offload_pct_mean"])
    hy_s = float(idx[("severe", "Proposed-Hyst")]["wifi_offload_pct_mean"])
    ql_n = float(idx[("none", "Proposed-QL")]["wifi_offload_pct_mean"])
    ql_s = float(idx[("severe", "Proposed-QL")]["wifi_offload_pct_mean"])
    ax_d.text(
        0.97,
        0.04,
        "Wi-Fi Offload (None→Severe):\n"
        f"  Always-On: {ao_n:.1f}%→{ao_s:.1f}%\n"
        f"  Prop.-Hyst: {hy_n:.1f}%→{hy_s:.1f}%\n"
        f"  Prop.-QL: {ql_n:.1f}%→{ql_s:.1f}%",
        transform=ax_d.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.1,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#bbbbbb", alpha=0.92),
    )

    _add_suptitle_and_shared_legend(
        fig,
        f"Impact of Optical Link Blockage Severity (Daylight, 10 UEs, {_seed_label(n_seeds)}, 95% CI)",
    )
    return _save_figure(fig, fig_dir, "fig2_blockage_sweep_rq1")


# =============================================================================
# FIGURE 3: ORIENTATION & MOBILITY ROBUSTNESS (RQ1 + RQ3)
# =============================================================================

def plot_fig3_orientation_mobility(
    orient_summary_path: Path,
    mode_summary_path: Path,
    fig_dir: Path,
) -> list[Path]:
    o_rows = _load_summary_csv(orient_summary_path)
    m_rows = _load_summary_csv(mode_summary_path)
    o_idx = _index_summary(o_rows)
    m_idx = _index_summary(m_rows)
    n_seeds = int(o_rows[0]["n_seeds"]) if o_rows else 0

    speeds = [0.1, 1.0, 2.5, 5.0]
    speed_arr = np.array(speeds, dtype=float)
    five_ctrls = [
        "Always-On",
        "Blockage-Blind",
        "Greedy-EE",
        "Proposed-Hyst",
        "Proposed-QL",
    ]

    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE_IEEE, layout="constrained")

    # (a) System EE vs. Speed: Fixed 0 deg (hollow/thin) vs. Soltani 3D Tilt (filled/bold)
    # (b) Outage Probability vs. Speed: Same Fixed vs. Soltani 3D Tilt comparison
    for ax, metric, ylabel, title in (
        (axes[0, 0], "ee_mbits_per_j", "System EE (Mbits/J)", "(a) System EE: Fixed 0° vs. 3D Tilt"),
        (axes[0, 1], "outage_pct", "Outage Probability (%)", "(b) Outage: Fixed 0° vs. 3D Tilt"),
    ):
        for ctrl in five_ctrls:
            st = CONTROLLER_STYLE[ctrl]
            # Fixed upward (hollow markers, thinner lines)
            y_fix = [float(o_idx[(f"fixed_{s:.1f}mps", ctrl)][f"{metric}_mean"]) for s in speeds]
            e_fix = [float(o_idx[(f"fixed_{s:.1f}mps", ctrl)][f"{metric}_ci95_hw"]) for s in speeds]
            ax.errorbar(
                speed_arr,
                y_fix,
                yerr=e_fix,
                color=str(st["color"]),
                marker=str(st["marker"]),
                markerfacecolor="white",
                markeredgewidth=0.9,
                linestyle=str(st["linestyle"]),
                linewidth=0.95,
                markersize=float(st["markersize"]) * 0.92,
                alpha=0.72,
                zorder=int(st["zorder"]) - 1,
            )
            # Soltani 3D tilt (filled markers, bold lines)
            y_tlt = [float(o_idx[(f"tilt_{s:.1f}mps", ctrl)][f"{metric}_mean"]) for s in speeds]
            e_tlt = [float(o_idx[(f"tilt_{s:.1f}mps", ctrl)][f"{metric}_ci95_hw"]) for s in speeds]
            ax.errorbar(
                speed_arr,
                y_tlt,
                yerr=e_tlt,
                color=str(st["color"]),
                marker=str(st["marker"]),
                linestyle=str(st["linestyle"]),
                linewidth=float(st["linewidth"]),
                markersize=float(st["markersize"]),
                zorder=int(st["zorder"]) + 1,
            )
        ax.set_xticks(speed_arr)
        ax.set_xticklabels([f"{s:.1f}" for s in speeds])
        ax.set_xlabel("User Speed (m/s)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    # Compact encoding key on panel (a) with clean y=0 baseline headroom
    ee_max_3a = max(
        float(o_idx[(f"{pfx}_{s:.1f}mps", c)]["ee_mbits_per_j_mean"])
        + float(o_idx[(f"{pfx}_{s:.1f}mps", c)]["ee_mbits_per_j_ci95_hw"])
        for pfx in ("fixed", "tilt")
        for s in speeds
        for c in five_ctrls
    )
    axes[0, 0].set_ylim(0.0, max(ee_max_3a * 1.10, 1.0))
    style_handles = [
        Line2D([0], [0], color="#333333", marker="o", markerfacecolor="white", lw=0.95, ms=4.0, label="Fixed 0° (hollow/thin)"),
        Line2D([0], [0], color="#333333", marker="o", markerfacecolor="#333333", lw=1.6, ms=4.2, label="Soltani 3D tilt (filled/bold)"),
    ]
    axes[0, 0].legend(
        handles=style_handles,
        loc="upper right",
        fontsize=6.1,
        frameon=True,
        framealpha=0.92,
        handlelength=1.5,
    )

    # (c) Handover Rate vs. Speed (Soltani tilt across all 6 controllers)
    ax = axes[1, 0]
    for ctrl in CONTROLLERS:
        st = CONTROLLER_STYLE[ctrl]
        ys = [float(o_idx[(f"tilt_{s:.1f}mps", ctrl)]["ho_per_s_mean"]) for s in speeds]
        yerr = [float(o_idx[(f"tilt_{s:.1f}mps", ctrl)]["ho_per_s_ci95_hw"]) for s in speeds]
        ax.errorbar(
            speed_arr,
            ys,
            yerr=yerr,
            color=str(st["color"]),
            marker=str(st["marker"]),
            linestyle=str(st["linestyle"]),
            linewidth=float(st["linewidth"]),
            markersize=float(st["markersize"]),
            zorder=int(st["zorder"]),
        )
    ax.set_xticks(speed_arr)
    ax.set_xticklabels([f"{s:.1f}" for s in speeds])
    ax.set_xlabel("User Speed (m/s)")
    ax.set_ylabel("Handover Rate (HO/s)")
    ax.set_title("(c) Handover Rate vs. Speed (3D Tilt)")

    # (d) Mobility Mode Impact (constant, varying, varying_pause)
    ax = axes[1, 1]
    m_modes = ["constant", "varying", "varying_pause"]
    m_labels = ["Constant", "Varying", "Varying +\nPause"]
    xm = np.arange(len(m_modes), dtype=float)
    bw = 0.13
    for c_i, ctrl in enumerate(CONTROLLERS):
        st = CONTROLLER_STYLE[ctrl]
        means = [float(m_idx[(mm, ctrl)]["ee_mbits_per_j_mean"]) for mm in m_modes]
        hws = [float(m_idx[(mm, ctrl)]["ee_mbits_per_j_ci95_hw"]) for mm in m_modes]
        offset = (c_i - (len(CONTROLLERS) - 1) / 2.0) * bw
        ax.bar(
            xm + offset,
            means,
            bw,
            yerr=hws,
            capsize=1.6,
            error_kw=dict(ecolor="#222222", lw=0.65),
            color=str(st["color"]),
            edgecolor="#222222",
            linewidth=0.35,
        )
    ax.set_xticks(xm)
    ax.set_xticklabels(m_labels)
    ax.set_xlabel("Mobility Profile")
    ax.set_ylabel("System EE (Mbits/J)")
    ax.set_title("(d) System EE vs. Mobility Mode (3D Tilt)")
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")

    _add_suptitle_and_shared_legend(
        fig,
        f"Device Orientation & Mobility Robustness (Daylight, 10 UEs, {_seed_label(n_seeds)}, 95% CI)",
    )
    return _save_figure(fig, fig_dir, "fig3_orientation_mobility_rq1_rq3")


# =============================================================================
# FIGURE 4: USER DENSITY SCALING & WI-FI CONGESTION CAP (RQ3)
# =============================================================================

def plot_fig4_user_density(summary_path: Path, fig_dir: Path) -> list[Path]:
    rows = _load_summary_csv(summary_path)
    idx = _index_summary(rows)
    n_seeds = int(rows[0]["n_seeds"]) if rows else 0

    densities = [5, 10, 15, 20, 25, 30]
    xd = np.array(densities, dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE_IEEE, layout="constrained")

    # (a) System EE Scaling (Daylight solid/bold vs. Nighttime lower cluster hollow/thin)
    ax = axes[0, 0]
    day_max = 0.0
    ngt_max = 0.0
    for ctrl in CONTROLLERS:
        st = CONTROLLER_STYLE[ctrl]
        y_day = [float(idx[(f"day_{u}ue", ctrl)]["ee_mbits_per_j_mean"]) for u in densities]
        e_day = [float(idx[(f"day_{u}ue", ctrl)]["ee_mbits_per_j_ci95_hw"]) for u in densities]
        y_ngt = [float(idx[(f"night_{u}ue", ctrl)]["ee_mbits_per_j_mean"]) for u in densities]
        e_ngt = [float(idx[(f"night_{u}ue", ctrl)]["ee_mbits_per_j_ci95_hw"]) for u in densities]
        day_max = max(day_max, max(m + h for m, h in zip(y_day, e_day)))
        ngt_max = max(ngt_max, max(m + h for m, h in zip(y_ngt, e_ngt)))

        ax.errorbar(
            xd,
            y_day,
            yerr=e_day,
            color=str(st["color"]),
            marker=str(st["marker"]),
            linestyle=str(st["linestyle"]),
            linewidth=float(st["linewidth"]),
            markersize=float(st["markersize"]),
            zorder=int(st["zorder"]) + 1,
        )
        ngt_kwargs: dict[str, object] = {
            "color": str(st["color"]),
            "marker": str(st["marker"]),
            "linestyle": "--",
            "linewidth": 0.9,
            "markersize": float(st["markersize"]) * 0.85,
            "alpha": 0.72,
            "zorder": int(st["zorder"]) - 1,
        }
        if str(st["marker"]) != "x":
            ngt_kwargs["markerfacecolor"] = "white"
            ngt_kwargs["markeredgewidth"] = 0.85
        ax.errorbar(xd, y_ngt, yerr=e_ngt, **ngt_kwargs)

    ax.set_xticks(xd)
    ax.set_ylim(0.0, max(day_max * 1.28, 1.0))
    ax.set_xlabel("Number of Users (UEs)")
    ax.set_ylabel("System EE (Mbits/J)")
    ax.set_title("(a) System EE: Daylight vs. Nighttime")
    ax.text(
        0.97,
        0.96,
        "Upper (filled): Daylight (0 W LED)\nLower (hollow): Nighttime (144 W LED)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.0,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor="#bbbbbb", alpha=0.92),
    )

    # (b) Daylight 5th-Percentile Throughput (P5 Mbps) vs. User Density
    ax = axes[0, 1]
    jfi_hyst = [float(idx[(f"day_{u}ue", "Proposed-Hyst")]["jfi_mean"]) for u in densities]
    jfi_ql = [float(idx[(f"day_{u}ue", "Proposed-QL")]["jfi_mean"]) for u in densities]
    for ctrl in CONTROLLERS:
        st = CONTROLLER_STYLE[ctrl]
        ys = [float(idx[(f"day_{u}ue", ctrl)]["p5_throughput_mbps_mean"]) for u in densities]
        yerr = [float(idx[(f"day_{u}ue", ctrl)]["p5_throughput_mbps_ci95_hw"]) for u in densities]
        ax.errorbar(
            xd,
            ys,
            yerr=yerr,
            color=str(st["color"]),
            marker=str(st["marker"]),
            linestyle=str(st["linestyle"]),
            linewidth=float(st["linewidth"]),
            markersize=float(st["markersize"]),
            zorder=int(st["zorder"]),
        )
    ax.axhline(10.0, color="#c53030", linestyle=":", linewidth=0.9, alpha=0.75)
    ax.set_xticks(xd)
    ax.set_xlabel("Number of Users (UEs)")
    ax.set_ylabel("5th-Pct Throughput (Mbps)")
    ax.set_title("(b) Daylight P5 Rate (Starvation Check)")
    ax.text(
        0.97,
        0.95,
        f"Daylight JFI (5–30 UEs):\n"
        f"  Prop.-Hyst: {min(jfi_hyst):.3f}–{max(jfi_hyst):.3f}\n"
        f"  Prop.-QL: {min(jfi_ql):.3f}–{max(jfi_ql):.3f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.2,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#bbbbbb", alpha=0.90),
    )

    # (c) Daylight Outage Probability (%) vs. User Density
    ax = axes[1, 0]
    for ctrl in CONTROLLERS:
        st = CONTROLLER_STYLE[ctrl]
        ys = [float(idx[(f"day_{u}ue", ctrl)]["outage_pct_mean"]) for u in densities]
        yerr = [float(idx[(f"day_{u}ue", ctrl)]["outage_pct_ci95_hw"]) for u in densities]
        ax.errorbar(
            xd,
            ys,
            yerr=yerr,
            color=str(st["color"]),
            marker=str(st["marker"]),
            linestyle=str(st["linestyle"]),
            linewidth=float(st["linewidth"]),
            markersize=float(st["markersize"]),
            zorder=int(st["zorder"]),
        )
    ax.set_xticks(xd)
    ax.set_xlabel("Number of Users (UEs)")
    ax.set_ylabel("Outage Probability (%)")
    ax.set_title("(c) Daylight Outage Probability")

    # (d) Daylight Wi-Fi Offload (%) + Secondary-Axis Cap Enforcement Bars
    ax = axes[1, 1]
    ax2 = ax.twinx()
    ax2.grid(False)

    cap_hyst = [float(idx[(f"day_{u}ue", "Proposed-Hyst")]["wifi_cap_enforced_count_mean"]) for u in densities]
    cap_ql = [float(idx[(f"day_{u}ue", "Proposed-QL")]["wifi_cap_enforced_count_mean"]) for u in densities]
    bar_w = 1.1
    b_h = ax2.bar(
        xd - bar_w / 2.0,
        cap_hyst,
        bar_w,
        color=str(CONTROLLER_STYLE["Proposed-Hyst"]["color"]),
        alpha=0.22,
        edgecolor=str(CONTROLLER_STYLE["Proposed-Hyst"]["color"]),
        linewidth=0.6,
        zorder=1,
        label="Cap Enf. (Hyst)",
    )
    b_q = ax2.bar(
        xd + bar_w / 2.0,
        cap_ql,
        bar_w,
        color=str(CONTROLLER_STYLE["Proposed-QL"]["color"]),
        alpha=0.22,
        edgecolor=str(CONTROLLER_STYLE["Proposed-QL"]["color"]),
        linewidth=0.6,
        zorder=1,
        label="Cap Enf. (QL)",
    )
    max_cap = max(cap_hyst + cap_ql + [1.0])
    ax2.set_ylim(0.0, max_cap * 1.50)
    ax2.set_ylabel("Wi-Fi Cap Enforced (events)", fontsize=7.8, color="#4a5568")
    ax2.tick_params(axis="y", labelcolor="#4a5568")

    # Ensure primary line axis draws cleanly on top of translucent bars
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)

    wf_max_d = 0.0
    for ctrl in CONTROLLERS:
        st = CONTROLLER_STYLE[ctrl]
        ys = [float(idx[(f"day_{u}ue", ctrl)]["wifi_offload_pct_mean"]) for u in densities]
        yerr = [float(idx[(f"day_{u}ue", ctrl)]["wifi_offload_pct_ci95_hw"]) for u in densities]
        wf_max_d = max(wf_max_d, max(m + h for m, h in zip(ys, yerr)))
        ax.errorbar(
            xd,
            ys,
            yerr=yerr,
            color=str(st["color"]),
            marker=str(st["marker"]),
            linestyle=str(st["linestyle"]),
            linewidth=float(st["linewidth"]),
            markersize=float(st["markersize"]),
            zorder=int(st["zorder"]) + 2,
        )
    ax.set_xticks(xd)
    ax.set_ylim(0.0, max(wf_max_d * 1.15, 10.0))
    ax.set_xlabel("Number of Users (UEs)")
    ax.set_ylabel("Wi-Fi Offload Time (%)")
    ax.set_title("(d) Wi-Fi Offload & Cap Enforcement")
    ax.legend(
        handles=[b_h, b_q],
        loc="upper right",
        ncol=2,
        fontsize=6.0,
        frameon=True,
        framealpha=0.92,
        handlelength=1.1,
        columnspacing=0.8,
    )

    _add_suptitle_and_shared_legend(
        fig,
        f"User Density Scaling & Wi-Fi Congestion Protection (5–30 UEs, {_seed_label(n_seeds)}, 95% CI)",
    )
    return _save_figure(fig, fig_dir, "fig4_user_density_rq3")


# =============================================================================
# ORCHESTRATOR & CLI
# =============================================================================

def generate_all_figures(out_dir: str | Path) -> list[Path]:
    """
    Render all IEEE Week 6 figures whose required summary CSVs exist in
    {out_dir}/summary/, saving .pdf and 600 dpi .png into {out_dir}/figures/.
    """
    configure_ieee_style()
    base = Path(out_dir)
    summary_dir = base / "summary"
    fig_dir = base / "figures"
    generated: list[Path] = []

    lighting_csv = summary_dir / "week6_lighting_summary.csv"
    if lighting_csv.is_file():
        paths = plot_fig1_ambient_lighting(lighting_csv, fig_dir)
        generated.extend(paths)
        print(f"Generated {paths[0].name} & {paths[1].name}")

    blockage_csv = summary_dir / "week6_blockage_summary.csv"
    if blockage_csv.is_file():
        paths = plot_fig2_blockage_sweep(blockage_csv, fig_dir)
        generated.extend(paths)
        print(f"Generated {paths[0].name} & {paths[1].name}")

    orient_csv = summary_dir / "week6_mobility_orient_summary.csv"
    mode_csv = summary_dir / "week6_mobility_mode_summary.csv"
    if orient_csv.is_file() and mode_csv.is_file():
        paths = plot_fig3_orientation_mobility(orient_csv, mode_csv, fig_dir)
        generated.extend(paths)
        print(f"Generated {paths[0].name} & {paths[1].name}")

    density_csv = summary_dir / "week6_density_summary.csv"
    if density_csv.is_file():
        paths = plot_fig4_user_density(density_csv, fig_dir)
        generated.extend(paths)
        print(f"Generated {paths[0].name} & {paths[1].name}")

    if not generated:
        print(f"No Week 6 summary CSVs found in {summary_dir}; no figures generated.")
    return generated


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate IEEE two-column Week 6 figures from summary CSVs."
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="outputs/week6",
        help="Week 6 output directory containing summary/ (default: outputs/week6).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> list[Path]:
    args = parse_args(argv)
    return generate_all_figures(args.out_dir)


if __name__ == "__main__":
    main()
