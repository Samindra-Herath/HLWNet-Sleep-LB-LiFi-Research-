"""
paper/make_paper_fig2.py
Stage 2: Regenerate paper/figures/fig2_ee_flip_tradeoff.pdf with --no-suptitle
and unambiguous panel (b) x-axis ticks/label (signed_ticks or rename_reduction),
strictly reading from read-only outputs/week6_final/ CSVs and leaving
outputs/week6_final/ completely untouched.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import plot_week6_figures as pw6


def make_fig2(
    in_dir: Path,
    out_pdf: Path,
    mode: str = "signed_ticks",
    qa_png: Path | None = None,
) -> dict[str, object]:
    if mode not in {"signed_ticks", "rename_reduction"}:
        raise ValueError(f"Unsupported fig2_fix_mode: {mode}")

    pw6.configure_ieee_style()
    # Explicitly assert embedded TrueType fonts (zero Type 3 fonts)
    assert plt.rcParams["pdf.fonttype"] == 42
    assert plt.rcParams["ps.fonttype"] == 42

    summary_dir = in_dir / "summary"
    holm_csv_path = in_dir / "stats" / "primary_holm_M216.csv"
    provenance_tag = pw6.build_manifest_tag(in_dir)

    pts, pt_lookup, _ = pw6._load_27_point_summary_lookup(summary_dir)
    assert len(pts) == 27, f"Expected 27 unique points, got {len(pts)}"

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(pw6.IEEE_DOUBLE_W, 3.65),
        layout="constrained",
    )
    ax_a.set_axisbelow(True)
    ax_b.set_axisbelow(True)

    c_prim = "Proposed-Hyst"
    c_bbpa = "Blockage-Blind (full-cap, +Prop. Assoc)"
    c_grdg = "Greedy-EE (+Prop. Assoc + Guards)"

    # Panel (a): Absolute space — identical data to plot_week6_figures.py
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
        st = pw6.CONTROLLER_STYLE[ctrl]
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
        "Better (\u2191EE, \u2193Flips)",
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
        f"Gray links: {pw6.display_name(c_bbpa)} \u2192 {pw6.display_name(c_prim)}",
        transform=ax_a.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.7,
        bbox=dict(
            boxstyle="square,pad=0.24",
            facecolor="#ffffff",
            edgecolor="#bbbbbb",
            lw=0.55,
            alpha=0.94,
        ),
    )

    # Panel (b): Paired Relative Trade-Off with explicit signed ticks or renamed reduction axis
    ax_b.axhspan(0.0, 14.0, xmin=0.0, xmax=1.0, color="#edf7ed", alpha=0.72, zorder=0)
    ax_b.axhline(0.0, color="#333333", linestyle="--", linewidth=0.75, zorder=2)

    rel_stats: dict[str, tuple[list[float], list[float]]] = {}
    for comp in (c_grdg, c_bbpa):
        st = pw6.CONTROLLER_STYLE[comp]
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

        x_plot = d_fl if mode == "signed_ticks" else [-v for v in d_fl]
        ax_b.scatter(
            x_plot,
            d_ee,
            s=28,
            color=str(st["color"]),
            marker=str(st["marker"]),
            edgecolor="#222222",
            linewidth=0.45,
            zorder=5,
        )

    g_fl, g_ee = rel_stats[c_grdg]
    b_fl, b_ee = rel_stats[c_bbpa]
    n_winwin = sum(1 for df, de in zip(g_fl, g_ee) if df < 0.0 and de > 0.0)
    with holm_csv_path.open("r", newline="", encoding="utf-8") as f:
        p4_rows = [r for r in csv.DictReader(f) if str(r["claim_id"]).strip() == "P4"]
    n_p4_pass = sum(1 for r in p4_rows if str(r["decision"]).strip().upper() == "PASS")
    p4_banner = (
        f"{n_winwin}/{len(pts)} point estimates; "
        f"{n_p4_pass}/{len(p4_rows)} Holm-significant (P4)"
    )

    ee_lo, ee_hi = min(b_ee), max(b_ee)
    fl_lo, fl_hi = min(b_fl), max(b_fl)

    ax_b.set_ylim(-35.5, 13.0)
    if mode == "signed_ticks":
        ax_b.set_xlim(-79.0, -30.0)
        tick_locs = [-70, -60, -50, -40, -30]
        ax_b.xaxis.set_major_locator(FixedLocator(tick_locs))
        ax_b.xaxis.set_major_formatter(
            FixedFormatter([f"\u2212{abs(t)}%" for t in tick_locs])
        )
        ax_b.set_xlabel(f"Relative Flip Change of {pw6.display_name(c_prim)} (%)")
        text_x = -77.2
    else:
        ax_b.set_xlim(79.0, 30.0)
        tick_locs = [70, 60, 50, 40, 30]
        ax_b.xaxis.set_major_locator(FixedLocator(tick_locs))
        ax_b.xaxis.set_major_formatter(FixedFormatter([f"{t}%" for t in tick_locs]))
        ax_b.set_xlabel(f"AP Flip Reduction of {pw6.display_name(c_prim)} (%)")
        text_x = 77.2

    ax_b.set_ylabel(f"Relative EE Change of {pw6.display_name(c_prim)} (%)")
    ax_b.set_title(f"(b) Paired Relative Trade-Off (All {len(pts)} Points)")
    ax_b.text(
        text_x,
        11.6,
        p4_banner,
        fontsize=6.1,
        fontweight="bold",
        color="#1b5e20",
        ha="left",
        va="top",
    )
    ax_b.text(
        text_x,
        -34.2,
        f"Nominal 1\u00d7 vs. {pw6.display_name(c_bbpa)}: {ee_hi:+.1f}% to {ee_lo:+.1f}% EE\n"
        f"for {fl_hi:+.1f}% to {fl_lo:+.1f}% AP flips (see Fig. 6 for break-even k*)",
        fontsize=5.7,
        color="#7f1d1d",
        ha="left",
        va="bottom",
        bbox=dict(
            boxstyle="square,pad=0.22",
            facecolor="#ffffff",
            edgecolor="#e2b4b4",
            lw=0.55,
            alpha=0.94,
        ),
    )

    leg_handles = [
        Line2D(
            [0], [0],
            marker=str(pw6.CONTROLLER_STYLE[c_prim]["marker"]),
            color="none",
            markerfacecolor=str(pw6.CONTROLLER_STYLE[c_prim]["color"]),
            markeredgecolor="#222222",
            markeredgewidth=0.45,
            markersize=5.4,
            label=f"{pw6.display_name(c_prim)} (Primary)",
        ),
        Line2D(
            [0], [0],
            marker=str(pw6.CONTROLLER_STYLE[c_bbpa]["marker"]),
            color="none",
            markerfacecolor=str(pw6.CONTROLLER_STYLE[c_bbpa]["color"]),
            markeredgecolor="#222222",
            markeredgewidth=0.45,
            markersize=5.4,
            label=f"{pw6.display_name(c_bbpa)} [unguarded]",
        ),
        Line2D(
            [0], [0],
            marker=str(pw6.CONTROLLER_STYLE[c_grdg]["marker"]),
            color="none",
            markerfacecolor=str(pw6.CONTROLLER_STYLE[c_grdg]["color"]),
            markeredgecolor="#222222",
            markeredgewidth=0.45,
            markersize=5.4,
            label=f"{pw6.display_name(c_grdg)} [guarded]",
        ),
    ]
    engine = fig.get_layout_engine()
    if engine is not None:
        engine.set(rect=(0.0, 0.032, 1.0, 0.895))

    fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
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
    pw6._add_provenance_corner_tag(fig, provenance_tag)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf")
    if qa_png is not None:
        qa_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(qa_png, format="png", dpi=300)
    plt.close(fig)

    # Assert output PDF differs from frozen outputs/week6_final/figures/fig2_ee_flip_tradeoff.pdf
    orig_pdf = in_dir / "figures" / "fig2_ee_flip_tradeoff.pdf"
    assert orig_pdf.is_file(), f"Missing frozen reference PDF: {orig_pdf}"
    assert out_pdf.read_bytes() != orig_pdf.read_bytes(), (
        "Output paper Fig. 2 PDF bytes are unexpectedly identical to frozen Week 6 PDF!"
    )

    return {
        "mode": mode,
        "n_points": len(pts),
        "p4_winwin": n_winwin,
        "p4_holm_pass": n_p4_pass,
        "bbpa_ee_range": (ee_lo, ee_hi),
        "bbpa_flip_range": (fl_lo, fl_hi),
        "out_pdf": str(out_pdf),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate paper/figures/fig2_ee_flip_tradeoff.pdf with unambiguous panel (b) x-axis."
    )
    parser.add_argument("--in-dir", type=Path, default=ROOT_DIR / "outputs" / "week6_final")
    parser.add_argument(
        "--out-pdf",
        type=Path,
        default=ROOT_DIR / "paper" / "figures" / "fig2_ee_flip_tradeoff.pdf",
    )
    parser.add_argument(
        "--mode",
        choices=["signed_ticks", "rename_reduction"],
        default="signed_ticks",
    )
    parser.add_argument("--qa-png", type=Path, default=None)
    args = parser.parse_args()

    res = make_fig2(args.in_dir, args.out_pdf, mode=args.mode, qa_png=args.qa_png)
    print(f"Regenerated Fig. 2 ({res['mode']}): {res['out_pdf']}")
    print(
        f"  Points={res['n_points']}, P4 win-win={res['p4_winwin']}/27 "
        f"(Holm={res['p4_holm_pass']}/27), "
        f"BB+PA EE={res['bbpa_ee_range'][1]:+.2f}%..{res['bbpa_ee_range'][0]:+.2f}%, "
        f"Flips={res['bbpa_flip_range'][1]:+.2f}%..{res['bbpa_flip_range'][0]:+.2f}%"
    )


if __name__ == "__main__":
    main()
