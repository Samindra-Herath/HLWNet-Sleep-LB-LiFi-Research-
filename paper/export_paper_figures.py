"""
paper/export_paper_figures.py
Stage 2 reproducible figure pipeline wrapper.
Generates all 6 --no-suptitle vector PDFs from read-only outputs/week6_final/
into a temporary staging directory, copies only the 6 PDFs into paper/figures/,
applies the Stage 2 panel (b) fix for Fig. 2 (via paper/make_paper_fig2.py),
and corrects Fig. 4's constrained-layout top rect so its PASS/FAIL legend box
never clips at the top PDF margin — all without touching plot_week6_figures.py
or outputs/week6_final/.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import shutil
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
PAPER_DIR = Path(__file__).resolve().parent
for p in (str(ROOT_DIR), str(PAPER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import plot_week6_figures as pw6
from analyze_week6_stats import FROZEN_DEDUP_MAPPING, PRIMARY_HYPOTHESES
from make_paper_fig2 import make_fig2


def render_clean_fig4(
    holm_csv_path: Path,
    out_pdf: Path,
    provenance_tag: str,
    qa_png: Path | None = None,
) -> None:
    """Render Fig. 4 (--no-suptitle) with ample top margin so the PASS/FAIL legend is unclipped."""
    pw6.configure_ieee_style()
    with holm_csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    idx = {(r["claim_id"], r["point_id"]): r for r in rows}

    claim_ids = [str(h["id"]) for h in PRIMARY_HYPOTHESES]
    thresholds = {str(h["id"]): int(h["min_pass_count"]) for h in PRIMARY_HYPOTHESES}
    point_ids = [
        str(e["point_id"])
        for e in FROZEN_DEDUP_MAPPING
        if (claim_ids[0], str(e["point_id"])) in idx
    ]
    n_rows = len(claim_ids)
    n_cols = len(point_ids)

    fig, ax = plt.subplots(figsize=(pw6.IEEE_DOUBLE_W, 3.85), layout="constrained")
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
        [pw6.POINT_SHORT_LABELS.get(pid, pid) for pid in point_ids],
        rotation=55,
        ha="right",
        fontsize=6.2,
    )
    ax.set_yticks(np.arange(n_rows) + 0.5)
    ax.set_yticklabels([pw6.HYP_ROW_LABELS.get(cid, cid) for cid in claim_ids], fontsize=6.4)
    ax.tick_params(axis="x", length=2.0, pad=1.5)
    ax.tick_params(axis="y", length=0.0, pad=3.0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    n_pass_total = sum(pass_counts.values())
    n_tot = n_rows * n_cols
    leg_handles = [
        Patch(
            facecolor=col_pass,
            edgecolor="#ffffff",
            label=rf"PASS: $p_{{\mathrm{{Holm}}}} < 0.05$ ({n_pass_total}/{n_tot})",
        ),
        Patch(
            facecolor=col_fail,
            edgecolor="#ffffff",
            label=rf"FAIL: $p_{{\mathrm{{Holm}}}} \geq 0.05$ ({n_tot - n_pass_total}/{n_tot})",
        ),
    ]
    # Place legend cleanly inside the top margin band so it never clips
    engine = fig.get_layout_engine()
    if engine is not None:
        engine.set(rect=(0.0, 0.032, 1.0, 0.915))
    fig.legend(
        handles=leg_handles,
        loc="upper right",
        bbox_to_anchor=(0.992, 0.988),
        ncol=2,
        fontsize=6.3,
        frameon=True,
        framealpha=0.96,
        edgecolor="#bbbbbb",
        fancybox=False,
        borderpad=0.26,
    )
    pw6._add_provenance_corner_tag(fig, provenance_tag)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf")
    if qa_png is not None:
        qa_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(qa_png, format="png", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 paper figure export wrapper.")
    parser.add_argument("--in-dir", type=Path, default=ROOT_DIR / "outputs" / "week6_final")
    parser.add_argument("--out-dir", type=Path, default=PAPER_DIR / "figures")
    parser.add_argument(
        "--stage-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "w6_fig_stage",
    )
    parser.add_argument(
        "--fig2-mode",
        choices=["signed_ticks", "rename_reduction"],
        default="signed_ticks",
    )
    args = parser.parse_args()

    args.stage_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export all 6 baseline --no-suptitle figures to temp staging dir
    # Paper-side polish hook (never modifies locked plot_week6_figures.py):
    #   - fig1: separate panel (b) bottom legend from bottom-right provenance tag
    #   - fig5: remove internal "Phase 2.1" wording from camera-ready footnote
    orig_save = pw6._save_figure

    def _polished_save(fig: plt.Figure, fig_dir: Path, stem: str) -> list[Path]:
        if stem == "fig1_ee_vs_lighting":
            engine = fig.get_layout_engine()
            if engine is not None:
                engine.set(rect=(0.0, 0.068, 1.0, 0.792))
            if len(fig.axes) >= 2:
                leg = fig.axes[1].get_legend()
                if leg is not None:
                    leg.set_bbox_to_anchor((0.5, -0.275))
        elif stem == "fig5_appendix_switching_cost":
            for txt in fig.texts:
                s = txt.get_text()
                if "Phase 2.1 note:" in s:
                    txt.set_text(s.replace("Phase 2.1 note:", "Note:"))
        return orig_save(fig, fig_dir, stem)

    pw6._save_figure = _polished_save
    try:
        pw6.generate_all_figures(args.in_dir, fig_dir=args.stage_dir, no_suptitle=True)
    finally:
        pw6._save_figure = orig_save

    # 2. Copy only *.pdf into paper/figures/
    expected_pdfs = [
        "fig1_ee_vs_lighting.pdf",
        "fig2_ee_flip_tradeoff.pdf",
        "fig3_outage_p5_sweeps.pdf",
        "fig4_holm_heatmap.pdf",
        "fig5_appendix_switching_cost.pdf",
        "fig6_outage_causes.pdf",
    ]
    for name in expected_pdfs:
        src = args.stage_dir / name
        assert src.is_file(), f"Missing staged PDF: {src}"
        shutil.copy2(src, args.out_dir / name)

    # 3. Overwrite Fig. 2 with fixed signed_ticks panel (b)
    make_fig2(
        args.in_dir,
        args.out_dir / "fig2_ee_flip_tradeoff.pdf",
        mode=args.fig2_mode,
        qa_png=args.stage_dir / "fig2_ee_flip_tradeoff.png",
    )

    # 4. Overwrite Fig. 4 with unclipped legend band
    prov_tag = pw6.build_manifest_tag(args.in_dir)
    render_clean_fig4(
        args.in_dir / "stats" / "primary_holm_M216.csv",
        args.out_dir / "fig4_holm_heatmap.pdf",
        provenance_tag=prov_tag,
        qa_png=args.stage_dir / "fig4_holm_heatmap.png",
    )

    print(f"Exported {len(expected_pdfs)} publication-clean PDFs into {args.out_dir}")


if __name__ == "__main__":
    main()
