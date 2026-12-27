# Week 8 Manuscript Build Manifest (`final/week8-submission`)

- **Build Timestamp:** `2026-12-27T14:27:43+05:30`
- **Repository:** `HLWNet-Sleep-LB-LiFi-Research-` (`https://github.com/Samindra-Herath/HLWNet-Sleep-LB-LiFi-Research-`)
- **Base Anchor:** `v0.7-manuscript-draft` (`d04cacb`) on working branch `final/week8-submission`
- **Ancestor Freeze Tags:** `v0.6.2-code-frozen` (`85fd636`), `v0.6.3-week6-final` (`d4544c0`)
- **Planned Release Tag:** `v1.0.0` *(final merge commit SHA and release tag are recorded in the external `week8_end_to_end_report.md` to avoid self-referential hashes)*
- **Target Venue (`D1`):** `ieee_journal` (`\documentclass[journal]{IEEEtran}`, two-column, biographies omitted, hard cap `<= 10` pages)
- **Final Title (`D2`):** *Stability-Constrained AP-Sleep Load Balancing for Orientation- and Blockage-Prone Hybrid LiFi/Wi-Fi Networks*
- **Authors (`D6`):** Samindra Herath (ORCID `0009-0008-2892-0788`), Tharushi Dilhara, Kimuthu Gajanayake — Faculty of Computing and Technology, University of Kelaniya, Sri Lanka
- **Canonical Output PDF:** `paper/submission_final.pdf` (obsolete `paper/draft_v1.pdf` removed via `git rm` per `D5_keep_draft_v1_pdf=false`)
- **Exploratory Branch Policy (`D3`):** `exp/serial-wake-blackout` (`4339e16`, dev seeds `200–214`) preserved unmerged (`D3_push_archived_exp_branch=true`)
- **Confirmatory Data Source (Read-Only):** `outputs/week6_final/` (`38` committed files, locked test seeds `300–314`, `n = 15`, `27` unique operating points, zero new confirmatory simulations run)

---

## Compiler, Font, Page-Cap & Lint Audit

- **Compiler:** `Tectonic 0.17.0+20260731` (`A:\Tools\Tectonic\tectonic.exe`, `TECTONIC_CACHE_DIR=A:\Tools\Tectonic\cache`)
- **LaTeX / BibTeX Log Check:** `0` fatal errors, `0` undefined citations or `\ref{}`, `0` BibTeX warnings, `0` overfull `\hbox`, `0` overfull `\vbox`
- **Canonical PDF (`paper/submission_final.pdf`):**
  - **Pages:** `10` (`<= 10` cap), `612 x 792 pts (letter)`
  - **File Size:** `702,130` bytes
  - **SHA-256:** `54f98073230fc3f0bab4ad9d640a58a6b662f7c887db04a6f8eae44677d5c575`
  - **Fonts (`pdffonts`):** `50` embedded font entries (`emb=yes`), `0` `Type 3` fonts
- **Automated Linter (`paper/lint_manuscript.py`):**
  - Target PDF updated from `paper/draft_v1.pdf` to `paper/submission_final.pdf` (zero changes to any of the 11 disclosure/overclaim rules).
  - Result: `[PASS] PDF page count: 10 <= 10 (zero Type 3 fonts)` / `LINT PASSED: 0 violations across all 11 disclosure/overclaim rules (24 verified refs).`
- **Visual QA:** All 10 pages of `paper/submission_final.pdf` and all 6 vector PDFs in `paper/figures/` inspected at high resolution:
  - Fixed Fig. 1 (`fig1_ee_vs_lighting.pdf`) bottom-right legend vs. provenance-tag overlap via paper-side hook in `paper/export_paper_figures.py` (locked `plot_week6_figures.py` untouched).
  - Fixed Fig. 2 (`fig2_ee_flip_tradeoff.pdf`) panel `(b)` internal cross-reference (`see Fig. 6 for break-even k*`) via `paper/make_paper_fig2.py`; explicit signed ticks `−70%` to `−30%` preserved.
  - Removed internal `"Phase 2.1"` label from Fig. 5 (`fig5_appendix_switching_cost.pdf`) footnote via paper-side hook in `paper/export_paper_figures.py`.
  - Aligned captions in `paper/main.tex` verbatim with rendered figures (`Fig. 1` blue checkmarks/red crosses, `Fig. 2` lighting modes + nighttime power breakdown, `Fig. 5` 4-panel 6-cause breakdown).
  - Page 10 left and right columns balanced symmetrically with all 24 IEEE-abbreviated references (`[1]`–`[24]`) fitting cleanly on Page 10.

---

## Stage 1–4 Technical Fixes & Gates Summary

- **Stage 1 Metadata & IEEE AI Disclosure:** Removed all 3 `TODO` placeholders (`0` hits); finalized author block, funding, repo URL (`v1.0.0`), and complete IEEE Generative AI Use Disclosure (Human Gate H1 verified `24/24` refs, `% PENDING_HUMAN_VERIFICATION` removed).
- **Stage 2A Parameter & Rounding Fixes:** Corrected Section IV-A `ProposedAssociator` parameters in `paper/main.tex` to match frozen `config.py`/`algorithms.py` (`Wi-Fi offload penalty 1.75`, `VHO return margin 1.35`, `>= 20.5 dB` smoothed SINR; defined `\beta=1.0`); fixed nominal Daylight EE gain rounding (`+46.4%`, exact CSV `+46.44%`); completed Eq. (1)/(3) notation (`m = -ln(2)/ln(cos Phi_{1/2}) = 1`, `T_s(psi) g(psi)`, zero gain outside FOV); reported `2^{16}=65,536` complexity contrast and frozen Week 6 per-episode `wall_clock_s` (`1.96 s` `Proposed-Hyst` vs. `3.86 s` `Greedy-EE (+PA+G)` vs. `8.84 s` `Greedy-EE`, Python `3.11.9` / NumPy `2.4.6`, AMD Ryzen 5 5500H, noting per-decision timing was not logged separately).
- **Stage 2B/2D/2E:** Added explicit **RQ1 / RQ2 / RQ3** answers in Conclusion, candid `49.19×` / `73.08×` break-even decision-boundary defense (conceding `BB+PA` raw `1×` win on `27/27`, clarifying shared `ProposedAssociator` gains, replacing `"LED driver thermal cycling"` with unmodeled/unmeasured SDN/MAC signaling, firmware wake churn, and transceiver/AFE wear/thermal cycling), and all required limitation boundaries.
- **Golden Freeze Verification (Stage 4.7):**
  - `git diff v0.6.3-week6-final -- outputs/week6_final/` -> `0` lines
  - `git diff v0.6.2-code-frozen -- outputs/qtable_week4.npy` -> `0` lines
  - `outputs/week6_final` file count -> `38`
  - `outputs/qtable_week4.npy` SHA-256 -> `d7fec7d701dbeb6d8aace741c25881b4543fed02e7d15c180217e26906b6045d`
  - Whole-repo exclusion diff vs. `v0.7-manuscript-draft` -> `0` lines
