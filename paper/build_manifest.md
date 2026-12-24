# Week 7 Manuscript Build Manifest (`v0.7-manuscript-draft`)

- **Repository:** `HLWNet-Sleep-LB-LiFi-Research-` (`a:\hlwnet_sleep_lb`)
- **Working Branch:** `manuscript/week7-draft` (created from `main` at `d4544c0` / `v0.6.3-week6-final`)
- **Ancestor Freeze Tag:** `v0.6.2-code-frozen` (`85fd636`, ancestor check exit code `0`)
- **Local Output Tag:** `v0.7-manuscript-draft` (**local only — `allow_git_push=false`, zero `git push` executed**)
- **Spec Overrides Applied:** `venue=optica_jocn_10p`, `max_pages=10`, `fig2_fix_mode=signed_ticks`, `allow_git_push=false`
- **Approved Engine & Class Resolution (Stage 0 Escalation 2):** Installed standalone `Tectonic 0.17.0+20260731` at `A:\Tools\Tectonic\tectonic.exe` with `TECTONIC_CACHE_DIR=A:\Tools\Tectonic\cache`; formatted with `\documentclass[journal]{IEEEtran}` in two-column journal mode (paired with reproducible TeX Live OpenType `TeX Gyre Termes` / `Heros` / `Cursor` fonts via `fontspec`) targeting the `≤ 10` page hard cap per user approval.
- **Confirmatory Data Source (Read-Only):** `outputs/week6_final/` (38 committed files, locked test seeds `300–314`, `n = 15`, `27` unique physical operating points, zero new confirmatory simulations run).

---

## Exit Gates Status (G1–G12)

| Gate | Requirement | Status | Verification Evidence |
| :-: | :--- | :-: | :--- |
| **G1** | Clean branch `manuscript/week7-draft` created off `main` (`v0.6.3-week6-final`); zero `git push` executed | **PASS** | `git branch --show-current` -> `manuscript/week7-draft`; `git log -1 --oneline main` -> `d4544c0`; `v0.6.2-code-frozen` ancestor exit `0`; zero `git push` run. |
| **G2** | `paper/kurtosis_log.txt` logged from `impairments.py` (analytic kurtosis `0.2404` verified) | **PASS** | `paper/check_tilt_kurtosis.py` matched `impairments.py`/`config.py` exactly (`c1=0.922826`, analytical excess kurtosis `0.240427`, simulated `N=500,000` mean `41.3406°`, std `7.6803°`, excess kurtosis `0.243181`, `clip_frac=0`). |
| **G3** | `fig2_ee_flip_tradeoff.pdf` panel (b) x-axis ticks/label fixed in `paper/figures/` | **PASS** | Regenerated via `paper/make_paper_fig2.py` (`fig2_fix_mode=signed_ticks`, explicit `−70%` to `−30%` ticks, `--no-suptitle`); SHA-256 `a9469325...` differs from frozen `outputs/week6_final/figures/fig2_ee_flip_tradeoff.pdf` (`48e91308...`) with identical 27-point data. |
| **G4** | All 6 PDFs exported with `--no-suptitle` into `paper/figures/` (embedded TrueType, zero Type 3 fonts) | **PASS** | Exported via `paper/export_paper_figures.py` through temp staging `$env:TEMP\w6_fig_stage` (also fixing Fig. 4 top legend margin without modifying locked `plot_week6_figures.py`); all 6 PDFs inspected visually and via `pdffonts` (`Type3=0` on all 6). |
| **G5** | `paper/refs.bib` contains 18–25 real, DOI/arXiv-verified entries incl. all required refs (Wu & Haas 2019/2020, Holm, Lakens, Jain); dropped candidates logged in `paper/related_notes.md` | **PASS** | `24` verified entries in `paper/refs.bib` (`0` duplicate keys, all `11/11` required refs verified via OpenAlex/arXiv/Edinburgh ERA, `13` Batch 1–3 + optional refs verified, `Singh et al. (2024)` and 4 erroneous search-snippet DOIs logged and excluded in `paper/related_notes.md`). All `24/24` cited in `paper/main.tex`. |
| **G6** | Table I (9-row Related Work), Table II (params), `M = 216` Holm table, all 12 failure disclosures, and exact one-sided paired `p_raw` cross-check (`+2.0 pp` margin for P2/P6) included | **PASS** | Table I inline in `paper/main.tex`; all 8 CSV-derived tables generated programmatically by `paper/export_latex_tables.py` (`0` hardcoded literals, `0` NaN/Inf, all 216 `p_raw` and 27 `p_tost` string-exact to CSV, max direct Student-$t$ error `5.421e-19`, max TOST error `2.754e-08`, `P6=20/27 NOT MET`, all 12 failing rows verbatim). |
| **G7** | `Random-Sleep`, `BB (half-cap)`, Nighttime vanilla EE, `Wi-Fi %`, and Jain's fairness index (or documented CSV schema gap) pulled from `outputs/week6_final/summary/` (zero `dev 200–214` leaks) | **PASS** | All 10 controllers including `Random-Sleep`, `BB (half-cap)`, Day/Dim/Night EE, Outage, P5, `jfi_mean` (present in `week6_*_summary.csv`, `0` schema gaps), Flips, HO, and Wi-Fi % included in `paper/tables/table_nominal10.tex`; `0` dev-seed (`200–214`) leaks across all raw CSVs and generated tables. |
| **G8** | Exploratory serial wake-up paragraph tagged `dev seeds 200–214` & unmerged branch `exp/serial-wake-blackout` (`4339e16`) cited with no remote URL | **PASS** | Included in Section VI-F of `paper/main.tex`, explicitly tagged `dev seeds 200--214`, local unmerged branch `exp/serial-wake-blackout` (`4339e16`), zero remote URL, reporting `fixed_2.5mps` `+2.16 ± 0.41 pp`, `tilt_2.5mps` `+1.82 ± 0.52 pp` (upper CI `+2.34 pp`), and `fixed_5.0mps` `-0.79 ± 0.63 pp` (`p = 0.0174` unadjusted). |
| **G9** | All 10 disclosures (incl. `BB+PA` winning EE, outage, AND P5 in Abstract & Results), author block, and AI-use disclosure verified by `paper/lint_manuscript.py` (0 violations) | **PASS** | `.\.venv\Scripts\python.exe paper\lint_manuscript.py` -> `LINT PASSED: 0 violations across all 11 disclosure/overclaim rules (24 verified refs).` |
| **G10** | `paper/main.tex` compiles cleanly to `paper/draft_v1.pdf` (0 undefined citations, 0 broken `\ref{}`, 0 missing figs, 0 Type 3 fonts) | **PASS** | Compiled via `A:\Tools\Tectonic\tectonic.exe --keep-logs main.tex`; `0` fatal errors, `0` undefined citations, `0` broken `\ref{}`, `0` BibTeX warnings, `0` overfull `\hbox`, `0` overfull `\vbox`, `49` embedded fonts, `0` Type 3 fonts (`draft_v1.pdf` SHA-256 `1513c5c51e99dda57869313a5ff2fb0c000efffcba93ee784c43381581116f04`, `696,651` bytes). |
| **G11** | Page count `≤ max_pages` (`10` pages) with legible figures & balanced columns (visually checked) | **PASS** | `pdfinfo paper\draft_v1.pdf` -> `Pages: 10`, `612 x 792 pts (letter)`. All 10 pages visually inspected: legible figures/labels, all 9 tables inside margins, clean numbered equations (1)–(4), Algorithm 1 crisp, Page 10 columns balanced symmetrically. |
| **G12** | Freeze integrity diffs empty (`outputs/week6_final/` & locked source files untouched); committed on `manuscript/week7-draft` and locally tagged `v0.7-manuscript-draft` | **PASS** | Both mandatory freeze diffs returned `0` lines; `outputs/qtable_week4.npy` SHA-256 exact (`d7fec7d701dbeb6d8aace741c25881b4543fed02e7d15c180217e26906b6045d`); `git status --short` strictly under `paper/`; committed on `manuscript/week7-draft` and locally tagged `v0.7-manuscript-draft`. |

---

## Command & Verification Evidence

### 1. Golden Freeze Integrity Diffs
```text
git diff v0.6.3-week6-final -- outputs/week6_final/
-> 0 lines (empty stdout)

git diff v0.6.2-code-frozen -- config.py channel.py mobility.py impairments.py power_model.py metrics.py algorithms.py run_experiments.py run_week6_diagnostics.py analyze_week6_stats.py plot_week6_figures.py PREREGISTRATION_WEEK6.md outputs/qtable_week4.npy
-> 0 lines (empty stdout)

Get-FileHash outputs\qtable_week4.npy -Algorithm SHA256
-> d7fec7d701dbeb6d8aace741c25881b4543fed02e7d15c180217e26906b6045d (EXACT MATCH)
```

### 2. Figure Pipeline (`pdffonts` & Fig. 2 Verification)
- `paper/figures/fig1_ee_vs_lighting.pdf` (`82,811 B`, `Type3=0`)
- `paper/figures/fig2_ee_flip_tradeoff.pdf` (`91,695 B`, `Type3=0`, SHA-256 `a9469325fadc09d3e9c5bb16a950e6c4b67bf9bb6f52112a528acbbfeae329a8` != frozen `48e913081fd093065779706a2cec3ba5b99f86ae3386a15b80d5ff013163e733`)
- `paper/figures/fig3_outage_p5_sweeps.pdf` (`83,847 B`, `Type3=0`)
- `paper/figures/fig4_holm_heatmap.pdf` (`99,689 B`, `Type3=0`)
- `paper/figures/fig5_appendix_switching_cost.pdf` (`101,175 B`, `Type3=0`)
- `paper/figures/fig6_outage_causes.pdf` (`83,731 B`, `Type3=0`)

### 3. Table Extraction & Statistical Verification (`paper/export_latex_tables.py`)
```text
P1: Holm=27/27 (thresh >=27) -> MET | Wilcoxon=27/27
P2: Holm=27/27 (thresh >=25) -> MET | Wilcoxon=27/27
P3: Holm=27/27 (thresh >=27) -> MET | Wilcoxon=27/27
P4: Holm=24/27 (thresh >=24) -> MET | Wilcoxon=24/27
P5: Holm=27/27 (thresh >=27) -> MET | Wilcoxon=27/27
P6: Holm=20/27 (thresh >=24) -> NOT MET | Wilcoxon=19/27
P7: Holm=25/27 (thresh >=25) -> MET | Wilcoxon=25/27
P8: Holm=27/27 (thresh >=27) -> MET | Wilcoxon=27/27
Daylight k* (Hyst vs BB+PA)  : 49.19x (sheet: 49.19x) -> MATCH
Nighttime k* (Hyst vs BB+PA) : 73.08x (sheet: 73.08x) -> MATCH
Max direct Student-t err     : 5.421e-19 (all 216 string-exact to CSV)
Max TOST p_tost err          : 2.754e-08 (all 27 string-exact to CSV)
Jain's fairness (jfi_mean)   : PRESENT in week6_*_summary.csv (0 schema gaps)
Dev seed (200-214) check     : 0 leaks across all CSVs and generated tables
```

### 4. Compiled PDF & Automated Linter (`paper/lint_manuscript.py`)
```text
pdfinfo paper\draft_v1.pdf -> Pages: 10, Page size: 612 x 792 pts (letter)
pdffonts paper\draft_v1.pdf -> Total font entries: 49, Type 3 count: 0
LaTeX log check -> 0 fatal errors, 0 undefined citations, 0 broken \ref{}, 0 BibTeX warnings, 0 overfull \hbox, 0 overfull \vbox
paper\lint_manuscript.py -> [PASS] PDF page count: 10 <= 10 (zero Type 3 fonts)
                            LINT PASSED: 0 violations across all 11 disclosure/overclaim rules (24 verified refs).
```
