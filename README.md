# Stability-Constrained AP-Sleep Load Balancing for Orientation- and Blockage-Prone Hybrid LiFi/Wi-Fi Networks

**Authors:** Samindra Herath ([ORCID: 0009-0008-2892-0788](https://orcid.org/0009-0008-2892-0788)), Tharushi Dilhara, and Kimuthu Gajanayake  
**Affiliation:** Faculty of Computing and Technology, University of Kelaniya, Sri Lanka  
**Manuscript PDF:** [`paper/submission_final.pdf`](paper/submission_final.pdf) (`10` pages, IEEE two-column journal format)  
**Release Tag:** `v1.0.0` (confirmatory code frozen at `v0.6.2-code-frozen`; confirmatory dataset frozen at `v0.6.3-week6-final`)

---

## Overview

This repository contains the simulation framework, pre-registered confirmatory evaluation pipeline, frozen confirmatory datasets (`outputs/week6_final/`), and camera-ready LaTeX manuscript (`paper/`) for our empirical study of stability-constrained access-point (AP) sleep load balancing in a single-room (`10 m x 10 m x 3.0 m`) indoor hybrid LiFi/Wi-Fi network (`16` ceiling LiFi APs on a `4 x 4` FR=4 grid plus `1` central `5 GHz` Wi-Fi AP) under simultaneous AR(1) 3D receiver orientation jitter, 2-state Markov optical blockage, decoupled DC LED illumination bias (`0 / 4.5 / 9.0 W/AP`), and 4-tier optical communication sleep states.

---

## Honest Confirmatory Results Summary (Locked Test Seeds `300–314`, `n = 15`, `27` Unique Points)

| Result Axis | Comparison / Diagnostic | Outcome | Key Quantitative Summary |
| :--- | :--- | :---: | :--- |
| **Primary Holm Family (`M = 216`, `α = 0.05`)** | `P1`–`P8` across `27` unique points | **7/8 MET; P6 NOT MET** | `204/216` PASS (`12` failures disclosed verbatim); Wilcoxon `203/216` (`P6`: `19/27`) |
| **Pure Guarded Sleeping (`P1`–`P2`)** | `Proposed-Hyst` vs. `Always-On (+PA)` | **MET (`27/27`, `27/27`)** | EE `+2.15%` to `+113.39%` (mean `+31.54%`); `+2.0 pp` outage NI (`-1.02` to `+0.98 pp`) |
| **Co-Primary Trade-Off (`P3` + CIs)** | `Proposed-Hyst` vs. `BB (full-cap, +PA)` | **BB+PA wins `1×` QoS/EE; Hyst wins flips** | `Proposed-Hyst` cuts flips **`44.2%–75.5%`** (`168.4` vs. `396.3/min` nominal Daylight); **`BB (full-cap, +PA)` wins all `27/27` points** on raw `1×` EE (`-4.20%` to `-29.48%`, mean `-14.50%`), outage (`+0.26` to `+2.52 pp` lower), and P5 throughput (`0.42` to `9.12 Mbps` higher) |
| **vs. Guarded Greedy (`P4`–`P6`)** | `Proposed-Hyst` vs. `Greedy-EE (+PA+G)` | **`P4` `24/27`, `P5` `27/27`, `P6` NOT MET (`20/27`)** | Mean EE `+4.81%`, flips `-37.3%` to `-71.6%`; `P6` fails `≥ 24/27` NI threshold at `7` dynamic points |
| **Shared Associator (`P7`–`P8`)** | `Always-On (+PA)` vs. `Always-On` | **MET (`25/27`, `27/27`)** | Handovers `-25.1%` to `-50.2%` (`27/27`); outage `-3.0` to `-9.0 pp` at `≤ 2.5 m/s` (`2` fails at `5.0 m/s`) |
| **Secondary TOST Equivalence** | Frozen `243`-state `Proposed-QL (Guard)` vs. `Proposed-Hyst` | **EQUIVALENT (`27/27`)** | Within `±3.0%` relative EE (`-1.73%` to `+0.49%`, mean `-0.66%`; worst `p_TOST = 0.0446`) |
| **Diagnostic A (`0 m/s` Isolation)** | Stationary 3D tilt + blockage (`10` UEs, Daylight) | **Volatility dominates** | `11.29 HO/s` and `36.86%` outage at `0 m/s` (`85%` of `1.5 m/s` outage); `PA` cuts VHO blackouts `22.56% -> 6.31%` |
| **Diagnostic B (Break-Even `1×–100×`)** | `Proposed-Hyst` vs. `BB (full-cap, +PA)` | **`14/14` bracketed** | Pure EE break-even at **`k* = 49.19×` (Daylight, empirical)** and **`k* = 73.08×` (Nighttime, analytical)** |

---

## Repository Layout

```text
.
├── config.py                     # Locked room, optical, Wi-Fi, AR(1) tilt, blockage, power, and controller parameters
├── channel.py                    # Lambertian LoS optical gain, FR=4 SINR, VLC lower-bound rate, Wi-Fi model
├── mobility.py                   # Random Waypoint mobility (stationary, constant, varying-pause)
├── impairments.py                # Soltani AR(1) 3D orientation jitter & 2-state Markov blockage
├── power_model.py                # Decoupled 6-bucket power model, 4-tier sleep states, HHO/VHO/wake delay tracker
├── metrics.py                    # Streaming EE, P5 throughput, Jain's fairness index (JFI), 6-cause outage accounting
├── algorithms.py                 # ProposedAssociator, Proposed-Hyst O(NU), Proposed-QL (243-state), and baselines
├── run_experiments.py            # Pre-registered Week 6 sweep runner (enforces strict seed partition)
├── run_week6_diagnostics.py      # Diagnostic A (0 m/s isolation) & Diagnostic B (1x-100x switching-cost sweep)
├── analyze_week6_stats.py        # Combined M=216 Holm-Bonferroni, co-primary CIs, and ±3.0% TOST analysis
├── plot_week6_figures.py         # Frozen Week 6 figure generator
├── PREREGISTRATION_WEEK6.md      # Pre-registered hypotheses (P1-P8), thresholds, and Option A decision record
├── FREEZE_MANIFEST.json          # SHA-256 manifest of code-frozen files at v0.6.2-code-frozen
├── CHANGELOG_WEEK6.md            # Hardening & pre-freeze change log
├── outputs/
│   ├── qtable_week4.npy          # Frozen 243x4 tabular Q-table (trained offline on seeds 100-189)
│   └── week6_final/              # Read-only locked confirmatory outputs (38 files, test seeds 300-314)
├── tests/                        # Unit, hardening, wake-latency, and runner regression tests (47 tests)
├── paper/
│   ├── main.tex                  # Camera-ready IEEEtran LaTeX manuscript source
│   ├── refs.bib                  # 24 verified BibTeX references
│   ├── submission_final.pdf      # Canonical compiled 10-page PDF
│   ├── figures/                  # 6 publication-clean vector PDFs (zero Type 3 fonts)
│   ├── tables/                   # 8 CSV-derived LaTeX tables + master aggregator
│   ├── export_latex_tables.py    # Programmatic table extractor & Student-t/TOST verifier
│   ├── export_paper_figures.py   # Paper-side figure polish wrapper (leaves plot_week6_figures.py untouched)
│   ├── make_paper_fig2.py        # Paper-side Fig. 2 signed-ticks exporter
│   ├── check_tilt_kurtosis.py    # Sitting-tilt AR(1) excess kurtosis verifier (kurtosis_log.txt)
│   ├── lint_manuscript.py        # Automated 11-rule disclosure/overclaim/PDF/font linter
│   ├── related_notes.md          # Literature verification log & excluded-candidate rationale
│   └── build_manifest.md         # Week 8 build & verification manifest
├── pyproject.toml                # Enforces requires-python >=3.11,<3.12 and project metadata
├── requirements.txt              # Exact pinned runtime package versions
└── LICENSE                       # MIT License
```

---

## Environment, Verification & Reproducibility

### 1. Python Requirement & Installation
Python **`3.11.x`** (`requires-python = ">=3.11,<3.12"` enforced in [`pyproject.toml`](pyproject.toml)) is required. Runtime dependencies are pinned in [`requirements.txt`](requirements.txt) (`numpy==2.4.6`, `scipy==1.17.1`, `matplotlib==3.11.2`).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install pytest==9.2.0
```

### 2. Verify Frozen Q-Table Artifact Integrity
Confirm [`outputs/qtable_week4.npy`](outputs/qtable_week4.npy) matches its locked SHA-256 digest:

```powershell
Get-FileHash outputs/qtable_week4.npy -Algorithm SHA256
# Expected: D7FEC7D701DBEB6D8AACE741C25881B4543FED02E7D15C180217E26906B6045D
```

### 3. Strict Seed Partitioning
| Partition | Seed Range | Usage |
| :--- | :---: | :--- |
| Historical Q-Table Training | `100–189` | Offline training of `outputs/qtable_week4.npy` (forbidden during evaluation) |
| Development & Exploratory | `200–214` | Margin auditing, pre-freeze tuning, and unmerged exploratory branch `exp/serial-wake-blackout` |
| Pre-Freeze Smoke Check | `299` | Full-duration pipeline sanity check prior to `v0.6.2-code-frozen` |
| **Locked Confirmatory Test** | **`300–314`** | Read-only confirmatory sweeps & diagnostics archived in `outputs/week6_final/` |

> [!WARNING]
> **Do not overwrite `outputs/week6_final/`** when running scripts locally. The confirmatory dataset (`38` files, tag `v0.6.3-week6-final`) is frozen and serves as the read-only source of truth for all manuscript tables, figures, and statistics.

### 4. Fast Unit Tests & Manuscript Rebuild
Run the locked unit/regression suite (`47` tests) without re-running confirmatory sweeps:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Rebuild the manuscript PDF (with [Tectonic](https://tectonic-typesetting.github.io/)) and verify all 11 disclosure/overclaim rules, page cap (`<= 10`), and embedded fonts (`0` Type 3):

```powershell
Push-Location paper
tectonic main.tex
Pop-Location
Copy-Item -Path paper/main.pdf -Destination paper/submission_final.pdf -Force
.\.venv\Scripts\python.exe paper/lint_manuscript.py
```

---

## Limitations, Excluded Literature & Unmerged Exploratory Branch

- **Scope & Limitations:** This is a **simulation-only**, **single-room** (`10 m x 10 m`), **downlink-dominant** study grounded in peer-reviewed optical channel and orientation models. Physical LiFi hardware testbeds, bidirectional TCP/UDP packet stacks (e.g., ns-3), infrared uplink transmission/power, visual comfort/dimming perceptual bounds and photometry, and multi-room interference are outside scope. Because DC LED illumination bias remains constant during communication sleep, the simulator does not model visible flicker or luminaire light-output cycling.
- **Excluded Literature Note:** Unverifiable candidate `Singh et al. (2024)` and erroneous snippet DOIs were excluded and documented transparently in [`paper/related_notes.md`](paper/related_notes.md) (`0` citations in the manuscript).
- **Exploratory Serial Wake-Up Branch (Unmerged):** Sensitivity to serial `T_wake + T_ho` blackout stacking (strictly on `dev seeds 200–214`, reported in Section VI-F of the manuscript) is archived on branch **`exp/serial-wake-blackout`** (commit `4339e16`). This branch is intentionally **never merged into `main`** and is excluded from all confirmatory tables.

---

## Citation

```bibtex
@misc{herath2026hlwnet,
  author       = {Herath, Samindra and Dilhara, Tharushi and Gajanayake, Kimuthu},
  title        = {Stability-Constrained AP-Sleep Load Balancing for Orientation- and Blockage-Prone Hybrid LiFi/Wi-Fi Networks},
  year         = {2026},
  howpublished = {GitHub repository, Release v1.0.0},
  url          = {https://github.com/Samindra-Herath/HLWNet-Sleep-LB-LiFi-Research-}
}
```

## License

Released under the [MIT License](LICENSE).
