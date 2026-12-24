# Week 6 Pre-Freeze Changelog (`hlwnet_sleep_lb`)

This changelog tracks every tagged pre-freeze and post-freeze milestone between `v0.6-week6-results` and the locked confirmatory test run on seeds `300–314`.

---

## `v0.6.2-code-frozen` — Presentation and Metric-Definition Update (Test Seeds `300–314` Still Untouched)

**Reason for `v0.6.2-code-frozen` (retaining `v0.6.1-code-frozen` intact):**
Following the Gate 3 review of `v0.6.1-code-frozen` — and **strictly before** executing, loading, or inspecting test seeds `300–314` — six presentation-only figure refinements and an explicit `§Metrics` section were added so that every manuscript figure and metric definition is self-contained, unambiguous, and provenance-stamped prior to external pre-registration timestamping on `origin`.

- **Zero changes to simulator, controllers, runner, diagnostics, Q-table, or statistical tests:**
  - `config.py`, `channel.py`, `mobility.py`, `impairments.py`, `power_model.py`, `metrics.py`, `algorithms.py`, `run_experiments.py`, `run_week6_diagnostics.py`, `analyze_week6_stats.py`, and `outputs/qtable_week4.npy` are **bit-identical** to `v0.6.1-code-frozen` (verified in `FREEZE_MANIFEST.json`).
  - The $M = 216$ primary Holm-Bonferroni tests (`P1–P8`), the $+2.0\text{ pp}$ outage non-inferiority margin, the $\pm 3.0\%$ secondary TOST margin, all pass thresholds, and `FROZEN_DEDUP_MAPPING` (`b91b2b4c9cba76e4...`) are unchanged.
- **Presentation & Documentation Updates Included in `v0.6.2-code-frozen`:**
  1. **Fix 1 (`plot_week6_figures.py`):** Automatic manifest-driven partition, seed-range, and git-tag provenance stamp on every figure (never hard-coded).
  2. **Fix 2 (`plot_week6_figures.py`):** Fig. 2b banner dynamically computed from `primary_holm_M216.csv` (`"<n_pts>/<N> point estimates; <n_p4>/<N> Holm-significant (P4)"`).
  3. **Fix 3 (`plot_week6_figures.py`):** Fig. 5 break-even annotations explicitly label calculation method (`grid interp.` vs. `analytical`, showing both when available) plus dynamic Phase 2.1 Daylight scale-dependence footnote.
  4. **Fix 4 (`plot_week6_figures.py`):** Single canonical `CONTROLLER_DISPLAY_NAME` map shared across all figures (`"Always-On"`, `"Always-On (+PA)"`, `"Random-Sleep"`, `"BB (half-cap)"`, `"BB (full-cap)"`, `"BB (full-cap, +PA)"`, `"Greedy-EE"`, `"Greedy-EE (+PA+G)"`, `"Proposed-Hyst"`, `"Proposed-QL (Guard)"`, `"Proposed-QL (No Guard)"`; plain `"Proposed-QL"` disallowed).
  5. **Fix 5 (`plot_week6_figures.py`):** Fig. 3 exact y-axis labels (`"Outage (% user-ticks < 10 Mbps, incl. HO/wake)"` and `"P5 of per-user mean rate (Mbps)"`) plus one-sentence sample-unit caption definitions.
  6. **Fix 6 (`plot_week6_figures.py` + `tests/test_week6_hardening.py`):** Added CSV-only appendix figure `fig6_outage_causes.{pdf,png}` (2×2 double-column stacked bars for `Day 10u`, `Blk 0×`, `Tlt 0.1`, `Tlt 5.0` across all 10 controllers in fixed order `HHO`, `VHO`, `Wake`, `LiFi Link`, `Wi-Fi Cap`, `LiFi Cap`, shared `0–80%` y-axis with totals above bars) and extended CSV-only figure unit test to verify all 6 figures and Fixes 1–6.
  7. **Metric Definitions (`PREREGISTRATION_WEEK6.md`):** Added `§Metrics` documenting exact mathematical definitions, sample units (per user-tick vs. per-user episode average), 6-cause priority order and $< 10^{-9}$ sum conservation, and exact code locations.
  8. **Freeze Record (`FREEZE_MANIFEST.json`):** Updated SHA-256 digests and recorded `v0.6.2-code-frozen` superseding `v0.6.1-code-frozen` prior to running test seeds `300–314`.

---

## `v0.6.1-code-frozen` (`6cdeada`) — Initial Pre-Registration & Code Freeze (Retained)

- Completed Week 6 hardening and pre-freeze audit (Phases 0, 1 [Branch 1a wake-latency audit], 2 [Hyst scale-dependence audit, P4/P6 Holm monotonicity verification, 1–100× Diagnostic B grid & break-even calculator], 3A [Option A confirmed at Gate 1], 4 [`PREREGISTRATION_WEEK6.md`], 5 [5 IEEE figures], and 6 [clean dev manifests, 30 s `seed 299` smoke check, `FREEZE_MANIFEST.json`, `52/52` tests passing]).
- Kept permanently on `origin` alongside `v0.6.2-code-frozen` for complete pre-test provenance.
