# Week 6 Pre-Registration Protocol — `hlwnet_sleep_lb` (`v0.6.2-code-frozen`)

**Project:** Energy-Efficient AP-Sleep Load Balancing for Orientation- and Blockage-Prone Hybrid LiFi/Wi-Fi Networks (`hlwnet_sleep_lb`)  
**Pre-Registration Status:** Pre-freeze specification (Option A confirmed at Gate 1; initially frozen at `v0.6.1-code-frozen`, updated with presentation and exact metric definitions at `v0.6.2-code-frozen` prior to running test seeds `300–314`; see `CHANGELOG_WEEK6.md`).  
**Locked Simulator Base:** Ancestor tag `v0.5-week5-locked` (16 LiFi APs, FR=4 + 1 Wi-Fi AP, $\Delta t = 10\text{ ms}$, $T_{\text{ctrl}} = 200\text{ ms}$). Locked physics, power, metrics, frozen Q-table (`outputs/qtable_week4.npy`, SHA-256 `d7fec7d701dbeb6d8aace741c25881b4543fed02e7d15c180217e26906b6045d`), and `tests/test_week5_validation.py` are strictly unmodified.

> [!IMPORTANT]
> **Blinding & Data Integrity Guarantee:** Test seeds `300–314` have **never** been executed, loaded, or inspected at the time of authoring and freezing this protocol (`v0.6.1-code-frozen` and `v0.6.2-code-frozen`). The $M = 216$ primary Holm-Bonferroni tests (`P1–P8`), the $+2.0\text{ pp}$ outage non-inferiority margin, the $\pm 3.0\%$ secondary TOST margin, all pass thresholds, all simulator/controller modules, and the frozen 27-point deduplication mapping are **100% unchanged from `v0.6.1-code-frozen`**. All reference diagnostics reported below originate exclusively from the development partition (`outputs/week6_dev/`, seeds `200–214`, $n = 15$, $30\text{ s}$ per episode). Final manuscript tables, figures, and claim evaluations will be auto-generated strictly from locked test seeds `300–314` via `analyze_week6_stats.py` and `plot_week6_figures.py`.

---

## 1. Seed Partitions & Blinding Rules

Strict disjoint seed partitions are enforced programmatically in `run_experiments.py:validate_seeds()` and `run_week6_diagnostics.py`:

| Partition | Seed Range | Purpose | Freeze Gate Enforced |
| :--- | :--- | :--- | :---: |
| **Forbidden (Week 3–5)** | `{7}`, `10–14`, `100–189` | Historical training, validation, and Q-table calibration (`ValueError` if ever requested) | Always rejected |
| **Development (`dev`)** | `200–214` (pool `200–289`) | All Week 6 hardening audits, comparator discovery, margin calibration, and verification (`outputs/week6_dev/`) | No |
| **Smoke (`smoke`)** | `299` (pool `290–299`) | Full-duration ($30\text{ s}$) end-to-end pre-freeze integrity check across all 10 controllers and 5 sweeps | No |
| **Locked Test (`test`)** | `300–314` (pool `300–499`) | Final confirmatory evaluation for manuscript tables, figures, and Holm hypothesis decisions (`outputs/week6_final/`) | **Yes** (`require_freeze=True`) |
| **Recovery (`test` backup)** | `400–414` | Reserved exclusively for the Post-Freeze Bug Protocol (§10) if a verified software bug is discovered after running `300–314` | **Yes** (`require_freeze=True`) |

Common Random Numbers (CRN) are guaranteed per `(operating_point, seed)` across all 10 controllers: every controller experiences bit-identical user mobility trajectories, Soltani 3D device-tilt realizations, and 2-state Markov optical blockage sequences.

---

## 2. Primary Controller & 10-Controller Evaluation Roster

- **Single Pre-Registered Primary Controller:** `Proposed-Hyst` (`HysteresisSleepLBController`, Option A confirmed at Gate 1 — kept unmodified from the Week 5 locked algorithm).
- **Secondary Learned-Policy Comparison (Outside Primary Holm Family):** `Proposed-QL` (`TabularQLearningSleepLBController` with frozen `outputs/qtable_week4.npy`, `training=False`, `epsilon=0.0`, `use_dwell_guard=True`).
- **Complete 10-Controller Main-Sweep Roster:**
  1. `Always-On` (vanilla association, all 16 LiFi APs `FULL_ACTIVE`)
  2. `Always-On (+Prop. Assoc)` (shared `ProposedAssociator(order_by="smoothed_rate")`, all 16 LiFi APs `FULL_ACTIVE`)
  3. `Random-Sleep` (vanilla association, uniform random sleep tier per AP)
  4. `Blockage-Blind (half-cap)` (legacy Week 3 baseline with `REDUCED_CAP` half-capacity rule ON)
  5. `Blockage-Blind (full-cap)` (deconfounded traffic-driven `0 UEs -> DOZE, >=1 UE -> FULL_ACTIVE` with vanilla association)
  6. `Blockage-Blind (full-cap, +Prop. Assoc)` (**BB+PA**: identical `ProposedAssociator(order_by="smoothed_rate")` and ride-through as `Proposed-Hyst`, with unguarded `0 UEs -> DOZE, >=1 UE -> FULL_ACTIVE` sleeping; isolates pure sleep-guard effect from association)
  7. `Greedy-EE` (centralized greedy EE search with fixed 200 ms amortized transition-power evaluation, vanilla association)
  8. `Greedy-EE (+Prop. Assoc + Guards)` (centralized greedy EE search equipped with `ProposedAssociator(order_by="smoothed_rate")`, dwell timers, and 1.0 s idle-grace guard)
  9. `Proposed-Hyst` (**Primary Controller**)
  10. `Proposed-QL` (**Secondary Learned Controller**)

---

## Metrics (`§Metrics`)

All reported episode metrics are computed deterministically inside `StreamingMetrics` (`metrics.py`) and `OutageCauseTracker` (`run_experiments.py`) over a simulated episode of duration $T_{\text{sim}} = N_{\text{ticks}} \Delta t$ ($N_{\text{ticks}} = 3000$, $\Delta t = 0.010\text{ s}$, $T_{\text{sim}} = 30.0\text{ s}$) with $U$ mobile users and $N_{\text{AP}} = 16$ LiFi APs plus 1 Wi-Fi AP.

> **Invariance Statement (`v0.6.2-code-frozen`):** The $M = 216$ primary Holm-Bonferroni tests (`P1–P8`), the $+2.0\text{ pp}$ outage non-inferiority margin, the $\pm 3.0\%$ secondary TOST equivalence margin, all pass-count thresholds, all model/controller implementations, and `FROZEN_DEDUP_MAPPING` are **strictly unchanged from `v0.6.1-code-frozen`**.

| Metric (CSV Column) | Sample Unit | Exact Mathematical Definition | Code Locations |
| :--- | :--- | :--- | :--- |
| **`outage_pct`** | **Per user-tick** ($N_{\text{ticks}} \times U$) | $100 \times \frac{1}{N_{\text{ticks}} U} \sum_{t=1}^{N_{\text{ticks}}} \sum_{u=1}^{U} \mathbb{I}\!\left[r_{u,t} < R_{\min}\right]$, where $r_{u,t}$ is delivered rate on 10 ms physics tick $t$ (zeroed during HHO, VHO, and AP wake-up blackouts) and $R_{\min} = \text{MIN\_USER\_RATE\_MBPS} = 10.0\text{ Mbps}$. | `config.py` (`MIN_USER_RATE_MBPS`), `metrics.py:76,106,126`, `run_experiments.py:880-881,908,944` |
| **6-Cause Outage Breakdown** (`outage_hho_pct`, `outage_vho_pct`, `outage_wakeup_pct`, `outage_lifi_link_loss_pct`, `outage_wifi_cap_pct`, `outage_lifi_cap_pct`) | **Per user-tick** ($N_{\text{ticks}} \times U$) | Mutually exclusive partition of every outage user-tick ($r_{u,t} < 10.0\text{ Mbps}$) under strict priority order: **(1) HHO** (`ue_hho_rem_s[u] > 1e-12`, 200 ms) $\succ$ **(2) VHO** (`ue_vho_rem_s[u] > 1e-12`, 500 ms) $\succ$ **(3) AP Wake-Up** (`assoc[u] >= 0` and `ap_wakeup_rem_s[ap] > 1e-12`, 10–50 ms) $\succ$ **(4) LiFi Link Loss** (`assoc[u] >= 0` and `sinr < 20 dB` or `tier < REDUCED_CAP`) $\succ$ **(5) Wi-Fi Cap** (`assoc[u] == -1`, airtime shortfall) $\succ$ **(6) LiFi Cap** (remaining valid LiFi TDMA / reduced-cap shortfall). Exact sum conservation $|\sum_{k=1}^{6} \text{cause}_k - \text{outage\_pct}| < 10^{-9}$ is asserted on every episode. | `OutageCauseTracker` in `run_experiments.py:216-331`, conservation assert `run_experiments.py:912-917` |
| **`p5_throughput_mbps`** | **Per-user episode time-average** (length-$U$ vector) | Let $\bar{R}_u = \frac{1}{10^6 T_{\text{sim}}} \sum_{t=1}^{N_{\text{ticks}}} r_{u,t}\cdot 10^6 \Delta t$ (Mbps) be user $u$'s episode time-averaged delivered throughput ($u = 1, \dots, U$). Then $\text{P5} = \mathrm{percentile}_{5}(\{\bar{R}_1, \dots, \bar{R}_U\})$ using NumPy's default linear interpolation (`np.percentile(per_user_avg_mbps, 5)`). | `metrics.py:66-67,104,124`, `run_experiments.py:942` |
| **`avg_throughput_mbps`** | **Per-user episode time-average** (length-$U$ vector) | $\frac{1}{U}\sum_{u=1}^{U} \bar{R}_u$ (Mbps), arithmetic mean of the $U$ per-user episode time-averages. | `metrics.py:104,123`, `run_experiments.py:941` |
| **`jfi`** | **Per-user episode time-average** (length-$U$ vector) | Jain's fairness index over the $U$ per-user episode time-averages: $\text{JFI} = \left(\sum_{u=1}^{U} \bar{R}_u\right)^2 \big/ \left(U \sum_{u=1}^{U} \bar{R}_u^2\right) \in (0, 1]$. | `metrics.py:94-98,104,125`, `run_experiments.py:943` |
| **`ee_mbits_per_j`** | **Episode system ratio** | $\text{EE} = \frac{\sum_{u=1}^{U} \text{user\_bits}[u]}{10^6 \cdot E_{\text{total}}}$ (Mbits/J), where $E_{\text{total}} = \sum_{t=1}^{N_{\text{ticks}}} P_{\text{total},t}\,\Delta t$ includes decoupled LED illumination, LiFi comm., transition, Wi-Fi, backhaul, and UE power. | `metrics.py:84-90,105,108,122`, `run_experiments.py:940` |
| **`flips_per_min`** | **Episode AP-transition rate** | $\frac{\text{total\_flips}}{T_{\text{sim}} / 60}$ (flips/min across all 16 LiFi APs), where each tick adds `power.n_flips` (number of LiFi APs whose `SleepTier` changed at tick $t > 0$; tick $t = 0$ incurs 0 flips). | `metrics.py:79,116,127`, `run_experiments.py:851-853,946` |
| **`ho_per_s`** (`hho_per_s`, `vho_per_s`) | **Episode aggregate handover rate** | $\frac{\text{total\_hho} + \text{total\_vho}}{T_{\text{sim}}}$ (HO/s summed across all $U$ users), counting LiFi-to-LiFi horizontal handovers (`total_hho`) and LiFi$\leftrightarrow$Wi-Fi vertical handovers (`total_vho`) on ticks $t > 0$. | `metrics.py:80-81,117,131`, `run_experiments.py:855-857,948-950` |

*Sample-unit reconciliation:* Because `outage_pct` measures the fraction of instantaneous 10 ms user-ticks below 10 Mbps (including 200 ms HHO / 500 ms VHO blackouts and ride-through link loss) while `p5_throughput_mbps` is the 5th percentile of 30 s per-user episode averages, a user experiencing 20–65% blackout ticks can still achieve a 30 s mean rate of 38–94 Mbps during unblocked high-rate LiFi ticks.

---

## 3. Full Disclosure of Changes & Decisions Made After Inspecting Dev Data

In compliance with transparent confirmatory reporting, every modeling decision, comparator addition, and analysis calibration made after observing development seeds `200–214` (and before ever executing test seeds `300–314`) is disclosed below:

1. **Addition of `Blockage-Blind (full-cap, +Prop. Assoc)` (BB+PA) Comparator:** Added after initial dev sweeps revealed that `Blockage-Blind (full-cap)` exceeded `Proposed-Hyst` in raw EE while suffering higher outage due to vanilla association. Adding BB+PA isolates the pure effect of sleep-state guards (dwell timers, idle grace, blockage-persistence gating) from `ProposedAssociator` under identical association, candidate visibility, wake latency, and transition-energy rules. BB+PA is permanently retained as a co-primary/primary comparator regardless of test-set direction.
2. **Calibration of the `+2.0 pp` Outage Non-Inferiority Margin:** The one-sided outage non-inferiority margin ($\Delta_{\text{out}} < +2.0\text{ pp}$ in `P2` and `P6`) was chosen after inspecting dev seed `200–214` distributions and locked prior to running test seeds `300–314`.
3. **Phase 1 Wake-Latency Audit — Verdict Branch 1a & Retention of Parallel Stacking (`max(T_ho, T_wake)`):**
   - Audit (`outputs/prefreeze/phase1_wake_audit.md`) and 12 unit tests (`tests/test_wake_latency.py`) verified that per-tier wake latencies (`DOZE -> {REDUCED_CAP, FULL_ACTIVE}: 50 ms`, `LISTEN_CCA -> {REDUCED_CAP, FULL_ACTIVE}: 20 ms`, `REDUCED_CAP -> FULL_ACTIVE: 10 ms`) and transition energies (`0.15 / 0.10 / 0.04 J`) are enforced identically across all 10 controllers in the shared environment (`HandoverDelayTracker` in `power_model.py`), zeroing delivered throughput for `ceil(T_wake / dt)` ticks.
   - Under the locked Week 5 `HandoverDelayTracker`, AP wake-up and UE handover timers run **in parallel** (`max(T_ho, T_wake)`), modeling an SDN-coordinated HLWNet that dispatches AP wake and UE handover concurrently on the same control tick. Consequently, when an unguarded sleeper (`BB+PA`) wakes an AP simultaneously with a `200 ms` HHO or `500 ms` VHO onto that AP, the `50 ms` wake blackout is overlapped (`0.0000%` isolated wake outage on dev). At Gate 1, the decision was explicitly locked to **retain Week 5 parallel stacking (`max(T_ho, T_wake)`) and leave `power_model.py` unmodified** (no serial `T_ho + T_wake` modification).
4. **Phase 2.1 `Proposed-Hyst` Transition-Energy Scale Feedback (Intentional & Documented):**
   - Diagnostic B revealed mild Daylight adaptation in `Proposed-Hyst` across `trans_energy_scale` `1× -> 100×` (`93.49 -> 94.16 Mbps`, flips `170.27 -> 170.53/min`), while Nighttime remained strictly scale-invariant (`95.67 Mbps`, `178.00 flips/min`).
   - Code audit traced this to an intentional online feedback path in `HysteresisSleepLBController.decide()` (`algorithms.py`), which updates `running_sys_ee` using control-interval amortized power `ctrl_power_w` (including amortized `p_trans`) to compare candidate wake/sleep actions. Because this is intentional, no runtime logic was changed, the mechanism is documented in `algorithms.py`, and Daylight break-even $k^*$ for `Proposed-Hyst` is computed via empirical grid interpolation (`method="empirical"`) with 1× analytical $k^*$ labeled approximate.
5. **Phase 2.2 Holm Monotonicity Verification (P4 / P6 `mobility_orient/tilt_5.0mps`):**
   - Verified zero bug in `analyze_week6_stats.py`: `P4` (`ee_mbits_per_j`) has `p_raw = 0.052282` (`4 × p_raw = 0.209129`) and `P6` (`outage_pct`) has distinct `p_raw = 0.054507` (`3 × p_raw = 0.163521`), which standard step-down Holm-Bonferroni monotonicity clamps to `max(0.209129, 0.163521) = 0.209129`. Guarded by unit test `test_primary_holm_M216_unique_raw_p_per_hypothesis_and_metric`.
6. **Phase 2.3 Expansion of Diagnostic B Grid to `[1, 5, 15, 25, 50, 100]×`:** Extended from `50×` to `100×` on dev so all 14 break-even pairs (both Daylight and Nighttime) are strictly bracketed by the simulated grid (`bracketed_by_grid = True` for 14/14 rows on dev).
7. **Phase 3 Design Decision — Option A Selected (No Controller Revision):** At Gate 1, **Option A** was selected: keep `Proposed-Hyst` completely unchanged, skip Phase 3B (`Proposed-Hyst-v2`) and Gate 2, and frame manuscript claims accurately using the §4.3 (A) trade-off wording (§10).
8. **Pre-Phase-0 Hardening Fixes (Committed at `4248cca`, Before Dev Re-Runs):**
   - Extracted shared `ProposedAssociator(order_by="smoothed_rate" | "inst_sinr")`, verified bit-exact (summary metrics and per-step `ap_states` / `ue_associations` SHA-256 hashes) against `outputs/golden/pre_refactor.json` across 18 golden cases × 6 controllers = 108 episodes.
   - Fixed `Greedy-EE._eval_ee_and_outage()` to amortize transition energy over $T_{\text{ctrl}} = 200\text{ ms}$ instead of $\Delta t = 10\text{ ms}$ (removing a 20× wake-penalty bug).
   - Retained both `Blockage-Blind (half-cap)` and `Blockage-Blind (full-cap)` to quantify the legacy half-capacity confound (`+16.01%` to `+97.35%` EE gain on dev from removing the half-cap rule alone).
   - Replaced silent all-zero Q-table fallback with fail-fast `FileNotFoundError`.

---

## 4. Combined Primary Holm-Bonferroni Hypothesis Family ($M = 8 \times 27 = 216$)

### 4.1 Frozen 27-Point Deduplication Mapping
Across the 5 Week 6 sweeps (`lighting` 3 pts, `blockage` 5 pts, `mobility_orient` 8 pts, `mobility_mode` 3 pts, `density` 12 pts = 31 sweep slots), 4 physical configurations repeat (`lighting/daylight` ≡ `blockage/nominal` ≡ `mobility_mode/varying_pause` ≡ `density/day_10ue`; `lighting/nighttime` ≡ `density/night_10ue`), leaving exactly **27 unique physical operating points**.

- **Frozen Deduplication Mapping Location:** `FROZEN_DEDUP_MAPPING` in `analyze_week6_stats.py`
- **Frozen Deduplication Mapping SHA-256:** `b91b2b4c9cba76e4371ed1d1ef608024c2a0a46dfd7e5607adabba41206b3d09`
- **CRN Duplicate Consistency Assertion:** `analyze_week6_stats.py` asserts bit-level agreement (`tol = 1e-5`) across all duplicate sweep slots prior to statistical testing.

### 4.2 Primary Hypothesis Family Table ($M = 216$, Family-Wise $\alpha = 0.05$)
Every hypothesis is evaluated via a **one-sided paired Student-$t$ test** across the $n = 15$ CRN seeds ($\text{df} = 14$) at each of the 27 unique physical operating points, with **single combined Holm-Bonferroni step-down multiplicity adjustment over all $M = 216$ tests simultaneously** (reject $H_0$ iff $p_{\text{Holm}} < 0.05$).

| ID | Comparison (`A` vs. `B`) | Metric | Directional Test ($H_1$) | Summary Pass Threshold | Dev Ref. (`200–214`) | Dev Ref. Effect Range (`A - B`) |
| :-: | :--- | :--- | :--- | :---: | :---: | :--- |
| **P1** | `Proposed-Hyst` vs. `Always-On (+Prop. Assoc)` | `ee_mbits_per_j` | Superiority: $\Delta > 0$ | `27/27` | `27/27` (MET) | `+0.151` to `+6.406 Mb/J` (`+2.58%` to `+113.77%`) |
| **P2** | `Proposed-Hyst` vs. `Always-On (+Prop. Assoc)` | `outage_pct` | Non-inferiority: $\Delta < +2.0\text{ pp}$ | `≥ 25/27` | `26/27` (MET) | `-1.025` to `+1.532 pp` (fail: `fixed_2.5mps`, $p_{\text{Holm}}=0.0513$) |
| **P3** | `Proposed-Hyst` vs. `BB (full-cap, +Prop. Assoc)` | `flips_per_min` | Superiority: $\Delta < 0$ | `27/27` | `27/27` (MET) | `-600.3` to `-110.7 /min` (`-75.03%` to `-41.46%`) |
| **P4** | `Proposed-Hyst` vs. `Greedy-EE (+PA + Guards)` | `ee_mbits_per_j` | Superiority: $\Delta > 0$ | `≥ 24/27` | `26/27` (MET) | `+0.126` to `+1.326 Mb/J` (`+1.05%` to `+7.99%`; fail: `tilt_5.0mps`) |
| **P5** | `Proposed-Hyst` vs. `Greedy-EE (+PA + Guards)` | `flips_per_min` | Superiority: $\Delta < 0$ | `27/27` | `27/27` (MET) | `-226.9` to `-85.2 /min` (`-66.18%` to `-36.20%`) |
| **P6** | `Proposed-Hyst` vs. `Greedy-EE (+PA + Guards)` | `outage_pct` | Non-inferiority: $\Delta < +2.0\text{ pp}$ | `≥ 24/27` | `26/27` (MET) | `-0.215` to `+1.410 pp` (fail: `tilt_5.0mps`, $p_{\text{Holm}}=0.2091$) |
| **P7** | `Always-On (+Prop. Assoc)` vs. `Always-On` | `outage_pct` | Superiority: $\Delta < 0$ | `≥ 25/27` (claim limited to $\le 2.5\text{ m/s}$) | `25/27` (MET) | `-9.648` to `+1.894 pp` (fails: `fixed_5.0mps`, `tilt_5.0mps`) |
| **P8** | `Always-On (+Prop. Assoc)` vs. `Always-On` | `ho_per_s` | Superiority: $\Delta < 0$ | `27/27` | `27/27` (MET) | `-15.676` to `-2.538 HO/s` (`-51.52%` to `-26.49%`) |

### 4.3 Mandatory Per-Point Reporting Rule
- Scientific conclusions rest strictly on the **per-point Holm-adjusted decisions** in `stats/primary_holm_M216.csv`.
- The pass counts (`27/27`, `≥ 25/27`, `≥ 24/27`) serve as pre-registered summary criteria.
- **Every single failing operating point MUST be listed explicitly by `point_id`** alongside its paired difference, `p_raw`, and `p_holm` in `stats/verified_claims_sheet.md` and in the manuscript.
- For **P7**, even though all 27 points are included in the Holm family, the manuscript outage-reduction claim is explicitly scoped to pedestrian/moderate speeds ($\le 2.5\text{ m/s}$) and all user densities ($5\text{–}30\text{ UEs}$); high-speed ($5.0\text{ m/s}$) failures are explicitly reported and discussed (EMA smoothing / ride-through lag at fast cell crossings).

---

## 5. Co-Primary Estimands (Outside Holm — Always Reported)

To prevent cherry-picking against weaker baselines, **two-sided paired 95% Student-$t$ confidence intervals** are computed and reported at **all 27 unique operating points** in `stats/coprimary_ci.csv` (outside the primary Holm family) for `Proposed-Hyst` against both unguarded full-capacity sleepers:

1. `Proposed-Hyst` vs. `Blockage-Blind (full-cap, +Prop. Assoc)` (same-association unguarded sleeper — strongest raw-EE baseline on dev, mean rel. EE `-14.42%`)
2. `Proposed-Hyst` vs. `Blockage-Blind (full-cap)` (vanilla-association unguarded sleeper — mean rel. EE `-8.16%`)

**Metrics Always Reported (All 27 Points, Sign Reported Whatever It Is, No Superiority Claim Made):**
- `ee_mbits_per_j` (System EE, Mbits/J)
- `outage_pct` (User Outage Probability, %)
- `p5_throughput_mbps` (5th-Percentile User Throughput, Mbps)

**Dev Reference Summary (`outputs/week6_dev/stats/coprimary_ci.csv`, seeds `200–214`):**

| Contrast | Metric | Mean Diff Range (27 pts) | Rel. Diff Range (27 pts) | Mean Rel. Diff |
| :--- | :--- | ---: | ---: | ---: |
| `Proposed-Hyst` vs. `BB (full-cap, +Prop. Assoc)` | `ee_mbits_per_j` | `-3.399` to `-0.271 Mb/J` | `-27.77%` to `-4.33%` | `-14.42%` |
| `Proposed-Hyst` vs. `BB (full-cap, +Prop. Assoc)` | `outage_pct` | `+0.236` to `+2.989 pp` | `+0.61%` to `+11.78%` | `+3.36%` |
| `Proposed-Hyst` vs. `BB (full-cap, +Prop. Assoc)` | `p5_throughput_mbps` | `-8.726` to `-0.964 Mbps` | `-12.95%` to `-2.63%` | `-6.69%` |
| `Proposed-Hyst` vs. `BB (full-cap)` | `ee_mbits_per_j` | `-3.295` to `+0.231 Mb/J` | `-29.30%` to `+1.29%` | `-8.16%` |
| `Proposed-Hyst` vs. `BB (full-cap)` | `outage_pct` | `-9.599` to `+2.136 pp` | `-27.13%` to `+3.70%` | `-14.44%` |
| `Proposed-Hyst` vs. `BB (full-cap)` | `p5_throughput_mbps` | `-9.078` to `+14.041 Mbps` | `-13.93%` to `+20.95%` | `+3.91%` |

*(Note: Under Nighttime illumination, `Proposed-Hyst` slightly exceeds `Blockage-Blind (full-cap)` at `10 UEs` (`+1.04%`, non-significant $p=0.261$) while trailing slightly at `5` and `15–30 UEs` (`-0.18%` to `-1.94%`), and trails `BB+PA` across all 27 points (`-4.33%` to `-27.77%`). No blanket nighttime EE superiority claim over unguarded full-cap sleepers is made.)*

---

## 6. Secondary Analyses (Outside Primary Holm Family)

All secondary analyses are reported transparently outside the $M = 216$ primary Holm family:

1. **Paired TOST Equivalence — `Proposed-QL (Guard=ON)` vs. `Proposed-Hyst` (`stats/secondary_tost.csv`):**
   - Two One-Sided Tests (TOST) on per-seed relative EE differences $r_s = (\text{EE}_{\text{QL},s} - \text{EE}_{\text{Hyst},s}) / \text{EE}_{\text{Hyst},s}$ with symmetric equivalence bounds $[-\delta, +\delta] = [-3.0\%, +3.0\%]$ ($\alpha = 0.05$, equivalent to 90% CI strictly inside $\pm 3.0\%$).
   - Dev reference (`200–214`): `26/27` points equivalent (`-1.69%` to `+0.57%`, mean `-0.51%`; non-equivalent point: `mobility_orient/fixed_5.0mps`, rel `-1.69%`, 90% CI `[-3.58%, +0.21%]`, $p_{\text{TOST}} = 0.1208$).
   - **Claim restraint:** Practical equivalence between tabular Q-learning and hysteresis shows that this frozen 60-state tabular Q-table offers no material EE advantage over the lightweight hysteresis rule under dwell guards; it does **not** claim that deep RL or continuous-state RL is unnecessary.
2. **Dwell-Guard Ablation — `Proposed-QL (No Guard)` (Diagnostic B):**
   - Evaluates the identical frozen Q-table with `use_dwell_guard=False` on Daylight and Nighttime across `1×–100×` switching-energy scales, directly quantifying the EE-vs.-stability cost of the dwell guard (dev 1× Daylight: `16.37` vs. `13.70 Mb/J`, flips `610.9` vs. `166.3/min`, sub-timer flips `206.5` vs. `0.0`).
   - **Sanity-check framing:** Zero sub-timer flips (`sub_timer_flips == 0`) for `Proposed-Hyst`, `Proposed-QL (Guard=ON)`, and `Greedy-EE (+Prop. Assoc + Guards)` is enforced deterministically by code and is reported strictly as a **verification invariant / sanity check**, not an empirical scientific discovery.
3. **Non-Parametric Sensitivity Check — Paired Wilcoxon Signed-Rank (`primary_holm_M216.csv`):**
   - Computed alongside every one-sided paired Student-$t$ test across all $M = 216$ primary tests (`p_wilcoxon`, `p_wilcoxon_holm`). Dev reference concordance: `P1 27/27`, `P2 26/27`, `P3 27/27`, `P4 25/27`, `P5 27/27`, `P6 26/27`, `P7 25/27`, `P8 27/27`.
4. **Stationary ($0.0\text{ m/s}$) Handover & 6-Cause Outage Diagnostic (Diagnostic A / Table A):**
   - Tests whether 3D device tilt jitter and 2-state Markov blockage drive handovers and outage when UEs are completely stationary (`0.0 m/s`), comparing `Always-On` vs. `Always-On (+Prop. Assoc)` across 4 impairment conditions (`stat_flat_no_blk`, `stat_tilt_only`, `stat_blk_only`, `stat_tilt_and_blk`) plus `mobile_nominal_ref`, with mutually exclusive 6-cause outage conservation (`< 1e-9` error).
   - Dev reference (`200–214`, `Always-On` -> `Always-On (+Prop. Assoc)`): `stat_flat_no_blk`: `0.00 -> 0.00 HO/s`; `stat_tilt_only`: `3.75 -> 1.24 HO/s`; `stat_blk_only`: `7.83 -> 4.74 HO/s`; `stat_tilt_and_blk`: `10.28 -> 4.73 HO/s` (`34.51% -> 26.49%` outage); `mobile_nominal_ref`: `13.79 -> 7.87 HO/s` (`42.78% -> 34.82%` outage).

---

## 7. Switching-Cost Sensitivity Analysis (Diagnostic B)

- **Frozen Scale Grid:** `DIAG_B_SCALES = [1.0, 5.0, 15.0, 25.0, 50.0, 100.0]` applied multiplicatively to `LIFI_TRANSITION_ENERGY_J` in `PowerModel` (Daylight and Nighttime, 10 UEs, `varying_pause`, nominal blockage, Soltani 3D tilt, 7 diagnostic controllers).
- **Break-Even Calculation (`diagnostics/diag_breakeven.csv`):**
  - For **scale-invariant** controller pairs (identical throughput and flip rate across scales), exact analytical break-even multiplier:
    $$k^* = \frac{T_A P_{0,B} - T_B P_{0,A}}{T_B p_A - T_A p_B},$$
    where $P_0 = P_{\text{total}}(1\times) - P_{\text{trans}}(1\times)$ is non-transition power and $p = P_{\text{trans}}(1\times)$ is nominal transition power (`method="analytical"`).
  - For **scale-reactive** controller pairs (`Proposed-Hyst` in Daylight, `Greedy-EE` variants), piecewise-linear interpolation between adjacent grid scales (`method="empirical"`), with the 1× analytical estimate also logged as `k_star_analytical_approx`.
  - Every row logs `bracketed_by_grid` (`True`/`False`).
- **Framing Rule:** Break-even $k^*$ values are strictly **model-sensitivity break-even thresholds**, NOT hardware-calibrated claims about real LiFi AP switching energies.
- **Dev Reference Break-Even Values (`outputs/week6_dev/diagnostics/diag_breakeven.csv`, 14/14 `bracketed_by_grid=True`):**
  - Daylight `Proposed-Hyst` vs. `BB (full-cap, +Prop. Assoc)`: **`k* = 56.02×`** (`empirical`; approx analytical `54.86×`).
  - Daylight `Proposed-Hyst` vs. `BB (full-cap)`: **`k* = 12.77×`** (`empirical`; approx analytical `12.70×`).
  - Daylight `Proposed-Hyst` vs. `Greedy-EE`: **`k* = 8.35×`** (`empirical`; approx analytical `8.10×`).
  - Daylight `Proposed-Hyst` vs. `Proposed-QL (No Guard)`: **`k* = 44.61×`** (`empirical`; approx analytical `43.93×`).
  - Nighttime `Proposed-Hyst` vs. `BB (full-cap, +Prop. Assoc)`: **`k* = 84.87×`** (`analytical`; empirical `86.44×`).
  - Nighttime `Proposed-Hyst` vs. `Proposed-QL (No Guard)`: **`k* = 93.13×`** (`analytical`; empirical `94.00×`).

---

## 8. Flip-Cost Justification (Why AP Sleep Flips Matter Beyond Nominal Energy)

Because nominal transition energy (`0.04–0.15 J` per wake) accounts for `< 1.2%` of total system power at `1×` scale, raw EE alone favors aggressive unguarded toggling (`370–837 flips/min`). Suppressing high-frequency AP state flips is motivated by four hardware and system considerations, explicitly partitioned into **modelled** vs. **unmodeled** effects in this simulator:

| Flip-Cost Factor | Physical / Protocol Mechanism | Status in `hlwnet_sleep_lb` Simulator |
| :--- | :--- | :--- |
| **1. Transition Energy ($E_{\text{trans}}$)** | Energy expended charging/discharging LiFi AFE/DSP/bias-tee rails (`0.04–0.15 J` wake, `0.01 J` sleep) | **Modelled** (`power_model.py`, scaled `1×–100×` in Diagnostic B) |
| **2. Hardware Wake Latency ($T_{\text{wake}}$)** | PLL lock, ADC/DAC warm-up, and bias stabilization (`10–50 ms` per tier) | **Modelled** (`power_model.py`, parallel `max(T_ho, T_wake)` stacking) |
| **3. LED Driver Thermal Cycling & Hardware Lifetime** | Repeated high-rate switching of power rails and modulation MOSFETs induces junction thermal cycling and electrolytic-capacitor fatigue across multi-year ceiling-luminaire deployments | **Unmodeled** (qualitative hardware-reliability motivation; stated as an assumption) |
| **4. Control-Plane Signaling & Optical Re-Sync Overhead** | Each AP state transition incurs SDN southbound control messages, MAC beacon/frame re-synchronization, and PHY AGC re-locking across the backhaul controller | **Unmodeled** (stated explicitly as an unmodeled system overhead) |
| **5. Visible Flicker & Illumination Quality (IEEE 1789)** | Under our **decoupled illumination architecture**, DC LED illumination current stays constant while communication hardware sleeps, producing **zero visible flicker** under ideal electrical decoupling. Flicker / IEEE 1789 modulation-depth risk arises *only* if practical driver parasitics couple communication-tier switching transients into the optical DC bias | **Decoupled (zero flicker modelled)**; driver-coupling risk listed as an unmodeled hardware caveat, **not** claimed as a simulated benefit |

---

## 9. Sleeping-AP Physical Observability Assumption (Modeling Limitation)

In `run_experiments.py`, every controller receives `pot_lifi = compute_lifi_metrics(..., active_ap_mask=None)` at each `200 ms` control tick, which provides candidate optical link SINR and potential rate even for LiFi APs currently in `DOZE` (`SleepTier.DOZE`).

- **Physical Realization Assumption:** Observing candidate link quality from dozing LiFi APs assumes either:
  1. Ultra-low-duty-cycle discovery beacons piggybacked on the active LED illumination DC bias (or brief `LISTEN_CCA` pilot windows) whose beacon energy and airtime overhead are negligible; **or**
  2. Centralized SDN channel-gain estimation using UE indoor localization (via Wi-Fi RTT/CSI or infrared uplink) combined with smartphone IMU orientation reports and known static luminaire geometry.
- **Fairness & Scope:** This observability assumption is applied **identically** to every sleep controller (`Random-Sleep`, `Blockage-Blind (half-cap)`, `Blockage-Blind (full-cap)`, `Blockage-Blind (full-cap, +Prop. Assoc)`, `Greedy-EE`, `Greedy-EE (+Prop. Assoc + Guards)`, `Proposed-Hyst`, and `Proposed-QL`). Zero beacon energy overhead and zero localization/CSI-estimation error are explicitly listed as a **System Model assumption and limitation**.

---

## 10. Pre-Registered Claim Wording (§4.3 Option A), Freeze Gate & Post-Freeze Bug Protocol

### 10.1 Pre-Registered Headline Claim Wording (Option A)
Manuscript abstracts, introductions, and conclusions shall follow this exact claim structure, with bracketed placeholders populated strictly from locked test seeds `300–314` (`outputs/week6_final/stats/verified_claims_sheet.md` and `diag_breakeven.csv`):

> *"Against a same-association unguarded sleeper (`Blockage-Blind (full-cap, +Prop. Assoc)`), the proposed sleep guards cut AP state flips by **[X–Y%]** *(dev ref: `41.5–75.0%`, `27/27` Holm-significant)* at an EE cost of **[U–V%]** *(dev ref: `4.3–27.8%`, mean `14.4%`)* under the nominal transition-energy model. Pure energy break-even requires $\approx$ **[k\*]**$\times$ nominal transition energy *(dev ref: `56.0×` Daylight empirical, `84.9×` Nighttime analytical; `12.8×` Daylight vs. vanilla `Blockage-Blind (full-cap)`)*. Across all operating conditions, the proposed association logic (`ProposedAssociator`) provides the dominant handover and outage gains over `Always-On` *(dev ref: `26.5–51.5%` HO reduction at `27/27` pts; `3.3–9.6 pp` outage reduction at speeds $\le 2.5\text{ m/s}$)*, while guarded AP sleeping delivers **[A–B%]** pure EE gain over `Always-On (+Prop. Assoc)` *(dev ref: `+2.6%` to `+113.8%`, `27/27` pts)* with outage non-inferiority within $+2.0\text{ pp}$ at **[N/27]** points *(dev ref: `26/27`)* and beats a comparably guarded centralized `Greedy-EE` baseline in both EE (**[M/27]** pts, dev ref `26/27`) and flip stability (`27/27` pts, dev ref `36.2–66.2%` fewer flips)."*

### 10.2 Smoke Check & Freeze Gate Rules (§4.2)
1. **Programmatic Test-Seed Lock:** Executing `run_experiments.py` or `run_week6_diagnostics.py` on any seed $\ge 300$ (`partition="test"`) invokes `check_source_tree_and_freeze_tag(require_freeze=True)` and **refuses execution** (`RuntimeError`) if:
   - any locked physics/test/Q-table file is modified;
   - `git status --porcelain` reports any modified or untracked file outside generated run directories (`outputs/week6_final/`, `outputs/week6_dev/`, `outputs/week6_smoke/`, `outputs/golden/`); or
   - `HEAD` does not carry an **annotated** Git freeze tag (`v0.6.2-code-frozen`, superseding `v0.6.1-code-frozen` for presentation and metric definitions only).
   Enforced and verified by unit tests `test_test_seed_freeze_lock_refuses_dirty_or_untagged` and `test_real_git_freeze_lock_checks_dirty_and_untagged`.
2. **Pre-Freeze Seed-299 Smoke Verification:** Prior to tagging `v0.6.1-code-frozen`, a full $30.0\text{ s}$ smoke run on `seed = 299` across all 10 controllers and all 5 sweeps (`outputs/week6_smoke/`, deleted before final commit) verified: `0` NaN/inf values, `0` sub-timer flips on all guarded controllers, outage-cause sum conservation error $\le 10^{-8}$, and bit-exact `outputs/qtable_week4.npy` invariance.
3. **Cryptographic Freeze Record:** `FREEZE_MANIFEST.json` records SHA-256 digests of all simulator modules, runners, analysis/figure scripts, `outputs/qtable_week4.npy`, `FROZEN_DEDUP_MAPPING`, `CHANGELOG_WEEK6.md`, and this `PREREGISTRATION_WEEK6.md`, committed and tagged `v0.6.2-code-frozen` (keeping `v0.6.1-code-frozen` intact).

### 10.3 Post-Freeze Bug Protocol
If a verifiable software bug is discovered *after* locked test seeds `300–314` have been executed:
1. Do **not** silently patch and re-run on `300–314`.
2. Publicly document the exact bug, affected files, and impact in `CHANGELOG_WEEK6.md`.
3. Fix the bug, add a regression test, commit, and create a new annotated tag (e.g., `v0.6.3-code-frozen`).
4. Execute the clean confirmatory run on the untouched recovery partition **`400–414`**, reporting both the disclosure and the clean `400–414` results.
