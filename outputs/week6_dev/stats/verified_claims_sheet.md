# Week 6 Verified Claims Sheet (`A:/hlwnet_sleep_lb/outputs/week6_dev`)

- **Primary controller:** `Proposed-Hyst` (single pre-registered primary controller; `Proposed-QL` evaluated strictly as a secondary comparison outside the primary Holm family).
- **Unique physical operating points:** `27` (deduplicated from 31 sweep slots; mapping SHA-256 `b91b2b4c9cba76e4...`).
- **Combined primary Holm-Bonferroni family size:** `M = 216` one-sided paired Student-$t$ tests ($\alpha = 0.05$).
- **Strongest raw-EE baseline by scale-invariant mean relative EE gain:** `Blockage-Blind (full-cap, +Prop. Assoc)`.

## 1. Scale-Invariant Comparator Ranking (27 Unique Points)

| Comparator | Mean Rel. EE Gain (%) | Median (%) | Min (%) | Max (%) | Primary > Comp. |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Blockage-Blind (full-cap, +Prop. Assoc)` | -14.42% | -14.25% | -27.77% | -4.33% | 0/27 |
| `Blockage-Blind (full-cap)` | -8.16% | -7.28% | -29.30% | +1.29% | 2/27 |
| `Greedy-EE` | -5.90% | -5.63% | -27.34% | +5.59% | 7/27 |
| `Greedy-EE (+Prop. Assoc + Guards)` | +4.69% | +4.72% | +1.05% | +7.99% | 27/27 |
| `Always-On (+Prop. Assoc)` | +32.19% | +31.05% | +2.58% | +113.77% | 27/27 |

## 2. Combined Primary Holm-Bonferroni Family (`M = 216`, $\alpha = 0.05$)

| ID | Claim | Comparison | Metric | Pass (`p_holm < 0.05`) | Threshold | Summary | Wilcoxon Pass |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **P1** | Pure AP-sleep EE superiority | `Proposed-Hyst` vs. `Always-On (+Prop. Assoc)` | `ee_mbits_per_j` | `27/27` | `≥ 27/27` | **MET** | `27/27` |
| **P2** | Pure AP-sleep outage non-inferiority | `Proposed-Hyst` vs. `Always-On (+Prop. Assoc)` | `outage_pct` | `26/27` | `≥ 25/27` | **MET** | `26/27` |
| **P3** | Sleep-guard flip suppression vs. same-assoc unguarded sleeper | `Proposed-Hyst` vs. `Blockage-Blind (full-cap, +Prop. Assoc)` | `flips_per_min` | `27/27` | `≥ 27/27` | **MET** | `27/27` |
| **P4** | EE superiority vs. guarded centralized Greedy | `Proposed-Hyst` vs. `Greedy-EE (+Prop. Assoc + Guards)` | `ee_mbits_per_j` | `26/27` | `≥ 24/27` | **MET** | `25/27` |
| **P5** | Flip suppression vs. guarded centralized Greedy | `Proposed-Hyst` vs. `Greedy-EE (+Prop. Assoc + Guards)` | `flips_per_min` | `27/27` | `≥ 27/27` | **MET** | `27/27` |
| **P6** | Outage non-inferiority vs. guarded centralized Greedy | `Proposed-Hyst` vs. `Greedy-EE (+Prop. Assoc + Guards)` | `outage_pct` | `26/27` | `≥ 24/27` | **MET** | `26/27` |
| **P7** | Association outage reduction (walking <=2.5 m/s + 5-30 UEs) | `Always-On (+Prop. Assoc)` vs. `Always-On` | `outage_pct` | `25/27` | `≥ 25/27` | **MET** | `25/27` |
| **P8** | Association handover-rate reduction | `Always-On (+Prop. Assoc)` vs. `Always-On` | `ho_per_s` | `27/27` | `≥ 27/27` | **MET** | `27/27` |

## 3. Explicit List of All Primary Family Failures

### Failing Points for P2 (Pure AP-sleep outage non-inferiority)
- `mobility_orient/fixed_2.5mps`: diff=`+1.5320` (`+3.77%`), `p_raw=0.010257`, `p_holm=0.051285`
### Failing Points for P4 (EE superiority vs. guarded centralized Greedy)
- `mobility_orient/tilt_5.0mps`: diff=`+0.1262` (`+2.11%`), `p_raw=0.052282`, `p_holm=0.20913`
### Failing Points for P6 (Outage non-inferiority vs. guarded centralized Greedy)
- `mobility_orient/tilt_5.0mps`: diff=`+1.4098` (`+2.20%`), `p_raw=0.054507`, `p_holm=0.20913`
### Failing Points for P7 (Association outage reduction (walking <=2.5 m/s + 5-30 UEs))
- `mobility_orient/fixed_5.0mps`: diff=`+1.8936` (`+3.27%`), `p_raw=0.99988`, `p_holm=1`
- `mobility_orient/tilt_5.0mps`: diff=`+0.1089` (`+0.17%`), `p_raw=0.63169`, `p_holm=1`

## 4. Co-Primary Estimands (Outside Holm — Always Reported)

### `Proposed-Hyst` vs. `Blockage-Blind (full-cap, +Prop. Assoc)`
- **`ee_mbits_per_j`:** mean diff range `-3.399` to `-0.271` (rel. `-27.77%` to `-4.33%`, mean rel. `-14.42%`).
- **`outage_pct`:** mean diff range `+0.236` to `+2.989` (rel. `+0.61%` to `+11.78%`, mean rel. `+3.36%`).
- **`p5_throughput_mbps`:** mean diff range `-8.726` to `-0.964` (rel. `-12.95%` to `-2.63%`, mean rel. `-6.69%`).

### `Proposed-Hyst` vs. `Blockage-Blind (full-cap)`
- **`ee_mbits_per_j`:** mean diff range `-3.295` to `+0.231` (rel. `-29.30%` to `+1.29%`, mean rel. `-8.16%`).
- **`outage_pct`:** mean diff range `-9.599` to `+2.136` (rel. `-27.13%` to `+3.70%`, mean rel. `-14.44%`).
- **`p5_throughput_mbps`:** mean diff range `-9.078` to `+14.041` (rel. `-13.93%` to `+20.95%`, mean rel. `+3.91%`).

## 5. Secondary Paired TOST Equivalence (Outside Primary Holm): `Proposed-QL` vs. `Proposed-Hyst` (`±3.0%` EE)

- **Points clearing TOST equivalence ($p_{\text{TOST}} < 0.05$):** `26/27`.
- **Relative EE difference:** `-1.69%` to `+0.57%` (mean `-0.51%`).
- **Non-equivalent point:** `mobility_orient/fixed_5.0mps` (rel=`-1.69%`, 90% CI `[-3.58%, +0.21%]`, `p_tost=0.1208`).

## 6. Switching-Cost Break-Even Sensitivity (`diag_breakeven.csv`)

| Mode | Controller A | Comparator B | Method | `k*` | Analytical (approx) | Bracketed by Grid |
| :--- | :--- | :--- | :--- | ---: | ---: | :---: |
| `daylight` | `Proposed-Hyst` | `Blockage-Blind (full-cap, +Prop. Assoc)` | `empirical` | `56.02×` | `54.86×` | `True` |
| `daylight` | `Proposed-Hyst` | `Blockage-Blind (full-cap)` | `empirical` | `12.77×` | `12.70×` | `True` |
| `daylight` | `Proposed-Hyst` | `Greedy-EE` | `empirical` | `8.35×` | `8.10×` | `True` |
| `daylight` | `Proposed-Hyst` | `Proposed-QL (No Guard)` | `empirical` | `44.61×` | `43.93×` | `True` |
| `daylight` | `Proposed-QL (Guard=ON)` | `Blockage-Blind (full-cap, +Prop. Assoc)` | `analytical` | `51.73×` | `51.73×` | `True` |
| `daylight` | `Proposed-QL (Guard=ON)` | `Blockage-Blind (full-cap)` | `analytical` | `12.07×` | `12.07×` | `True` |
| `daylight` | `Proposed-QL (Guard=ON)` | `Proposed-QL (No Guard)` | `analytical` | `41.62×` | `41.62×` | `True` |
| `nighttime` | `Proposed-Hyst` | `Blockage-Blind (full-cap, +Prop. Assoc)` | `analytical` | `84.87×` | `84.87×` | `True` |
| `nighttime` | `Proposed-Hyst` | `Blockage-Blind (full-cap)` | `analytical` | `0.00×` | `0.00×` | `True` |
| `nighttime` | `Proposed-Hyst` | `Greedy-EE` | `empirical` | `1.00×` | `0.00×` | `True` |
| `nighttime` | `Proposed-Hyst` | `Proposed-QL (No Guard)` | `analytical` | `93.13×` | `93.13×` | `True` |
| `nighttime` | `Proposed-QL (Guard=ON)` | `Blockage-Blind (full-cap, +Prop. Assoc)` | `analytical` | `84.18×` | `84.18×` | `True` |
| `nighttime` | `Proposed-QL (Guard=ON)` | `Blockage-Blind (full-cap)` | `analytical` | `0.00×` | `0.00×` | `True` |
| `nighttime` | `Proposed-QL (Guard=ON)` | `Proposed-QL (No Guard)` | `analytical` | `91.34×` | `91.34×` | `True` |
