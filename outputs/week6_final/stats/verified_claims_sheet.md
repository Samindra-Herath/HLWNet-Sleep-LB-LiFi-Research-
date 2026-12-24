# Week 6 Verified Claims Sheet (`outputs/week6_final`)

- **Primary controller:** `Proposed-Hyst` (single pre-registered primary controller; `Proposed-QL` evaluated strictly as a secondary comparison outside the primary Holm family).
- **Unique physical operating points:** `27` (deduplicated from 31 sweep slots; mapping SHA-256 `b91b2b4c9cba76e4...`).
- **Combined primary Holm-Bonferroni family size:** `M = 216` one-sided paired Student-$t$ tests ($\alpha = 0.05$).
- **Strongest raw-EE baseline by scale-invariant mean relative EE gain:** `Blockage-Blind (full-cap, +Prop. Assoc)`.

## 1. Scale-Invariant Comparator Ranking (27 Unique Points)

| Comparator | Mean Rel. EE Gain (%) | Median (%) | Min (%) | Max (%) | Primary > Comp. |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Blockage-Blind (full-cap, +Prop. Assoc)` | -14.50% | -14.21% | -29.48% | -4.20% | 0/27 |
| `Blockage-Blind (full-cap)` | -8.48% | -8.10% | -31.08% | +0.65% | 2/27 |
| `Greedy-EE` | -6.18% | -5.78% | -28.54% | +5.86% | 8/27 |
| `Greedy-EE (+Prop. Assoc + Guards)` | +4.81% | +4.49% | +0.89% | +10.61% | 27/27 |
| `Always-On (+Prop. Assoc)` | +31.54% | +31.57% | +2.15% | +113.39% | 27/27 |

## 2. Combined Primary Holm-Bonferroni Family (`M = 216`, $\alpha = 0.05$)

| ID | Claim | Comparison | Metric | Pass (`p_holm < 0.05`) | Threshold | Summary | Wilcoxon Pass |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **P1** | Pure AP-sleep EE superiority | `Proposed-Hyst` vs. `Always-On (+Prop. Assoc)` | `ee_mbits_per_j` | `27/27` | `≥ 27/27` | **MET** | `27/27` |
| **P2** | Pure AP-sleep outage non-inferiority | `Proposed-Hyst` vs. `Always-On (+Prop. Assoc)` | `outage_pct` | `27/27` | `≥ 25/27` | **MET** | `27/27` |
| **P3** | Sleep-guard flip suppression vs. same-assoc unguarded sleeper | `Proposed-Hyst` vs. `Blockage-Blind (full-cap, +Prop. Assoc)` | `flips_per_min` | `27/27` | `≥ 27/27` | **MET** | `27/27` |
| **P4** | EE superiority vs. guarded centralized Greedy | `Proposed-Hyst` vs. `Greedy-EE (+Prop. Assoc + Guards)` | `ee_mbits_per_j` | `24/27` | `≥ 24/27` | **MET** | `24/27` |
| **P5** | Flip suppression vs. guarded centralized Greedy | `Proposed-Hyst` vs. `Greedy-EE (+Prop. Assoc + Guards)` | `flips_per_min` | `27/27` | `≥ 27/27` | **MET** | `27/27` |
| **P6** | Outage non-inferiority vs. guarded centralized Greedy | `Proposed-Hyst` vs. `Greedy-EE (+Prop. Assoc + Guards)` | `outage_pct` | `20/27` | `≥ 24/27` | **NOT MET** | `19/27` |
| **P7** | Association outage reduction (walking <=2.5 m/s + 5-30 UEs) | `Always-On (+Prop. Assoc)` vs. `Always-On` | `outage_pct` | `25/27` | `≥ 25/27` | **MET** | `25/27` |
| **P8** | Association handover-rate reduction | `Always-On (+Prop. Assoc)` vs. `Always-On` | `ho_per_s` | `27/27` | `≥ 27/27` | **MET** | `27/27` |

## 3. Explicit List of All Primary Family Failures

### Failing Points for P4 (EE superiority vs. guarded centralized Greedy)
- `blockage/severe`: diff=`+0.2054` (`+2.80%`), `p_raw=0.009703`, `p_holm=0.063596`
- `mobility_orient/tilt_5.0mps`: diff=`+0.0527` (`+0.89%`), `p_raw=0.26674`, `p_holm=0.80022`
- `density/day_30ue`: diff=`+0.1584` (`+1.13%`), `p_raw=0.0043146`, `p_holm=0.051775`
### Failing Points for P6 (Outage non-inferiority vs. guarded centralized Greedy)
- `lighting/daylight`: diff=`+0.6067` (`+1.75%`), `p_raw=0.0049497`, `p_holm=0.052581`
- `blockage/heavy`: diff=`+1.2156` (`+2.68%`), `p_raw=0.010654`, `p_holm=0.063596`
- `mobility_orient/tilt_1.0mps`: diff=`+1.0640` (`+3.18%`), `p_raw=0.0090852`, `p_holm=0.063596`
- `mobility_orient/tilt_5.0mps`: diff=`+0.9513` (`+1.47%`), `p_raw=0.0047801`, `p_holm=0.052581`
- `mobility_mode/constant`: diff=`+1.0347` (`+2.76%`), `p_raw=0.023951`, `p_holm=0.095802`
- `mobility_mode/varying`: diff=`+1.2976` (`+3.72%`), `p_raw=0.0071606`, `p_holm=0.057285`
- `density/day_5ue`: diff=`+0.4960` (`+1.54%`), `p_raw=0.0055532`, `p_holm=0.052581`
### Failing Points for P7 (Association outage reduction (walking <=2.5 m/s + 5-30 UEs))
- `mobility_orient/fixed_5.0mps`: diff=`+1.8987` (`+3.30%`), `p_raw=0.99959`, `p_holm=1`
- `mobility_orient/tilt_5.0mps`: diff=`+0.0489` (`+0.07%`), `p_raw=0.5574`, `p_holm=1`

## 4. Co-Primary Estimands (Outside Holm — Always Reported)

### `Proposed-Hyst` vs. `Blockage-Blind (full-cap, +Prop. Assoc)`
- **`ee_mbits_per_j`:** mean diff range `-3.243` to `-0.268` (rel. `-29.48%` to `-4.20%`, mean rel. `-14.50%`).
- **`outage_pct`:** mean diff range `+0.257` to `+2.518` (rel. `+0.68%` to `+9.66%`, mean rel. `+3.28%`).
- **`p5_throughput_mbps`:** mean diff range `-9.118` to `-0.416` (rel. `-14.42%` to `-1.12%`, mean rel. `-6.53%`).

### `Proposed-Hyst` vs. `Blockage-Blind (full-cap)`
- **`ee_mbits_per_j`:** mean diff range `-3.449` to `+0.020` (rel. `-31.08%` to `+0.65%`, mean rel. `-8.48%`).
- **`outage_pct`:** mean diff range `-8.835` to `+2.472` (rel. `-24.98%` to `+4.31%`, mean rel. `-13.88%`).
- **`p5_throughput_mbps`:** mean diff range `-11.561` to `+13.289` (rel. `-17.55%` to `+17.16%`, mean rel. `+3.22%`).

## 5. Secondary Paired TOST Equivalence (Outside Primary Holm): `Proposed-QL` vs. `Proposed-Hyst` (`±3.0%` EE)

- **Points clearing TOST equivalence ($p_{\text{TOST}} < 0.05$):** `27/27`.
- **Relative EE difference:** `-1.73%` to `+0.49%` (mean `-0.66%`).

## 6. Switching-Cost Break-Even Sensitivity (`diag_breakeven.csv`)

| Mode | Controller A | Comparator B | Method | `k*` | Analytical (approx) | Bracketed by Grid |
| :--- | :--- | :--- | :--- | ---: | ---: | :---: |
| `daylight` | `Proposed-Hyst` | `Blockage-Blind (full-cap, +Prop. Assoc)` | `empirical` | `49.19×` | `48.88×` | `True` |
| `daylight` | `Proposed-Hyst` | `Blockage-Blind (full-cap)` | `empirical` | `13.03×` | `12.96×` | `True` |
| `daylight` | `Proposed-Hyst` | `Greedy-EE` | `empirical` | `8.44×` | `8.50×` | `True` |
| `daylight` | `Proposed-Hyst` | `Proposed-QL (No Guard)` | `empirical` | `39.26×` | `37.74×` | `True` |
| `daylight` | `Proposed-QL (Guard=ON)` | `Blockage-Blind (full-cap, +Prop. Assoc)` | `analytical` | `50.97×` | `50.97×` | `True` |
| `daylight` | `Proposed-QL (Guard=ON)` | `Blockage-Blind (full-cap)` | `analytical` | `14.00×` | `14.00×` | `True` |
| `daylight` | `Proposed-QL (Guard=ON)` | `Proposed-QL (No Guard)` | `analytical` | `39.57×` | `39.57×` | `True` |
| `nighttime` | `Proposed-Hyst` | `Blockage-Blind (full-cap, +Prop. Assoc)` | `analytical` | `73.08×` | `73.08×` | `True` |
| `nighttime` | `Proposed-Hyst` | `Blockage-Blind (full-cap)` | `analytical` | `0.00×` | `0.00×` | `True` |
| `nighttime` | `Proposed-Hyst` | `Greedy-EE` | `empirical` | `1.00×` | `0.00×` | `True` |
| `nighttime` | `Proposed-Hyst` | `Proposed-QL (No Guard)` | `analytical` | `65.39×` | `65.39×` | `True` |
| `nighttime` | `Proposed-QL (Guard=ON)` | `Blockage-Blind (full-cap, +Prop. Assoc)` | `analytical` | `81.52×` | `81.52×` | `True` |
| `nighttime` | `Proposed-QL (Guard=ON)` | `Blockage-Blind (full-cap)` | `analytical` | `5.02×` | `5.02×` | `True` |
| `nighttime` | `Proposed-QL (Guard=ON)` | `Proposed-QL (No Guard)` | `analytical` | `77.39×` | `77.39×` | `True` |
