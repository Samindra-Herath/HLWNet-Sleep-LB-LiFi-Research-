# Week 6 Verified Statistical Claims Sheet (`outputs/week6_dev`)

- **Unique physical operating points analyzed:** `27` (deduplicated from 31 sweep slots; cross-sweep duplicate CRN identity verified).
- **Strongest raw-EE baseline by scale-invariant mean relative EE gain ($G_{rel}$):** `Blockage-Blind (full-cap, +Prop. Assoc)`.
- **Primary comparator evaluated:** `Blockage-Blind (full-cap, +Prop. Assoc)` (alongside `Greedy-EE (+Prop. Assoc + Guards)` and `Always-On (+Prop. Assoc)`).
- **Multiple-testing correction:** Holm-Bonferroni across $m = 27$ unique operating points ($\alpha = 0.05$).

## 1. Scale-Invariant Comparator Ranking (27 Unique Operating Points)

| Comparator | Mean Rel. EE Gain of Hyst (%) | Median (%) | Min (%) | Max (%) | Hyst > Comp. (pts) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Blockage-Blind (full-cap, +Prop. Assoc)` | -14.42% | -14.25% | -27.77% | -4.33% | 0/27 |
| `Blockage-Blind (full-cap)` | -8.16% | -7.28% | -29.30% | +1.29% | 2/27 |
| `Greedy-EE` | -5.90% | -5.63% | -27.34% | +5.59% | 7/27 |
| `Greedy-EE (+Prop. Assoc + Guards)` | +4.69% | +4.72% | +1.05% | +7.99% | 27/27 |
| `Always-On (+Prop. Assoc)` | +32.19% | +31.05% | +2.58% | +113.77% | 27/27 |

## 2. Paired EE & Secondary Metric Summary (Holm-Corrected, $m = 27$)

### `Proposed-Hyst` vs. `Blockage-Blind (full-cap, +Prop. Assoc)`
- **System EE:** rel. diff range `-27.77%` to `-4.33%` (mean `-14.42%`); Holm-significant higher: `0/27`, Holm-significant lower: `27/27`.
- **Outage (%):** diff range `+0.24` to `+2.99` pp (Holm-sig lower outage: `0/27`, Holm-sig higher outage: `22/27`).
- **Sleep-Flip Rate:** rel. diff range `-75.0% to -41.5%`.

### `Proposed-Hyst` vs. `Blockage-Blind (full-cap)`
- **System EE:** rel. diff range `-29.30%` to `+1.29%` (mean `-8.16%`); Holm-significant higher: `0/27`, Holm-significant lower: `20/27`.
- **Outage (%):** diff range `-9.60` to `+2.14` pp (Holm-sig lower outage: `25/27`, Holm-sig higher outage: `2/27`).
- **Sleep-Flip Rate:** rel. diff range `-82.4% to -54.5%`.

### `Proposed-Hyst` vs. `Greedy-EE (+Prop. Assoc + Guards)`
- **System EE:** rel. diff range `+1.05%` to `+7.99%` (mean `+4.69%`); Holm-significant higher: `26/27`, Holm-significant lower: `0/27`.
- **Outage (%):** diff range `-0.21` to `+1.41` pp (Holm-sig lower outage: `0/27`, Holm-sig higher outage: `5/27`).
- **Sleep-Flip Rate:** rel. diff range `-66.2% to -36.2%`.

### `Proposed-Hyst` vs. `Always-On (+Prop. Assoc)`
- **System EE:** rel. diff range `+2.58%` to `+113.77%` (mean `+32.19%`); Holm-significant higher: `27/27`, Holm-significant lower: `0/27`.
- **Outage (%):** diff range `-1.02` to `+1.53` pp (Holm-sig lower outage: `3/27`, Holm-sig higher outage: `2/27`).
- **Sleep-Flip Rate:** rel. diff range `N/A (0 baseline flips)`.

## 3. Paired TOST Equivalence: `Proposed-QL` vs. `Proposed-Hyst` (`±3.0%` EE Margin)

- **Points clearing TOST equivalence ($p_{\text{TOST}} < 0.05$):** `26/27`.
- **Relative EE difference (`QL` vs. `Hyst`):** `-1.69%` to `+0.57%` (mean `-0.51%`).
- **Points NOT clearing TOST equivalence (do not claim tied/equivalent):**
  - `mobility_orient/fixed_5.0mps`: rel=-1.69% (90% CI [-3.58%, +0.21%], p_tost=0.1208)
