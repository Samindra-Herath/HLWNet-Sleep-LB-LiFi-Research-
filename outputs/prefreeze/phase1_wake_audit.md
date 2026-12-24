# Phase 1 Wake-Latency Audit (`hlwnet_sleep_lb`)

**Audit Verdict:** **Branch 1a — Wake-up latency IS already modelled and enforced in the shared environment layer identically across all controllers**, with **parallel (`max(T_ho, T_wake)`) stacking** relative to HHO/VHO delays.

All code paths verified against commit `4248cca` (base `v0.5-week5-locked` physics files `config.py`, `power_model.py`, `metrics.py` untouched). Every numerical result cited below is read directly from `config.py` or `outputs/week6_dev/summary/week6_{lighting,density}_summary.csv`.

---

## 1. Per-Tier Transition Energy (`config.py` & `power_model.py`)

Defined in `config.py:165-171` (`LIFI_TRANSITION_ENERGY_J`, Joules per AP state transition `prev_tier -> new_tier`):

| `prev_tier` \ `new_tier` | `DOZE (0)` | `LISTEN_CCA (1)` | `REDUCED_CAP (2)` | `FULL_ACTIVE (3)` |
| :--- | ---: | ---: | ---: | ---: |
| **`DOZE (0)`** | `0.00 J` | `0.04 J` | `0.10 J` | `0.15 J` |
| **`LISTEN_CCA (1)`** | `0.01 J` | `0.00 J` | `0.06 J` | `0.10 J` |
| **`REDUCED_CAP (2)`** | `0.01 J` | `0.01 J` | `0.00 J` | `0.04 J` |
| **`FULL_ACTIVE (3)`** | `0.01 J` | `0.01 J` | `0.01 J` | `0.00 J` |

- **Where charged:** `PowerModel.compute_step_power()` (`power_model.py:100-103`) computes `e_trans = sum(trans_energy_mat[prev_ap_states, ap_states])` and `p_trans = e_trans / self.dt` on the single physics tick (`dt = 0.010 s`) where `ap_states` transitions.
- **Energy integration:** `StreamingMetrics.update()` integrates `trans_energy_j += p_trans * dt = e_trans` exactly once per state transition.
- **Tick `t == 0`:** Both `run_experiments.py:851-853` and `verify_week3_baselines.py:119-121` set `prev_ap_states = ap_states.copy()` on tick `0`, so initial placement incurs `0.0 J` and `0` flips.

---

## 2. Per-Tier Wake Latency (`config.py` & `power_model.py`)

Defined in `config.py:174-180` (`LIFI_WAKEUP_DELAY_S`, seconds) and converted to ticks at `dt = 0.010 s`:

| Transition `(prev_tier, new_tier)` | Wake Latency $T_{\text{wake}}$ | Ticks `ceil(T_wake / dt)` |
| :--- | ---: | ---: |
| `(DOZE=0, REDUCED_CAP=2)` | `0.050 s` (`50 ms`) | `5` ticks |
| `(DOZE=0, FULL_ACTIVE=3)` | `0.050 s` (`50 ms`) | `5` ticks |
| `(LISTEN_CCA=1, REDUCED_CAP=2)` | `0.020 s` (`20 ms`) | `2` ticks |
| `(LISTEN_CCA=1, FULL_ACTIVE=3)` | `0.020 s` (`20 ms`) | `2` ticks |
| `(REDUCED_CAP=2, FULL_ACTIVE=3)` | `0.010 s` (`10 ms`) | `1` tick |
| Step-downs & `(DOZE=0, LISTEN_CCA=1)` | `0.000 s` (`0 ms`) | `0` ticks |

- **Where enforced:** Shared environment class `HandoverDelayTracker` (`power_model.py:165-227`):
  1. `apply_ap_transitions(prev_ap_states, ap_states)` (`power_model.py:165-174`) sets `ap_wakeup_remaining_s[ap_idx] = max(ap_wakeup_remaining_s[ap_idx], delay)` at each control tick `t > 0`.
  2. `get_interrupted_mask(ue_associations)` (`power_model.py:211-220`) marks any UE `u` with `assoc[u] >= 0` as interrupted whenever `ap_wakeup_remaining_s[assoc[u]] > 1e-12`.
  3. `advance_timers()` (`power_model.py:222-227`) decrements `ap_wakeup_remaining_s` by `dt = 0.010 s` at the end of every physics tick.

---

## 3. Delivered Rate During Wake Latency

In `run_experiments.py:880-881` (and identically in `verify_week3_baselines.py:151-152`):
```python
interrupted = ho.get_interrupted_mask(assoc)
delivered_rates_mbps = np.where(interrupted, 0.0, nominal_rates_mbps)
```
- Any UE associated with a waking AP receives **`delivered_rates_mbps = 0.0 Mbps` (zero delivered bits)** — NOT Wi-Fi fallback — for the full `ceil(T_wake / dt)` ticks (`5` ticks for `DOZE -> FULL_ACTIVE`, `2` ticks for `LISTEN_CCA -> FULL_ACTIVE`, `1` tick for `REDUCED_CAP -> FULL_ACTIVE`), and resumes positive delivered throughput starting on tick `t + ceil(T_wake / dt)`.
- **Minor co-channel interference note:** `serving_mask = (ap_states >= SleepTier.REDUCED_CAP).astype(float)` (`run_experiments.py:861`) treats a waking AP as active in the FR=4 SINR denominator during its `10–50 ms` wake window, while zeroing its own served UEs' delivered rates via `interrupted`.

---

## 4. Uniform Application Across All Controllers

- **Every controller** in the 10-controller roster (`Always-On`, `Always-On (+Prop. Assoc)`, `Random-Sleep`, `Blockage-Blind (half-cap)`, `Blockage-Blind (full-cap)`, `Blockage-Blind (full-cap, +Prop. Assoc)`, `Greedy-EE`, `Greedy-EE (+Prop. Assoc + Guards)`, `Proposed-Hyst`, `Proposed-QL`) executes inside the identical shared environment loop `run_week6_episode()` (`run_experiments.py:740-920`) using the same `PowerModel` and `HandoverDelayTracker` instances.
- No controller can suppress, shorten, or bypass `ap_wakeup_remaining_s` or `trans_energy_mat`.

---

## 5. Handover Delay Enforcement & Stacking Semantics with Wake Latency

- **Handover delays (`config.py:194-196`, `power_model.py:176-209`):**
  - Horizontal LiFi–LiFi handover (`HHO_DELAY_S`): `0.200 s` (`20` ticks).
  - Vertical LiFi↔Wi-Fi handover (`VHO_DELAY_MEAN_S`, `VHO_STOCHASTIC = False`): `0.500 s` (`50` ticks).
- **Stacking model — Parallel `max(T_ho, T_wake)`:**
  - `HandoverDelayTracker.get_interrupted_mask()` (`power_model.py:216-220`) evaluates:
    ```python
    interrupted = self.ue_ho_remaining_s > 1e-12
    interrupted[lifi_mask] |= self.ap_wakeup_remaining_s[lifi_aps] > 1e-12
    ```
    and `advance_timers()` decrements both timers simultaneously on every 10 ms tick.
  - **Consequence:** When a UE hands over onto a sleeping AP that simultaneously transitions `DOZE -> FULL_ACTIVE`, the `50 ms` AP wake-up runs **in parallel** with the UE's `200 ms` HHO (or `500 ms` VHO) handshake, yielding a total blackout of **`max(200, 50) = 200 ms`** (or **`max(500, 50) = 500 ms`**) rather than serial `200 + 50 = 250 ms` (or `550 ms`).
  - Physically, this corresponds to an SDN-coordinated HLWNet where the central controller dispatches the AP wake-up command and the UE handover command concurrently on the same control tick (AP hardware powers up in `50 ms`, completing `150 ms` before the HHO protocol finishes).
  - **Empirical confirmation from `outputs/week6_dev/summary/` (15 dev seeds `200–214`):**

| Dataset / Point | Controller | Outage % | HHO % | VHO % | Isolated Wake % | `P_trans` (W) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `lighting / daylight` | `Blockage-Blind (half-cap)` | `44.7471` | `12.8222` | `28.7733` | `0.1820` | `0.6302` |
| `lighting / daylight` | `Blockage-Blind (full-cap)` | `42.3440` | `14.2178` | `24.8333` | `0.0000` | `0.7257` |
| `lighting / daylight` | `Blockage-Blind (full-cap, +Prop. Assoc)` | `32.8978` | `12.9511` | `6.4978` | `0.0000` | `0.4923` |
| `lighting / daylight` | `Greedy-EE` | `43.8800` | `15.5867` | `25.1156` | `0.0271` | `0.8203` |
| `lighting / daylight` | `Greedy-EE (+Prop. Assoc + Guards)` | `33.8284` | `12.2444` | `7.3822` | `0.0520` | `0.2641` |
| `lighting / daylight` | `Proposed-Hyst` | `34.2307` | `12.1778` | `7.3378` | `0.0000` | `0.2287` |
| `lighting / daylight` | `Proposed-QL` | `33.6982` | `12.2222` | `7.2333` | `0.0002` | `0.2233` |
| `density / day_30ue` | `Blockage-Blind (half-cap)` | `43.0939` | `18.0770` | `21.0748` | `0.1339` | `0.7304` |
| `density / day_30ue` | `Blockage-Blind (full-cap, +Prop. Assoc)` | `38.5818` | `15.9807` | `6.5526` | `0.0000` | `0.3998` |
| `density / day_30ue` | `Greedy-EE (+Prop. Assoc + Guards)` | `38.4442` | `15.3719` | `6.6333` | `0.0293` | `0.1660` |
| `density / day_30ue` | `Proposed-Hyst` | `38.8591` | `15.8578` | `6.6652` | `0.0001` | `0.1148` |
| `density / day_30ue` | `Proposed-QL` | `39.1877` | `16.0637` | `6.7674` | `0.0003` | `0.1015` |

  - Because `Blockage-Blind (full-cap, +Prop. Assoc)` never uses `REDUCED_CAP` and every `DOZE -> FULL_ACTIVE` wake is accompanied by a UE handover onto the newly woken AP, its `50 ms` wake delay is fully overlapped by `200 ms` HHO / `500 ms` VHO (`Isolated Wake % = 0.0000%`), whereas controllers using `REDUCED_CAP -> FULL_ACTIVE` (`10 ms` upgrade with an already-attached UE, no handover) or random wake-ups exhibit non-zero isolated wake outage (`0.029%–0.182%`).
  - **Open modeling note for Gate 1:** If a serial stacking model (`T_ho + T_wake`, where the UE cannot begin HHO/VHO until the target AP finishes waking `50 ms` later) were desired instead of the locked Week 5 parallel `max(T_ho, T_wake)` model, that would require modifying locked `power_model.py` (Branch 1b). Under the locked Week 5 specification, Branch **1a** holds and passes `tests/test_wake_latency.py` with zero code changes to `power_model.py`.
