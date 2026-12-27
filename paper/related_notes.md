# Stage 4 Literature Verification Log (`paper/refs.bib`)

- **Total verified entries in `paper/refs.bib`:** `24` (within required `[18, 25]` range; `0` duplicate keys).
- **Verification methods:** Primary metadata retrieved and cross-checked via OpenAlex API (`https://api.openalex.org/works`), arXiv Atom API (`https://export.arxiv.org/api/query`), and authoritative publisher / institutional records (`era.ed.ac.uk`, IEEE, Optica, MDPI, Elsevier, SAGE).

---

## 1. Required References (11/11 Verified & Retained)

| BibTeX Key | Citation Summary | Verification Source / Identifier | Model Correspondence Note |
| :--- | :--- | :--- | :--- |
| `soltani2019tcom` | Soltani et al., *IEEE TCOM*, 67(3):2157–2172, Mar. 2019 | OpenAlex DOI `10.1109/TCOMM.2018.2882213` | AR(1) random device orientation parameters (`sit_mean_deg=41.39`, `walk_mean_deg=29.67`, coherence times). |
| `soltani2019thesis` | M. D. Soltani, Ph.D. Thesis, Univ. of Edinburgh, Jul. 2019 | Edinburgh ERA `https://era.ed.ac.uk/handle/1842/35965` | Human prism geometry, self-blockage offset, NLoS wall reflectivities, orientation mobility framework. |
| `khreishah2018tgcn` | Khreishah et al., *IEEE TGCN*, 2(4):932–944, Dec. 2018 | OpenAlex DOI `10.1109/TGCN.2018.2849944` + arXiv `1806.05265v2` | Joint LED illumination and RF-VLC energy-efficient wireless access formulation. |
| `sanchezvital2025wifi8` | Sanchez-Vital et al., *arXiv:2411.17424v2*, May 2025 | arXiv API `2411.17424v2` | Multi-tier RF AP Power Save taxonomy (Doze/DPS/SDPS) inspiring our 4-tier optical AP-sleep structure. |
| `gong2023photonics` | Gong et al., *Photonics*, 10(1):31, Jan. 2023 | OpenAlex DOI `10.3390/photonics10010031` | Standard Lambertian LoS DC channel gain equation (`H_LoS` with Lambertian order `m`, receiver FOV, concentrator gain) matching `channel.py`; warehouse AGV geometric blockage context. |
| `palitharathna2024ris` | Palitharathna et al., *arXiv:2402.16873*, Jan. 2024 | arXiv API `2402.16873v1` | VLC lower-bound capacity $B \log_2(1 + \frac{e}{2\pi}\text{SINR})$ implemented in `channel.py` and blockage-degree threshold $\xi_i$. |
| `wu2019jocn` | Wu & Haas, *JOCN*, 11(12):588–597, Dec. 2019 | OpenAlex DOI `10.1364/JOCN.11.000588` | 16 LiFi + 1 Wi-Fi indoor mobility-aware load balancing architecture. |
| `wu2020tcom` | Wu & Haas, *IEEE TCOM*, 68(3):1675–1683, Mar. 2020 | OpenAlex DOI `10.1109/TCOMM.2019.2962434` | HLWNet load balancing tackling user mobility and light-path blockage. |
| `holm1979` | S. Holm, *Scand. J. Stat.*, 6(2):65–70, 1979 | Canonical statistical reference (verified vol. 6, no. 2, pp. 65–70) | Step-down Holm-Bonferroni FWER control over $M = 216$ primary tests. |
| `lakens2017tost` | D. Lakens, *Soc. Psychol. Pers. Sci.*, 8(4):355–362, May 2017 | OpenAlex DOI `10.1177/1948550617697177` | Paired Two One-Sided Tests (TOST) equivalence methodology ($\pm 3.0\%$ EE bounds). |
| `jain1984fairness` | Jain, Chiu & Hawe, *DEC-TR-301*, Sep. 1984 | arXiv API `cs/9809099v1` | Jain's Fairness Index (`jfi`) computed over per-user episode time-average rates. |

---

## 2. Search Batches 1–3 & Optional Candidates (13 Verified & Retained)

### Batch 1 — HLWNet / LiFi Energy Efficiency, AP Sleep & Dimming (5 entries)
- `nguyen2021idim`: Nguyen et al., *IEEE TGCN* 5(4):1880–1891, Dec. 2021 (`10.1109/TGCN.2021.3089758`).
- `kumar2021sleep`: Kumar, Gupta & Garg, *IEEE ISPCC 2021*, pp. 387–392 (`10.1109/ISPCC53510.2021.9609445`).
- `asad2022tgcn`: Asad & Qaisar, *IEEE TGCN* 6(2):897–906, Jun. 2022 (`10.1109/TGCN.2021.3115729`).
- `anwar2022tgcn`: Anwar, Ahmad & Srivastava, *IEEE TGCN* 6(2):930–950, Jun. 2022 (`10.1109/TGCN.2021.3116267`).
- `ihsan2026tgcn`: Ihsan et al., *IEEE TGCN* 10:1335–1351, 2026 (`10.1109/TGCN.2025.3624594`).

### Batch 2 — Handover, Dwell/Hysteresis, Blockage & Orientation in LiFi/Wi-Fi (4 entries)
- `wu2020twc`: Wu et al., *IEEE TWC* 19(12):8211–8219, Dec. 2020 (`10.1109/TWC.2020.3020160`).
- `wu2021comst`: Wu et al., *IEEE COMST* 23(2):1398–1420, 2021 (`10.1109/COMST.2021.3058296`).
- `chen2021tcom`: Chen et al., *IEEE TCOM* 69(2):1175–1188, Feb. 2021 (`10.1109/TCOMM.2020.3035405`).
- `ma2022access`: Ma, Parthiban & Karmakar, *IEEE Access* 10:18955–18965, 2022 (`10.1109/ACCESS.2022.3151858`).

### Batch 3 — RL / Q-Learning / Prediction-Assisted HLWNet Control (3 entries)
- `ahmad2020access`: Ahmad et al., *IEEE Access* 8:132273–132284, 2020 (`10.1109/ACCESS.2020.3007871`).
- `ahmad2022jsyst`: Ahmad et al., *IEEE Systems Journal* 16(2):3084–3095, Jun. 2022 (`10.1109/JSYST.2021.3088302`).
- `frometa2024jocn`: Frometa Fonseca et al., *JOCN* 16(2):159–170, Feb. 2024 (`10.1364/JOCN.495234`).

### Optional Reference Verified & Retained (1 entry)
- `ghaderi2023osn`: M. R. Ghaderi, *Optical Switching and Networking* 47:100699, Feb. 2023 (`10.1016/j.osn.2022.100699`; originally posted on Research Square in Jul. 2022).

---

## 3. Dropped & Excluded Candidates

| Candidate | Reason for Dropping / Exclusion |
| :--- | :--- |
| `Singh et al. (2024)` | Explicitly excluded per Stage 4 Rule 4 (no verifiable primary DOI/PDF). |
| `10.1109/COMST.2021.3059634` | Erroneous DOI returned by web search snippet; OpenAlex confirmed true DOI for Wu et al. COMST Survey is `10.1109/COMST.2021.3058296`. |
| `10.1109/TGCN.2021.3084318` | Erroneous DOI returned by web search snippet; OpenAlex confirmed true DOI for Nguyen et al. iDim is `10.1109/TGCN.2021.3089758`. |
| `10.1109/TWC.2021.3109670` | Failed OpenAlex DOI resolution (`404` / not indexed under that DOI); dropped rather than risking an unverified record. |
| `10.1109/TCOMM.2019.2959315` | Erroneous snippet DOI for Wu & Haas TCOM 2020; OpenAlex confirmed true DOI is `10.1109/TCOMM.2019.2962434`. |
| `Ozyurt et al. (GLOBECOM 2021)`, `Khan et al. (Sensors 2024)`, `Ashraf et al. (JSTARS 2025)` | Verified in OpenAlex (`10.1109/GLOBECOM46510.2021.9685646`, `10.3390/s24072021`, `10.1109/JSTARS.2025.3603873`), omitted solely to keep total count cleanly within `[18, 25]` at 24 references prioritizing core IEEE TCOM/TWC/TGCN/COMST/JOCN venues. |
