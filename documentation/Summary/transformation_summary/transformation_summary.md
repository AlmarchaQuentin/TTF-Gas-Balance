# TTF Gas Balance – Transformation Summary

*2026-11-03 · Step 2 of the pipeline (transformation) · past data only*

## Status

- The transformation notebook runs without errors and writes one daily balance table.
- **Period:** 2016-01-01 → 2026-11-02, 3,959 days.
- **Quality:** no gaps and no negative values in any flow column.
- **Exception:** Linepack_Change and Shrinkage are not published, so both are inside UIG.

## Output

| Notebook | CSV | Input |
|---|---|---|
| `pipeline/transformation/transformation.ipynb` | `pipeline/transformation/ttf_gas_balance_daily.csv` | the 4 extraction CSVs (`pipeline/extraction/<part>/ttf_<part>_daily.csv`) |

## Columns

| Group | Columns |
|---|---|
| Supply | Prod_Offshore, Prod_Onshore, LNG_Sendout, Import_NO, Import_DE, Import_BE, Import_UK |
| Demand | LDZ_Demand, Industrial, GasToPower, Export_DE, Export_BE, Export_UK |
| Storage | Storage_Inj, Storage_With, Storage_Fullness_Pct |
| System balancing | Shrinkage *(empty)*, Linepack_Change *(= 0)*, UIG |
| Flags | *GasToPower_source*, *Industrial_source*, *Storage_source*, *Cleaning_Flag* |

*Italic* = extra column (not in the doc), added for traceability.

**Balance:** supply + withdrawals = demand + injections + shrinkage + linepack change + UIG

## Steps

| # | Step | What is done |
|---|---|---|
| 1 | Load & merge | The 4 extraction CSVs are joined on the date. |
| 2 | Balance columns | **Industrial:** metered from 2022-07-01, before = `Industrial_incl_Power − GasToPower`. **Storage:** Dutch storages metered by GTS + German storages on the GTS grid. |
| 3 | Period | From 2016-01-01 to the last day published by every source. |
| 4 | Missing days | Linear interpolation, flagged. |
| 5 | Outliers | Removed and interpolated **before** UIG, flagged. |
| 6 | UIG | Closing term of the balance (Linepack_Change = 0, Shrinkage empty). |

## Conventions

- **Unit:** GWh/d, one row per gas day (06:00 → 06:00 CET).
- **GasToPower:** ENTSO-G metered from 2022-07-01. Before that: ENTSO-E generation / monthly efficiency factor (done in the demand extraction, see `documentation/gas_to_power_efficiency.md`).
- **Storage_Inj / Storage_With:**
  - Dutch storages (Norg, Grijpskerk, Alkmaar, Bergermeer, Zuidwending): GTS-metered. AGSI only fills days without GTS data (2020).
  - Plus the German storages connected to the GTS grid (Epe, Etzel, Jemgum, Nüttermoor, Kalle), also GTS-metered.
- **Storage_Fullness_Pct:** AGSI, Dutch storages only.
- **Outlier rule:** a value is cleaned only if
  1. it is negative (impossible), or
  2. the balance spikes that day (more than 6 robust std and 150 GWh/d from its 31-day median) **and** one column explains at least half of the spike.

  Real events (outages, cold spells) are compensated by other flows and stay untouched.

## Source of each value

| Column | Value | Days |
|---|---|---|
| GasToPower_source | metered / estimated | 1,586 / 2,373 |
| Industrial_source | metered / derived | 1,586 / 2,373 |
| Storage_source | GTS / AGSI | 3,592 / 367 (2020 + 2019-12-31) |
| Cleaning_Flag | days changed | 11 (6 missing + 5 outliers) |

## Differences from the doc

Full details: `documentation/AI_Issue_Encontered/transformation_issues.txt`.

| Topic | Doc | What was done | Why |
|---|---|---|---|
| Dutch storage flows | GIE AGSI | GTS-metered, AGSI only in 2020 | AGSI and GTS differ by ±250 GWh/d day to day before 2022. With AGSI, UIG was too noisy to spot errors. |
| German storages on the GTS grid | not mentioned | Added to Storage_Inj / Storage_With | They inject into and withdraw from the TTF grid directly. |
| Linepack & shrinkage | ENTSO-G / GTS | Not available → inside UIG | No published history. |
| UIG smoothing | mentioned | Not applied; outliers cleaned instead | The full residual stays in UIG (user choice). |

## Data cleaning

**Missing days (interpolated):**

| Day | Columns |
|---|---|
| 2019-12-31 | all GTS columns (archive gap) |
| 2019-11-26 / 27 / 28, 2019-12-01, 2026-11-01 | Import_UK, Export_UK (BBL) |

**Outliers (interpolated), each checked:**

| Day | Column | Raw value | Reason |
|---|---|---|---|
| 2016-04-13 | Industrial | −115 | negative (GTS error, total = 79 vs ~500) |
| 2020-01-15 | Industrial | −73 | negative (GTS error, total = 268 vs ~680) |
| 2022-01-01 | Import_BE, Export_BE | 4,781 / 768 | Zelzate and Zandvliet glitch |
| 2022-01-02 | Import_BE | 1,521 | Zelzate glitch |
| 2023-04-27 | LNG_Sendout | 501 | ALSI error (GTS metered 670) |

## Quality checks

**UIG with and without the German storages (daily std, GWh/d):**

| | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Without | 192 | 220 | 227 | 141 | 127 | 246 | 207 | 165 | 114 | 171 | 130 |
| With | 27 | 25 | 31 | 33 | 160 | 26 | 35 | 24 | 22 | 30 | 25 |

**UIG as % of supply:**

| | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Mean | 0.01 | 0.11 | 0.15 | −0.06 | **2.65** | 0.10 | 0.08 | 0.11 | 0.03 | −0.28 | 0.16 |
| Std | 1.05 | 0.95 | 1.18 | 1.60 | **5.57** | 1.24 | 1.69 | 1.30 | 1.29 | 1.63 | 1.38 |

- **All years:** UIG = 9 GWh/d on average, mean |UIG| = 28.5 GWh/d.
- **Excluding 2020:** about 0.1 % of supply, ±1.3 % day to day.

## Known limits

- **2020 is the weakest year:** there is no GTS storage data, so AGSI is used and does not match the GTS meters day by day.
- **2022-01-01 / 02:** UIG is still −279 / −322 after cleaning. Several Belgian points were wrong on those days and the true values are unknown.
- **8 spike days have no single column to blame** and stay in UIG: 2016-04-05, 2016-12-17, 2017-12-12, 2018-02-10, 2022-01-01, 2022-01-02, 2024-04-26, 2026-06-29.
- **What UIG contains:** linepack change, shrinkage (compressor fuel), and small source differences (ALSI vs GTS LNG, NLOG production split).
- **Pre-2022-07 values are estimates:** GasToPower and Industrial come from the calibrated efficiency (±5–10 % per month).

## Next step

**Storage:** write `ttf_gas_balance_daily.csv` (and the extraction tables) to SQL database tables, as in the pipeline doc (e.g. `ttf_supply_daily`).
