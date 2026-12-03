# TTF Gas Desk v2 — Frozen Medallion Data Contract

*Version 2.0 (Wave 1 Frozen Contract for Wave 2: `data-feeds`, `quant-models`, `portal-publisher`)*

All tabular datasets are persisted as **Zstd-compressed Apache Parquet** (`compression="zstd"`, `index=False`) across a 3-layer Medallion layout (`data/bronze/`, `data/silver/`, `data/gold/`), with an offline 90-day demonstration slice committed in `data/sample/` (`< 200 KB`).

Conventions:
- **Gas Day:** European gas day `06:00 -> 06:00 Europe/Amsterdam` (CET/CEST), labelled by gas-day start date (`datetime64[ns]`, tz-naive midnight). Spring DST gas day has 23h; fall DST gas day has 25h.
- **Physical Flow Units:** `GWh/d` (daily energy flows); storage inventory stocks in `TWh`; storage fullness in `%` (`0..105`).
- **Price Units:** `EUR/MWh` (ICE Endex / OTC daily closes).
- **Secrets & Storage:** `data/bronze/`, `data/silver/`, `data/gold/`, `*.duckdb`, `.env`, and `info.txt` are gitignored; ONLY `data/sample/` is tracked.

---

## 1. Bronze Layer (`data/bronze/`) — Raw Source Ingestion

| Parquet Path | Primary Key | Source | Description |
|---|---|---|---|
| `data/bronze/entsog_physical_flows.parquet` | `(gas_day, operator, point, direction)` | ENTSO-G API + Archive | Raw GTS & BBL daily physical flows (`gwh`) |
| `data/bronze/ttf_supply_raw.parquet` | `Date` | ENTSO-G + NLOG + GIE ALSI | Daily raw supply components |
| `data/bronze/ttf_demand_raw.parquet` | `Date` | ENTSO-G + ENTSO-E | Daily raw demand & G2P components |
| `data/bronze/ttf_storage_raw.parquet` | `Date` | GIE AGSI + ENTSO-G (NL & DE) | Daily raw NL/DE storage flows & NL AGSI stocks |
| `data/bronze/ttf_curve_raw.parquet` | `trade_date` | Bloomberg / ICE Endex / OTC | Raw TTF forward curve (`DA`, `M1..M24`, `Q1..Q8`, `WIN/SUM`, `Y1..Y2`) |

### Wave 2 Bronze Extensions (`data-feeds`)
Wave 2 extractors append the following Bronze tables (incremental `[max_date - 7d, yesterday]`):
- `data/bronze/eu_storage_agsi.parquet` — Key `(Date, country)` for `EU, NL, DE, FR, BE, IT, AT, UA` (`injection`, `withdrawal`, `full`, `gas_in_storage_twh`, `working_gas_volume_twh`).
- `data/bronze/lng_alsi_eu.parquet` — Key `(Date, country)` (`sendout_gwh`, `inventory_gwh`, `dtrs_gwh`).
- `data/bronze/weather_nwe_daily.parquet` — Key `(Date, hub)` + weighted NWE/NL aggregates (`temp_c`, `hdd_18`, `cdd_22`, `wind_mps`, `is_forecast`).
- `data/bronze/prices_external_daily.parquet` — Key `(trade_date)` (`ttf_front_eur_mwh`, `hh_usd_mmbtu`, `brent_usd_bbl`, `eurusd`, `jkm_proxy_eur_mwh`).
- `data/bronze/entsoe_generation_nl.parquet` — Key `(Date)` (`gas_gwh_e`, `wind_gwh_e`, `solar_gwh_e`, `coal_gwh_e`, `nuclear_gwh_e`, `load_gwh_e`).

---

## 2. Silver Layer (`data/silver/`) — Validated, Cleaned Canonical Tables

### 2.1 `data/silver/ttf_balance_daily.parquet`
- **Primary Key:** `Date` (strictly contiguous daily `datetime64[ns]`, zero duplicates, zero gaps, starting `2016-01-01`).
- **Dead Columns Excluded:** `Shrinkage` and `Linepack_Change` MUST NOT exist.

| Column | Dtype | Nullable | Units / Domain | Notes |
|---|---|---|---|---|
| `Date` | `datetime64[ns]` | No | Gas day (`YYYY-MM-DD`) | Strictly contiguous daily |
| `Prod_Offshore` | `float64` | No | GWh/d (`>= 0`) | ENTSO-G NL production × NLOG offshore share |
| `Prod_Onshore` | `float64` | No | GWh/d (`>= 0`) | ENTSO-G NL onshore + green gas |
| `LNG_Sendout` | `float64` | No | GWh/d (`>= 0`) | GIE ALSI Gate + EemsEnergy |
| `Import_NO` | `float64` | No | GWh/d (`>= 0`) | Emden (EPT1 + NPT) entry |
| `Import_DE` | `float64` | No | GWh/d (`>= 0`) | Physical DE border entry (excl. VIP & DE storages) |
| `Import_BE` | `float64` | No | GWh/d (`>= 0`) | Physical BE border entry |
| `Import_UK` | `float64` | No | GWh/d (`>= 0`) | Bacton (BBL) entry |
| `Supply_Total` | `float64` | No | GWh/d (`>= 0`) | Exact sum of the 7 supply columns |
| `LDZ_Demand` | `float64` | No | GWh/d (`>= 0`) | Local Distribution Companies exit |
| `Industrial` | `float64` | No | GWh/d (`>= 0`) | Metered from `2022-07-01`, derived before |
| `GasToPower` | `float64` | No | GWh/d (`>= 0`) | Metered from `2022-07-01`, monthly-calibrated ENTSO-E before |
| `Export_DE` | `float64` | No | GWh/d (`>= 0`) | Physical DE border exit (excl. VIP & DE storages) |
| `Export_BE` | `float64` | No | GWh/d (`>= 0`) | Physical BE border exit |
| `Export_UK` | `float64` | No | GWh/d (`>= 0`) | Bacton (BBL) exit |
| `Demand_Total` | `float64` | No | GWh/d (`>= 0`) | Exact sum of the 6 demand columns |
| `Storage_Inj_NL_GTS` | `float64` | No | GWh/d (`>= 0`) | Dutch 5 storages (GTS metered; AGSI fallback in 2020) |
| `Storage_With_NL_GTS` | `float64` | No | GWh/d (`>= 0`) | Dutch 5 storages (GTS metered; AGSI fallback in 2020) |
| `Storage_Inj_DE_Connected` | `float64` | No | GWh/d (`>= 0`) | 5 German GTS-connected storages (Epe/Etzel/Jemgum/Nüttermoor/Kalle) |
| `Storage_With_DE_Connected` | `float64` | No | GWh/d (`>= 0`) | 5 German GTS-connected storages |
| `Storage_Inj` | `float64` | No | GWh/d (`>= 0`) | `Storage_Inj_NL_GTS + Storage_Inj_DE_Connected` |
| `Storage_With` | `float64` | No | GWh/d (`>= 0`) | `Storage_With_NL_GTS + Storage_With_DE_Connected` |
| `Storage_Net` | `float64` | No | GWh/d (signed) | `Storage_With - Storage_Inj` (`+` = net withdrawal) |
| `Storage_Fullness_Pct` | `float64` | No | `%` (`0..105`) | Dutch AGSI storage fullness |
| `Storage_Gas_In_Storage_TWh` | `float64` | Yes | TWh (`>= 0`) | Dutch AGSI gas in storage (`gasInStorage / 1000`) |
| `Storage_Working_Gas_Volume_TWh` | `float64` | Yes | TWh (`> 0`) | Dutch AGSI working gas volume (`workingGasVolume / 1000`) |
| `UIG` | `float64` | No | GWh/d (signed) | `(Supply_Total + Storage_Net) - Demand_Total` |
| `GasToPower_source` | `string` | No | `{"metered", "estimated"}` | Provenance flag |
| `Industrial_source` | `string` | No | `{"metered", "derived"}` | Provenance flag |
| `Storage_source` | `string` | No | `{"GTS", "AGSI"}` | Provenance flag for NL storage flows |
| `Cleaning_Flag` | `string` | Yes | Semicolon-delimited log | `NULL` when untouched; audit string when cleaned |

**Hard Validation Invariants (enforced by `ttf_gas.validation.schemas`):**
1. Mass-balance identity: `|(Supply_Total + Storage_Net) - (Demand_Total + UIG)| <= 0.05` GWh/d on 100% of rows (exact `0.00` GWh/d by construction).
2. Additive identities: `Supply_Total`, `Demand_Total`, `Storage_Inj`, `Storage_With`, `Storage_Net` match their component sums within `0.05` GWh/d.
3. Non-negativity & finiteness: all 19 gross flow columns are finite and `>= 0`.
4. Storage reconciliation: NL-only cumulative net injection (`Storage_Inj_NL_GTS - Storage_With_NL_GTS`) reconciles 1:1 with NL AGSI `Δ Storage_Gas_In_Storage_TWh` (Summer 2026 gap `0.49 TWh`, eliminating the prior `6.86 TWh` DE-storage conflation).

---

### 2.2 `data/silver/ttf_cleaning_log.parquet`
- **Primary Key:** `(Date, Column_Name, Reason)`
- May legitimately have 0 rows when no cleaning events occurred (typed empty schema preserved).

| Column | Dtype | Nullable | Notes |
|---|---|---|---|
| `Date` | `datetime64[ns]` | No | Gas day cleaned |
| `Column_Name` | `string` | No | Flow column modified |
| `Reason` | `string` | No | One of `missing`, `missing (boundary)`, `outlier (negative)`, `outlier (balance spike)` |
| `Raw_Value` | `float64` | Conditional | **NEVER NULL** on `outlier (negative)` or `outlier (balance spike)`; `NaN` on `missing*` |
| `Clean_Value` | `float64` | No | Imputed/interpolated replacement value (GWh/d, `>= 0`) |

---

### 2.3 `data/silver/ttf_curve_clean.parquet`
- **Primary Key:** `trade_date` (unique, sorted ascending `datetime64[ns]`).

| Column | Dtype | Nullable | Notes |
|---|---|---|---|
| `trade_date` | `datetime64[ns]` | No | Trading date |
| `DA`, `WKND`, `BOW`, `WKAH`, `BOM` | `float64` | Yes | Spot OTC closes (`> 0` where present) |
| `M1` .. `M24` | `float64` | Yes | Rolling monthly futures (`Mk` delivers `trade_date_month + k`, `> 0`) |
| `Q1` .. `Q8` | `float64` | Yes | Rolling quarters (`Q1` repaired from MWh-weighted `M1..M3` when `is_bad_quarter_end=True`) |
| `WIN1`, `SUM1`, `WIN2`, `SUM2` | `float64` | Yes | Rolling seasonal contracts (repaired on bad quarter-end prints if distorted) |
| `Y1`, `Y2` | `float64` | Yes | Rolling calendar years (`> 0`) |
| `is_frozen_holiday` | `bool` | No | `True` when `M1..M24` identically repeat `t-1` (23 holiday rows in 2005–2026) |
| `is_bad_quarter_end` | `bool` | No | `True` when quarter-end `Q1` deviates `>4.5%` & `>1.5 EUR/MWh` from MWh-weighted `M1..M3` (`2026-03-31`, `2026-06-30`, `2026-09-30`) |
| `is_clean_trading_day` | `bool` | No | `~(is_frozen_holiday \| is_bad_quarter_end)` |

---

### 2.4 `data/silver/ttf_spreads_fixed.parquet`
- **Primary Key:** `trade_date` (unique, sorted ascending `datetime64[ns]`).
- All fixed-delivery seasonal strips are **MWh-weighted** using European CET/CEST calendar hours per month (`March = 743h`, `October = 745h`, other months `days * 24h`).

| Column | Dtype | Nullable | Notes |
|---|---|---|---|
| `trade_date` | `datetime64[ns]` | No | Trading date |
| `is_frozen_holiday` | `bool` | No | Carried from `ttf_curve_clean` |
| `is_bad_quarter_end` | `bool` | No | Carried from `ttf_curve_clean` |
| `M1_M2`, `Q1_Q2`, `Y1_Y2` | `float64` | Yes | Prompt rolling spreads (`EUR/MWh`) |
| `Win25`, `Sum26`, `Win26`, `Sum27`, `Win27`, `Sum28`, `Win28` | `float64` | Yes | Explicit fixed-delivery seasonal strips (`WinYY = Oct YY..Mar YY+1`, `SumYY = Apr YY..Sep YY`) |
| `Win26_Sum26`, `Win27_Sum27`, `Win28_Sum28` | `float64` | Yes | Fixed-delivery storage economics spread (`WinYY - SumYY`, zero roll jumps) |
| `Win_Sum_Fixed` | `float64` | Yes | Continuous active front fixed-delivery `Win-Sum` spread (rolls only on Apr 1 when front summer enters delivery; never suffers Oct-1 `WIN1-SUM1` jump) |
| `Win_Sum_Fixed_Label` | `string` | Yes | Active pair label, e.g. `"Win27-Sum27"` |
| `Win_Sum_Fixed_Daily_Chg` | `float64` | Yes | 1-day change computed strictly within identical `Win_Sum_Fixed_Label` (roll-free) |

---

## 3. Gold Layer (`data/gold/`) — DuckDB Warehouse & Serving Artifacts

### 3.1 DuckDB Analytical Warehouse: `data/gold/ttf_desk.duckdb`
Updated inside a **single atomic transaction** (`BEGIN TRANSACTION ... COMMIT`):

| Object | Kind | Description |
|---|---|---|
| `ttf_balance_daily` | Table | Materialized Silver `ttf_balance_daily` |
| `ttf_cleaning_log` | Table | Materialized Silver `ttf_cleaning_log` (0-row safe) |
| `ttf_curve_clean` | Table | Materialized Silver `ttf_curve_clean` |
| `ttf_spreads_fixed` | Table | Materialized Silver `ttf_spreads_fixed` |
| `etl_load_log` | Table | Append-only lineage log (`id, loaded_at_utc, table_name, row_count, first_date, last_date, source`) |
| `v_ttf_gas_balance_daily` | View | Ordered view over `ttf_balance_daily` |
| `v_ttf_curve_clean` | View | Ordered view over `ttf_curve_clean` |
| `v_ttf_spreads_fixed` | View | Ordered view over `ttf_spreads_fixed` |

### 3.2 Dashboard & Portal Serving JSON
- `balance.json` (emitted by `ttf_gas.visualize.export_balance.export_balance_json` and consumed by `src/ttf_gas/visualize/dashboard_template.html` via `fetch('./balance.json')`):
  - Top-level keys: `built`, `built_utc`, `pandera_verified`, `validation`, `row_count`, `dates`, `values` (all 23 balance/storage/UIG arrays incl. NL-GTS & DE-Connected breakdown), `estimated`, `cleaned`.

### 3.3 Wave 2 Gold Model Artifacts (`quant-models` -> `portal-publisher`)
Wave 2 quant models write their outputs to `data/gold/` as Zstd Parquet + JSON summaries:
- `data/gold/ldz_hdd_forecast.parquet` — 15-day weather-driven LDZ demand forecast & confidence intervals.
- `data/gold/storage_trajectory.parquet` — End-of-season (Mar 31 / Oct 31) NL & EU storage trajectory scenarios (`p10/p50/p90` + EU 90% mandate tracker).
- `data/gold/fair_value_curve.parquet` — Walk-forward TTF fair-value & mispricing z-scores (OOS validated).
- `data/gold/volatility_regimes.parquet` — GARCH(1,1) conditional vol, realized vol cones, and Markov regime probabilities.
- `data/gold/desk_brief_latest.json` — Daily quantitative desk summary consumed by `portal-publisher`.

---

## 4. Offline Sample Dataset (`data/sample/`)

Committed in git (`~169 KB` total, `< 200 KB` budget) covering the 90-day window `2026-08-05` -> `2026-11-02` (includes the `2026-09-30` bad quarter-end print, `2026-10-01` seasonal roll, and `2026-11-01` missing BBL flow):
- Raw inputs for `ttf-gas demo`: `sample_supply_raw.parquet`, `sample_demand_raw.parquet`, `sample_storage_raw.parquet`, `sample_curve_raw.parquet`
- Prebuilt Silver outputs for `ttf-gas validate --sample --no-freshness`: `ttf_balance_daily.parquet`, `ttf_cleaning_log.parquet`, `ttf_curve_clean.parquet`, `ttf_spreads_fixed.parquet`
