# TTF Gas Balance – Extraction Summary

*2026-11-03 · Step 1 of the pipeline (extraction) · past data only*

## Status

- All 4 notebooks run without errors, and each writes its CSV.
- Each source is extracted for the longest history it offers.
- **Exception:** linepack and shrinkage have no published history, so those columns are empty.

## Outputs

All files are in `pipeline/extraction/<part>/`.

| Part | Notebook | CSV | Coverage | Sources |
|---|---|---|---|---|
| Supply | `supply_extraction.ipynb` | `ttf_supply_daily.csv` | LNG from 2012-01-01, rest from 2015-12-31 | ENTSO-G, GIE ALSI, NLOG |
| Demand | `demand_extraction.ipynb` | `ttf_demand_daily.csv` | GasToPower from 2015-01-01, rest from 2015-12-31 | ENTSO-G, ENTSO-E |
| Storage | `storage_extraction.ipynb` | `ttf_storage_daily.csv` | AGSI from 2011-01-01, DE-connected storage from 2015-12-31 | GIE AGSI, ENTSO-G |
| System balancing | `system_balancing_extraction.ipynb` | `ttf_system_balancing_daily.csv` | from 2015-12-31 | ENTSO-G |

## Columns

| CSV | Columns |
|---|---|
| Supply | Prod_Offshore, Prod_Onshore, LNG_Sendout, Import_NO, Import_DE, Import_BE, Import_UK |
| Demand | LDZ_Demand, Industrial, GasToPower, *GasToPower_source*, Export_DE, Export_BE, Export_UK, *Industrial_incl_Power* |
| Storage | Storage_Inj, Storage_With, Storage_Fullness_Pct, *Storage_Gas_In_Storage*, *Storage_Working_Gas_Volume*, *Storage_Inj_DE_Connected*, *Storage_With_DE_Connected*, *Storage_Inj_NL_GTS*, *Storage_With_NL_GTS* |
| System balancing | Shrinkage *(empty)*, Linepack_Change *(empty)*, UIG *(empty)*, *Entry_Total*, *Exit_Total*, *Residual_Linepack_Shrinkage_UIG* |

*Italic* = extra column (not in the doc), added to help the transformation step.

## Conventions

- **Unit:** GWh/d, one row per gas day (06:00 → 06:00 CET).
- **Pipelines:** one column per border (NO, DE, BE, UK).
- **GasToPower:** ENTSO-G metered gas from 2022-07-01. Before that: ENTSO-E gas-fired generation / 12 monthly efficiency factors (0.486–0.535) calibrated on the metered period. Method in `documentation/gas_to_power_efficiency.md`.
- **LNG:** Netherlands total (Gate + EemsEnergy).
- **Shared code:** `pipeline/extraction/common.py`.
- **ENTSO-G raw data:** cached in `pipeline/extraction/raw/`. All notebooks share one download (~5 min).

## Differences from the doc

Full details: `documentation/AI_Issue_Encontered/extraction_issues.txt`.

| Topic | Problem | What was done |
|---|---|---|
| ENTSO-G history | The API only keeps 5 years. | 2016–2020 taken from the ENTSO-G archive files. No usable data before 2015-12-31. |
| Onshore / offshore production | ENTSO-G only has total Dutch production. | Split with NLOG monthly figures per field. NLOG is a new source, not in the doc. |
| Linepack & shrinkage | No published history. | Delivered total entries, total exits and their difference (= linepack change + shrinkage + UIG). The split is done in transformation. |
| Industrial before 2022-07-01 | GTS reports industry and power plants as one figure. | `Industrial` starts 2022-07-01. `Industrial_incl_Power` covers the full history. |
| GasToPower | ENTSO-E / 0.58 was 6–16 % below the metered gas to power plants (implied efficiency 0.509). | Metered from 2022-07-01, calibrated monthly estimate before. `GasToPower_source` = metered / estimated. |

## Quality checks

- **Network balance:** entries − exits = 0.1 % on average (±2 % day to day), so no flow is counted twice.
- **Source errors:** kept as they are, to be cleaned in transformation. Example: Zelzate import on 2022-01-01 = 4,463 GWh (normal ~330).
- **Missing days:** GTS 2019-12-31. BBL 2019-11-26/27/28, 2019-12-01 and 2019-12-31.
- **2020:** the balance residual is empty because the archive has no Dutch storage or Gate data. Storage and LNG columns are not affected (they come from AGSI and ALSI).

## Decisions for transformation (taken 2026-11-03)

1. **GasToPower:** metered when available, calibrated monthly estimate before (done in the demand extraction).
2. **Residual:** all in UIG (Linepack_Change = 0, Shrinkage empty).
3. **2022-07-01:** no break. The derived Industrial is continuous (June 246, July 235 GWh/d).
4. **Period:** from 2016-01-01.
5. **DE-connected storages:** added to Storage_Inj / Storage_With, using the flows measured at the GTS storage points.
6. **Dutch storage flows:** GTS-metered (`Storage_*_NL_GTS`) instead of AGSI. AGSI only fills 2020. Fullness stays from AGSI.
7. **Outliers:** cleaned before UIG (negative flows, or a balance spike explained by one column), interpolated and flagged.
