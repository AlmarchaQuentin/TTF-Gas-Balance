# TTF Gas Balance – Storage (SQL) Summary

*2026-11-03 · Step 4 of the pipeline (storage) · past data only*

## Status

- The storage notebook runs without errors and writes the cleaned balance to a SQL database.
- **Period:** 2016-01-01 → 2026-11-02, 3,959 days per table.
- **Re-runs are safe:** two runs in a row give the same tables, with no duplicate rows.
- **Match with the source:** zero difference between the database and the transformation CSV, on every number and every flag.

## Files

| File | Role |
|---|---|
| `pipeline/storage/storage.ipynb` | Reads the transformation CSV and writes the tables and the view. |
| `pipeline/storage/ttf_gas_balance.db` | The database: one SQLite file. |
| Input: `pipeline/transformation/ttf_gas_balance_daily.csv` | The cleaned daily balance. |

## Database objects

| Object | Type | Content | Rows |
|---|---|---|---|
| `ttf_supply_daily` | table | Date, Prod_Offshore, Prod_Onshore, LNG_Sendout, Import_NO / DE / BE / UK | 3,959 |
| `ttf_demand_daily` | table | Date, LDZ_Demand, Industrial, GasToPower, Export_DE / BE / UK, GasToPower_source, Industrial_source | 3,959 |
| `ttf_storage_daily` | table | Date, Storage_Inj, Storage_With, Storage_Fullness_Pct, Storage_source | 3,959 |
| `ttf_system_balancing_daily` | table | Date, UIG | 3,959 |
| `ttf_cleaning_log` | table | Id, Date, Column_Name, Reason, Raw_Value: one row per value corrected in the transformation | 29 |
| `etl_load_log` | table | Id, Loaded_At_UTC, Table_Name, Rows, First_Date, Last_Date, Source: one row per table per run | +5 per run |
| `v_ttf_gas_balance_daily` | view | The 4 daily tables joined on Date, plus **Supply_Total**, **Demand_Total** and **Storage_Net** | 3,959 |

**Schema:**
- `Date` is the **primary key** of every daily table.
- Flows are FLOAT, in GWh/d (gas day 06:00 → 06:00 CET).
- The `*_source` flags are text (`metered` / `estimated` / `derived`, `GTS` / `AGSI`).

**Balance check (in the view):** Supply_Total + Storage_Net = Demand_Total + UIG. Largest gap 0.01 GWh/d, which is rounding.

## How a run works

1. Load `ttf_gas_balance_daily.csv`.
2. Create the tables if they do not exist yet (fixed schema, nothing is dropped).
3. Split `Cleaning_Flag` into `ttf_cleaning_log` rows.
4. In **one transaction**, for each table: delete all rows, insert the new rows, and add a row to `etl_load_log`. Either everything is updated or nothing is.
5. Re-create the view `v_ttf_gas_balance_daily`.
6. Checks: tables present, row counts, database = CSV, balance check, recent load log.

## Using the data

**From Python:**
```python
import pandas as pd
from sqlalchemy import create_engine
engine = create_engine("sqlite:///C:/Users/quent/Documents/Finance/Gas/pipeline/storage/ttf_gas_balance.db")
balance = pd.read_sql("SELECT * FROM v_ttf_gas_balance_daily", engine, parse_dates=["Date"])
```

**Example query** (yearly averages, GWh/d):
```sql
SELECT substr(Date, 1, 4) AS Year, AVG(Supply_Total), AVG(Demand_Total), AVG(Storage_Net), AVG(UIG)
FROM v_ttf_gas_balance_daily
GROUP BY substr(Date, 1, 4);
```

**Tools:** the `.db` file opens in any SQLite client (DB Browser for SQLite, DBeaver, VS Code SQLite extension).

## Moving to a server later

Only `DATABASE_URL` in the notebook changes. The tables are defined with SQLAlchemy and the view is standard SQL.

| Target | Example URL | Driver (installed) |
|---|---|---|
| SQLite (now) | `sqlite:///ttf_gas_balance.db` | built in |
| Azure SQL / SQL Server | `mssql+pyodbc://user:pwd@server.database.windows.net/db?driver=ODBC+Driver+18+for+SQL+Server` | pyodbc |
| PostgreSQL | `postgresql+psycopg2://user:pwd@host:5432/db` | psycopg2 |

Note: the example query uses `substr()`. On SQL Server, use `YEAR(Date)`.

## Differences from the doc

Full details: `documentation/AI_Issue_Encontered/storage_issues.txt`.

| Topic | Doc | What was done |
|---|---|---|
| Database | "SQL database tables", none named | SQLite file, ready to move to Azure SQL / PostgreSQL |
| Tables | e.g. `ttf_supply_daily` | Same naming: one table per part, plus a cleaning log, a load log and a full-balance view |
| Shrinkage / Linepack | in the column list | Not stored (not published). UIG contains them. |

## Known limits

- **Full refresh:** each run replaces all rows. That's fine at this size (about 4,000 rows per table). For a very long history, an "upsert" (insert or update by Date) would be faster.
- **Single file:** SQLite allows one writer at a time. Fine for one pipeline, but not for many users writing at once.
- **Generated data:** the database holds a copy of the transformation output. Re-run this notebook after each transformation run.

## Next step

**Orchestration:** automate the daily chain (extraction → transformation → storage → dashboard rebuild), e.g. Azure DevOps as in the doc, or the Windows Task Scheduler locally.
