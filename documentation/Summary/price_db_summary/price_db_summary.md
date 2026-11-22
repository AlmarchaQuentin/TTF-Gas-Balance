# TTF Prices – Database Summary

*2026-11-14 · Bloomberg TTF prices (EUR/MWh, daily close) in one SQL database + one Python module to read it*

> **Update 2026-11-14 (user's request):** `Gas Prices/` now keeps only `db/ttf_curve_daily.csv`, `db/ttf_curve_da_m_q_y_2014.csv` and the analysis notebook `synthetic_replication_analysis.ipynb`.
> - The database, `ttf_prices.py`, the build scripts and the raw + clean Bloomberg data were sent to the **Windows Recycle Bin**.
> - To query or rebuild again, restore them from there.
> - Everything below describes the database as it was built.

## Status

- **One database for every TTF price:** `Gas Prices/db/ttf_prices.db` (SQLite, 122 MB).
- **One clean table for daily use:** `ttf_curve_daily`, with trade dates as rows and 43 columns ordered DA → Y2 (see below).
- **Period:** 2005-06-29 → 2026-11-12. 553,931 prices across 463 instruments, plus the 61 rolling generics.
- **Match with the clean layer:** every price, flag and delivery date in the database is identical to `data/data/clean/*.csv`. The views give the same values as the wide CSVs (`wide_futures_generic`, `wide_otc_best`, `wide_otc_oecm`).
- **Re-runs are safe:** two builds in a row give the same rows and the same file size.
- **Cross-checks:** a futures strip built in the DB matches the OTC assessment for the same period. Win-27 = 62.441 vs OTC WIN01 = 62.440. Cal-27 = 73.424 vs OTC CAL01 = 73.426.

## Files

| File | Role |
|---|---|
| `Gas Prices/db/ttf_prices.db` | The database (one SQLite file) |
| `Gas Prices/db/ttf_prices.py` | **Import this every time you need prices** |
| `Gas Prices/db/build_price_db.py` | Rebuilds the DB from the clean layer, then the curve table, then checks both |
| `Gas Prices/db/build_curve_table.py` | Builds `ttf_curve_daily` (also runs on its own) |
| `Gas Prices/db/ttf_curve_daily.csv` | The same clean table as CSV (Excel) |
| `Gas Prices/db/ttf_curve_da_m_q_y_2014.csv` | Extract: DA, M1–M24, Q1–Q8, Y1, Y2 from 2014-01-01 (Excel) |
| Input: `Gas Prices/data/data/clean/` | Clean Bloomberg layer (built on the Bloomberg PC, 2026-11-13) |

## What is inside

| Family | Instruments | History | Source |
|---|---|---|---|
| Dated monthly futures | 389 contracts, Aug-05 → Dec-37 (`TTF_FUT_2027_01`…) | 2005 → | ICE Endex |
| Rolling futures M1…M61 | 61 generics (`TTF_FUT_M01`…), mapped to a contract each day | M1–M3 2005, M7+ 2013 | ICE Endex |
| OTC broker composites | DA, WKND, BOW, WKAH, BOM, M1–M9, Q1–Q9, WIN1–6, SUM1–6, CAL1–4 | OECM 2007, BCFV 2009–2016 | OECM + BCFV |

## Database objects

| Object | Type | Content | Rows |
|---|---|---|---|
| `dim_instrument` | table | One row per instrument: ticker, type, source, tenor, delivery dates, contract size, quality % | 524 |
| `fact_price` | table | trade_date, instrument_id, px_last, **is_valid**, quality_flags, delivery_start / end | 553,931 |
| `map_generic_contract` | table | For each day and generic M*n*: the contract it points to, roll-day flag | 213,508 |
| `quality_report` | table | Per instrument: counts of each quality flag | 463 |
| `ttf_curve_daily` | table | **The clean table:** trade_date + DA, WKND, BOW, WKAH, BOM, M1–M24, Q1–Q8, WIN1, SUM1, WIN2, SUM2, Y1, Y2 | 5,479 |
| `v_ttf_curve_da_m_q_y_2014` | view | Extract of `ttf_curve_daily`: trade_date, DA, M1–M24, Q1–Q8, Y1, Y2, from 2014-01-01 | 3,321 |
| `ttf_curve_daily_source` | table | Per cell: tenor, delivery_start / end, source (FUT, FUT_STRIP, OTC_BCFV, OTC_OECM) | 170,980 |
| `etl_load_log` | table | One row per table per build | +4 per run |
| `v_price_valid` | view | Valid prices with instrument labels | 551,741 |
| `v_futures_generic` | view | M01…M61 = the valid price of the mapped contract | 213,448 |
| `v_otc_best` | view | One OTC price per tenor and day: BCFV if valid, else OECM (`source` column says which) | 157,958 |
| `v_futures_curve_latest` | view | Futures curve on the last trade date | 133 |

**Keys:**
- `fact_price`: primary key (trade_date, instrument_id), plus an index on (instrument_id, trade_date).
- `map_generic_contract`: primary key (trade_date, generic_id).
- Foreign keys on instrument_id.

**Quality flags:** `stale`, `spike`, `peer_deviation`, `outside_contract_life`, `non_positive`.
- 2,190 prices are flagged (0.4 %). They stay in `fact_price`, with `is_valid = 0`.
- Every view and every helper function returns valid prices only, unless you pass `valid_only=False`.

## The clean curve table `ttf_curve_daily`

One row per ICE Endex trading day (2005-06-29 → 2026-11-12) and 43 columns, from the shortest tenor to the farthest:

| Block | Columns | Meaning on 2026-11-12 |
|---|---|---|
| Spot | DA, WKND, BOW, WKAH, BOM | day-ahead, weekend, balance of week, week-ahead, balance of month |
| Months | M1 … M24 | M1 = Dec-26 … M24 = Nov-28 |
| Quarters | Q1 … Q8 | Q1 = Q1-27 … Q8 = Q4-28 |
| Seasons | WIN1, SUM1, WIN2, SUM2 | Win-27 (Oct-27–Mar-28), Sum-27, Win-28, Sum-28 |
| Years | Y1, Y2 | Cal-27, Cal-28 |

**Convention:**
- Tenor 1 is the next period that hasn't started yet. WIN1 is the next winter not yet in delivery, the same rule the OTC brokers use.
- The tenor list is fixed in `TENORS` in `build_curve_table.py`.

**How each cell is filled (valid prices only):**
1. **ICE Endex futures.** Months use the contract's settlement price. Quarters, seasons and years use the MWh-weighted average of their months, and only when every month has a price that day.
2. **OTC broker price for the same delivery period** (BCFV, else OECM). This fills:
   - the last days of a month, after the front future has expired;
   - the years before far contracts were listed;
   - the rare days with a flagged settlement.
3. **Spot tenors** exist only as OTC prices.

**Checks:**
- Futures and OTC agree on the same delivery and the same day: median difference 0.00 €/MWh, 99th percentile under 1.1 €/MWh.
- WIN/SUM land on the same delivery periods as the OTC WIN/SUM series on 100 % of 17,927 days.
- Daily moves on source-switch days are no bigger than on normal days.

**Coverage:**
- M1–M5 and Q1: since 2005.
- Spot, Q2–Q8, seasons and years: since 2007.
- M7–M9: since 2011.
- M10–M24: since Oct-2013. Before that, no futures were listed that far out and OTC stops at M9.

```python
tp.curve_table()                                          # whole table
tp.curve_table(["DA", "M1", "Q1", "WIN1", "SUM1", "Y1"], start="2021-01-01")
tp.curve_table_source("2026-11-12")                       # what each column delivers that day + source
```

**Extract `v_ttf_curve_da_m_q_y_2014`** (and the CSV of the same name):
- Content: DA, M1–M24, Q1–Q8, Y1, Y2, 3,321 days from 2014-01-02.
- It is a view, so it always follows the main table. The CSV is rewritten at each build.
- Only 23 of 116,235 cells are empty:
  - DA on 20 days: 8 UK bank holidays with no broker print, and 12 days where DA is flagged (see issue 19);
  - M10–M12 on 2014-03-03: flagged futures, and OTC stops at M9.

```python
tp.query("SELECT * FROM v_ttf_curve_da_m_q_y_2014", parse_dates=["trade_date"]).set_index("trade_date")
```

## Using it (Python)

```python
import sys
sys.path.append(r"C:\Users\quent\Documents\Finance\Gas\Gas Prices\db")
import ttf_prices as tp

tp.generic([1, 2, 3], start="2022-01-01")   # front months M1..M3 (columns M01, M02, M03)
tp.contract("2027-01")                      # Jan-27 futures
tp.otc(["DA", "M1", "CAL1"])                # OTC, best source
tp.otc("DA", source="OECM")                 # one source only
tp.curve(["2021-08-02", "2022-08-26"])      # futures curves (rows = delivery month)
tp.strip("2027-10", "2028-03")              # Win-27 from monthly futures, weighted by MWh
tp.prices(["TTF_OTC_OECM_DA", "TTF_FUT_2027_01"])   # any instrument by id or Bloomberg ticker
tp.instruments("otc")                       # catalogue
tp.status()                                 # last load, date range
```

**Output format:**
- Each function returns a DataFrame indexed by trade date, with one column per series.
- `wide=False` gives the long table instead, with flags, delivery period, the contract used (generics) and the source used (OTC).

**Plain SQL** (DB Browser for SQLite, DBeaver, VS Code):

```sql
-- monthly average of the front-month future
SELECT substr(trade_date, 1, 7) AS month, AVG(px_last) AS m1
FROM v_futures_generic WHERE generic_id = 'TTF_FUT_M01'
GROUP BY month ORDER BY month;
```

## Refreshing the data

1. On the Bloomberg PC: run the download notebook and the clean build. This produces new `data/data/clean/`.
2. Copy `data/data/` to this PC.
3. Run `python "Gas Prices/db/build_price_db.py"`. It:
   - refuses to load if a clean-layer check failed;
   - replaces all tables in one transaction;
   - re-creates the views;
   - runs VACUUM;
   - checks that the DB equals the CSVs.

**Moving to a server:** change `DATABASE_URL` in the build script and `TTF_PRICES_DB_URL` for the module. The views use standard SQL, including a window function, so they work on Azure SQL and PostgreSQL.

## Known limits

- The script that builds the clean layer is not on this PC. The DB can only be refreshed from a new clean folder.
- The last day is **2026-11-12**. The raw files also have 2026-11-13, which the clean build drops as an incomplete day.
- Spot OTC tenors (DA, WKND, BOW, WKAH, BOM) have no delivery dates. They roll with the trade date.
- OTC curve tenors roll too: M01 is always next month, and WIN01 is the next winter not yet started. For a **fixed** period, use `contract()` or `strip()`.
- The older files in `Gas Prices/` (`ttf_data.csv`, `ttf_data_spliced.csv`) are superseded. The spliced file used a different source priority and kept flagged prints (see the issues file).

Issues and choices: `documentation/AI_Issue_Encontered/price_db_issues.txt`.
