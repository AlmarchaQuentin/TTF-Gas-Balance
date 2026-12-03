# TTF Gas Balance

**A daily supply/demand balance of the Dutch gas market (TTF), built from public transparency data since 2016.**

![Python](https://img.shields.io/badge/Python-pandas%20·%20SQLAlchemy-3776AB?logo=python&logoColor=white)
![SQLite](https://img.shields.io/badge/Storage-SQLite-003B57?logo=sqlite&logoColor=white)
![Coverage](https://img.shields.io/badge/Data-2016%20→%202026-2E7D32)

![TTF gas balance dashboard, monthly view](documentation/dashboard.png)

---

## At a glance

- **3,959 gas days** (2016-01-01 → 2026-11-02), in GWh/d, one row per gas day (06:00 → 06:00 CET)
- **5 public sources** merged into one consistent balance: ENTSO-G, GIE AGSI, GIE ALSI, ENTSO-E and NLOG
- **Closes to ~0.1 % of supply** on average, outside 2020 (±1.3 % day to day)
- **Fully traceable:** every estimated, derived or cleaned value is flagged
- **Ends in a SQL database and an offline HTML dashboard**

## The balance

```
Supply + Storage withdrawals  =  Demand + Storage injections + UIG
```

| Supply | Demand | Storage | System balancing |
|---|---|---|---|
| Offshore & onshore production | LDZ (heating) | Injection | UIG (closing term) |
| LNG send-out | Industrial | Withdrawal | |
| Imports NO / DE / BE / UK | Gas-to-power | Fullness % | |
| | Exports DE / BE / UK | | |

Linepack change and shrinkage have no published history, so they are inside UIG.

## Pipeline

```mermaid
flowchart LR
    A["ENTSO-G · GIE AGSI / ALSI<br/>ENTSO-E · NLOG"] --> B["1 · Extraction<br/>4 notebooks"]
    B --> C["2 · Transformation<br/>merge · clean · UIG"]
    C --> D[("3 · Storage<br/>SQLite")]
    C --> E["4 · Dashboard<br/>offline HTML"]
```

| Step | What it does | Output |
|---|---|---|
| **Extraction** | Pulls supply, demand, storage and system flows from the APIs and archives, with retries and a shared cache | `pipeline/extraction/<part>/ttf_<part>_daily.csv` |
| **Transformation** | Merges the four parts, interpolates missing days, cleans outliers and computes UIG | `pipeline/transformation/ttf_gas_balance_daily.csv` |
| **Storage** | Loads the balance into SQL tables in one transaction, plus a cleaning log, a load log and a full-balance view | `pipeline/storage/ttf_gas_balance.db` |
| **Dashboard** | Heatmap table with day → year views, custom ranges, sorting and CSV export | `pipeline/visualize/gas_balance_dashboard.html` |

## Key modelling choices

- **Gas-to-power before July 2022.** Metered gas to power plants only exists from 2022-07-01. Before that, ENTSO-E gas-fired generation is converted with **12 monthly efficiency factors** (0.486–0.535) calibrated on the metered period. [Method →](documentation/Summary/gas_to_power_efficiency.md)
- **Onshore / offshore split.** ENTSO-G only reports total Dutch production, so it is split with NLOG monthly field data.
- **Storage.** Dutch storage flows are taken from the GTS meters rather than AGSI. The German storages connected to the GTS grid (Epe, Etzel, Jemgum, Nüttermoor, Kalle) are added too. This cut the daily noise in UIG from ~200 to ~30 GWh/d.
- **Outliers.** A value is cleaned only if it is negative, or if the balance spikes and a single column explains the spike. Real events (outages, cold spells) are left untouched.

## Quick start

**1. Install**

```bash
pip install pandas numpy requests entsoe-py sqlalchemy jupyter
```

**2. Add your API keys** in an `info.txt` file at the project root (it is git-ignored):

```
API_KEY = "your-GIE-key"
ENTSOE_API_KEY = "your-ENTSO-E-key"
```

**3. Run the pipeline in order**

1. The four notebooks in `pipeline/extraction/` (the first run downloads the ENTSO-G flows, ~5 min, and the others reuse the cache)
2. `pipeline/transformation/transformation.ipynb`
3. `pipeline/storage/storage.ipynb`
4. `python pipeline/visualize/build_dashboard.py --open`

**Or just explore the results:** download `pipeline/visualize/gas_balance_dashboard.html` and open it in a browser (works offline), or query the database:

```python
import pandas as pd
from sqlalchemy import create_engine

engine = create_engine("sqlite:///pipeline/storage/ttf_gas_balance.db")
balance = pd.read_sql("SELECT * FROM v_ttf_gas_balance_daily", engine, parse_dates=["Date"])
```

## Repository structure

```
TTF-Gas-Balance/
├── pipeline/
│   ├── extraction/       # supply, demand, storage, system balancing + shared helpers (common.py)
│   ├── transformation/   # merged, cleaned daily balance
│   ├── storage/          # SQLite database and loader notebook
│   └── visualize/        # dashboard builder and HTML page
├── Gas Prices/db/        # TTF forward curve (DA → Y2), daily close
└── documentation/        # step summaries, methodology and issue logs
```

## Known limits

- **2020 is the weakest year:** the ENTSO-G archive has no GTS storage data, so AGSI is used and UIG is noisier.
- **Pre-July 2022 gas-to-power and industrial demand are estimates** (about ±5–10 % per month).
- **Historical data only:** the daily run is not automated yet. Orchestration is the next step.

## Documentation

| Step | Summary |
|---|---|
| Extraction | [extraction_summary.md](documentation/Summary/extraction_summary/extraction_summary.md) |
| Transformation | [transformation_summary.md](documentation/Summary/transformation_summary/transformation_summary.md) |
| Storage | [storage_summary.md](documentation/storage_summary/storage_summary.md) |
| Dashboard | [visualization_summary.md](documentation/Summary/visualization_summary/visualization_summary.md) |
| Gas-to-power | [gas_to_power_efficiency.md](documentation/Summary/gas_to_power_efficiency.md) |

---

**Quentin Almarcha** · [LinkedIn](https://www.linkedin.com/in/quentinalmarcha/)
