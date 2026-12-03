# European Natural Gas (TTF) Fundamental Desk & Quantitative Analytics Platform

[![CI](https://github.com/AlmarchaQuentin/TTF-Gas-Balance/actions/workflows/ci.yml/badge.svg)](https://github.com/AlmarchaQuentin/TTF-Gas-Balance/actions/workflows/ci.yml)
[![Daily Pipeline](https://github.com/AlmarchaQuentin/TTF-Gas-Balance/actions/workflows/daily-pipeline.yml/badge.svg)](https://github.com/AlmarchaQuentin/TTF-Gas-Balance/actions/workflows/daily-pipeline.yml)
[![Pandera Mass-Balance Gate](https://img.shields.io/badge/Pandera_Gate-%E2%89%A4_0.05_GWh%2Fd-10b981?style=flat-square)](docs/schema_contract.md)
[![Stack Cost](https://img.shields.io/badge/Cloud_Cost-%240%2Fmo_Open--Source-0ea5e9?style=flat-square)](#-architecture)
[![Live Portal](https://img.shields.io/badge/Live_Portal-GitHub_Pages-38bdf8?style=flat-square)](https://almarchaquentin.github.io/TTF-Gas-Balance/)
[![Morning Brief PDF](https://img.shields.io/badge/Morning_Brief-1--Page_Typst_PDF-f59e0b?style=flat-square)](https://almarchaquentin.github.io/TTF-Gas-Balance/brief/morning_brief.pdf)

An end-to-end, institutional-grade **Dutch TTF physical natural gas balance, forward-curve analytics, and quantitative research desk** built on a 100% open-source `$0/mo` stack.

Every morning at **06:45 UTC**, GitHub Actions incrementally ingests European physical gas, storage, LNG, power, weather, outage, and curve feeds into a **Zstd Parquet + DuckDB Medallion warehouse**, enforces **Pandera mass-balance & unmapped-point validation gates**, runs **6 quantitative trading-desk models**, publishes open Parquet/DuckDB datasets to **GitHub Releases (`data-latest`)**, and deploys a zero-cold-start **Quarto + Typst** dark-mode portal to **GitHub Pages**.

- **Live Research Portal:** [almarchaquentin.github.io/TTF-Gas-Balance](https://almarchaquentin.github.io/TTF-Gas-Balance/)
- **Interactive Physical Balance Heatmap:** [/balance/](https://almarchaquentin.github.io/TTF-Gas-Balance/balance/)
- **6 Desk Models (Interactive Plotly Tabs):** [/models/](https://almarchaquentin.github.io/TTF-Gas-Balance/models/)
- **Daily TTF Morning Gas Brief (Web & 1-Page PDF):** [/brief/](https://almarchaquentin.github.io/TTF-Gas-Balance/brief/) · [morning_brief.pdf](https://almarchaquentin.github.io/TTF-Gas-Balance/brief/morning_brief.pdf)
- **Open Zstd Parquet & DuckDB Warehouse:** [GitHub Releases (`data-latest`)](https://github.com/AlmarchaQuentin/TTF-Gas-Balance/releases/tag/data-latest)

---

## Architecture

```mermaid
flowchart LR
    subgraph S["1 · Free European & Global Feeds"]
        A1["ENTSOG Physical & Nominations<br/>(GTS, BBL, NO Exits)"]
        A2["GIE AGSI+ & ALSI<br/>(EU/NL Storage & LNG)"]
        A3["ENTSO-E Power & Nuclear<br/>(B04 G2P, A44/A69/A75/A80)"]
        A4["Open-Meteo ERA5 + ECMWF<br/>(6 NWE Pop-Weighted Hubs)"]
        A5["ECB FX, EEX EUA, ACER DES,<br/>Gassco UMM, Curve / yfinance"]
    end

    subgraph E["2 · Incremental CLI & Medallion"]
        B1["ttf-gas extract --incremental<br/>(7d lookback · Tenacity retries)"]
        B2["ttf-gas transform<br/>(Gas-Day CET/CEST · MWh Spreads)"]
        B3["Bronze / Silver Zstd Parquet"]
    end

    subgraph V["3 · Hard Quality Gates"]
        C1["ttf-gas validate<br/>Pandera Mass-Balance ≤ 0.05 GWh/d<br/>Zero Unmapped ENTSOG Points"]
    end

    subgraph G["4 · Gold Warehouse & 6 Desk Models"]
        D1["Atomic DuckDB Warehouse<br/>+ GitHub Releases (data-latest)"]
        D2["ttf-gas model (<25s)<br/>Weather · Storage MC · Switching<br/>Storage Opt · Outages · Backtest"]
    end

    subgraph P["5 · Zero-Cold-Start Portal"]
        E1["ttf-gas build-site<br/>Quarto Multi-Page Portal +<br/>1-Page Typst Morning Brief PDF"]
        E2["GitHub Pages<br/>(Dark-Mode Desk UI)"]
    end

    S --> B1 --> B2 --> B3 --> C1 --> D1 --> D2 --> E1 --> E2
```

---

## Empirical Findings From the 2016–2026 Dataset

Built across **3,959+ contiguous gas days (`2016-01-01` → `2026-11+`)** and a **20-year TTF forward curve**, the platform documents Europe's structural gas transformation directly from physical TSO meters:

| Structural Indicator | Observed Shift (2016–2026) | Physical / Trading-Desk Interpretation |
|---|---|---|
| **Dutch Onshore Production** | **-93%** (`942 → 67 GWh/d`) | Groningen phase-out eliminated Europe's historical domestic swing producer |
| **Dutch LNG Sendout (Gate + EemsEnergy)** | **48×** (`13 → 633 GWh/d`) | Structural anchor of North-West European base supply; global LNG arb now sets the TTF floor/ceiling |
| **Dutch Industrial Gas Demand** | **-32%** | Permanent post-2022 demand destruction & fuel/efficiency restructuring |
| **NL End-of-Winter Storage (`2026-03-31`)** | **4.65% full** | Deep draw into the `<30%` physical deliverability ratchet zone |
| **NL Winter 26/27 Entry (`2026-10-31`)** | **65.83% full** | Substantial deficit versus the **EU 90% Nov-1 storage mandate** |
| **Fixed Seasonal Spread (`2026-11-12`)** | **`Sum-27` +7.2 EUR/MWh above `Win-27`** | Extreme summer-above-winter inversion driven by mandatory refill economics |

---

## Physical Data Traps Solved (The Trading-Desk Edge)

Public gas APIs contain severe accounting and calendar traps that silently corrupt naive balances and backtests. Every trap below is codified in config (`configs/entsog_points.yaml`) and enforced by Pandera gates:

| # | Physical / Curve Trap | Desk-Grade Engineering Solution | Quantified Impact |
|---|---|---|---|
| 1 | **ENTSOG VIP Double-Counting** | Exclude `VIP*`, `Zone *`, and `Julianadorp` virtual/zone aggregates before summing physical GTS border meters. | Prevents multi-hundred GWh/d systematic border inflation. |
| 2 | **5 German Storages on GTS Grid** | Classify `Storage_DE` (Epe, Etzel, Jemgum, Nüttermoor, Vlieghuis/Kalle) *before* `DE` border exits and include them in grid storage flows. | Collapses daily UIG std by **~85%** (`~180 → ~28 GWh/d`, excl. 2020). |
| 3 | **NL vs DE Storage Stock-Flow Conflation** | Explicitly split `Storage_*_NL_GTS` (5 NL facilities, `144.04 TWh` WGV) from `Storage_*_DE_Connected` while summing both into `Storage_Net`. | Eliminates **6.86 TWh/season** stock-flow mismatch vs NL AGSI+ (Summer 2026 gap `0.49 TWh`). |
| 4 | **Pre-2022 Bundled Power & Industrial Exits** | Calibrate 12 monthly CHP-aware Gas-to-Power efficiencies (**`0.486`** Apr to **`0.535`** Aug) on the `2022-07 → 2026-11` ENTSO-E B04 / ENTSOG Power overlap. | Recovers clean pre-2022 `GasToPower` and `Industrial` series with row-level provenance flags. |
| 5 | **UTC Daylight Saving Time Corruption** | Map all sub-daily ENTSO-E timestamps to `Europe/Amsterdam` wall-clock gas days (`06:00 → 06:00 CET/CEST`). | Exact **23h** spring and **25h** autumn gas days; zero boundary leakage. |
| 6 | **Oct-1 `WIN1-SUM1` Roll Jump & Bad Prints** | Construct **MWh-weighted** CET/CEST fixed-delivery seasonal strips (`Win26`, `Sum27`, `Win27`, `Win_Sum_Fixed`), flag 23 frozen holiday rows, and repair 3 distorted 2026 quarter-end `Q1` prints (`2026-03-31`, `06-30`, `09-30`). | Zero artificial seasonal roll jumps in spreads, VaR, or signal backtests. |

---

## Six Quantitative Desk Models

All 6 models run end-to-end in `<25s` via `ttf-gas model`, export Gold Zstd Parquet tables, dark-mode Plotly JSONs, and static PNGs for the 1-page Typst Morning Brief:

1. **Model 1 — Weather-Normalized Demand & 15-Day Shock (`weather_demand.py`):** Piecewise non-linear HDD regression (HC3 robust SEs) across Pre-2022, 2022–23 Crisis, and 2024+ regimes + profile-likelihood base temperature search + 15-day ECMWF/GFS shock (`TWh`) & `00z→12z` run delta.
2. **Model 2 — EoW / EoS Monte Carlo Storage Simulator (`storage_mc.py`):** 2,000-path 7-day block-bootstrap Monte Carlo on NL-GTS (`144.04 TWh` WGV) and EU-27 incorporating `<30%` deliverability ratchet curves and implied required LNG cargoes/month to hit the EU 90% Nov-1 mandate.
3. **Model 3 — Coal-to-Gas Fuel-Switching Corridor & G2P Residual Load (`fuel_switching.py`):** Four-rung CCGT vs hard-coal switching corridor (48%/42% soft floor to 58%/36% ceiling, $e_g=0.202$, $e_c=0.341\ \text{tCO}_2/\text{MWh}_{th}$) + ENTSO-E residual-load & dunkelflaute G2P regression.
4. **Model 4 — Fixed-Delivery Curve Analytics & Storage Option Pricer (`curve_storage_opt.py`):** Quantile regression (`q=0.10/0.50/0.90`) of roll-free `Win_Sum_Fixed` on storage deviation, SciPy LP intrinsic valuation, 3-factor PCA + GARCH(1,1) rolling-intrinsic extrinsic option value, Samuelson vol term structure, and 10 MW 95%/99% VaR.
5. **Model 5 — REMIT/Gassco Outage Elasticity & Global LNG Netback Arb (`outage_lng_arb.py`):** Norwegian unplanned outage event study (`ΔP_M1` per `100 GWh/d` shock) + USGC full/variable shut-in breakevens, ACER DES basis, and JKM-TTF cargo diversion arb.
6. **Model 6 — Regime-Split Walk-Forward Fundamental Signal Backtest (`signal_backtest.py`):** Strictly causal (`shift(1)`) composite fundamental signal evaluated with `0.20 EUR/MWh` slippage across Pre-Crisis (`2016–20`), Crisis (`2021–22`), and Post-Crisis (`2023–26`) regimes.

---

## 1-Command Offline Quickstart (< 3 Seconds, Zero API Keys)

A **169 KB** 90-day Zstd Parquet demonstration slice (`2026-08-05` → `2026-11-02`, including the `2026-09-30` bad quarter-end print, `2026-10-01` roll, and `2026-11-01` missing BBL flow) is bundled in `data/sample/`:

```bash
uv sync && uv run ttf-gas demo
```

To build and preview the complete 5-page dark-mode portal locally on the sample slice (works even without Quarto installed via the built-in Jinja2 standalone engine):

```bash
uv run ttf-gas build-site --sample
python -m http.server 8000 -d site/_site
# Open http://localhost:8000
```

---

## Full CLI Workflow

| Command | Description |
|---|---|
| `uv run ttf-gas demo` | Offline end-to-end run (`transform` + `validate` + `balance.json` + DuckDB) on `data/sample/` in `<3s` |
| `uv run ttf-gas extract --incremental` | Fetch 7-day lookback incremental updates from ENTSOG, GIE AGSI+/ALSI, ENTSO-E, Open-Meteo, ECB, EEX, ACER, Gassco, and yfinance |
| `uv run ttf-gas extract --from-local-csv` | Seed Bronze Zstd Parquet offline from legacy local CSVs |
| `uv run ttf-gas transform` | Build cleaned Silver Parquet tables (`ttf_balance_daily`, `ttf_cleaning_log`, `ttf_curve_clean`, `ttf_spreads_fixed`) + atomic DuckDB Gold warehouse |
| `uv run ttf-gas validate` | Run Pandera hard gates (mass-balance `≤ 0.05 GWh/d`, non-negativity, continuity, unmapped ENTSOG points, freshness) |
| `uv run ttf-gas model` | Run all 6 quantitative desk models -> Gold Parquets, Plotly JSONs, PNGs, and `desk_brief_latest.json` |
| `uv run ttf-gas build-site` | Build multi-page dark-mode portal (`site/_site/`) + 1-page Typst `morning_brief.pdf` (auto-falls back to standalone HTML if Quarto is not installed locally) |

---

## Environment Configuration (`.env`)

Copy `.env.example` to `.env` (never commit `.env` or `info.txt`):

| Variable | Required? | Provider & Purpose | Cost |
|---|---|---|---|
| `GIE_API_KEY` | Live pipeline | [GIE Transparency Platform](https://agsi.gie.eu/) — AGSI+ EU/NL storage & ALSI LNG terminals | Free |
| `ENTSOE_API_KEY` | Live pipeline | [ENTSO-E Transparency](https://transparency.entsoe.eu/) — DA power prices, wind/solar forecasts, B04 gas burn, FR nuclear | Free |
| `EIA_API_KEY` | Optional | [U.S. EIA Open Data v2](https://www.eia.gov/opendata/) — Henry Hub, US storage & LNG exports | Free |
| `FRED_API_KEY` | Optional | [FRED](https://fred.stlouisfed.org/docs/api/api_key.html) — Brent, Henry Hub & JKM macro benchmarks | Free |
| *(None required)* | Keyless | ENTSO-G, Open-Meteo ERA5/ECMWF, ECB FX, EEX EUA, ACER DES, Gassco UMM, NLOG, yfinance | Free |

---

## Repository Layout

```text
├── configs/                 # Externalized ENTSOG point maps, CHP factors & source configs
├── data/sample/             # Bundled 169 KB 90-day Zstd Parquet sample (tracked for offline demo)
├── docs/schema_contract.md  # Frozen Medallion Data Contract (Bronze / Silver / Gold)
├── notebooks/research/      # Preserved original research & methodology notebooks
├── site/                    # Quarto multi-page portal + 1-page Typst Morning Brief PDF
├── src/ttf_gas/
│   ├── cli.py               # Typer CLI entrypoint (`ttf-gas`)
│   ├── config.py            # Pydantic Settings (env / .env / SecretStr)
│   ├── extract/             # Incremental free API extractors (ENTSOG, GIE, ENTSO-E, Open-Meteo, etc.)
│   ├── transform/           # Gas-day CET/CEST, balance-aware cleaning, MWh-weighted fixed spreads
│   ├── validation/          # Pandera hard validation schemas & mass-balance gates
│   ├── storage/             # Zstd Parquet Medallion store & atomic DuckDB warehouse
│   ├── models/              # 6 quantitative desk models + Morning Brief summary generator
│   ├── visualize/           # Decoupled balance.json exporter & interactive heatmap template
│   └── publish/             # Dual-engine portal builder (Quarto + Typst & standalone Jinja2 HTML)
├── tests/                   # Automated pytest unit, schema, transform & regression tests
└── .github/workflows/       # ci.yml (PR/push gates) & daily-pipeline.yml (06:45 UTC Pages deploy)
```

---

*Disclaimer: This platform is an independent open-source quantitative research project for educational and analytical purposes. Nothing herein constitutes investment or trading advice.*
