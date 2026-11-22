# TTF Gas Balance – Visualization Summary

*2026-11-03 · Step 3 of the pipeline (visualize) · past data only*

## Status

- **What it is:** an interactive heatmap table of the daily gas balance, in the style of the reference screenshots (dark theme, coloured section bands, heatmap per column).
- **Format:** one HTML page that works offline. Double-click it; no server or install needed.
- **Fit:** all 20 columns are visible on a PC screen. Checked at 1920×1080 and 1366×768.
- **Period:** 2016-01-01 → 2026-11-02 (3,959 days), from the transformation output.

## Files

All in `pipeline/visualize/`.

| File | Role |
|---|---|
| `dashboard_template.html` | Layout, style and logic of the page. Edit this one. |
| `build_dashboard.py` | Reads `pipeline/transformation/ttf_gas_balance_daily.csv` and writes the page with the data embedded. |
| `gas_balance_dashboard.html` | The page to open (about 0.55 MB). Generated: do not edit. |

**Rebuild after each transformation run:** in `pipeline/visualize`, run `python build_dashboard.py --open`.

## Columns

| Section | Columns | Total column |
|---|---|---|
| Supply | Offshore, Onshore, LNG Sendout, Imports NO / DE / BE / UK | **Total** = sum of the 7 |
| Demand | LDZ (Heat), Industrial, G2P (Power), Exports DE / BE / UK | **Total** = sum of the 6 |
| Storage | Injection, Withdrawal, Fullness % | **Net** = Withdrawal − Injection (+ = gas leaving storage) |
| System balancing | UIG | – |

**Balance check on every row:** Supply Total + Storage Net = Demand Total + UIG

Shrinkage and Linepack Δ are not shown: they are not published (UIG contains them).

## Controls

All controls are in a left sidebar, stacked vertically.

| Control | Options | Notes |
|---|---|---|
| View | Day, Week, Half-month, Month, Quarter, Year | Each view opens on a default range: 3M, 1Y, 1Y, 3Y, All, All. |
| Range | 1M, 3M, 6M, YTD, 1Y, 3Y, 5Y, All, or custom From / To dates | Counted back from the last data day. |
| Values | Avg per day / Total | Avg per day in GWh/d. Total in GWh, or TWh in the Quarter and Year views. |
| Heatmap intensity | Off, Low, Med, High | |
| Sort | Click any column title | Default: latest date first. A second click reverses the order. |
| Export CSV | Saves the rows on screen | Values in GWh/d or GWh. |
| Sidebar « / » | Hide or show the controls | Open by default on screens ≥ 1500 px, closed below. Your choice is remembered. |

**Bookmarks:** the current view is kept in the page address, e.g. `gas_balance_dashboard.html#view=month&range=3Y&mode=avg&heat=2`. Custom dates use `from=` and `to=`.

## Aggregation rules

| View | Period | Row label |
|---|---|---|
| Day | gas day (06:00 → 06:00 CET) | `02 Nov 2026` + weekday |
| Week | ISO week, Monday → Sunday | `W45 2026` + dates |
| Half-month | **FH** = days 1–15, **BH** = day 16 → month end | `Nov 2026 · FH` |
| Month | calendar month | `Nov 2026` |
| Quarter | calendar quarter | `Q4 2026` |
| Year | calendar year | `2026` |

- **Flows:** average per day over the days in the period, or the sum in Total mode.
- **Fullness %:** the last value of the period (end-of-period stock).
- **Totals and Net:** computed from the aggregated components.
- **Partial periods:** a period cut by the range or by the last data day is tagged in amber, e.g. `partial · 2/30 d`.

## Visual encoding

- **Section colours:** Supply green, Demand red, Storage blue, Balancing grey. Each section is also named in its header band, so colour is never the only cue.
- **Heatmap:** each column has its own scale, computed on the rows shown (2nd–98th percentile, so one spike does not flatten the rest). Darker means a higher value.
- **UIG:** green for positive and red for negative, always with its +/− sign.
- **Net storage:** blue, darker for bigger flows, with its +/− sign.
- **Total columns:** bold, with a thin line in the section colour.
- **Cell dots** (hover a dotted cell for details):

| Dot | Meaning | Where |
|---|---|---|
| Amber | estimated or alternative source | G2P and Industrial before 2022-07-01; storage from AGSI (2020 and 2019-12-31) |
| Violet | interpolated (missing day or cleaned outlier) | the 11 days listed in the transformation summary |

- **Day tags** (Day view, in the timeline column):
  - `Interpolated` (violet), on the cleaned days.
  - `LDZ peak`, `Peak G2P` (red) and `Withdrawal peak`, `Injection peak` (blue), each on the top 2 % of days since 2016.

## Screen fit

| Screen | Behaviour |
|---|---|
| ≥ 2000 px | full column labels |
| 1600–1999 px | "Withdrawal" shortened to "Withdr." |
| < 1600 px | short labels (Sendout, LDZ, Industry, G2P, Inject., Withdr., Full %), tighter spacing |
| < 1500 px | sidebar closed by default, so the table keeps the full width |

## Changes from the first version (user requests)

| Removed / changed | Replaced by |
|---|---|
| Bottom bar (supply, demand, net withdrawal, UIG, notes) | One total column per section |
| Line under the title (sources, dates) | – |
| Footnote (balance equation, sources) | Tooltip on the column titles |
| Shrinkage and Linepack Δ columns | UIG only |
| Legend | Section names in the header bands, cell tooltips |
| Toolbar on top | Vertical sidebar on the left |

## Known limits

- **Date pickers** follow the Windows / browser date format (e.g. 08/03/2026 = 3 Aug 2026 on a US setting).
- **2020 stands out** in the Year view (UIG ≈ +30.9 TWh): there is no GTS storage data that year, so AGSI is used. This is a data limit, see `transformation_issues.txt` #2.
- **"Front half / back half"** is read as a half-month split (1–15 / 16–end). Easy to change if another split is wanted.
- **Fonts** (Inter, JetBrains Mono) load from Google Fonts when online. Offline, the page falls back to system fonts.
- **Sidebar open on a 1366 px screen:** the table may need a horizontal scroll. The date column stays fixed. Not tested.
- **The transformation CSV** still contains the empty Shrinkage and Linepack_Change columns. The viewer hides them.

Issues encountered: `documentation/AI_Issue_Encontered/visualize_issues.txt`.

## Next step

- **Storage:** write the balance (and extraction tables) to SQL database tables, as in the pipeline doc.
- **Orchestration:** then automate the full run (extraction → transformation → dashboard rebuild).
