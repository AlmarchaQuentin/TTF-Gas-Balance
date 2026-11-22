"""Build gas_balance_dashboard.html from the transformation output.

Run from this folder:   python build_dashboard.py          (add --open to open it in the browser)
The page is a single offline HTML file: the daily balance is embedded in it.
"""
import json
import re
import sys
import webbrowser
from datetime import date
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CSV = HERE.parent / "transformation" / "ttf_gas_balance_daily.csv"
TEMPLATE = HERE / "dashboard_template.html"
OUTPUT = HERE / "gas_balance_dashboard.html"

VALUE_COLUMNS = ["Prod_Offshore", "Prod_Onshore", "LNG_Sendout", "Import_NO", "Import_DE", "Import_BE", "Import_UK",
                 "LDZ_Demand", "Industrial", "GasToPower", "Export_DE", "Export_BE", "Export_UK",
                 "Storage_Inj", "Storage_With", "Storage_Fullness_Pct", "UIG"]


def cleaned_columns(flag):
    """'missing: Import_UK; outlier (balance spike): Import_BE = 4781' -> ['Import_UK', 'Import_BE']"""
    return re.findall(r":\s*([A-Za-z_]+)", flag)


balance = pd.read_csv(CSV, index_col="Date", parse_dates=True)

data = {
    "built": date.today().isoformat(),
    "dates": pd.DatetimeIndex(balance.index).strftime("%Y-%m-%d").tolist(),
    "values": {c: [None if pd.isna(v) else round(float(v), 2) for v in balance[c]] for c in VALUE_COLUMNS},
    "estimated": {
        "GasToPower": (balance.GasToPower_source == "estimated").astype(int).tolist(),
        "Industrial": (balance.Industrial_source == "derived").astype(int).tolist(),
        "Storage": (balance.Storage_source == "AGSI").astype(int).tolist(),
    },
    # one entry per day (None when nothing was changed)
    "cleaned": [{"cols": cleaned_columns(f), "text": f} if isinstance(f, str) else None for f in balance.Cleaning_Flag],
}

html = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", json.dumps(data, separators=(",", ":")))
OUTPUT.write_text(html, encoding="utf-8")
print(f"written {OUTPUT} ({OUTPUT.stat().st_size / 1e6:.1f} MB, {len(balance)} days)")

if "--open" in sys.argv:
    webbrowser.open(OUTPUT.as_uri())
