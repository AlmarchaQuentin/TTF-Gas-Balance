"""Shared helpers for the TTF gas balance extraction notebooks.

All flows are returned in GWh per gas day (06:00 -> 06:00 CET), labelled by the gas day start date.
"""
import io
import re
import time
from pathlib import Path

import pandas as pd
import requests

PROJECT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = Path(__file__).resolve().parent / "raw"

KWH_TO_GWH = 1e-6
YESTERDAY = (pd.Timestamp.now(tz="Europe/Amsterdam") - pd.Timedelta(days=1)).strftime("%Y-%m-%d")

ENTSOG_URL = "https://transparency.entsog.eu/api/v1"
ENTSOG_OPERATORS = {"NL-TSO-0001": "GTS", "UK-TSO-0004": "BBL"}  # API operator keys
ENTSOG_ARCHIVE_OPERATORS = {"Gasunie Transport Services B.V.": "GTS", "BBL company": "BBL"}  # names used in archive files
ENTSOG_API_START = "2021-01-01"  # the API only keeps ~5 years, older years come from the archive files


def load_keys():
    """Read the API keys from info.txt (lines like NAME = "value")."""
    text = (PROJECT_DIR / "info.txt").read_text(encoding="utf-8")
    return dict(re.findall(r'^\s*(\w+)\s*=\s*"([^"]*)"', text, re.M))


def get(url, params=None, headers=None, tries=6, timeout=120):
    """GET with retries: ENTSOG regularly answers 502 or hits its 60 s server timeout."""
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code in (200, 404):  # 404 = no data for this request
                return r
        except requests.RequestException:
            pass
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"GET failed after {tries} tries: {url} {params}")


# ---------------------------------------------------------------- ENTSOG

def _archive_number(value):
    """Archive files 2016-2019 write 93698000.5 kWh as '93.698.000.500.000' (dots everywhere, 6 decimals)."""
    value = str(value)
    if value.count(".") > 1:
        return float(value.replace(".", "")) / 1e6
    return float(value)


def entsog_archive_flows():
    """Daily physical flows of GTS and BBL from the ENTSOG archive ('All TSOs per calendar year', 2016-2020)."""
    archive = get(f"{ENTSOG_URL}/archives", {"archive_type": 16, "limit": -1}).json()["archives"][0]
    frames = []
    for link in archive["links"]:
        if "PhysicalFlow" not in link.replace(" ", ""):
            continue
        r = get(f"{ENTSOG_URL}/download", {"archive_type": 16, "link": link, "id": archive["id"]}, timeout=900)
        try:
            text = r.content.decode("utf-8-sig")
        except UnicodeDecodeError:  # the 2019 file is not utf-8
            text = r.content.decode("cp1252")
        df = pd.read_csv(io.StringIO(text), sep=";", dtype=str)
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        df = df[df.operator_name.isin(ENTSOG_ARCHIVE_OPERATORS)]
        frames.append(pd.DataFrame({
            # archive timestamps are UTC gas-day starts (05:00 or 04:00 UTC = 06:00 Amsterdam)
            "gas_day": pd.to_datetime(df.period_from.str.slice(0, 19), utc=True)
                         .dt.tz_convert("Europe/Amsterdam").dt.strftime("%Y-%m-%d"),
            "operator": df.operator_name.map(ENTSOG_ARCHIVE_OPERATORS),
            "point": df.point_name,
            "direction": df.direction,
            "gwh": df.value.map(_archive_number) * KWH_TO_GWH,
        }))
        print(f"archive {link}: {len(frames[-1])} rows")
    return pd.concat(frames, ignore_index=True)


def entsog_api_flows(start=ENTSOG_API_START, end=YESTERDAY):
    """Daily physical flows of GTS and BBL from the ENTSOG API, in half-month requests (60 s server limit)."""
    rows = []
    for month in pd.date_range(pd.Timestamp(start).replace(day=1), end, freq="MS"):
        mid = month + pd.Timedelta(days=15)
        for a, b in [(month, mid - pd.Timedelta(days=1)), (mid, month + pd.offsets.MonthEnd(0))]:
            a, b = max(a, pd.Timestamp(start)), min(b, pd.Timestamp(end))
            if a > b:
                continue
            for operator in ENTSOG_OPERATORS:  # one operator per request (a comma list returns nothing)
                r = get(f"{ENTSOG_URL}/operationaldatas", {
                    "operatorKey": operator, "indicator": "Physical Flow", "periodType": "day",
                    "timezone": "CET", "from": a.strftime("%Y-%m-%d"), "to": b.strftime("%Y-%m-%d"), "limit": -1})
                if r.status_code == 200:
                    rows += r.json()["operationaldatas"]
        print(f"api {month:%Y-%m}: {len(rows)} rows so far")
    df = pd.DataFrame(rows)
    return pd.DataFrame({
        "gas_day": df.periodFrom.str.slice(0, 10),
        "operator": df.operatorKey.map(ENTSOG_OPERATORS),
        "point": df.pointLabel,
        "direction": df.directionKey,
        "gwh": pd.to_numeric(df.value, errors="coerce") * KWH_TO_GWH,
    })


def load_entsog_flows(refresh=False):
    """All GTS/BBL daily physical flows (archive + API), cached in raw/ so the notebooks share one download."""
    cache = RAW_DIR / "entsog_physical_flows.csv"
    if cache.exists() and not refresh:
        flows = pd.read_csv(cache)
    else:
        archive = entsog_archive_flows()
        api = entsog_api_flows()
        flows = pd.concat([archive[archive.gas_day < ENTSOG_API_START], api], ignore_index=True)
        flows = flows.dropna(subset=["gwh"])
        flows = flows.drop_duplicates(["gas_day", "operator", "point", "direction"], keep="last")
        RAW_DIR.mkdir(exist_ok=True)
        flows.to_csv(cache, index=False)
    flows["group"] = flows.point.map(point_group)
    return flows


# Physical points only. Virtual points (VIP ...) and 'Zone Oude Statenzijl H' re-report flows that are
# already in the physical points, so they are excluded to avoid double counting.
POINT_GROUPS = {  # first match wins: Storage_DE must come before DE ('Vlieghuis (NL) / Kalle (DE)' is a storage)
    "Storage_DE": ["Epe (DE)", "Etzel (DE)", "Jemgum (DE)", "ttermoor", "Kalle (DE)"],
    "NO": ["Emden (EPT1)", "Emden (NPT)"],
    "DE": ["Bocholtz", "Bunde (DE) / Oude Statenzijl", "Dinxperlo", "Haanrade", "Tegelen", "Vlieghuis", "Winterswijk", "Zevenaar"],
    "BE": ["'s Gravenvoeren", "Hilvarenbeek", "Poppel (BE)", "Zandvliet", "Zelzate"],
    "UK": ["Bacton (BBL)"],
    "Production": ["Production (NL)"],
    "Production_Green": ["Production Green Gas"],
    "LNG": ["Gate Terminal", "Eems Energy Terminal"],
    "Storage_NL": ["Alkmaar", "Bergermeer", "Grijpskerk", "Norg", "Zuidwending"],
    "LDC": ["Local Distribution Companies"],
    # GTS changed its consumer points on 2022-07-01:
    #   before: one aggregate for all industry incl. power plants + private distribution companies (PDC)
    #   after : industry H/L and power plants H/L published separately (PDC included in industry)
    "Industrial": ["Industrial Consumers H-gas", "Industrial Consumers L-gas"],
    "Power": ["Industrial Consumers Power"],
    "Industrial_Total": ["Industrial Consumers (NL)", "Private Distribution Companies", "Power Distribution Companies"],
}


def point_group(name):
    """Return the balance group of an ENTSOG point name (None = not used)."""
    name = str(name)
    if name.startswith("VIP") or name.startswith("Zone ") or "Julianadorp" in name:
        return None
    for group, patterns in POINT_GROUPS.items():
        if any(name.startswith(p) or p in name for p in patterns):
            return group
    return None


def daily_sum(flows, group, direction, operator="GTS"):
    """Sum of one point group / direction as a daily series (GWh/d), indexed by gas day.

    Between the first and last day the group is published (any direction), days where the operator published
    data but nothing for this group/direction count as 0 (no flow); days where the operator published nothing
    at all stay missing.
    """
    grp = flows[(flows.group == group) & (flows.operator == operator)]
    s = grp[grp.direction == direction].groupby("gas_day").gwh.sum()
    s.index = pd.to_datetime(s.index)
    if grp.empty:
        return s.rename_axis("Date")
    published = pd.to_datetime(pd.Series(flows.loc[flows.operator == operator, "gas_day"].unique())).sort_values()
    first, last = pd.Timestamp(grp.gas_day.min()), pd.Timestamp(grp.gas_day.max())
    s = s.reindex(published[published.between(first, last)], fill_value=0)
    return s.rename_axis("Date")


# ---------------------------------------------------------------- GIE (AGSI / ALSI)

def gie(dataset, country="NL", start="2010-01-01", end=YESTERDAY):
    """All daily rows of GIE AGSI ('agsi') or ALSI ('alsi') for one country."""
    url, headers = f"https://{dataset}.gie.eu/api", {"x-key": load_keys()["API_KEY"]}
    params = {"country": country, "from": start, "to": end, "size": 300}
    first = get(url, {**params, "page": 1}, headers=headers).json()
    rows = first["data"]
    for page in range(2, first["last_page"] + 1):
        for attempt in range(5):  # GIE sometimes answers a page with no data (and last_page=1): wait and retry
            data = get(url, {**params, "page": page}, headers=headers).json().get("data", [])
            if data:
                break
            time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError(f"GIE {dataset}: page {page} stays empty, history would be incomplete")
        rows += data
    df = pd.json_normalize(rows).drop_duplicates("gasDayStart")
    df["Date"] = pd.to_datetime(df.gasDayStart)
    return df.sort_values("Date").set_index("Date")
