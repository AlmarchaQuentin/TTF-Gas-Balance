"""Typer CLI entrypoint (`ttf-gas`) for TTF Gas Desk v2."""

from __future__ import annotations

import importlib
from pathlib import Path

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from ttf_gas.config import find_project_root, get_settings, load_entsog_points_config
from ttf_gas.storage.duckdb_store import load_duckdb_warehouse
from ttf_gas.storage.medallion import MedallionStore, read_parquet
from ttf_gas.transform.balance import build_balance
from ttf_gas.transform.curve import clean_ttf_curve
from ttf_gas.visualize.export_balance import build_dashboard_html, export_balance_json

app = typer.Typer(
    name="ttf-gas",
    help="TTF Dutch Natural Gas Physical Balance, Forward Curve & Fundamental Analytics Desk.",
    no_args_is_help=True,
)
console = Console()


def _load_bronze_or_legacy_inputs(
    store: MedallionStore,
    project_root: Path,
    *,
    sample_mode: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Load raw supply, demand, storage, and optional curve DataFrames."""
    if sample_mode:
        s_dir = store.sample_dir
        supply_df = read_parquet(s_dir / "sample_supply_raw.parquet")
        demand_df = read_parquet(s_dir / "sample_demand_raw.parquet")
        storage_df = read_parquet(s_dir / "sample_storage_raw.parquet")
        curve_path = s_dir / "sample_curve_raw.parquet"
        curve_df = read_parquet(curve_path) if curve_path.is_file() else None
        return supply_df, demand_df, storage_df, curve_df

    if (
        store.exists("bronze", "ttf_supply_raw")
        and store.exists("bronze", "ttf_demand_raw")
        and store.exists("bronze", "ttf_storage_raw")
    ):
        supply_df = store.read("bronze", "ttf_supply_raw")
        demand_df = store.read("bronze", "ttf_demand_raw")
        storage_df = store.read("bronze", "ttf_storage_raw")
        curve_df = (
            store.read("bronze", "ttf_curve_raw")
            if store.exists("bronze", "ttf_curve_raw")
            else None
        )
        return supply_df, demand_df, storage_df, curve_df

    # Fallback to repository CSVs when Bronze Parquet has not yet been extracted
    legacy_supply = project_root / "pipeline" / "extraction" / "supply" / "ttf_supply_daily.csv"
    legacy_demand = project_root / "pipeline" / "extraction" / "demand" / "ttf_demand_daily.csv"
    legacy_storage = project_root / "pipeline" / "extraction" / "storage" / "ttf_storage_daily.csv"
    legacy_curve = project_root / "Gas Prices" / "db" / "ttf_curve_daily.csv"

    missing = [p for p in (legacy_supply, legacy_demand, legacy_storage) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "No Bronze Parquet tables or legacy extraction CSVs found. "
            f"Missing: {[str(p) for p in missing]}"
        )

    supply_df = pd.read_csv(legacy_supply, parse_dates=["Date"])
    demand_df = pd.read_csv(legacy_demand, parse_dates=["Date"])
    storage_df = pd.read_csv(legacy_storage, parse_dates=["Date"])
    curve_df = (
        pd.read_csv(legacy_curve, parse_dates=["trade_date"])
        if legacy_curve.is_file()
        else None
    )
    return supply_df, demand_df, storage_df, curve_df


@app.command()
def extract(
    incremental: bool = typer.Option(
        True,
        "--incremental/--full",
        help="Run incremental 7-day lookback extraction (default) or full historical backfill.",
    ),
    sources: str | None = typer.Option(
        None,
        "--sources",
        help="Comma-separated source filter (e.g. entsog,gie,entsoe,weather,prices).",
    ),
    from_local_csv: bool = typer.Option(
        False,
        "--from-local-csv",
        help="Ingest existing local pipeline CSVs into data/bronze/*.parquet offline.",
    ),
    data_dir: Path | None = typer.Option(None, "--data-dir", help="Override data directory."),
) -> None:
    """Extract raw physical gas, weather, LNG, and market feeds into Bronze Zstd Parquet."""
    settings = get_settings(data_dir=data_dir) if data_dir else get_settings()
    store = MedallionStore(settings.data_dir)  # type: ignore[arg-type]

    if from_local_csv:
        root = settings.project_root
        supply_df, demand_df, storage_df, curve_df = _load_bronze_or_legacy_inputs(store, root)
        store.write(supply_df, "bronze", "ttf_supply_raw")
        store.write(demand_df, "bronze", "ttf_demand_raw")
        store.write(storage_df, "bronze", "ttf_storage_raw")
        if curve_df is not None:
            store.write(curve_df, "bronze", "ttf_curve_raw")
        console.print(
            f"[green]Ingested local CSVs into Bronze Parquet at {store.bronze_dir}[/green]"
        )
        return

    try:
        extract_mod = importlib.import_module("ttf_gas.extract")
    except ModuleNotFoundError:
        console.print(
            "[yellow]Live API extractors (`ttf_gas.extract`) are scheduled for Wave 2. "
            "Use `ttf-gas extract --from-local-csv` to populate Bronze from local CSVs, "
            "or `ttf-gas demo` for offline sample execution.[/yellow]"
        )
        raise typer.Exit(code=0) from None

    source_list = [s.strip() for s in sources.split(",") if s.strip()] if sources else None
    if hasattr(extract_mod, "run_extract"):
        extract_mod.run_extract(
            settings=settings,
            incremental=incremental,
            sources=source_list,
        )
    else:
        console.print("[yellow]`ttf_gas.extract.run_extract` not found.[/yellow]")


@app.command()
def transform(
    start_date: str = typer.Option("2016-01-01", "--start-date", help="Balance start date."),
    sample: bool = typer.Option(False, "--sample", help="Run transform against data/sample/."),
    data_dir: Path | None = typer.Option(None, "--data-dir", help="Override data directory."),
) -> None:
    """Build Silver Zstd Parquet tables (balance, cleaning log, curve, spreads) and DuckDB Gold."""
    settings = get_settings(data_dir=data_dir) if data_dir else get_settings()
    store = MedallionStore(settings.data_dir)  # type: ignore[arg-type]
    cfg = load_entsog_points_config(settings.config_dir)

    supply_df, demand_df, storage_df, curve_raw_df = _load_bronze_or_legacy_inputs(
        store, settings.project_root, sample_mode=sample
    )

    balance_df, cleaning_log_df = build_balance(
        supply_df,
        demand_df,
        storage_df,
        start_date=start_date,
        config=cfg,
    )

    target_layer = "sample" if sample else "silver"
    store.write(balance_df, target_layer, "ttf_balance_daily")
    store.write(cleaning_log_df, target_layer, "ttf_cleaning_log")

    curve_clean_df: pd.DataFrame | None = None
    spreads_fixed_df: pd.DataFrame | None = None
    if curve_raw_df is not None:
        curve_clean_df, spreads_fixed_df = clean_ttf_curve(curve_raw_df)
        store.write(curve_clean_df, target_layer, "ttf_curve_clean")
        store.write(spreads_fixed_df, target_layer, "ttf_spreads_fixed")

    db_path = settings.gold_dir / ("ttf_desk_sample.duckdb" if sample else "ttf_desk.duckdb")
    counts = load_duckdb_warehouse(
        db_path,
        balance_df=balance_df,
        cleaning_log_df=cleaning_log_df,
        curve_clean_df=curve_clean_df,
        spreads_fixed_df=spreads_fixed_df,
        source=target_layer,
    )

    table = Table(title=f"TTF Transform Complete ({target_layer} -> {db_path.name})")
    table.add_column("Table")
    table.add_column("Rows", justify="right")
    for name, count in counts.items():
        table.add_row(name, f"{count:,}")
    console.print(table)


@app.command()
def validate(
    no_freshness: bool = typer.Option(
        False,
        "--no-freshness",
        help="Disable data freshness staleness checks (recommended for historical/offline runs).",
    ),
    sample: bool = typer.Option(
        False,
        "--sample",
        help="Validate data/sample/ instead of data/silver/.",
    ),
    data_dir: Path | None = typer.Option(None, "--data-dir", help="Override data directory."),
) -> None:
    """Run Pandera data-quality, mass-balance, and unmapped ENTSO-G point validation gates."""
    settings = get_settings(data_dir=data_dir) if data_dir else get_settings()
    try:
        from ttf_gas.validation.schemas import validate_all
    except ModuleNotFoundError:
        console.print(
            "[yellow]Validation module `ttf_gas.validation.schemas` is not installed yet "
            "(pending merge from qa-verifier).[/yellow]"
        )
        raise typer.Exit(code=1) from None

    target_dir = settings.sample_dir if sample else settings.data_dir
    report = validate_all(
        target_dir,  # type: ignore[arg-type]
        check_freshness=not no_freshness,
        sample_mode=sample,
    )

    status_color = "green" if report.passed else "red"
    console.print(
        f"[{status_color}]Validation {'PASSED' if report.passed else 'FAILED'}[/{status_color}] "
        f"| rows={report.row_count} | last_date={report.last_date} "
        f"| max_residual={report.max_balance_residual_gwh:.4f} GWh/d"
    )
    for warn in report.warnings:
        console.print(f"[yellow]WARN:[/yellow] {warn}")
    for err in report.errors:
        console.print(f"[red]ERROR:[/red] {err}")

    if not report.passed:
        raise typer.Exit(code=1)


@app.command()
def model(
    models: str | None = typer.Option(
        None,
        "--models",
        help="Comma-separated model names to run (Wave 2 quant suite).",
    ),
    data_dir: Path | None = typer.Option(None, "--data-dir", help="Override data directory."),
) -> None:
    """Run TTF quantitative fundamental & curve analytics models (Wave 2)."""
    settings = get_settings(data_dir=data_dir) if data_dir else get_settings()
    try:
        models_mod = importlib.import_module("ttf_gas.models")
    except ModuleNotFoundError:
        console.print(
            "[yellow]Quantitative models (`ttf_gas.models`) are scheduled for Wave 2.[/yellow]"
        )
        raise typer.Exit(code=0) from None

    model_list = [m.strip() for m in models.split(",") if m.strip()] if models else None
    if hasattr(models_mod, "run_models"):
        models_mod.run_models(settings=settings, models=model_list)
    else:
        console.print("[yellow]`ttf_gas.models.run_models` not found.[/yellow]")


@app.command("build-site")
def build_site(
    output_dir: Path | None = typer.Option(
        None, "--output-dir", help="Static site output directory (default: site/_site)."
    ),
    sample: bool = typer.Option(
        False, "--sample", help="Build from data/sample/ instead of Silver."
    ),
    embed_data: bool = typer.Option(
        False,
        "--embed-data",
        help="Also emit an inline-data dashboard copy for single-file offline viewing.",
    ),
    data_dir: Path | None = typer.Option(None, "--data-dir", help="Override data directory."),
) -> None:
    """Export standalone balance.json, dashboard HTML, and (Wave 2) static research portal."""
    settings = get_settings(data_dir=data_dir) if data_dir else get_settings()
    store = MedallionStore(settings.data_dir)  # type: ignore[arg-type]
    out_dir = output_dir or (settings.project_root / "site" / "_site")
    out_dir.mkdir(parents=True, exist_ok=True)

    layer = "sample" if sample else "silver"
    balance_df = store.read(layer, "ttf_balance_daily")

    # Attempt Pandera verification metadata if schemas module is available
    pandera_verified = False
    val_summary: dict[str, object] = {}
    try:
        from ttf_gas.validation.schemas import validate_balance_df

        rep = validate_balance_df(
            balance_df,
            check_freshness=False,
            require_start_date=None if sample else "2016-01-01",
        )
        pandera_verified = bool(rep.passed)
        val_summary = rep.to_dict()
    except ModuleNotFoundError:
        pass

    json_path = export_balance_json(
        balance_df,
        out_dir / "balance.json",
        pandera_verified=pandera_verified,
        validation_summary=val_summary,
    )
    html_path = build_dashboard_html(
        out_dir / "balance.html",
        balance_df=balance_df,
        embed_data=embed_data,
        pandera_verified=pandera_verified,
        validation_summary=val_summary,
    )
    console.print(f"[green]Exported {json_path} and {html_path}[/green]")

    # Hook into Wave 2 static site publisher when installed
    try:
        publish_mod = importlib.import_module("ttf_gas.publish")
    except ModuleNotFoundError:
        publish_mod = None

    if publish_mod is not None and hasattr(publish_mod, "build_site"):
        publish_mod.build_site(settings=settings, output_dir=out_dir, sample=sample)


@app.command()
def demo(
    output_dir: Path | None = typer.Option(
        None,
        "--output-dir",
        help="Directory for demo artifacts (default: data/gold/demo).",
    ),
    data_dir: Path | None = typer.Option(None, "--data-dir", help="Override data directory."),
) -> None:
    """Run an offline end-to-end demo (transform + validate + balance.json) on data/sample/."""
    settings = get_settings(data_dir=data_dir) if data_dir else get_settings()
    store = MedallionStore(settings.data_dir)  # type: ignore[arg-type]
    out_dir = output_dir or (settings.gold_dir / "demo")
    out_dir.mkdir(parents=True, exist_ok=True)

    supply_df, demand_df, storage_df, curve_raw_df = _load_bronze_or_legacy_inputs(
        store, settings.project_root, sample_mode=True
    )
    balance_df, cleaning_log_df = build_balance(
        supply_df,
        demand_df,
        storage_df,
        start_date="2016-01-01",
        config=load_entsog_points_config(settings.config_dir),
    )

    curve_clean_df: pd.DataFrame | None = None
    spreads_fixed_df: pd.DataFrame | None = None
    if curve_raw_df is not None:
        curve_clean_df, spreads_fixed_df = clean_ttf_curve(curve_raw_df)

    # Run Pandera validation if available
    pandera_verified = False
    val_summary: dict[str, object] = {}
    val_status = "pending (validation module not merged yet)"
    try:
        from ttf_gas.validation.schemas import validate_all

        report = validate_all(store.sample_dir, check_freshness=False, sample_mode=True)
        pandera_verified = bool(report.passed)
        val_summary = report.to_dict()
        val_status = "PASSED" if report.passed else f"FAILED ({len(report.errors)} errors)"
    except ModuleNotFoundError:
        pass

    # Export balance JSON + HTML + DuckDB demo warehouse
    json_path = export_balance_json(
        balance_df,
        out_dir / "balance.json",
        pandera_verified=pandera_verified,
        validation_summary=val_summary,
    )
    html_path = build_dashboard_html(
        out_dir / "balance.html",
        balance_df=balance_df,
        embed_data=False,
        pandera_verified=pandera_verified,
        validation_summary=val_summary,
    )
    db_path = out_dir / "ttf_demo.duckdb"
    load_duckdb_warehouse(
        db_path,
        balance_df=balance_df,
        cleaning_log_df=cleaning_log_df,
        curve_clean_df=curve_clean_df,
        spreads_fixed_df=spreads_fixed_df,
        source="demo-sample",
    )

    residual = (
        (balance_df["Supply_Total"] + balance_df["Storage_Net"])
        - (balance_df["Demand_Total"] + balance_df["UIG"])
    ).abs().max()

    summary = Table(title="TTF Gas Desk v2 — Offline Demo Summary")
    summary.add_column("Metric")
    summary.add_column("Value")
    period_str = (
        f"{balance_df['Date'].min().date()} -> "
        f"{balance_df['Date'].max().date()} ({len(balance_df)} days)"
    )
    summary.add_row("Balance Period", period_str)
    summary.add_row("Max Mass-Balance Residual", f"{residual:.4f} GWh/d")
    summary.add_row("Cleaning Events Logged", str(len(cleaning_log_df)))
    if curve_clean_df is not None:
        summary.add_row(
            "Curve Rows (Frozen / Bad QE)",
            f"{len(curve_clean_df)} ({int(curve_clean_df['is_frozen_holiday'].sum())} / "
            f"{int(curve_clean_df['is_bad_quarter_end'].sum())})",
        )
    summary.add_row("Pandera Validation", val_status)
    summary.add_row("Balance JSON", str(json_path))
    summary.add_row("Dashboard HTML", str(html_path))
    summary.add_row("DuckDB Warehouse", str(db_path))
    console.print(summary)


def main() -> None:
    """Script entrypoint wrapper."""
    app()


if __name__ == "__main__":
    _ = find_project_root()
    app()
