"""Dual-engine static portal builder for TTF Gas Desk v2.

Stages all runtime data & chart assets (``balance/balance.json``, ``balance/balance_app.html``,
``data/desk_brief_latest.json``, ``figures/*``, ``status.json``) and builds the full multi-page
dark-mode portal via:
1. **Quarto + Typst** when ``quarto`` CLI is installed (HTML portal + 1-page ``morning_brief.pdf``).
2. **Standalone Jinja2 HTML Engine** when ``quarto`` is absent locally (100% identical obsidian UI,
   interactive Plotly.js 6-model tabs, upgraded balance heatmap, Morning Brief, Methodology).
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape
from rich.console import Console

from ttf_gas.config import Settings
from ttf_gas.publish.brief_generator import (
    MODEL_SPECS,
    PAGES_URL,
    RELEASES_DOWNLOAD_BASE,
    RELEASES_URL,
    REPO_SLUG,
    REPO_URL,
    build_status_payload,
    load_or_synthesize_brief,
    write_json_atomic,
)
from ttf_gas.storage.medallion import MedallionStore
from ttf_gas.visualize.export_balance import (
    TEMPLATE_PATH as BALANCE_TEMPLATE_PATH,
)
from ttf_gas.visualize.export_balance import (
    export_balance_json,
)

logger = logging.getLogger(__name__)
console = Console()

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

_OBSIDIAN_BALANCE_OVERRIDES = """
<style id="desk-obsidian-theme">
:root {
  --bg: #0b1120;
  --panel: #111b2e;
  --panel-2: #162238;
  --line: #1e2d45;
  --line-2: #2c3f5e;
  --ink: #e2e8f0;
  --ink-2: #94a3b8;
  --muted: #64748b;
  --accent: #38bdf8;
}
.seg, input[type="date"] { background: #0b1120; }
.seg button:hover { background: #1b2a45; }
.seg button[aria-pressed="true"] {
  background: #1e3a5f;
  box-shadow: inset 0 0 0 1px #38bdf8;
}
th.corner { background: #142036; }
</style>
</head>"""


def _build_upgraded_balance_app(dest_html: Path) -> Path:
    """Emit obsidian dark-mode heatmap app decoupled to ``fetch('./balance.json')``."""
    raw_html = BALANCE_TEMPLATE_PATH.read_text(encoding="utf-8")
    upgraded = raw_html.replace("</head>", _OBSIDIAN_BALANCE_OVERRIDES, 1)
    dest_html.parent.mkdir(parents=True, exist_ok=True)
    dest_html.write_text(upgraded, encoding="utf-8")
    return dest_html


def _stage_figures(
    source_figures_dir: Path,
    target_root: Path,
    *,
    sample: bool,
) -> tuple[list[str], list[str]]:
    """Copy Plotly JSON and PNG figures into ``figures/``, ``models/figures/``, ``brief/figures/``.

    Returns ``(available_json_stems, available_png_stems)``.
    """
    json_stems: list[str] = []
    png_stems: list[str] = []

    if sample or not source_figures_dir.is_dir():
        return json_stems, png_stems

    destinations = [
        target_root / "figures",
        target_root / "models" / "figures",
        target_root / "brief" / "figures",
    ]
    for dst in destinations:
        dst.mkdir(parents=True, exist_ok=True)

    for file_path in sorted(source_figures_dir.iterdir()):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in {".json", ".png"}:
            continue
        for dst in destinations:
            shutil.copy2(file_path, dst / file_path.name)
        if file_path.suffix.lower() == ".json":
            json_stems.append(file_path.stem)
        elif file_path.suffix.lower() == ".png":
            png_stems.append(file_path.stem)

    return json_stems, png_stems


def _run_pandera_check(balance_df: Any, *, sample: bool) -> tuple[bool, dict[str, Any]]:
    """Run Pandera validation metadata check when validation module is installed."""
    try:
        from ttf_gas.validation.schemas import validate_balance_df

        report = validate_balance_df(
            balance_df,
            check_freshness=False,
            require_start_date=None if sample else "2016-01-01",
        )
        return bool(report.passed), report.to_dict()
    except ModuleNotFoundError:
        return False, {}


def _render_standalone_html(
    *,
    output_dir: Path,
    site_dir: Path,
    brief: dict[str, Any],
    status: dict[str, Any],
    available_json_stems: list[str],
    pdf_available: bool,
) -> None:
    """Render the complete 5-page dark-mode portal directly via Jinja2 templates."""
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )

    css_src = site_dir / "styles.css"
    if css_src.is_file():
        shutil.copy2(css_src, output_dir / "styles.css")

    shared_ctx: dict[str, Any] = {
        "brief": brief,
        "status": status,
        "models": MODEL_SPECS,
        "available_json_stems": set(available_json_stems),
        "pdf_available": pdf_available,
        "repo_slug": REPO_SLUG,
        "repo_url": REPO_URL,
        "pages_url": PAGES_URL,
        "releases_url": RELEASES_URL,
        "releases_download_base": RELEASES_DOWNLOAD_BASE,
    }

    pages = [
        ("index.html", output_dir / "index.html", "home", "./"),
        ("balance.html", output_dir / "balance" / "index.html", "balance", "../"),
        ("models.html", output_dir / "models" / "index.html", "models", "../"),
        ("brief.html", output_dir / "brief" / "index.html", "brief", "../"),
        ("methodology.html", output_dir / "methodology" / "index.html", "methodology", "../"),
    ]

    for template_name, out_path, active_nav, root_prefix in pages:
        template = env.get_template(template_name)
        rendered = template.render(
            **shared_ctx,
            active_nav=active_nav,
            root=root_prefix,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")


def _render_with_quarto(
    *,
    quarto_bin: str,
    site_dir: Path,
    output_dir: Path,
    balance_df: Any,
    pandera_verified: bool,
    validation_summary: dict[str, Any],
    brief: dict[str, Any],
    status: dict[str, Any],
    source_figures_dir: Path,
    sample: bool,
) -> bool:
    """Stage runtime assets into ``site/``, render Quarto HTML + Typst PDF, then clean up."""
    staged_paths: list[Path] = []
    staged_dirs: list[Path] = []

    try:
        # Stage runtime JSON/HTML/figures inside site/ so Quarto resources & Typst find them
        data_dir = site_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        staged_dirs.append(data_dir)
        brief_path = write_json_atomic(data_dir / "desk_brief_latest.json", brief)
        staged_paths.append(brief_path)

        bal_json = export_balance_json(
            balance_df,
            site_dir / "balance" / "balance.json",
            pandera_verified=pandera_verified,
            validation_summary=validation_summary,
        )
        bal_app = _build_upgraded_balance_app(site_dir / "balance" / "balance_app.html")
        staged_paths.extend([bal_json, bal_app])

        status_staged = write_json_atomic(site_dir / "status.json", status)
        staged_paths.append(status_staged)

        if not sample and source_figures_dir.is_dir():
            _stage_figures(source_figures_dir, site_dir, sample=False)
            staged_dirs.extend(
                [
                    site_dir / "figures",
                    site_dir / "models" / "figures",
                    site_dir / "brief" / "figures",
                ]
            )

        # Render full multi-page HTML portal
        rel_out = os.path.relpath(output_dir.resolve(), site_dir.resolve())
        subprocess.run(
            [quarto_bin, "render", "--output-dir", rel_out],
            cwd=str(site_dir),
            check=True,
        )

        # Compile 1-page Typst Morning Brief PDF (<2s, zero LaTeX)
        pdf_qmd = site_dir / "brief" / "morning_brief_pdf.qmd"
        pdf_ok = False
        if pdf_qmd.is_file():
            res = subprocess.run(
                [quarto_bin, "render", "brief/morning_brief_pdf.qmd", "--to", "typst"],
                cwd=str(site_dir),
                check=False,
            )
            generated_pdf = site_dir / "brief" / "morning_brief_pdf.pdf"
            target_pdf = output_dir / "brief" / "morning_brief.pdf"
            if res.returncode == 0 and generated_pdf.is_file():
                target_pdf.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(generated_pdf, target_pdf)
                staged_paths.append(generated_pdf)
                pdf_ok = True
            else:
                logger.warning("Quarto Typst PDF render returned code %s", res.returncode)

        return pdf_ok
    finally:
        # Remove temporary runtime artifacts from site/ so git working tree stays clean
        for p in staged_paths:
            if p.is_file():
                p.unlink(missing_ok=True)
        for d in staged_dirs:
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)


def build_site(
    settings: Settings,
    output_dir: Path,
    sample: bool = False,
) -> Path:
    """Build the TTF Gas Desk static portal (Quarto + Typst or standalone Jinja2 HTML).

    Args:
        settings: Application runtime settings.
        output_dir: Destination directory for rendered site (e.g., ``site/_site``).
        sample: When True, build exclusively from ``data/sample/`` offline slice.

    Returns:
        Path to the rendered static portal root directory.
    """
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    store = MedallionStore(settings.data_dir)  # type: ignore[arg-type]
    layer = "sample" if sample else "silver"
    balance_df = store.read(layer, "ttf_balance_daily")

    pandera_verified, val_summary = _run_pandera_check(balance_df, sample=sample)
    brief = load_or_synthesize_brief(
        settings,
        balance_df=balance_df,
        sample=sample,
        pandera_verified=pandera_verified,
    )

    # Stage balance assets inside output_dir/balance/
    export_balance_json(
        balance_df,
        out_dir / "balance" / "balance.json",
        pandera_verified=pandera_verified,
        validation_summary=val_summary,
    )
    _build_upgraded_balance_app(out_dir / "balance" / "balance_app.html")

    # Stage Plotly JSON & PNG figures (if generated by ttf-gas model)
    source_figures = settings.gold_dir / "figures"
    json_stems, png_stems = _stage_figures(source_figures, out_dir, sample=sample)
    brief["available_figures"] = json_stems
    brief["available_pngs"] = png_stems

    # Write canonical brief JSON into output_dir/data/desk_brief_latest.json
    write_json_atomic(out_dir / "data" / "desk_brief_latest.json", brief)

    site_dir = settings.project_root / "site"
    quarto_bin = shutil.which("quarto")
    pdf_available = False

    if quarto_bin and (site_dir / "_quarto.yml").is_file():
        build_mode = "quarto"
        pre_status = build_status_payload(
            brief=brief,
            build_mode=build_mode,
            sample=sample,
            models_available=json_stems,
            pdf_available=False,
        )
        pdf_available = _render_with_quarto(
            quarto_bin=quarto_bin,
            site_dir=site_dir,
            output_dir=out_dir,
            balance_df=balance_df,
            pandera_verified=pandera_verified,
            validation_summary=val_summary,
            brief=brief,
            status=pre_status,
            source_figures_dir=source_figures,
            sample=sample,
        )
        # Re-ensure data/balance/figures exist in out_dir after Quarto render
        export_balance_json(
            balance_df,
            out_dir / "balance" / "balance.json",
            pandera_verified=pandera_verified,
            validation_summary=val_summary,
        )
        _build_upgraded_balance_app(out_dir / "balance" / "balance_app.html")
        write_json_atomic(out_dir / "data" / "desk_brief_latest.json", brief)
        _stage_figures(source_figures, out_dir, sample=sample)
        status = build_status_payload(
            brief=brief,
            build_mode=build_mode,
            sample=sample,
            models_available=json_stems,
            pdf_available=pdf_available,
        )
        write_json_atomic(out_dir / "status.json", status)
        console.print(
            f"[green]Built Quarto portal at {out_dir} "
            f"(Typst PDF: {'ready' if pdf_available else 'skipped'})[/green]"
        )
    else:
        build_mode = "standalone_html"
        tip = (
            "Quarto CLI not detected locally — built standalone HTML portal; "
            "install Quarto (https://quarto.org) or run in GitHub Actions to also "
            "compile Typst morning_brief.pdf"
        )
        logger.info(tip)
        console.print(f"[cyan]{tip}[/cyan]")

        status = build_status_payload(
            brief=brief,
            build_mode=build_mode,
            sample=sample,
            models_available=json_stems,
            pdf_available=False,
        )
        write_json_atomic(out_dir / "status.json", status)
        _render_standalone_html(
            output_dir=out_dir,
            site_dir=site_dir,
            brief=brief,
            status=status,
            available_json_stems=json_stems,
            pdf_available=False,
        )
        console.print(f"[green]Built standalone HTML portal at {out_dir}[/green]")

    return out_dir
