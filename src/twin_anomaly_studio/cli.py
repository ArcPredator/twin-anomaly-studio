"""Typer + Rich command-line interface (`twin`) for Digital Twin Synthetic Anomaly Generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from twin_anomaly_studio import __version__
from twin_anomaly_studio.core.faults import FAULT_CATALOG
from twin_anomaly_studio.core.formatting import format_unit_unicode
from twin_anomaly_studio.core.types import AuditStatus, FaultKind, FaultProfile, FaultSpec, ScenarioReport
from twin_anomaly_studio.mcp_server import create_mcp_server
from twin_anomaly_studio.pipeline import generate_benchmark_suite, generate_scenario
from twin_anomaly_studio.plants.base import build_default_registry

app = typer.Typer(
    name="twin",
    help="Physics-based Digital Twin Light & Synthetic Anomaly Generator (CLI + MCP Server).",
    no_args_is_help=True,
)
console = Console()


def _status_style(status: AuditStatus) -> str:
    if status == AuditStatus.PASS:
        return "bold green"
    if status == AuditStatus.WARN:
        return "bold yellow"
    return "bold red"


def _print_scenario_summary(report: ScenarioReport, out_dir: Path) -> None:
    ctab = Table(title=f"Per-Sensor Fault Separation — {report.fault.fault_type.value}", header_style="bold cyan")
    ctab.add_column("Sensor")
    ctab.add_column("Unit", justify="center")
    ctab.add_column("Healthy Mean ± σ", justify="right")
    ctab.add_column("Fault Mean ± σ", justify="right")
    ctab.add_column("Peak |Δ|", justify="right")
    ctab.add_column("Cohen d", justify="right")
    ctab.add_column("SNR Shift", justify="right")

    for c in report.channel_stats:
        col = "red" if c.snr_shift_sigma >= 3.0 else "yellow" if c.snr_shift_sigma >= 1.5 else "dim"
        ctab.add_row(
            c.display_label,
            format_unit_unicode(c.unit),
            f"{c.healthy_mean:g} ± {c.healthy_std:g}",
            f"{c.fault_mean:g} ± {c.fault_std:g}",
            f"{c.peak_abs_delta:g}",
            f"{c.cohens_d:+.2f}",
            f"[{col}]{c.snr_shift_sigma:.2f} σ[/{col}]",
        )
    console.print(ctab)

    atab = Table(title="Deterministic Physical Plausibility & ML Dataset Audit", header_style="bold cyan")
    atab.add_column("ID", justify="center")
    atab.add_column("Check")
    atab.add_column("Observed")
    atab.add_column("Status", justify="center")
    atab.add_column("Assessment")
    for chk in report.audit_checks:
        st = _status_style(chk.status)
        atab.add_row(chk.check_id, chk.name, chk.observed, f"[{st}]{chk.status.value}[/{st}]", chk.notes)
    console.print(atab)

    st = _status_style(report.overall_status)
    console.print(
        Panel(
            f"[{st}]Overall Verdict: {report.overall_status.value}[/{st}]  "
            f"({report.passed_count} PASS / {report.warn_count} WARN / {report.fail_count} FAIL)\n"
            f"Samples: [bold]{report.n_samples}[/bold] ({report.n_healthy_samples} healthy / {report.n_anomaly_samples} anomaly, {report.anomaly_ratio_pct:.1f}%)  |  "
            f"Onset: [bold]{report.fault_onset_s:.1f} s[/bold]\n"
            f"CSV SHA-256: {report.csv_sha256[:24]}...  |  Parquet SHA-256: {report.parquet_sha256[:24]}...\n"
            f"Output directory: {out_dir.resolve()}",
            title="twin-anomaly-studio Summary",
            border_style="blue",
        )
    )


@app.command("plants")
def cmd_plants() -> None:
    """List all registered Digital Twin plant models."""
    reg = build_default_registry()
    tab = Table(title="Registered Digital Twin Plants", header_style="bold cyan")
    tab.add_column("Slug", style="bold")
    tab.add_column("Display Name")
    tab.add_column("Supported Faults")
    tab.add_column("Description")
    for p in reg.list_plants():
        tab.add_row(p.plant_type, p.display_name, ", ".join(f.value for f in p.supported_faults), p.description)
    console.print(tab)


@app.command("faults")
def cmd_faults() -> None:
    """List all physical plant and sensor/DAQ fault modes."""
    tab = Table(title="Digital Twin Fault Catalog", header_style="bold cyan")
    tab.add_column("Fault Slug", style="bold")
    tab.add_column("Category", justify="center")
    tab.add_column("Plants")
    tab.add_column("Physical Mechanism")
    for e in FAULT_CATALOG.values():
        tab.add_row(e.kind.value, e.category, ", ".join(e.supported_plants), e.physical_mechanism)
    console.print(tab)


@app.command("generate")
def cmd_generate(
    plant: Annotated[str, typer.Option("--plant", "-p", help="Digital Twin plant slug: dc_drive or thermal_chamber.")] = "dc_drive",
    fault: Annotated[FaultKind, typer.Option("--fault", "-f", help="Fault mode to inject.")] = FaultKind.BEARING_WEAR,
    severity: Annotated[float, typer.Option("--severity", "-s", help="Normalized severity in [0.0, 1.0].")] = 0.75,
    onset: Annotated[float, typer.Option("--onset", help="Fault onset fraction in [0.05, 0.90].")] = 0.40,
    profile: Annotated[FaultProfile, typer.Option("--profile", help="Progression profile: step, ramp, exponential, intermittent.")] = FaultProfile.EXPONENTIAL,
    target_channel: Annotated[str | None, typer.Option("--target-channel", help="Sensor channel for sensor_drift / sensor_dropout.")] = None,
    duration: Annotated[float | None, typer.Option("--duration", help="Simulation duration in seconds.")] = None,
    dt: Annotated[float | None, typer.Option("--dt", help="Sampling interval in seconds.")] = None,
    noise_scale: Annotated[float, typer.Option("--noise-scale", help="Sensor noise multiplier.")] = 1.0,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic RNG seed.")] = 42,
    from_spec: Annotated[Path | None, typer.Option("--from-spec", help="Optional Phase-1 extracted_spec.json or Phase-2 identified_model.json.")] = None,
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Output directory.")] = None,
    no_report: Annotated[bool, typer.Option("--no-report", help="Skip Typst PDF compilation.")] = False,
    strict: Annotated[bool, typer.Option("--strict", help="Exit with code 2 if overall audit status is FAIL.")] = False,
) -> None:
    """Generate one auditable synthetic anomaly dataset (CSV + Apache Parquet + Plots + Typst PDF)."""
    out_dir = out or (Path("out") / f"{plant}_{fault.value}")
    fspec = FaultSpec(
        fault_type=fault,
        severity=severity,
        onset_fraction=onset,
        profile=profile,
        target_channel=target_channel,
    )
    report = generate_scenario(
        plant_type=plant,
        fault=fspec,
        out_dir=out_dir,
        duration_s=duration,
        dt_s=dt,
        noise_scale=noise_scale,
        seed=seed,
        spec_path=from_spec,
        generate_pdf=not no_report,
    )
    _print_scenario_summary(report, out_dir)
    if strict and report.overall_status == AuditStatus.FAIL:
        raise typer.Exit(code=2)


@app.command("suite")
def cmd_suite(
    plant: Annotated[str, typer.Option("--plant", "-p", help="Digital Twin plant slug.")] = "dc_drive",
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Output directory.")] = None,
    base_seed: Annotated[int, typer.Option("--base-seed", help="Base seed for scenario sweep.")] = 100,
    from_spec: Annotated[Path | None, typer.Option("--from-spec", help="Optional Phase-1/2 spec JSON.")] = None,
    with_pdfs: Annotated[bool, typer.Option("--with-pdfs", help="Also compile per-scenario 2-page PDFs.")] = False,
) -> None:
    """Generate a combined multi-fault Predictive Maintenance ML benchmark (CSV + Parquet + Manifest)."""
    out_dir = out or (Path("out") / f"{plant}_benchmark_suite")
    manifest = generate_benchmark_suite(
        plant_type=plant,
        out_dir=out_dir,
        base_seed=base_seed,
        spec_path=from_spec,
        generate_pdfs=with_pdfs,
    )
    tab = Table(title=f"ML Benchmark Suite — {plant} ({manifest['total_rows']} rows)", header_style="bold cyan")
    tab.add_column("Scenario ID")
    tab.add_column("Fault Type")
    tab.add_column("Profile")
    tab.add_column("Samples", justify="right")
    tab.add_column("Anomalies", justify="right")
    tab.add_column("Strongest Sensor")
    tab.add_column("Peak SNR", justify="right")
    tab.add_column("Audit", justify="center")
    for s in manifest["scenarios"]:
        sc_stat = AuditStatus(s.get("audit_status", AuditStatus.PASS.value))
        sc_style = _status_style(sc_stat)
        tab.add_row(
            s["scenario_id"],
            s["fault_type"],
            s["profile"],
            str(s["n_samples"]),
            str(s["n_anomaly"]),
            s["peak_sensor"],
            f"{s['peak_snr_sigma']:.1f} σ",
            f"[{sc_style}]{sc_stat.value}[/{sc_style}]",
        )
    console.print(tab)
    overall_stat = AuditStatus(manifest.get("overall_status", AuditStatus.PASS.value))
    overall_style = _status_style(overall_stat)
    parity_ok = bool(manifest.get("csv_parquet_parity", False))
    parity_style = "green" if parity_ok else "red"
    panel_border = "green" if overall_stat == AuditStatus.PASS else "yellow" if overall_stat == AuditStatus.WARN else "red"
    console.print(
        Panel(
            f"Overall Suite Audit: [{overall_style}]{overall_stat.value}[/{overall_style}]\n"
            f"Combined CSV: [bold]{manifest['csv_path']}[/bold]\n"
            f"Combined Parquet: [bold]{manifest['parquet_path']}[/bold]\n"
            f"CSV/Parquet Parity: [{parity_style}]{parity_ok}[/{parity_style}]  |  "
            f"Classes: {json.dumps(manifest['class_distribution'])}",
            title="Benchmark Suite Ready" if overall_stat != AuditStatus.FAIL else "Benchmark Suite Failed Audit",
            border_style=panel_border,
        )
    )


@app.command("mcp")
def cmd_mcp(
    transport: Annotated[str, typer.Option("--transport", help="MCP transport: stdio, streamable-http, or sse.")] = "stdio",
    workspace_root: Annotated[
        Path | None,
        typer.Option("--workspace-root", help="Root directory sandboxing all MCP file reads and dataset writes."),
    ] = None,
) -> None:
    """Start the sandboxed Model Context Protocol (MCP) server for agentic tool-calling."""
    server = create_mcp_server(workspace_root=workspace_root)
    server.run(transport=transport)  # type: ignore[arg-type]


@app.command("version")
def cmd_version() -> None:
    """Print twin-anomaly-studio version."""
    console.print(f"twin-anomaly-studio {__version__}")


if __name__ == "__main__":
    app()
