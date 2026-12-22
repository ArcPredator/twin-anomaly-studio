"""Model Context Protocol (MCP 2.x) Server exposing Digital Twin fault synthesis as typed agent tools."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from twin_anomaly_studio import __version__
from twin_anomaly_studio.core.faults import FAULT_CATALOG
from twin_anomaly_studio.core.types import FaultKind, FaultProfile, FaultSpec
from twin_anomaly_studio.pipeline import generate_benchmark_suite, generate_scenario
from twin_anomaly_studio.plants.base import build_default_registry


def _resolve_sandboxed_path(
    raw_path: str,
    workspace_root: Path,
    *,
    require_json: bool = False,
    must_exist: bool = False,
    check_write_dir: bool = False,
) -> Path:
    """Resolve `raw_path` strictly inside `workspace_root`, rejecting traversal, escaping symlinks & non-JSON reads."""
    if not raw_path or not raw_path.strip():
        raise ValueError("Path must not be empty.")
    root = workspace_root.resolve()
    candidate = Path(raw_path)
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    if not resolved.is_relative_to(root):
        raise PermissionError(
            f"Access denied: path '{raw_path}' resolves outside MCP workspace root '{root}'."
        )
    if check_write_dir and resolved.exists():
        if not resolved.is_dir():
            raise PermissionError(
                f"Access denied: output_dir '{raw_path}' exists and is not a directory."
            )
        # Guard against pre-planted escaping symlinks inside an existing workspace output directory
        for child in resolved.rglob("*"):
            if child.is_symlink() and not child.resolve().is_relative_to(root):
                raise PermissionError(
                    f"Access denied: output directory contains symlink '{child.name}' resolving outside workspace root."
                )
    if require_json and resolved.suffix.lower() != ".json":
        raise PermissionError(
            f"Access denied: MCP JSON reader only allows '.json' files, got '{resolved.name}'."
        )
    if must_exist and not resolved.is_file():
        raise FileNotFoundError(f"File not found inside workspace root: {resolved}")
    return resolved


def create_mcp_server(workspace_root: Path | None = None) -> MCPServer:
    """Create and configure the sandboxed `twin-anomaly-studio` MCP server (5 tools, 2 resources)."""
    env_root = os.environ.get("TWIN_WORKSPACE_ROOT")
    resolved_root = (
        workspace_root.resolve()
        if workspace_root is not None
        else (Path(env_root).resolve() if env_root else Path.cwd().resolve())
    )

    server = MCPServer(
        name="twin-anomaly-studio",
        title="Digital Twin Synthetic Anomaly Generator",
        version=__version__,
        instructions=(
            "Physics-based Digital Twin Light for generating auditable, labeled Predictive Maintenance "
            "anomaly datasets (CSV + Apache Parquet + Typst PDF). Call `list_plants` and `list_fault_modes` "
            "first, then invoke `generate_anomaly_scenario` or `generate_anomaly_benchmark_suite`. "
            "All file reads and output directories are strictly sandboxed within the configured workspace root."
        ),
    )

    @server.resource("twin://catalog/plants")
    def resource_plants() -> str:
        """JSON catalog of registered physics-based Digital Twin plant models."""
        reg = build_default_registry()
        payload = [
            {
                "plant_type": p.plant_type,
                "display_name": p.display_name,
                "description": p.description,
                "default_sensor_channel": p.default_sensor_channel,
                "supported_faults": [f.value for f in p.supported_faults],
                "default_parameters": p.default_parameters(),
            }
            for p in reg.list_plants()
        ]
        return json.dumps(payload, indent=2)

    @server.resource("twin://catalog/faults")
    def resource_faults() -> str:
        """JSON catalog of all physical plant and sensor/DAQ anomaly modes."""
        payload = [
            {
                "fault_type": e.kind.value,
                "category": e.category,
                "display_name": e.display_name,
                "supported_plants": list(e.supported_plants),
                "physical_mechanism": e.physical_mechanism,
                "primary_signatures": list(e.primary_signatures),
            }
            for e in FAULT_CATALOG.values()
        ]
        return json.dumps(payload, indent=2)

    @server.tool()
    def list_plants() -> list[dict[str, Any]]:
        """List all registered Digital Twin plant models, their nominal parameters, and supported faults."""
        reg = build_default_registry()
        return [
            {
                "plant_type": p.plant_type,
                "display_name": p.display_name,
                "description": p.description,
                "default_sensor_channel": p.default_sensor_channel,
                "supported_faults": [f.value for f in p.supported_faults],
                "default_parameters": p.default_parameters(),
            }
            for p in reg.list_plants()
        ]

    @server.tool()
    def list_fault_modes() -> list[dict[str, Any]]:
        """List all physical plant faults and sensor/DAQ anomalies with their mechanisms and signatures."""
        return [
            {
                "fault_type": e.kind.value,
                "category": e.category,
                "display_name": e.display_name,
                "supported_plants": list(e.supported_plants),
                "physical_mechanism": e.physical_mechanism,
                "primary_signatures": list(e.primary_signatures),
            }
            for e in FAULT_CATALOG.values()
        ]

    @server.tool()
    def generate_anomaly_scenario(
        plant_type: str = "dc_drive",
        fault_type: str = "bearing_wear",
        severity: float = 0.75,
        onset_fraction: float = 0.40,
        profile: str = "exponential",
        target_channel: str | None = None,
        duration_s: float | None = None,
        dt_s: float | None = None,
        noise_scale: float = 1.0,
        seed: int = 42,
        output_dir: str = "out/mcp_scenario",
        spec_json_path: str | None = None,
        compile_pdf: bool = True,
    ) -> dict[str, Any]:
        """Generate a verified synthetic anomaly scenario (CSV + Parquet + plots + Typst PDF) inside the workspace."""
        fault = FaultSpec(
            fault_type=FaultKind(fault_type),
            severity=severity,
            onset_fraction=onset_fraction,
            profile=FaultProfile(profile),
            target_channel=target_channel,
        )
        out_path = _resolve_sandboxed_path(output_dir, resolved_root, check_write_dir=True)
        spec_path = (
            _resolve_sandboxed_path(spec_json_path, resolved_root, require_json=True, must_exist=True)
            if spec_json_path
            else None
        )
        report = generate_scenario(
            plant_type=plant_type,
            fault=fault,
            out_dir=out_path,
            duration_s=duration_s,
            dt_s=dt_s,
            noise_scale=noise_scale,
            seed=seed,
            spec_path=spec_path,
            generate_pdf=compile_pdf,
        )
        return {
            "overall_status": report.overall_status.value,
            "scenario_name": report.scenario_name,
            "plant_type": report.plant_type,
            "fault_type": report.fault.fault_type.value,
            "fault_onset_s": report.fault_onset_s,
            "n_samples": report.n_samples,
            "anomaly_ratio_pct": report.anomaly_ratio_pct,
            "csv_sha256": report.csv_sha256,
            "parquet_sha256": report.parquet_sha256,
            "output_dir": str(out_path),
            "artifacts": [{"kind": a.kind, "path": str(a.path.resolve())} for a in report.artifacts],
            "channel_snr_sigma": {c.channel: c.snr_shift_sigma for c in report.channel_stats},
            "audit_summary": f"{report.passed_count} PASS / {report.warn_count} WARN / {report.fail_count} FAIL",
        }

    @server.tool()
    def generate_anomaly_benchmark_suite(
        plant_type: str = "dc_drive",
        output_dir: str = "out/mcp_benchmark_suite",
        base_seed: int = 100,
        spec_json_path: str | None = None,
        compile_pdfs: bool = False,
    ) -> dict[str, Any]:
        """Generate a full ML-ready multi-fault Predictive Maintenance benchmark suite inside the workspace."""
        out_path = _resolve_sandboxed_path(output_dir, resolved_root, check_write_dir=True)
        spec_path = (
            _resolve_sandboxed_path(spec_json_path, resolved_root, require_json=True, must_exist=True)
            if spec_json_path
            else None
        )
        return generate_benchmark_suite(
            plant_type=plant_type,
            out_dir=out_path,
            base_seed=base_seed,
            spec_path=spec_path,
            generate_pdfs=compile_pdfs,
        )

    @server.tool()
    def inspect_dataset_manifest(manifest_path: str) -> dict[str, Any]:
        """Load and summarize a scenario or benchmark suite JSON manifest located inside the workspace root."""
        p = _resolve_sandboxed_path(manifest_path, resolved_root, require_json=True, must_exist=True)
        return json.loads(p.read_text(encoding="utf-8"))

    return server


def main() -> None:
    """CLI entrypoint (`twin-mcp`) supporting stdio (default for IDE/Claude) and streamable-http."""
    parser = argparse.ArgumentParser(description="Run the sandboxed twin-anomaly-studio MCP server.")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "sse"],
        default="stdio",
        help="MCP transport protocol (default: stdio).",
    )
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=None,
        help="Root directory restricting all MCP file reads and dataset writes (defaults to TWIN_WORKSPACE_ROOT or CWD).",
    )
    args = parser.parse_args()
    server = create_mcp_server(workspace_root=args.workspace_root)
    server.run(transport=args.transport)


if __name__ == "__main__":
    main()
