"""End-to-end orchestration pipeline for single anomaly scenarios and multi-fault ML benchmark suites."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from twin_anomaly_studio.audit import compute_channel_stats, run_dataset_audit
from twin_anomaly_studio.core.types import (
    AuditStatus,
    DatasetArtifact,
    FaultKind,
    FaultProfile,
    FaultSpec,
    ScenarioReport,
)
from twin_anomaly_studio.dataset import (
    bundle_to_columns,
    export_csv_and_parquet,
    verify_csv_parquet_parity,
)
from twin_anomaly_studio.plants.base import PlantRegistry, SimulationBundle, build_default_registry
from twin_anomaly_studio.plotting import generate_scenario_plots
from twin_anomaly_studio.reporting import compile_typst_report


def _load_external_spec(spec_path: Path | None) -> tuple[dict[str, Any] | None, str | None]:
    if spec_path is None:
        return None, None
    resolved = spec_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"External spec JSON not found: {resolved}")
    data = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(
            f"External spec JSON '{resolved.name}' must be a JSON object, got {type(data).__name__}."
        )
    return data, resolved.name


def _finalize_scenario_bundle(
    bundle: SimulationBundle,
    out_dir: Path,
    seed: int,
    generate_pdf: bool = True,
) -> ScenarioReport:
    """Export CSV/Parquet, run 6-point audit, render plots + optional Typst PDF, and write manifest.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = bundle_to_columns(bundle)
    csv_path, pq_path, csv_sha, pq_sha = export_csv_and_parquet(cols, out_dir, stem="dataset")
    parity_ok, n_rows = verify_csv_parquet_parity(csv_path, pq_path)

    ch_stats = compute_channel_stats(bundle)
    overall, checks = run_dataset_audit(bundle, ch_stats, parity_ok=parity_ok, n_exported_rows=n_rows)

    artifacts: list[DatasetArtifact] = [
        DatasetArtifact(kind="csv", title="Labeled Telemetry CSV", path=csv_path),
        DatasetArtifact(kind="parquet", title="Labeled Telemetry Apache Parquet (Snappy)", path=pq_path),
    ]
    artifacts.extend(generate_scenario_plots(bundle, ch_stats, out_dir))

    n_anom = int(bundle.is_anomaly.sum())
    n_total = len(bundle.time_s)
    actual_duration_s = round(float(n_total * bundle.dt_s), 6)
    report = ScenarioReport(
        scenario_name=f"{bundle.plant_type}_{bundle.fault.fault_type.value}",
        plant_type=bundle.plant_type,
        plant_display_name=bundle.plant_display_name,
        plant_source_ref=bundle.plant_source_ref,
        seed=seed,
        duration_s=actual_duration_s,
        dt_s=bundle.dt_s,
        n_samples=n_total,
        n_healthy_samples=n_total - n_anom,
        n_anomaly_samples=n_anom,
        anomaly_ratio_pct=round(100.0 * n_anom / max(n_total, 1), 2),
        fault=bundle.fault,
        fault_onset_s=round(bundle.fault_onset_s, 3),
        plant_parameters=bundle.plant_parameters,
        channel_stats=ch_stats,
        overall_status=overall,
        audit_checks=checks,
        csv_sha256=csv_sha,
        parquet_sha256=pq_sha,
        artifacts=artifacts,
    )

    if generate_pdf:
        pdf_path = compile_typst_report(report, out_dir)
        if pdf_path is not None:
            report.artifacts.append(
                DatasetArtifact(kind="pdf_report", title="Typst Engineering Verification PDF", path=pdf_path)
            )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def generate_scenario(
    plant_type: str,
    fault: FaultSpec,
    out_dir: Path,
    duration_s: float | None = None,
    dt_s: float | None = None,
    noise_scale: float = 1.0,
    seed: int = 42,
    spec_path: Path | None = None,
    generate_pdf: bool = True,
    registry: PlantRegistry | None = None,
) -> ScenarioReport:
    """Simulate a Healthy + Faulted Digital Twin pair, audit physics/ML quality, and export CSV/Parquet/PDF."""
    reg = registry or build_default_registry()
    plant = reg.get(plant_type)
    ext_spec, ext_ref = _load_external_spec(spec_path)

    eff_dur = duration_s if duration_s is not None else (60.0 if plant_type == "dc_drive" else 360.0)
    eff_dt = dt_s if dt_s is not None else (0.05 if plant_type == "dc_drive" else 0.5)

    bundle = plant.simulate_pair(
        fault=fault,
        duration_s=eff_dur,
        dt_s=eff_dt,
        noise_scale=noise_scale,
        seed=seed,
        external_spec=ext_spec,
        external_spec_ref=ext_ref,
    )
    return _finalize_scenario_bundle(bundle, out_dir=out_dir, seed=seed, generate_pdf=generate_pdf)


def generate_benchmark_suite(
    plant_type: str,
    out_dir: Path,
    base_seed: int = 100,
    spec_path: Path | None = None,
    generate_pdfs: bool = False,
    registry: PlantRegistry | None = None,
) -> dict[str, Any]:
    """Generate a combined ML-ready multi-fault Predictive Maintenance benchmark (CSV + Parquet + Manifest)."""
    reg = registry or build_default_registry()
    plant = reg.get(plant_type)
    ext_spec, ext_ref = _load_external_spec(spec_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    suite_specs: list[tuple[str, FaultSpec]] = [
        ("00_healthy", FaultSpec(fault_type=FaultKind.HEALTHY, severity=0.0, onset_fraction=0.5)),
    ]
    profile_defaults = {
        FaultKind.WINDING_OVERHEAT: (FaultProfile.RAMP, 0.75, 0.35),
        FaultKind.BEARING_WEAR: (FaultProfile.EXPONENTIAL, 0.80, 0.35),
        FaultKind.DEMAGNETIZATION: (FaultProfile.RAMP, 0.75, 0.40),
        FaultKind.LOAD_JAM: (FaultProfile.STEP, 0.70, 0.50),
        FaultKind.SENSOR_DRIFT: (FaultProfile.RAMP, 0.75, 0.40),
        FaultKind.SENSOR_DROPOUT: (FaultProfile.INTERMITTENT, 0.75, 0.40),
    }
    non_healthy = [fk for fk in plant.supported_faults if fk != FaultKind.HEALTHY]
    for idx, fk in enumerate(non_healthy, start=1):
        prof, sev, onset = profile_defaults.get(fk, (FaultProfile.RAMP, 0.75, 0.40))
        suite_specs.append((f"{idx:02d}_{fk.value}", FaultSpec(fault_type=fk, severity=sev, onset_fraction=onset, profile=prof)))

    combined_cols: dict[str, list] = {}
    scenario_summaries: list[dict[str, Any]] = []
    eff_dur = 60.0 if plant_type == "dc_drive" else 360.0
    eff_dt = 0.05 if plant_type == "dc_drive" else 0.5

    for idx, (sc_id, fspec) in enumerate(suite_specs):
        sc_seed = base_seed + idx * 17
        bundle = plant.simulate_pair(
            fault=fspec,
            duration_s=eff_dur,
            dt_s=eff_dt,
            noise_scale=1.0,
            seed=sc_seed,
            external_spec=ext_spec,
            external_spec_ref=ext_ref,
        )
        cols = bundle_to_columns(bundle, scenario_id=sc_id)
        if not combined_cols:
            combined_cols = {k: list(v) for k, v in cols.items()}
        else:
            for k, v in cols.items():
                combined_cols[k].extend(v)

        ch_stats = compute_channel_stats(bundle)
        best_ch = max(ch_stats, key=lambda c: c.snr_shift_sigma)
        if generate_pdfs:
            # Reuse the already-simulated bundle (avoiding duplicate ODE integration) & capture full audit!
            sc_report = _finalize_scenario_bundle(bundle, out_dir=out_dir / sc_id, seed=sc_seed, generate_pdf=True)
            sc_status = sc_report.overall_status
        else:
            sc_status, _ = run_dataset_audit(bundle, ch_stats, parity_ok=True, n_exported_rows=len(bundle.time_s))

        scenario_summaries.append(
            {
                "scenario_id": sc_id,
                "fault_type": bundle.fault.fault_type.value,
                "target_channel": bundle.fault.target_channel,
                "profile": bundle.fault.profile.value,
                "severity": bundle.fault.severity,
                "seed": sc_seed,
                "n_samples": len(bundle.time_s),
                "n_anomaly": int(bundle.is_anomaly.sum()),
                "peak_sensor": best_ch.channel,
                "peak_snr_sigma": best_ch.snr_shift_sigma,
                "audit_status": sc_status.value,
            }
        )

    csv_path, pq_path, csv_sha, pq_sha = export_csv_and_parquet(combined_cols, out_dir, stem="benchmark_suite")
    parity_ok, total_rows = verify_csv_parquet_parity(csv_path, pq_path)

    class_counts: dict[str, int] = {}
    for lbl in combined_cols["fault_type"]:
        class_counts[lbl] = class_counts.get(lbl, 0) + 1

    all_statuses = [s["audit_status"] for s in scenario_summaries]
    if not parity_ok or AuditStatus.FAIL.value in all_statuses:
        suite_overall = AuditStatus.FAIL.value
    elif AuditStatus.WARN.value in all_statuses:
        suite_overall = AuditStatus.WARN.value
    else:
        suite_overall = AuditStatus.PASS.value

    suite_manifest = {
        "plant_type": plant_type,
        "plant_source_ref": ext_ref or "nominal baseline",
        "overall_status": suite_overall,
        "total_scenarios": len(suite_specs),
        "total_rows": total_rows,
        "csv_parquet_parity": parity_ok,
        "csv_path": str(csv_path.resolve()),
        "parquet_path": str(pq_path.resolve()),
        "csv_sha256": csv_sha,
        "parquet_sha256": pq_sha,
        "class_distribution": class_counts,
        "scenarios": scenario_summaries,
    }
    (out_dir / "suite_manifest.json").write_text(json.dumps(suite_manifest, indent=2), encoding="utf-8")
    return suite_manifest
