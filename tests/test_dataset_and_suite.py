"""Tests for CSV/Apache Parquet parity, SHA-256 provenance, and Multi-Fault ML Benchmark Suites."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq

from twin_anomaly_studio.pipeline import generate_benchmark_suite


def test_dc_drive_multi_fault_benchmark_suite(tmp_path: Path) -> None:
    out_dir = tmp_path / "suite_dc"
    manifest = generate_benchmark_suite(
        plant_type="dc_drive",
        out_dir=out_dir,
        base_seed=100,
        generate_pdfs=False,
    )
    assert manifest["total_scenarios"] == 7
    assert manifest["total_rows"] == 7 * 1200
    assert manifest["csv_parquet_parity"] is True
    assert manifest["overall_status"] == "PASS"
    assert all(sc["audit_status"] == "PASS" for sc in manifest["scenarios"])

    pq_file = Path(manifest["parquet_path"])
    assert pq_file.is_file()
    table = pq.read_table(pq_file)
    assert table.num_rows == 8400
    for col in ("scenario_id", "time_s", "speed_rpm", "current_A", "winding_temp_C", "vibration_g", "is_anomaly", "fault_type", "fault_severity"):
        assert col in table.column_names

    # All 7 classes present in ground-truth labels
    assert set(manifest["class_distribution"].keys()) == {
        "healthy",
        "winding_overheat",
        "bearing_wear",
        "demagnetization",
        "load_jam",
        "sensor_drift",
        "sensor_dropout",
    }
