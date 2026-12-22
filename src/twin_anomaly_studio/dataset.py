"""ML-ready CSV & Apache Parquet dataset export with SHA-256 provenance hashing."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from twin_anomaly_studio.plants.base import SimulationBundle


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def bundle_to_columns(bundle: SimulationBundle, scenario_id: str | None = None) -> dict[str, list]:
    """Assemble ordered telemetry + ground-truth ML label columns from a SimulationBundle."""
    n = len(bundle.time_s)
    cols: dict[str, list] = {}
    if scenario_id is not None:
        cols["scenario_id"] = [scenario_id] * n
    cols["time_s"] = [round(float(v), 6) for v in bundle.time_s]

    for k, arr in bundle.inputs.items():
        cols[k] = [round(float(v), 5) for v in arr]
    for k, arr in bundle.faulted_outputs.items():
        cols[k] = [round(float(v), 5) for v in arr]

    # Sample-exact Predictive Maintenance & RUL ground-truth labels
    cols["is_anomaly"] = [int(v) for v in bundle.is_anomaly]
    fault_label = bundle.fault.fault_type.value
    cols["fault_type"] = [fault_label if int(flag) == 1 else "healthy" for flag in bundle.is_anomaly]
    cols["fault_severity"] = [round(float(v), 4) for v in bundle.severity_traj]
    return cols


def export_csv_and_parquet(
    columns: dict[str, list],
    out_dir: Path,
    stem: str = "dataset",
) -> tuple[Path, Path, str, str]:
    """Write identical CSV and Apache Parquet files and return their paths and SHA-256 digests."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{stem}.csv"
    pq_path = out_dir / f"{stem}.parquet"

    headers = list(columns.keys())
    n_rows = len(columns[headers[0]]) if headers else 0

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for i in range(n_rows):
            writer.writerow([columns[h][i] for h in headers])

    table = pa.table(columns)
    pq.write_table(table, pq_path, compression="snappy")

    return csv_path, pq_path, compute_sha256(csv_path), compute_sha256(pq_path)


def verify_csv_parquet_parity(csv_path: Path, parquet_path: Path) -> tuple[bool, int]:
    """Verify that exported CSV and Parquet files contain exact matching row counts and column headers."""
    pq_table = pq.read_table(parquet_path)
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        csv_headers = next(reader, [])
        csv_rows = sum(1 for _ in reader)
    ok = (csv_headers == pq_table.column_names) and (csv_rows == pq_table.num_rows)
    return ok, pq_table.num_rows


def compute_multivariate_zscore(bundle: SimulationBundle) -> np.ndarray:
    """Compute per-sample RMS standardized deviation (z-score) of faulted vs. healthy sensors."""
    onset_mask = bundle.time_s < bundle.fault_onset_s
    if not np.any(onset_mask):
        onset_mask = np.ones_like(bundle.time_s, dtype=bool)

    sq_sum = np.zeros_like(bundle.time_s, dtype=float)
    n_ch = len(bundle.faulted_outputs)
    for ch, f_arr in bundle.faulted_outputs.items():
        h_arr = bundle.healthy_outputs[ch]
        diff = f_arr - h_arr
        # Normalize by paired-difference noise floor (sqrt(2)*sigma for independent healthy & faulted noise)
        d1_h = np.diff(h_arr[onset_mask]) if int(np.sum(onset_mask)) > 5 else np.diff(h_arr)
        sigma_h = max(float(np.median(np.abs(d1_h - np.median(d1_h))) / 0.6745 / np.sqrt(2.0)), 1e-6)
        sigma_diff = float(np.sqrt(2.0) * sigma_h)
        sq_sum += (diff / sigma_diff) ** 2
    return np.sqrt(sq_sum / max(n_ch, 1))
