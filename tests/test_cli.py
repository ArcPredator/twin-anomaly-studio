"""End-to-end CLI tests via Typer CliRunner including live Typst PDF compilation."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from typer.testing import CliRunner

from twin_anomaly_studio.cli import app

runner = CliRunner()


def test_cli_catalog_generate_with_typst_pdf_and_suite(tmp_path: Path) -> None:
    assert runner.invoke(app, ["version"]).exit_code == 0
    r_p = runner.invoke(app, ["plants"])
    assert r_p.exit_code == 0
    assert "dc_drive" in r_p.stdout

    r_f = runner.invoke(app, ["faults"])
    assert r_f.exit_code == 0
    assert "bearing_wear" in r_f.stdout

    out_dir = tmp_path / "cli_gen"
    r_g = runner.invoke(
        app,
        [
            "generate",
            "--plant",
            "dc_drive",
            "--fault",
            "winding_overheat",
            "--severity",
            "0.8",
            "--profile",
            "ramp",
            "--duration",
            "30",
            "--out",
            str(out_dir),
            "--strict",
        ],
    )
    assert r_g.exit_code == 0
    assert (out_dir / "dataset.csv").is_file()
    assert (out_dir / "dataset.parquet").is_file()
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "report.typ").is_file()
    if os.environ.get("CI") or shutil.which("typst") is not None:
        pdf_path = out_dir / "report.pdf"
        assert pdf_path.is_file()
        assert pdf_path.stat().st_size > 10_000

    # Strict CLI exit code 2 when audit returns FAIL (e.g. buried tiny fault in extreme sensor noise)
    fail_dir = tmp_path / "cli_fail"
    r_fail = runner.invoke(
        app,
        [
            "generate",
            "--plant",
            "dc_drive",
            "--fault",
            "bearing_wear",
            "--severity",
            "0.02",
            "--noise-scale",
            "25.0",
            "--duration",
            "15",
            "--out",
            str(fail_dir),
            "--no-report",
            "--strict",
        ],
    )
    assert r_fail.exit_code == 2

    suite_dir = tmp_path / "cli_suite"
    r_s = runner.invoke(app, ["suite", "--plant", "thermal_chamber", "--out", str(suite_dir)])
    assert r_s.exit_code == 0
    assert "Overall Suite Audit:" in r_s.stdout
    assert (suite_dir / "benchmark_suite.csv").is_file()
    assert (suite_dir / "benchmark_suite.parquet").is_file()
    assert (suite_dir / "suite_manifest.json").is_file()
