"""Tests for Digital Twin physics consistency, non-circular causality, Cohen's d honesty, and Pint Phase-1/2 imports."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from twin_anomaly_studio.audit import compute_channel_stats, run_dataset_audit
from twin_anomaly_studio.core.faults import FAULT_CATALOG
from twin_anomaly_studio.core.formatting import FAULT_DISPLAY_NAMES
from twin_anomaly_studio.core.types import AuditStatus, FaultKind, FaultProfile, FaultSpec
from twin_anomaly_studio.pipeline import generate_scenario
from twin_anomaly_studio.plants.dc_drive import DcDriveTwin, _pint_convert


@pytest.mark.parametrize(
    ("fault_type", "profile"),
    [
        (FaultKind.HEALTHY, FaultProfile.STEP),
        (FaultKind.WINDING_OVERHEAT, FaultProfile.RAMP),
        (FaultKind.BEARING_WEAR, FaultProfile.EXPONENTIAL),
        (FaultKind.DEMAGNETIZATION, FaultProfile.RAMP),
        (FaultKind.LOAD_JAM, FaultProfile.STEP),
        (FaultKind.SENSOR_DRIFT, FaultProfile.RAMP),
        (FaultKind.SENSOR_DROPOUT, FaultProfile.INTERMITTENT),
    ],
)
def test_dc_drive_all_faults_pass_audit(tmp_path: Path, fault_type: FaultKind, profile: FaultProfile) -> None:
    sev = 0.0 if fault_type == FaultKind.HEALTHY else 0.75
    report = generate_scenario(
        plant_type="dc_drive",
        fault=FaultSpec(fault_type=fault_type, severity=sev, onset_fraction=0.4, profile=profile),
        out_dir=tmp_path / fault_type.value,
        duration_s=30.0,
        dt_s=0.05,
        seed=42,
        generate_pdf=False,
    )
    assert report.overall_status == AuditStatus.PASS
    aud4 = next(c for c in report.audit_checks if c.check_id == "AUD-04")
    assert aud4.status == AuditStatus.PASS
    aud5 = next(c for c in report.audit_checks if c.check_id == "AUD-05")
    assert aud5.status == AuditStatus.PASS


def test_thermal_chamber_overheat_and_sensor_drift(tmp_path: Path) -> None:
    r1 = generate_scenario(
        plant_type="thermal_chamber",
        fault=FaultSpec(fault_type=FaultKind.WINDING_OVERHEAT, severity=0.8, onset_fraction=0.35, profile=FaultProfile.RAMP),
        out_dir=tmp_path / "th_overheat",
        generate_pdf=False,
    )
    assert r1.overall_status == AuditStatus.PASS

    r2 = generate_scenario(
        plant_type="thermal_chamber",
        fault=FaultSpec(
            fault_type=FaultKind.SENSOR_DRIFT,
            severity=0.75,
            onset_fraction=0.40,
            profile=FaultProfile.RAMP,
            target_channel="chamber_temp_C",
        ),
        out_dir=tmp_path / "th_drift",
        generate_pdf=False,
    )
    assert r2.overall_status == AuditStatus.PASS


def test_pint_case_sensitivity_and_phase1_phase2_non_default_imports(tmp_path: Path) -> None:
    # Strict SI prefix case sensitivity: MOhm (1e6) != mOhm (1e-3), g*cm^2 supported cleanly
    assert math.isclose(_pint_convert(1.0, "MOhm", "ohm"), 1e6, rel_tol=1e-9)
    assert math.isclose(_pint_convert(1.0, "mOhm", "ohm"), 1e-3, rel_tol=1e-9)
    assert math.isclose(_pint_convert(42.0, "g*cm^2", "gram * centimeter**2"), 42.0, rel_tol=1e-9)

    # 1. Phase-1 extracted_spec.json with NON-DEFAULT values and g*cm^2 + mOhm units
    p1_spec = tmp_path / "phase1_spec.json"
    p1_spec.write_text(
        json.dumps(
            {
                "terminal_resistance": {"value": 4200.0, "unit": "mOhm"},
                "terminal_inductance": {"value": 1.25, "unit": "mH"},
                "torque_constant": {"value": 54.0, "unit": "mN*m/A"},
                "rotor_inertia": {"value": 42.0, "unit": "g*cm^2"},
                "nominal_voltage": {"value": 36.0, "unit": "V"},
            }
        ),
        encoding="utf-8",
    )
    r1 = generate_scenario(
        plant_type="dc_drive",
        fault=FaultSpec(fault_type=FaultKind.BEARING_WEAR, severity=0.7, onset_fraction=0.4),
        out_dir=tmp_path / "from_p1",
        duration_s=20.0,
        spec_path=p1_spec,
        generate_pdf=False,
    )
    assert r1.overall_status == AuditStatus.PASS
    assert math.isclose(r1.plant_parameters["R_25_ohm"], 4.2, rel_tol=1e-6)
    assert math.isclose(r1.plant_parameters["J_gcm2"], 42.0, rel_tol=1e-6)
    assert math.isclose(r1.plant_parameters["U_nom_V"], 36.0, rel_tol=1e-6)

    # 2. Phase-1 audit_report.json (pre-normalized `si_value` list)
    p1_audit = tmp_path / "audit_report.json"
    p1_audit.write_text(
        json.dumps(
            {
                "parameters": [
                    {"key": "terminal_resistance", "si_value": 2.75},
                    {"key": "terminal_inductance", "si_value": 0.00065},
                    {"key": "torque_constant", "si_value": 0.058},
                    {"key": "rotor_inertia", "si_value": 3.8e-6},
                    {"key": "nominal_voltage", "si_value": 42.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    r1_audit = generate_scenario(
        plant_type="dc_drive",
        fault=FaultSpec(fault_type=FaultKind.WINDING_OVERHEAT, severity=0.7, onset_fraction=0.4),
        out_dir=tmp_path / "from_p1_audit",
        duration_s=20.0,
        spec_path=p1_audit,
        generate_pdf=False,
    )
    assert r1_audit.overall_status == AuditStatus.PASS
    assert math.isclose(r1_audit.plant_parameters["J_gcm2"], 38.0, rel_tol=1e-6)

    # 3. Phase-2 parameters list with non-default `g*cm^2` (regression test against old 1e7 scaling bug)
    p2_params_only = tmp_path / "phase2_params_list.json"
    p2_params_only.write_text(
        json.dumps(
            {
                "model_type": "dc_motor",
                "parameters": [
                    {"symbol": "R", "value": 3.46, "unit": "Ohm"},
                    {"symbol": "L", "value": 0.92, "unit": "mH"},
                    {"symbol": "k_t", "value": 60.5, "unit": "mNm/A"},
                    {"symbol": "J", "value": 42.0, "unit": "g*cm^2"},
                    {"symbol": "b", "value": 7.5e-6, "unit": "N*m*s/rad"},
                ],
            }
        ),
        encoding="utf-8",
    )
    r2_list = generate_scenario(
        plant_type="dc_drive",
        fault=FaultSpec(fault_type=FaultKind.LOAD_JAM, severity=0.7, onset_fraction=0.45, profile=FaultProfile.STEP),
        out_dir=tmp_path / "from_p2_list",
        duration_s=20.0,
        spec_path=p2_params_only,
        generate_pdf=False,
    )
    assert r2_list.overall_status == AuditStatus.PASS
    assert math.isclose(r2_list.plant_parameters["J_gcm2"], 42.0, rel_tol=1e-6)
    assert math.isclose(r2_list.plant_parameters["R_25_ohm"], 3.46, rel_tol=1e-6)

    # 4. Phase-2 identified_model.json with SI `export_payload`
    p2_spec = tmp_path / "identified_model.json"
    p2_spec.write_text(
        json.dumps(
            {
                "model_type": "dc_motor",
                "export_payload": {"kind": "dc_motor", "R": 3.46, "L": 0.00087, "k_t": 0.0622, "J": 4.2e-6, "b": 6.3e-6},
            }
        ),
        encoding="utf-8",
    )
    r2 = generate_scenario(
        plant_type="dc_drive",
        fault=FaultSpec(fault_type=FaultKind.LOAD_JAM, severity=0.7, onset_fraction=0.45, profile=FaultProfile.STEP),
        out_dir=tmp_path / "from_p2",
        duration_s=20.0,
        spec_path=p2_spec,
        generate_pdf=False,
    )
    assert r2.overall_status == AuditStatus.PASS
    assert math.isclose(r2.plant_parameters["J_gcm2"], 42.0, rel_tol=1e-6)


def test_independent_noise_non_circular_causality_and_textbook_cohens_d() -> None:
    plant = DcDriveTwin()
    bundle = plant.simulate_pair(
        fault=FaultSpec(fault_type=FaultKind.SENSOR_DROPOUT, severity=0.75, onset_fraction=0.4, profile=FaultProfile.INTERMITTENT),
        duration_s=30.0,
        dt_s=0.05,
        seed=42,
    )
    pre = bundle.time_s < bundle.fault_onset_s

    # Healthy and faulted MUST have independent noise realizations (not identical shared eps!)
    assert not np.allclose(bundle.healthy_outputs["current_A"][pre], bundle.faulted_outputs["current_A"][pre])
    # Clean trajectories must remain strictly identical before fault onset
    assert np.allclose(bundle.healthy_clean_outputs["current_A"][pre], bundle.faulted_clean_outputs["current_A"][pre], atol=1e-12)

    # Textbook Cohen's d verification (must match (mu_f - mu_h) / s_pooled without RMS substitution)
    stats = compute_channel_stats(bundle)
    active = bundle.is_anomaly == 1
    for st in stats:
        h_seg = bundle.healthy_outputs[st.channel][active]
        f_seg = bundle.faulted_outputs[st.channel][active]
        pooled = math.sqrt(0.5 * (float(np.var(h_seg, ddof=1)) + float(np.var(f_seg, ddof=1))))
        expected_d = (float(np.mean(f_seg)) - float(np.mean(h_seg))) / max(pooled, 1e-9)
        assert abs(st.cohens_d - expected_d) <= 0.02

    # Negative test 1: Acausal pre-onset leak in clean ODE trajectory MUST trigger AUD-04 FAIL
    bundle_clean_leak = plant.simulate_pair(
        fault=FaultSpec(fault_type=FaultKind.BEARING_WEAR, severity=0.75, onset_fraction=0.4),
        duration_s=20.0,
        dt_s=0.05,
        seed=42,
    )
    bundle_clean_leak.faulted_clean_outputs["vibration_g"][0] += 0.05
    _, checks_clean = run_dataset_audit(
        bundle_clean_leak, compute_channel_stats(bundle_clean_leak), parity_ok=True, n_exported_rows=len(bundle_clean_leak.time_s)
    )
    aud4_clean = next(c for c in checks_clean if c.check_id == "AUD-04")
    assert aud4_clean.status == AuditStatus.FAIL

    # Negative test 2: Pre-onset bias injected into exported noisy telemetry MUST trigger AUD-04 FAIL
    bundle_noisy_leak = plant.simulate_pair(
        fault=FaultSpec(fault_type=FaultKind.BEARING_WEAR, severity=0.75, onset_fraction=0.4),
        duration_s=20.0,
        dt_s=0.05,
        seed=42,
    )
    pre_nl = bundle_noisy_leak.time_s < bundle_noisy_leak.fault_onset_s
    bundle_noisy_leak.faulted_outputs["current_A"][pre_nl] += 0.25
    _, checks_noisy = run_dataset_audit(
        bundle_noisy_leak, compute_channel_stats(bundle_noisy_leak), parity_ok=True, n_exported_rows=len(bundle_noisy_leak.time_s)
    )
    aud4_noisy = next(c for c in checks_noisy if c.check_id == "AUD-04")
    assert aud4_noisy.status == AuditStatus.FAIL

    # Ensure honest demodulated RMS vibration terminology (no stale BPFO claims at 20 Hz SCADA rate)
    assert "BPFO" not in FAULT_CATALOG[FaultKind.BEARING_WEAR].physical_mechanism
    assert "BPFO" not in FAULT_DISPLAY_NAMES["bearing_wear"]


def test_sensor_dropout_labels_only_corrupted_samples_and_records_target_channel(tmp_path: Path) -> None:
    """Round-2 P0/P1 regression: sensor_dropout marks ONLY actually corrupted samples and persists target_channel."""
    plant = DcDriveTwin()
    bundle = plant.simulate_pair(
        fault=FaultSpec(
            fault_type=FaultKind.SENSOR_DROPOUT,
            severity=0.75,
            onset_fraction=0.4,
            profile=FaultProfile.INTERMITTENT,
            target_channel=None,
        ),
        duration_s=30.0,
        dt_s=0.05,
        seed=42,
    )
    assert bundle.fault.target_channel == "current_A"
    clean_diff = np.abs(bundle.faulted_clean_outputs["current_A"] - bundle.healthy_clean_outputs["current_A"])
    # Every sample labeled is_anomaly == 0 MUST have zero clean corruption!
    assert np.all(clean_diff[bundle.is_anomaly == 0] <= 1e-12)
    # Every sample labeled is_anomaly == 1 MUST be inside an actual dropout/freeze burst (never untouched gaps!)
    assert int(np.sum(bundle.is_anomaly)) > 20
    assert np.mean(clean_diff[bundle.is_anomaly == 1] > 1e-6) > 0.90

    # Pipeline report & manifest must persist resolved target_channel='current_A' (not None)
    rep = generate_scenario(
        plant_type="dc_drive",
        fault=FaultSpec(fault_type=FaultKind.SENSOR_DROPOUT, severity=0.75, onset_fraction=0.4, target_channel=None),
        out_dir=tmp_path / "dropout_manifest",
        duration_s=30.0,
        dt_s=0.05,
        generate_pdf=False,
    )
    assert rep.fault.target_channel == "current_A"
    assert rep.overall_status == AuditStatus.PASS


def test_input_dos_spec_rejection_pint_spaces_and_negative_audits(tmp_path: Path) -> None:
    """Round-2 P0/P1 regression: OOM-DoS / dt<=0 guards, incompatible spec rejection, spaced Pint units & negative AUD-01/03/05."""
    # Spaced Pint units must preserve multiplication ("N m s / rad" -> N*m*s/rad)
    assert math.isclose(_pint_convert(6.3e-6, "N m s / rad", "newton * meter * second / radian"), 6.3e-6, rel_tol=1e-9)

    plant = DcDriveTwin()
    # Timing / OOM-DoS guards
    with pytest.raises(ValueError, match="dt_s"):
        plant.simulate_pair(FaultSpec(fault_type=FaultKind.HEALTHY, severity=0.0), duration_s=10.0, dt_s=0.0)
    with pytest.raises(ValueError, match="exceeds safety cap"):
        plant.simulate_pair(FaultSpec(fault_type=FaultKind.HEALTHY, severity=0.0), duration_s=1000.0, dt_s=1e-4)
    with pytest.raises(ValueError, match="noise_scale"):
        plant.simulate_pair(FaultSpec(fault_type=FaultKind.HEALTHY, severity=0.0), duration_s=10.0, dt_s=0.05, noise_scale=-1.0)

    # Incompatible spec (PT1 spec passed to dc_drive, or dc_motor spec passed to thermal_chamber) must raise ValueError
    pt1_spec = tmp_path / "pt1_model.json"
    pt1_spec.write_text(json.dumps({"model_type": "pt1", "export_payload": {"kind": "pt1", "K": 2.5, "tau": 30.0}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible external spec"):
        generate_scenario(
            plant_type="dc_drive",
            fault=FaultSpec(fault_type=FaultKind.BEARING_WEAR, severity=0.7),
            out_dir=tmp_path / "bad_dc",
            spec_path=pt1_spec,
            generate_pdf=False,
        )

    dc_spec = tmp_path / "dc_model.json"
    dc_spec.write_text(json.dumps({"model_type": "dc_motor", "export_payload": {"kind": "dc_motor", "R": 3.0}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible external spec"):
        generate_scenario(
            plant_type="thermal_chamber",
            fault=FaultSpec(fault_type=FaultKind.WINDING_OVERHEAT, severity=0.7),
            out_dir=tmp_path / "bad_th",
            spec_path=dc_spec,
            generate_pdf=False,
        )

    # Negative thermal_chamber heater_current_A sensor_drift stays physically proportional (not +2800%!)
    rep_hc = generate_scenario(
        plant_type="thermal_chamber",
        fault=FaultSpec(fault_type=FaultKind.SENSOR_DRIFT, severity=0.75, target_channel="heater_current_A"),
        out_dir=tmp_path / "th_hc_drift",
        generate_pdf=False,
    )
    assert rep_hc.overall_status == AuditStatus.PASS
    hc_stat = next(c for c in rep_hc.channel_stats if c.channel == "heater_current_A")
    assert hc_stat.fault_mean < hc_stat.healthy_mean * 2.0  # proportional drift, never +2800%!

    # Negative AUD-01 (NaN), AUD-03 (buried signal), and AUD-05 (wrong-sign demagnetization -> FAIL!)
    b_demag = plant.simulate_pair(
        fault=FaultSpec(fault_type=FaultKind.DEMAGNETIZATION, severity=0.75, onset_fraction=0.4),
        duration_s=20.0,
        dt_s=0.05,
        seed=42,
    )
    b_demag.faulted_outputs["current_A"][b_demag.is_anomaly == 1] -= 2.0  # invert sign -> physical violation!
    _, chks_demag = run_dataset_audit(b_demag, compute_channel_stats(b_demag), parity_ok=True, n_exported_rows=len(b_demag.time_s))
    assert next(c for c in chks_demag if c.check_id == "AUD-05").status == AuditStatus.FAIL

    b_nan = plant.simulate_pair(
        fault=FaultSpec(fault_type=FaultKind.BEARING_WEAR, severity=0.75, onset_fraction=0.4),
        duration_s=20.0,
        dt_s=0.05,
        seed=42,
    )
    b_nan.faulted_outputs["speed_rpm"][-1] = float("nan")
    _, chks_nan = run_dataset_audit(b_nan, compute_channel_stats(b_nan), parity_ok=True, n_exported_rows=len(b_nan.time_s))
    assert next(c for c in chks_nan if c.check_id == "AUD-01").status == AuditStatus.FAIL


def test_round3_sci_typst_crash_spec_unused_params_intermittent_tail_and_full_negative_audits(tmp_path: Path) -> None:
    """Round-3 P0/P1/P2 regressions:
    1. _fmt_sci_typst handles [1e-4, 1e-3) without ValueError, and format_unit_typst escapes '#'/'['/']'/'/'.
    2. _parse_external_dc_params Case B ignores unrelated non-positive parameters & requires both R_th halves.
    3. FaultProfile.INTERMITTENT produces zero spurious spike at tau == 1.0.
    4. Explicit negative unit tests for AUD-02 (extreme imbalance), AUD-03 (buried signal), AUD-05 (sensor isolation), AUD-06 (parity).
    """
    from twin_anomaly_studio.core.faults import build_severity_trajectory
    from twin_anomaly_studio.core.formatting import format_unit_typst
    from twin_anomaly_studio.plants.dc_drive import _parse_external_dc_params
    from twin_anomaly_studio.reporting import _fmt_sci_typst, compile_typst_report

    # 1. _fmt_sci_typst across [1e-4, 1e-3) and adversarial unit escaping
    assert _fmt_sci_typst(0.0005) == "5 times 10^(-4)"
    assert _fmt_sci_typst(6.3e-6) == "6.3 times 10^(-6)"
    assert _fmt_sci_typst(0.00393) == "0.00393"
    esc_u = format_unit_typst("V #panic() [x] /*c*/")
    assert r"\#panic()" in esc_u and r"\[x\]" in esc_u

    # Live Typst compilation with parameter in [1e-4, 1e-3) (previously crashed with ValueError!)
    mid_b_spec = tmp_path / "mid_b_spec.json"
    mid_b_spec.write_text(
        json.dumps({"export_payload": {"kind": "dc_motor", "R": 3.0, "L": 0.001, "k_t": 0.03, "J": 6e-6, "b": 0.0005}}),
        encoding="utf-8",
    )
    rep_mid = generate_scenario(
        plant_type="dc_drive",
        fault=FaultSpec(fault_type=FaultKind.BEARING_WEAR, severity=0.7),
        out_dir=tmp_path / "mid_b_out",
        duration_s=15.0,
        dt_s=0.05,
        spec_path=mid_b_spec,
        generate_pdf=False,
    )
    compile_typst_report(rep_mid, tmp_path / "mid_b_out")
    assert "5 times 10^(-4)" in (tmp_path / "mid_b_out" / "report.typ").read_text(encoding="utf-8")

    # 2. Case B ignores unrelated si_value <= 0 and only counts R_th when BOTH halves are supplied
    parsed = _parse_external_dc_params(
        {
            "component_type": "dc_motor",
            "parameters": [
                {"key": "ambient_temperature", "si_value": -10.0},
                {"key": "zero_offset", "si_value": 0.0},
                {"key": "terminal_resistance", "si_value": 2.5},
                {"symbol": "y_0", "value": -5.0, "unit": "°C"},
            ],
        }
    )
    assert parsed["R_25_ohm"] == pytest.approx(2.5)

    with pytest.raises(ValueError, match="contained 0 recognized"):
        _parse_external_dc_params(
            {
                "component_type": "dc_motor",
                "parameters": [{"key": "thermal_resistance_winding_housing", "si_value": 2.0}],
            }
        )

    # 3. INTERMITTENT profile has NO spurious 1-sample spike at final sample tau == 1.0
    t_int = np.linspace(0.0, 20.0, 401)
    sev_int, _ = build_severity_trajectory(
        t_int, FaultSpec(fault_type=FaultKind.SENSOR_DROPOUT, severity=0.8, onset_fraction=0.5, profile=FaultProfile.INTERMITTENT)
    )
    assert sev_int[-1] == 0.0

    # 4a. Negative AUD-02 (extreme class imbalance < 3% anomaly samples -> FAIL)
    plant = DcDriveTwin()
    b_imb = plant.simulate_pair(
        fault=FaultSpec(fault_type=FaultKind.LOAD_JAM, severity=0.8, onset_fraction=0.9),
        duration_s=20.0,
        dt_s=0.05,
        seed=42,
    )
    b_imb.is_anomaly[:] = 0
    b_imb.is_anomaly[-2:] = 1  # 0.5% anomaly ratio -> AUD-02 FAIL
    _, chks_imb = run_dataset_audit(b_imb, compute_channel_stats(b_imb), parity_ok=True, n_exported_rows=len(b_imb.time_s))
    assert next(c for c in chks_imb if c.check_id == "AUD-02").status == AuditStatus.FAIL

    # 4b. Negative AUD-03 (fault buried in heavy sensor noise -> < 1.5 sigma -> FAIL)
    b_buried = plant.simulate_pair(
        fault=FaultSpec(fault_type=FaultKind.BEARING_WEAR, severity=0.02, onset_fraction=0.4),
        duration_s=20.0,
        dt_s=0.05,
        noise_scale=25.0,
        seed=42,
    )
    _, chks_buried = run_dataset_audit(b_buried, compute_channel_stats(b_buried), parity_ok=True, n_exported_rows=len(b_buried.time_s))
    assert next(c for c in chks_buried if c.check_id == "AUD-03").status == AuditStatus.FAIL

    # 4c. Negative AUD-05 for sensor fault isolation (non-target channel leaked -> FAIL)
    b_iso = plant.simulate_pair(
        fault=FaultSpec(fault_type=FaultKind.SENSOR_DRIFT, severity=0.75, onset_fraction=0.4, target_channel="current_A"),
        duration_s=20.0,
        dt_s=0.05,
        seed=42,
    )
    b_iso.faulted_clean_outputs["speed_rpm"][b_iso.is_anomaly == 1] += 25.0
    _, chks_iso = run_dataset_audit(b_iso, compute_channel_stats(b_iso), parity_ok=True, n_exported_rows=len(b_iso.time_s))
    assert next(c for c in chks_iso if c.check_id == "AUD-05").status == AuditStatus.FAIL

    # 4d. Negative AUD-06 (CSV/Parquet parity mismatch -> FAIL)
    _, chks_par = run_dataset_audit(b_iso, compute_channel_stats(b_iso), parity_ok=False, n_exported_rows=len(b_iso.time_s))
    assert next(c for c in chks_par if c.check_id == "AUD-06").status == AuditStatus.FAIL

    # 5. External spec JSON null / array / empty export_payload & Pint '#' / control-char truncation guards
    for bad_u in ("Ohm#mOhm", "V #panic()", "V#panic()", "Ohm\x00", "mH\n#comment"):
        with pytest.raises(ValueError, match="Forbidden comment or control"):
            _pint_convert(1.0, bad_u, "ohm")

    for plant_slug, payload_txt in (
        ("dc_drive", "null"),
        ("dc_drive", "[]"),
        ("dc_drive", '{"export_payload": {"kind": "dc_motor"}}'),
        ("thermal_chamber", "null"),
        ("thermal_chamber", "[]"),
        ("thermal_chamber", '{"export_payload": {"kind": "pt1"}}'),
    ):
        bad_spec_f = tmp_path / f"bad_{plant_slug}_{abs(hash(payload_txt))}.json"
        bad_spec_f.write_text(payload_txt, encoding="utf-8")
        with pytest.raises(ValueError):
            generate_scenario(
                plant_type=plant_slug,
                fault=FaultSpec(fault_type=FaultKind.WINDING_OVERHEAT, severity=0.7),
                out_dir=tmp_path / f"out_{plant_slug}_{abs(hash(payload_txt))}",
                duration_s=15.0 if plant_slug == "dc_drive" else 60.0,
                dt_s=0.05 if plant_slug == "dc_drive" else 0.5,
                spec_path=bad_spec_f,
                generate_pdf=False,
            )
