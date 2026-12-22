"""Electro-Mechanical-Thermal Permanent-Magnet DC Drive Digital Twin (maxon RE 35 baseline + Pint Phase-1/2 import)."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pint
from scipy.linalg import expm

from twin_anomaly_studio.core.faults import apply_sensor_fault, build_severity_trajectory
from twin_anomaly_studio.core.types import FaultKind, FaultSpec
from twin_anomaly_studio.plants.base import SimulationBundle, validate_simulation_inputs

_UREG = pint.UnitRegistry()

# Case-sensitive datasheet unit mapping (never `.lower()` before lookup: MOhm != mOhm, g*cm^2 supported!)
_PINT_UNIT_MAP: dict[str, str] = {
    "V": "volt",
    "Volt": "volt",
    "volt": "volt",
    "mV": "millivolt",
    "kV": "kilovolt",
    "Ohm": "ohm",
    "ohm": "ohm",
    "mOhm": "milliohm",
    "mohm": "milliohm",
    "kOhm": "kiloohm",
    "kohm": "kiloohm",
    "MOhm": "megaohm",
    "Mohm": "megaohm",
    "H": "henry",
    "mH": "millihenry",
    "uH": "microhenry",
    "nH": "nanohenry",
    "Nm/A": "newton * meter / ampere",
    "N*m/A": "newton * meter / ampere",
    "mNm/A": "millinewton * meter / ampere",
    "mN*m/A": "millinewton * meter / ampere",
    "g*cm^2": "gram * centimeter**2",
    "gcm^2": "gram * centimeter**2",
    "g*cm2": "gram * centimeter**2",
    "gcm2": "gram * centimeter**2",
    "kg*m^2": "kilogram * meter**2",
    "kgm^2": "kilogram * meter**2",
    "K/W": "kelvin / watt",
    "°C/W": "kelvin / watt",
    "N*m*s/rad": "newton * meter * second / radian",
}

# Real maxon RE 35 [273755, 48 V] nominal parameters (from Phase 1 datasheet-to-sim)
DEFAULT_DC_DRIVE_PARAMS: dict[str, float] = {
    "R_25_ohm": 3.09,
    "L_mH": 0.87,
    "k_t_mNm_per_A": 62.2,
    "J_gcm2": 65.0,
    "b_Nms_per_rad": 6.3e-6,
    "R_th_K_per_W": 8.2,  # 2.0 (winding-housing) + 6.2 (housing-ambient) from real maxon datasheet
    "tau_th_s": 18.0,
    "T_ambient_C": 25.0,
    "alpha_Cu_per_K": 0.00393,
    "U_nom_V": 48.0,
}


def _pint_convert(value: float, raw_unit: str, target_unit: str) -> float:
    """Convert `(value, raw_unit)` strictly via Pint while preserving SI prefix case and space products."""
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError(f"Invalid numeric value for Pint conversion: {value!r}")
    if not isinstance(raw_unit, str) or not raw_unit.strip():
        raise ValueError("Unit string must be a non-empty string.")
    if "#" in raw_unit or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_unit):
        raise ValueError(f"Forbidden comment or control character in unit string: {raw_unit!r}")
    u_raw = (
        raw_unit.strip()
        .replace("·", "*")
        .replace("⋅", "*")
        .replace("²", "^2")
        .replace("Ω", "Ohm")
        .replace("Ω", "Ohm")
        .replace("µ", "u")
        .replace("μ", "u")
    )
    u_compact = re.sub(r"\s+", "", u_raw)
    if u_compact in _PINT_UNIT_MAP:
        expr = _PINT_UNIT_MAP[u_compact]
    else:
        # Preserve spaces between unit tokens as multiplication (e.g. "N m s / rad" -> "N*m*s/rad")
        u_spaced = re.sub(r"\s*([*/^()])\s*", r"\1", u_raw)
        u_spaced = re.sub(r"\s+", "*", u_spaced)
        expr = re.sub(r"Ohm\b", "ohm", u_spaced).replace("^", "**")
    return float(_UREG.Quantity(float(value), expr).to(target_unit).magnitude)


def _require_positive(name: str, val: Any) -> float:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Spec parameter '{name}' must be a finite positive number, got {val!r}.")
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"Spec parameter '{name}' must be strictly positive, got {fval}.")
    return fval


def _parse_external_dc_params(spec: dict[str, Any] | None) -> dict[str, float]:
    """Import strictly positive motor parameters from Phase-2 identified_model.json or Phase-1 JSONs."""
    params = dict(DEFAULT_DC_DRIVE_PARAMS)
    if spec is None:
        return params
    if not isinstance(spec, dict):
        raise ValueError("External spec JSON must be a JSON object.")

    # Case A: Phase-2 `sysid-studio` identified_model.json (direct SI `export_payload`)
    ep = spec.get("export_payload")
    if isinstance(ep, dict):
        kind = ep.get("kind")
        if kind and kind != "dc_motor":
            raise ValueError(
                f"Incompatible external spec for 'dc_drive': export_payload.kind='{kind}' (expected 'dc_motor')."
            )
        if kind == "dc_motor":
            matched_a = False
            if "R" in ep:
                params["R_25_ohm"] = _require_positive("R", ep["R"])
                matched_a = True
            if "L" in ep:
                params["L_mH"] = _require_positive("L", ep["L"]) * 1e3
                matched_a = True
            if "k_t" in ep:
                params["k_t_mNm_per_A"] = _require_positive("k_t", ep["k_t"]) * 1e3
                matched_a = True
            if "J" in ep:
                params["J_gcm2"] = _require_positive("J", ep["J"]) * 1e7
                matched_a = True
            if "b" in ep:
                params["b_Nms_per_rad"] = _require_positive("b", ep["b"])
                matched_a = True
            if not matched_a:
                raise ValueError(
                    "External Phase-2 dc_motor export_payload contained 0 recognized parameters (expected R/L/k_t/J/b)."
                )
            return params

    # Reject explicitly non-DC-motor model_type / component_type specs
    declared_type = spec.get("model_type") or spec.get("component_type")
    if declared_type and declared_type != "dc_motor":
        raise ValueError(
            f"Incompatible external spec for 'dc_drive': declared type '{declared_type}' (expected 'dc_motor')."
        )

    # Case B: Phase-1 `audit_report.json` (`parameters[].si_value`) OR Phase-2 `parameters` list (`{symbol, value, unit}`)
    if isinstance(spec.get("parameters"), list):
        r_wh: float | None = None
        r_ha: float | None = None
        matched_any = False
        recognized_keys = {
            "terminal_resistance",
            "terminal_inductance",
            "torque_constant",
            "rotor_inertia",
            "nominal_voltage",
            "thermal_resistance_winding_housing",
            "thermal_resistance_housing_ambient",
        }
        recognized_syms = {"R", "L", "k_t", "J", "b"}
        for item in spec["parameters"]:
            if not isinstance(item, dict):
                continue
            key = item.get("key")
            sym = item.get("symbol")
            if "si_value" in item and key in recognized_keys:
                si_v = _require_positive(str(key), item["si_value"])
                if key == "terminal_resistance":
                    params["R_25_ohm"] = si_v
                    matched_any = True
                elif key == "terminal_inductance":
                    params["L_mH"] = si_v * 1e3
                    matched_any = True
                elif key == "torque_constant":
                    params["k_t_mNm_per_A"] = si_v * 1e3
                    matched_any = True
                elif key == "rotor_inertia":
                    params["J_gcm2"] = si_v * 1e7
                    matched_any = True
                elif key == "nominal_voltage":
                    params["U_nom_V"] = si_v
                    matched_any = True
                elif key == "thermal_resistance_winding_housing":
                    r_wh = si_v
                elif key == "thermal_resistance_housing_ambient":
                    r_ha = si_v
            elif sym in recognized_syms and "value" in item and "unit" in item:
                val = _require_positive(str(sym), item["value"])
                unit = str(item["unit"])
                if sym == "R":
                    params["R_25_ohm"] = _require_positive("R", _pint_convert(val, unit, "ohm"))
                    matched_any = True
                elif sym == "L":
                    params["L_mH"] = _require_positive("L", _pint_convert(val, unit, "millihenry"))
                    matched_any = True
                elif sym == "k_t":
                    params["k_t_mNm_per_A"] = _require_positive("k_t", _pint_convert(val, unit, "millinewton * meter / ampere"))
                    matched_any = True
                elif sym == "J":
                    params["J_gcm2"] = _require_positive("J", _pint_convert(val, unit, "gram * centimeter**2"))
                    matched_any = True
                elif sym == "b":
                    params["b_Nms_per_rad"] = _require_positive("b", _pint_convert(val, unit, "newton * meter * second / radian"))
                    matched_any = True
        if r_wh is not None and r_ha is not None:
            params["R_th_K_per_W"] = r_wh + r_ha
            matched_any = True
        if matched_any:
            return params

    # Case C: Phase-1 `datasheet-to-sim` extracted_spec.json (raw {value, unit} -> strict case-sensitive Pint)
    def get_vu(key: str) -> tuple[float, str] | None:
        item = spec.get(key)
        if item is None:
            return None
        if isinstance(item, dict) and "value" in item and "unit" in item:
            return _require_positive(key, item["value"]), str(item["unit"])
        raise ValueError(f"Invalid external spec entry for '{key}'.")

    matched_c = False
    r_vu = get_vu("terminal_resistance")
    if r_vu:
        params["R_25_ohm"] = _require_positive("R", _pint_convert(r_vu[0], r_vu[1], "ohm"))
        matched_c = True
    l_vu = get_vu("terminal_inductance")
    if l_vu:
        params["L_mH"] = _require_positive("L", _pint_convert(l_vu[0], l_vu[1], "millihenry"))
        matched_c = True
    kt_vu = get_vu("torque_constant")
    if kt_vu:
        params["k_t_mNm_per_A"] = _require_positive("k_t", _pint_convert(kt_vu[0], kt_vu[1], "millinewton * meter / ampere"))
        matched_c = True
    j_vu = get_vu("rotor_inertia")
    if j_vu:
        params["J_gcm2"] = _require_positive("J", _pint_convert(j_vu[0], j_vu[1], "gram * centimeter**2"))
        matched_c = True
    u_vu = get_vu("nominal_voltage")
    if u_vu:
        params["U_nom_V"] = _require_positive("U_nom", _pint_convert(u_vu[0], u_vu[1], "volt"))
        matched_c = True

    r_wh_vu = get_vu("thermal_resistance_winding_housing")
    r_ha_vu = get_vu("thermal_resistance_housing_ambient")
    if r_wh_vu and r_ha_vu:
        params["R_th_K_per_W"] = _require_positive(
            "R_th",
            _pint_convert(r_wh_vu[0], r_wh_vu[1], "kelvin / watt")
            + _pint_convert(r_ha_vu[0], r_ha_vu[1], "kelvin / watt"),
        )
        matched_c = True

    if not matched_c:
        raise ValueError(
            "External spec JSON contained 0 recognized DC-drive parameters "
            "(expected Phase-1 dc_motor spec/audit JSON or Phase-2 dc_motor identified_model.json)."
        )

    return params


def _build_duty_cycle(time_s: np.ndarray, u_nom: float) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic repeating industrial servo duty cycle (voltage + load torque profile)."""
    dur = max(float(time_s[-1] - time_s[0]), 1.0)
    cycle_len = max(10.0, dur / 4.0)
    phase = np.mod(time_s, cycle_len) / cycle_len

    voltage = np.full_like(time_s, u_nom * 0.85, dtype=float)
    voltage[phase < 0.25] = u_nom * 0.65
    voltage[(phase >= 0.25) & (phase < 0.70)] = u_nom * 0.95
    voltage[phase >= 0.70] = u_nom * 0.78

    load_mnm = np.full_like(time_s, 65.0, dtype=float)
    load_mnm[phase < 0.25] = 40.0
    load_mnm[(phase >= 0.25) & (phase < 0.65)] = 95.0
    load_mnm[phase >= 0.65] = 60.0

    return voltage, load_mnm


def _propagate_dc_drive(
    time_s: np.ndarray,
    dt_s: float,
    voltage_v: np.ndarray,
    load_mnm: np.ndarray,
    params: dict[str, float],
    fault: FaultSpec,
    severity_traj: np.ndarray,
) -> dict[str, np.ndarray]:
    """A-stable ZOH electro-mechanical + thermal ODE integrator with broadband RMS vibration-envelope model.

    Note on telemetry bandwidth: At typical PLC/SCADA condition-monitoring rates (e.g. dt = 50 ms / 20 Hz),
    high-frequency raw bearing carrier waves (~360 Hz) exceed Nyquist; therefore `vibration_g` models the
    demodulated broadband RMS vibration envelope (standard industrial IO-Link / 4-20 mA vibration transmitter).
    """
    n = len(time_s)
    R25 = params["R_25_ohm"]
    L = params["L_mH"] * 1e-3
    kt0 = params["k_t_mNm_per_A"] * 1e-3
    J = params["J_gcm2"] * 1e-7
    b0 = params["b_Nms_per_rad"]
    R_th0 = params["R_th_K_per_W"]
    tau_th = params["tau_th_s"]
    C_th = tau_th / max(R_th0, 1e-3)
    T_amb = params["T_ambient_C"]
    alpha_cu = params["alpha_Cu_per_K"]
    omega_nom = max(params["U_nom_V"] / max(kt0, 1e-4), 100.0)

    i_arr = np.empty(n, dtype=float)
    w_arr = np.empty(n, dtype=float)
    T_arr = np.empty(n, dtype=float)
    vib_arr = np.empty(n, dtype=float)

    # Start in warm steady-state operating point (T_w ~ 50 °C) for continuous-production monitoring
    T_w = T_amb + 25.0
    R_init = R25 * (1.0 + alpha_cu * (T_w - 25.0))
    load0 = float(load_mnm[0]) * 1e-3
    u0 = float(voltage_v[0])
    A0 = np.array([[-R_init / L, -kt0 / L], [kt0 / J, -b0 / J]], dtype=float)
    B0 = np.array([[1.0 / L, 0.0], [0.0, -1.0 / J]], dtype=float)
    x = np.linalg.solve(-A0, B0 @ np.array([u0, load0]))

    # Real ZOH matrix cache keyed by rounded effective electromechanical parameters
    zoh_cache: dict[tuple[float, float, float], tuple[np.ndarray, np.ndarray]] = {}
    env_phase = 0.0  # Properly integrated slow load-zone envelope phase (strictly sub-Nyquist!)
    nyquist_hz = 0.5 / max(dt_s, 1e-6)
    f_mod_hz = min(0.65, 0.12 * nyquist_hz)  # Slow sub-Nyquist load-zone modulation of RMS envelope

    for k in range(n):
        sev = float(severity_traj[k])
        u_k = float(voltage_v[k])
        ml_k = float(load_mnm[k]) * 1e-3

        R_th = R_th0
        b_eff = b0
        kt_eff = kt0
        ml_eff = ml_k

        if fault.fault_type == FaultKind.WINDING_OVERHEAT and sev > 0.0:
            # Pure cooling-blockage degradation of thermal resistance R_th (all heating comes strictly from I^2*R(T)!)
            R_th = R_th0 * (1.0 + 2.20 * sev)
        elif fault.fault_type == FaultKind.BEARING_WEAR and sev > 0.0:
            b_eff = b0 * (1.0 + 15.0 * sev)
        elif fault.fault_type == FaultKind.DEMAGNETIZATION and sev > 0.0:
            kt_eff = kt0 * (1.0 - 0.24 * sev)
        elif fault.fault_type == FaultKind.LOAD_JAM and sev > 0.0:
            ml_eff = ml_k + 0.115 * sev

        R_eff = R25 * (1.0 + alpha_cu * (T_w - 25.0))

        i_k = float(x[0])
        w_k = float(x[1])
        rpm_k = w_k * (60.0 / (2.0 * math.pi))
        i_arr[k] = i_k
        w_arr[k] = rpm_k
        T_arr[k] = T_w

        # Honest demodulated broadband RMS vibration envelope (g RMS) — speed-power scaling + sub-Nyquist modulation
        speed_ratio = max(abs(w_k) / omega_nom, 0.0)
        base_vib = 0.14 + 0.045 * (speed_ratio**1.3) + 0.015 * math.sin(env_phase)
        fault_vib = 0.0
        if fault.fault_type == FaultKind.BEARING_WEAR and sev > 0.0:
            # Progressive bearing spalling raises broadband RMS energy proportional to speed & wear severity
            envelope_mod = 0.85 + 0.15 * math.sin(2.0 * env_phase)
            fault_vib = (1.30 * (sev**1.25)) * max(speed_ratio**0.75, 0.25) * envelope_mod
        elif fault.fault_type == FaultKind.LOAD_JAM and sev > 0.0:
            fault_vib = 0.45 * sev
        vib_arr[k] = max(0.0, base_vib + fault_vib)
        env_phase += 2.0 * math.pi * f_mod_hz * dt_s

        if k < n - 1:
            cache_key = (round(R_eff, 4), round(kt_eff, 6), round(b_eff, 8))
            cached = zoh_cache.get(cache_key)
            if cached is None:
                A = np.array([[-R_eff / L, -kt_eff / L], [kt_eff / J, -b_eff / J]], dtype=float)
                B = np.array([[1.0 / L, 0.0], [0.0, -1.0 / J]], dtype=float)
                aug = np.zeros((4, 4), dtype=float)
                aug[:2, :2] = A * dt_s
                aug[:2, 2:] = B * dt_s
                eM = expm(aug)
                Ad, Bd = eM[:2, :2], eM[:2, 2:]
                zoh_cache[cache_key] = (Ad, Bd)
            else:
                Ad, Bd = cached
            x = Ad @ x + Bd @ np.array([u_k, ml_eff])

            # Exact exponential Euler update for thermal winding ODE: C_th dT/dt = I^2 * R(T) - (T - T_amb)/R_th
            p_cu = (i_k * i_k) * R_eff
            t_eq = T_amb + p_cu * R_th
            decay = math.exp(-dt_s / max(C_th * R_th, 1e-3))
            T_w = t_eq + (T_w - t_eq) * decay

    return {
        "speed_rpm": w_arr,
        "current_A": i_arr,
        "winding_temp_C": T_arr,
        "vibration_g": vib_arr,
    }


class DcDriveTwin:
    """Electro-mechanical-thermal DC drive Digital Twin (default: real maxon RE 35 [273755] spec)."""

    plant_type: str = "dc_drive"
    display_name: str = "DC Servo Drive Digital Twin (maxon RE 35)"
    description: str = (
        "Coupled electro-mechanical-thermal PM DC drive with demodulated RMS vibration-envelope sensor; "
        "imports Phase-1 datasheet/audit JSON or Phase-2 sysid JSON via Pint."
    )
    default_sensor_channel: str = "current_A"
    supported_faults: tuple[FaultKind, ...] = (
        FaultKind.HEALTHY,
        FaultKind.WINDING_OVERHEAT,
        FaultKind.BEARING_WEAR,
        FaultKind.DEMAGNETIZATION,
        FaultKind.LOAD_JAM,
        FaultKind.SENSOR_DRIFT,
        FaultKind.SENSOR_DROPOUT,
    )

    def default_parameters(self) -> dict[str, Any]:
        return dict(DEFAULT_DC_DRIVE_PARAMS)

    def simulate_pair(
        self,
        fault: FaultSpec,
        duration_s: float = 60.0,
        dt_s: float = 0.05,
        noise_scale: float = 1.0,
        seed: int = 42,
        external_spec: dict[str, Any] | None = None,
        external_spec_ref: str | None = None,
    ) -> SimulationBundle:
        if fault.fault_type not in self.supported_faults:
            raise ValueError(f"Fault '{fault.fault_type}' is not supported by plant '{self.plant_type}'.")

        params = _parse_external_dc_params(external_spec)
        source_ref = external_spec_ref or "maxon RE 35 [273755, 48 V] nominal baseline"

        n_samples = validate_simulation_inputs(duration_s, dt_s, noise_scale)
        time_s = np.arange(n_samples, dtype=float) * dt_s
        voltage_v, load_mnm = _build_duty_cycle(time_s, params["U_nom_V"])

        zero_fault = FaultSpec(fault_type=FaultKind.HEALTHY, severity=0.0, onset_fraction=fault.onset_fraction)
        zero_sev = np.zeros_like(time_s)
        sev_traj, onset_s = build_severity_trajectory(time_s, fault)

        healthy_clean = _propagate_dc_drive(time_s, dt_s, voltage_v, load_mnm, params, zero_fault, zero_sev)
        if fault.fault_type in (FaultKind.SENSOR_DRIFT, FaultKind.SENSOR_DROPOUT):
            faulted_clean = {k: v.copy() for k, v in healthy_clean.items()}
        else:
            faulted_clean = _propagate_dc_drive(time_s, dt_s, voltage_v, load_mnm, params, fault, sev_traj)

        # Spawn TWO independent deterministic RNG substreams so Healthy and Faulted have independent sensor noise!
        ss_h, ss_f = np.random.SeedSequence(seed).spawn(2)
        rng_h = np.random.default_rng(ss_h)
        rng_f = np.random.default_rng(ss_f)

        noise_sigmas = {
            "speed_rpm": 12.0 * noise_scale,
            "current_A": 0.022 * noise_scale,
            "winding_temp_C": 0.18 * noise_scale,
            "vibration_g": 0.028 * noise_scale,
        }
        healthy_noisy: dict[str, np.ndarray] = {}
        faulted_noisy: dict[str, np.ndarray] = {}
        for ch, sigma in noise_sigmas.items():
            healthy_noisy[ch] = healthy_clean[ch] + rng_h.normal(0.0, sigma, size=n_samples)
            faulted_noisy[ch] = faulted_clean[ch] + rng_f.normal(0.0, sigma, size=n_samples)

        # Inject sensor-layer anomalies AFTER measurement noise (and label ONLY actually corrupted samples!)
        resolved_fault = fault
        is_anomaly = (sev_traj > 1e-6).astype(int)
        if fault.fault_type in (FaultKind.SENSOR_DRIFT, FaultKind.SENSOR_DROPOUT):
            target_ch = fault.target_channel or self.default_sensor_channel
            if target_ch not in faulted_noisy:
                avail = ", ".join(faulted_noisy)
                raise KeyError(f"Target sensor channel '{target_ch}' not found. Available: {avail}")
            resolved_fault = fault.model_copy(update={"target_channel": target_ch})
            span = max(
                float(np.ptp(healthy_clean[target_ch])),
                float(np.mean(np.abs(healthy_clean[target_ch]))) * 0.5,
                noise_sigmas[target_ch] * 25.0,
            )
            faulted_clean[target_ch], corrupted_mask = apply_sensor_fault(
                faulted_clean[target_ch], sev_traj, resolved_fault, span
            )
            faulted_noisy[target_ch], _ = apply_sensor_fault(
                faulted_noisy[target_ch], sev_traj, resolved_fault, span
            )
            if fault.fault_type == FaultKind.SENSOR_DROPOUT:
                sev_traj = np.where(corrupted_mask, sev_traj, 0.0)
                is_anomaly = corrupted_mask.astype(int)

        return SimulationBundle(
            plant_type=self.plant_type,
            plant_display_name=self.display_name,
            plant_source_ref=source_ref,
            time_s=time_s,
            dt_s=dt_s,
            fault=resolved_fault,
            fault_onset_s=onset_s,
            severity_traj=sev_traj,
            is_anomaly=is_anomaly,
            inputs={"voltage_V": voltage_v, "load_torque_mNm": load_mnm},
            healthy_outputs=healthy_noisy,
            faulted_outputs=faulted_noisy,
            healthy_clean_outputs=healthy_clean,
            faulted_clean_outputs=faulted_clean,
            plot_channels=["speed_rpm", "current_A", "winding_temp_C", "vibration_g"],
            plant_parameters=params,
        )
