"""Industrial Thermal Process Chamber Digital Twin (PT1 thermal plant + cooling/sensor faults)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from twin_anomaly_studio.core.faults import apply_sensor_fault, build_severity_trajectory
from twin_anomaly_studio.core.types import FaultKind, FaultSpec
from twin_anomaly_studio.plants.base import SimulationBundle, validate_simulation_inputs

DEFAULT_THERMAL_PARAMS: dict[str, float] = {
    "K_C_per_W": 2.8,
    "tau_s": 42.0,
    "T_ambient_C": 22.0,
    "heater_voltage_V": 230.0,
}


def _propagate_thermal(
    time_s: np.ndarray,
    dt_s: float,
    power_w: np.ndarray,
    params: dict[str, float],
    fault: FaultSpec,
    severity_traj: np.ndarray,
) -> dict[str, np.ndarray]:
    n = len(time_s)
    K0 = params["K_C_per_W"]
    tau0 = params["tau_s"]
    T_amb = params["T_ambient_C"]
    u_mains = params["heater_voltage_V"]

    temp = np.empty(n, dtype=float)
    h_curr = np.empty(n, dtype=float)
    T = T_amb + K0 * float(power_w[0]) * 0.75

    for k in range(n):
        sev = float(severity_traj[k])
        p_k = float(power_w[k])

        K_eff = K0
        tau_eff = tau0
        if fault.fault_type == FaultKind.WINDING_OVERHEAT and sev > 0.0:
            # Blocked exhaust / cooling failure raises effective thermal gain K and slows cooling
            K_eff = K0 * (1.0 + 0.45 * sev)
            tau_eff = tau0 * (1.0 + 0.35 * sev)

        temp[k] = T
        h_curr[k] = p_k / max(u_mains, 1.0)

        if k < n - 1:
            t_eq = T_amb + K_eff * p_k
            decay = math.exp(-dt_s / max(tau_eff, 1e-3))
            T = t_eq + (T - t_eq) * decay

    return {"chamber_temp_C": temp, "heater_current_A": h_curr}


class ThermalChamberTwin:
    """First-order industrial thermal oven / curing chamber Digital Twin."""

    plant_type: str = "thermal_chamber"
    display_name: str = "Industrial Thermal Process Chamber (PT1)"
    description: str = (
        "First-order thermal curing/heating chamber with cooling-blockage and sensor drift/dropout faults."
    )
    default_sensor_channel: str = "chamber_temp_C"
    supported_faults: tuple[FaultKind, ...] = (
        FaultKind.HEALTHY,
        FaultKind.WINDING_OVERHEAT,
        FaultKind.SENSOR_DRIFT,
        FaultKind.SENSOR_DROPOUT,
    )

    def default_parameters(self) -> dict[str, Any]:
        return dict(DEFAULT_THERMAL_PARAMS)

    def simulate_pair(
        self,
        fault: FaultSpec,
        duration_s: float = 360.0,
        dt_s: float = 0.5,
        noise_scale: float = 1.0,
        seed: int = 42,
        external_spec: dict[str, Any] | None = None,
        external_spec_ref: str | None = None,
    ) -> SimulationBundle:
        if fault.fault_type not in self.supported_faults:
            raise ValueError(f"Fault '{fault.fault_type}' is not supported by plant '{self.plant_type}'.")

        params = dict(DEFAULT_THERMAL_PARAMS)
        if external_spec is not None:
            if not isinstance(external_spec, dict):
                raise ValueError("External spec JSON must be a JSON object.")
            ep = external_spec.get("export_payload")
            if not isinstance(ep, dict) or ep.get("kind") != "pt1":
                raise ValueError(
                    "Incompatible external spec for 'thermal_chamber': expected Phase-2 PT1 "
                    "identified_model.json with export_payload.kind == 'pt1'."
                )
            matched_ep = False
            for src_k, dst_k, must_pos in (
                ("K", "K_C_per_W", True),
                ("tau", "tau_s", True),
                ("y0", "T_ambient_C", False),
            ):
                if src_k in ep:
                    v = ep[src_k]
                    if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                        raise ValueError(f"Invalid thermal spec parameter '{src_k}': {v!r}.")
                    fv = float(v)
                    if must_pos and fv <= 0.0:
                        raise ValueError(f"Thermal spec parameter '{src_k}' must be strictly positive, got {fv}.")
                    params[dst_k] = fv
                    matched_ep = True
            if not matched_ep:
                raise ValueError(
                    "External Phase-2 PT1 export_payload contained 0 recognized parameters (expected K/tau/y0)."
                )

        source_ref = external_spec_ref or "Nominal PT1 thermal chamber (K=2.8 °C/W, τ=42 s)"

        n_samples = validate_simulation_inputs(duration_s, dt_s, noise_scale)
        time_s = np.arange(n_samples, dtype=float) * dt_s

        # Multi-step heater power setpoint profile
        phase = np.mod(time_s, max(60.0, duration_s / 3.0)) / max(60.0, duration_s / 3.0)
        power_w = np.where(phase < 0.45, 22.0, np.where(phase < 0.78, 12.0, 26.0))
        ambient_c = np.full_like(time_s, params["T_ambient_C"])

        zero_fault = FaultSpec(fault_type=FaultKind.HEALTHY, severity=0.0, onset_fraction=fault.onset_fraction)
        zero_sev = np.zeros_like(time_s)
        sev_traj, onset_s = build_severity_trajectory(time_s, fault)

        healthy_clean = _propagate_thermal(time_s, dt_s, power_w, params, zero_fault, zero_sev)
        if fault.fault_type in (FaultKind.SENSOR_DRIFT, FaultKind.SENSOR_DROPOUT):
            faulted_clean = {k: v.copy() for k, v in healthy_clean.items()}
        else:
            faulted_clean = _propagate_thermal(time_s, dt_s, power_w, params, fault, sev_traj)

        ss_h, ss_f = np.random.SeedSequence(seed).spawn(2)
        rng_h = np.random.default_rng(ss_h)
        rng_f = np.random.default_rng(ss_f)
        sigmas = {"chamber_temp_C": 0.30 * noise_scale, "heater_current_A": 0.002 * noise_scale}
        healthy_noisy: dict[str, np.ndarray] = {}
        faulted_noisy: dict[str, np.ndarray] = {}
        for ch, sig in sigmas.items():
            healthy_noisy[ch] = healthy_clean[ch] + rng_h.normal(0.0, sig, size=n_samples)
            faulted_noisy[ch] = faulted_clean[ch] + rng_f.normal(0.0, sig, size=n_samples)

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
                sigmas[target_ch] * 25.0,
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
            inputs={"power_W": power_w, "ambient_C": ambient_c},
            healthy_outputs=healthy_noisy,
            faulted_outputs=faulted_noisy,
            healthy_clean_outputs=healthy_clean,
            faulted_clean_outputs=faulted_clean,
            plot_channels=["chamber_temp_C", "heater_current_A"],
            plant_parameters=params,
        )
