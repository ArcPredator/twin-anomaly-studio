"""Fault progression curves, sensor anomaly injectors, and machine-readable fault catalog."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from twin_anomaly_studio.core.types import FaultKind, FaultProfile, FaultSpec


@dataclass(frozen=True)
class FaultCatalogEntry:
    kind: FaultKind
    category: str  # "nominal" | "physical_plant" | "sensor_daq"
    display_name: str
    supported_plants: tuple[str, ...]
    physical_mechanism: str
    primary_signatures: tuple[str, ...]


FAULT_CATALOG: dict[FaultKind, FaultCatalogEntry] = {
    FaultKind.HEALTHY: FaultCatalogEntry(
        kind=FaultKind.HEALTHY,
        category="nominal",
        display_name="Healthy Nominal Operation",
        supported_plants=("dc_drive", "thermal_chamber"),
        physical_mechanism="Baseline nominal operation without physical degradation or sensor defects.",
        primary_signatures=("Nominal telemetry within Gaussian sensor noise bounds",),
    ),
    FaultKind.WINDING_OVERHEAT: FaultCatalogEntry(
        kind=FaultKind.WINDING_OVERHEAT,
        category="physical_plant",
        display_name="Winding Overheat / Cooling Degradation",
        supported_plants=("dc_drive", "thermal_chamber"),
        physical_mechanism=(
            "Blocked airflow / degraded thermal resistance R_th causes winding or chamber temperature rise; "
            "for DC drives, copper resistance rises via R(T) = R_25 * [1 + alpha_Cu * (T - 25)]."
        ),
        primary_signatures=("winding_temp_C / chamber_temp_C rise", "speed droop under load"),
    ),
    FaultKind.BEARING_WEAR: FaultCatalogEntry(
        kind=FaultKind.BEARING_WEAR,
        category="physical_plant",
        display_name="Progressive Bearing Wear",
        supported_plants=("dc_drive",),
        physical_mechanism=(
            "Lubrication breakdown increases viscous friction b(t) and elevates the demodulated "
            "broadband RMS vibration envelope (SCADA/IO-Link condition-monitoring transmitter model)."
        ),
        primary_signatures=("vibration_g RMS envelope rise", "current_A rise", "secondary winding heating"),
    ),
    FaultKind.DEMAGNETIZATION: FaultCatalogEntry(
        kind=FaultKind.DEMAGNETIZATION,
        category="physical_plant",
        display_name="Permanent-Magnet Partial Demagnetization",
        supported_plants=("dc_drive",),
        physical_mechanism=(
            "Thermal or demagnetizing stress lowers torque and back-EMF constant k_t = k_e consistently, "
            "requiring higher current for the same torque while raising unloaded speed."
        ),
        primary_signatures=("current_A rise under load", "speed_rpm increase at low load"),
    ),
    FaultKind.LOAD_JAM: FaultCatalogEntry(
        kind=FaultKind.LOAD_JAM,
        category="physical_plant",
        display_name="Mechanical Load Jam / Torque Spike",
        supported_plants=("dc_drive",),
        physical_mechanism=(
            "Sudden mechanical binding injects excess opposing torque Delta M_L, causing immediate "
            "overcurrent spike, sharp speed drop, and rapid Joule heating."
        ),
        primary_signatures=("current_A overcurrent surge", "sharp speed_rpm drop", "vibration_g rise"),
    ),
    FaultKind.SENSOR_DRIFT: FaultCatalogEntry(
        kind=FaultKind.SENSOR_DRIFT,
        category="sensor_daq",
        display_name="Sensor Calibration Drift",
        supported_plants=("dc_drive", "thermal_chamber"),
        physical_mechanism=(
            "Additive calibration offset drifts smoothly on one sensor channel while physically coupled "
            "channels remain nominal (enables distinguishing sensor faults from real plant faults)."
        ),
        primary_signatures=("single-channel bias shift", "cross-channel physical inconsistency"),
    ),
    FaultKind.SENSOR_DROPOUT: FaultCatalogEntry(
        kind=FaultKind.SENSOR_DROPOUT,
        category="sensor_daq",
        display_name="Intermittent Sensor Dropout / Freeze",
        supported_plants=("dc_drive", "thermal_chamber"),
        physical_mechanism=(
            "Loose connector or ADC glitch induces periodic zero-dropouts and stuck-at-last-value "
            "freeze windows on the target telemetry channel."
        ),
        primary_signatures=("intermittent zero / frozen telemetry windows", "sharp transient discontinuities"),
    ),
}


def build_severity_trajectory(
    time_s: np.ndarray,
    fault: FaultSpec,
) -> tuple[np.ndarray, float]:
    """Build deterministic ground-truth severity trajectory s(t) in [0, 1] with exact causality s(t<onset)=0."""
    t0 = float(time_s[0])
    t_end = float(time_s[-1])
    onset_s = t0 + (t_end - t0) * fault.onset_fraction

    if fault.fault_type == FaultKind.HEALTHY or fault.severity <= 0.0:
        return np.zeros_like(time_s, dtype=float), onset_s

    s = np.zeros_like(time_s, dtype=float)
    mask = time_s >= onset_s
    if not np.any(mask):
        return s, onset_s

    tau = (time_s[mask] - onset_s) / max(t_end - onset_s, 1e-9)  # normalized [0, 1] post-onset

    if fault.profile == FaultProfile.STEP:
        raw = np.ones_like(tau)
    elif fault.profile == FaultProfile.RAMP:
        # Reach full severity over 65% of the post-onset window, then sustain
        raw = np.clip(tau / 0.65, 0.0, 1.0)
    elif fault.profile == FaultProfile.EXPONENTIAL:
        # Smooth accelerating wear (classic Remaining-Useful-Life / RUL curve)
        raw = (np.exp(3.2 * tau) - 1.0) / (np.exp(3.2) - 1.0)
    elif fault.profile == FaultProfile.INTERMITTENT:
        # Deterministic bursts: active during 48% duty-cycle windows (exclude final-sample tau == 1.0 spike)
        phase = np.mod(tau * 5.0, 1.0)
        raw = np.where((phase < 0.48) & (tau < 1.0), 1.0, 0.0)
    else:
        raw = np.ones_like(tau)

    s[mask] = np.clip(raw * fault.severity, 0.0, 1.0)
    return s, onset_s


def apply_sensor_fault(
    signal: np.ndarray,
    severity_traj: np.ndarray,
    fault: FaultSpec,
    nominal_span: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply sensor_drift or sensor_dropout strictly where severity_traj > 0.

    Returns `(corrupted_signal, corrupted_mask)` where `corrupted_mask` is the exact
    boolean mask of samples actually modified by the sensor fault (prevents mislabeling
    untouched samples between dropout bursts as anomalies).
    """
    out = signal.copy()
    corrupted_mask = np.zeros_like(severity_traj, dtype=bool)

    if fault.fault_type == FaultKind.SENSOR_DRIFT:
        # Up to +30% of channel span drift at severity=1.0
        drift_amp = 0.30 * max(nominal_span, 1e-6)
        out = out + drift_amp * severity_traj
        corrupted_mask = severity_traj > 1e-6
        return out, corrupted_mask

    if fault.fault_type == FaultKind.SENSOR_DROPOUT:
        active_idx = np.flatnonzero(severity_traj > 0.0)
        if len(active_idx) == 0:
            return out, corrupted_mask

        # If profile is already INTERMITTENT, corrupt each contiguous burst cleanly (no double-chopping!).
        # Otherwise carve deterministic alternating zero-dropout & freeze-hold bursts across active_idx.
        segments: list[np.ndarray] = []
        if fault.profile == FaultProfile.INTERMITTENT:
            splits = np.where(np.diff(active_idx) > 1)[0] + 1
            segments = list(np.split(active_idx, splits))
        else:
            burst_period = max(20, len(active_idx) // 5)
            burst_len = max(4, int(round(burst_period * (0.22 + 0.28 * fault.severity))))
            start_rel = 0
            while start_rel < len(active_idx):
                seg = active_idx[start_rel : min(start_rel + burst_len, len(active_idx))]
                if len(seg) > 0:
                    segments.append(seg)
                start_rel += burst_period

        for toggle, seg in enumerate(segments):
            if len(seg) == 0:
                continue
            corrupted_mask[seg] = True
            if toggle % 2 == 0:
                # Zero-dropout (broken wire / open circuit)
                out[seg] = 0.0
            else:
                # Stuck-at-last-valid-sample (read from uncorrupted input signal so bursts never chain 0.0)
                ref_idx = max(0, int(seg[0]) - 1)
                out[seg] = float(signal[ref_idx])
        return out, corrupted_mask

    return out, corrupted_mask
