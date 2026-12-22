"""Deterministic 6-point Physical Consistency, Causality, SNR Separability, and ML Dataset Quality Audit."""

from __future__ import annotations

import math

import numpy as np

from twin_anomaly_studio.core.formatting import get_channel_meta
from twin_anomaly_studio.core.types import AuditCheck, AuditStatus, ChannelEffectStat, FaultKind
from twin_anomaly_studio.plants.base import SimulationBundle


def _estimate_noise_sigma(arr: np.ndarray) -> float:
    """Robustly estimate high-frequency white sensor noise sigma via MAD of first differences."""
    if len(arr) < 4:
        return 1e-6
    d1 = np.diff(arr)
    mad = float(np.median(np.abs(d1 - np.median(d1))))
    return max(mad / 0.6745 / math.sqrt(2.0), 1e-6)


def compute_channel_stats(bundle: SimulationBundle) -> list[ChannelEffectStat]:
    """Compute per-channel textbook Cohen's d and noise-debiased RMS SNR shift metrics."""
    active_mask = bundle.is_anomaly == 1
    eval_mask = active_mask if np.any(active_mask) else np.ones_like(bundle.time_s, dtype=bool)
    pre_mask = bundle.time_s < bundle.fault_onset_s

    stats: list[ChannelEffectStat] = []
    for ch, f_arr in bundle.faulted_outputs.items():
        h_arr = bundle.healthy_outputs[ch]
        label, unit = get_channel_meta(ch)
        h_seg = h_arr[eval_mask]
        f_seg = f_arr[eval_mask]
        delta = f_seg - h_seg

        h_mean = float(np.mean(h_seg))
        h_std = float(np.std(h_seg, ddof=1)) if len(h_seg) > 1 else 0.0
        f_mean = float(np.mean(f_seg))
        f_std = float(np.std(f_seg, ddof=1)) if len(f_seg) > 1 else 0.0
        peak_abs = float(np.max(np.abs(delta)))

        # Sensor noise floor sigma estimated from healthy pre-onset telemetry (immune to duty-cycle steps)
        ref_h = h_arr[pre_mask] if int(np.sum(pre_mask)) > 10 else h_arr
        noise_sigma = _estimate_noise_sigma(ref_h)

        # Noise-debiased excess RMS SNR shift: for independent healthy & faulted noise, E[(n_f - n_h)^2] = 2 * sigma^2
        # Check whether pre-onset noise appears paired or independent to avoid over-debiasing noise_scale=0 runs
        if int(np.sum(pre_mask)) > 10:
            pre_diff = f_arr[pre_mask] - h_arr[pre_mask]
            diff_noise_sigma = _estimate_noise_sigma(pre_diff)
            baseline_mse = diff_noise_sigma**2
        else:
            baseline_mse = 2.0 * (noise_sigma**2)

        mse_delta = float(np.mean(delta**2))
        excess_rms = math.sqrt(max(mse_delta - baseline_mse, 0.0))
        snr_shift = excess_rms / noise_sigma

        # Pure textbook Cohen's d = (mu_fault - mu_healthy) / s_pooled (never substituted by RMS!)
        pooled_sd = max(math.sqrt(0.5 * (h_std**2 + f_std**2)), 1e-9)
        cohens_d = (f_mean - h_mean) / pooled_sd
        cohens_d_rounded = 0.0 if abs(cohens_d) < 0.005 else round(cohens_d, 2)

        stats.append(
            ChannelEffectStat(
                channel=ch,
                display_label=label,
                unit=unit,
                healthy_mean=float(f"{h_mean:.5g}"),
                healthy_std=float(f"{h_std:.4g}"),
                fault_mean=float(f"{f_mean:.5g}"),
                fault_std=float(f"{f_std:.4g}"),
                peak_abs_delta=float(f"{peak_abs:.4g}"),
                cohens_d=cohens_d_rounded,
                snr_shift_sigma=round(snr_shift, 2),
            )
        )
    return stats


def run_dataset_audit(
    bundle: SimulationBundle,
    channel_stats: list[ChannelEffectStat],
    parity_ok: bool,
    n_exported_rows: int,
) -> tuple[AuditStatus, list[AuditCheck]]:
    """Run deterministic 6-point engineering & ML quality audit on a generated synthetic dataset."""
    checks: list[AuditCheck] = []
    is_healthy_run = bundle.fault.fault_type == FaultKind.HEALTHY or bundle.fault.severity <= 0.0

    # AUD-01: Physical & Numerical Integrity (finite values, bounded physical states)
    all_finite = all(np.all(np.isfinite(a)) for a in bundle.faulted_outputs.values())
    max_temp = max(
        (float(np.max(bundle.faulted_outputs[c])) for c in ("winding_temp_C", "chamber_temp_C") if c in bundle.faulted_outputs),
        default=25.0,
    )
    if all_finite and max_temp < 260.0:
        s1 = AuditStatus.PASS
        n1 = "All telemetry channels are finite and within physically plausible operating bounds."
    elif all_finite:
        s1 = AuditStatus.WARN
        n1 = f"Extreme thermal excursion ({max_temp:.1f} °C); verify severity bounds for target hardware."
    else:
        s1 = AuditStatus.FAIL
        n1 = "Non-finite NaN/Inf detected in simulated telemetry — solver instability!"
    checks.append(
        AuditCheck(
            check_id="AUD-01",
            name="Physical & Numerical Integrity",
            criterion="All finite & T < 260 °C",
            observed=f"finite={all_finite}, T_max = {max_temp:.1f}\u00a0°C",
            status=s1,
            notes=n1,
        )
    )

    # AUD-02: ML Class Balance / Anomaly Ratio
    ratio_pct = 100.0 * float(np.mean(bundle.is_anomaly))
    if is_healthy_run:
        s2 = AuditStatus.PASS if ratio_pct == 0.0 else AuditStatus.FAIL
        n2 = "Nominal baseline run contains 0% anomaly labels as expected."
    elif 10.0 <= ratio_pct <= 70.0:
        s2 = AuditStatus.PASS
        n2 = "Healthy-to-anomaly sample ratio is well balanced for ML training & threshold calibration."
    elif 3.0 <= ratio_pct < 10.0 or 70.0 < ratio_pct <= 90.0:
        s2 = AuditStatus.WARN
        n2 = "Skewed class balance; adjust onset fraction if balanced windowing is needed."
    else:
        s2 = AuditStatus.FAIL
        n2 = "Extreme class imbalance (< 3% or > 90% anomaly samples)."
    checks.append(
        AuditCheck(
            check_id="AUD-02",
            name="ML Class Balance (%)",
            criterion="10–70% PASS (0% for healthy)",
            observed=f"{ratio_pct:.1f}% ({int(np.sum(bundle.is_anomaly))}/{len(bundle.time_s)})",
            status=s2,
            notes=n2,
        )
    )

    # AUD-03: Fault-to-Noise Separability (Noise-debiased RMS SNR shift across telemetry channels)
    best_stat = max(channel_stats, key=lambda c: c.snr_shift_sigma)
    max_abs_d = max((abs(c.cohens_d) for c in channel_stats), default=0.0)
    if is_healthy_run:
        s3 = AuditStatus.PASS if (best_stat.snr_shift_sigma < 1.0 and max_abs_d < 0.25) else AuditStatus.FAIL
        n3 = (
            "Healthy baseline parity confirmed under independent sensor noise substreams."
            if s3 == AuditStatus.PASS
            else f"Unexpected baseline shift in healthy run ({best_stat.snr_shift_sigma:.2f} σ)!"
        )
    elif best_stat.snr_shift_sigma >= 3.0:
        s3 = AuditStatus.PASS
        n3 = f"Strong fault signature on {best_stat.display_label} (clearly separable above sensor noise)."
    elif best_stat.snr_shift_sigma >= 1.5:
        s3 = AuditStatus.WARN
        n3 = f"Subtle fault signature ({best_stat.snr_shift_sigma:.1f} σ); suitable for hard-detection stress tests."
    else:
        s3 = AuditStatus.FAIL
        n3 = "Fault signal buried in measurement noise (< 1.5 σ); increase severity or reduce noise scale."
    checks.append(
        AuditCheck(
            check_id="AUD-03",
            name="Signal-to-Noise Separability",
            criterion=">= 3.0 σ PASS | >= 1.5 σ WARN",
            observed=f"{best_stat.snr_shift_sigma:.2f} σ ({best_stat.display_label})",
            status=s3,
            notes=n3,
        )
    )

    # AUD-04: Pre-Onset Temporal Causality (Non-Circular: Clean ODE Check + Noisy Statistical Parity Check)
    pre_mask = bundle.time_s < bundle.fault_onset_s
    n_pre = int(np.sum(pre_mask))
    max_clean_pre_leak = 0.0
    max_noisy_pre_z = 0.0
    has_clean = bool(bundle.healthy_clean_outputs and bundle.faulted_clean_outputs)

    if n_pre > 0:
        if has_clean:
            for ch, f_clean in bundle.faulted_clean_outputs.items():
                h_clean = bundle.healthy_clean_outputs[ch]
                max_clean_pre_leak = max(max_clean_pre_leak, float(np.max(np.abs(f_clean[pre_mask] - h_clean[pre_mask]))))
        for ch, f_arr in bundle.faulted_outputs.items():
            h_arr = bundle.healthy_outputs[ch]
            diff_pre = f_arr[pre_mask] - h_arr[pre_mask]
            sigma_h = _estimate_noise_sigma(h_arr[pre_mask]) if n_pre > 10 else _estimate_noise_sigma(h_arr)
            # Check both mean-shift z-stat and peak outlier z-stat on exported noisy pre-onset telemetry
            if sigma_h <= 1e-5:
                # Zero-noise simulation: exact deterministic check on exported outputs
                max_clean_pre_leak = max(max_clean_pre_leak, float(np.max(np.abs(diff_pre))))
            else:
                se_diff = math.sqrt(2.0) * sigma_h / math.sqrt(max(n_pre, 1))
                mean_z = abs(float(np.mean(diff_pre))) / max(se_diff, 1e-9)
                rms_excess = math.sqrt(max(float(np.mean(diff_pre**2)) - 2.0 * (sigma_h**2), 0.0)) / sigma_h
                max_noisy_pre_z = max(max_noisy_pre_z, mean_z, rms_excess * 2.0)

    causal_ok = (max_clean_pre_leak <= 1e-12) and (max_noisy_pre_z <= 4.5)
    if causal_ok:
        s4 = AuditStatus.PASS
        n4 = "Strictly causal: zero clean ODE pre-onset leakage and statistically matched independent pre-onset noise."
    else:
        s4 = AuditStatus.FAIL
        n4 = (
            f"Pre-onset causality violation detected "
            f"(clean |Δ| = {max_clean_pre_leak:.3g}, noisy z = {max_noisy_pre_z:.2f})!"
        )
    checks.append(
        AuditCheck(
            check_id="AUD-04",
            name="Pre-Onset Causality (No Leakage)",
            criterion="clean |Δ| == 0 & noisy z <= 4.5",
            observed=f"clean |Δ| = {max_clean_pre_leak:.2g}, z = {max_noisy_pre_z:.2f}",
            status=s4,
            notes=n4,
        )
    )

    # AUD-05: Cross-Channel Physics Consistency
    stat_by_ch = {c.channel: c for c in channel_stats}
    ft = bundle.fault.fault_type
    if is_healthy_run:
        s5, obs5, n5 = AuditStatus.PASS, "Nominal baseline", "Healthy run satisfies nominal physical invariants."
    elif ft == FaultKind.BEARING_WEAR:
        v_ok = stat_by_ch["vibration_g"].fault_mean > stat_by_ch["vibration_g"].healthy_mean
        i_ok = stat_by_ch["current_A"].fault_mean > stat_by_ch["current_A"].healthy_mean
        s5 = AuditStatus.PASS if (v_ok and i_ok) else AuditStatus.FAIL
        obs5 = (
            f"Δvib = {stat_by_ch['vibration_g'].fault_mean - stat_by_ch['vibration_g'].healthy_mean:+.2f}\u00a0g, "
            f"Δi = {stat_by_ch['current_A'].fault_mean - stat_by_ch['current_A'].healthy_mean:+.2f}\u00a0A"
        )
        n5 = (
            "Coupled bearing friction and demodulated RMS vibration envelope both increased consistently."
            if s5 == AuditStatus.PASS
            else "Inconsistent bearing wear coupling!"
        )
    elif ft == FaultKind.WINDING_OVERHEAT:
        t_ch = "winding_temp_C" if "winding_temp_C" in stat_by_ch else "chamber_temp_C"
        dt_val = stat_by_ch[t_ch].fault_mean - stat_by_ch[t_ch].healthy_mean
        if "speed_rpm" in stat_by_ch:
            dn_val = stat_by_ch["speed_rpm"].fault_mean - stat_by_ch["speed_rpm"].healthy_mean
            ok = (dt_val > 1.0) and (dn_val < -0.5)
            s5 = AuditStatus.PASS if ok else AuditStatus.FAIL
            obs5 = f"ΔT = {dt_val:+.2f}\u00a0°C, Δn = {dn_val:+.1f}\u00a0rpm"
            n5 = (
                "Pure I²R(T) thermal rise and coupled hot-resistance speed droop match energy balance."
                if s5 == AuditStatus.PASS
                else "Inconsistent electro-thermal overheat response (missing thermal rise or speed droop)!"
            )
        else:
            s5 = AuditStatus.PASS if dt_val > 1.0 else AuditStatus.FAIL
            obs5 = f"ΔT = {dt_val:+.2f}\u00a0°C"
            n5 = (
                "Thermal chamber temperature excursion matches degraded heat rejection."
                if s5 == AuditStatus.PASS
                else "Missing thermal excursion for overheat fault!"
            )
    elif ft == FaultKind.DEMAGNETIZATION:
        di = stat_by_ch["current_A"].fault_mean - stat_by_ch["current_A"].healthy_mean
        dn = stat_by_ch["speed_rpm"].fault_mean - stat_by_ch["speed_rpm"].healthy_mean
        obs5 = f"Δi = {di:+.2f}\u00a0A, Δn = {dn:+.0f}\u00a0rpm"
        if di > 0.05 and dn > 50.0:
            s5 = AuditStatus.PASS
            n5 = "Reduced k_t = k_e raises both load current and speed consistently."
        elif di > 0.0 and dn > 0.0:
            s5 = AuditStatus.WARN
            n5 = "Expected demagnetization signs observed, but magnitude is weak at current severity/load."
        else:
            s5 = AuditStatus.FAIL
            n5 = "Physical sign violation for demagnetization (expected Δi > 0 and Δn > 0)!"
    elif ft == FaultKind.LOAD_JAM:
        di = stat_by_ch["current_A"].fault_mean - stat_by_ch["current_A"].healthy_mean
        dn = stat_by_ch["speed_rpm"].fault_mean - stat_by_ch["speed_rpm"].healthy_mean
        i_snr = stat_by_ch["current_A"].snr_shift_sigma
        n_snr = stat_by_ch["speed_rpm"].snr_shift_sigma
        obs5 = f"Δi = {di:+.2f}\u00a0A, Δn = {dn:+.0f}\u00a0rpm"
        if di > 0.0 and dn < 0.0 and i_snr >= 2.0 and n_snr >= 2.0:
            s5 = AuditStatus.PASS
            n5 = "Load spike produces physically consistent overcurrent surge and speed drop."
        else:
            s5 = AuditStatus.FAIL
            n5 = "Inconsistent load-jam signature (expected Δi > 0 and Δn < 0 above noise floor)!"
    else:
        # Sensor faults: ONLY target channel should deviate; coupled physical plant channels must remain unaffected!
        target_ch = bundle.fault.target_channel or next(iter(stat_by_ch))
        target_lbl, _ = get_channel_meta(target_ch)
        other_clean_max = 0.0
        if has_clean:
            other_clean_max = max(
                (
                    float(np.max(np.abs(bundle.faulted_clean_outputs[ch] - bundle.healthy_clean_outputs[ch])))
                    for ch in bundle.faulted_clean_outputs
                    if ch != target_ch
                ),
                default=0.0,
            )
        other_snr_max = max((c.snr_shift_sigma for c in channel_stats if c.channel != target_ch), default=0.0)
        target_snr = stat_by_ch[target_ch].snr_shift_sigma
        iso_ok = (other_clean_max <= 1e-12) and (other_snr_max < 1.5) and (target_snr >= 1.5)
        s5 = AuditStatus.PASS if iso_ok else AuditStatus.FAIL
        obs5 = f"target = {target_lbl}, non-target SNR = {other_snr_max:.2f} σ"
        n5 = (
            "Sensor fault cleanly isolated to target channel (coupled physical channels unaffected)."
            if iso_ok
            else f"Sensor fault isolation failed (non-target clean |Δ|={other_clean_max:.2g}, SNR={other_snr_max:.2f} σ)!"
        )
    checks.append(
        AuditCheck(
            check_id="AUD-05",
            name="Cross-Channel Physics Consistency",
            criterion="Coupled ODE sign & isolation check",
            observed=obs5,
            status=s5,
            notes=n5,
        )
    )

    # AUD-06: Export Format Parity (CSV <-> Apache Parquet)
    if parity_ok and n_exported_rows == len(bundle.time_s):
        s6 = AuditStatus.PASS
        n6 = "Exported CSV and Snappy-compressed Parquet match identically in schema and row count."
    else:
        s6 = AuditStatus.FAIL
        n6 = "Schema or row-count mismatch between CSV and Parquet exports!"
    checks.append(
        AuditCheck(
            check_id="AUD-06",
            name="CSV / Parquet Schema Parity",
            criterion="Exact column & row match",
            observed=f"{n_exported_rows} rows (parity={parity_ok})",
            status=s6,
            notes=n6,
        )
    )

    if any(c.status == AuditStatus.FAIL for c in checks):
        overall = AuditStatus.FAIL
    elif any(c.status == AuditStatus.WARN for c in checks):
        overall = AuditStatus.WARN
    else:
        overall = AuditStatus.PASS

    return overall, checks
