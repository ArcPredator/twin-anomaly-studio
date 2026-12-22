"""Publication-grade 240-DPI Matplotlib diagnostic plots for Healthy vs. Faulted Digital Twin telemetry."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from twin_anomaly_studio.core.formatting import FAULT_DISPLAY_NAMES, format_axis_label, get_channel_meta
from twin_anomaly_studio.core.types import ChannelEffectStat, DatasetArtifact
from twin_anomaly_studio.dataset import compute_multivariate_zscore
from twin_anomaly_studio.plants.base import SimulationBundle

NAVY = "#1B365D"
BLUE = "#2563EB"
RED = "#DC2626"
AMBER = "#D97706"
SLATE = "#475569"
FAULT_SHADE = "#FEE2E2"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "font.size": 8.4,
            "axes.titlesize": 9.3,
            "axes.labelsize": 8.4,
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
            "legend.fontsize": 7.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _anomaly_spans(t: np.ndarray, is_anomaly: np.ndarray) -> list[tuple[float, float]]:
    """Return contiguous (t_start, t_end) spans where `is_anomaly == 1` (avoids shading healthy gaps in bursts)."""
    active = np.asarray(is_anomaly, dtype=int) == 1
    if not np.any(active):
        return []
    dt_half = 0.5 * float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    spans: list[tuple[float, float]] = []
    idx = np.flatnonzero(active)
    splits = np.where(np.diff(idx) > 1)[0] + 1
    for group in np.split(idx, splits):
        t_lo = float(t[group[0]])
        t_hi = float(t[group[-1]])
        if t_hi <= t_lo:
            t_hi = min(float(t[-1]), t_lo + max(dt_half * 2.0, 1e-6))
        spans.append((t_lo, t_hi))
    return spans


def generate_scenario_plots(
    bundle: SimulationBundle,
    channel_stats: list[ChannelEffectStat],
    out_dir: Path,
) -> list[DatasetArtifact]:
    """Generate multi-channel Healthy vs. Faulted comparison plot and ML separability diagnostic plot."""
    _apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[DatasetArtifact] = []

    t = bundle.time_s
    onset = bundle.fault_onset_s
    fault_title = FAULT_DISPLAY_NAMES.get(bundle.fault.fault_type.value, bundle.fault.fault_type.value)
    anom_spans = _anomaly_spans(t, bundle.is_anomaly)

    # --- Figure 1: Multi-channel Healthy Baseline vs. Faulted Twin ---
    ch_list = bundle.plot_channels
    n_ch = len(ch_list)
    fig_h = 3.55 if n_ch <= 2 else 5.55
    fig, axes = plt.subplots(n_ch, 1, figsize=(7.6, fig_h), sharex=True, squeeze=False)
    stride = max(1, len(t) // 75)

    for idx, ch in enumerate(ch_list):
        ax = axes[idx, 0]
        h_arr = bundle.healthy_outputs[ch]
        f_arr = bundle.faulted_outputs[ch]
        if anom_spans:
            for sp_i, (sp_lo, sp_hi) in enumerate(anom_spans):
                ax.axvspan(
                    sp_lo,
                    sp_hi,
                    color=FAULT_SHADE,
                    alpha=0.45,
                    label="Fault active" if sp_i == 0 else None,
                    zorder=1,
                )
            ax.axvline(onset, color=RED, linestyle="--", linewidth=1.1, zorder=2)
        ax.plot(
            t,
            h_arr,
            color=SLATE,
            linewidth=1.15,
            linestyle="--",
            alpha=0.85,
            label="Healthy baseline",
            zorder=3,
        )
        ax.plot(
            t,
            f_arr,
            color=BLUE,
            linewidth=1.2,
            marker="o",
            markevery=stride,
            markersize=2.8,
            markerfacecolor="none",
            markeredgecolor=NAVY,
            markeredgewidth=0.65,
            label="Faulted twin",
            zorder=4,
        )
        # Compact two-line y-axis labels for 4-subplot figures to prevent vertical label overlap
        if n_ch >= 3:
            cname, cunit = get_channel_meta(ch)
            short = cname.replace("Winding temperature", "Winding temp.").replace("Armature current", "Current").replace("Rotor speed", "Speed").replace("Bearing vibration", "Vibration")
            ax.set_ylabel(f"{short}\n({cunit})" if cunit else short, fontsize=8.0)
        else:
            ax.set_ylabel(format_axis_label(ch))

    # Place title + shared legend cleanly ABOVE the top subplot so legend NEVER overlaps any curve!
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(
        f"{bundle.plant_display_name} — {fault_title}",
        fontsize=9.4,
        fontweight="bold",
        color=NAVY,
        y=0.992,
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.958),
        ncol=len(labels),
        frameon=True,
        framealpha=0.96,
        edgecolor="#CBD5E1",
        fontsize=7.8,
    )
    axes[-1, 0].set_xlabel("Time (s)")
    top_margin = 0.875 if n_ch <= 2 else 0.912
    fig.tight_layout(rect=(0.0, 0.0, 1.0, top_margin), h_pad=0.52)
    sig_path = out_dir / "signals_healthy_vs_fault.png"
    fig.savefig(sig_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    artifacts.append(
        DatasetArtifact(
            kind="plot",
            title="Healthy Baseline vs. Faulted Digital Twin Telemetry",
            path=sig_path,
        )
    )

    # --- Figure 2: Ground-Truth Severity vs. Multivariate Z-Score & Per-Sensor SNR Separability ---
    z_score = compute_multivariate_zscore(bundle)
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.7))

    # Left panel: Ground-Truth Severity s(t) + Multivariate Deviation Score
    if anom_spans:
        for sp_lo, sp_hi in anom_spans:
            ax1.axvspan(sp_lo, sp_hi, color=FAULT_SHADE, alpha=0.42, zorder=1)
        ax1.axvline(onset, color=RED, linestyle="--", linewidth=1.0, zorder=2)
    l1 = ax1.plot(t, z_score, color=BLUE, linewidth=1.15, label=r"Multivariate $z$-score")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel(r"RMS Deviation ($\sigma$)", color=BLUE)
    ax1.tick_params(axis="y", labelcolor=BLUE)

    ax1_r = ax1.twinx()
    ax1_r.grid(False)
    l2 = ax1_r.plot(t, bundle.severity_traj, color=RED, linewidth=1.5, linestyle="-.", label=r"Ground-truth $s(t)$")
    ax1_r.set_ylim(-0.05, 1.12)
    ax1_r.set_ylabel(r"Fault severity $s(t)$", color=RED)
    ax1_r.tick_params(axis="y", labelcolor=RED)
    ax1.set_title(r"Severity $s(t)$ vs. Multivariate Deviation", fontweight="bold", color=NAVY)
    lines = l1 + l2
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="upper left", framealpha=0.92)

    # Right panel: Per-channel SNR shift (sigma) horizontal bar chart
    labels = [c.display_label for c in channel_stats]
    snrs = [c.snr_shift_sigma for c in channel_stats]
    y_pos = np.arange(len(labels))
    bar_colors = [RED if v >= 3.0 else AMBER if v >= 1.5 else SLATE for v in snrs]
    ax2.barh(y_pos, snrs, color=bar_colors, height=0.55, alpha=0.88)
    ax2.axvline(3.0, color=NAVY, linestyle="--", linewidth=0.95, label=r"$3\sigma$ threshold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels)
    ax2.invert_yaxis()
    ax2.set_xlabel(r"Fault-to-Noise Shift ($\sigma$)")
    ax2.set_title("Per-Sensor Fault Separability", fontweight="bold", color=NAVY)
    max_x = max(max(snrs, default=3.0) * 1.28, 4.5)
    ax2.set_xlim(0.0, max_x)
    for yp, val in zip(y_pos, snrs, strict=True):
        ax2.text(
            val + max_x * 0.018,
            yp,
            f"{val:.1f} σ",
            va="center",
            fontsize=7.6,
            color=NAVY,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 0.8},
            zorder=5,
        )
    ax2.legend(loc="lower right", framealpha=0.92)

    fig2.tight_layout()
    diag_path = out_dir / "anomaly_diagnostics.png"
    fig2.savefig(diag_path, dpi=240, bbox_inches="tight")
    plt.close(fig2)
    artifacts.append(
        DatasetArtifact(
            kind="plot",
            title="Ground-Truth Severity Progression & Per-Sensor Separability",
            path=diag_path,
        )
    )

    return artifacts
