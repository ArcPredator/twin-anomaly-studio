"""Reproducible 2-page Typst engineering PDF report generator for Digital Twin anomaly datasets."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from twin_anomaly_studio import __version__
from twin_anomaly_studio.core.formatting import FAULT_DISPLAY_NAMES, format_unit_typst
from twin_anomaly_studio.core.types import AuditStatus, ScenarioReport


def _typst_escape(text: str) -> str:
    s = re.sub(r"[\r\n]+", " ", str(text))
    for ch in ("\\", "#", "$", "@", "[", "]", "<", ">", "*", "_", "`", "/"):
        s = s.replace(ch, f"\\{ch}")
    return s


def _typst_raw(text: str) -> str:
    escaped = str(text).replace("\\", "\\\\").replace('"', '\\"')
    return f'#raw("{escaped}")'


def _badge_style(status: AuditStatus) -> tuple[str, str, str]:
    if status == AuditStatus.PASS:
        return ("#DCFCE7", "#166534", "PASS")
    if status == AuditStatus.WARN:
        return ("#FEF3C7", "#92400E", "WARN")
    return ("#FEE2E2", "#991B1B", "FAIL")


def _banner_status(status: AuditStatus) -> tuple[str, str, str]:
    if status == AuditStatus.PASS:
        return ("#15803D", "#DCFCE7", "VERIFIED — DATASET PASS")
    if status == AuditStatus.WARN:
        return ("#B45309", "#FEF3C7", "REVIEW — DATASET WARNING")
    return ("#B91C1C", "#FEE2E2", "REJECTED — AUDIT FAIL")


def _fmt_sci_typst(val: float) -> str:
    """Format very small/large numbers in crisp Typst math scientific notation (safe for all magnitudes incl. [1e-4, 1e-3))."""
    if val != 0.0 and (abs(val) < 1e-3 or abs(val) >= 1e5):
        mant, exp_str = f"{val:.2e}".split("e")
        return f"{float(mant):g} times 10^({int(exp_str)})"
    return f"{val:g}"


def _upgrade_audit_math(text: str) -> str:
    s = _typst_escape(text)
    # Match escaped forms (since `_` was escaped to `\_` above)
    for old, new in (
        ("σ", "$sigma$"),
        ("τ", "$tau$"),
        ("ΔT", "$Delta T$"),
        ("Δi", "$Delta i$"),
        ("Δn", "$Delta n$"),
        ("Δvib", '$Delta "vib"$'),
        ("|Δ|", "$|Delta|$"),
        ("Δ =", "$Delta$ ="),
        ("T\\_max", '$T_("max")$'),
        ("I²R(T)", "$I^2 R(T)$"),
        ("k\\_t = k\\_e", "$k_t = k_e$"),
        ("max |delta|", "$max |Delta|$"),
    ):
        s = s.replace(old, new)
    return s


def render_typst_source(report: ScenarioReport) -> str:
    """Render clean 2-page A4 Typst markup with publication-grade math typography."""
    b_fg, b_bg, b_label = _banner_status(report.overall_status)
    fault_name = FAULT_DISPLAY_NAMES.get(report.fault.fault_type.value, report.fault.fault_type.value)

    # Sensor effect rows
    ch_rows: list[str] = []
    for c in report.channel_stats:
        snr_color = "#B91C1C" if c.snr_shift_sigma >= 3.0 else "#B45309" if c.snr_shift_sigma >= 1.5 else "#475569"
        ch_rows.append(
            f"    [{_typst_escape(c.display_label)}], [{format_unit_typst(c.unit)}], "
            f"[{c.healthy_mean:g} ± {c.healthy_std:g}], [{c.fault_mean:g} ± {c.fault_std:g}], "
            f"[{c.peak_abs_delta:g}], [{c.cohens_d:+.2f}], "
            f'[#text(fill: rgb("{snr_color}"), weight: "bold")[{c.snr_shift_sigma:.2f} $sigma$]],'
        )

    channel_table = f"""#table(
  columns: (1.75fr, 0.7fr, 1.35fr, 1.35fr, 0.85fr, 0.8fr, 0.85fr),
  inset: 4.5pt,
  align: (left, center, right, right, right, right, right),
  fill: (_, row) => if row == 0 {{ rgb("#1B365D") }} else if calc.odd(row) {{ rgb("#F8FAFC") }} else {{ white }},
  stroke: 0.4pt + rgb("#CBD5E1"),
  ..([Sensor Channel], [Unit], [Healthy Mean ± $sigma$], [Fault Mean ± $sigma$], [Peak $|Delta|$], [Cohen $d$], [SNR Shift]).map(h => text(fill: white, weight: "bold", size: 7.7pt)[#h]),
{chr(10).join(ch_rows)}
)"""

    # Audit table rows
    audit_rows: list[str] = []
    for chk in report.audit_checks:
        bg, fg, lbl = _badge_style(chk.status)
        pill = f'#box(fill: rgb("{bg}"), inset: (x: 4pt, y: 1.5pt), radius: 2pt)[#text(fill: rgb("{fg}"), weight: "bold", size: 7.2pt)[{lbl}]]'
        audit_rows.append(
            f"    [{_typst_raw(chk.check_id)}], [{_typst_escape(chk.name)}], "
            f"[{_upgrade_audit_math(chk.observed)}], [{pill}], [{_upgrade_audit_math(chk.notes)}],"
        )

    audit_table = f"""#table(
  columns: (0.68fr, 1.55fr, 1.65fr, 0.60fr, 2.52fr),
  inset: 4.2pt,
  align: (center, left, left, center, left),
  fill: (_, row) => if row == 0 {{ rgb("#1B365D") }} else if calc.odd(row) {{ rgb("#F8FAFC") }} else {{ white }},
  stroke: 0.4pt + rgb("#CBD5E1"),
  ..([ID], [Verification Check], [Observed], [Status], [Engineering Assessment]).map(h => text(fill: white, weight: "bold", size: 7.7pt)[#h]),
{chr(10).join(audit_rows)}
)"""

    # Compact plant parameter summary (clean 2-line layout with NO dangling middle dots or split equations!)
    p = report.plant_parameters
    if report.plant_type == "dc_drive":
        row1 = " · ".join(
            [
                f"#box[$R_(25) = {_fmt_sci_typst(float(p.get('R_25_ohm', 0)))}$ Ω]",
                f"#box[$L = {_fmt_sci_typst(float(p.get('L_mH', 0)))}$ mH]",
                f"#box[$k_t = k_e = {_fmt_sci_typst(float(p.get('k_t_mNm_per_A', 0)))}$ mN·m/A]",
                f"#box[$J = {_fmt_sci_typst(float(p.get('J_gcm2', 0)))}$ g·cm#super[2]]",
            ]
        )
        row2 = " · ".join(
            [
                f"#box[$b = {_fmt_sci_typst(float(p.get('b_Nms_per_rad', 0)))}$ N·m·s/rad]",
                f"#box[$R_(\"th\") = {_fmt_sci_typst(float(p.get('R_th_K_per_W', 0)))}$ K/W]",
                f"#box[$tau_(\"th\") = {_fmt_sci_typst(float(p.get('tau_th_s', 0)))}$ s]",
                f"#box[$alpha_(\"Cu\") = {_fmt_sci_typst(float(p.get('alpha_Cu_per_K', 0)))}$ K#super[−1]]",
            ]
        )
        param_line = f"{row1} \\\n  {row2}"
    else:
        param_parts = [
            f"#box[$K = {_fmt_sci_typst(float(p.get('K_C_per_W', 0)))}$ °C/W]",
            f"#box[$tau = {_fmt_sci_typst(float(p.get('tau_s', 0)))}$ s]",
            f"#box[$T_(\"amb\") = {_fmt_sci_typst(float(p.get('T_ambient_C', 0)))}$ °C]",
        ]
        param_line = " · ".join(param_parts)

    # Embedded plots on Page 2
    plot_blocks: list[str] = []
    plot_idx = 0
    for art in report.artifacts:
        if art.kind == "plot":
            w_pct = "78%" if (plot_idx == 0 and len(report.channel_stats) > 2) else "82%"
            plot_blocks.append(
                f"""#figure(
  image("{art.path.name}", width: {w_pct}),
  caption: text(size: 7.8pt, fill: rgb("#475569"))[{_typst_escape(art.title)}],
)"""
            )
            plot_idx += 1

    fs_hz = 1.0 / report.dt_s
    dt_label = f"{report.dt_s * 1e3:.3g} ms ({fs_hz:.4g} Hz)" if report.dt_s < 1.0 else f"{report.dt_s:.4g} s"
    target_note = f" on {_typst_raw(report.fault.target_channel)}" if report.fault.target_channel else ""

    return f"""#set page(
  paper: "a4",
  margin: (top: 13mm, bottom: 13mm, left: 13mm, right: 13mm),
  footer: context [
    #set text(size: 7.2pt, fill: rgb("#64748B"))
    #line(length: 100%, stroke: 0.4pt + rgb("#CBD5E1"))
    #v(2pt)
    twin-anomaly-studio v{__version__} — Digital Twin Synthetic Anomaly Dataset Report #h(1fr)
    Generated {report.created_at_utc} #h(1fr)
    Page #counter(page).display("1 / 1", both: true)
  ]
)
#set text(font: ("Segoe UI", "DejaVu Sans", "Liberation Sans"), size: 8.3pt, fill: rgb("#0F172A"))
#show heading.where(level: 2): it => {{
  v(6pt)
  text(size: 9.8pt, weight: "bold", fill: rgb("#1B365D"))[#it.body]
  v(2pt)
}}

// Header Banner
#block(
  width: 100%,
  fill: rgb("#1B365D"),
  inset: (x: 11pt, y: 9pt),
  radius: 4pt,
)[
  #grid(
    columns: (1fr, auto),
    align: (left + horizon, right + horizon),
    [
      #text(fill: rgb("#93C5FD"), size: 7.4pt, weight: "bold", tracking: 0.8pt)[DIGITAL TWIN SYNTHETIC ANOMALY DATASET REPORT]
      #linebreak()
      #text(fill: white, size: 12.6pt, weight: "bold")[{_typst_escape(report.plant_display_name)}]
    ],
    [
      #box(fill: rgb("{b_bg}"), inset: (x: 8pt, y: 4pt), radius: 3pt)[
        #text(fill: rgb("{b_fg}"), size: 8.2pt, weight: "bold")[{b_label}]
      ]
    ]
  )
]

#v(5pt)

// Provenance & Fault Spec Box
#block(
  width: 100%,
  fill: rgb("#F8FAFC"),
  stroke: 0.5pt + rgb("#CBD5E1"),
  inset: 7pt,
  radius: 3pt,
)[
  #grid(
    columns: (auto, 1fr, auto, 1fr),
    column-gutter: 8pt,
    row-gutter: 3.5pt,
    [*Fault Scenario:*], [*{_typst_escape(fault_name)}*{target_note}],
    [*Profile / Severity:*], [{_typst_raw(report.fault.profile.value)} · $s_(\"max\") = {report.fault.severity:.2f}$ (onset {report.fault_onset_s:.1f} s)],
    [*Plant Source:*], [{_typst_escape(report.plant_source_ref)}],
    [*Samples / $Delta t$:*], [{report.n_samples} ({report.duration_s:g} s at {_typst_escape(dt_label)})],
    [*CSV SHA-256:*], [{_typst_raw(report.csv_sha256[:22] + "...")}],
    [*Class Balance:*], [{report.n_healthy_samples} healthy / {report.n_anomaly_samples} anomaly ({report.anomaly_ratio_pct:.1f}%)],
    [*Parquet SHA-256:*], [{_typst_raw(report.parquet_sha256[:22] + "...")}],
    [*Seed / Verdict:*], [Seed {report.seed} · {report.passed_count} PASS / {report.warn_count} WARN / {report.fail_count} FAIL],
  )
]

#v(4pt)
#block(
  width: 100%,
  fill: rgb("#EFF6FF"),
  stroke: 0.5pt + rgb("#BFDBFE"),
  inset: 6pt,
  radius: 3pt,
)[
  #text(size: 7.9pt)[*Digital Twin Physical Parameters:* {param_line}]
]

== 1. Per-Sensor Fault Separation & Telemetry Statistics
{channel_table}

== 2. Deterministic Physical Plausibility & ML Dataset Audit
{audit_table}

#pagebreak()

== 3. Multi-Channel Telemetry & Anomaly Separability Diagnostics
#v(2pt)
{chr(10).join(plot_blocks)}
"""


def compile_typst_report(report: ScenarioReport, out_dir: Path) -> Path | None:
    """Write `report.typ` and compile `report.pdf` via `typst` CLI if installed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    typ_path = out_dir / "report.typ"
    pdf_path = out_dir / "report.pdf"
    typ_path.write_text(render_typst_source(report), encoding="utf-8")

    typst_bin = shutil.which("typst")
    if typst_bin is None:
        return None

    proc = subprocess.run(
        [typst_bin, "compile", typ_path.name, pdf_path.name],
        cwd=str(out_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Typst compilation failed (exit {proc.returncode}):\n{proc.stderr}")
    return pdf_path
