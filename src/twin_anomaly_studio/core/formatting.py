"""Engineering typography helpers for clean axis labels, Unicode/Typst units, and fault descriptions."""

from __future__ import annotations

import re

CHANNEL_METADATA: dict[str, tuple[str, str]] = {
    "voltage_V": ("Supply voltage", "V"),
    "load_torque_mNm": ("Load torque", "mN·m"),
    "current_A": ("Armature current", "A"),
    "speed_rpm": ("Rotor speed", "rpm"),
    "winding_temp_C": ("Winding temperature", "°C"),
    "vibration_g": ("Bearing vibration", "g"),
    "power_W": ("Heater power", "W"),
    "ambient_C": ("Ambient temperature", "°C"),
    "chamber_temp_C": ("Chamber temperature", "°C"),
    "heater_current_A": ("Heater current", "A"),
}

FAULT_DISPLAY_NAMES: dict[str, str] = {
    "healthy": "Healthy Nominal Operation",
    "winding_overheat": "Winding Overheat / Cooling Degradation",
    "bearing_wear": "Progressive Bearing Wear (Friction + RMS Vibration)",
    "demagnetization": "Permanent-Magnet Partial Demagnetization",
    "load_jam": "Mechanical Load Jam / Torque Spike",
    "sensor_drift": "Sensor Calibration Drift",
    "sensor_dropout": "Intermittent Sensor Dropout / Freeze",
}


def get_channel_meta(col: str) -> tuple[str, str]:
    if col in CHANNEL_METADATA:
        return CHANNEL_METADATA[col]
    parts = col.split("_")
    if len(parts) >= 2 and len(parts[-1]) <= 4:
        return " ".join(parts[:-1]).capitalize(), format_unit_unicode(parts[-1])
    return col.replace("_", " ").capitalize(), ""


def format_axis_label(col: str) -> str:
    name, unit = get_channel_meta(col)
    return f"{name} ({unit})" if unit else name


def format_unit_unicode(unit: str) -> str:
    if not unit or unit == "-":
        return "—"
    u = unit
    u = u.replace("mNm", "mN·m")
    u = u.replace("Ohm", "Ω")
    u = u.replace("g*cm^2", "g·cm²")
    u = u.replace("kg*m^2", "kg·m²")
    u = u.replace("N*m*s/rad", "N·m·s/rad")
    u = u.replace("*", "·")
    u = u.replace("^2", "²").replace("^3", "³").replace("^-1", "⁻¹")
    return u


def format_unit_typst(unit: str) -> str:
    if not unit or unit == "-":
        return "—"
    u = format_unit_unicode(unit)
    u = re.sub(r"[\r\n]+", " ", u)
    u = u.replace("²", "\x00SUP2\x00").replace("³", "\x00SUP3\x00").replace("⁻¹", "\x00SUPM1\x00")
    for ch in ("\\", "#", "$", "@", "[", "]", "<", ">", "*", "_", "`", "/"):
        u = u.replace(ch, f"\\{ch}")
    u = u.replace("\x00SUP2\x00", "#super[2]").replace("\x00SUP3\x00", "#super[3]").replace("\x00SUPM1\x00", "#super[−1]")
    return u
