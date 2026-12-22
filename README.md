# twin-anomaly-studio (`twin` & `twin-mcp`)

[![CI](https://github.com/ArcPredator/twin-anomaly-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/ArcPredator/twin-anomaly-studio/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![MCP 2.x](https://img.shields.io/badge/MCP-2.x%20Server-purple)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Physics-Based Digital Twin Light & Synthetic Anomaly Generator with a Sandboxed Model Context Protocol (MCP 2.x) Server for Predictive Maintenance**

In industrial Predictive Maintenance, healthy telemetry is abundant while labeled fault data (bearing wear, winding overheating, magnet demagnetization, sensor drift) is scarce. `twin-anomaly-studio` solves this by driving **physically consistent, A-stable Digital Twin ODEs** (directly importable via strict case-sensitive Pint units from **Phase 1 [`datasheet-to-sim`](https://github.com/ArcPredator/datasheet-to-sim)** or **Phase 2 [`sysid-studio`](https://github.com/ArcPredator/sysid-studio)**) and exposing them both as a CLI (`twin`) and as a **workspace-sandboxed MCP Server (`twin-mcp`)** so AI agents can synthesize auditable CSV + Apache Parquet training datasets on demand.

## Report & Verification Preview

<table>
  <tr>
    <td align="center"><b>Winding Overheat Audit (Imported from Phase-1 maxon RE 35 Spec)</b><br/><img src="docs/images/winding_overheat_p1.png" width="420" alt="Digital Twin Audit Page 1"/></td>
    <td align="center"><b>Multi-Channel Healthy vs. Faulted Telemetry & SNR Separability</b><br/><img src="docs/images/winding_overheat_p2.png" width="420" alt="Digital Twin Plots Page 2"/></td>
  </tr>
</table>

<details>
<summary>More previews: Progressive Bearing Wear (Friction + Demodulated RMS Vibration Envelope)</summary>
<p align="center">
  <img src="docs/images/bearing_wear_p2.png" width="520" alt="Bearing Wear Telemetry Plots"/>
</p>
</details>

---

## Architecture

```mermaid
flowchart LR
    P1["Phase 1 Datasheet / Audit JSON\n(maxon RE 35 273755)"] --> TWIN
    P2["Phase 2 SysID JSON\n(identified_model.json)"] --> TWIN
    AGENT["AI Agent / IDE\n(Claude, Antigravity, Cursor)"] <-->|MCP 2.x stdio / HTTP| MCP["twin-mcp Server\n(Sandboxed Workspace,\n5 Tools + 2 Resources)"]
    MCP --> TWIN["Physics Digital Twin\n(Cached ZOH ODE +\nThermal + RMS Vibration)"]
    TWIN --> FAULT["6 Fault Injectors\n(Independent RNG Noise,\nPlant ODE + Sensor/DAQ)"]
    FAULT --> AUDIT["6-Point Dataset Audit\n(Physics, Causality, SNR,\nCross-Channel, Parity)"]
    AUDIT --> ML["ML Export\nCSV + Apache Parquet\n(SHA-256 Manifest)"]
    AUDIT --> PDF["2-Page Typst PDF\n+ 240-DPI Plots"]
```

## Supported Plants & Fault Modes

| Plant Slug | Physical Subsystem | Telemetry Channels |
| :--- | :--- | :--- |
| `dc_drive` | Coupled Electro-Mechanical-Thermal PM DC Drive (`maxon RE 35` default; PLC/SCADA `dt = 50 ms` default, configurable down to fast transient `--dt 0.001`) | `speed_rpm`, `current_A`, `winding_temp_C`, `vibration_g` |
| `thermal_chamber` | Industrial 1st-Order Thermal Process Chamber (PT1) | `chamber_temp_C`, `heater_current_A` |

| Fault Slug | Category | Physical / Sensor Mechanism |
| :--- | :--- | :--- |
| `healthy` | Nominal | Baseline operating telemetry with independent Gaussian sensor noise substreams |
| `winding_overheat` | Plant ODE | Degraded cooling ($R_{\text{th}} \uparrow$) + copper resistance thermal coupling $R(T)$ |
| `bearing_wear` | Plant ODE | Progressive friction $b(t) \uparrow$ + speed-scaled demodulated broadband RMS vibration envelope (SCADA / IO-Link transmitter model) |
| `demagnetization` | Plant ODE | Consistent flux loss ($k_t = k_e \downarrow$) raising load current & unloaded speed |
| `load_jam` | Plant ODE | Mechanical binding torque spike ($\Delta M_L \uparrow$) causing overcurrent & speed drop |
| `sensor_drift` | Sensor/DAQ | Smooth calibration offset on one channel while coupled channels stay nominal |
| `sensor_dropout` | Sensor/DAQ | Intermittent zero-dropouts and stuck-at-last-value ADC freeze windows |

---

## Quickstart (CLI)

```bash
# 1. Install editable (requires Python 3.11+ and MCP SDK >= 2.0)
python -m venv .venv
.venv/bin/pip install -e ".[dev]"        # Windows: .venv\Scripts\pip install -e ".[dev]"

# 2. List registered Digital Twin plants & fault catalog
twin plants
twin faults

# 3. Generate a single verified fault scenario (CSV + Parquet + 240-DPI Plots + 2-Page Typst PDF)
twin generate --plant dc_drive --fault bearing_wear --severity 0.8 --profile exponential
twin generate --plant dc_drive --fault winding_overheat --severity 0.8 --profile ramp
twin generate --plant dc_drive --fault sensor_drift --target-channel current_A --severity 0.75

# 4. Generate a full 7-class ML benchmark suite (8,400 labeled rows in CSV + Parquet)
twin suite --plant dc_drive

# 5. Chain directly from Phase 1 (maxon RE 35 datasheet/audit JSON) or Phase 2 (sysid JSON)
twin generate --plant dc_drive --fault demagnetization --from-spec ../datasheet-to-sim/out/maxon_re35_273755/audit_report.json
```

---

## Connecting the Sandboxed MCP Server (`twin-mcp`)

Add `twin-anomaly-studio` to your IDE / Claude Desktop / Antigravity `mcp_config.json`. All dataset writes and `.json` reads are strictly restricted to `--workspace-root` (or `TWIN_WORKSPACE_ROOT`, defaulting to the working directory) to prevent path traversal:

```json
{
  "mcpServers": {
    "twin-anomaly-studio": {
      "command": "twin-mcp",
      "args": ["--transport", "stdio", "--workspace-root", "/path/to/your/workspace"]
    }
  }
}
```

Exposed MCP tools:
- `list_plants` / `list_fault_modes`
- `generate_anomaly_scenario`
- `generate_anomaly_benchmark_suite`
- `inspect_dataset_manifest`

Exposed MCP resources:
- `twin://catalog/plants`
- `twin://catalog/faults`

---

## Verification

```bash
ruff check src tests
pytest -v
```
