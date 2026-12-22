"""Base protocol and registry for physics-based Digital Twin plants."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from twin_anomaly_studio.core.types import FaultKind, FaultSpec

MAX_SIMULATION_SAMPLES = 250_000


def validate_simulation_inputs(
    duration_s: float,
    dt_s: float,
    noise_scale: float,
    max_samples: int = MAX_SIMULATION_SAMPLES,
) -> int:
    """Validate simulation timing/noise parameters and enforce OOM-DoS sample ceiling."""
    if not (math.isfinite(duration_s) and duration_s > 0.0):
        raise ValueError(f"duration_s must be finite and > 0, got {duration_s}.")
    if not (math.isfinite(dt_s) and dt_s > 0.0):
        raise ValueError(f"dt_s must be finite and > 0, got {dt_s}.")
    if dt_s > duration_s:
        raise ValueError(f"dt_s ({dt_s}) must not exceed duration_s ({duration_s}).")
    if not (math.isfinite(noise_scale) and noise_scale >= 0.0):
        raise ValueError(f"noise_scale must be finite and >= 0, got {noise_scale}.")
    n_samples = int(round(duration_s / dt_s))
    if n_samples < 40:
        raise ValueError(
            f"Simulation must produce at least 40 samples (got {n_samples} for duration_s={duration_s}, dt_s={dt_s})."
        )
    if n_samples > max_samples:
        raise ValueError(
            f"Requested {n_samples} samples exceeds safety cap of {max_samples} samples (reduce duration_s or increase dt_s)."
        )
    return n_samples


@dataclass
class SimulationBundle:
    """Paired healthy-baseline and faulted telemetry trajectories for auditing, plotting, and ML export."""

    plant_type: str
    plant_display_name: str
    plant_source_ref: str
    time_s: np.ndarray
    dt_s: float
    fault: FaultSpec
    fault_onset_s: float
    severity_traj: np.ndarray
    is_anomaly: np.ndarray  # int array 0/1
    # Input excitation signals (identical for healthy & faulted)
    inputs: dict[str, np.ndarray]
    # Exported noisy telemetry sensor channels (independent RNG substreams for healthy vs. faulted)
    healthy_outputs: dict[str, np.ndarray]
    faulted_outputs: dict[str, np.ndarray]
    # Primary physical channels to display in overview plots (3-4 max)
    plot_channels: list[str]
    plant_parameters: dict[str, Any]
    # Clean (noise-free) plant trajectories for non-circular causality & sensor-isolation auditing
    healthy_clean_outputs: dict[str, np.ndarray] = field(default_factory=dict)
    faulted_clean_outputs: dict[str, np.ndarray] = field(default_factory=dict)


class DigitalTwinPlant(Protocol):
    """Contract implemented by every Digital Twin plant model."""

    plant_type: str
    display_name: str
    description: str
    default_sensor_channel: str
    supported_faults: tuple[FaultKind, ...]

    def default_parameters(self) -> dict[str, Any]:
        ...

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
        ...


class PlantRegistry:
    """Registry mapping plant slugs to DigitalTwinPlant implementations."""

    def __init__(self) -> None:
        self._plants: dict[str, DigitalTwinPlant] = {}

    def register(self, plant: DigitalTwinPlant) -> None:
        self._plants[plant.plant_type] = plant

    def get(self, plant_type: str) -> DigitalTwinPlant:
        if plant_type not in self._plants:
            avail = ", ".join(sorted(self._plants))
            raise KeyError(f"Unknown plant '{plant_type}'. Available: {avail}")
        return self._plants[plant_type]

    def list_plants(self) -> list[DigitalTwinPlant]:
        return [self._plants[k] for k in sorted(self._plants)]


def build_default_registry() -> PlantRegistry:
    from twin_anomaly_studio.plants.dc_drive import DcDriveTwin
    from twin_anomaly_studio.plants.thermal_chamber import ThermalChamberTwin

    reg = PlantRegistry()
    reg.register(DcDriveTwin())
    reg.register(ThermalChamberTwin())
    return reg
