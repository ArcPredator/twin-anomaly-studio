"""Core domain models for Digital Twin simulation, fault injection, dataset auditing, and reporting."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class AuditStatus(StrEnum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


class FaultKind(StrEnum):
    HEALTHY = "healthy"
    WINDING_OVERHEAT = "winding_overheat"
    BEARING_WEAR = "bearing_wear"
    DEMAGNETIZATION = "demagnetization"
    LOAD_JAM = "load_jam"
    SENSOR_DRIFT = "sensor_drift"
    SENSOR_DROPOUT = "sensor_dropout"


class FaultProfile(StrEnum):
    STEP = "step"
    RAMP = "ramp"
    EXPONENTIAL = "exponential"
    INTERMITTENT = "intermittent"


class FaultSpec(BaseModel):
    """Structured specification for injecting one physical plant or sensor fault."""

    fault_type: FaultKind = Field(default=FaultKind.BEARING_WEAR)
    severity: float = Field(default=0.7, ge=0.0, le=1.0, description="Normalized fault intensity in [0, 1].")
    onset_fraction: float = Field(
        default=0.45,
        ge=0.05,
        le=0.90,
        description="Fraction of total simulation duration when fault begins.",
    )
    profile: FaultProfile = Field(default=FaultProfile.RAMP)
    target_channel: str | None = Field(
        default=None,
        description="Optional sensor channel for sensor_drift / sensor_dropout (defaults to plant primary channel).",
    )


class ChannelEffectStat(BaseModel):
    """Healthy-vs-fault statistical separation metrics for a single telemetry sensor channel."""

    channel: str
    display_label: str
    unit: str
    healthy_mean: float
    healthy_std: float
    fault_mean: float
    fault_std: float
    peak_abs_delta: float
    cohens_d: float
    snr_shift_sigma: float


class AuditCheck(BaseModel):
    """One deterministic verification check on a generated synthetic anomaly dataset."""

    check_id: str
    name: str
    criterion: str
    observed: str
    status: AuditStatus
    notes: str


class DatasetArtifact(BaseModel):
    """Generated dataset, plot, manifest, or PDF file."""

    kind: str
    title: str
    path: Path


class ScenarioReport(BaseModel):
    """Complete auditable manifest & verification report for a generated Digital Twin scenario."""

    scenario_name: str
    plant_type: str
    plant_display_name: str
    plant_source_ref: str
    created_at_utc: str = Field(default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))
    seed: int
    duration_s: float
    dt_s: float
    n_samples: int
    n_healthy_samples: int
    n_anomaly_samples: int
    anomaly_ratio_pct: float
    fault: FaultSpec
    fault_onset_s: float
    plant_parameters: dict[str, Any] = Field(default_factory=dict)
    channel_stats: list[ChannelEffectStat] = Field(default_factory=list)
    overall_status: AuditStatus
    audit_checks: list[AuditCheck] = Field(default_factory=list)
    csv_sha256: str = ""
    parquet_sha256: str = ""
    artifacts: list[DatasetArtifact] = Field(default_factory=list)

    @property
    def passed_count(self) -> int:
        return sum(1 for c in self.audit_checks if c.status == AuditStatus.PASS)

    @property
    def warn_count(self) -> int:
        return sum(1 for c in self.audit_checks if c.status == AuditStatus.WARN)

    @property
    def fail_count(self) -> int:
        return sum(1 for c in self.audit_checks if c.status == AuditStatus.FAIL)
