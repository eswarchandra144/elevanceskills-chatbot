"""Configuration models and YAML loader for the chatbot pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import yaml
from pydantic import BaseModel, Field


class MaintenanceWindowConfig(BaseModel):
    enabled: bool = True
    start_utc: str = "01:00"
    end_utc: str = "04:00"
    allowed_weekdays: List[int] = Field(default_factory=lambda: [0, 1, 2, 3, 4, 5, 6])


class HealthThresholdsConfig(BaseModel):
    max_error_rate: float = 0.25
    max_avg_latency_ms: float = 2500.0
    min_avg_confidence: float = 0.35


class PipelineSettings(BaseModel):
    timezone: str = "UTC"
    schedule_time_utc: str = "02:00"
    maintenance_window: MaintenanceWindowConfig = Field(default_factory=MaintenanceWindowConfig)
    retry_backoff_minutes: List[int] = Field(default_factory=lambda: [15, 30, 60])
    health_check_window_minutes: int = 5
    health_thresholds: HealthThresholdsConfig = Field(default_factory=HealthThresholdsConfig)
    duplicate_similarity_threshold: float = 0.95
    max_file_size_mb: int = 25
    allowed_extensions: List[str] = Field(
        default_factory=lambda: [".csv", ".txt", ".md", ".json", ".pdf", ".docx"]
    )
    quarantine_on_prompt_injection: bool = True


class QualityGateSettings(BaseModel):
    min_accuracy: float = 0.70
    min_grounding: float = 0.65
    max_accuracy_drop: float = 0.02
    max_grounding_drop: float = 0.02
    eval_suite_path: str = "config/kb_eval_suite.json"


class RetrievalSettings(BaseModel):
    top_k: int = 4
    score_threshold: float = 0.25
    low_confidence_threshold: float = 0.35


class SecuritySettings(BaseModel):
    default_role: str = "customer"
    mask_logs: bool = True


class MultimodalSettings(BaseModel):
    allowed_extensions: List[str] = Field(
        default_factory=lambda: [".png", ".jpg", ".jpeg", ".webp", ".pdf"]
    )
    max_file_size_mb: int = 15
    processing_timeout_seconds: float = 30.0
    retention_hours: int = 24
    min_laplacian_variance: float = 45.0
    min_ocr_confidence: float = 0.45
    min_image_width: int = 40
    min_image_height: int = 40


class TicketingSettings(BaseModel):
    timezone: str = "UTC"
    business_start: str = "09:00"
    business_end: str = "18:00"
    weekend_days: List[int] = Field(default_factory=lambda: [5, 6])
    holidays: List[str] = Field(default_factory=lambda: ["2026-12-25", "2027-01-01"])
    sla_warning_ratio: float = 0.75
    priority_sla_minutes: Dict[str, int] = Field(
        default_factory=lambda: {"P1": 60, "P2": 240, "P3": 480, "P4": 1440}
    )
    duplicate_similarity_threshold: float = 0.85
    related_similarity_threshold: float = 0.55
    mandatory_fields: List[str] = Field(
        default_factory=lambda: ["customer", "contact", "product", "issue"]
    )


class SentimentSettings(BaseModel):
    repeated_negative_threshold: int = 2
    unresolved_escalation_minutes: int = 15
    timezone: str = "UTC"
    business_start: str = "09:00"
    business_end: str = "18:00"
    weekend_days: List[int] = Field(default_factory=lambda: [5, 6])
    holidays: List[str] = Field(default_factory=lambda: ["2026-12-25", "2027-01-01"])


class MultilingualSettings(BaseModel):
    default_language: str = "en"
    supported_languages: List[str] = Field(default_factory=lambda: ["en", "es", "hi", "fr"])
    min_language_confidence: float = 0.55
    min_intent_confidence: float = 0.25
    context_window_messages: int = 24
    inactivity_timeout_minutes: int = 30
    summary_restore_hours: int = 24
    typo_fuzzy_threshold: float = 0.78


class AppConfig(BaseModel):
    pipeline: PipelineSettings = Field(default_factory=PipelineSettings)
    quality_gate: QualityGateSettings = Field(default_factory=QualityGateSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)
    multimodal: MultimodalSettings = Field(default_factory=MultimodalSettings)
    ticketing: TicketingSettings = Field(default_factory=TicketingSettings)
    sentiment: SentimentSettings = Field(default_factory=SentimentSettings)
    multilingual: MultilingualSettings = Field(default_factory=MultilingualSettings)


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load YAML pipeline configuration with Pydantic defaults."""
    if config_path is None:
        base_dir = Path(__file__).resolve().parent.parent
        config_path = base_dir / "config" / "pipeline_config.yaml"
    path = Path(config_path)
    if not path.exists():
        return AppConfig()
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return AppConfig.model_validate(data)
