from typing import Literal
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000, description="Raw social media post text")
    post_id: str | None = Field(default=None, description="Optional caller-supplied correlation ID")
    top_k_tokens: int = Field(default=10, ge=0, le=32, description="Max word-level attribution spans to return")


class BatchPredictRequest(BaseModel):
    items: list[PredictRequest] = Field(..., min_length=1, max_length=64)


class TokenAttribution(BaseModel):
    token: str
    weight: float = Field(..., ge=0.0, le=1.0)
    start: int
    end: int


class PredictResponse(BaseModel):
    post_id: str | None = None
    cleaned_text: str
    script_type: Literal["devanagari", "code_mixed_hinglish", "pure_english", "other"]
    is_hostile: bool
    coarse_score: float = Field(..., ge=0.0, le=1.0)
    uncertainty_entropy: float = Field(..., ge=0.0, le=1.0)
    routing_decision: Literal["RESOLVE_SAFE", "RESOLVE_HOSTILE", "ESCALATE_TIER2"]
    routing_reason: str
    active_fine_labels: list[str]
    fine_scores: dict[str, float]
    attributions: list[TokenAttribution]
    latency_ms: float
    model_version: str


class BatchPredictResponse(BaseModel):
    results: list[PredictResponse]
    total_latency_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_version: str
    quantization: str
    coarse_threshold: float
    tier2_escalation_band: dict[str, float]
    providers: list[str]