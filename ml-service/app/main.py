import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.inference import Tier1OnnxEngine
from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)

ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", Path(__file__).resolve().parent.parent / "artifacts"))
engine: Tier1OnnxEngine | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global engine
    engine = Tier1OnnxEngine(ARTIFACTS_DIR)
    yield
    engine = None


app = FastAPI(
    title="ContextGuard Tier 1 ML Service",
    description="Distilled IndicBERTv2 ONNX INT8 Hindi Hostility & Fine-Grained Moderation Engine",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_engine() -> Tier1OnnxEngine:
    if engine is None:
        raise HTTPException(status_code=503, detail="Tier 1 ONNX engine is not initialized")
    return engine


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    eng = _get_engine()
    return HealthResponse(
        status="ok",
        model_version=eng.model_version,
        quantization=eng.quantization,
        coarse_threshold=eng.coarse_th,
        tier2_escalation_band={"low": eng.band_low, "high": eng.band_high},
        providers=eng.providers,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    eng = _get_engine()
    return eng.predict_batch([req])[0]


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
    eng = _get_engine()
    t0 = time.perf_counter()
    results = eng.predict_batch(req.items)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return BatchPredictResponse(results=results, total_latency_ms=total_ms)