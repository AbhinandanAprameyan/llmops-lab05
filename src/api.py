"""FastAPI application for the LLM inference service."""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import MAX_INPUT_LENGTH, MODEL_NAME
from .metrics import get_metrics, record_latency, record_request
from .model import is_loaded, load_model
from .service import generate_response

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once when the server starts, not on every request."""
    try:
        load_model()
        logger.info("Model %s loaded", MODEL_NAME)
    except Exception:
        logger.exception("Model failed to load at startup; will retry on request")
    yield


app = FastAPI(title="LLMOps Assignment 3", lifespan=lifespan)


class PredictionRequest(BaseModel):
    """Request body for model inference."""

    text: str = Field(min_length=1, max_length=MAX_INPUT_LENGTH)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "model_loaded": is_loaded()}


@app.post("/predict")
def predict(request: PredictionRequest):
    start = time.perf_counter()
    try:
        return generate_response(request.text)
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        logger.exception("Inference failed")
        raise HTTPException(
            status_code=503, detail="Inference failed. Please try again later."
        ) from error
    finally:
        record_request()
        record_latency(time.perf_counter() - start)


@app.get("/metrics")
def metrics():
    return get_metrics()
