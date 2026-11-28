"""
Request/response schemas for the prediction API.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


class OHLCBar(BaseModel):
    date: str = Field(..., description="ISO date, e.g. '2025-05-01'")
    open: float
    high: float
    low: float
    close: float
    volume: Optional[float] = None


class PredictionRequest(BaseModel):
    """
    Recent daily OHLC history for all three assets, oldest-first.
    Needs enough trailing history for the feature-engineering warm-up
    (30-day rolling stats) plus the model's own SEQUENCE_LENGTH window --
    in practice, at least ~65 aligned daily rows per asset.
    """
    btc: List[OHLCBar]
    eth: List[OHLCBar]
    btt: List[OHLCBar]


class PredictionResponse(BaseModel):
    predicted_price: float
    predicted_return_pct: float
    last_known_price: float
    last_known_date: str
    model_used: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    n_features: int
    sequence_length: int
    uses_xgboost_correction: bool
    trainable_parameters: int
    trained_at: str
