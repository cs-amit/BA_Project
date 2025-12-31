from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field


Platform = Literal[
    "reddit",
    "google_trends",
    "instagram",
    "pinterest",
    "fashion_rss",
    "pinterest_trends",
    "youtube",
    "image_folder",
    "reddit_images",
    "flickr_public",
    "mmfashion",
]
Stage = Literal["Emerging", "Rising", "Peaking", "Declining"]


class Trend(BaseModel):
    trend_id: str
    trend_name: str
    category: str
    sub_category: str
    first_detected_date: datetime
    global_stage: Stage
    global_momentum_score: float
    confidence_score: float = Field(ge=0.0, le=1.0)


class Signal(BaseModel):
    signal_id: str
    trend_id: str
    platform: Platform
    text_snippet: str
    engagement_score: float = Field(ge=0.0)
    timestamp: datetime
    country: Optional[str] = None  # ISO alpha-2 preferred later


class TrendCountry(BaseModel):
    trend_id: str
    country: str
    local_stage: Stage
    local_momentum_score: float
    stage_gap_vs_global: int
    adoption_velocity: float
    signal_density: float
