"""Shared API contract. Bboxes use original-image pixel coordinates."""
from typing import List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

ModelId = Literal["baseline", "improved"]
View = Literal["Air", "Land", "Space"]
BandType = Literal["LWIR", "NIR", "SWIR"]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    mode: Literal["mock", "auxdet"] = "mock"
    real_inference_available: bool = False
    gpu_available: Optional[bool] = None
    loaded_model: Optional[ModelId] = None


class ModelOption(BaseModel):
    id: ModelId
    name: str
    real_model_loaded: bool = False
    files_available: Optional[bool] = None


class Detection(BaseModel):
    bbox: Tuple[float, float, float, float]
    score: float = Field(ge=0.0, le=1.0)
    label: Literal["Target"] = "Target"


class DetectResponse(BaseModel):
    mode: Literal["mock", "auxdet"] = "mock"
    message: str = "模拟检测结果，非真实模型推理"
    model: ModelId
    view: View
    band_type: BandType
    image_width: int
    image_height: int
    target_count: int
    max_score: Optional[float]
    detections: List[Detection]
    record_id: Optional[str] = None


class RecordSummary(BaseModel):
    record_id: str
    original_filename: str
    model: ModelId
    mode: Literal["mock", "auxdet"]
    view: View
    band_type: BandType
    image_width: int
    image_height: int
    target_count: int
    max_score: Optional[float]
    created_at: str
    image_url: str


class RecordDetail(DetectResponse):
    original_filename: str
    created_at: str
    image_url: str


class RecordPage(BaseModel):
    items: List[RecordSummary]
    total: int
    page: int
    page_size: int
    mode: Literal["mock", "auxdet"]
