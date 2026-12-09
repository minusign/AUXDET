"""Decode uploads in memory and validate explicit user metadata."""
import warnings
from io import BytesIO
from typing import List

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from app.schemas import (BandType, DetectResponse, HealthResponse,
                         ModelId, ModelOption, View)

router = APIRouter(prefix="/api")


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse()


@router.get("/models", response_model=List[ModelOption])
def models() -> List[ModelOption]:
    return [ModelOption(id="baseline", name="原始 AuxDet"),
            ModelOption(id="improved", name="改进 AuxDet")]


@router.post("/detect", response_model=DetectResponse)
def detect(request: Request, image: UploadFile = File(...),
           model: ModelId = Form(...), view: View = Form(...),
           band_type: BandType = Form(...)) -> DetectResponse:
    settings = request.app.state.settings
    try:
        content = image.file.read(settings.max_upload_bytes + 1)
    finally:
        image.file.close()
    if not content:
        raise HTTPException(400, "上传图像不能为空")
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(413, "图像文件不能超过 20 MB")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(content)) as probe:
                if probe.format not in ("PNG", "JPEG"):
                    raise HTTPException(415, "仅支持可解码的 PNG、JPG、JPEG 图像")
                width, height = probe.size
                if (min(width, height) < 1 or max(width, height) > settings.max_image_side
                        or width * height > settings.max_image_pixels):
                    raise HTTPException(422, "图像尺寸超限：单边最多 8192 像素，总像素最多 1600 万")
                probe.verify()
            # verify() invalidates the decoder. Reopen, then force decoding
            # here rather than handing a lazy stream to a future detector.
            with Image.open(BytesIO(content)) as source:
                source.load()
                # Match browser display orientation, without resizing the image.
                with ImageOps.exif_transpose(source) as oriented:
                    decoded = oriented.convert("RGB")
                    width, height = decoded.size
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError,
            Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(400, "文件不是有效图像，或图像内容已损坏")
    try:
        detections = request.app.state.detector.detect(decoded, model, view, band_type)
    finally:
        decoded.close()
    return DetectResponse(model=model, view=view, band_type=band_type,
                          image_width=width, image_height=height,
                          target_count=len(detections),
                          max_score=max((d.score for d in detections), default=None),
                          detections=detections)
