"""Decode uploads in memory and validate explicit user metadata."""
import warnings
from io import BytesIO
from typing import List

from fastapi import APIRouter, File, Form, HTTPException, Path, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError

from app.schemas import (BandType, DetectResponse, HealthResponse,
                         ModelId, ModelOption, RecordDetail, RecordPage, View)
from app.records import RecordNotFound, StorageError

router = APIRouter(prefix="/api")


@router.get("/health", response_model=HealthResponse, response_model_exclude_none=True)
def health(request: Request) -> HealthResponse:
    detector = request.app.state.detector
    if request.app.state.settings.detector_backend == 'mock':
        return HealthResponse()
    gpu = detector.gpu_available()
    return HealthResponse(mode='auxdet', real_inference_available=gpu and detector.loaded_model is not None,
                          gpu_available=gpu, loaded_model=detector.loaded_model)


@router.get("/models", response_model=List[ModelOption], response_model_exclude_none=True)
def models(request: Request) -> List[ModelOption]:
    detector = request.app.state.detector
    real = request.app.state.settings.detector_backend == 'auxdet'
    return [ModelOption(id=key, name=name,
                        real_model_loaded=real and detector.loaded_model == key,
                        files_available=detector.files_available(key) if real else None)
            for key, name in [('baseline', '原始 AuxDet'), ('improved', '改进 AuxDet')]]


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
        try:
            detections = request.app.state.detector.detect(decoded, model, view, band_type)
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc
        mode = settings.detector_backend
        result = DetectResponse(mode=mode, message='模拟检测结果，非真实模型推理' if mode == 'mock' else '真实模型推理结果',
                          model=model, view=view, band_type=band_type,
                          image_width=width, image_height=height,
                          target_count=len(detections),
                          max_score=max((d.score for d in detections), default=None),
                          detections=detections)
        try:
            result.record_id = request.app.state.records.save(decoded, image.filename or 'image', result)
        except StorageError as exc:
            raise HTTPException(500, str(exc)) from exc
        return result
    finally:
        decoded.close()


def record_error(exc):
    return HTTPException(404 if isinstance(exc, RecordNotFound) else 500, str(exc))


@router.get('/records', response_model=RecordPage)
def records(request: Request, keyword: str = Query('', max_length=255),
            page: int = Query(1, ge=1), page_size: int = Query(10, ge=1, le=100)):
    try:
        return request.app.state.records.list(keyword, page, page_size)
    except StorageError as exc:
        raise record_error(exc) from exc


@router.get('/records/{record_id}', response_model=RecordDetail)
def record_detail(request: Request, record_id: str = Path(..., pattern=r'^[0-9a-f]{32}$')):
    try:
        return request.app.state.records.get(record_id)
    except (RecordNotFound, StorageError) as exc:
        raise record_error(exc) from exc


@router.get('/records/{record_id}/image')
def record_image(request: Request, record_id: str = Path(..., pattern=r'^[0-9a-f]{32}$')):
    try:
        path = request.app.state.records.image_path(record_id)
        return FileResponse(path, media_type='image/png', headers={'Cache-Control': 'no-store'})
    except (RecordNotFound, StorageError) as exc:
        raise record_error(exc) from exc


@router.delete('/records/{record_id}', status_code=204)
def delete_record(request: Request, record_id: str = Path(..., pattern=r'^[0-9a-f]{32}$')):
    try:
        request.app.state.records.delete(record_id)
        return Response(status_code=204)
    except (RecordNotFound, StorageError) as exc:
        raise record_error(exc) from exc
