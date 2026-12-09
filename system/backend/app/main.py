"""FastAPI entry point. Importing this module never imports AuxDet or torch."""
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI

from app.api.routes import router
from app.config import Settings
from app.detectors.mock_detector import MockDetector
from app.records import RecordStore


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        config = settings or Settings.from_env()
        if config.detector_backend == "mock":
            detector = MockDetector()
        elif config.detector_backend == "auxdet":
            from app.detectors.auxdet_detector import AuxDetDetector
            detector = AuxDetDetector(config)
        else:
            raise RuntimeError(
                "DETECTOR_BACKEND={!r} 不支持；禁止自动降级为模拟模式。"
                .format(config.detector_backend))
        application.state.settings = config
        application.state.detector = detector
        try:
            application.state.records = RecordStore(config)
            yield
        finally:
            if hasattr(detector, 'close'):
                detector.close()

    application = FastAPI(title="AuxDet 检测系统 API", version="0.1.0", lifespan=lifespan)
    application.include_router(router)
    return application


app = create_app()
