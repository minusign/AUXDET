"""FastAPI entry point. Importing this module never imports AuxDet or torch."""
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI

from app.api.routes import router
from app.config import Settings
from app.detectors.mock_detector import MockDetector


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        config = settings or Settings.from_env()
        if config.detector_backend != "mock":
            raise RuntimeError(
                "DETECTOR_BACKEND={!r} 尚未实现；S01 仅支持 mock，禁止自动降级为模拟模式。"
                .format(config.detector_backend))
        application.state.settings = config
        application.state.detector = MockDetector()
        yield

    application = FastAPI(title="AuxDet 检测系统 API", version="0.1.0", lifespan=lifespan)
    application.include_router(router)
    return application


app = create_app()
