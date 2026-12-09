"""Deterministic UI-integration fixture; no pixel analysis or model inference."""
from typing import List

from PIL.Image import Image

from app.detectors.base import Detector
from app.schemas import BandType, Detection, ModelId, View


class MockDetector(Detector):
    def detect(self, image: Image, model: ModelId, view: View,
               band_type: BandType) -> List[Detection]:
        width, height = image.size
        # Tiny fixtures exercise the valid no-target UI state. This rule says
        # nothing about real targets; all supported model choices use it alike.
        if min(width, height) < 16:
            return []
        side = max(4, min(width, height) // 20)
        x1, y1 = (width - side) // 2, (height - side) // 2
        return [Detection(bbox=(x1, y1, x1 + side, y1 + side), score=0.8)]
