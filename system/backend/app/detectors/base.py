"""Future AuxDetDetector implements this interface in the WSL environment."""
from abc import ABC, abstractmethod
from typing import List

from PIL.Image import Image

from app.schemas import BandType, Detection, ModelId, View


class Detector(ABC):
    @abstractmethod
    def detect(self, image: Image, model: ModelId, view: View,
               band_type: BandType) -> List[Detection]:
        """Return original-coordinate boxes without mutating the input image."""
        raise NotImplementedError
