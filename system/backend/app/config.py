"""Small environment configuration for the S01 backend."""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    detector_backend: str = "mock"
    max_upload_bytes: int = 20 * 1024 * 1024
    max_image_side: int = 8192
    max_image_pixels: int = 16_000_000

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(detector_backend=os.getenv("DETECTOR_BACKEND", "mock"))
