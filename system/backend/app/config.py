"""System configuration; runtime storage is independent of the algorithm data."""
import os
from dataclasses import dataclass
from pathlib import Path

SYSTEM_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    detector_backend: str = "mock"
    auxdet_root: str = ""
    device: str = "cuda:0"
    baseline_config: str = "work_dirs/paper_experiments/01_main_runs/auxdet_baseline_24e/auxdet_r50_fpn_1x_voc.py"
    baseline_checkpoint: str = "work_dirs/paper_experiments/01_main_runs/auxdet_baseline_24e/epoch_24.pth"
    improved_config: str = "configs/auxdet/auxdet_r50_fpn_1x_voc_rahmoe_p2_quality.py"
    improved_checkpoint: str = "work_dirs/paper_experiments/01_main_runs/auxdet_rahmoe_p2_quality_seed42_24e_20261206_101619/best_pascal_voc_mAP_epoch_17.pth"
    max_upload_bytes: int = 20 * 1024 * 1024
    max_image_side: int = 8192
    max_image_pixels: int = 16_000_000
    runtime_root: str = "runtime"

    @property
    def storage_dir(self) -> Path:
        if self.detector_backend not in ('mock', 'auxdet'):
            raise ValueError('不支持的存储模式')
        root = Path(self.runtime_root).expanduser()
        return (root if root.is_absolute() else SYSTEM_ROOT / root).resolve() / self.detector_backend

    @classmethod
    def from_env(cls) -> "Settings":
        defaults = cls()
        return cls(detector_backend=os.getenv("DETECTOR_BACKEND", "mock"),
                   auxdet_root=os.getenv("AUXDET_ROOT", ""),
                   device=os.getenv("DEVICE", defaults.device),
                   runtime_root=os.getenv("SYSTEM_RUNTIME_ROOT", defaults.runtime_root),
                   baseline_config=os.getenv("BASELINE_CONFIG", defaults.baseline_config),
                   baseline_checkpoint=os.getenv("BASELINE_CHECKPOINT", defaults.baseline_checkpoint),
                   improved_config=os.getenv("IMPROVED_CONFIG", defaults.improved_config),
                   improved_checkpoint=os.getenv("IMPROVED_CHECKPOINT", defaults.improved_checkpoint))
