"""On-demand, single-model AuxDet inference; imported only for real mode."""
from copy import deepcopy
from pathlib import Path
import threading
import sys

from app.detectors.base import Detector
from app.schemas import Detection


class AuxDetDetector(Detector):
    def __init__(self, settings):
        if not settings.auxdet_root:
            raise RuntimeError('真实模式必须配置 AUXDET_ROOT；禁止自动降级为模拟模式。')
        self.root = Path(settings.auxdet_root).expanduser().resolve()
        if not self.root.is_dir() or not (self.root / 'mmdet').is_dir():
            raise RuntimeError('AUXDET_ROOT 不是有效的 AuxDet 项目目录。')
        self.settings = settings
        self._lock = threading.RLock()
        self._model = None
        self._pipeline = None
        self.loaded_model = None

    def model_paths(self, model):
        if model not in ('baseline', 'improved'):
            raise ValueError('未知模型 ID')
        def resolve(value):
            path = Path(value).expanduser()
            return (path if path.is_absolute() else self.root / path).resolve()
        return (resolve(getattr(self.settings, model + '_config')),
                resolve(getattr(self.settings, model + '_checkpoint')))

    def files_available(self, model):
        return all(p.is_file() for p in self.model_paths(model))

    def gpu_available(self):
        try:
            import torch
            device = torch.device(self.settings.device)
            return device.type == 'cuda' and torch.cuda.is_available() and (device.index or 0) < torch.cuda.device_count()
        except (ImportError, ValueError, RuntimeError):
            return False

    def close(self):
        with self._lock:
            self._model = self._pipeline = None
            self.loaded_model = None
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    def _load(self, model_id):
        config_path, checkpoint_path = self.model_paths(model_id)
        for path in (config_path, checkpoint_path):
            if not path.is_file():
                raise RuntimeError('模型配置或权重文件不存在：{}'.format(path))
        if not self.gpu_available():
            raise RuntimeError('CUDA 设备不可用或算法依赖缺失，请检查 DEVICE 和 WSL 环境。')
        if str(self.root) not in sys.path:
            sys.path.insert(0, str(self.root))
        import torch
        import mmdet
        if Path(mmdet.__file__).resolve().parent != (self.root / 'mmdet').resolve():
            raise RuntimeError('导入的 mmdet 不属于 AUXDET_ROOT，请检查 PYTHONPATH。')
        from mmengine.config import Config
        from mmengine.runner import load_checkpoint
        from mmcv.transforms import Compose
        from mmdet.registry import MODELS
        from mmdet.utils import register_all_modules
        from mmengine.utils import import_modules_from_strings

        register_all_modules(init_default_scope=True)
        cfg = Config.fromfile(str(config_path))
        if cfg.get('custom_imports'):
            import_modules_from_strings(**cfg.custom_imports)
        steps = deepcopy(cfg.val_dataloader.dataset.pipeline)
        names = [step['type'] for step in steps]
        if names != ['LoadImageFromFile', 'Resize', 'LoadAnnotations', 'PackDetInputs']:
            raise RuntimeError('验证 pipeline 与已审计流程不一致，请先检查：{}'.format(names))
        steps[0] = dict(type='mmdet.LoadImageFromNDArray')
        del steps[2]
        required = {'img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor', 'width', 'height', 'view', 'band_type'}
        if not required.issubset(set(steps[-1].get('meta_keys', ()))):
            raise RuntimeError('验证 pipeline 缺少必要元数据字段。')
        if model_id == 'improved':
            neck, roi = cfg.model.neck, cfg.model.roi_head
            if (not neck.get('enable_rahmoe', False) or neck.get('rahmoe_position') != 'p2_bottleneck'
                    or neck.get('rahmoe_eval_bypass', False)
                    or neck.get('rahmoe_cfg', {}).get('metadata_conditioning_type', 'visual') != 'visual'
                    or not roi.get('quality_enabled', False) or not roi.get('quality_score_fusion_enabled', False)):
                raise RuntimeError('改进模型配置不符合 P2 动态路由和 Quality 融合要求。')
        # Never initialize backbone from a remote pretrained checkpoint.
        cfg.model.backbone.init_cfg = None
        network = MODELS.build(cfg.model)
        load_checkpoint(network, str(checkpoint_path), map_location='cpu', strict=True)
        network.to(torch.device(self.settings.device)).float().eval()
        pipeline = Compose(steps)
        self._model, self._pipeline, self.loaded_model = network, pipeline, model_id

    def detect(self, image, model, view, band_type):
        if model not in ('baseline', 'improved') or view not in ('Air', 'Land', 'Space') or band_type not in ('LWIR', 'NIR', 'SWIR'):
            raise ValueError('模型或元数据不合法')
        with self._lock:
            try:
                if self.loaded_model != model:
                    self.close()
                    self._load(model)
                import numpy as np
                import torch
                # PIL supplies RGB (including EXIF orientation); MMCV loader uses BGR.
                bgr = np.ascontiguousarray(np.asarray(image.convert('RGB'))[:, :, ::-1])
                width, height = image.size
                data = self._pipeline(dict(img=bgr, img_id='upload', width=width, height=height,
                                           view=view, band_type=band_type))
                sample = data['data_samples']
                if any(sample.metainfo.get(k) != v for k, v in
                       dict(width=width, height=height, view=view, band_type=band_type).items()):
                    raise RuntimeError('元数据未正确进入 DetDataSample。')
                with torch.inference_mode():
                    processed = self._model.data_preprocessor(
                        dict(inputs=[data['inputs']], data_samples=[sample]), training=False)
                    outputs = self._model(**processed, mode='predict')
                pred = outputs[0].pred_instances
                boxes = pred.bboxes.cpu().tolist()
                scores = pred.scores.cpu().tolist()
                labels = pred.labels.cpu().tolist()
                if not (len(boxes) == len(scores) == len(labels)):
                    raise RuntimeError('模型预测结果长度不一致。')
                result = []
                for box, score, label in zip(boxes, scores, labels):
                    if label != 0:
                        raise RuntimeError('模型输出非 Target 类别。')
                    result.append(Detection(bbox=tuple(box), score=score))
                return result
            except Exception as exc:
                # Never leave a partially loaded model on GPU after an error.
                self.close()
                message = str(exc)
                if 'out of memory' in message.lower():
                    raise RuntimeError('GPU 显存不足；请释放显存后重试。') from exc
                raise RuntimeError('真实模型推理失败：{}'.format(message)) from exc
