#!/usr/bin/env python3
"""Compare one service prediction with the original validation pipeline in WSL."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))

from PIL import Image, ImageOps
from app.config import Settings
from app.detectors.auxdet_detector import AuxDetDetector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['baseline', 'improved'], required=True)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--view', choices=['Air', 'Land', 'Space'], required=True)
    parser.add_argument('--band-type', choices=['LWIR', 'NIR', 'SWIR'], required=True)
    parser.add_argument('--output', type=Path, required=True, help='New JSON file; never overwritten')
    args = parser.parse_args()
    settings = Settings.from_env()
    if settings.detector_backend != 'auxdet':
        raise SystemExit('Set DETECTOR_BACKEND=auxdet and AUXDET_ROOT before running.')
    if args.output.exists():
        raise SystemExit('Output already exists; choose a new path.')
    detector = AuxDetDetector(settings)
    try:
        if not detector.gpu_available():
            raise RuntimeError('CUDA not available')
        if str(detector.root) not in sys.path:
            sys.path.insert(0, str(detector.root))
        import mmdet
        if Path(mmdet.__file__).resolve().parent != (detector.root / 'mmdet').resolve():
            raise RuntimeError('Imported mmdet does not belong to AUXDET_ROOT')
        from mmengine.config import Config
        from mmdet.registry import DATASETS
        import numpy as np
        import torch
        from mmdet.utils import register_all_modules
        register_all_modules(init_default_scope=True)
        cfg = Config.fromfile(str(detector.model_paths(args.model)[0]))
        dataset_cfg = cfg.val_dataloader.dataset.copy()
        dataset_cfg.data_root = str(args.data_root.resolve())
        dataset = DATASETS.build(dataset_cfg)
        image_path = args.image.resolve()
        matches = [(i, dataset.get_data_info(i)) for i in range(len(dataset))
                   if Path(dataset.get_data_info(i)['img_path']).resolve() == image_path]
        if len(matches) != 1:
            raise RuntimeError('Image must occur exactly once in the configured validation split.')
        index, record = matches[0]
        if record['view'] != args.view or record['band_type'] != args.band_type:
            raise RuntimeError('Provided view/band differ from actual XML metadata: {} / {}'.format(record['view'], record['band_type']))
        with Image.open(image_path) as original:
            with ImageOps.exif_transpose(original) as oriented:
                image = oriented.convert('RGB')
        try:
            if image.size != (record['width'], record['height']):
                raise RuntimeError('Decoded dimensions disagree with XML.')
            outputs = detector.detect(image, args.model, args.view, args.band_type)
        finally:
            image.close()
        # Run the original dataset validation path independently on the same model.
        raw = dataset[index]
        meta = raw['data_samples'].metainfo
        if any(meta.get(k) != record[k] for k in ('width', 'height', 'view', 'band_type')):
            raise RuntimeError('Original pipeline metadata differs from XML.')
        with torch.inference_mode():
            batch = detector._model.data_preprocessor(dict(inputs=[raw['inputs']], data_samples=[raw['data_samples']]), training=False)
            ref = detector._model(**batch, mode='predict')[0].pred_instances
        service = np.asarray([list(d.bbox) + [d.score] for d in outputs], dtype=np.float64).reshape(-1, 5)
        reference = np.concatenate([ref.bboxes.cpu().numpy(), ref.scores.cpu().numpy()[:, None]], axis=1).reshape(-1, 5)
        shape_equal = service.shape == reference.shape
        max_diff = float(np.max(np.abs(service - reference))) if shape_equal and service.size else (0.0 if shape_equal else None)
        within = bool(shape_equal and np.allclose(service, reference, rtol=1e-4, atol=1e-3))
        coords_ok = bool(np.isfinite(service).all() and (not service.size or
            ((service[:, 0] >= 0).all() and (service[:, 1] >= 0).all() and
             (service[:, 2] <= record['width']).all() and (service[:, 3] <= record['height']).all() and
             (service[:, 2] >= service[:, 0]).all() and (service[:, 3] >= service[:, 1]).all() and
             (service[:, 4] >= 0).all() and (service[:, 4] <= 1).all())))
        result = dict(model=args.model, image_id=str(record['img_id']), image=str(image_path),
                      view=args.view, band_type=args.band_type, original_size=[record['width'], record['height']],
                      input_shape=list(batch['inputs'].shape), original_pipeline_metainfo=dict(meta),
                      config=str(detector.model_paths(args.model)[0]), checkpoint=str(detector.model_paths(args.model)[1]),
                      device=settings.device, service_detections=service.tolist(), reference_detections=reference.tolist(),
                      same_count=shape_equal, max_abs_difference=max_diff, allclose=within, valid_coordinates=coords_ok,
                      note='Independent validation pipeline comparison on one image; not an AP evaluation.')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2, default=str)
        print('Saved:', args.output, 'count:', len(outputs), 'same_count:', shape_equal,
              'max_abs_difference:', max_diff, 'allclose:', within, 'valid_coordinates:', coords_ok)
        if not within or not coords_ok:
            raise SystemExit('Comparison failed: inspect saved JSON. Different image decoders/EXIF or numerical differences may require investigation.')
    finally:
        detector.close()


if __name__ == '__main__':
    main()
