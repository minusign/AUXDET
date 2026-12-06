"""One-pass VOC domain/size analysis, historical audit and paired comparison.

Only analysis artifacts are written. Detector inference, score fusion, bbox
decoding and NMS are unchanged. Heavy dependencies are imported only by run/audit.
Run ``python .../analyze_auxdet_domains.py --help`` for the three subcommands.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.analysis_tools.analyze_rahmoe_routing import (  # noqa: E402
    file_digest, state_digest, write_csv, write_json)

THRESHOLDS = (0.1, 0.3, 0.5, 0.7, 0.9)
# Fixed a priori, before inference. Upper bounds are exclusive, in raw pixels.
SIZE_BINS = ((0., 8., 'tiny_lt8'), (8., 16., 'small_8_16'),
             (16., 32., 'medium_16_32'), (32., None, 'large_ge32'))
SIZE_RULE = dict(coordinates='original XML xyxy; VOC legacy +1 width/height',
                 variable='sqrt((x2-x1+1)*(y2-y1+1))',
                 bins=[dict(lower=a, upper=b, name=c) for a, b, c in SIZE_BINS],
                 selection='fixed before predictions; no model-performance tuning')
EXPECTED_VIEWS = {'Air': 356, 'Land': 378, 'Space': 1266}
EXPECTED_BANDS = {'NIR': 1237, 'LWIR': 755, 'SWIR': 8}
PAIRS = (('D', 'A'), ('C', 'A'), ('B', 'A'), ('D', 'C'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def new_output(root, prefix):
    name = re.sub(r'[^\w.-]+', '_', prefix)
    path = Path(root) / (name + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                         + '_' + uuid4().hex[:8])
    path.mkdir(parents=True, exist_ok=False)
    return path


def domain_key(value):
    """Retain actual labels, including whitespace/case. Never guess a domain."""
    return value if isinstance(value, str) and value else '<missing>'


def size_group(box):
    area = dimensions(box, 1., 1.)['area']
    side = math.sqrt(area)
    return next(name for low, high, name in SIZE_BINS
                if side >= low and (high is None or side < high))


def dimensions(box, width, height):
    if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
        raise ValueError('Invalid GT bbox')
    dx, dy = float(box[2] - box[0]), float(box[3] - box[1])
    if min(dx, dy) < 0 or min(width, height) <= 0:
        raise ValueError('Inverted GT bbox or invalid original image size')
    w, h = dx + 1., dy + 1.
    return dict(width=w, height=h, area=w * h, sqrt_area=math.sqrt(w * h),
                relative_area=w * h / (width * height),
                continuous_width=dx, continuous_height=dy, continuous_area=dx * dy)


def quantiles(values):
    """Linear interpolation at (N-1)*q; independent of numpy version."""
    values = sorted(values)
    result = {}
    for q in (0., .01, .05, .25, .5, .75, .95, .99, 1.):
        p = (len(values) - 1) * q
        lo, hi = math.floor(p), math.ceil(p)
        result[str(q)] = ((values[lo] * (hi - p) + values[hi] * (p - lo))
                          if lo != hi else values[lo]) if values else None
    return result


def dataset_identity(records):
    return [dict(image_id=str(r['img_id']), width=int(r['width']), height=int(r['height']),
                 view=r.get('view'), band_type=r.get('band_type'), instances=r['instances'])
            for r in records]


def training_settings(cfg):
    """Common experimental controls, not architecture or loss definitions."""
    train = cfg.get('train_dataloader', {})
    return dict(train_cfg=cfg.get('train_cfg'), randomness=cfg.get('randomness'),
                optimizer=cfg.get('optim_wrapper'), scheduler=cfg.get('param_scheduler'),
                initialization=dict(load_from=cfg.get('load_from'), resume=cfg.get('resume'),
                                    backbone=cfg.get('model', {}).get('backbone')),
                train_dataloader=train, val_dataloader=cfg.get('val_dataloader'),
                val_evaluator=cfg.get('val_evaluator'))


def checkpoint_provenance(checkpoint, training_config=None):
    """Use checkpoint-embedded resolved config preferentially, never guess one."""
    from mmengine.config import Config
    meta = checkpoint.get('meta', {})
    text = meta.get('cfg', meta.get('config'))
    source, config = None, None
    if isinstance(text, str):
        config = Config.fromstring(text, '.py')
        source = 'checkpoint.meta.cfg/config'
    elif isinstance(text, dict):
        config = Config(text)
        source = 'checkpoint.meta.cfg/config'
    elif training_config:
        config = Config.fromfile(training_config)
        source = 'user-supplied saved training config; association must be verified'
    settings = training_settings(config.to_dict()) if config is not None else None
    return dict(source=source, checkpoint_epoch=meta.get('epoch'),
                checkpoint_iter=meta.get('iter'), checkpoint_seed=meta.get('seed'),
                checkpoint_meta_keys=sorted(meta), settings=settings,
                settings_sha256=digest(settings) if settings else None,
                evidence_complete=bool(settings and source == 'checkpoint.meta.cfg/config'
                                       and meta.get('seed') is not None)), config


def audit(args):
    """Read histories and checkpoint metadata; never select epoch_N by default."""
    from mmengine.config import Config
    import torch
    output = new_output(args.out_root, 'domain_checkpoint_audit')
    reports = []
    for directory in args.experiment_dir:
        directory = Path(directory).resolve()
        if not directory.is_dir():
            reports.append(dict(directory=str(directory), error='directory missing'))
            continue
        histories, uncertain = [], []
        for path in sorted(set(directory.rglob('*.json')) | set(directory.rglob('*.jsonl'))):
            if path.stat().st_size > 100_000_000:
                uncertain.append(str(path) + ': oversized JSON not read')
                continue
            for line in path.read_text(errors='replace').splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                metrics = {k: v for k, v in row.items()
                           if ('AP50' in k or 'mAP' in k) and isinstance(v, (int, float))}
                if metrics:
                    histories.append(dict(file=str(path), epoch=row.get('epoch'),
                                          step=row.get('step'), **metrics))
        # Text logs can provide epoch context missing from scalars.json.
        text_lines = []
        for path in sorted(directory.rglob('*.log')):
            for line in path.read_text(errors='replace').splitlines():
                if 'AP50' in line or 'mAP' in line or 'best checkpoint' in line.lower():
                    text_lines.append(dict(file=str(path), text=line))
        configs = []
        for path in sorted(directory.rglob('*.py')):
            try:
                cfg = Config.fromfile(str(path))
                configs.append(dict(path=str(path), sha256=file_digest(path),
                                    settings=training_settings(cfg.to_dict())))
            except Exception as exc:
                configs.append(dict(path=str(path), error=str(exc)))
        checkpoints = []
        for path in sorted(directory.rglob('*.pth')):
            ckpt = torch.load(str(path), map_location='cpu', weights_only=False)
            provenance, _ = checkpoint_provenance(ckpt)
            checkpoints.append(dict(path=str(path), bytes=path.stat().st_size,
                                    provenance=provenance))
            del ckpt
        best = {}
        for row in histories:
            for key, value in row.items():
                if ('AP50' in key or 'mAP' in key) and isinstance(value, (int, float)):
                    if key not in best or value > best[key][key]:
                        best[key] = row
        reports.append(dict(directory=str(directory), checkpoints=checkpoints,
                            saved_configs=configs, metric_history=histories,
                            highest_logged_values=best, text_log_evidence=text_lines,
                            notes=uncertain + ['step is not assumed to mean epoch; '
                                              'logged best does not prove that checkpoint still exists']))
    write_json(output / 'checkpoint_audit.json', reports)
    print(json.dumps(reports, indent=2, ensure_ascii=False))
    print('Audit saved:', output)


def arrays(record):
    import numpy as np
    ann = {k: np.asarray(record['ann'][k], dtype=np.float32 if 'bbox' in k else np.int64)
           .reshape((-1, 4) if 'bbox' in k else (-1,)) for k in record['ann']}
    dets = np.asarray(record['dets'], dtype=np.float32).reshape(-1, 5)
    return ann, dets


def evaluate_group(records, evaluator):
    """Independent official AP on an image subset, without detector replay."""
    from mmdet.evaluation.functional import eval_map
    from tools.analysis_tools.analyze_auxdet_quality import final_errors, totals
    converted = [arrays(r) for r in records]
    counts = totals([final_errors(a, d) for a, d in converted])
    normal = sum(len(a['bboxes']) for a, _ in converted)
    ap = None
    if records and normal:
        ap, _ = eval_map([[d] for _, d in converted], [a for a, _ in converted],
                         iou_thr=.5, dataset=evaluator['dataset'],
                         eval_mode=evaluator['eval_mode'], nproc=1, logger='silent',
                         use_legacy_coordinate=True)
    return dict(images=len(records), normal_gt=normal,
                ignored_gt=sum(len(a['bboxes_ignore']) for a, _ in converted),
                detections=sum(len(d) for _, d in converted),
                ap50=None if ap is None else float(ap),
                fppi=counts['fp'] / len(records) if records else None,
                small_sample=len(records) < 30, **counts)


def grouped_records(records):
    groups = [('overall', 'all', records)]
    for key in ('view', 'band_type'):
        for label in sorted({domain_key(r.get(key)) for r in records}):
            groups.append((key, label, [r for r in records if domain_key(r.get(key)) == label]))
    for view, band in sorted({(domain_key(r.get('view')), domain_key(r.get('band_type')))
                              for r in records}):
        groups.append(('view_band', json.dumps([view, band], ensure_ascii=False),
                       [r for r in records if (domain_key(r.get('view')),
                                               domain_key(r.get('band_type'))) == (view, band)]))
    return groups


def size_evaluation(records, evaluator):
    """All GT stay present: official scale_ranges ignores out-of-range matches."""
    import numpy as np
    from mmdet.evaluation.functional import eval_map
    from mmdet.evaluation.functional.mean_ap import tpfp_default
    from tools.analysis_tools.analyze_auxdet_quality import final_errors
    converted = [arrays(r) for r in records]
    ranges = [(a, float('inf') if b is None else b) for a, b, _ in SIZE_BINS]
    aps, detail = eval_map([[d] for _, d in converted], [a for a, _ in converted],
                           scale_ranges=ranges, dataset=evaluator['dataset'],
                           eval_mode=evaluator['eval_mode'], iou_thr=.5, nproc=1,
                           use_legacy_coordinate=True, logger='silent')
    tp, fp = np.zeros(len(ranges), dtype=int), np.zeros(len(ranges), dtype=int)
    matched = Counter()
    ignored = Counter()
    for ann, dets in converted:
        t, f = tpfp_default(dets, ann['bboxes'], ann['bboxes_ignore'], .5,
                            [(a*a, b*b) for a, b in ranges], True)
        tp += t.sum(1).astype(int)
        fp += f.sum(1).astype(int)
        for index in final_errors(ann, dets)['matched']:
            matched[size_group(ann['bboxes'][index])] += 1
        ignored.update(size_group(box) for box in ann['bboxes_ignore'])
    result = []
    for i, (low, high, name) in enumerate(SIZE_BINS):
        n = int(detail[0]['num_gts'][i])
        result.append(dict(size_group=name, sqrt_area_lower=low, sqrt_area_upper=high,
                           images=len(records), normal_gt=n, ignored_gt=ignored[name],
                           detections=sum(len(d) for _, d in converted),
                           ap50=float(aps[i]) if n else None, tp=int(tp[i]), fp=int(fp[i]),
                           fn=n-int(tp[i]), precision=float(tp[i]/(tp[i]+fp[i]))
                           if tp[i]+fp[i] else 0., recall=float(tp[i]/n) if n else None,
                           fppi=float(fp[i]/len(records)),
                           global_matching_tp=matched[name],
                           global_matching_recall=matched[name]/n if n else None,
                           miss_rate=1.-matched[name]/n if n else None,
                           small_sample=n < 30,
                           definition='official eval_map scale_ranges; all GT retained'))
    return result


def inference_signature(cfg):
    val = deepcopy(cfg.val_dataloader.to_dict() if hasattr(cfg.val_dataloader, 'to_dict')
                   else dict(cfg.val_dataloader))
    # Root locations differ across machines; they are not preprocessing rules.
    val['dataset'].pop('data_root', None)
    return dict(val_dataloader=val, val_evaluator=dict(cfg.val_evaluator),
                data_preprocessor=cfg.model.get('data_preprocessor'),
                test_cfg=cfg.model.get('test_cfg'))


def run(args):
    import numpy as np
    import torch
    import mmcv
    import mmengine
    from mmengine.config import Config
    from mmengine.runner import Runner, load_checkpoint, set_random_seed
    from mmdet.registry import METRICS, MODELS
    from mmdet.utils import register_all_modules
    from tools.analysis_tools.analyze_auxdet_quality import original_annotation, final_errors, totals

    if args.smoke_test not in (0, 8):
        raise ValueError('Use --smoke-test 8, or omit it for full validation')
    if torch.device(args.device).type == 'cuda' and os.environ.get(
            'CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise ValueError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before Python starts')
    register_all_modules(init_default_scope=True)
    set_random_seed(args.seed, deterministic=True)
    cfg = Config.fromfile(args.config)
    loader_cfg = deepcopy(cfg.val_dataloader)
    if 'dataset' in loader_cfg.dataset or 'datasets' in loader_cfg.dataset:
        raise ValueError('Only the current direct VOC validation dataset is supported')
    loader_cfg.dataset.data_root = args.data_root
    cfg.val_dataloader = loader_cfg
    if [t['type'] for t in loader_cfg.dataset.pipeline] != [
            'LoadImageFromFile', 'Resize', 'LoadAnnotations', 'PackDetInputs']:
        raise ValueError('Re-audit original GT coordinates before using a different pipeline')
    if loader_cfg.sampler.get('shuffle', False) or loader_cfg.get('drop_last', False):
        raise ValueError('Require an ordered complete validation loader')
    loader = Runner.build_dataloader(loader_cfg, seed=args.seed)
    dataset = loader.dataset
    if type(dataset).__name__ != 'VSBWILDVOCDetDataset' or len(dataset.metainfo['classes']) != 1:
        raise ValueError('Requires the audited single-class VSBWILDVOCDetDataset')
    raw_records = [dataset.get_data_info(i) for i in range(len(dataset))]
    identity = dataset_identity(raw_records)
    if len({r['image_id'] for r in identity}) != len(identity):
        raise ValueError('Duplicate image_id')
    normal = sum(not x.get('ignore_flag', 0) for r in identity for x in r['instances'])
    if len(identity) != args.expected_images or normal != args.expected_gt:
        raise ValueError(f'Stop comparison: actual images/GT={len(identity)}/{normal}; '
                         f'expected={args.expected_images}/{args.expected_gt}')
    views = dict(Counter(domain_key(r['view']) for r in identity))
    bands = dict(Counter(domain_key(r['band_type']) for r in identity))
    print(f'Full split: images={len(identity)}, normal GT={normal}, '
          f'view={views}, band_type={bands}', flush=True)
    warnings = []
    if views != EXPECTED_VIEWS or bands != EXPECTED_BANDS:
        warnings.append('Actual domain counts differ from historical counts; inspect metadata. '
                        'No field mapping or relabelling applied.')
    output = new_output(args.out_root, 'domain_analysis_' + args.model_name)
    print('New output directory:', output, flush=True)
    cfg.dump(str(output / 'resolved_config.py'))
    # Before constructing the model or looking at performance: commit size rules/distribution.
    size_rows = []
    for r in identity:
        for index, instance in enumerate(r['instances']):
            size_rows.append(dict(image_id=r['image_id'], gt_index=index,
                                  ignored=bool(instance.get('ignore_flag', 0)),
                                  size_group=size_group(instance['bbox']),
                                  **dimensions(instance['bbox'], r['width'], r['height'])))
    write_csv(output / 'gt_size_distribution.csv', size_rows)
    normal_sizes = [r for r in size_rows if not r['ignored']]
    size_distribution = {key: quantiles([r[key] for r in normal_sizes]) for key in
                         ('width', 'height', 'area', 'sqrt_area', 'relative_area')}
    write_json(output / 'size_rules.json', dict(rule=SIZE_RULE, quantiles=size_distribution,
               normal_gt_counts=dict(Counter(r['size_group'] for r in normal_sizes))))
    if args.smoke_test:
        loader_cfg = deepcopy(loader_cfg)
        loader_cfg.dataset.indices = list(range(8))
        loader = Runner.build_dataloader(loader_cfg, seed=args.seed)
    metric = METRICS.build(cfg.val_evaluator)
    metric.dataset_meta = dataset.metainfo
    if metric.metric != 'mAP' or metric.iou_thrs != [.5] or metric.scale_ranges is not None:
        raise ValueError('Requires original ungrouped single-IoU VOCMetric')
    eval_dataset = ('voc' if dataset.metainfo.get('dataset_type') in ('VOC2007', 'VOC2012')
                    else tuple(dataset.metainfo['classes']))
    evaluator = dict(dataset=eval_dataset, eval_mode=metric.eval_mode)
    model = MODELS.build(cfg.model)
    checkpoint_sha = file_digest(args.checkpoint)
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu', strict=True)
    provenance, training_cfg = checkpoint_provenance(checkpoint, args.training_config)
    if training_cfg is not None:
        training_cfg.dump(str(output / 'checkpoint_training_config.py'))
        if training_cfg.get('val_dataloader') and training_cfg.get('val_evaluator'):
            training_inference = inference_signature(training_cfg)
            if training_inference != inference_signature(cfg):
                warnings.append('Selected inference config differs from checkpoint training '
                                'validation settings. Inspect saved configs; do not identify '
                                'this AP with a historical logged AP without verification.')
    del checkpoint
    model.to(args.device).eval()
    neck, roi = model.neck, model.roi_head
    if getattr(neck, 'rahmoe_eval_bypass', False):
        raise ValueError('Only normal inference: disable MoE bypass in the supplied config')
    if getattr(roi, 'quality_enabled', False) and not roi.quality_score_fusion_enabled:
        raise ValueError('Only normal inference: Quality score fusion must be enabled')
    if getattr(neck, 'enable_rahmoe', False):
        if (neck.rahmoe.metadata_conditioning_type != 'visual'
                or getattr(neck, 'heatmap_enabled', False)
                or getattr(neck, 'heatmap_gate_enabled', False)):
            raise ValueError('This four-model comparison requires the trained visual P2 RAHMoE '
                             'configuration; do not override its model settings here')
    state_before = state_digest(model)
    records, coordinate_checks = [], []
    with torch.inference_mode():
        for raw in loader:
            processed = model.data_preprocessor(raw, training=False)
            samples = model(**processed, mode='predict')
            for sample in samples:
                expected = identity[len(records)]
                meta = sample.metainfo
                if str(meta['img_id']) != expected['image_id']:
                    raise ValueError('Sampler order mismatch')
                for key in ('view', 'band_type', 'width', 'height'):
                    if meta[key] != expected[key]:
                        raise ValueError(f'Metadata changed before model: {key}')
                if tuple(meta['ori_shape'][:2]) != (expected['height'], expected['width']):
                    raise ValueError('XML dimensions disagree with actual original image')
                ann = original_annotation(sample, False)
                for suffix, ignored in (('', False), ('_ignore', True)):
                    boxes = [x['bbox'] for x in expected['instances']
                             if bool(x.get('ignore_flag', 0)) == ignored]
                    np.testing.assert_allclose(ann['bboxes'+suffix],
                                               np.asarray(boxes).reshape(-1, 4), rtol=0, atol=1e-5)
                pred = sample.pred_instances
                if torch.any(pred.labels != 0):
                    raise ValueError('Unexpected detection class')
                dets = np.column_stack((pred.bboxes.cpu().numpy(), pred.scores.cpu().numpy()))
                if not np.isfinite(dets).all() or np.any(dets[:, 2:4] < dets[:, :2]):
                    raise ValueError('Invalid final detection bbox/score')
                records.append(dict(image_id=expected['image_id'], img_path=meta['img_path'],
                                    width=expected['width'], height=expected['height'],
                                    view=expected['view'], band_type=expected['band_type'],
                                    ann={k: v.tolist() for k, v in ann.items()}, dets=dets.tolist()))
                if len(coordinate_checks) < 8:
                    coordinate_checks.append(dict(image_id=expected['image_id'],
                        ori_shape=list(meta['ori_shape']), img_shape=list(meta['img_shape']),
                        scale_factor=list(meta['scale_factor']), gt=ann['bboxes'][:3].tolist(),
                        final_original=dets[:3].tolist()))
            metric.process(raw, [s.to('cpu').to_dict() for s in samples])
            print(f'Normal inference: {len(records)}/{len(loader.dataset)}', flush=True)
    if len(records) != len(loader.dataset):
        raise ValueError('Incomplete validation inference')
    if state_digest(model) != state_before:
        raise RuntimeError('Model state changed during analysis')
    official = {k: float(v) for k, v in metric.evaluate(len(records)).items()}
    with gzip.open(output / 'predictions.jsonl.gz', 'xt', encoding='utf-8') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    results, threshold_rows = [], []
    for kind, label, members in grouped_records(records):
        stats = evaluate_group(members, evaluator)
        results.append(dict(group_type=kind, group=label, **stats))
        for threshold in THRESHOLDS:
            counts = totals([final_errors(*arrays(r), threshold=threshold) for r in members])
            threshold_rows.append(dict(group_type=kind, group=label, threshold=threshold,
                                       images=len(members), normal_gt=stats['normal_gt'],
                                       ignored_gt=stats['ignored_gt'],
                                       detections=sum(sum(d[4] >= threshold for d in r['dets'])
                                                      for r in members),
                                       fppi=counts['fp']/len(members), **counts))
    computed_ap = results[0]['ap50']
    if computed_ap is None or not math.isclose(computed_ap, official[metric.prefix + '/mAP'],
                                              abs_tol=1e-7, rel_tol=0):
        raise ValueError('Cached eval_map does not reproduce official VOCMetric mAP')
    files = dict(overall='overall_metrics.csv', view='per_view_metrics.csv',
                 band_type='per_band_metrics.csv', view_band='per_view_band_metrics.csv')
    for kind, filename in files.items():
        write_csv(output / filename, [r for r in results if r['group_type'] == kind])
    write_csv(output / 'threshold_analysis.csv', threshold_rows)
    write_csv(output / 'per_size_metrics.csv', size_evaluation(records, evaluator))
    per_image = []
    for r in records:
        for threshold in (0.,) + THRESHOLDS:
            stats = final_errors(*arrays(r), threshold=threshold)
            stats.pop('predictions'); stats.pop('matched')
            per_image.append(dict(image_id=r['image_id'], view=r['view'], band_type=r['band_type'],
                                  threshold=threshold, normal_gt=len(r['ann']['bboxes']),
                                  ignored_gt=len(r['ann']['bboxes_ignore']),
                                  detections=sum(d[4] >= threshold for d in r['dets']), **stats))
    write_csv(output / 'per_image_errors.csv', per_image)
    try:
        git = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        status = subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True)
    except (OSError, subprocess.CalledProcessError):
        git, status = None, 'unavailable'
    summary = dict(schema=1, model_name=args.model_name, smoke_only=bool(args.smoke_test),
        output=str(output.resolve()), config=str(Path(args.config).resolve()),
        config_sha256=file_digest(args.config), resolved_config_sha256=file_digest(output/'resolved_config.py'),
        checkpoint=str(Path(args.checkpoint).resolve()), checkpoint_sha256=checkpoint_sha,
        provenance=provenance, official_metrics=official, overall=results[0],
        git_commit=git, git_status=status, seed=args.seed, device=args.device,
        analysis_script_sha256=file_digest(Path(__file__)),
        evaluator_source_sha256=file_digest(ROOT/'mmdet/evaluation/functional/mean_ap.py'),
        precision='FP32; autocast disabled by default; no AMP context',
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        torch=torch.__version__, mmcv=mmcv.__version__, mmengine=mmengine.__version__,
        gpu=torch.cuda.get_device_name(torch.device(args.device)) if str(args.device).startswith('cuda') else None,
        cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        model_state_unchanged=True, thresholds=list(THRESHOLDS), iou_threshold=.5,
        prediction_format='one foreground class Target (label=0); each det is [x1,y1,x2,y2,score]',
        size_rule=SIZE_RULE, size_quantiles=size_distribution, evaluator=evaluator,
        dataset_sha256=digest(identity),
        dataset_fingerprint_scope='ordered full split IDs, raw domains, XML dimensions, '
                                  'parsed bbox/class/ignore instances; excludes image bytes and paths',
        split=str(dataset.ann_file), split_sha256=file_digest(dataset.ann_file),
        full_split_images=len(identity), full_split_normal_gt=normal,
        full_split_view_counts=views, full_split_band_counts=bands,
        predictions_sha256=file_digest(output/'predictions.jsonl.gz'),
        inference_settings=inference_signature(cfg),
        coordinates=coordinate_checks, warnings=warnings,
        model_switches=dict(rahmoe_enabled=getattr(neck, 'enable_rahmoe', False),
                           rahmoe_position=getattr(neck, 'rahmoe_position', None),
                           quality_enabled=getattr(roi, 'quality_enabled', False),
                           quality_fusion=getattr(roi, 'quality_score_fusion_enabled', None)))
    write_json(output / 'domain_summary.json', summary)
    report = [f'# Domain analysis: {args.model_name}',
              '**SMOKE ONLY — excluded from paper comparisons.**' if args.smoke_test else 'Full validation run.',
              f'Git: `{git}`; checkpoint SHA256: `{checkpoint_sha}`.',
              f'Config: `{args.config}`; checkpoint: `{args.checkpoint}`.',
              f'Split: `{dataset.ann_file}`; analyzed {len(records)} images; normal GT {results[0]["normal_gt"]}.',
              f'Official unrounded AP50/mAP: {computed_ap!r}. All AP values use [0,1].',
              'TP/FP use official tpfp_default, IoU>=0.5, VOC +1, class-aware one-to-one matching. '
              'Difficult matches are ignored. Recall/precision with zero denominator are 0 in count tables. '
              'Domain AP with no normal GT is null. Main tables use every final detector output; '
              'threshold tables only filter cached post-NMS scores at >=0.1/0.3/0.5/0.7/0.9.',
              'Domain AP independently uses original eval_map and is never averaged to obtain overall AP. '
              'SWIR (historically 8 images) and all groups <30 images/GT are small-sample results.',
              'Size bins: sqrt(raw legacy area) [0,8), [8,16), [16,32), [32,infinity). '
              'Rules and GT-only quantiles were saved before model inference. Continuous geometric '
              'dimensions are also saved. Boundaries are a priori, not fitted to model performance; '
              'small/empty bins remain reported. Official size AP retains all GT and uses scale_ranges. '
              'Size FP is scale-range-specific; detections column is all final boxes, not TP+FP. '
              'global_matching_recall/miss_rate groups ordinary one-to-one TP by GT size.',
              'Raw XML view/band/width/height were checked at model input. Original AuxDet M2DM '
              'consumes them; this is not an intervention isolating metadata causality.',
              'Fingerprint covers parsed annotations/metadata and split order, not image contents. '
              'CPU cache keeps all images and final boxes, suitable for paired visualization without selection.',
              'No architecture or weights changed. Check training provenance before attributing differences. '
              'Current source config alone does not establish historical training epochs or initialization.',
              *warnings]
    (output/'report.md').write_text('\n\n'.join(report)+'\n', encoding='utf-8')
    print('Completed:', output, flush=True)


def validate_comparison(summaries, caches):
    if set(summaries) != set('ABCD'):
        raise ValueError('Require exactly A, B, C, D')
    base = summaries['A']
    for label, summary in summaries.items():
        expected_moe, expected_quality = label in 'BD', label in 'CD'
        switches = summary['model_switches']
        if (switches['rahmoe_enabled'] != expected_moe or
                switches['quality_enabled'] != expected_quality or
                (expected_moe and switches['rahmoe_position'] != 'p2_bottleneck') or
                (expected_quality and not switches['quality_fusion'])):
            raise ValueError(f'{label}: actual model switches do not match A/B/C/D roles')
        if summary['smoke_only']:
            raise ValueError('Smoke results must not enter paper comparisons')
        for key in ('dataset_sha256', 'size_rule', 'thresholds', 'evaluator',
                    'inference_settings', 'seed', 'precision', 'evaluator_source_sha256',
                    'analysis_script_sha256', 'deterministic_algorithms',
                    'cuda_matmul_allow_tf32', 'cudnn_allow_tf32'):
            if summary[key] != base[key]:
                raise ValueError(f'Not comparable: {label} differs on {key}')
        ids = [r['image_id'] for r in caches[label]]
        if len(ids) != len(set(ids)) or len(ids) != summary['full_split_images']:
            raise ValueError('Duplicate/missing cached image IDs')
        actual_gt = sum(len(r['ann']['bboxes']) for r in caches[label])
        if actual_gt != summary['full_split_normal_gt']:
            raise ValueError('Cached normal GT count differs from validated full split')
    def identity(r):
        return {k: r[k] for k in ('image_id', 'width', 'height', 'view', 'band_type', 'ann')}
    reference = {r['image_id']: identity(r) for r in caches['A']}
    for label in 'BCD':
        if {r['image_id']: identity(r) for r in caches[label]} != reference:
            raise ValueError(f'{label}: cached GT/metadata/image IDs disagree')


def summarize(args):
    import csv
    directories = dict(zip('ABCD', (Path(args.a), Path(args.b), Path(args.c), Path(args.d))))
    summaries, caches, tables, images, thresholds = {}, {}, {}, {}, []
    for label, directory in directories.items():
        summaries[label] = json.loads((directory/'domain_summary.json').read_text())
        if file_digest(directory/'predictions.jsonl.gz') != summaries[label]['predictions_sha256']:
            raise ValueError(f'{label}: prediction cache SHA256 mismatch')
        with gzip.open(directory/'predictions.jsonl.gz', 'rt', encoding='utf-8') as stream:
            caches[label] = [json.loads(line) for line in stream]
        tables[label] = {}
        for filename in ('overall_metrics.csv', 'per_view_metrics.csv', 'per_band_metrics.csv',
                         'per_view_band_metrics.csv', 'per_size_metrics.csv'):
            with (directory/filename).open(newline='') as stream:
                for row in csv.DictReader(stream):
                    key = ('size', row['size_group']) if filename == 'per_size_metrics.csv' else (
                        row['group_type'], row['group'])
                    tables[label][key] = row
        with (directory/'per_image_errors.csv').open(newline='') as stream:
            images[label] = {(r['image_id'], r['threshold']): r for r in csv.DictReader(stream)}
        with (directory/'threshold_analysis.csv').open(newline='') as stream:
            thresholds.extend(dict(model=label, **r) for r in csv.DictReader(stream))
    validate_comparison(summaries, caches)
    if any(set(tables[k]) != set(tables['A']) or set(images[k]) != set(images['A']) for k in 'BCD'):
        raise ValueError('Missing domain/size/image/threshold rows')
    output = new_output(args.out_root, 'domain_comparison')
    common, deltas, per_image = [], [], []
    provenance_status = {}
    for left, right in PAIRS:
        p, q = summaries[left]['provenance'], summaries[right]['provenance']
        verified = (p['evidence_complete'] and q['evidence_complete'] and
                    p['settings_sha256'] == q['settings_sha256'] and
                    p['checkpoint_seed'] == q['checkpoint_seed'])
        provenance_status[left+'-'+right] = ('recorded common training controls agree; '
                                            'still not metadata causality proof' if verified else
                                            'descriptive only: training controls differ or are unverified')
    for kind, group in sorted(tables['A']):
        for label in 'ABCD':
            common.append(dict(model=label, model_name=summaries[label]['model_name'],
                               **tables[label][kind, group]))
        for left, right in PAIRS:
            p, q = tables[left][kind, group], tables[right][kind, group]
            ap = float(p['ap50'])-float(q['ap50']) if p['ap50'] and q['ap50'] else None
            deltas.append(dict(group_type=kind, group=group, comparison=left+'-'+right,
                               ap50_delta=ap, ap50_percentage_point_delta=100*ap if ap is not None else None,
                               interpretation=provenance_status[left+'-'+right]))
    for key in sorted(images['A']):
        for left, right in PAIRS:
            p, q = images[left][key], images[right][key]
            per_image.append(dict(image_id=key[0], threshold=key[1], comparison=left+'-'+right,
                                   view=p['view'], band_type=p['band_type'],
                                   **{name+'_delta': int(p[name])-int(q[name]) for name in ('tp','fp','fn')}))
    # All models/all images, including unchanged and degraded cases, stay in source caches.
    fields = list(dict.fromkeys(key for row in common for key in row))
    write_csv(output/'four_model_metrics.csv', common, fields=fields)
    write_csv(output/'four_model_threshold_metrics.csv', thresholds)
    write_csv(output/'domain_deltas.csv', deltas)
    write_csv(output/'paired_per_image_changes.csv', per_image)
    indexes = {key: {r['image_id']: r for r in value} for key, value in caches.items()}
    with gzip.open(output/'paired_predictions.jsonl.gz', 'xt', encoding='utf-8') as stream:
        for r in caches['A']:
            paired = {k: v for k, v in r.items() if k != 'dets'}
            paired['predictions'] = {key: indexes[key][r['image_id']]['dets'] for key in 'ABCD'}
            stream.write(json.dumps(paired, ensure_ascii=False, allow_nan=False)+'\n')
    write_json(output/'comparison_manifest.json', dict(
        inputs={k: str(v.resolve()) for k, v in directories.items()},
        input_summaries_sha256={k: file_digest(v/'domain_summary.json') for k,v in directories.items()},
        checkpoint_sha256={k: v['checkpoint_sha256'] for k,v in summaries.items()},
        provenance_status=provenance_status, dataset_sha256=summaries['A']['dataset_sha256'],
        paired_predictions_sha256=file_digest(output/'paired_predictions.jsonl.gz')))
    (output/'report.md').write_text(
        '# Four-model paired comparison\n\nAll rows use aligned image IDs and identical GT, '
        'size rules, inference settings and evaluation definitions. Smoke runs are rejected. '
        'AP is [0,1]; percentage-point deltas are separately named. No domain averaging. '
        'SWIR has very few images; small-group estimates are unstable.\n\n'
        + '\n\n'.join(f'{pair}: {status}' for pair,status in provenance_status.items())
        + '\n\npaired_predictions.jsonl.gz retains every image with all four models\' '
        'final bbox/score arrays for future side-by-side visualization, including worse '
        'and unchanged cases. '
        'Annotations/metadata are fingerprinted; image pixel bytes are not.\n', encoding='utf-8')
    print('Comparison saved:', output)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('audit', help='Read historical logs, configs and checkpoint metadata')
    a.add_argument('--experiment-dir', action='append', required=True)
    a.add_argument('--out-root', type=Path, default=ROOT/'work_dirs/paper_experiments/03_error_analysis')
    r = sub.add_parser('run', help='One normal validation pass, then cached domain evaluations')
    for arg in ('config', 'checkpoint', 'data-root', 'model-name'):
        r.add_argument('--'+arg, required=True)
    r.add_argument('--training-config', help='Verified saved training config if checkpoint lacks one')
    r.add_argument('--device', default='cuda:0')
    r.add_argument('--seed', type=int, default=42)
    r.add_argument('--expected-images', type=int, default=2000)
    r.add_argument('--expected-gt', type=int, default=4884)
    r.add_argument('--smoke-test', type=int, default=0, help='Only 8 is accepted; excluded from paper')
    r.add_argument('--out-root', type=Path, default=ROOT/'work_dirs/paper_experiments/03_error_analysis')
    s = sub.add_parser('summarize', help='Strictly aligned four-model cached comparison')
    for label in 'abcd':
        s.add_argument('--'+label, required=True, help='Completed full run output directory')
    s.add_argument('--out-root', type=Path, default=ROOT/'work_dirs/paper_experiments/07_paper_results/tables')
    return p


def main():
    args = parser().parse_args()
    {'audit': audit, 'run': run, 'summarize': summarize}[args.command](args)


if __name__ == '__main__':
    main()
