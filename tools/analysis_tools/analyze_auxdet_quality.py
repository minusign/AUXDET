"""Inference-only Quality Head interpretation and paired fusion ablation.

No detector method is replaced. Passive hooks capture one aligned RoI batch;
the existing BBoxHead decodes candidates and performs normal detector NMS.
Both final detection modes use the same loaded model and preprocessed images.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.analysis_tools.analyze_auxdet_errors import (  # noqa: E402
    _pipeline_resizes_loaded_boxes, iou_matrix)
from tools.analysis_tools.analyze_rahmoe_routing import (  # noqa: E402
    file_digest, scale_xyxy, state_digest, write_csv, write_json)

THRESHOLDS = (0.1, 0.3, 0.5, 0.7, 0.9)
IOU_BINS = ((0., 0., 'zero'), (0., .1, '(0,.1)'), (.1, .3, '[.1,.3)'),
            (.3, .5, '[.3,.5)'), (.5, .7, '[.5,.7)'),
            (.7, 1.000001, '[.7,1]'))
SCORE_BINS = ((0., .1), (.1, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.000001))


@contextmanager
def fusion_mode(roi, enabled):
    """Toggle only inference score fusion, retaining all trained parameters."""
    previous = roi.quality_score_fusion_enabled
    roi.quality_score_fusion_enabled = bool(enabled)
    try:
        yield
    finally:
        roi.quality_score_fusion_enabled = previous


class CandidateCapture:
    """Passive tensor hooks; no feature replay and no hook return overrides."""

    def __init__(self, roi):
        self.roi = roi
        self.handles = []
        self.pending = {}
        self.calls = Counter()

    def _save(self, key, value):
        import torch
        if self.roi.training or torch.is_grad_enabled():
            raise RuntimeError('Candidate capture requires eval and no gradients')
        if key in self.pending:
            raise RuntimeError(f'Repeated {key} call in one prediction batch')
        self.pending[key] = value
        self.calls[key] += 1

    def _rois(self, module, inputs, output):
        self._save('rois', inputs[1].detach().clone())

    def _bbox(self, module, inputs, output):
        cls, delta = output
        if delta is not None and not hasattr(delta, 'detach'):
            raise ValueError('Only current tensor bbox regression is supported')
        self._save('cls', cls.detach().clone())
        self._save('delta', None if delta is None else delta.detach().clone())

    def _quality(self, module, inputs, output):
        self._save('quality', output.detach().clone())

    def __enter__(self):
        if self.roi.training or self.roi.quality_head is None:
            raise ValueError('An enabled eval-mode Quality Head is required')
        try:
            for module, hook in ((self.roi.bbox_roi_extractor, self._rois),
                                 (self.roi.bbox_head, self._bbox),
                                 (self.roi.quality_head, self._quality)):
                self.handles.append(module.register_forward_hook(hook))
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.pending.clear()

    def pop(self, metas):
        """Native decode, clip and inverse scale; retain original RoI order."""
        import torch
        captured, self.pending = self.pending, {}
        if not captured:  # StandardRoIHead skips all three modules for no RoIs.
            return [empty_candidates() for _ in metas]
        if set(captured) != {'rois', 'cls', 'delta', 'quality'}:
            raise RuntimeError(f'Incomplete candidate capture: {list(captured)}')
        rois, cls = captured['rois'], captured['cls']
        delta, quality = captured['delta'], captured['quality']
        if cls.shape != (len(rois), 2) or quality.shape != (len(rois), 1):
            raise ValueError('Expected one foreground class and one q per RoI')
        if delta is not None and delta.shape != (len(rois), 4):
            raise ValueError('Expected current single-class four-coordinate regression')
        if not all(torch.isfinite(v).all().item() for v in
                   (rois, cls, quality) + (() if delta is None else (delta,))):
            raise ValueError('Non-finite raw RoI/class/quality/regression tensors')
        groups = split_roi_indices(rois[:, 0].cpu().numpy(), len(metas))
        roi_parts = tuple(rois[index] for index in groups)
        cls_parts = tuple(cls[index] for index in groups)
        delta_parts = tuple(None if delta is None else delta[index] for index in groups)
        # Same repository API as normal inference; cfg=None ONLY returns the
        # pre-NMS decoded candidates. It does not replace the detector's NMS.
        decoded = self.roi.bbox_head.predict_by_feat(
            rois=roi_parts, cls_scores=cls_parts, bbox_preds=delta_parts,
            batch_img_metas=metas, rcnn_test_cfg=None, rescale=True)
        safe_cls = torch.nan_to_num(cls.float(), nan=0., posinf=20., neginf=-20.)
        p = safe_cls.softmax(-1)[:, 0]
        q = torch.nan_to_num(quality.float(), nan=0., posinf=20., neginf=-20.)
        q = q.sigmoid().clamp(1e-6, 1.)[:, 0]
        s = self.roi._fuse_cls_scores(cls, quality, self.roi.quality_alpha).softmax(-1)[:, 0]
        torch.testing.assert_close(
            s, (p * q.pow(self.roi.quality_alpha)).clamp(1e-6, 1. - 1e-6),
            atol=2e-6, rtol=2e-6)
        result = []
        for index, meta, raw in zip(groups, metas, decoded):
            boxes = raw.bboxes.detach().cpu().numpy().reshape(-1, 4)
            if len(boxes) != len(index):
                raise RuntimeError('Native candidate decode changed RoI row count')
            torch.testing.assert_close(raw.scores[:, 0].float(), p[index],
                                       atol=2e-6, rtol=2e-6)
            result.append(dict(
                boxes=boxes,
                proposals=rois[index, 1:].cpu().numpy() / scale_xyxy(meta),
                p=p[index].cpu().numpy(), q=q[index].cpu().numpy(),
                s=s[index].cpu().numpy()))
        return result


def split_roi_indices(batch_ids, batch_size):
    """Validate image-major RoI order, including images with zero proposals."""
    ids = np.asarray(batch_ids)
    if (not np.isfinite(ids).all() or np.any(ids != ids.astype(np.int64))
            or np.any(ids < 0) or np.any(ids >= batch_size)
            or np.any(ids[1:] < ids[:-1])):
        raise ValueError('Invalid or non-image-major RoI batch IDs')
    return [np.flatnonzero(ids == i) for i in range(batch_size)]


def empty_candidates():
    return dict(boxes=np.empty((0, 4), np.float32),
                proposals=np.empty((0, 4), np.float32),
                **{key: np.empty(0, np.float32) for key in ('p', 'q', 's')})


def original_annotation(sample, gt_is_resized):
    """Copy annotations; never mutate data sent to model or VOCMetric."""
    ann = {}
    for inst_name, suffix in (('gt_instances', ''), ('ignored_instances', '_ignore')):
        inst = getattr(sample, inst_name)
        boxes = inst.bboxes.detach().cpu().numpy().copy().reshape(-1, 4)
        if gt_is_resized:
            boxes = boxes / scale_xyxy(sample.metainfo)
        labels = inst.labels.detach().cpu().numpy().copy()
        if (np.any(labels != 0) or not np.isfinite(boxes).all()
                or np.any(boxes[:, 2:] < boxes[:, :2])):
            raise ValueError('Invalid GT or unexpected class; stop analysis')
        ann['bboxes' + suffix] = boxes
        ann['labels' + suffix] = labels
    return ann


def candidate_observations(candidate, ann):
    boxes = candidate['boxes']
    valid = (np.isfinite(boxes).all(1)
             & (boxes[:, 2:] >= boxes[:, :2]).all(1))
    for key in ('p', 'q', 's'):
        valid &= np.isfinite(candidate[key])
    normal = iou_matrix(boxes[valid], ann['bboxes'])
    ignored = iou_matrix(boxes[valid], ann['bboxes_ignore'])
    best = normal.max(1) if normal.shape[1] else np.zeros(valid.sum())
    best_ignore = ignored.max(1) if ignored.shape[1] else np.zeros(valid.sum())
    # Same normal-first tie convention as official max over normal + ignored.
    ignore_dominant = (best_ignore >= .5) & (best_ignore > best)
    return valid, best, best_ignore, ignore_dominant


def average_ranks(values):
    """Average ranks for ties, without requiring scipy."""
    values = np.asarray(values)
    order = np.argsort(values, kind='mergesort')
    ranks = np.empty(len(values), dtype=np.float64)
    if not len(values):
        return ranks
    sorted_values = values[order]
    starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
    ends = np.r_[starts[1:], len(values)]
    ranks[order] = np.repeat((starts + ends - 1) / 2., ends - starts)
    return ranks


def pearson(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(x) < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        return None
    x, y = x - x.mean(), y - y.mean()
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    return None if denominator == 0 else float(np.clip(np.dot(x, y) / denominator, -1, 1))


def correlation_rows(values, mask, group, stratum='all_p'):
    part = values[mask]
    rows = []
    for i, name in enumerate(('p', 'q', 's')):
        rows.append(dict(group=group, p_stratum=stratum, score=name,
                         count=len(part), pearson=pearson(part[:, i], part[:, 3]),
                         spearman=pearson(average_ranks(part[:, i]),
                                          average_ranks(part[:, 3]))))
    return rows


def distribution_rows(values, mask, **fields):
    rows = []
    for i, name in enumerate(('p', 'q', 's')):
        data = values[mask, i]
        rows.append(dict(**fields, score=name, count=len(data),
                         mean=float(data.mean()) if len(data) else None,
                         median=float(np.median(data)) if len(data) else None,
                         std=float(data.std()) if len(data) else None))
    return rows


def quality_tables(values):
    """Columns p,q,s,IoU,ignore-dominant; compute exact full-set ranks."""
    clean = values[:, 4] == 0
    groups = [('all_valid_including_ignored', np.ones(len(values), bool)),
              ('all_valid_excluding_ignored', clean),
              ('iou_gt_0_excluding_ignored', clean & (values[:, 3] > 0)),
              ('iou_ge_05_excluding_ignored', clean & (values[:, 3] >= .5))]
    correlation, by_iou, by_score = [], [], []
    for group, mask in groups:
        correlation.extend(correlation_rows(values, mask, group))
        for low, high in SCORE_BINS:
            stratum = f'[{low},{min(high, 1.)}{"]" if high > 1 else ")"}'
            selected = mask & (values[:, 0] >= low) & (values[:, 0] < high)
            correlation.extend(correlation_rows(values, selected, group, stratum))
            by_score.extend(distribution_rows(values, selected, group=group,
                                              p_stratum=stratum))
    for low, high, name in IOU_BINS:
        mask = clean & ((values[:, 3] == 0) if name == 'zero' else
                        ((values[:, 3] >= low) & (values[:, 3] < high)
                         & (values[:, 3] > 0)))
        by_iou.extend(distribution_rows(values, mask, iou_bin=name))
    return correlation, by_iou, by_score


def final_errors(ann, dets, threshold=0., matcher=None):
    """Official TP/FP decisions; FP subtypes are diagnostic labels only."""
    if matcher is None:
        from mmdet.evaluation.functional.mean_ap import tpfp_default
        matcher = tpfp_default
    keep = np.flatnonzero(dets[:, 4] >= threshold)
    selected = dets[keep]
    tp, fp = matcher(selected, ann['bboxes'], ann['bboxes_ignore'],
                     iou_thr=.5, use_legacy_coordinate=True)
    all_gt = np.vstack([ann['bboxes'], ann['bboxes_ignore']])
    overlaps = iou_matrix(selected[:, :4], all_gt)
    best_index = overlaps.argmax(1) if len(all_gt) else np.full(len(selected), -1)
    best = overlaps.max(1) if len(all_gt) else np.zeros(len(selected))
    normal_ious = overlaps[:, :len(ann['bboxes'])]
    best_normal = normal_ious.max(1) if normal_ious.shape[1] else np.zeros(len(selected))
    matched = set()
    pred_rows = []
    for i, pred in enumerate(selected):
        if tp[0, i]:
            category = 'tp'
            matched.add(int(best_index[i]))
        elif not fp[0, i]:
            category = 'ignored_prediction'
        elif best_normal[i] >= .5:
            category = 'duplicate'
        elif best_normal[i] >= .3:
            category = 'localization_fp'
        else:
            category = 'background_fp'
        pred_rows.append(dict(index=int(keep[i]), bbox=pred[:4], score=float(pred[4]),
                              category=category, best_iou=float(best[i])))
    counts = Counter(r['category'] for r in pred_rows)
    num_tp, num_fp = int(tp.sum()), int(fp.sum())
    return dict(tp=num_tp, fp=num_fp, fn=len(ann['bboxes']) - num_tp,
                ignored_pred=counts['ignored_prediction'],
                background_fp=counts['background_fp'],
                localization_fp=counts['localization_fp'], duplicate_fp=counts['duplicate'],
                precision=num_tp / (num_tp + num_fp) if num_tp + num_fp else 0.,
                recall=num_tp / len(ann['bboxes']) if len(ann['bboxes']) else 0.,
                predictions=pred_rows, matched=matched)


def totals(results):
    keys = ('tp', 'fp', 'fn', 'background_fp', 'localization_fp', 'duplicate_fp', 'ignored_pred')
    out = {k: sum(r[k] for r in results) for k in keys}
    out['precision'] = out['tp'] / (out['tp'] + out['fp']) if out['tp'] + out['fp'] else 0.
    out['recall'] = out['tp'] / (out['tp'] + out['fn']) if out['tp'] + out['fn'] else 0.
    return out


def matched_recall_rows(curves):
    """Raw official PR points, no interpolation or extrapolation.

    Compare the last point at/below each requested common recall. Report both
    attained recalls and their gap, so merely nearby operating points are not
    presented as identical. Repeated recall values retain the last point.
    """
    max_common = min(float(c['recall'][-1]) if len(c['recall']) else 0.
                     for c in curves.values())
    targets = sorted(set([round(x, 3) for x in np.arange(.1, max_common, .05)]
                         + ([max_common] if max_common > 0 else [])))
    rows = []
    for target in targets:
        row = dict(target_recall=target)
        attained = []
        for mode, curve in curves.items():
            r, p = curve['recall'], curve['precision']
            candidates = np.flatnonzero((r <= target + 1e-10) & (r > 0))
            index = int(candidates[-1]) if len(candidates) else None
            row[mode + '_recall'] = float(r[index]) if index is not None else None
            row[mode + '_precision'] = float(p[index]) if index is not None else None
            attained.append(row[mode + '_recall'])
        row['recall_gap'] = abs(attained[0] - attained[1]) if None not in attained else None
        row['close_recall'] = (row['recall_gap'] is not None and row['recall_gap'] <= .001)
        row['precision_delta_D0_minus_D1'] = (
            row['D0_precision'] - row['D1_precision'] if row['close_recall'] else None)
        rows.append(row)
    return rows


def select_cases(records, limit, seed):
    """Balanced, predeclared .5-score Pareto rule; retain all mixed outcomes."""
    groups = {name: [] for name in ('improved', 'degraded', 'unchanged', 'mixed')}
    for record in records:
        a, b = record['errors']['D0'][.5], record['errors']['D1'][.5]
        if a['tp'] >= b['tp'] and a['fp'] <= b['fp'] and (a['tp'], a['fp']) != (b['tp'], b['fp']):
            group = 'improved'
        elif a['tp'] <= b['tp'] and a['fp'] >= b['fp'] and (a['tp'], a['fp']) != (b['tp'], b['fp']):
            group = 'degraded'
        elif (a['tp'], a['fp']) == (b['tp'], b['fp']):
            group = 'unchanged'
        else:
            group = 'mixed'
        groups[group].append(record)
    for items in groups.values():
        items.sort(key=lambda r: hashlib.sha256(f'{seed}:{r["image_id"]}'.encode()).hexdigest())
    selected = []
    for i in range(max((len(x) for x in groups.values()), default=0)):
        for group, items in groups.items():
            if i < len(items) and len(selected) < limit:
                selected.append((group, items[i]))
    return selected, {k: len(v) for k, v in groups.items()}


def plot_quality(path, values, seed):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    valid = values[values[:, 4] == 0]
    sampled = valid[rng.choice(len(valid), min(20000, len(valid)), replace=False)]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(sampled[:, 3], sampled[:, 1], s=2, alpha=.12, rasterized=True)
    ax.set(xlabel='Max normal-GT IoU (VOC +1)', ylabel='Predicted q', xlim=(0, 1), ylim=(0, 1))
    ax.set_title(f'Fixed-seed display sample: {len(sampled)} / {len(valid)} candidates')
    fig.tight_layout()
    fig.savefig(path / 'quality_iou_scatter.png', dpi=180)
    plt.close(fig)
    data, labels = [], []
    for lo, hi, name in IOU_BINS:
        mask = (valid[:, 3] == 0) if name == 'zero' else (
            (valid[:, 3] >= lo) & (valid[:, 3] < hi) & (valid[:, 3] > 0))
        if mask.any():
            data.append(valid[mask, 1])
            labels.append(f'{name}\nn={int(mask.sum())}')
    fig, ax = plt.subplots(figsize=(9, 5))
    if data:
        ax.boxplot(data, labels=labels, showfliers=False)
    ax.set(xlabel='Max normal-GT IoU bin', ylabel='Predicted q', ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(path / 'quality_iou_boxplot.png', dpi=180)
    plt.close(fig)


def plot_pr(path, curves, smoke):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    for mode, curve in curves.items():
        ax.plot(curve['recall'], curve['precision'], label=mode)
    ax.set(xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 1),
           title=('SMOKE ONLY: ' if smoke else '') + 'Official VOC eval_map PR')
    ax.legend()
    fig.tight_layout()
    fig.savefig(path / 'pr_curve.png', dpi=180)
    plt.close(fig)


def draw_case(record, path):
    from PIL import Image, ImageDraw
    original = Image.open(record['img_path']).convert('RGB')
    w, h = original.size
    canvas = Image.new('RGB', (4 * w, h + 48), 'white')
    for panel, mode in enumerate(('original', 'GT', 'D0', 'D1')):
        tile = original.copy()
        draw = ImageDraw.Draw(tile)
        if mode == 'original':
            canvas.paste(tile, (0, 48))
            ImageDraw.Draw(canvas).text((5, 5), 'Original image', fill='black')
            continue
        matched = record['errors'][mode][.5]['matched'] if mode != 'GT' else set()
        for i, box in enumerate(record['ann']['bboxes']):
            color = 'lime' if mode == 'GT' or i in matched else 'yellow'
            draw.rectangle(tuple(box), outline=color, width=2)
            draw.text((float(box[0]), max(0., float(box[1]) - 12)),
                      'GT' if mode == 'GT' or i in matched else 'FN', fill=color)
        for box in record['ann']['bboxes_ignore']:
            draw.rectangle(tuple(box), outline='gray', width=2)
        if mode != 'GT':
            colors = dict(tp='cyan', background_fp='red', localization_fp='orange',
                          duplicate='magenta', ignored_prediction='gray')
            for pred in record['errors'][mode][.5]['predictions']:
                if np.any(pred['bbox'][2:] < pred['bbox'][:2]):
                    continue
                color = colors[pred['category']]
                draw.rectangle(tuple(pred['bbox']), outline=color, width=2)
                draw.text(tuple(pred['bbox'][:2]),
                          f'{pred["category"]} {pred["score"]:.3f}', fill=color)
        canvas.paste(tile, (panel * w, 48))
        ImageDraw.Draw(canvas).text((panel * w + 5, 5),
                                   'GT (gray: ignored)' if mode == 'GT' else
                                   f'{mode}: score>=0.5; cyan TP, yellow FN, red FP', fill='black')
    canvas.save(path)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--model-name', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num-vis', type=int, default=20)
    p.add_argument('--expected-gt', type=int, default=4884)
    p.add_argument('--expected-images', type=int, default=2000)
    p.add_argument('--smoke-test', type=int, default=0, metavar='N',
                   help='Analyze first N validation images; never a paper metric')
    p.add_argument('--out-root', type=Path, default=ROOT / 'work_dirs/paper_experiments')
    return p


def run(args, paths):
    import torch
    import mmcv
    import mmengine
    from mmengine.config import Config
    from mmengine.runner import Runner, load_checkpoint, set_random_seed
    from mmdet.registry import METRICS, MODELS
    from mmdet.utils import register_all_modules
    from mmdet.evaluation.functional import eval_map
    from mmdet.models.roi_heads.quality_aware_standard_roi_head import QualityAwareStandardRoIHead

    if args.smoke_test < 0 or args.num_vis < 0:
        raise ValueError('smoke-test and num-vis must be nonnegative')
    if torch.device(args.device).type == 'cuda' and os.environ.get(
            'CUBLAS_WORKSPACE_CONFIG') not in (':4096:8', ':16:8'):
        raise ValueError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python')
    # Fail early, before expensive inference, if plotting dependencies are absent.
    import matplotlib
    from PIL import Image  # noqa: F401
    matplotlib.use('Agg')
    register_all_modules(init_default_scope=True)
    set_random_seed(args.seed, deterministic=True)
    cfg = Config.fromfile(args.config)
    loader_cfg = deepcopy(cfg.val_dataloader)
    if 'dataset' in loader_cfg.dataset or 'datasets' in loader_cfg.dataset:
        raise ValueError('Only the current direct VOC validation dataset is supported')
    loader_cfg.dataset.data_root = args.data_root
    cfg.val_dataloader = loader_cfg
    pipeline = [t['type'] for t in loader_cfg.dataset.pipeline]
    if pipeline != ['LoadImageFromFile', 'Resize', 'LoadAnnotations', 'PackDetInputs']:
        raise ValueError('Re-audit GT geometry before using a different validation pipeline')
    if loader_cfg.sampler.get('shuffle', False) or loader_cfg.get('drop_last', False):
        raise ValueError('Require ordered validation loader without dropping samples')
    loader = Runner.build_dataloader(loader_cfg, seed=args.seed)
    dataset = loader.dataset
    if len(dataset.metainfo['classes']) != 1:
        raise ValueError('Only the current one-class VOC dataset is supported')
    records = [dataset.get_data_info(i) for i in range(len(dataset))]
    ids = [str(r['img_id']) for r in records]
    normal_gt = sum(not x.get('ignore_flag', 0) for r in records for x in r['instances'])
    if len(set(ids)) != len(ids) or len(records) != args.expected_images or normal_gt != args.expected_gt:
        raise ValueError(f'Stop comparison: images={len(records)}, GT={normal_gt}, '
                         f'expected={args.expected_images}/{args.expected_gt}, IDs must be unique')
    fingerprint = hashlib.sha256(json.dumps([
        dict(image_id=str(r['img_id']), width=r['width'], height=r['height'],
             view=r.get('view'), band_type=r.get('band_type'), instances=r['instances'])
        for r in records], sort_keys=True).encode()).hexdigest()
    if args.smoke_test:
        loader_cfg = deepcopy(loader_cfg)
        loader_cfg.dataset.indices = list(range(min(args.smoke_test, len(dataset))))
        loader = Runner.build_dataloader(loader_cfg, seed=args.seed)
    gt_is_resized = _pipeline_resizes_loaded_boxes(cfg, 'val')
    if gt_is_resized:
        raise ValueError('Current official VOCMetric expects original GT; unexpected pipeline')
    model = MODELS.build(cfg.model)
    load_checkpoint(model, args.checkpoint, map_location='cpu', strict=True)
    model.to(args.device).eval()
    roi = model.roi_head
    if (type(roi) is not QualityAwareStandardRoIHead or not roi.quality_enabled
            or roi.quality_head is None or roi.bbox_head.num_classes != 1
            or roi.bbox_head.custom_cls_channels or roi.quality_alpha != .5
            or roi.with_mask):
        raise ValueError('Requires current single-class Quality Head with alpha=.5')
    if type(roi.bbox_head.bbox_coder).__name__ != 'DeltaXYWHBBoxCoder':
        raise ValueError('Audit changed bbox coder before analysis')
    neck = model.neck
    if getattr(neck, 'enable_rahmoe', False):
        if (neck.rahmoe_eval_bypass or neck.rahmoe.metadata_conditioning_type != 'visual'
                or neck.heatmap_enabled or neck.heatmap_gate_enabled):
            raise ValueError('Model B requires normal visual RAHMoE and disabled heatmaps')
    state_before = state_digest(model)
    checkpoint_sha = file_digest(args.checkpoint)
    evaluator_cfg = cfg.val_evaluator
    if not isinstance(evaluator_cfg, dict) or evaluator_cfg.get('type') != 'VOCMetric':
        raise ValueError('Only current VOCMetric is supported')
    metrics = {mode: METRICS.build(evaluator_cfg) for mode in ('D0', 'D1')}
    for metric in metrics.values():
        metric.dataset_meta = dataset.metainfo
        if metric.metric != 'mAP' or metric.scale_ranges is not None or metric.iou_thrs != [.5]:
            raise ValueError('Expected ungrouped VOC AP50 evaluation')
    chunks, images, invalid, candidates_seen = [], [], 0, 0
    nonempty_batches = 0
    coordinate_checks = []
    fields = ['image_id', 'proposal_index', 'view', 'band_type', 'valid',
              'p', 'q', 's', 'max_gt_iou', 'max_ignored_iou', 'ignore_dominant']
    fields += [prefix + c for prefix in ('bbox_', 'proposal_') for c in ('x1', 'y1', 'x2', 'y2')]
    with gzip.open(paths['quality'] / 'candidates.csv.gz', 'xt', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        with CandidateCapture(roi) as capture, torch.inference_mode():
            for raw in loader:
                processed = model.data_preprocessor(raw, training=False)
                # Exactly one preprocessing call; original model prediction
                # once per mode. Copies prevent output attachment aliasing.
                with fusion_mode(roi, True):
                    samples0 = model(inputs=processed['inputs'],
                                     data_samples=deepcopy(processed['data_samples']), mode='predict')
                captured = capture.pop([sample.metainfo for sample in samples0])
                nonempty_batches += int(any(len(c['p']) for c in captured))
                # Remove passive hooks for D1, so its original path is untouched
                # and no second candidate batch is retained.
                for handle in capture.handles:
                    handle.remove()
                capture.handles.clear()
                with fusion_mode(roi, False):
                    samples1 = model(inputs=processed['inputs'],
                                     data_samples=deepcopy(processed['data_samples']), mode='predict')
                capture.__enter__()
                if len(samples0) != len(samples1) or len(captured) != len(samples0):
                    raise RuntimeError('Prediction/candidate batch size mismatch')
                for sample0, sample1, cand in zip(samples0, samples1, captured):
                    meta = sample0.metainfo
                    image_id = str(meta['img_id'])
                    if image_id != str(sample1.metainfo['img_id']):
                        raise RuntimeError('Paired image mismatch')
                    ann = original_annotation(sample0, gt_is_resized)
                    expected_record = records[len(images)]
                    expected_gt = [x['bbox'] for x in expected_record['instances'] if not x.get('ignore_flag', 0)]
                    if image_id != str(expected_record['img_id']):
                        raise RuntimeError('Validation sampler changed image order')
                    np.testing.assert_allclose(ann['bboxes'], np.asarray(expected_gt).reshape(-1, 4),
                                               atol=1e-5, rtol=0)
                    expected_ignored = [x['bbox'] for x in expected_record['instances'] if x.get('ignore_flag', 0)]
                    np.testing.assert_allclose(ann['bboxes_ignore'], np.asarray(expected_ignored).reshape(-1, 4),
                                               atol=1e-5, rtol=0)
                    valid, best, ignored, ignore_dominant = candidate_observations(cand, ann)
                    candidate_indexes = np.flatnonzero(valid)
                    chunks.append(np.column_stack([cand['p'][valid], cand['q'][valid], cand['s'][valid],
                                                    best, ignore_dominant]).astype(np.float32))
                    quality_by_index = {int(index): (best[j], ignored[j], bool(ignore_dominant[j]))
                                        for j, index in enumerate(candidate_indexes)}
                    invalid += int((~valid).sum())
                    candidates_seen += len(valid)
                    for j in range(len(valid)):
                        iou, ign, dominant = quality_by_index.get(j, (None, None, None))
                        row = dict(image_id=image_id, proposal_index=j,
                                   view=meta.get('view', 'Unknown'), band_type=meta.get('band_type', 'Unknown'),
                                   valid=bool(valid[j]), max_gt_iou=iou, max_ignored_iou=ign,
                                   ignore_dominant=dominant,
                                   **{k: float(cand[k][j]) for k in ('p', 'q', 's')})
                        for key, vector in (('bbox_', cand['boxes'][j]), ('proposal_', cand['proposals'][j])):
                            row.update({key + c: float(v) for c, v in zip(('x1', 'y1', 'x2', 'y2'), vector)})
                        writer.writerow(row)
                    rec = dict(image_id=image_id, img_path=meta['img_path'], ann=ann,
                               view=str(meta.get('view', 'Unknown')), band_type=str(meta.get('band_type', 'Unknown')),
                               errors={}, dets={})
                    for mode, sample in (('D0', sample0), ('D1', sample1)):
                        pred = sample.pred_instances
                        if torch.any(pred.labels != 0):
                            raise ValueError('Unexpected predicted class')
                        dets = np.column_stack([pred.bboxes.cpu().numpy(), pred.scores.cpu().numpy()])
                        if not np.isfinite(dets).all():
                            raise ValueError('Non-finite final detection')
                        rec['dets'][mode] = dets
                        rec['errors'][mode] = {}
                        for threshold in (0.,) + THRESHOLDS:
                            stats = final_errors(ann, dets, threshold)
                            if threshold != .5:
                                # Only the visualization threshold needs per-box
                                # labels. Other thresholds keep scalar counts.
                                del stats['predictions'], stats['matched']
                            rec['errors'][mode][threshold] = stats
                    images.append(rec)
                    if len(coordinate_checks) < 8:
                        coordinate_checks.append(dict(image_id=image_id, scale_factor=list(scale_xyxy(meta)),
                            img_shape=list(meta['img_shape']), ori_shape=list(meta['ori_shape']),
                            proposal_original=cand['proposals'][:3].tolist(),
                            decoded_original=cand['boxes'][:3].tolist(),
                            gt_original=ann['bboxes'][:3].tolist()))
                for mode, samples in (('D0', samples0), ('D1', samples1)):
                    metrics[mode].process(raw, [s.to('cpu').to_dict() for s in samples])
                if getattr(neck, 'moe_aux_loss', None) is not None:
                    raise RuntimeError('Unexpected auxiliary training loss during prediction')
                print(f'Paired D0/D1: {len(images)}/{len(loader.dataset)} images', flush=True)
                del samples0, samples1, captured, processed
            capture_calls = dict(capture.calls)
    expected_calls = {key: nonempty_batches for key in ('rois', 'cls', 'delta', 'quality')}
    if nonempty_batches and capture_calls != expected_calls:
        raise RuntimeError(f'Unexpected candidate hook counts: {capture_calls}')
    if len(images) != len(loader.dataset):
        raise RuntimeError('Incomplete validation pass')
    after = state_digest(model)
    if after != state_before:
        raise RuntimeError('Model state_dict changed during analysis')
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise RuntimeError('Unexpected parameter gradient during inference')
    values = np.concatenate(chunks, axis=0) if chunks else np.empty((0, 5), np.float32)
    del chunks
    correlations, by_iou, by_score = quality_tables(values)
    write_csv(paths['quality'] / 'quality_iou_correlation.csv', correlations)
    write_csv(paths['quality'] / 'quality_by_iou.csv', by_iou)
    write_csv(paths['quality'] / 'quality_by_score.csv', by_score)
    plot_quality(paths['quality'], values, args.seed)
    curves, ablations, pr_rows, threshold_rows, per_image = {}, [], [], [], []
    for mode, metric in metrics.items():
        annotations, predictions = zip(*metric.results)
        kind = dataset.metainfo.get('dataset_type')
        dataset_name = 'voc' if kind in ('VOC2007', 'VOC2012') else dataset.metainfo['classes']
        ap, detail = eval_map(list(predictions), list(annotations), iou_thr=.5,
                              dataset=dataset_name, eval_mode=metric.eval_mode,
                              use_legacy_coordinate=True, logger='silent')
        curve = detail[0]
        curves[mode] = curve
        image_gt = sum(len(r['ann']['bboxes']) for r in images)
        if curve['num_gts'] != image_gt:
            raise RuntimeError('Official and original-coordinate GT counts differ')
        official = {key: float(value) for key, value in metric.evaluate(len(images)).items()}
        np.testing.assert_allclose(official['pascal_voc/mAP'], ap, atol=1e-8, rtol=0)
        aggregate = totals([r['errors'][mode][0.] for r in images])
        recall = float(curve['recall'][-1]) if len(curve['recall']) else 0.
        if not np.isclose(recall, aggregate['recall'], atol=1e-7):
            raise RuntimeError('Official curve and per-image TP matching disagree')
        ablations.append(dict(mode=mode, fusion_enabled=mode == 'D0', mAP_unrounded=float(ap),
                              AP50_unrounded=float(ap), official_AP50=official['pascal_voc/AP50'],
                              official_recall=recall, detection_count=int(curve['num_dets']),
                              images=len(images), gt_count=image_gt, smoke_only=bool(args.smoke_test),
                              checkpoint_sha256=checkpoint_sha, dataset_sha256=fingerprint,
                              **aggregate))
        # eval_map sorts using this exact default argsort, including score ties.
        scores = np.vstack([x[0] for x in predictions])[:, 4]
        scores = scores[np.argsort(-scores)]
        for i, (r, p, score) in enumerate(zip(curve['recall'], curve['precision'], scores)):
            pr_rows.append(dict(mode=mode, rank=i + 1, score=float(score),
                                recall=float(r), precision=float(p), smoke_only=bool(args.smoke_test)))
        for threshold in THRESHOLDS:
            threshold_rows.append(dict(mode=mode, threshold=threshold,
                                       **totals([r['errors'][mode][threshold] for r in images])))
        for rec in images:
            for threshold in (0.,) + THRESHOLDS:
                stats = rec['errors'][mode][threshold]
                per_image.append(dict(image_id=rec['image_id'], view=rec['view'], band_type=rec['band_type'],
                                      mode=mode, threshold=threshold,
                                      **{k: v for k, v in stats.items() if k not in ('predictions', 'matched')}))
    for filename, rows in (('fusion_ablation.csv', ablations), ('pr_curve.csv', pr_rows),
                           ('threshold_analysis.csv', threshold_rows),
                           ('per_image_errors.csv', per_image),
                           ('matched_recall_precision.csv', matched_recall_rows(curves))):
        write_csv(paths['errors'] / filename, rows)
    plot_pr(paths['errors'], curves, bool(args.smoke_test))
    selected, available = select_cases(images, args.num_vis, args.seed)
    selection = []
    for i, (group, rec) in enumerate(selected):
        filename = f'{i:02d}_{group}.png'
        draw_case(rec, paths['vis'] / filename)
        selection.append(dict(image_id=rec['image_id'], group=group, file=filename,
                              D0={k: rec['errors']['D0'][.5][k] for k in ('tp', 'fp', 'fn')},
                              D1={k: rec['errors']['D1'][.5][k] for k in ('tp', 'fp', 'fn')}))
    resolved = cfg.pretty_text
    manifest = dict(
        completed=True, smoke_only=bool(args.smoke_test), model_name=args.model_name,
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        git_status=subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
        script_sha256=file_digest(__file__), config=str(Path(args.config).resolve()),
        resolved_config_sha256=hashlib.sha256(resolved.encode()).hexdigest(),
        checkpoint=str(Path(args.checkpoint).resolve()), checkpoint_sha256=checkpoint_sha,
        dataset_sha256=fingerprint,
        dataset_fingerprint_scope='Ordered image IDs/dimensions, parsed GT and metadata; not image byte contents',
        analyzed_ids_sha256=hashlib.sha256(json.dumps([r['image_id'] for r in images]).encode()).hexdigest(),
        full_dataset_images=len(records), full_dataset_gt=normal_gt,
        actual_images=len(images), actual_gt=sum(len(r['ann']['bboxes']) for r in images),
        data_root=str(Path(args.data_root).resolve()), split='val', seed=args.seed,
        precision='FP32 without autocast', device=args.device,
        cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        state_sha256_before=state_before, state_sha256_after=after,
        fusion_flag_restored=roi.quality_score_fusion_enabled,
        runtime_overrides=dict(D0=dict(quality_score_fusion_enabled=True),
                               D1=dict(quality_score_fusion_enabled=False)),
        matched_recall_tolerance=.001,
        quality_alpha=roi.quality_alpha, candidate_count=candidates_seen,
        invalid_candidates=invalid, ignore_dominant_candidates=int(values[:, 4].sum()),
        candidate_memory_bytes=int(values.nbytes), capture_calls=capture_calls,
        coordinate_audit=coordinate_checks, actual_pipeline=list(loader_cfg.dataset.pipeline),
        test_cfg=dict(cfg.model.test_cfg), evaluator=dict(evaluator_cfg),
        versions=dict(python=platform.python_version(), torch=torch.__version__,
                      mmengine=mmengine.__version__, mmcv=mmcv.__version__),
        outputs={k: str(v) for k, v in paths.items()}, ablations=ablations,
        num_vis_requested=args.num_vis, num_vis_selected=len(selection),
        case_candidates=available, case_selected=selection,
        case_rule='score>=.5; Pareto TP increase/FP decrease, opposite, equal-count, or mixed; '
                  'round-robin four groups, SHA256(seed:image_id) order; counts equal need not mean identical boxes')
    for path in paths.values():
        (path / 'resolved_config.py').write_text(resolved, encoding='utf-8')
        write_json(path / 'manifest.json', manifest)
    write_json(paths['quality'] / 'quality_summary.json', manifest)
    write_json(paths['errors'] / 'error_summary.json', manifest)
    report = build_report(manifest, correlations)
    for path in paths.values():
        (path / 'report.md').write_text(report, encoding='utf-8')
    print(json.dumps(dict(completed=True, smoke_only=bool(args.smoke_test),
                          outputs=manifest['outputs'], ablations=ablations), indent=2), flush=True)


def build_report(manifest, correlations):
    return f'''# Quality Head analysis: {manifest['model_name']}

{'SMOKE TEST ONLY: subset results are NOT paper metrics.' if manifest['smoke_only'] else 'Full validation analysis.'}
Git: {manifest['git_commit']}; seed {manifest['seed']}.
Config: {manifest['config']}; exact resolved_config.py and hashes in manifest.json.
Checkpoint: {manifest['checkpoint']}; SHA256 {manifest['checkpoint_sha256']}.
Dataset: {manifest['dataset_sha256']}; {manifest['actual_images']} images,
{manifest['actual_gt']} normal GT. Image bytes are not part of the dataset fingerprint.

## Source and alignment
QualityAwareStandardRoIHead._bbox_forward uses bbox_feats for quality_logits;
StandardRoIHead._bbox_forward produces cls_score/bbox_pred from the same rows.
Passive hooks on bbox_roi_extractor, bbox_head and quality_head return None,
retain one detached RoI batch and are removed even on failure. Per-image splits
use validated image IDs in RoIs, including zero-proposal images.
p=softmax(cls_score)[0], q=clamp(sigmoid(quality_logits),1e-6,1),
s=clamp(p*q**0.5,1e-6,1-1e-6). The script obtains s from the model's original
_fuse_cls_scores and checks the equation. Alpha is checked to equal .5.
Capture is D0 only; D1 toggles quality_score_fusion_enabled, retains the entire
trained quality module and returns through the original parent inference path.
Each mode performs one normal prediction per batch; preprocessing runs once.
Normal RAHMoE routing is preserved. No gradients or training losses are used.

Native BBoxHead.predict_by_feat(cfg=None,rescale=True) decodes captured
candidates without NMS. DeltaXYWHBBoxCoder clips to img_shape BEFORE division
by scale_factor; scale_factor maps original to resized coordinates. Normal
model inference retains its own threshold, max_per_img and multiclass NMS.
The original pipeline loads annotations after Resize; GT remains in original
coordinates. GT and ignored GT are checked against parsed dataset boxes for
every image. No GT is used to change scores, proposals or model predictions.
See coordinate_audit in the manifest for real boxes and scales.

## Candidate statistics, not final TP attribution
All candidates are written to candidates.csv.gz with image-local proposal_index.
Maximum normal-GT IoU uses the same VOC +1 convention as VOCMetric. Empty
normal GT produces IoU=0. Nonfinite raw network output fails the run; invalid
decoded boxes are recorded and excluded. Equal-endpoint boxes remain valid
under VOC +1. Ignored boxes are measured separately; ignore_dominant means
ignored IoU>=.5 and strictly larger than normal IoU (normal-first ties).
Correlations include an explicit all-valid row and also ignore-excluded groups,
IoU>0 and IoU>=.5. Primary plots/bin summaries exclude ignore-dominant rows.
Maximum IoU>=.5 does NOT establish a final TP or a training-positive RoI.
Training labels use sampled matched GT, un-clipped decoded positives and zero
for negatives; these offline maximum-GT IoUs differ from training targets.
Pearson and Spearman use every valid candidate in the specified group;
Spearman uses average ranks for ties. n<2 or constants produce null.
Score strata use p (not q or s), fixed before viewing results. Bin edges are
documented in CSV. Standard deviation is population std. Scatter displays at
most 20000 fixed-seed samples; correlations and boxplots use the full set.
Only five float32 columns per candidate are retained for exact ranks; no full
dataset feature tensors are saved. Candidate numeric bytes: {manifest['candidate_memory_bytes']}.

## Official PR and detection errors
D0=fusion on; D1=fusion off; same loaded checkpoint, data and test_cfg.
VOCMetric.process/evaluate is unchanged. PR arrays and unrounded AP are taken
from the repository's eval_map, with eval_mode from the actual config and
use_legacy_coordinate=True. Current expected mode is area; inspect evaluator
in manifest for the executed value. VOCMetric's AP50 field is rounded to three
decimals; AP50_unrounded and mAP_unrounded are saved separately in 0..1 units.
Official recall is final cumulative PR recall over configured post-NMS outputs,
not RPN recall and not recall at a fixed .5 score. Det counts include ignored
predictions, which official TP/FP matching excludes from its denominator.

Threshold tables and visuals call official tpfp_default for one-to-one TP/FP:
descending score, highest IoU over normal+ignored GT, no reassignment to a
second-best GT; already covered normal GT is FP; ignored best match has neither
TP nor FP. Remaining FP subtypes use max normal IoU: duplicate >=.5,
localization [.3,.5), background <.3. Final boxes are never nearest-matched
back to RoIs; no invented final p/q/s labels. Thresholds only filter final
detections; NMS is never replayed or retuned. Default score ties follow the
repository's numpy argsort ordering.

Matched-recall comparison uses actual raw official PR points, the last point
at/below each common target recall. Actual attained recalls and recall gaps
are saved; precision differences are reported only when the gap is <=.001
(0.1 percentage point). There is no interpolation/extrapolation or claim of
identical recall for different attained points. Fixed-score FP reductions alone cannot prove
better ranking, since multiplication lowers scores and changes NMS retention.
Case selection is deterministic and balanced across improved/degraded/
equal-count/mixed outcomes at score .5; group counts and selections are in
manifest. Equal counts can hide localization changes; no favorable-only filter.

## Observations and limits
{json.dumps(manifest['ablations'], indent=2)}

Correlation rows (full table also includes p-stratified groups):
{json.dumps([r for r in correlations if r['p_stratum'] == 'all_p'], indent=2)}

State hashes match before/after. Completed outputs do not by themselves prove
historical reproduction: compare against the previous run only with the same
checkpoint/data fingerprints, original test_cfg and full validation count.
These are descriptive associations and paired inference ablations, not new
training results or proof that q is a calibrated IoU estimate.
'''


def main():
    args = parser().parse_args()
    if not args.model_name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.model_name):
        raise ValueError('model-name must contain only ASCII letters, digits, _ or -')
    root = args.out_root.resolve()
    try:
        root.relative_to((ROOT / 'work_dirs/paper_experiments').resolve())
    except ValueError as exc:
        raise ValueError('Outputs must stay under work_dirs/paper_experiments') from exc
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + uuid4().hex[:8]
    tag = args.model_name + '_' + ('SMOKE_' if args.smoke_test else '') + stamp
    paths = dict(quality=root / '04_interpretability' / ('quality_analysis_' + tag),
                 errors=root / '03_error_analysis' / ('quality_error_analysis_' + tag),
                 vis=root / '06_visualization' / ('quality_cases_' + tag))
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=False)
    print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2), flush=True)
    try:
        run(args, paths)
    except Exception as exc:
        for path in paths.values():
            write_json(path / 'FAILED.json', dict(completed=False, error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
