"""Inference-only RAHMoE routing ablation and streaming interpretation.

R0 returns the router's original output unchanged. R1 replaces only the first
element (gates) of its (gates, logits) tuple. No model source/config is edited.
Run from the repository root; each invocation creates a new output directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

EXPERT_NAMES = (
    'LowResponseTargetExpert', 'CompactTargetRefineExpert',
    'HighResponseAmbiguityExpert', 'StructuredClutterExpert')
OUTPUT_ROOT = Path('/root/projects/AUXDET/work_dirs/paper_experiments/04_interpretability')


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)


def write_csv(path, rows, fields=None):
    rows = list(rows)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with Path(path).open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def state_digest(model):
    """Hash parameters AND persistent buffers without retaining a model copy."""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        tensor = value.detach().cpu().contiguous()
        digest.update(f'{name}:{tensor.dtype}:{tuple(tensor.shape)}'.encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


class RoutingHook:
    """Scoped, eval-only replacement of gates; logits retain object identity."""

    def __init__(self, moe, mode='dynamic', capture=True):
        if mode not in ('dynamic', 'uniform'):
            raise ValueError('mode must be dynamic or uniform')
        self.moe, self.mode, self.capture = moe, mode, capture
        self.handles, self.pending = [], None
        self.calls = defaultdict(int)

    def __enter__(self):
        if self.moe.training:
            raise RuntimeError('RoutingHook is inference-only; call model.eval()')
        if len(self.moe.experts) != 4:
            raise ValueError('This experiment requires four routed experts')
        self.handles.append(self.moe.router.register_forward_hook(self._router))
        for name, module in [('shared', self.moe.shared),
                             ('out_proj', self.moe.out_proj), ('moe', self.moe)]:
            self.handles.append(module.register_forward_hook(self._counter(name)))
        for i, module in enumerate(self.moe.experts):
            self.handles.append(module.register_forward_hook(self._counter(f'expert_{i}')))
        return self

    def _counter(self, name):
        def count(module, args, output):
            self.calls[name] += 1
        return count

    def _router(self, module, args, output):
        import torch
        if self.moe.training or torch.is_grad_enabled():
            raise RuntimeError('Routing ablation requires eval and disabled gradients')
        if not isinstance(output, tuple) or len(output) != 2:
            raise RuntimeError('Unexpected Router return contract')
        gates, logits = output
        if gates.ndim != 4 or gates.shape[1] != 4 or gates.shape != logits.shape:
            raise RuntimeError('Expected gates/logits [B,4,H,W]')
        if not torch.isfinite(gates).all() or not torch.isfinite(logits).all():
            raise RuntimeError('Non-finite router output')
        if not torch.allclose(gates.sum(1), torch.ones_like(gates[:, 0]), atol=1e-5):
            raise RuntimeError('Gates do not sum to one')
        used = torch.full_like(gates, .25) if self.mode == 'uniform' else gates
        if self.capture:
            if self.pending is not None:
                raise RuntimeError('Unexpected second Router call before consuming batch')
            self.pending = (used.detach().float().cpu().numpy().copy(),
                            logits.detach().float().cpu().numpy().copy())
        self.calls['router'] += 1
        return (used, logits) if self.mode == 'uniform' else None

    def pop(self):
        if self.pending is None:
            raise RuntimeError('RAHMoE did not run; check bypass and insertion config')
        result, self.pending = self.pending, None
        return result

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.pending = None


def scale_xyxy(meta):
    import numpy as np
    scale = np.asarray(meta['scale_factor'], dtype=np.float64).reshape(-1)
    if scale.size == 2:
        scale = np.tile(scale, 2)
    if scale.size != 4 or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError(f'Invalid scale_factor: {scale}')
    if not np.array_equal(scale[:2], scale[2:]):
        raise ValueError('Expected repeated x/y scale factors')
    return scale


def region_masks(boxes, ignored, meta, grid_shape, input_shape,
                 gt_is_resized=False):
    """Map continuous xyxy extents onto the actual padded Router grid.

    Valid cells have centers inside img_shape, excluding padding centers.
    GT uses intersected cells (floor left/top, ceil right/bottom); an in-image
    tiny/point box with no surviving cell uses the nearest valid cell. Boxes
    are unioned once. Difficult regions are excluded from BOTH statistics.
    Boundary receptive fields can still see padding; no padding-center cell
    is ever counted as background. No +1 is added to geometric mask extents.
    """
    import numpy as np
    gh, gw = map(int, grid_shape)
    ih, iw = map(int, input_shape)
    h, w = map(int, meta['img_shape'][:2])
    if min(gh, gw, ih, iw, h, w) <= 0 or h > ih or w > iw:
        raise ValueError('Invalid grid/image/padded input dimensions')
    sy, sx = ih / gh, iw / gw
    valid = ((np.arange(gh)[:, None] + .5) * sy < h) & (
        (np.arange(gw)[None, :] + .5) * sx < w)
    if not valid.any():
        raise ValueError('No valid Router cell centers')
    scale = np.ones(4) if gt_is_resized else scale_xyxy(meta)

    def rasterize(values):
        mask = np.zeros((gh, gw), dtype=bool)
        fallbacks = 0
        for raw in np.asarray(values, dtype=np.float64).reshape(-1, 4):
            if not np.isfinite(raw).all():
                raise ValueError('Non-finite GT coordinates')
            x1, y1, x2, y2 = raw * scale
            if x2 < x1 or y2 < y1:
                raise ValueError('Inverted GT coordinates')
            if x2 < 0 or y2 < 0 or x1 >= w or y1 >= h:
                continue
            x1, x2 = np.clip([x1, x2], 0, w)
            y1, y2 = np.clip([y1, y2], 0, h)
            left, top = int(math.floor(x1 / sx)), int(math.floor(y1 / sy))
            right = max(left + 1, int(math.ceil(x2 / sx)))
            bottom = max(top + 1, int(math.ceil(y2 / sy)))
            patch = np.zeros_like(mask)
            patch[max(0, top):min(gh, bottom), max(0, left):min(gw, right)] = True
            patch &= valid
            if not patch.any():
                rows, cols = np.nonzero(valid)
                distance = ((cols + .5) * sx - (x1+x2)/2)**2 + (
                    (rows + .5) * sy - (y1+y2)/2)**2
                nearest = distance.argmin()
                patch[rows[nearest], cols[nearest]] = True
                fallbacks += 1
            mask |= patch
        return mask, fallbacks

    target, fallbacks = rasterize(boxes)
    difficult, _ = rasterize(ignored)
    return dict(valid=valid, target=target & ~difficult,
                background=valid & ~target & ~difficult,
                ignored=difficult, tiny_fallbacks=fallbacks)


class Moments:
    """Float64 streaming moments over feature positions, not image counts."""

    def __init__(self):
        import numpy as np
        self.n = 0
        self.sum = np.zeros(4, dtype=np.float64)
        self.sq = np.zeros(4, dtype=np.float64)
        self.winners = np.zeros(4, dtype=np.int64)
        self.entropy = 0.
        self.log_sum = np.zeros(4, dtype=np.float64)
        self.log_sq = np.zeros(4, dtype=np.float64)
        self.log_min = np.full(4, np.inf)
        self.log_max = np.full(4, -np.inf)

    def update(self, gates, logits, mask):
        import numpy as np
        g = gates[:, mask].astype(np.float64)
        l = logits[:, mask].astype(np.float64)
        self.n += g.shape[1]
        if not g.shape[1]:
            return
        self.sum += g.sum(1)
        self.sq += (g*g).sum(1)
        self.winners += np.bincount(g.argmax(0), minlength=4)
        self.entropy += float(-(g * np.log(np.clip(g, 1e-12, 1))).sum())
        self.log_sum += l.sum(1)
        self.log_sq += (l*l).sum(1)
        self.log_min = np.minimum(self.log_min, l.min(1))
        self.log_max = np.maximum(self.log_max, l.max(1))

    def result(self):
        import numpy as np
        if not self.n:
            return dict(positions=0, mean=[None]*4, std=[None]*4,
                        top1_fraction=[None]*4, entropy=None,
                        logits_mean=[None]*4, logits_std=[None]*4,
                        logits_min=[None]*4, logits_max=[None]*4)
        mean, log_mean = self.sum / self.n, self.log_sum / self.n
        return dict(positions=self.n, mean=mean.tolist(),
                    std=np.sqrt(np.maximum(0, self.sq/self.n-mean**2)).tolist(),
                    top1_fraction=(self.winners/self.n).tolist(),
                    entropy=self.entropy/self.n, logits_mean=log_mean.tolist(),
                    logits_std=np.sqrt(np.maximum(0, self.log_sq/self.n-log_mean**2)).tolist(),
                    logits_min=self.log_min.tolist(), logits_max=self.log_max.tolist())


def choose_images(records, limit, seed):
    """Round-robin actual (view, band_type) strata; hash order independent of scores."""
    groups = defaultdict(list)
    for record in records:
        groups[(str(record.get('view', 'Unknown')),
                str(record.get('band_type', 'Unknown')))].append(record)
    def key(record):
        return hashlib.sha256(f'{seed}:{record["img_id"]}'.encode()).hexdigest()
    ordered = [sorted(groups[group], key=key) for group in sorted(groups)]
    selected = []
    for rank in range(max((len(group) for group in ordered), default=0)):
        for group in ordered:
            if rank < len(group) and len(selected) < limit:
                record = group[rank]
                selected.append(dict(image_id=str(record['img_id']),
                                     image_path=record['img_path'],
                                     view=record.get('view', 'Unknown'),
                                     band_type=record.get('band_type', 'Unknown')))
        if len(selected) >= limit:
            break
    return selected


def parameter_summary(value):
    tensor = value.detach().float().cpu()
    return dict(shape=list(value.shape), values=tensor.reshape(-1).tolist(),
                mean=float(tensor.mean()), std=float(tensor.std(unbiased=False)),
                min=float(tensor.min()), max=float(tensor.max()))


def export_heatmap(path, sample, gates, boxes_original, input_shape):
    """Fixed [0,1] scale, padding crop BEFORE resize to original image."""
    import numpy as np
    from PIL import Image, ImageDraw
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import colormaps
    from matplotlib.colors import ListedColormap

    meta = sample.metainfo
    resampling = getattr(Image, 'Resampling', Image)
    with Image.open(meta['img_path']) as opened:
        original = opened.convert('RGB')
    ow, oh = original.size
    if (oh, ow) != tuple(meta['ori_shape'][:2]):
        raise ValueError('Loaded image shape differs from ori_shape')
    ih, iw = input_shape
    h, w = meta['img_shape'][:2]

    def overlay(values, cmap, nearest=False):
        raster = Image.fromarray(values.astype(np.float32), mode='F')
        raster = raster.resize((iw, ih), resampling.NEAREST if nearest
                               else resampling.BILINEAR)
        raster = raster.crop((0, 0, w, h)).resize((ow, oh),
            resampling.NEAREST if nearest else resampling.BILINEAR)
        color = Image.fromarray((cmap(np.asarray(raster))[..., :3] * 255).astype('uint8'))
        return Image.blend(original, color, .55)

    gt_panel = original.copy()
    draw = ImageDraw.Draw(gt_panel)
    for box in boxes_original:
        draw.rectangle(tuple(box), outline='lime', width=2)
    pred_panel = original.copy()
    draw = ImageDraw.Draw(pred_panel)
    pred = sample.pred_instances
    # No additional visualization threshold: show the actual post-NMS output.
    for box, score in zip(pred.bboxes.detach().cpu().tolist(), pred.scores.detach().cpu().tolist()):
        draw.rectangle(tuple(box), outline='red', width=2)
        draw.text((box[0], box[1]), f'{score:.3f}', fill='yellow')
    palette = ListedColormap(['#440154', '#31688e', '#35b779', '#fde725'])
    top1 = overlay(gates.argmax(0) / 3., palette, nearest=True)
    panels = [original, gt_panel] + [overlay(g, colormaps['viridis']) for g in gates]
    panels += [top1, pred_panel]
    labels = ['Original', 'GT (green)'] + [f'E{i+1} gates: 0..1' for i in range(4)]
    labels += ['Argmax: E1 purple, E2 blue, E3 green, E4 yellow', 'Post-NMS predictions (all scores)']
    # A compact contact sheet retains all eight panels, without per-map normalization.
    tile_w = min(512, ow)
    tile_h = max(1, round(oh * tile_w / ow))
    canvas = Image.new('RGB', (tile_w*4, (tile_h+40)*2+36), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, (panel, label) in enumerate(zip(panels, labels)):
        x, y = (i % 4)*tile_w, (i // 4)*(tile_h+40)
        canvas.paste(panel.resize((tile_w, tile_h)), (x, y+40))
        draw.text((x+4, y+4), label, fill='black')
    # One shared quantitative color scale, independent of image or expert.
    bar = (colormaps['viridis'](np.linspace(0, 1, max(2, tile_w*2)))[..., :3]*255).astype('uint8')
    bar = Image.fromarray(np.repeat(bar[None], 12, axis=0))
    bar_y = (tile_h+40)*2+5
    canvas.paste(bar, (tile_w, bar_y))
    draw.text((tile_w-28, bar_y), '0.0', fill='black')
    draw.text((tile_w*3+4, bar_y), '1.0', fill='black')
    canvas.save(path)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--mode', choices=('dynamic', 'uniform'), required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--out-root', type=Path, default=OUTPUT_ROOT)
    p.add_argument('--num-vis', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--expected-gt', type=int, default=4884)
    return p


def run(args, output):
    import numpy as np
    import torch
    import mmengine
    import mmcv
    from mmengine.config import Config
    from mmengine.runner import Runner, load_checkpoint, set_random_seed
    from mmdet.registry import METRICS, MODELS
    from mmdet.utils import register_all_modules
    from mmdet.evaluation.functional import eval_map
    from tools.analysis_tools.analyze_auxdet_errors import _pipeline_resizes_loaded_boxes

    if args.num_vis < 0:
        raise ValueError('num-vis must be nonnegative')
    register_all_modules(init_default_scope=True)
    set_random_seed(args.seed, deterministic=True)
    cfg = Config.fromfile(args.config)
    # Loader root only; keep batch size, transforms, scores and NMS unchanged.
    loader_cfg = cfg.val_dataloader.copy()
    loader_cfg.dataset = cfg.val_dataloader.dataset.copy()
    if 'dataset' in loader_cfg.dataset or 'datasets' in loader_cfg.dataset:
        raise ValueError('Expected the current direct VOC validation dataset')
    loader_cfg.dataset.data_root = args.data_root
    pipeline_types = [item['type'] for item in loader_cfg.dataset.pipeline]
    if pipeline_types != ['LoadImageFromFile', 'Resize', 'LoadAnnotations', 'PackDetInputs']:
        raise ValueError('Validate geometry before supporting a different val pipeline: '
                         + repr(pipeline_types))
    loader = Runner.build_dataloader(loader_cfg, seed=args.seed)
    dataset = loader.dataset
    records = [dataset.get_data_info(i) for i in range(len(dataset))]
    ids = [str(item['img_id']) for item in records]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate image IDs make deterministic attribution ambiguous')
    gt_count = sum(not ins.get('ignore_flag', 0) for item in records for ins in item['instances'])
    if gt_count != args.expected_gt:
        raise ValueError(f'GT count {gt_count} != expected {args.expected_gt}; stop comparison')
    dataset_hash = hashlib.sha256(json.dumps([
        dict(img_id=r['img_id'], width=r['width'], height=r['height'],
             view=r.get('view'), band_type=r.get('band_type'), instances=r['instances'])
        for r in records], sort_keys=True).encode()).hexdigest()
    selected = choose_images(records, args.num_vis if args.mode == 'dynamic' else 0, args.seed)
    index_by_id = {image_id: index for index, image_id in enumerate(ids)}
    for item in selected:
        item['heatmap_file'] = f'heatmaps/{index_by_id[item["image_id"]]:06d}.png'
    selected_ids = {r['image_id'] for r in selected}
    write_json(output / 'selected_images.json', dict(
        rule='round-robin sorted actual (view, band_type), SHA256(seed:image_id) within stratum',
        seed=args.seed, requested=args.num_vis, selected=selected))
    del records
    model = MODELS.build(cfg.model)
    load_checkpoint(model, args.checkpoint, map_location='cpu', strict=True)
    model.to(args.device).eval()
    neck = model.neck
    if (not neck.enable_rahmoe or neck.rahmoe_position != 'p2_bottleneck'
            or neck.rahmoe_eval_bypass or neck.heatmap_enabled or neck.heatmap_gate_enabled):
        raise ValueError('Requires active P2 RAHMoE and disabled heatmap/gate')
    moe = neck.rahmoe
    if moe.metadata_conditioning_type != 'visual':
        raise ValueError('Expected final pure visual router checkpoint/config')
    roi = model.roi_head
    if not roi.quality_enabled or not roi.quality_score_fusion_enabled:
        raise ValueError('Quality head and score fusion must remain enabled')
    if tuple(type(e).__name__ for e in moe.experts) != EXPERT_NAMES:
        raise ValueError('Expert class/order differs from the audited implementation')
    state_before = state_digest(model)
    residuals = {name: parameter_summary(value) for name, value in [
        ('gamma_shared', moe.gamma_shared), ('gamma_routed', moe.gamma_routed),
        ('p2_res_scale', neck.p2_res_scale), ('temperature', moe.router.temperature)]}
    write_json(output / 'residual_parameters.json', residuals)
    evaluator_cfg = cfg.val_evaluator
    if not isinstance(evaluator_cfg, dict) or evaluator_cfg.get('type') != 'VOCMetric':
        raise ValueError('Expected current VOCMetric configuration')
    metric = METRICS.build(evaluator_cfg)
    metric.dataset_meta = dataset.metainfo
    if metric.metric != 'mAP' or metric.scale_ranges is not None or len(dataset.metainfo['classes']) != 1:
        raise ValueError('This analysis supports current single-class, ungrouped VOC mAP')
    if metric.iou_thrs != [.5]:
        raise ValueError('Expected the final experiment VOC IoU threshold [0.5]')
    gt_is_resized = _pipeline_resizes_loaded_boxes(cfg, 'val')
    overall, target, background = Moments(), Moments(), Moments()
    domains = defaultdict(lambda: dict(moment=Moments(), images=0))
    image_mean_sum, image_mean_sq = np.zeros(4), np.zeros(4)
    seen, detections, tiny_fallbacks, batches = set(), 0, 0, 0
    per_image_fields = ['image_id', 'view', 'band_type', 'router_shape', 'input_shape',
                        'img_shape', 'ori_shape', 'scale_factor', 'valid_positions',
                        'target_positions', 'background_positions', 'ignored_positions',
                        'entropy', 'g1', 'g2', 'g3', 'g4', 'spatial_std1',
                        'spatial_std2', 'spatial_std3', 'spatial_std4']
    with (output / 'per_image_gates.csv').open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=per_image_fields)
        writer.writeheader()
        with RoutingHook(moe, args.mode) as hook, torch.inference_mode():
            for raw in loader:
                processed = model.data_preprocessor(raw, training=False)
                samples = model(**processed, mode='predict', rescale=True)
                gates, logits = hook.pop()
                batches += 1
                if gates.shape[0] != len(samples):
                    raise ValueError('Router and sample batch sizes differ')
                padded_shape = tuple(processed['inputs'].shape[-2:])
                for i, sample in enumerate(samples):
                    meta = sample.metainfo
                    image_id = str(meta['img_id'])
                    if image_id in seen:
                        raise ValueError('Repeated validation sample')
                    seen.add(image_id)
                    boxes = sample.gt_instances.bboxes.detach().cpu().numpy()
                    ignored = sample.ignored_instances.bboxes.detach().cpu().numpy()
                    masks = region_masks(boxes, ignored, meta, gates.shape[-2:],
                                         padded_shape, gt_is_resized)
                    tiny_fallbacks += masks['tiny_fallbacks']
                    g, l = gates[i], logits[i]
                    overall.update(g, l, masks['valid'])
                    target.update(g, l, masks['target'])
                    background.update(g, l, masks['background'])
                    one = Moments()
                    one.update(g, l, masks['valid'])
                    stats = one.result()
                    means = np.asarray(stats['mean'])
                    image_mean_sum += means
                    image_mean_sq += means**2
                    domain = {key: str(meta.get(key, 'Unknown')) for key in ('view', 'band_type')}
                    for key, value in domain.items():
                        group = domains[(key, value)]
                        group['images'] += 1
                        group['moment'].update(g, l, masks['valid'])
                    writer.writerow(dict(
                        image_id=image_id, **domain, router_shape=str(g.shape),
                        input_shape=str(padded_shape), img_shape=str(meta['img_shape']),
                        ori_shape=str(meta['ori_shape']), scale_factor=str(meta['scale_factor']),
                        valid_positions=stats['positions'],
                        target_positions=int(masks['target'].sum()),
                        background_positions=int(masks['background'].sum()),
                        ignored_positions=int(masks['ignored'].sum()), entropy=stats['entropy'],
                        **{f'g{j+1}': stats['mean'][j] for j in range(4)},
                        **{f'spatial_std{j+1}': stats['std'][j] for j in range(4)}))
                    detections += len(sample.pred_instances)
                    if image_id in selected_ids:
                        original_boxes = boxes / scale_xyxy(meta) if gt_is_resized else boxes
                        export_heatmap(output / 'heatmaps' / f'{index_by_id[image_id]:06d}.png',
                                       sample, g, original_boxes, padded_shape)
                # Metric stores CPU detections/GT, not Router activations.
                metric.process(raw, [sample.to('cpu').to_dict() for sample in samples])
                if moe.aux_loss is not None or neck.moe_aux_loss is not None:
                    raise RuntimeError('Auxiliary training loss was computed during inference')
                del gates, logits, processed, samples, sample, g, l, masks, one
                print(f'{args.mode}: {len(seen)}/{len(dataset)} images', flush=True)
            expected_calls = {'router', 'shared', 'out_proj', 'moe'} | {f'expert_{i}' for i in range(4)}
            if set(hook.calls) != expected_calls or any(v != batches for v in hook.calls.values()):
                raise RuntimeError(f'Unexpected module call counts: {dict(hook.calls)}')
            call_counts = dict(hook.calls)
    if len(seen) != len(dataset):
        raise RuntimeError('Validation did not cover the full dataset')
    if not selected_ids.issubset(seen) or len(list((output / 'heatmaps').glob('*.png'))) != len(selected):
        raise RuntimeError('Selected visualization samples were not all exported')
    state_after = state_digest(model)
    if state_before != state_after:
        raise RuntimeError('Model state_dict changed during inference')
    # Obtain recall from the SAME official eval_map matching implementation,
    # using the metric's collected post-NMS predictions. No alternate matcher.
    annotations, predictions = zip(*metric.results)
    dataset_type = metric.dataset_meta.get('dataset_type')
    dataset_name = 'voc' if dataset_type in ('VOC2007', 'VOC2012') else metric.dataset_meta['classes']
    ap50_raw, details = eval_map(list(predictions), list(annotations), iou_thr=.5,
                                dataset=dataset_name, eval_mode=metric.eval_mode,
                                use_legacy_coordinate=True, logger='silent')
    recall = float(details[0]['recall'][-1]) if details[0]['recall'].size else 0.
    if int(details[0]['num_gts']) != gt_count:
        raise RuntimeError('Official evaluator GT count differs from dataset count')
    metrics = {key: float(value) for key, value in metric.evaluate(len(dataset)).items()}
    if 'pascal_voc/AP50' not in metrics or 'pascal_voc/mAP' not in metrics:
        raise ValueError('Expected unmodified default VOC metric keys including AP50')
    checkpoint_hash = file_digest(args.checkpoint)
    write_csv(output / 'routing_ablation.csv', [dict(
        experiment='R0' if args.mode == 'dynamic' else 'R1', checkpoint=args.checkpoint,
        checkpoint_sha256=checkpoint_hash, routing_mode=args.mode,
        AP50=metrics['pascal_voc/AP50'], AP50_unrounded=float(ap50_raw),
        mAP_unrounded=metrics['pascal_voc/mAP'], recall=recall,
        recall_definition='official eval_map at IoU=.5; final cumulative recall of post-NMS detections',
        detection_count=detections, image_count=len(seen), gt_count=gt_count,
        dataset_sha256=dataset_hash)])
    stats = overall.result()
    write_csv(output / 'expert_usage.csv', [dict(
        expert=i+1, class_name=name, mean_gate=stats['mean'][i],
        std_gate=stats['std'][i], top1_fraction=stats['top1_fraction'][i],
        positions=stats['positions'], logits_mean=stats['logits_mean'][i],
        logits_std=stats['logits_std'][i], logits_min=stats['logits_min'][i],
        logits_max=stats['logits_max'][i]) for i, name in enumerate(EXPERT_NAMES)])
    target_stats, bg_stats = target.result(), background.result()
    write_csv(output / 'target_background_gates.csv', [dict(
        expert=i+1, class_name=name, target_mean=target_stats['mean'][i],
        background_mean=bg_stats['mean'][i],
        difference=(target_stats['mean'][i]-bg_stats['mean'][i]
                    if target.n and background.n else None),
        target_positions=target.n, background_positions=background.n,
        target_entropy=target_stats['entropy'], background_entropy=bg_stats['entropy'])
        for i, name in enumerate(EXPERT_NAMES)])
    write_csv(output / 'per_domain_gates.csv', [dict(
        field=key, domain=value, image_count=data['images'],
        positions=data['moment'].n, entropy=data['moment'].result()['entropy'],
        **{f'g{i+1}': data['moment'].result()['mean'][i] for i in range(4)})
        for (key, value), data in sorted(domains.items())])
    import subprocess
    summary = dict(mode=args.mode, git_commit=subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        git_status=subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
        config=str(Path(args.config).resolve()), checkpoint=args.checkpoint,
        checkpoint_sha256=checkpoint_hash, dataset_sha256=dataset_hash,
        data_root=args.data_root, split='val', images=len(seen), gt_count=gt_count,
        seed=args.seed, precision='FP32 (no autocast)', batch_size=loader_cfg.batch_size,
        gt_is_resized=gt_is_resized, overall=stats, target=target_stats, background=bg_stats,
        image_mean_std=np.sqrt(np.maximum(0, image_mean_sq/len(seen)-
                               (image_mean_sum/len(seen))**2)).tolist(),
        image_mean=(image_mean_sum/len(seen)).tolist(), tiny_fallbacks=tiny_fallbacks,
        module_calls=call_counts, state_sha256_before=state_before, state_sha256_after=state_after,
        official_metrics=metrics, AP50_unrounded=float(ap50_raw), recall=recall,
        detection_count=detections, test_cfg=dict(cfg.model.test_cfg),
        pipeline=list(loader_cfg.dataset.pipeline), evaluator=dict(evaluator_cfg),
        versions=dict(python=platform.python_version(), torch=torch.__version__,
                      mmengine=mmengine.__version__, mmcv=mmcv.__version__),
        device=args.device,
        gpu=(torch.cuda.get_device_name(torch.device(args.device))
             if torch.device(args.device).type == 'cuda' else None),
        top1_ties='numpy.argmax picks first expert; uniform-mode top1 is not specialization',
        measurement_note='Expert class names indicate design intent, not demonstrated specialization')
    write_json(output / 'routing_summary.json', summary)
    report = f'''# RAHMoE routing analysis: {args.mode}

Measured run: {summary['git_commit']}; {len(seen)} validation images, {gt_count} GT.
Config: {summary['config']}
Checkpoint: {args.checkpoint}
Checkpoint SHA256: {summary['checkpoint_sha256']}
Dataset SHA256: {dataset_hash}

Official metrics: {metrics}
Unrounded AP50: {float(ap50_raw):.10f}; official final cumulative Recall@IoU=.5: {recall:.10f}.
Recall uses the configured post-NMS detections (score threshold and per-image cap unchanged),
not proposal recall or recall at score .5. Metric fractions use 0..1 units.

R0 keeps the original Router return object. R1 returns (full_like(gates,.25), original_logits).
All experts, shared branch, output projection and residual parameters execute unchanged.
No auxiliary loss was computed, no gradients were enabled, hooks were removed, and
state_dict hashes before/after match. R0/R1 are separate runs: compare only when
checkpoint/dataset hashes, resolved pipeline, test_cfg, evaluator, seed and image counts agree.
This run alone does not establish a performance difference.

## Aggregation and coordinates

Overall/domain statistics weight valid spatial positions equally; per-image CSV records
each image separately and summary image_mean_std measures between-image variation.
Gate std is population std. Entropy is natural-log entropy (max log(4)). Raw logits
are before temperature scaling. Mean gates near .25 do not imply constant routing.
Argmax ties choose the first expert; R1 top1 fractions have no specialization meaning.

Validation GT resized already: {gt_is_resized}. Original GT is multiplied by scale_factor
once for masks; final predictions and visualization boxes are in original coordinates.
Grid stride is padded input size divided by actual Router size, not assumed 1024.
Valid cells have centers inside img_shape. Padding-center cells are excluded.
Boundary receptive fields may still see padding. Target mask is the union of intersecting
GT cells; tiny boxes get a nearest-valid-cell fallback when necessary ({tiny_fallbacks}).
No +1 is added to continuous mask extents. Difficult regions are excluded from both
target and background statistics. Overlapping targets are counted once. Empty target
groups are null, never fabricated zero means. The overall statistic includes all valid
cells; target/background exclude difficult cells, so their counts may sum to less.

## Visual selection and limits

Selected independently of scores: round-robin actual (view, band_type) strata,
SHA256(seed:image_id) order within each stratum. See selected_images.json.
Heatmaps use common [0,1] color range, crop padded input to img_shape, then map to
ori_shape. All post-NMS detections are displayed without another score filter.
PNG filename is the validation dataset index, linked to selected image metadata.
Only one batch's detached Router tensors is held at once; full-dataset gates are not saved.
Official VOC evaluation retains CPU detections/GT as required by its normal interface.

Expert names describe the author's structural intentions. Neither global means nor
domain differences alone establish semantic specialization or causality. R1 replaces
trained dynamic routing at inference; it is not a model retrained with uniform routing.
Historical training comparability and manually audited C cases are outside this run.
'''
    with (output / 'report.md').open('x', encoding='utf-8') as handle:
        handle.write(report)
    print(f'Completed: {output}', flush=True)


def main():
    args = parser().parse_args()
    try:
        args.out_root.resolve().relative_to(OUTPUT_ROOT.resolve())
    except ValueError as error:
        raise ValueError(f'Analysis outputs must be inside {OUTPUT_ROOT}') from error
    args.out_root.mkdir(parents=True, exist_ok=True)
    output = args.out_root / ('rahmoe_routing_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                              + '_' + args.mode + '_' + uuid4().hex[:8])
    output.mkdir(exist_ok=False)
    (output / 'heatmaps').mkdir()
    print(f'New output directory: {output}', flush=True)
    try:
        run(args, output)
    except Exception as error:
        write_json(output / 'FAILED.json', dict(error=repr(error), completed=False))
        raise


if __name__ == '__main__':
    main()
