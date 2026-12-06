"""Inference-only shared/routed residual ablation for the existing P2 RAHMoE.

S1 zeros gamma_routed, S2 zeros gamma_shared. Optional S0 retains both for a
same-tool reference. All experts and the original dynamic router still run.
Only small diagnostic projection tiles are recomputed; detector inference,
its preprocessing, quality fusion and NMS follow the original model once.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.analysis_tools.analyze_rahmoe_routing import (  # noqa: E402
    EXPERT_NAMES, RoutingHook, file_digest, parameter_summary, region_masks,
    state_digest, write_csv, write_json)

MODES = ('S0', 'S1', 'S2')
REGIONS = ('valid', 'target', 'background')
SCOPES = ('active_mode', 'trained_coefficients_same_activations')


@contextmanager
def temporary_branch_ablation(model, mode, audit):
    """Restore scalar Parameter VALUES and audit the whole state even on error."""
    import torch
    if mode not in MODES or model.training:
        raise ValueError('Expected S0/S1/S2 and an eval-mode model')
    moe = model.neck.rahmoe
    parameters = {key: getattr(moe, key) for key in ('gamma_shared', 'gamma_routed')}
    if any(not isinstance(p, torch.nn.Parameter) or p.ndim != 0
           for p in parameters.values()):
        raise ValueError('Both gamma values must remain scalar Parameters')
    if any(not torch.isfinite(p).item() for p in parameters.values()):
        raise ValueError('Non-finite trained gamma')
    originals = {key: p.detach().clone() for key, p in parameters.items()}
    audit.update(mode=mode, restored=False, state_sha256_before=state_digest(model),
                 original_gammas={key: float(p.item()) for key, p in originals.items()})
    try:
        with torch.no_grad():
            if mode == 'S1':
                moe.gamma_routed.zero_()
            elif mode == 'S2':
                moe.gamma_shared.zero_()
        audit['active_gammas'] = {key: float(p.item()) for key, p in parameters.items()}
        audit['state_sha256_active_before'] = state_digest(model)
        yield originals
    finally:
        # A hashing error must not prevent restoration of the two parameters.
        try:
            audit['state_sha256_active_after'] = state_digest(model)
        finally:
            with torch.no_grad():
                for key, p in parameters.items():
                    p.copy_(originals[key])
            audit['state_sha256_restored'] = state_digest(model)
            audit['restored'] = audit['state_sha256_restored'] == audit['state_sha256_before']
            audit['parameter_objects_preserved'] = all(
                getattr(moe, key) is p for key, p in parameters.items())
        if not audit['restored'] or not audit['parameter_objects_preserved']:
            raise RuntimeError('Full model state failed restoration verification')
        if audit.get('state_sha256_active_before') != audit['state_sha256_active_after']:
            raise RuntimeError('Model state changed during inference beyond the requested ablation')


class BranchCapture:
    """Read-only hooks retaining at most one batch's detached tensor views."""

    KEYS = {'p2', 'u', 'shared', 'routed', 'm', 'delta', 'up'}

    def __init__(self, neck):
        self.neck = neck
        self.pending = {}
        self.handles = []
        self.calls = Counter()

    def _save(self, key, value):
        import torch
        if self.neck.training or torch.is_grad_enabled():
            raise RuntimeError('Branch capture requires eval and disabled gradients')
        if key in self.pending or not isinstance(value, torch.Tensor):
            raise RuntimeError(f'Unexpected/repeated tensor at {key}')
        # Current source has no in-place changes to these tensors after hooks.
        # No clone of full [B,256,H,W] maps is needed.
        self.pending[key] = value.detach()
        self.calls[key] += 1

    def _down(self, module, inputs, output):
        self._save('p2', inputs[0])
        self._save('u', output)

    def _up(self, module, inputs, output):
        self._save('delta', inputs[0])
        self._save('up', output)

    def _output(self, key):
        def hook(module, inputs, output):
            self._save(key, output)
        return hook

    def __enter__(self):
        if self.neck.training:
            raise ValueError('Call eval() before installing branch hooks')
        try:
            for module, hook in (
                    (self.neck.p2_down, self._down),
                    (self.neck.rahmoe.shared, self._output('shared')),
                    (self.neck.rahmoe.out_proj, self._output('routed')),
                    (self.neck.rahmoe, self._output('m')),
                    (self.neck.p2_up, self._up)):
                self.handles.append(module.register_forward_hook(hook))
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def pop(self):
        if set(self.pending) != self.KEYS:
            raise RuntimeError(f'Incomplete branch execution: {sorted(self.pending)}')
        values, self.pending = self.pending, {}
        return values

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.pending.clear()


class FeatureMoments:
    """Pool float64 energies/dot products over channels and valid positions."""

    FIELDS = ('p2', 'shared', 'routed', 'bias', 'total', 'closure_error')

    def __init__(self):
        self.elements = self.positions = 0
        self.energies = {key: 0. for key in self.FIELDS}
        self.dot = 0.
        self.closure_max_abs = 0.

    def add_sums(self, elements, positions, energies, dot, closure_max_abs=0.):
        if elements < 0 or positions < 0:
            raise ValueError('Counts cannot be negative')
        if not all(math.isfinite(v) and v >= 0 for v in energies.values()):
            raise ValueError('Non-finite/negative feature energy')
        if not math.isfinite(dot) or not math.isfinite(closure_max_abs):
            raise ValueError('Non-finite feature product')
        self.elements += int(elements)
        self.positions += int(positions)
        for key in self.FIELDS:
            self.energies[key] += float(energies.get(key, 0.))
        self.dot += float(dot)
        self.closure_max_abs = max(self.closure_max_abs, float(closure_max_abs))

    def result(self, observed_total=True):
        rms = {key: math.sqrt(value / self.elements) if self.elements else None
               for key, value in self.energies.items()}
        result = dict(elements=self.elements, positions=self.positions,
                      **{key + '_rms': value for key, value in rms.items()})
        for key in ('shared', 'routed', 'bias', 'total'):
            result[key + '_over_p2'] = (rms[key] / rms['p2']
                                       if rms['p2'] is not None and rms['p2'] > 0 else None)
        denom = math.sqrt(self.energies['shared']) * math.sqrt(self.energies['routed'])
        result['shared_routed_cosine'] = (max(-1., min(1., self.dot / denom))
                                           if denom > 0 else None)
        result['closure_max_abs'] = self.closure_max_abs if self.elements else None
        result['closure_relative_l2'] = (math.sqrt(self.energies['closure_error'] / self.energies['total'])
                                          if self.energies['total'] > 0 else None)
        if not observed_total:
            # A reference reconstructed from trained gammas is not an observed
            # full-model output in S1/S2, so no closure measurement exists.
            for key in ('closure_error_rms', 'closure_max_abs', 'closure_relative_l2'):
                result[key] = None
        return result


def validate_projection(neck):
    import torch
    up = neck.p2_up
    if (not isinstance(up, torch.nn.Conv2d) or up.kernel_size != (1, 1)
            or up.stride != (1, 1) or up.padding != (0, 0)
            or up.dilation != (1, 1) or up.groups != 1):
        raise ValueError('Contribution decomposition requires the actual pointwise P_up')
    if neck.rahmoe.out_proj.bias is not None:
        raise ValueError('Re-audit changed out_proj bias before interpreting contributions')
    if not isinstance(neck.p2_res_scale, torch.nn.Parameter) or neck.p2_res_scale.ndim != 0:
        raise ValueError('Expected scalar p2_res_scale Parameter')


def accumulate_features(neck, captured, masks, moments, originals, rows_per_chunk):
    """Project per-image row tiles, with bias counted once, never per branch."""
    import torch
    import torch.nn.functional as F
    if rows_per_chunk <= 0 or torch.is_grad_enabled():
        raise ValueError('Positive tile height and disabled gradients required')
    validate_projection(neck)
    x = captured['p2']
    if (x.ndim != 4 or x.shape != captured['up'].shape or len(masks) != x.shape[0]
            or any(v.shape != captured['u'].shape for k, v in captured.items()
                   if k in ('m', 'delta', 'shared', 'routed'))
            or x.shape[0] != captured['u'].shape[0]
            or x.shape[-2:] != captured['u'].shape[-2:]):
        raise RuntimeError('Captured P2 and RAHMoE geometry do not align')
    rho = neck.p2_res_scale.detach()
    gs, gr = neck.rahmoe.gamma_shared.detach(), neck.rahmoe.gamma_routed.detach()
    gs0, gr0 = originals['gamma_shared'], originals['gamma_routed']
    weight = neck.p2_up.weight.detach()
    bias = neck.p2_up.bias
    for i, image_masks in enumerate(masks):
        for begin in range(0, x.shape[-2], rows_per_chunk):
            end = min(begin + rows_per_chunk, x.shape[-2])
            sl = (slice(i, i + 1), slice(None), slice(begin, end), slice(None))
            tile = {key: value[sl] for key, value in captured.items()}
            if any(not torch.isfinite(v).all().item() for v in tile.values()):
                raise RuntimeError('Non-finite captured branch feature')
            torch.testing.assert_close(tile['delta'], tile['m'] - tile['u'], rtol=0., atol=0.)
            # Same elementwise operation order as RAHMoE.forward.
            torch.testing.assert_close(tile['m'], tile['u'] + gs * tile['shared'] + gr * tile['routed'],
                                       rtol=0., atol=0.)
            ds0 = rho * F.conv2d(gs0 * tile['shared'], weight, bias=None)
            dr0 = rho * F.conv2d(gr0 * tile['routed'], weight, bias=None)
            bias_map = (torch.zeros_like(tile['p2']) if bias is None else
                        (rho * bias.detach()).view(1, -1, 1, 1).expand_as(tile['p2']))
            # Ablations only zero a gamma; they never replace it with another value.
            ds = ds0 if gs.item() == gs0.item() else torch.zeros_like(ds0)
            dr = dr0 if gr.item() == gr0.item() else torch.zeros_like(dr0)
            if gs.item() not in (0., gs0.item()) or gr.item() not in (0., gr0.item()):
                raise RuntimeError('Unexpected gamma value outside the requested ablation')
            total = rho * tile['up']  # actual executed total, including P_up bias
            closure = total - (ds + dr + bias_map)
            scopes = {
                'active_mode': (ds, dr, total, closure),
                'trained_coefficients_same_activations': (ds0, dr0, ds0 + dr0 + bias_map, None)}
            for scope, (shared, routed, residual, error) in scopes.items():
                for region in REGIONS:
                    mask = torch.as_tensor(image_masks[region][begin:end], device=x.device, dtype=torch.bool)
                    positions = int(mask.sum().item())
                    if not positions:
                        continue
                    values = {key: value[0, :, mask].double() for key, value in
                              dict(p2=tile['p2'], shared=shared, routed=routed,
                                   bias=bias_map, total=residual).items()}
                    energies = {key: float((value * value).sum().item()) for key, value in values.items()}
                    dot = float((values['shared'] * values['routed']).sum().item())
                    max_error = 0.
                    if error is not None:
                        err = error[0, :, mask].double()
                        energies['closure_error'] = float(err.square().sum().item())
                        max_error = float(err.abs().max().item())
                    moments[(scope, region)].add_sums(
                        positions * x.shape[1], positions, energies, dot, max_error)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--mode', choices=MODES, required=True,
                   help='S1 shared only, S2 routed only, S0 unmodified same-tool reference')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--expected-images', type=int, default=2000)
    p.add_argument('--expected-gt', type=int, default=4884)
    p.add_argument('--smoke-test', type=int, default=0, metavar='N',
                   help='First N validation images only; not a paper metric')
    p.add_argument('--rows-per-chunk', type=int, default=16,
                   help='Diagnostic projection tile height, not a model parameter')
    p.add_argument('--out-root', type=Path,
                   default=ROOT / 'work_dirs/paper_experiments/04_interpretability')
    return p


def run(args, output):
    import numpy as np
    import torch
    import mmcv
    import mmengine
    from mmengine.config import Config
    from mmengine.runner import Runner, load_checkpoint, set_random_seed
    from mmdet.registry import MODELS, METRICS
    from mmdet.utils import register_all_modules
    from mmdet.evaluation.functional import eval_map
    from tools.analysis_tools.analyze_auxdet_errors import _pipeline_resizes_loaded_boxes

    if args.smoke_test < 0 or args.rows_per_chunk <= 0:
        raise ValueError('smoke-test must be nonnegative and tile height positive')
    if torch.device(args.device).type == 'cuda' and os.environ.get(
            'CUBLAS_WORKSPACE_CONFIG') not in (':4096:8', ':16:8'):
        raise ValueError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python')
    register_all_modules(init_default_scope=True)
    set_random_seed(args.seed, deterministic=True)
    cfg = Config.fromfile(args.config)
    loader_cfg = deepcopy(cfg.val_dataloader)
    if 'dataset' in loader_cfg.dataset or 'datasets' in loader_cfg.dataset:
        raise ValueError('Expected current direct VOC validation dataset')
    loader_cfg.dataset.data_root = args.data_root
    cfg.val_dataloader = loader_cfg
    if ([item['type'] for item in loader_cfg.dataset.pipeline] !=
            ['LoadImageFromFile', 'Resize', 'LoadAnnotations', 'PackDetInputs']):
        raise ValueError('Re-audit changed validation geometry before analysis')
    if loader_cfg.sampler.get('shuffle', False) or loader_cfg.get('drop_last', False):
        raise ValueError('Expected ordered full validation without drop_last')
    loader = Runner.build_dataloader(loader_cfg, seed=args.seed)
    dataset = loader.dataset
    records = [dataset.get_data_info(i) for i in range(len(dataset))]
    ids = [str(r['img_id']) for r in records]
    gt_count = sum(not ins.get('ignore_flag', 0) for r in records for ins in r['instances'])
    if (len(ids) != args.expected_images or gt_count != args.expected_gt
            or len(set(ids)) != len(ids) or len(dataset.metainfo['classes']) != 1):
        raise ValueError(f'Stop comparison: {len(ids)} images/{gt_count} GT; expected '
                         f'{args.expected_images}/{args.expected_gt}; unique IDs/one class required')
    dataset_hash = hashlib.sha256(json.dumps([
        dict(img_id=r['img_id'], width=r['width'], height=r['height'],
             view=r.get('view'), band_type=r.get('band_type'), instances=r['instances'])
        for r in records], sort_keys=True).encode()).hexdigest()
    if args.smoke_test:
        loader_cfg = deepcopy(loader_cfg)
        loader_cfg.dataset.indices = list(range(min(args.smoke_test, len(dataset))))
        loader = Runner.build_dataloader(loader_cfg, seed=args.seed)
    gt_is_resized = _pipeline_resizes_loaded_boxes(cfg, 'val')
    if gt_is_resized:
        raise ValueError('Current VOCMetric must receive original-coordinate GT')
    model = MODELS.build(cfg.model)
    load_checkpoint(model, args.checkpoint, map_location='cpu', strict=True)
    model.to(args.device).eval()
    neck, roi = model.neck, model.roi_head
    if (not neck.enable_rahmoe or neck.rahmoe_position != 'p2_bottleneck'
            or neck.rahmoe_eval_bypass or neck.heatmap_enabled or neck.heatmap_gate_enabled
            or neck.rahmoe.metadata_conditioning_type != 'visual'):
        raise ValueError('Requires active visual P2 RAHMoE and no heatmap gating')
    if not roi.quality_enabled or not roi.quality_score_fusion_enabled:
        raise ValueError('Quality Head and original quality fusion must stay enabled')
    if tuple(type(e).__name__ for e in neck.rahmoe.experts) != EXPERT_NAMES:
        raise ValueError('Expert implementation/order differs from the audited model')
    validate_projection(neck)
    metric = METRICS.build(cfg.val_evaluator)
    metric.dataset_meta = dataset.metainfo
    if (cfg.val_evaluator.get('type') != 'VOCMetric' or metric.metric != 'mAP'
            or metric.iou_thrs != [.5] or metric.scale_ranges is not None):
        raise ValueError('Expected original ungrouped VOCMetric at IoU .5')
    moments = {(scope, region): FeatureMoments() for scope in SCOPES for region in REGIONS}
    trained_parameters = {key: parameter_summary(value) for key, value in (
        ('gamma_shared', neck.rahmoe.gamma_shared), ('gamma_routed', neck.rahmoe.gamma_routed),
        ('p2_res_scale', neck.p2_res_scale))}
    projection = dict(out_proj_bias=neck.rahmoe.out_proj.bias is not None,
                      p2_up_bias=neck.p2_up.bias is not None,
                      p2_up_weight_shape=list(neck.p2_up.weight.shape))
    audit, geometry = {}, []
    seen, detections, batches, tiny_fallbacks = [], 0, 0, 0
    capture, routing = BranchCapture(neck), RoutingHook(neck.rahmoe, 'dynamic', capture=False)
    try:
        with temporary_branch_ablation(model, args.mode, audit) as originals:
            with torch.inference_mode(), routing, capture:
                for raw in loader:
                    processed = model.data_preprocessor(raw, training=False)
                    samples = model(**processed, mode='predict')
                    features = capture.pop()
                    if features['p2'].shape[0] != len(samples):
                        raise RuntimeError('Hook and sample batch size mismatch')
                    padded_shape = tuple(processed['inputs'].shape[-2:])
                    masks = []
                    for sample in samples:
                        index = len(seen)
                        meta = sample.metainfo
                        image_id = str(meta['img_id'])
                        if image_id != ids[index]:
                            raise RuntimeError('Validation order changed or image repeated')
                        for instance_name, ignored in (('gt_instances', False), ('ignored_instances', True)):
                            actual = getattr(sample, instance_name).bboxes.detach().cpu().numpy()
                            expected = [x['bbox'] for x in records[index]['instances']
                                        if bool(x.get('ignore_flag', 0)) == ignored]
                            np.testing.assert_allclose(actual, np.asarray(expected).reshape(-1, 4),
                                                       atol=1e-5, rtol=0.)
                        one = region_masks(
                            sample.gt_instances.bboxes.cpu().numpy(),
                            sample.ignored_instances.bboxes.cpu().numpy(), meta,
                            features['p2'].shape[-2:], padded_shape, gt_is_resized)
                        masks.append(one)
                        tiny_fallbacks += one['tiny_fallbacks']
                        if len(geometry) < 8:
                            geometry.append(dict(image_id=image_id, padded_shape=list(padded_shape),
                                p2_shape=list(features['p2'].shape[1:]), img_shape=list(meta['img_shape']),
                                ori_shape=list(meta['ori_shape']), scale_factor=list(meta['scale_factor'])))
                        seen.append(image_id)
                        detections += len(sample.pred_instances)
                    accumulate_features(neck, features, masks, moments, originals, args.rows_per_chunk)
                    metric.process(raw, [sample.to('cpu').to_dict() for sample in samples])
                    if neck.moe_aux_loss is not None or neck.rahmoe.aux_loss is not None:
                        raise RuntimeError('Training auxiliary loss computed during inference')
                    batches += 1
                    del features, masks, processed, samples, sample
                    print(f'{args.mode}: {len(seen)}/{len(loader.dataset)} images', flush=True)
            required = {'router', 'shared', 'out_proj', 'moe'} | {f'expert_{i}' for i in range(4)}
            if set(routing.calls) != required or any(n != batches for n in routing.calls.values()):
                raise RuntimeError(f'Unexpected model branch calls: {dict(routing.calls)}')
            if set(capture.calls) != BranchCapture.KEYS or any(n != batches for n in capture.calls.values()):
                raise RuntimeError(f'Unexpected feature hook calls: {dict(capture.calls)}')
            if len(seen) != len(loader.dataset) or len(set(seen)) != len(seen):
                raise RuntimeError('Incomplete or repeated validation images')
            if any(p.grad is not None for p in model.parameters()):
                raise RuntimeError('Unexpected parameter gradients')
    finally:
        audit['hooks_removed'] = not capture.handles and not routing.handles
        audit['feature_cache_cleared'] = not capture.pending
        write_json(output / 'state_restoration.json', audit)

    annotations, predictions = zip(*metric.results)
    dtype = dataset.metainfo.get('dataset_type')
    dataset_name = 'voc' if dtype in ('VOC2007', 'VOC2012') else dataset.metainfo['classes']
    ap, detail = eval_map(list(predictions), list(annotations), iou_thr=.5,
                          dataset=dataset_name, eval_mode=metric.eval_mode,
                          use_legacy_coordinate=True, logger='silent')
    actual_gt = sum(len(a['bboxes']) for a in annotations)
    if int(detail[0]['num_gts']) != actual_gt or int(detail[0]['num_dets']) != detections:
        raise RuntimeError('Evaluator and observed GT/detection counts differ')
    official = {key: float(value) for key, value in metric.evaluate(len(seen)).items()}
    np.testing.assert_allclose(official['pascal_voc/mAP'], ap, atol=1e-8, rtol=0.)
    recall = float(detail[0]['recall'][-1]) if detail[0]['recall'].size else 0.
    checkpoint_hash = file_digest(args.checkpoint)
    row = dict(mode=args.mode, smoke_only=bool(args.smoke_test), AP50_unrounded=float(ap),
               mAP_unrounded=official['pascal_voc/mAP'], AP50=official['pascal_voc/AP50'],
               recall=recall, detection_count=detections, image_count=len(seen), gt_count=actual_gt,
               gamma_shared=audit['active_gammas']['gamma_shared'],
               gamma_routed=audit['active_gammas']['gamma_routed'],
               p2_res_scale=trained_parameters['p2_res_scale']['values'][0],
               checkpoint_sha256=checkpoint_hash, dataset_sha256=dataset_hash,
               state_restored=audit['restored'])
    row['retained_components'] = {'S0': 'shared+routed+P_up_bias',
                                  'S1': 'shared+P_up_bias',
                                  'S2': 'routed+P_up_bias'}[args.mode]
    feature_rows = [dict(mode=args.mode, scope=scope, region=region,
                        total_source=('observed_p2_up_output' if scope == 'active_mode' else
                                      'algebraic_trained_gamma_reference_not_a_second_forward'),
                        **moments[(scope, region)].result(scope == 'active_mode'))
                    for scope in SCOPES for region in REGIONS]
    write_csv(output / 'branch_ablation.csv', [row])
    write_csv(output / 'branch_feature_stats.csv', feature_rows)
    resolved = cfg.pretty_text
    (output / 'resolved_config.py').write_text(resolved, encoding='utf-8')
    summary = dict(
        completed=True, mode=args.mode, smoke_only=bool(args.smoke_test),
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        git_status=subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
        config=str(Path(args.config).resolve()), resolved_config_sha256=hashlib.sha256(resolved.encode()).hexdigest(),
        script_sha256=file_digest(__file__), checkpoint=str(Path(args.checkpoint).resolve()),
        checkpoint_sha256=checkpoint_hash, dataset_sha256=dataset_hash,
        dataset_fingerprint_scope='Same ordered parsed annotations/metadata hash as analyze_rahmoe_routing; image bytes not hashed',
        analyzed_ids_sha256=hashlib.sha256(json.dumps(seen).encode()).hexdigest(),
        full_dataset_images=len(records), full_dataset_gt=gt_count, image_count=len(seen), gt_count=actual_gt,
        data_root=str(Path(args.data_root).resolve()), split='val', seed=args.seed,
        device=args.device, gpu=(torch.cuda.get_device_name(torch.device(args.device))
                               if torch.device(args.device).type == 'cuda' else None),
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        precision='FP32 inference, float64 feature energy accumulation',
        cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        allow_tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        allow_tf32_cudnn=torch.backends.cudnn.allow_tf32,
        batch_size=loader_cfg.batch_size, rows_per_chunk=args.rows_per_chunk,
        versions=dict(python=platform.python_version(), torch=torch.__version__,
                      mmcv=mmcv.__version__, mmengine=mmengine.__version__),
        parameters=trained_parameters, projection=projection, restoration=audit,
        module_calls=dict(routing.calls), feature_hook_calls=dict(capture.calls),
        test_cfg=dict(cfg.model.test_cfg), evaluator=dict(cfg.val_evaluator),
        pipeline=list(loader_cfg.dataset.pipeline), geometry_audit=geometry,
        tiny_target_fallbacks=tiny_fallbacks, metrics=row, feature_stats=feature_rows,
        coefficient_scopes=list(SCOPES))
    write_json(output / 'branch_summary.json', summary)
    (output / 'report.md').write_text(build_report(summary), encoding='utf-8')
    print(json.dumps(dict(output=str(output), metrics=row), indent=2), flush=True)


def build_report(s):
    return f'''# RAHMoE branch ablation: {s['mode']}

{'SMOKE ONLY: subset results are not paper metrics.' if s['smoke_only'] else 'Full validation run.'}
Git: {s['git_commit']}; seed {s['seed']}; images {s['image_count']}; normal GT {s['gt_count']}.
Checkpoint: {s['checkpoint']}; SHA256: {s['checkpoint_sha256']}.
Dataset SHA256: {s['dataset_sha256']}. Fingerprint covers parsed annotations,
metadata and order, not image bytes. Exact config and runtime versions are saved.

## Actual source and ablation
AuxFPN.forward: x=laterals[0] after top-down and before output convolutions;
u=p2_down(x); m=RAHMoE(u); y=x+rho*p2_up(m-u).
RAHMoE.forward: m=u+gamma_shared*shared(u)+gamma_routed*routed(u).
routed is the dynamic gate-weighted sum of all four experts AFTER out_proj.
Both gammas and rho=p2_res_scale are scalar Parameters. out_proj has no bias;
p2_up is a learned 1x1 convolution with bias in the current model.

S1 changes only gamma_routed to zero; S2 changes only gamma_shared to zero.
S0 is an optional same-tool unmodified reference. Expert modules are not removed
or skipped: shared, router, all four experts, out_proj and P_up execute once per
batch in every mode. P_down, P_up, rho, quality fusion, RPN, threshold and NMS stay
unchanged. No checkpoint is saved. Temporary values are restored in finally.
Restoration including all persistent model buffers: {s['restoration']['restored']}.
Hooks removed: {s['restoration']['hooks_removed']}. Original/active parameters:
{json.dumps(s['parameters'], indent=2)}
{json.dumps(s['restoration']['active_gammas'], indent=2)}

## Feature contributions
Write P_up(z)=A(z)+b. The diagnostic decomposition is:
Ds=rho*A(gamma_shared*shared), Dr=rho*A(gamma_routed*routed), Db=rho*b.
Bias appears exactly once; it is never added to each expert contribution.
The actual total residual is rho*captured_P_up_output. The actual M and P_up input
are checked against the model's original equation, including operation order.
closure_error compares the observed total to Ds+Dr+Db. Small differences can
arise from FP32 subtraction (m-u) and separate tiled projection arithmetic.

active_mode uses the actual ablated gammas. One contribution is zero in S1/S2,
so its cosine with the other is undefined (null). The separate scope
trained_coefficients_same_activations applies the original trained gammas to
the SAME captured shared/routed features, without another detector forward.
Its total is an algebraic reference, NOT a measured complete-model prediction.
It permits an informative shared/routed cosine even in a single-branch run.

All RMS values are sqrt(sum(value**2)/N), pooled over channels and masked spatial
positions over the dataset. Ratios are ratios of pooled RMS, not averages of
per-image ratios. Cosine is pooled sum(Ds*Dr)/sqrt(sum(Ds**2)*sum(Dr**2)).
Zero denominators or empty regions produce null. Reductions use float64.
valid excludes padded cell centers; target/background reuse the routing tool's
GT rasterization and exclude difficult GT regions. valid includes difficult
regions, so target+background may not equal valid. Geometry comes from actual
P2 and padded-input shapes, not an assumed image size. Annotation coordinates
are checked against the dataset; GT has no effect on model forward or scoring.

Hooks retain only one batch of detached tensors. A uses functional convolution
on one image and {s['rows_per_chunk']}-row tiles without bias. These diagnostic
linear projections do not invoke or alter model modules. No full validation
feature tensors are saved. Peak extra memory still depends on batch/image size.

## Evaluation and interpretation limits
The original VOCMetric and eval_map are reused, at IoU .5 with legacy +1
coordinates and the configured AP method. AP50 is the rounded metric field;
AP50_unrounded and mAP_unrounded retain precision in 0..1 units. Recall is the
final cumulative official detection PR recall, not proposal recall. Original
final boxes use TwoStageDetector.predict's default rescale=True; no unsupported
rescale keyword is sent to BaseDetector.forward. Preprocessing/inference run
once per batch. Quality fusion remains enabled; routing stays dynamic.

Metrics: {json.dumps(s['metrics'], indent=2)}

Gamma magnitudes alone cannot rank branch importance. RMS/cosine describe
features, not causal gains in AP. Both-zero gammas leave rho*b and therefore
are not equivalent to whole-MoE bypass when P_up bias is nonzero. This tool
does not create that conflated control. For tiny S1/S2 differences, rerun S0,
S1 and S2 on the SAME GPU and compare checkpoint/data/config fingerprints,
precision, deterministic flags and batch size before drawing conclusions.
'''


def main():
    args = parser().parse_args()
    root = args.out_root.resolve()
    try:
        root.relative_to((ROOT / 'work_dirs/paper_experiments/04_interpretability').resolve())
    except ValueError as exc:
        raise ValueError('Outputs must stay under paper_experiments/04_interpretability') from exc
    output = root / ('moe_branch_ablation_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                     + '_' + args.mode + ('_SMOKE' if args.smoke_test else '') + '_' + uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    print(f'New output directory: {output}', flush=True)
    try:
        run(args, output)
    except Exception as exc:
        write_json(output / 'FAILED.json', dict(completed=False, error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
