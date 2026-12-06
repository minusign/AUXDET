"""Real-data, one-batch AuxDet validation; never runs an epoch or saves weights.

Run from the repository root. JSON records go to stdout; choose a NEW log
file in the shell if persistence is needed. Failures are reported and re-raised.
The only data-loader overrides are root, batch size, worker count and ordering.
Training/validation pipelines and model hyperparameters stay unchanged.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import platform
import subprocess
import sys
import traceback
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields), ensure_ascii=False), flush=True)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, nargs='+')
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, choices=(2, 4), default=2)
    parser.add_argument('--precision', nargs='+', choices=('fp32', 'amp'),
                        default=['fp32', 'amp'])
    return parser.parse_args()


def data_root(dataset, root):
    if 'dataset' in dataset:
        data_root(dataset['dataset'], root)
    elif 'datasets' in dataset:
        for item in dataset['datasets']:
            data_root(item, root)
    else:
        dataset['data_root'] = root


def loader_config(cfg, split, args):
    loader = copy.deepcopy(cfg[f'{split}_dataloader'])
    data_root(loader.dataset, args.data_root)
    loader.batch_size = args.batch_size
    loader.num_workers = 0
    loader.persistent_workers = False
    loader.drop_last = False
    loader.sampler.shuffle = False
    return loader


def run_case(config, precision, args):
    import mmcv
    import mmengine
    import torch
    from mmengine.config import Config
    from mmengine.runner import Runner, set_random_seed
    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules
    import mmdet
    import mmdet.models.roi_heads.bbox_heads.bbox_head as bbox_module

    device = torch.device(args.device)
    if precision == 'amp' and device.type != 'cuda':
        raise ValueError('AMP verification requires a CUDA device.')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    cfg = Config.fromfile(str(Path(config).resolve()))  # handles custom_imports
    register_all_modules(init_default_scope=True)
    set_random_seed(42, deterministic=False)
    emit('environment', config=str(Path(config).resolve()), precision=precision,
         batch_size=args.batch_size, python=platform.python_version(),
         torch=torch.__version__, mmcv=mmcv.__version__,
         mmengine=mmengine.__version__, mmdet=mmdet.__version__,
         device=str(device), gpu=(torch.cuda.get_device_name(device)
                                  if device.type == 'cuda' else None),
         git_commit=subprocess.check_output(
             ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
         initialization=cfg.model.backbone.get('init_cfg'),
         model_train_cfg=dict(cfg.model.train_cfg),
         model_test_cfg=dict(cfg.model.test_cfg),
         optimizer=dict(cfg.optim_wrapper.optimizer),
         auto_scale_lr=dict(cfg.get('auto_scale_lr', {})),
         scheduler=list(cfg.param_scheduler),
         randomness=dict(cfg.get('randomness', {})))
    model = MODELS.build(copy.deepcopy(cfg.model))
    # Uses the configured ImageNet initialization, never an AuxDet checkpoint.
    model.init_weights()
    model.to(device)
    assert model.roi_head.train_cfg == cfg.model.train_cfg.rcnn
    assert model.roi_head.test_cfg == cfg.model.test_cfg.rcnn
    emit('built', detector=type(model).__name__, rpn=type(model.rpn_head).__name__,
         roi=type(model.roi_head).__name__,
         quality_parameters=sum(p.numel() for n, p in model.named_parameters()
                                if 'quality_head.' in n))

    observations = dict(features=[], roi_shapes=[], cls=[], quality=[])

    def neck_hook(module, inputs, output):
        observations['features'].append([list(t.shape) for t in output])

    def roi_hook(module, inputs, output):
        observations['roi_shapes'].append(list(output.shape))

    def bbox_hook(module, inputs, output):
        observations['cls'].append(output[0].detach().float())

    def quality_hook(module, inputs, output):
        observations['quality'].append(output.detach().float())

    handles = [model.neck.register_forward_hook(neck_hook),
               model.roi_head.bbox_roi_extractor.register_forward_hook(roi_hook),
               model.roi_head.bbox_head.register_forward_hook(bbox_hook)]
    quality_head = getattr(model.roi_head, 'quality_head', None)
    if quality_head is not None:
        handles.append(quality_head.register_forward_hook(quality_hook))

    train_loader = Runner.build_dataloader(loader_config(cfg, 'train', args), seed=42)
    train_raw = next(iter(train_loader))
    assert len(train_raw['data_samples']) == args.batch_size, 'Incomplete train batch'
    model.train()
    batch = model.data_preprocessor(train_raw, training=True)
    emit('train_batch', input_shape=list(batch['inputs'].shape),
         images=[dict(img_id=str(s.get('img_id')), img_shape=s.img_shape,
                      scale_factor=s.scale_factor, gt_count=len(s.gt_instances))
                 for s in batch['data_samples']])
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg.optim_wrapper.optimizer.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=precision == 'amp')
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, enabled=precision == 'amp'):
        losses = model(**batch, mode='loss')
        total, log_vars = model.parse_losses(losses)
    assert torch.isfinite(total), 'Non-finite total loss'
    assert 'loss_cls' in losses and 'loss_bbox' in losses
    if quality_head is not None:
        assert 'loss_roi_quality' in losses
    if getattr(model.neck, 'enable_rahmoe', False):
        assert 'loss_rahmoe_aux' in losses
    scaler.scale(total).backward()
    scaler.unscale_(optimizer)
    groups = {}
    nonfinite = 0
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        grad = parameter.grad.detach().float()
        bad = int((~torch.isfinite(grad)).sum().item())
        nonfinite += bad
        group = ('quality' if 'quality_head.' in name else
                 'router' if 'router' in name else
                 'experts' if 'expert' in name else
                 'bbox_regression' if '.fc_reg.' in name else
                 'bbox_classification' if '.fc_cls.' in name else
                 'other')
        item = groups.setdefault(group, dict(squared_norm=0., nonfinite=0,
                                             parameters_with_grad=0))
        item['squared_norm'] += grad.square().sum().item()
        item['nonfinite'] += bad
        item['parameters_with_grad'] += 1
    for item in groups.values():
        item['norm'] = item.pop('squared_norm') ** .5
    emit('backward', losses={k: float(v.detach()) for k, v in log_vars.items()},
         grad_groups=groups, nonfinite_grad_elements=nonfinite,
         features=observations['features'], roi_shapes=observations['roi_shapes'])
    assert nonfinite == 0, 'Non-finite gradients (including AMP after unscale)'
    for group in ('bbox_classification', 'bbox_regression'):
        assert groups.get(group, {}).get('norm', 0) > 0, group
    if quality_head is not None:
        assert groups.get('quality', {}).get('norm', 0) > 0, 'Quality gradient absent'
    if getattr(model.neck, 'enable_rahmoe', False):
        for group in ('router', 'experts'):
            assert groups.get(group, {}).get('norm', 0) > 0, group
    # No optimizer step or checkpoint write is needed for this smoke test.
    optimizer.zero_grad(set_to_none=True)
    del total, losses, batch, train_raw, train_loader, optimizer
    model.eval()
    for value in observations.values():
        value.clear()
    val_loader = Runner.build_dataloader(loader_config(cfg, 'val', args), seed=42)
    val_raw = next(iter(val_loader))
    assert len(val_raw['data_samples']) == args.batch_size, 'Incomplete val batch'
    batch = model.data_preprocessor(val_raw, training=False)
    original_nms = bbox_module.multiclass_nms
    nms_count = 0
    score_offset = 0

    def checked_nms(boxes, scores, score_thr, nms_cfg, max_num, **kwargs):
        nonlocal nms_count, score_offset
        assert score_thr == .001 and nms_cfg.iou_threshold == .5 and max_num == 100
        assert torch.isfinite(boxes).all() and torch.isfinite(scores).all()
        cls = observations['cls'][-1][score_offset:score_offset + len(scores)]
        if quality_head is not None and model.roi_head.quality_score_fusion_enabled:
            q = observations['quality'][-1][score_offset:score_offset + len(scores)]
            expected = model.roi_head._fuse_cls_scores(
                cls, q, model.roi_head.quality_alpha).softmax(-1)
        else:
            expected = cls.softmax(-1)
        assert torch.allclose(scores.float(), expected, atol=1e-5, rtol=1e-4)
        score_offset += len(scores)
        nms_count += 1
        return original_nms(boxes, scores, score_thr, nms_cfg, max_num, **kwargs)

    with torch.no_grad(), torch.autocast(device_type=device.type,
                                        enabled=precision == 'amp'):
        with patch.object(bbox_module, 'multiclass_nms', checked_nms):
            predictions = model(**batch, mode='predict')
    assert nms_count > 0, 'No real NMS calls were exercised'
    assert getattr(model.neck, 'moe_aux_loss', None) is None
    assert len(observations['roi_shapes']) == 1, 'Unexpected repeated RoIAlign'
    assert len(observations['cls']) == 1, 'Unexpected repeated bbox forward'
    if quality_head is not None:
        assert len(observations['quality']) == 1
    output = []
    for sample in predictions:
        pred = sample.pred_instances
        assert torch.isfinite(pred.bboxes).all() and torch.isfinite(pred.scores).all()
        output.append(dict(img_id=str(sample.get('img_id')), count=len(pred),
                           bbox_min=(float(pred.bboxes.min()) if len(pred) else None),
                           bbox_max=(float(pred.bboxes.max()) if len(pred) else None),
                           score_min=(float(pred.scores.min()) if len(pred) else None),
                           score_max=(float(pred.scores.max()) if len(pred) else None),
                           ori_shape=sample.ori_shape, scale_factor=sample.scale_factor))
    emit('prediction', nms_calls=nms_count, outputs=output,
         features=observations['features'], roi_shapes=observations['roi_shapes'])
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    peak = (torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None)
    reserved = (torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None)
    for handle in handles:
        handle.remove()
    emit('case_passed', config=config, precision=precision, batch_size=args.batch_size,
         peak_allocated_bytes=peak, peak_reserved_bytes=reserved)


def main():
    args = arguments()
    passed = 0
    planned = len(args.config) * len(args.precision)
    for config in args.config:
        for precision in args.precision:
            try:
                run_case(config, precision, args)
            except Exception as error:
                torch = sys.modules.get('torch')
                peak = (torch.cuda.max_memory_allocated()
                        if torch is not None and torch.cuda.is_initialized()
                        else None)
                emit('case_failed', config=config, precision=precision,
                     batch_size=args.batch_size, error=repr(error),
                     peak_allocated_bytes=peak, traceback=traceback.format_exc())
                emit('summary', passed=passed, failed=1,
                     not_run=planned - passed - 1, skipped=0)
                raise
            passed += 1
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    emit('summary', passed=passed, failed=0, not_run=0, skipped=0)


if __name__ == '__main__':
    main()
