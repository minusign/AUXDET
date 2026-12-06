"""Single-image parameter/operation accounting; no timing or memory benchmark."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.analysis_tools.analyze_auxdet_domains import digest, new_output  # noqa: E402
from tools.analysis_tools.analyze_rahmoe_routing import (  # noqa: E402
    file_digest, state_digest, write_csv, write_json)

PERFORMANCE = ROOT / ('work_dirs/paper_experiments/07_paper_results/tables/'
                      'domain_comparison_20261206_234348_567295_f1da20a2')
COMPONENTS = {
    'backbone': 'backbone', 'neck': 'neck', 'rpn': 'rpn_head', 'roi_head': 'roi_head',
    'quality_head': 'roi_head.quality_head', 'rahmoe': 'neck.rahmoe',
    'p2_down': 'neck.p2_down', 'p2_up': 'neck.p2_up',
    'router': 'neck.rahmoe.router', 'shared_expert': 'neck.rahmoe.shared',
    **{f'routed_expert_{i}': f'neck.rahmoe.experts.{i}' for i in range(4)},
    'routed_out_proj': 'neck.rahmoe.out_proj',
}


def parameters(module):
    """Deduplicate by Parameter identity, including aliases/shared weights."""
    values = {id(p): p for p in module.parameters()} if module is not None else {}
    total = sum(p.numel() for p in values.values())
    trainable = sum(p.numel() for p in values.values() if p.requires_grad)
    return dict(total=total, trainable=trainable, frozen=total-trainable)


def parameter_rows(model):
    modules = dict(model.named_modules())
    rows = [dict(component='model', path='', module_type=type(model).__name__,
                 scope='whole model', **parameters(model))]
    for label, path in COMPONENTS.items():
        rows.append(dict(component=label, path=path,
                         module_type=type(modules[path]).__name__ if path in modules else 'absent',
                         scope='inclusive submodule; overlaps parent; do not sum',
                         **parameters(modules.get(path))))
    scalar = getattr(getattr(model, 'neck', None), 'p2_res_scale', None)
    rows.append(dict(component='p2_res_scale', path='neck.p2_res_scale', module_type='Parameter',
                     scope='direct Parameter; already included in neck',
                     total=scalar.numel() if scalar is not None else 0,
                     trainable=scalar.numel() if scalar is not None and scalar.requires_grad else 0,
                     frozen=scalar.numel() if scalar is not None and not scalar.requires_grad else 0))
    quality = next(r['total'] for r in rows if r['component'] == 'quality_head')
    if quality not in (0, 16513):
        raise ValueError(f'Quality Head parameters={quality}, expected 16513; re-audit architecture')
    return rows


def conv_linear_macs(module, output_elements):
    """Conv MAC/output = input channels/groups * kernel volume; Linear = in_features."""
    if hasattr(module, 'kernel_size'):
        kernel = 1
        for size in module.kernel_size:
            kernel *= size
        return int(output_elements * (module.in_channels // module.groups) * kernel)
    return int(output_elements * module.in_features)


class OperationCapture:
    """Passive hooks: analytic Conv/Linear MACs, execution counts and actual RoIs."""
    def __init__(self, model):
        self.model, self.handles = model, []
        self.reset()

    def reset(self):
        self.macs, self.calls, self.rois = Counter(), Counter(), []

    def __enter__(self):
        import torch
        for name, module in self.model.named_modules():
            if isinstance(module, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d, torch.nn.Linear)):
                def count(mod, inputs, output, name=name):
                    self.macs[name] += conv_linear_macs(mod, output.numel())
                self.handles.append(module.register_forward_hook(count))
            if name in COMPONENTS.values():
                def called(mod, inputs, output, name=name):
                    self.calls[name] += 1
                self.handles.append(module.register_forward_hook(called))
        extractor = self.model.roi_head.bbox_roi_extractor
        def rois(mod, inputs):
            self.rois.append(int(inputs[1].shape[0]))
        self.handles.append(extractor.register_forward_pre_hook(rois))
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def rows(self):
        def within(path):
            return sum(value for name, value in self.macs.items()
                       if name == path or name.startswith(path + '.'))
        rows = [dict(component='model', conv_linear_macs=sum(self.macs.values()))]
        rows += [dict(component=label, conv_linear_macs=within(path),
                      module_forward_calls=self.calls[path]) for label, path in COMPONENTS.items()]
        return rows


def recorded_performance(directory, label, checkpoint_sha):
    """Use actual comparison CSV/manifest; never substitute supplied historical AP."""
    directory = Path(directory)
    manifest = json.loads((directory/'comparison_manifest.json').read_text())
    if manifest['checkpoint_sha256'][label] != checkpoint_sha:
        raise ValueError('Performance table checkpoint SHA256 differs from selected checkpoint')
    with (directory/'four_model_metrics.csv').open(newline='') as stream:
        rows = [r for r in csv.DictReader(stream)
                if r['model'] == label and r.get('group_type') == 'overall']
    if len(rows) != 1:
        raise ValueError('Need exactly one overall performance row for this model')
    row = rows[0]
    return dict(ap50=float(row['ap50']), recall=float(row['recall']),
                source=str(directory.resolve()), checkpoint_sha256=checkpoint_sha,
                table_sha256=file_digest(directory/'four_model_metrics.csv'))


def select_sample(records, image_id=None):
    if image_id is not None:
        indexes = [i for i,r in enumerate(records) if str(r['img_id']) == image_id]
        if len(indexes) != 1:
            raise ValueError('Requested image_id not uniquely present in validation set')
        return indexes[0], 'explicit image_id'
    for index, r in enumerate(records):
        if r['width'] == r['height']:
            return index, 'first square original image in validation order; actual tensor checked later'
    if not records:
        raise ValueError('Empty validation dataset')
    return 0, 'no square original image; first validation image, actual size reported'


def run(args):
    import torch
    import mmengine
    import mmcv
    from mmengine.config import Config
    from mmengine.runner import Runner, load_checkpoint, set_random_seed
    from mmdet.registry import DATASETS, MODELS
    from mmdet.utils import register_all_modules

    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise ValueError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before launching Python')
    register_all_modules(init_default_scope=True)
    set_random_seed(42, deterministic=True)
    cfg = Config.fromfile(args.config)
    sha = file_digest(args.checkpoint)
    performance = recorded_performance(args.performance_dir, args.model, sha)
    model = MODELS.build(cfg.model)
    load_checkpoint(model, args.checkpoint, map_location='cpu', strict=True)
    model.to(args.device).eval()
    neck, roi = model.neck, model.roi_head
    if getattr(neck, 'enable_rahmoe', False) != (args.model in 'BD'):
        raise ValueError('Model identity and RAHMoE setting disagree')
    if getattr(roi, 'quality_enabled', False) != (args.model in 'CD'):
        raise ValueError('Model identity and Quality setting disagree')
    if args.model in 'CD' and not roi.quality_score_fusion_enabled:
        raise ValueError('Normal Quality fusion must be enabled')
    if args.model in 'BD' and (neck.rahmoe_eval_bypass or neck.rahmoe_position != 'p2_bottleneck'
                               or neck.rahmoe.metadata_conditioning_type != 'visual'
                               or len(neck.rahmoe.experts) != 4):
        raise ValueError('Require normal dense dynamic P2 visual RAHMoE')
    if type(roi).__name__ not in ('StandardRoIHead', 'QualityAwareStandardRoIHead') or roi.with_mask:
        raise ValueError('Re-audit RoI/proposal accounting for a different RoI Head')
    rows = parameter_rows(model)
    output = new_output(args.out_root, 'complexity_' + args.model)
    cfg.dump(str(output/'resolved_config.py'))
    write_csv(output/'parameter_counts.csv', [dict(model=args.model, **rows[0])])
    write_csv(output/'module_parameter_counts.csv', rows[1:])

    loader_cfg = deepcopy(cfg.val_dataloader)
    loader_cfg.dataset.data_root = args.data_root
    if 'dataset' in loader_cfg.dataset or 'datasets' in loader_cfg.dataset:
        raise ValueError('Only direct validation datasets supported')
    if [x['type'] for x in loader_cfg.dataset.pipeline] != [
            'LoadImageFromFile', 'Resize', 'LoadAnnotations', 'PackDetInputs']:
        raise ValueError('Re-audit sample selection for a different validation pipeline')
    dataset = DATASETS.build(loader_cfg.dataset)
    records = [dataset.get_data_info(i) for i in range(len(dataset))]
    index, selection = select_sample(records, args.image_id)
    record = records[index]
    loader_cfg.update(batch_size=1, num_workers=0, persistent_workers=False, drop_last=False)
    loader_cfg.sampler = dict(type='DefaultSampler', shuffle=False)
    loader_cfg.pop('batch_sampler', None)
    loader_cfg.dataset.indices = [index]
    loader = Runner.build_dataloader(loader_cfg, seed=42)
    raw = next(iter(loader))
    processed = model.data_preprocessor(raw, training=False)
    sample = processed['data_samples'][0]
    meta = sample.metainfo
    if str(meta['img_id']) != str(record['img_id']):
        raise ValueError('Selected sample mismatch')
    for key in ('view', 'band_type', 'width', 'height'):
        if meta[key] != record[key]:
            raise ValueError('Real sample metadata changed')
    tensor_shape = list(processed['inputs'].shape)
    sample_info = dict(image_id=str(record['img_id']), view=record.get('view'),
        band_type=record.get('band_type'), width=record['width'], height=record['height'],
        ori_shape=list(meta['ori_shape']), img_shape=list(meta['img_shape']),
        tensor_shape=tensor_shape, scale_factor=list(meta['scale_factor']), selection=selection,
        exact_reference=tensor_shape == [1, 3, 1024, 1024] and list(meta['img_shape'][:2]) == [1024,1024],
        pixel_sha256=__import__('hashlib').sha256(processed['inputs'].detach().cpu().contiguous()
                                                .numpy().tobytes()).hexdigest(),
        annotation_sha256=digest(record['instances']))

    class PredictionGraph(torch.nn.Module):
        def __init__(self, detector):
            super().__init__()
            self.detector = detector
            self.output_count = None

        def forward(self, inputs):
            samples = self.detector(inputs=inputs,
                                    data_samples=deepcopy(processed['data_samples']), mode='predict')
            pred = samples[0].pred_instances
            self.output_count = int(pred.bboxes.shape[0])
            return pred.bboxes, pred.scores, pred.labels

    graph = PredictionGraph(model).eval()
    state_before = state_digest(model)
    analysis, trace_error, supported, by_module, by_operator, unsupported = None, None, None, {}, {}, {}
    try:
        from mmengine.analysis import FlopAnalyzer
    except ImportError as exc:
        FlopAnalyzer = None
        trace_error = repr(exc)
    with OperationCapture(model) as capture, torch.no_grad():
        if FlopAnalyzer is not None:
            try:
                analysis = FlopAnalyzer(graph, (processed['inputs'],))
                supported = float(analysis.total())
                by_module = {k: float(v) for k,v in analysis.by_module().items()}
                by_operator = {k: float(v) for k,v in analysis.by_operator().items()}
                unsupported = {k: int(v) for k,v in analysis.unsupported_ops().items()}
            except Exception as exc:
                trace_error = repr(exc)
                analysis, supported, by_module, by_operator, unsupported = None, None, {}, {}, {}
        if analysis is None:
            # Discard any partial trace counts. One normal prediction supplies
            # reliable Conv/Linear counts without inventing missing operations.
            capture.reset()
            graph(processed['inputs'])
        operations = capture.rows()
        calls = dict(capture.calls)
        roi_counts = list(capture.rois)
    if state_digest(model) != state_before:
        raise RuntimeError('Parameters/buffers changed during operation accounting')
    if len(roi_counts) > 1:
        raise RuntimeError('Unexpected repeated RoI extraction; do not publish accumulated counts')
    if args.model in 'BD' and any(calls.get(f'neck.rahmoe.experts.{i}', 0) != 1 for i in range(4)):
        raise RuntimeError('All four dense experts must execute exactly once')
    proposal_count = roi_counts[0] if roi_counts else 0
    for row in operations:
        path = '' if row['component'] == 'model' else COMPONENTS[row['component']]
        trace_path = 'detector' + ('.'+path if path else '')
        row['supported_ops_flops_fma1'] = by_module.get(trace_path)
        row['conv_linear_flops_mac2'] = 2 * row['conv_linear_macs']
        row['scope'] = 'inclusive descendants; overlaps parent; do not sum'
    # MMEngine reports one fused multiply-add as one FLOP. Its result omits
    # unsupported/ignored ops; never relabel the trace sum as complete FLOPs.
    report = dict(tool='mmengine.analysis.FlopAnalyzer', tool_version=mmengine.__version__,
        scope='single real image; normal predict incl. dynamic RPN/RoI path; preprocessing excluded',
        status='partial_supported_ops' if analysis is not None else 'conv_linear_only',
        full_model_flops=None, supported_ops_flops_fma1=supported,
        conv_linear_macs=operations[0]['conv_linear_macs'],
        conv_linear_flops_mac2=operations[0]['conv_linear_flops_mac2'],
        convention='MMEngine: 1 FMA = 1 FLOP. Analytic nn.Conv/nn.Linear: 1 MAC = 2 arithmetic FLOPs; '
                   'bias, activation, normalization, elementwise, pooling, ROIAlign/NMS excluded '
                   'from the analytic count. Functional conv/linear and custom ops are also '
                   'excluded from module-hook MACs. Do not double the mixed MMEngine sum.',
        modules=operations, by_operator=by_operator, unsupported_ops=unsupported,
        ignored_operator_types=sorted(getattr(analysis, '_ignored_ops', [])) if analysis else [],
        uncalled_trace_modules=sorted(analysis.uncalled_modules()) if analysis else [],
        trace_error=trace_error, module_forward_calls=calls,
        rpn_proposals=proposal_count, roi_count=proposal_count,
        final_detections=graph.output_count,
        proposal_count_basis='StandardRoIHead.predict_bbox concatenates every RPN bbox into '
                             'bbox2roi with no sampling/filtering before bbox_roi_extractor; '
                             'single image. Empty extractor path implies zero proposals.',
        limitations=['Full FLOPs intentionally unavailable: JIT ignores some elementwise/control '
                     'operations, data movement and NMS; custom operators may be unsupported.',
                     'Module-hook nn.Conv/nn.Linear MACs omit functional F.conv2d calls '
                     '(including dynamic spatial modulation) and custom/deformable convolutions.',
                     'RoIAlign is only in supported estimate if a tool handler exists; '
                     'RPN deformable/custom convolutions may be unsupported.',
                     'Module figures include descendants and overlap; do not sum them.',
                     'RPN/RoI counts are image- and checkpoint-dependent.',
                     'Trace failure discards partial counts and falls back to one normal '
                     'prediction with analytic Conv/Linear hooks. No feature tensors are saved.'])
    write_json(output/'flops_report.json', report)
    unsupported_rows = [dict(operator=k, occurrences=v, reason='no registered JIT FLOP handler')
                        for k,v in unsupported.items()]
    unsupported_rows.append(dict(operator='unaccounted_scope', occurrences='',
                                  reason='full FLOPs unavailable; see ignored/custom/NMS limitations'))
    if trace_error:
        unsupported_rows.append(dict(operator='trace_failure_or_unavailable', occurrences='', reason=trace_error))
    write_csv(output/'unsupported_ops.csv', unsupported_rows)
    git = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    summary = dict(schema=1, model=args.model, config=str(Path(args.config).resolve()),
        data_root=str(Path(args.data_root).resolve()), validation_ann_file=str(dataset.ann_file),
        resolved_config_sha256=file_digest(output/'resolved_config.py'),
        checkpoint=str(Path(args.checkpoint).resolve()), checkpoint_sha256=sha,
        git_commit=git, git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
        script_sha256=file_digest(__file__), sample=sample_info, params=rows[0],
        module_params={r['component']: r['total'] for r in rows[1:]},
        quality_16513_verified=next(r['total'] for r in rows if r['component']=='quality_head') == 16513,
        performance=performance, flops=report, model_state_unchanged=True,
        precision='FP32, no autocast', seed=42, device=args.device,
        environment=dict(torch=torch.__version__, mmengine=mmengine.__version__, mmcv=mmcv.__version__),
        loader_changes='batch_size=1, workers=0, deterministic single-image subset; no pipeline/model override')
    write_json(output/'complexity_summary.json', summary)
    (output/'report.md').write_text(
        '# AuxDet complexity '+args.model+'\n\n'
        f'Git: {git}\n\nCheckpoint: {args.checkpoint}\n\n'
        f'Input: {tensor_shape}; exact 1024 reference: {sample_info["exact_reference"]}.\n\n'
        f'Parameters: {rows[0]["total"]}; trainable: {rows[0]["trainable"]}; '
        f'frozen: {rows[0]["frozen"]}. Parameter identities deduplicated, buffers excluded. '
        'Submodule counts include descendants and must not be added to parent totals.\n\n'
        f'FLOPs status: {report["status"]}. Full FLOPs unavailable. '
        + report['convention']+'\n\n'+'\n\n'.join(report['limitations'])+
        '\n\nAP50 and Recall were read from the recorded comparison table and checked '
        'against checkpoint SHA256. No performance evaluation was run.\n', encoding='utf-8')
    print('Complexity results:', output, flush=True)


def comparison_rows(summaries):
    if set(summaries) != set('ABCD'):
        raise ValueError('Need exactly A/B/C/D')
    first = summaries['A']
    for label, s in summaries.items():
        if s['model'] != label:
            raise ValueError('Supplied directory model does not match its comparison role')
        for key in ('sample', 'precision', 'seed', 'environment', 'script_sha256'):
            if s[key] != first[key]:
                raise ValueError(f'{label} differs in {key}; not a unified complexity input')
        if s['performance']['table_sha256'] != first['performance']['table_sha256']:
            raise ValueError('Different source performance tables')
    rows = []
    for label,s in summaries.items():
        row = dict(model=label, params=s['params']['total'],
            trainable=s['params']['trainable'], frozen=s['params']['frozen'],
            ap50=s['performance']['ap50'], recall=s['performance']['recall'],
            conv_linear_macs=s['flops']['conv_linear_macs'],
            supported_ops_flops_fma1=s['flops']['supported_ops_flops_fma1'],
            full_model_flops=s['flops']['full_model_flops'], flops_status=s['flops']['status'],
            proposal_count=s['flops']['rpn_proposals'], roi_count=s['flops']['roi_count'],
            input_shape=json.dumps(s['sample']['tensor_shape']),
            exact_1024_reference=s['sample']['exact_reference'])
        row.update({name+'_params': value for name,value in s['module_params'].items()})
        row.update({r['component']+'_module_macs': r['conv_linear_macs']
                    for r in s['flops']['modules'] if r['component'] != 'model'})
        rows.append(row)
    deltas = []
    for left,right in (('B','A'),('C','A'),('D','A'),('D','C'),('D','B'),('C','B')):
        a,b = summaries[left],summaries[right]
        n,m = a['params']['total'],b['params']['total']
        mac_a,mac_b = a['flops']['conv_linear_macs'],b['flops']['conv_linear_macs']
        delta = dict(comparison=left+'-'+right, params_delta=n-m,
            params_growth_percent=100*(n-m)/m if m else None,
            conv_linear_macs_delta=mac_a-mac_b,
            conv_linear_macs_growth_percent=100*(mac_a-mac_b)/mac_b if mac_b else None,
            interpretation='whole-path observed delta; RPN/RoI counts may differ. '
                           'Use module counts to isolate added branch operations.')
        delta.update({name+'_params_delta': a['module_params'][name]-b['module_params'][name]
                      for name in a['module_params']})
        ma = {r['component']: r['conv_linear_macs'] for r in a['flops']['modules']}
        mb = {r['component']: r['conv_linear_macs'] for r in b['flops']['modules']}
        delta.update({name+'_module_macs_delta': ma[name]-mb[name]
                      for name in ma if name != 'model'})
        deltas.append(delta)
    return rows,deltas


def summarize(args):
    summaries = {label: json.loads((Path(path)/'complexity_summary.json').read_text())
                 for label,path in zip('ABCD', (args.a,args.b,args.c,args.d))}
    rows,deltas = comparison_rows(summaries)
    output = new_output(args.out_root, 'four_model_complexity')
    write_csv(output/'four_model_complexity.csv', rows)
    write_csv(output/'complexity_deltas.csv', deltas)
    write_json(output/'complexity_sources.json', dict(
        inputs={k: str(Path(v).resolve()) for k,v in zip('ABCD',(args.a,args.b,args.c,args.d))},
        checkpoint_sha256={k:s['checkpoint_sha256'] for k,s in summaries.items()}))
    print('Unified comparison:', output)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run')
    for name in ('config','checkpoint','data-root'):
        r.add_argument('--'+name, required=True)
    r.add_argument('--model', choices=list('ABCD'), required=True)
    r.add_argument('--image-id', help='Same ID for all models; default first square validation image')
    r.add_argument('--device', default='cuda:0')
    r.add_argument('--performance-dir', type=Path, default=PERFORMANCE)
    r.add_argument('--out-root', type=Path, default=ROOT/'work_dirs/paper_experiments/05_complexity')
    s = sub.add_parser('summarize')
    for label in 'abcd':
        s.add_argument('--'+label, required=True)
    s.add_argument('--out-root', type=Path, default=ROOT/'work_dirs/paper_experiments/07_paper_results/tables')
    return p


if __name__ == '__main__':
    args = parser().parse_args()
    {'run': run, 'summarize': summarize}[args.command](args)
