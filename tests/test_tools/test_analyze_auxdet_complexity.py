"""Complexity accounting tests; runnable with unittest, no pytest required."""
import ast
from copy import deepcopy
import csv
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from tools.analysis_tools.analyze_auxdet_complexity import (
    comparison_rows, conv_linear_macs, parameters, parser, recorded_performance,
    select_sample, summarize)


def summaries():
    return {label: dict(
        model=label, sample=dict(image_id='one', tensor_shape=[1,3,1024,1024], exact_reference=True),
        precision='FP32', seed=42, environment={}, script_sha256='same', checkpoint_sha256=label,
        params=dict(total=100+i*10, trainable=80+i*10, frozen=20),
        module_params={'quality_head': 16513 if label in 'CD' else 0},
        performance=dict(ap50=.78, recall=.87, table_sha256='table'),
        flops=dict(conv_linear_macs=1000+i*100, supported_ops_flops_fma1=None,
                   full_model_flops=None, status='conv_linear_only', rpn_proposals=300, roi_count=300,
                   modules=[dict(component='quality_head',conv_linear_macs=10 if label in 'CD' else 0)]))
        for i,label in enumerate('ABCD')}


class TestAccounting(unittest.TestCase):
    def test_parameter_identity_deduplication_and_freeze(self):
        a = SimpleNamespace(numel=lambda: 10, requires_grad=True)
        b = SimpleNamespace(numel=lambda: 7, requires_grad=False)
        module = SimpleNamespace(parameters=lambda: iter([a,a,b,b]))
        self.assertEqual(parameters(module), dict(total=17, trainable=10, frozen=7))
        self.assertEqual(parameters(None), dict(total=0, trainable=0, frozen=0))

    def test_grouped_conv_and_linear_macs(self):
        conv = SimpleNamespace(in_channels=8, groups=4, kernel_size=(3,3))
        self.assertEqual(conv_linear_macs(conv, 100), 1800)
        self.assertEqual(conv_linear_macs(SimpleNamespace(in_features=64), 8), 512)

    def test_real_sample_selection(self):
        records = [dict(img_id='a',width=100,height=80),dict(img_id='b',width=1024,height=1024)]
        self.assertEqual(select_sample(records)[0], 1)
        self.assertEqual(select_sample(records,'a')[0], 0)
        self.assertEqual(select_sample(records[:1])[0], 0)
        with self.assertRaises(ValueError):
            select_sample(records,'unknown')

    def test_performance_reads_real_fields_and_rejects_wrong_checkpoint(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory/'comparison_manifest.json').write_text(json.dumps({'checkpoint_sha256':{'A':'abc'}}))
            (directory/'four_model_metrics.csv').write_text(
                'model,group_type,ap50,recall\nA,overall,0.78490722,0.8731\nA,view,0.1,0.2\n')
            result = recorded_performance(directory,'A','abc')
            self.assertEqual(result['ap50'], .78490722)
            self.assertEqual(result['recall'], .8731)
            with self.assertRaises(ValueError):
                recorded_performance(directory,'A','wrong')

    def test_comparison_no_completed_field_and_no_fabricated_full_flops(self):
        rows,deltas = comparison_rows(summaries())
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(r['full_model_flops'] is None for r in rows))
        self.assertEqual(deltas[0]['params_delta'],10)
        self.assertEqual(deltas[0]['params_growth_percent'],10.)
        self.assertEqual(deltas[1]['quality_head_params_delta'],16513)
        self.assertEqual(deltas[1]['quality_head_module_macs_delta'],10)
        for key,value in (('sample',{}),('precision','FP16'),('environment',{'version':'other'})):
            changed = summaries()
            changed['D'][key] = value
            with self.assertRaises(ValueError):
                comparison_rows(changed)

    def test_summary_writes_new_directory_and_preserves_existing(self):
        with TemporaryDirectory() as tmp:
            paths = {}
            for label,summary in summaries().items():
                path=Path(tmp)/label
                path.mkdir()
                (path/'complexity_summary.json').write_text(json.dumps(summary))
                paths[label.lower()] = str(path)
            args = SimpleNamespace(**paths,out_root=Path(tmp)/'tables')
            summarize(args)
            summarize(args)
            outputs=list((Path(tmp)/'tables').iterdir())
            self.assertEqual(len(outputs),2)
            with (outputs[0]/'four_model_complexity.csv').open() as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),4)
            self.assertEqual(rows[0]['full_model_flops'],'')

    def test_interface_and_scope_static(self):
        root=Path(__file__).resolve().parents[2]
        tree=ast.parse((root/'tools/analysis_tools/analyze_auxdet_complexity.py').read_text())
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)]
        predict=[n for n in calls if isinstance(n.func,ast.Attribute) and n.func.attr=='detector']
        self.assertEqual(len(predict),1)
        self.assertEqual([k.arg for k in predict[0].keywords],['inputs','data_samples','mode'])
        self.assertEqual(predict[0].keywords[-1].value.value,'predict')
        preprocess=[n for n in calls if isinstance(n.func,ast.Attribute) and n.func.attr=='data_preprocessor']
        self.assertEqual(len(preprocess),1)
        forbidden={'backward','step','save','synchronize','max_memory_allocated',
                   'reset_peak_memory_stats','perf_counter','time','sleep'}
        self.assertFalse(any(isinstance(n.func,ast.Attribute) and n.func.attr in forbidden for n in calls))
        base=ast.parse((root/'mmdet/models/detectors/base.py').read_text())
        forward=next(n for n in ast.walk(base) if isinstance(n,ast.FunctionDef) and n.name=='forward')
        self.assertEqual([a.arg for a in forward.args.args],['self','inputs','data_samples','mode'])
        two=ast.parse((root/'mmdet/models/detectors/two_stage.py').read_text())
        predict=next(n for n in ast.walk(two) if isinstance(n,ast.FunctionDef) and n.name=='predict')
        self.assertEqual(predict.args.args[-1].arg,'rescale')
        self.assertIs(predict.args.defaults[-1].value,True)

    def test_cli_no_speed_options(self):
        args=parser().parse_args(['run','--config','c','--checkpoint','p','--data-root','d','--model','A'])
        self.assertEqual(args.device,'cuda:0')
        self.assertFalse(hasattr(args,'warmup'))


HAVE_TORCH=importlib.util.find_spec('torch') is not None


@unittest.skipUnless(HAVE_TORCH,'requires existing torch; no dependencies installed')
class TestRealModules(unittest.TestCase):
    def test_real_quality_parameter_count_and_tied_weights(self):
        import torch
        quality=torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(1),
            torch.nn.Linear(256,64),torch.nn.ReLU(),torch.nn.Linear(64,1))
        self.assertEqual(parameters(quality)['total'],16513)
        quality[2].weight.requires_grad_(False)
        self.assertEqual(parameters(quality)['frozen'],16384)
        alias=torch.nn.ModuleList([quality,quality])
        self.assertEqual(parameters(alias)['total'],16513)

    def test_passive_hooks_count_dense_experts_and_roi(self):
        import torch
        from tools.analysis_tools.analyze_auxdet_complexity import OperationCapture
        class Extractor(torch.nn.Module):
            def forward(self,x,rois):
                return x
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.neck=torch.nn.Module()
                self.neck.rahmoe=torch.nn.Module()
                self.neck.rahmoe.experts=torch.nn.ModuleList([torch.nn.Conv2d(2,2,1) for _ in range(4)])
                self.roi_head=torch.nn.Module()
                self.roi_head.bbox_roi_extractor=Extractor()
            def forward(self,x):
                for expert in self.neck.rahmoe.experts:
                    x=expert(x)
                return self.roi_head.bbox_roi_extractor(x,torch.zeros(3,5))
        toy=Toy()
        with OperationCapture(toy) as capture:
            toy(torch.ones(1,2,4,4))
            self.assertEqual(capture.rows()[0]['conv_linear_macs'],256)
            self.assertEqual(capture.rois,[3])
            self.assertTrue(all(capture.calls[f'neck.rahmoe.experts.{i}']==1 for i in range(4)))
        self.assertEqual(len(capture.handles),0)


HAVE_ANALYSIS=HAVE_TORCH and importlib.util.find_spec('mmengine') is not None


@unittest.skipUnless(HAVE_ANALYSIS,'requires existing torch/MMEngine; no dependencies installed')
class TestRealAnalysis(unittest.TestCase):
    def test_mmengine_one_fma_convention(self):
        import torch
        from mmengine.analysis import FlopAnalyzer
        model=torch.nn.Conv2d(2,3,1,bias=False).eval()
        analysis=FlopAnalyzer(model,(torch.ones(1,2,4,4),))
        self.assertEqual(analysis.total(),96)
        self.assertEqual(dict(analysis.unsupported_ops()),{})


if __name__=='__main__':
    unittest.main()
