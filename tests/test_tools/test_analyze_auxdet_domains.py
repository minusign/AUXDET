"""Domain analysis tests: stdlib first, real official evaluation when installed."""
import ast
from copy import deepcopy
import csv
import gzip
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from tools.analysis_tools.analyze_auxdet_domains import (
    SIZE_RULE, dataset_identity, digest, dimensions, domain_key, grouped_records,
    new_output, parser, quantiles, size_group, summarize, training_settings,
    validate_comparison)
from tools.analysis_tools.analyze_rahmoe_routing import file_digest, write_csv, write_json


def record(image_id='a'):
    return dict(image_id=image_id, width=100, height=100, view='Air', band_type='NIR',
                img_path='/not/needed.png',
                ann=dict(bboxes=[[0, 0, 3, 3]], labels=[0],
                         bboxes_ignore=[], labels_ignore=[]), dets=[[0, 0, 3, 3, .9]])


def summary(role='A'):
    return dict(smoke_only=False, full_split_images=1, full_split_normal_gt=1, dataset_sha256='data',
                size_rule=SIZE_RULE, thresholds=[.1, .3, .5, .7, .9],
                evaluator=dict(dataset=['Target'], eval_mode='area'),
                inference_settings={}, seed=42, precision='FP32',
                analysis_script_sha256='script', evaluator_source_sha256='eval',
                deterministic_algorithms=True, cuda_matmul_allow_tf32=False,
                cudnn_allow_tf32=True,
                model_switches=dict(rahmoe_enabled=role in 'BD',
                                    rahmoe_position='p2_bottleneck' if role in 'BD' else None,
                                    quality_enabled=role in 'CD', quality_fusion=role in 'CD'))


class TestDomainUtilities(unittest.TestCase):
    def test_legacy_size_boundaries_and_original_coordinates(self):
        for edge, expected in ((7, 'tiny_lt8'), (8, 'small_8_16'),
                               (16, 'medium_16_32'), (32, 'large_ge32')):
            self.assertEqual(size_group([0, 0, edge-1, edge-1]), expected)
        d = dimensions([0, 0, 7, 7], 100, 200)
        self.assertEqual(d['area'], 64)
        self.assertEqual(d['continuous_area'], 49)
        self.assertAlmostEqual(d['relative_area'], 64/20000)
        # Original-size bin must not be confused with a resized copy.
        self.assertNotEqual(size_group([0, 0, 6, 6]), size_group([0, 0, 12, 12]))

    def test_invalid_size_fails(self):
        for box in ([4, 0, 3, 1], [0, 0, float('nan'), 1]):
            with self.assertRaises(ValueError):
                dimensions(box, 100, 100)
        with self.assertRaises(ValueError):
            dimensions([0, 0, 1, 1], 0, 1)

    def test_quantile_interpolation_and_empty(self):
        self.assertEqual(quantiles([0, 10])['0.25'], 2.5)
        self.assertIsNone(quantiles([])['0.5'])

    def test_metadata_is_not_guessed_or_normalized(self):
        self.assertEqual(domain_key('air '), 'air ')
        self.assertEqual(domain_key(None), '<missing>')
        records = [record(), dict(record('b'), view=None, band_type='SWIR')]
        groups = {(kind, name): len(rows) for kind, name, rows in grouped_records(records)}
        self.assertEqual(groups['view', '<missing>'], 1)
        self.assertEqual(groups['band_type', 'SWIR'], 1)
        self.assertEqual(groups['overall', 'all'], 2)

    def test_fingerprint_covers_gt_ignored_and_raw_domains(self):
        raw = dict(img_id='a', width=100, height=100, view='Air', band_type='NIR',
                   instances=[dict(bbox=[0, 0, 3, 3], bbox_label=0, ignore_flag=0)])
        original = digest(dataset_identity([raw]))
        for key, value in (('ignore_flag', 1), ('bbox', [0, 0, 4, 4])):
            altered = deepcopy(raw)
            altered['instances'][0][key] = value
            self.assertNotEqual(original, digest(dataset_identity([altered])))
        raw['view'] = 'Land'
        self.assertNotEqual(original, digest(dataset_identity([raw])))

    def test_summary_rejects_smoke_settings_gt_and_missing_ids(self):
        summaries = {k: summary(k) for k in 'ABCD'}
        caches = {k: [record()] for k in 'ABCD'}
        validate_comparison(summaries, caches)
        for key, value in (('smoke_only', True), ('dataset_sha256', 'different'),
                           ('seed', 123), ('inference_settings', {'nms': 'different'})):
            altered = deepcopy(summaries)
            altered['D'][key] = value
            with self.assertRaises(ValueError):
                validate_comparison(altered, caches)
        altered = deepcopy(caches)
        altered['D'][0]['ann']['bboxes'][0][0] = 1
        with self.assertRaises(ValueError):
            validate_comparison(summaries, altered)
        altered['D'] = []
        with self.assertRaises(ValueError):
            validate_comparison(summaries, altered)

    def test_output_is_unique_and_writes_exclusive(self):
        with TemporaryDirectory() as tmp:
            one, two = new_output(tmp, 'same'), new_output(tmp, 'same')
            self.assertNotEqual(one, two)
            write_json(one/'a.json', {})
            with self.assertRaises(FileExistsError):
                write_json(one/'a.json', {})

    def test_training_settings_keep_epoch_seed_init_scheduler(self):
        cfg = dict(train_cfg={'max_epochs': 24}, randomness={'seed': 42},
                   load_from=None, model={'backbone': {'init_cfg': 'ImageNet'}},
                   param_scheduler=[{'milestones': [16, 22]}],
                   train_dataloader={'batch_size': 4})
        settings = training_settings(cfg)
        self.assertEqual(settings['train_cfg']['max_epochs'], 24)
        self.assertEqual(settings['initialization']['backbone']['init_cfg'], 'ImageNet')
        self.assertEqual(settings['scheduler'][0]['milestones'], [16, 22])

    def test_help_and_required_subcommands(self):
        args = parser().parse_args(['run', '--config', 'c', '--checkpoint', 'w',
                                    '--data-root', 'd', '--model-name', 'A', '--smoke-test', '8'])
        self.assertEqual(args.smoke_test, 8)
        self.assertEqual(args.device, 'cuda:0')

    def test_real_forward_signature_no_duplicate_prediction_or_preprocessing(self):
        root = Path(__file__).resolve().parents[2]
        tree = ast.parse((root/'tools/analysis_tools/analyze_auxdet_domains.py').read_text())
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
        predictions = [n for n in calls if isinstance(n.func, ast.Name) and n.func.id == 'model']
        self.assertEqual(len(predictions), 1)
        self.assertEqual([k.arg for k in predictions[0].keywords], [None, 'mode'])
        self.assertEqual(predictions[0].keywords[-1].value.value, 'predict')
        preprocess = [n for n in calls if isinstance(n.func, ast.Attribute)
                      and n.func.attr == 'data_preprocessor']
        self.assertEqual(len(preprocess), 1)
        base = ast.parse((root/'mmdet/models/detectors/base.py').read_text())
        forward = next(n for n in ast.walk(base) if isinstance(n, ast.FunctionDef)
                       and n.name == 'forward')
        self.assertEqual([a.arg for a in forward.args.args],
                         ['self', 'inputs', 'data_samples', 'mode'])
        two_stage = ast.parse((root/'mmdet/models/detectors/two_stage.py').read_text())
        predict = next(n for n in ast.walk(two_stage) if isinstance(n, ast.FunctionDef)
                       and n.name == 'predict')
        self.assertEqual(predict.args.args[-1].arg, 'rescale')
        self.assertIs(predict.args.defaults[-1].value, True)
        self.assertFalse(any(isinstance(n.func, ast.Attribute) and n.func.attr in
                             ('backward', 'save', 'step') for n in calls))

    def test_full_summary_stdlib_and_mixed_domain_size_columns(self):
        with TemporaryDirectory() as tmp:
            dirs = {}
            for label in 'ABCD':
                directory = Path(tmp)/label
                directory.mkdir()
                dirs[label.lower()] = str(directory)
                with gzip.open(directory/'predictions.jsonl.gz', 'xt') as stream:
                    stream.write(json.dumps(record())+'\n')
                manifest = dict(summary(label), predictions_sha256=file_digest(directory/'predictions.jsonl.gz'),
                                model_name=label, checkpoint_sha256=label,
                                provenance=dict(evidence_complete=False, settings_sha256=None))
                write_json(directory/'domain_summary.json', manifest)
                row = dict(group_type='overall', group='all', ap50=.7, tp=1, fp=0, fn=0)
                for name, kind in (('overall_metrics.csv', 'overall'),
                                    ('per_view_metrics.csv', 'view'),
                                    ('per_band_metrics.csv', 'band_type'),
                                    ('per_view_band_metrics.csv', 'view_band')):
                    write_csv(directory/name, [dict(row, group_type=kind)])
                write_csv(directory/'per_size_metrics.csv', [dict(size_group='tiny_lt8', ap50=.7,
                                                                  global_matching_recall=1.)])
                write_csv(directory/'threshold_analysis.csv', [dict(row, threshold=.5)])
                write_csv(directory/'per_image_errors.csv', [dict(image_id='a', threshold=.5,
                                                                  view='Air', band_type='NIR',
                                                                  tp=1, fp=0, fn=0)])
            summarize(SimpleNamespace(**dirs, out_root=Path(tmp)/'tables'))
            outputs = list((Path(tmp)/'tables').iterdir())
            self.assertEqual(len(outputs), 1)
            with (outputs[0]/'domain_deltas.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 20)
            self.assertTrue(all(float(r['ap50_delta']) == 0 for r in rows))
            self.assertTrue(all('descriptive only' in r['interpretation'] for r in rows))
            with gzip.open(outputs[0]/'paired_predictions.jsonl.gz', 'rt') as stream:
                pair = json.loads(next(stream))
            self.assertEqual(set(pair['predictions']), set('ABCD'))


HAVE_EVAL = all(importlib.util.find_spec(name) is not None
                for name in ('numpy', 'torch', 'mmcv', 'mmengine'))


@unittest.skipUnless(HAVE_EVAL, 'requires existing torch/numpy/MMCV/MMEngine; never install automatically')
class TestOfficialEvaluation(unittest.TestCase):
    def setUp(self):
        from mmdet.utils import register_all_modules
        register_all_modules(init_default_scope=True)
        self.evaluator = dict(dataset=('Target',), eval_mode='area')

    def test_perfect_match(self):
        from tools.analysis_tools.analyze_auxdet_domains import evaluate_group
        out = evaluate_group([record()], self.evaluator)
        self.assertEqual((out['tp'], out['fp'], out['fn']), (1, 0, 0))
        self.assertAlmostEqual(out['ap50'], 1.)

    def test_duplicate_ignored_background_and_no_prediction(self):
        from tools.analysis_tools.analyze_auxdet_domains import evaluate_group
        r = record()
        r['ann']['bboxes_ignore'] = [[20, 20, 23, 23]]
        r['ann']['labels_ignore'] = [0]
        r['dets'] += [[0, 0, 3, 3, .8], [20, 20, 23, 23, .7], [70, 70, 73, 73, .6]]
        out = evaluate_group([r], self.evaluator)
        self.assertEqual((out['tp'], out['fp'], out['fn'], out['ignored_pred']), (1, 2, 0, 1))
        self.assertEqual(out['duplicate_fp'], 1)
        r['dets'] = []
        out = evaluate_group([r], self.evaluator)
        self.assertEqual((out['tp'], out['fp'], out['fn']), (0, 0, 1))

    def test_no_gt_and_empty_domain_ap_undefined(self):
        from tools.analysis_tools.analyze_auxdet_domains import evaluate_group
        r = record()
        r['ann']['bboxes'], r['ann']['labels'] = [], []
        out = evaluate_group([r], self.evaluator)
        self.assertEqual(out['fp'], 1)
        self.assertIsNone(out['ap50'])
        self.assertIsNone(evaluate_group([], self.evaluator)['ap50'])

    def test_low_iou_and_multiple_targets(self):
        from tools.analysis_tools.analyze_auxdet_domains import evaluate_group
        r = record()
        r['ann']['bboxes'] += [[10, 10, 13, 13]]
        r['ann']['labels'] += [0]
        r['dets'] += [[12, 12, 15, 15, .8]]
        out = evaluate_group([r], self.evaluator)
        self.assertEqual((out['tp'], out['fp'], out['fn']), (1, 1, 1))

    def test_out_of_scale_correct_detection_is_ignored_not_false_positive(self):
        from tools.analysis_tools.analyze_auxdet_domains import size_evaluation
        r = record()
        r['ann']['bboxes'] += [[20, 20, 35, 35]]  # 16x16 legacy: next bin
        r['ann']['labels'] += [0]
        r['dets'] += [[20, 20, 35, 35, .99]]
        rows = size_evaluation([r], self.evaluator)
        self.assertEqual((rows[0]['tp'], rows[0]['fp']), (1, 0))
        self.assertEqual((rows[2]['tp'], rows[2]['fp']), (1, 0))
        self.assertAlmostEqual(rows[0]['ap50'], 1.)
        self.assertIsNone(rows[1]['ap50'])

    def test_threshold_only_filters_existing_results(self):
        from tools.analysis_tools.analyze_auxdet_domains import arrays
        from tools.analysis_tools.analyze_auxdet_quality import final_errors
        r = record()
        r['dets'] += [[70, 70, 73, 73, .3]]
        self.assertEqual(final_errors(*arrays(r), threshold=.3)['fp'], 1)
        self.assertEqual(final_errors(*arrays(r), threshold=.5)['fp'], 0)


if __name__ == '__main__':
    unittest.main()
