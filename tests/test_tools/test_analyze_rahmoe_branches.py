"""Branch analysis tests using stdlib unittest (pytest is not required)."""
import ast
import importlib.util
import math
from pathlib import Path
import unittest

from tools.analysis_tools.analyze_rahmoe_branches import (
    BranchCapture, FeatureMoments, REGIONS, SCOPES, accumulate_features,
    temporary_branch_ablation, validate_projection)
from tools.analysis_tools.analyze_rahmoe_routing import RoutingHook, state_digest


class TestFeatureMoments(unittest.TestCase):
    def test_streaming_matches_pooled_energy_not_average_rms(self):
        first = dict(p2=4., shared=1., routed=9., bias=1., total=16.)
        second = dict(p2=12., shared=3., routed=27., bias=3., total=48.)
        one, chunks = FeatureMoments(), FeatureMoments()
        one.add_sums(8, 4, {key: first[key] + second[key] for key in first}, 6.)
        chunks.add_sums(2, 1, first, 1.5)
        chunks.add_sums(6, 3, second, 4.5)
        self.assertEqual(one.result(), chunks.result())
        result = one.result()
        self.assertAlmostEqual(result['p2_rms'], math.sqrt(2.))
        self.assertAlmostEqual(result['shared_over_p2'], .5)
        self.assertAlmostEqual(result['shared_routed_cosine'], .5)
        self.assertEqual(result['positions'], 4)

    def test_zero_branch_and_empty_region_are_not_fabricated_cosines(self):
        self.assertIsNone(FeatureMoments().result()['p2_rms'])
        self.assertIsNone(FeatureMoments().result()['shared_routed_cosine'])
        stat = FeatureMoments()
        stat.add_sums(4, 2, dict(p2=0., shared=2., routed=0., bias=1., total=3.), 0.)
        result = stat.result()
        self.assertIsNone(result['shared_routed_cosine'])
        self.assertIsNone(result['shared_over_p2'])
        self.assertEqual(result['routed_rms'], 0.)
        self.assertIsNone(stat.result(observed_total=False)['closure_error_rms'])

    def test_nonfinite_or_negative_energies_rejected(self):
        for value in (float('inf'), float('nan'), -1.):
            with self.assertRaises(ValueError):
                FeatureMoments().add_sums(1, 1, dict(p2=value), 0.)

    def test_real_forward_signature_and_single_prediction_call(self):
        root = Path(__file__).resolve().parents[2]
        tree = ast.parse((root / 'tools/analysis_tools/analyze_rahmoe_branches.py').read_text())
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        predictions = [node for node in calls if isinstance(node.func, ast.Name)
                       and node.func.id == 'model']
        self.assertEqual(len(predictions), 1)
        self.assertEqual([(k.arg, getattr(k.value, 'value', None))
                          for k in predictions[0].keywords], [(None, None), ('mode', 'predict')])
        preprocess = [node for node in calls if isinstance(node.func, ast.Attribute)
                      and node.func.attr == 'data_preprocessor']
        self.assertEqual(len(preprocess), 1)
        base = ast.parse((root / 'mmdet/models/detectors/base.py').read_text())
        forward = next(node for node in ast.walk(base)
                       if isinstance(node, ast.FunctionDef) and node.name == 'forward')
        self.assertEqual([a.arg for a in forward.args.args],
                         ['self', 'inputs', 'data_samples', 'mode'])
        detector = ast.parse((root / 'mmdet/models/detectors/two_stage.py').read_text())
        predict = next(node for node in ast.walk(detector)
                       if isinstance(node, ast.FunctionDef) and node.name == 'predict')
        self.assertEqual(predict.args.args[-1].arg, 'rescale')
        self.assertIs(predict.args.defaults[-1].value, True)
        self.assertFalse(any(isinstance(n.func, ast.Attribute) and n.func.attr in ('save', 'backward')
                             for n in calls))


HAVE_TENSORS = (importlib.util.find_spec('torch') is not None
                and importlib.util.find_spec('numpy') is not None)


@unittest.skipUnless(HAVE_TENSORS, 'requires existing torch and numpy; no dependencies installed')
class TestRealRAHMoE(unittest.TestCase):
    def setUp(self):
        import torch
        import numpy as np
        self.torch, self.np = torch, np
        path = Path(__file__).resolve().parents[2] / 'mmdet/models/necks/rahmoe.py'
        spec = importlib.util.spec_from_file_location('_branch_test_real_rahmoe', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        torch.manual_seed(42)

        class P2(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p2_down = torch.nn.Conv2d(16, 8, 1)
                self.p2_up = torch.nn.Conv2d(8, 16, 1)
                self.p2_res_scale = torch.nn.Parameter(torch.tensor(.73))
                self.rahmoe = module.RAHMoE(dim=8, gamma_shared_init=.17, gamma_routed_init=.09)
                with torch.no_grad():
                    self.p2_up.bias.fill_(.3)

            def forward(self, x):
                u = self.p2_down(x)
                m = self.rahmoe(u)
                return x + self.p2_res_scale * self.p2_up(m - u)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.neck = P2()

            def forward(self, x):
                return self.neck(x)

        self.model = Model().eval()
        self.x = torch.randn(2, 16, 8, 12)

    def capture(self):
        with self.torch.inference_mode(), BranchCapture(self.model.neck) as hook, RoutingHook(
                self.model.neck.rahmoe, 'dynamic', capture=False) as routing:
            result = self.model(self.x)
            values = hook.pop()
        self.assertFalse(hook.handles)
        self.assertFalse(hook.pending)
        self.assertTrue(all(n == 1 for n in routing.calls.values()))
        self.assertTrue(all(n == 1 for n in hook.calls.values()))
        return result, values

    def test_s1_s2_formulas_all_experts_execute_and_state_restores(self):
        torch = self.torch
        before = state_digest(self.model)
        shared_id = id(self.model.neck.rahmoe.gamma_shared)
        routed_id = id(self.model.neck.rahmoe.gamma_routed)
        for mode in ('S1', 'S2', 'S0'):
            audit = {}
            with temporary_branch_ablation(self.model, mode, audit) as trained:
                moe, neck = self.model.neck.rahmoe, self.model.neck
                self.assertEqual(moe.gamma_routed.item(), 0. if mode == 'S1' else trained['gamma_routed'].item())
                self.assertEqual(moe.gamma_shared.item(), 0. if mode == 'S2' else trained['gamma_shared'].item())
                actual, values = self.capture()
                with torch.no_grad():
                    expected = self.x + neck.p2_res_scale * neck.p2_up(
                        moe.gamma_shared * values['shared'] + moe.gamma_routed * values['routed'])
                    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
                self.assertIsNone(moe.aux_loss)
            self.assertTrue(audit['restored'])
            self.assertEqual(before, state_digest(self.model))
            self.assertEqual(shared_id, id(moe.gamma_shared))
            self.assertEqual(routed_id, id(moe.gamma_routed))

    def test_exception_restores_parameters_and_removes_hooks(self):
        before = state_digest(self.model)
        audit = {}
        with self.assertRaisesRegex(RuntimeError, 'simulated'):
            with temporary_branch_ablation(self.model, 'S1', audit):
                with BranchCapture(self.model.neck) as hook:
                    raise RuntimeError('simulated inference failure')
        self.assertEqual(before, state_digest(self.model))
        self.assertTrue(audit['restored'])
        self.assertFalse(hook.handles)
        self.assertFalse(hook.pending)

    def test_hooks_do_not_change_forward_and_no_graph_is_retained(self):
        with self.torch.inference_mode():
            expected = self.model(self.x)
        actual, values = self.capture()
        self.assertTrue(self.torch.equal(actual, expected))
        self.assertIsNone(actual.grad_fn)
        self.assertTrue(all(v.grad_fn is None and not v.requires_grad for v in values.values()))
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_bias_not_double_counted_and_zero_gammas_not_full_bypass(self):
        torch, neck = self.torch, self.model.neck
        with torch.no_grad():
            neck.rahmoe.gamma_shared.zero_()
            neck.rahmoe.gamma_routed.zero_()
            actual = self.model(self.x)
            expected = self.x + neck.p2_res_scale * neck.p2_up.bias.view(1, -1, 1, 1)
        torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
        self.assertFalse(torch.equal(actual, self.x))

    def test_tiled_statistics_and_mask_counts_with_actual_reference_cosine(self):
        torch, np = self.torch, self.np
        audit = {}
        with temporary_branch_ablation(self.model, 'S1', audit) as trained:
            actual, values = self.capture()
            valid = np.ones((8, 12), bool)
            valid[-1] = False  # simulate padded final row
            target = np.zeros_like(valid)
            target[0, 0] = True
            masks = [dict(valid=valid, target=target, background=valid & ~target)] * 2
            outputs = []
            for tile in (2, 8):
                moments = {(s, r): FeatureMoments() for s in SCOPES for r in REGIONS}
                with torch.inference_mode():
                    accumulate_features(self.model.neck, values, masks, moments, trained, tile)
                outputs.append(moments)
            for key in outputs[0]:
                r1, r2 = outputs[0][key].result(), outputs[1][key].result()
                for name in ('p2_rms', 'shared_rms', 'routed_rms', 'bias_rms', 'total_rms'):
                    self.assertAlmostEqual(r1[name], r2[name], places=6)
            active = outputs[0][('active_mode', 'valid')].result()
            reference = outputs[0][('trained_coefficients_same_activations', 'valid')].result(False)
            self.assertEqual(active['positions'], 2 * 7 * 12)
            self.assertEqual(active['elements'], 16 * 2 * 7 * 12)
            self.assertEqual(active['routed_rms'], 0.)
            self.assertIsNone(active['shared_routed_cosine'])
            self.assertIsNotNone(reference['shared_routed_cosine'])
            self.assertGreater(reference['routed_rms'], 0.)
            self.assertAlmostEqual(active['bias_rms'], .73 * .3, places=6)
            self.assertLess(active['closure_error_rms'], 1e-6)
            self.assertEqual(outputs[0][('active_mode', 'target')].result()['positions'], 2)
            self.assertIsNone(reference['closure_error_rms'])
        self.assertTrue(audit['restored'])

    def test_reject_training_and_non_pointwise_projection(self):
        self.model.train()
        with self.assertRaises(ValueError):
            with temporary_branch_ablation(self.model, 'S1', {}):
                pass
        with self.assertRaises(ValueError):
            with BranchCapture(self.model.neck):
                pass
        self.model.eval()
        self.model.neck.p2_up = self.torch.nn.Conv2d(8, 16, 3, padding=1)
        with self.assertRaises(ValueError):
            validate_projection(self.model.neck)


if __name__ == '__main__':
    unittest.main()
