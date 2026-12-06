"""Synthetic tests: no dataset, checkpoint or network download required."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from tools.analysis_tools.analyze_rahmoe_routing import (
    EXPERT_NAMES, Moments, RoutingHook, choose_images, region_masks,
    scale_xyxy, state_digest, write_csv, write_json)


def meta(img_shape=(8, 8), scale=(1., 1.)):
    return dict(img_shape=img_shape, scale_factor=scale)


def test_original_to_resized_masks_and_padding():
    masks = region_masks([[2, 1, 4, 3]], [], meta((9, 13), (2., 2.)),
                         (4, 6), (16, 24))
    assert masks['valid'].sum() == 6
    expected = np.zeros((4, 6), dtype=bool)
    expected[:2, 1] = True
    np.testing.assert_array_equal(masks['target'], expected)
    assert not (masks['background'] & ~masks['valid']).any()
    assert masks['background'].sum() == 4
    # Already-resized boxes must not be scaled a second time.
    resized = region_masks([[4, 2, 8, 6]], [], meta((9, 13), (2., 2.)),
                           (4, 6), (16, 24), gt_is_resized=True)
    np.testing.assert_array_equal(resized['target'], masks['target'])


def test_nonuniform_scale_and_non1024_grid():
    masks = region_masks([[1, 2, 2, 4]], [], meta((12, 15), (3., 2.)),
                         (3, 4), (12, 16))
    assert masks['target'].sum() == 2
    assert masks['target'][1, 0] and masks['target'][1, 1]
    assert masks['valid'].all()


def test_tiny_border_box_survives_but_padding_does_not():
    masks = region_masks([[12.7, 8.7, 12.8, 8.8]], [], meta((9, 13)),
                         (4, 6), (16, 24))
    assert masks['target'].sum() == 1
    assert masks['tiny_fallbacks'] == 1
    assert not (masks['target'] & ~masks['valid']).any()
    point = region_masks([[2, 2, 2, 2]], [], meta(), (2, 2), (8, 8))
    assert point['target'].sum() == 1


def test_overlaps_union_and_difficult_exclusion():
    masks = region_masks([[0, 0, 8, 8], [0, 0, 8, 8]], [[4, 0, 8, 4]],
                         meta(), (2, 2), (8, 8))
    assert masks['target'].sum() == 3
    assert masks['ignored'].sum() == 1
    assert masks['background'].sum() == 0
    assert not (masks['target'] & masks['ignored']).any()


def test_empty_gt_and_independent_batch_geometry():
    first = region_masks([], [], meta(), (2, 2), (8, 8))
    second = region_masks([[0, 0, 1, 1]], [], meta((3, 3)), (2, 2), (8, 8))
    assert first['target'].sum() == 0 and first['background'].sum() == 4
    assert second['valid'].sum() == 1 and second['target'].sum() == 1
    assert first['background'].sum() == 4  # no shared mutable masks


@pytest.mark.parametrize('scale', [(0, 1), (float('nan'), 1), (1, 2, 3), (1, 2, 3, 4)])
def test_invalid_scales_rejected(scale):
    with pytest.raises(ValueError):
        scale_xyxy(meta(scale=scale))


def test_streaming_moments_entropy_and_batch_independence():
    g = np.array([[[.1, .4]], [[.2, .3]], [[.3, .2]], [[.4, .1]]])
    l = np.log(g)
    all_stats, split_stats = Moments(), Moments()
    all_stats.update(g, l, np.ones((1, 2), dtype=bool))
    split_stats.update(g[:, :, :1], l[:, :, :1], np.ones((1, 1), dtype=bool))
    split_stats.update(g[:, :, 1:], l[:, :, 1:], np.ones((1, 1), dtype=bool))
    for key, values in all_stats.result().items():
        np.testing.assert_allclose(values, split_stats.result()[key])
    np.testing.assert_allclose(all_stats.result()['mean'], [.25]*4)
    assert all_stats.result()['std'][0] > 0  # mean .25 is not constant routing
    np.testing.assert_allclose(all_stats.result()['top1_fraction'], [.5, 0, 0, .5])
    uniform = Moments()
    uniform.update(np.full((4, 2, 2), .25), np.zeros((4, 2, 2)), np.ones((2, 2), bool))
    assert uniform.result()['entropy'] == pytest.approx(np.log(4))
    assert Moments().result()['mean'] == [None]*4


def test_selection_uses_metadata_not_predictions_and_is_order_independent():
    records = [dict(img_id=str(i), img_path=f'{i}.png', view=view, band_type=band)
               for i, (view, band) in enumerate([
                   ('Air', 'LWIR'), ('Land', 'NIR'), ('Space', 'SWIR'),
                   ('Unknown', 'Unreported'), ('Air', 'LWIR')])]
    chosen = choose_images(records, 4, 42)
    assert chosen == choose_images(list(reversed(records)), 4, 42)
    assert len({(r['view'], r['band_type']) for r in chosen}) == 4
    assert choose_images(records, 0, 42) == []


def test_outputs_refuse_overwrite(tmp_path):
    write_json(tmp_path / 'x.json', {'valid': True})
    with pytest.raises(FileExistsError):
        write_json(tmp_path / 'x.json', {})
    write_csv(tmp_path / 'x.csv', [{'a': 1}])
    with pytest.raises(FileExistsError):
        write_csv(tmp_path / 'x.csv', [{'a': 2}])


def make_moe():
    torch = pytest.importorskip('torch')
    path = Path(__file__).resolve().parents[2] / 'mmdet/models/necks/rahmoe.py'
    spec = importlib.util.spec_from_file_location('_routing_test_rahmoe', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(42)
    return torch, module.RAHMoE(dim=8).eval()


def test_dynamic_hook_exact_identity_and_removed_after_use():
    torch, moe = make_moe()
    x = torch.randn(2, 8, 8, 12)
    before = state_digest(moe)
    with torch.no_grad():
        expected = moe(x)
        with RoutingHook(moe, 'dynamic') as hook:
            actual = moe(x)
            gates, logits = hook.pop()
            np.testing.assert_allclose(gates.sum(1), 1., atol=1e-6)
            assert not isinstance(gates, torch.Tensor) and not isinstance(logits, torch.Tensor)
            assert torch.equal(actual, expected)
        assert torch.equal(moe(x), expected)
    assert state_digest(moe) == before
    assert all(count == 1 for count in hook.calls.values())
    assert hook.handles == [] and hook.pending is None
    assert moe.aux_loss is None


def test_uniform_only_replaces_gates_preserves_logits_and_residual_equation():
    torch, moe = make_moe()
    x = torch.randn(2, 8, 8, 12)
    assert tuple(type(e).__name__ for e in moe.experts) == EXPERT_NAMES
    original, observed = {}, {}

    def before_hook(module, inputs, output):
        original['gates'], original['logits'] = output

    def after_hook(module, inputs, output):
        observed['gates'], observed['logits'] = output

    first = moe.router.register_forward_hook(before_hook)
    before = state_digest(moe)
    with torch.no_grad():
        normal = moe(x)
        with RoutingHook(moe, 'uniform') as hook:
            last = moe.router.register_forward_hook(after_hook)
            try:
                actual = moe(x)
                gates, _ = hook.pop()
            finally:
                last.remove()
            assert observed['logits'] is original['logits']
            assert observed['gates'] is not original['gates']
            assert np.all(gates == .25)
            assert np.all(gates.sum(1) == 1)
        # Full equation uses the existing shared, expert and projection modules.
        expected = x + moe.gamma_shared * moe.shared(x) + moe.gamma_routed * moe.out_proj(
            torch.stack([e(x) for e in moe.experts], dim=1).mul(.25).sum(1))
        assert torch.allclose(actual, expected, atol=1e-6)
        assert torch.equal(moe(x), normal)
    first.remove()
    assert state_digest(moe) == before
    assert all(count == 1 for count in hook.calls.values())


def test_hook_refuses_training_and_removes_on_exception():
    torch, moe = make_moe()
    moe.train()
    with pytest.raises(RuntimeError, match='inference-only'):
        with RoutingHook(moe):
            pass
    moe.eval()
    with pytest.raises(ValueError):
        with RoutingHook(moe) as hook:
            raise ValueError('simulated interrupted evaluation')
    assert not hook.handles
    with torch.no_grad():
        assert moe(torch.ones(1, 8, 4, 4)).shape == (1, 8, 4, 4)


def test_hook_has_no_gradients_or_retained_gpu_graph():
    torch, moe = make_moe()
    with RoutingHook(moe) as hook:
        with torch.inference_mode():
            output = moe(torch.randn(1, 8, 4, 4))
            arrays = hook.pop()
    assert output.grad_fn is None and not output.requires_grad
    assert all(isinstance(a, np.ndarray) for a in arrays)
    assert hook.pending is None
    assert all(p.grad is None for p in moe.parameters())


def test_p2_projection_and_scale_are_unchanged():
    torch, moe = make_moe()
    down, up = torch.nn.Conv2d(16, 8, 1), torch.nn.Conv2d(8, 16, 1)
    scale = torch.nn.Parameter(torch.tensor(.73))
    x = torch.randn(1, 16, 8, 8)
    with torch.no_grad():
        u = down(x)
        with RoutingHook(moe, 'uniform', capture=False):
            result = x + scale * up(moe(u) - u)
        manual_moe = u + moe.gamma_shared * moe.shared(u) + moe.gamma_routed * moe.out_proj(
            torch.stack([e(u) for e in moe.experts], 1).mean(1))
        assert torch.allclose(result, x + scale * up(manual_moe - u), atol=1e-6)
