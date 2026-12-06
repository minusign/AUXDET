"""Server-side tests for the opt-in QualityAwareStandardRoIHead."""
import copy
import io
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
from mmengine.config import Config  # noqa: E402
from mmdet.registry import MODELS  # noqa: E402
from mmdet.utils import register_all_modules  # noqa: E402

import mmdet.models.roi_heads.quality_aware_standard_roi_head  # noqa: E402,F401
from mmdet.models.roi_heads.quality_aware_standard_roi_head import (  # noqa: E402
    QualityAwareStandardRoIHead)
from mmdet.models.roi_heads.standard_roi_head import StandardRoIHead  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class FakeSamplingResult:

    def __init__(self, pos_priors, neg_priors, gt_bboxes, labels):
        self.pos_priors = pos_priors
        self.neg_priors = neg_priors
        self.pos_gt_bboxes = gt_bboxes
        self.pos_gt_labels = labels

    @property
    def priors(self):
        return torch.cat([self.pos_priors, self.neg_priors], dim=0)


def build_quality_head():
    register_all_modules(init_default_scope=True)
    cfg = Config.fromfile(str(ROOT /
        'configs/auxdet/auxdet_r50_fpn_1x_voc_quality.py'))
    head_cfg = cfg.model.roi_head.copy()
    # TwoStageDetector normally injects these; a head-only test must do so too.
    head_cfg.update(train_cfg=cfg.model.train_cfg.rcnn,
                    test_cfg=cfg.model.test_cfg.rcnn)
    head = MODELS.build(head_cfg)
    head.init_weights()
    return head


def test_original_standard_roi_head_still_builds():
    register_all_modules(init_default_scope=True)
    cfg = Config.fromfile(str(ROOT / 'configs/auxdet/auxdet_r50_fpn_1x_voc.py'))
    head = MODELS.build(cfg.model.roi_head)
    assert head.__class__.__name__ == 'StandardRoIHead'


def test_quality_head_shape_and_initial_prior():
    head = build_quality_head()
    logits = head.quality_head(torch.randn(5, 256, 7, 7))
    assert logits.shape == (5, 1)
    assert torch.allclose(logits, torch.full_like(logits, math.log(19)))
    assert sum(p.numel() for p in head.quality_head.parameters()) == 16513
    assert torch.sigmoid(logits[0, 0]).item() == pytest.approx(.95, abs=1e-5)


def test_quality_targets_order_and_ranges():
    head = build_quality_head()
    result = FakeSamplingResult(
        torch.tensor([[0., 0., 10., 10.]]),
        torch.tensor([[20., 20., 30., 30.], [40., 40., 50., 50.]]),
        torch.tensor([[0., 0., 10., 10.]]), torch.tensor([0]))
    targets, positive, negative = head._quality_targets(
        torch.zeros(3, 4), [result])
    assert positive.tolist() == [True, False, False]
    assert negative.tolist() == [False, True, True]
    assert targets[0].item() == pytest.approx(1.0)
    assert torch.all(targets[1:] == 0)
    assert torch.all((targets >= 0) & (targets <= 1))
    second = FakeSamplingResult(
        torch.tensor([[2., 2., 4., 4.], [5., 5., 8., 8.]]),
        torch.empty(0, 4),
        torch.tensor([[2., 2., 4., 4.], [5., 5., 8., 8.]]),
        torch.tensor([0, 0]))
    targets2, pos2, neg2 = head._quality_targets(
        torch.zeros(5, 4), [result, second])
    assert len(targets2) == 5
    assert pos2.tolist() == [True, False, False, True, True]
    assert neg2.tolist() == [False, True, True, False, False]


def test_quality_loss_handles_no_positive_and_has_gradient():
    head = build_quality_head()
    result = FakeSamplingResult(
        torch.empty(0, 4), torch.tensor([[0., 0., 1., 1.]]),
        torch.empty(0, 4), torch.empty(0, dtype=torch.long))
    logits = torch.zeros(1, 1, requires_grad=True)
    loss = head._quality_loss(logits, torch.zeros(1, 4),
                              torch.zeros(1, 5), [result])
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_quality_iou_and_logits_are_finite_for_degenerate_inputs():
    head = build_quality_head()
    boxes = torch.tensor([[float('nan'), 0., 0., 0.]])
    target = torch.tensor([[0., 0., 1., 1.]])
    iou = head._aligned_iou(boxes, target)
    assert torch.isfinite(iou).all() and torch.all((iou >= 0) & (iou <= 1))
    fused = head._fuse_cls_scores(
        torch.tensor([[float('nan'), 0.]]), torch.tensor([[float('inf')]]), .5)
    assert torch.isfinite(fused).all()


def test_score_fusion_is_before_bbox_head_nms_contract():
    cls_logits = torch.tensor([[2., 0.], [0., 2.]])
    quality_logits = torch.tensor([[0.], [2.]])
    fused = QualityAwareStandardRoIHead._fuse_cls_scores(
        cls_logits, quality_logits, alpha=.5)
    probs = fused.softmax(dim=-1)[:, 0]
    expected = cls_logits.softmax(dim=-1)[:, 0] * quality_logits.sigmoid().squeeze(1).pow(.5)
    assert torch.allclose(probs, expected, atol=1e-6)


def test_predict_bbox_passes_fused_scores_to_original_bbox_head_nms_entry():
    captured = {}

    class FakeBBoxHead:

        def predict_by_feat(self, **kwargs):
            captured['scores'] = kwargs['cls_scores'][0]
            captured['bbox_preds'] = kwargs['bbox_preds'][0]
            return ['original_bbox_head_result']

    head = QualityAwareStandardRoIHead.__new__(
        QualityAwareStandardRoIHead)
    torch.nn.Module.__init__(head)
    head.quality_head = object()
    head.quality_score_fusion_enabled = True
    head.quality_alpha = .5
    head.bbox_head = FakeBBoxHead()
    head._bbox_forward = lambda x, rois: dict(
        cls_score=torch.tensor([[2., 0.], [0., 2.]]),
        bbox_pred=torch.zeros(2, 4),
        quality_logits=torch.tensor([[0.], [2.]]),
        bbox_feats=None)
    proposals = [SimpleNamespace(
        bboxes=torch.tensor([[0., 0., 10., 10.], [20., 20., 30., 30.]]))]
    output = head.predict_bbox(None, [{}], proposals, {}, rescale=False)
    assert output == ['original_bbox_head_result']
    fused_probs = captured['scores'].softmax(dim=-1)[:, 0]
    expected = torch.tensor([[2., 0.], [0., 2.]]).softmax(dim=-1)[:, 0]
    expected *= torch.tensor([.5, torch.sigmoid(torch.tensor(2.)).item()]).pow(.5)
    assert torch.allclose(fused_probs, expected, atol=1e-6)


def test_disabled_quality_has_no_quality_state_keys_and_config_builds():
    register_all_modules(init_default_scope=True)
    cfg = Config.fromfile(str(ROOT / 'configs/auxdet/auxdet_r50_fpn_1x_voc.py'))
    cfg.model.roi_head.type = 'QualityAwareStandardRoIHead'
    cfg.model.roi_head.quality_enabled = False
    cfg.model.roi_head.quality_score_fusion_enabled = False
    head = MODELS.build(cfg.model.roi_head)
    assert head.quality_head is None
    assert not any('quality_head' in key for key in head.state_dict())


@pytest.mark.parametrize('num_images', [2, 4])
def test_targets_multiple_images_use_their_own_deltas(num_images):
    head = build_quality_head()
    samples, predictions, expected = [], [], []
    for i in range(num_images):
        box = torch.tensor([[20. * i, 0., 20. * i + 10., 10.]])
        target = box + torch.tensor([[2. * i, 0., 2. * i, 0.]])
        neg = box.repeat(i, 1)
        samples.append(FakeSamplingResult(box, neg, target, torch.tensor([0])))
        # Encode the matching GT: each image needs a different positive delta.
        predictions.append(torch.cat([
            head.bbox_head.bbox_coder.encode(box, target),
            torch.zeros(i, 4)]))
        expected.extend([1.] + [0.] * i)
    delta = torch.cat(predictions).requires_grad_()
    targets, _, _ = head._quality_targets(delta, samples)
    assert torch.allclose(targets, torch.tensor(expected), atol=1e-5)
    assert targets.grad_fn is None and not targets.requires_grad


@pytest.mark.parametrize('num_pos,num_neg', [(0, 0), (0, 3), (2, 0)])
def test_empty_and_single_group_loss(num_pos, num_neg):
    head = build_quality_head()
    pos = torch.tensor([[0., 0., 10., 10.]]).repeat(num_pos, 1)
    neg = torch.tensor([[20., 20., 30., 30.]]).repeat(num_neg, 1)
    sample = FakeSamplingResult(pos, neg, pos.clone(),
                                torch.zeros(num_pos, dtype=torch.long))
    logits = torch.zeros(num_pos + num_neg, 1, requires_grad=True)
    loss = head._quality_loss(logits, torch.zeros(num_pos + num_neg, 4),
                              torch.empty(num_pos + num_neg, 5), [sample])
    expected = .05 * math.log(2) if num_pos + num_neg else 0.
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    empty, _, _ = head._quality_targets(torch.empty(0, 4), [])
    assert empty.numel() == 0


def test_known_iou_scale_and_invalid_boxes():
    iou = QualityAwareStandardRoIHead._aligned_iou
    a = torch.tensor([[0., 0., 9., 9.]])
    b = torch.tensor([[5., 0., 14., 9.]])
    assert iou(a, b).item() == pytest.approx(1 / 3)
    assert iou(a * 2, b * 2).item() == pytest.approx(9 / 29)
    assert iou(a, b, False).item() == pytest.approx(2 / 7)
    assert iou(a * 2, b * 2, False).item() == pytest.approx(2 / 7)
    invalid = torch.tensor([[float('nan'), 0., 9., 9.],
                            [0., 0., float('inf'), 9.],
                            [0., 0., 0., 9.], [9., 0., 0., 9.]])
    assert torch.equal(iou(invalid, a.expand(4, -1)), torch.zeros(4))
    large = torch.tensor([[0., 0., 1024., 1024.]], dtype=torch.float16)
    assert iou(large, large).item() == 1.
    assert iou(large, large).dtype == torch.float32


def test_fp32_decode_and_invalid_deltas(monkeypatch):
    head = build_quality_head()
    coder = head.bbox_head.bbox_coder
    decode = coder.decode
    seen = []

    def checked(priors, deltas, **kwargs):
        seen.append((priors.dtype, deltas.dtype, torch.is_grad_enabled()))
        return decode(priors, deltas, **kwargs)

    monkeypatch.setattr(coder, 'decode', checked)
    boxes = torch.tensor([[0., 0., 1024., 1024.]]).half().repeat(3, 1)
    sample = FakeSamplingResult(boxes, boxes[:0], boxes.clone(),
                                torch.zeros(3, dtype=torch.long))
    delta = torch.zeros(3, 4, dtype=torch.float16, requires_grad=True)
    with torch.no_grad():
        delta[1, 2] = float('inf')
        delta[2, 0] = float('nan')
    targets, _, _ = head._quality_targets(delta, [sample])
    assert targets.tolist() == [1., 0., 0.]
    assert seen == [(torch.float32, torch.float32, False)]
    assert targets.grad_fn is None


def test_unclipped_target_is_explicit_and_coder_clips_at_inference():
    head = build_quality_head()
    box = torch.tensor([[0., 0., 10., 10.]])
    outside = torch.tensor([[-5., 0., 10., 10.]])
    delta = head.bbox_head.bbox_coder.encode(box, outside)
    sample = FakeSamplingResult(box, box[:0], box, torch.tensor([0]))
    target, _, _ = head._quality_targets(delta, [sample])
    assert target.item() == pytest.approx(11 / 16)
    clipped = head.bbox_head.bbox_coder.decode(box, delta, max_shape=(10, 10))
    assert torch.allclose(clipped, box, atol=1e-5)


def test_quality_gradient_two_updates_and_no_target_gradient():
    head = build_quality_head()
    optimizer = torch.optim.SGD(head.quality_head.parameters(), lr=.1)
    features = torch.ones(2, 256, 7, 7, requires_grad=True)
    box = torch.tensor([[0., 0., 10., 10.]])
    sample = FakeSamplingResult(box, box + 20, box, torch.tensor([0]))
    delta = torch.zeros(2, 4, requires_grad=True)
    for step in range(2):
        optimizer.zero_grad()
        features.grad = None
        loss = head._quality_loss(head.quality_head(features), delta,
                                  torch.empty(2, 5), [sample])
        loss.backward()
        assert delta.grad is None
        assert head.quality_head[-1].weight.grad.abs().sum() > 0
        assert features.grad is not None and torch.isfinite(features.grad).all()
        if step == 0:
            assert features.grad.abs().sum() == 0
        else:
            assert features.grad.abs().sum() > 0
            assert head.quality_head[2].weight.grad.abs().sum() > 0
        optimizer.step()


def test_group_balancing_and_empty_bbox_forward():
    head = build_quality_head()
    box = torch.tensor([[0., 0., 10., 10.]])
    sample = FakeSamplingResult(box, box.repeat(3, 1), box, torch.tensor([0]))
    logits = torch.tensor([[1.], [-2.], [-2.], [-2.]], requires_grad=True)
    loss = head._quality_loss(logits, torch.zeros(4, 4), torch.zeros(4, 5), [sample])
    expected = .05 * (torch.nn.functional.softplus(torch.tensor(-1.)) +
                       torch.nn.functional.softplus(torch.tensor(-2.))) / 2
    assert torch.allclose(loss, expected)
    empty = FakeSamplingResult(box[:0], box[:0], box[:0], torch.empty(0).long())
    features = (torch.randn(1, 256, 16, 16), torch.randn(1, 256, 8, 8))
    result = head.bbox_loss(features, [empty])
    assert result['quality_logits'].shape == (0, 1)
    assert result['loss_bbox']['loss_roi_quality'].item() == 0
    assert torch.isfinite(result['loss_bbox']['loss_bbox'])


def test_checkpoint_roundtrip_and_repeated_init():
    head = build_quality_head()
    with torch.no_grad():
        head.quality_head[-1].bias.fill_(.123)
        head.quality_head[-1].weight.fill_(.25)
    state = copy.deepcopy(head.state_dict())
    head.init_weights()
    for key, value in state.items():
        assert torch.equal(head.state_dict()[key], value)
    buffer = io.BytesIO()
    torch.save(state, buffer)
    buffer.seek(0)
    restored = build_quality_head()
    restored.load_state_dict(torch.load(buffer, map_location='cpu'), strict=True)
    for key, value in state.items():
        assert torch.equal(restored.state_dict()[key], value)


def test_shared_weights_losses_and_disabled_predictions_match():
    head = build_quality_head()
    cfg = Config.fromfile(str(ROOT / 'configs/auxdet/auxdet_r50_fpn_1x_voc.py'))
    base_cfg = copy.deepcopy(cfg.model.roi_head)
    base_cfg.update(train_cfg=cfg.model.train_cfg.rcnn,
                    test_cfg=cfg.model.test_cfg.rcnn)
    parent = MODELS.build(base_cfg)
    parent.load_state_dict({k: v for k, v in head.state_dict().items()
                           if not k.startswith('quality_head.')}, strict=True)
    disabled_cfg = copy.deepcopy(base_cfg)
    disabled_cfg.update(type='QualityAwareStandardRoIHead', quality_enabled=False)
    disabled = MODELS.build(disabled_cfg)
    disabled.load_state_dict(parent.state_dict(), strict=True)
    features = (torch.randn(1, 256, 32, 32), torch.randn(1, 256, 16, 16))
    pos = torch.tensor([[8., 8., 20., 20.]])
    sample = FakeSamplingResult(pos, pos + 30, pos + 1, torch.tensor([0]))
    original = parent.bbox_loss(features, [sample])
    quality = head.bbox_loss(features, [sample])
    for key in ('cls_score', 'bbox_pred', 'bbox_feats'):
        assert torch.equal(original[key], quality[key])
    for key in ('loss_cls', 'loss_bbox'):
        assert torch.equal(original['loss_bbox'][key], quality['loss_bbox'][key])
    sum(v for k, v in quality['loss_bbox'].items() if 'loss' in k).backward()
    assert head.bbox_head.fc_cls.weight.grad.abs().sum() > 0
    assert head.bbox_head.fc_reg.weight.grad.abs().sum() > 0
    assert head.quality_head[-1].weight.grad.abs().sum() > 0
    proposals = [SimpleNamespace(bboxes=sample.priors)]
    metas = [dict(img_shape=(128, 128), scale_factor=(1., 1.))]
    head.quality_score_fusion_enabled = False
    with torch.no_grad():
        expected = parent.predict_bbox(features, metas, proposals, parent.test_cfg)
        for model in (head, disabled):
            actual = model.predict_bbox(features, metas, proposals, model.test_cfg)
            for key in ('bboxes', 'scores', 'labels'):
                assert torch.equal(getattr(actual[0], key), getattr(expected[0], key))


@pytest.mark.parametrize('counts', [(0, 0), (1, 3), (2, 0, 1, 4)])
def test_real_nms_receives_fused_scores_and_original_boxes(counts, monkeypatch):
    import mmdet.models.roi_heads.bbox_heads.bbox_head as bbox_module
    head = build_quality_head()
    total = sum(counts)
    cls = torch.tensor([[2., 0.]]).repeat(total, 1)
    quality = torch.linspace(-4., 4., total).view(-1, 1)
    deltas = torch.zeros(total, 4)
    calls = []

    def forward(x, rois):
        calls.append(len(rois))
        return dict(cls_score=cls, bbox_pred=deltas, quality_logits=quality)

    monkeypatch.setattr(head, '_bbox_forward', forward)
    original_nms = bbox_module.multiclass_nms
    seen = []

    def nms(boxes, scores, score_thr, nms_cfg, max_num, **kwargs):
        seen.append((boxes.clone(), scores.clone(), score_thr,
                     copy.deepcopy(nms_cfg), max_num))
        return original_nms(boxes, scores, score_thr, nms_cfg, max_num, **kwargs)

    monkeypatch.setattr(bbox_module, 'multiclass_nms', nms)
    proposals = [SimpleNamespace(bboxes=torch.tensor(
        [[-2., 0., 10., 10.]]).repeat(n, 1)) for n in counts]
    metas = [dict(img_shape=(32, 32), scale_factor=(1., 1.)) for _ in counts]
    result = head.predict_bbox(None, metas, proposals, head.test_cfg)
    assert len(result) == len(counts)
    assert calls == ([total] if total else [])
    offset = 0
    captured_index = 0
    for image_index, n in enumerate(counts):
        if n:
            boxes, scores, threshold, nms_cfg, max_num = seen[captured_index]
            expected = cls[offset:offset+n].softmax(-1)[:, 0]
            expected *= quality[offset:offset+n].sigmoid().flatten().sqrt()
            assert torch.allclose(scores[:, 0], expected, atol=1e-6)
            assert torch.equal(boxes, torch.tensor([[0., 0., 10., 10.]]).repeat(n, 1))
            assert threshold == .001 and nms_cfg.iou_threshold == .5 and max_num == 100
            # Identical boxes must suppress to the highest fused score.
            assert len(result[image_index]) == 1
            assert torch.allclose(result[image_index].scores[0], expected.max())
            captured_index += 1
        else:
            assert len(result[image_index]) == 0
        offset += n
    assert torch.equal(deltas, torch.zeros_like(deltas))


def test_fusion_can_reverse_ranking_and_extreme_logits_stay_finite():
    fuse = QualityAwareStandardRoIHead._fuse_cls_scores
    cls = torch.tensor([[3., 0.], [2., 0.]])
    fused = fuse(cls, torch.tensor([[-4.], [4.]]), .5).softmax(-1)
    assert cls.softmax(-1)[0, 0] > cls.softmax(-1)[1, 0]
    assert fused[0, 0] < fused[1, 0]
    assert torch.isfinite(fuse(torch.tensor([[1e4, -1e4], [-1e4, 1e4]]),
                              torch.tensor([[-1e4], [1e4]]), .5)).all()


@pytest.mark.parametrize('suffix', ['', '_rahmoe_p2', '_quality', '_rahmoe_p2_quality'])
def test_complete_detector_build_and_configuration(suffix):
    # Full detector construction exercises custom imports and train/test cfg
    # injection. Real data, initialization and CUDA are covered by smoke tool.
    cfg = Config.fromfile(str(ROOT / 'configs/auxdet' /
                              f'auxdet_r50_fpn_1x_voc{suffix}.py'))
    register_all_modules(init_default_scope=True)
    model = MODELS.build(copy.deepcopy(cfg.model))
    assert model.__class__.__name__ == 'FasterRCNN'
    assert model.rpn_head.__class__.__name__ == 'CascadeRPNHead'
    assert model.roi_head.train_cfg == cfg.model.train_cfg.rcnn
    assert model.roi_head.test_cfg == cfg.model.test_cfg.rcnn
    if 'quality' in suffix:
        assert model.roi_head.__class__.__name__ == 'QualityAwareStandardRoIHead'
        assert cfg.default_hooks.checkpoint.save_best == 'pascal_voc/mAP'
        assert cfg.randomness.seed == 42
        assert cfg.train_cfg.max_epochs == 12
        assert cfg.param_scheduler[1].milestones == [8, 11]
        assert cfg.load_from is None and cfg.resume is False
    if 'rahmoe' in suffix:
        assert model.neck.rahmoe_position == 'p2_bottleneck'
        assert not model.neck.rahmoe_eval_bypass
        assert not model.neck.heatmap_enabled
