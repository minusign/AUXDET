"""Synthetic quality-analysis checks; no images/checkpoints/downloads needed."""
import ast
from pathlib import Path

import pytest

np = pytest.importorskip('numpy')

from tools.analysis_tools.analyze_auxdet_quality import (  # noqa: E402
    CandidateCapture, average_ranks, candidate_observations, empty_candidates,
    final_errors, fusion_mode, matched_recall_rows, original_annotation,
    pearson, quality_tables, select_cases, split_roi_indices, totals)


def annotation(boxes=(), ignored=()):
    return dict(bboxes=np.asarray(boxes, np.float32).reshape(-1, 4),
                bboxes_ignore=np.asarray(ignored, np.float32).reshape(-1, 4),
                labels=np.zeros(len(boxes), np.int64),
                labels_ignore=np.zeros(len(ignored), np.int64))


def test_unequal_image_proposals_and_empty_image_keep_row_order():
    indexes = split_roi_indices([0, 0, 2, 2, 2], 4)
    assert [x.tolist() for x in indexes] == [[0, 1], [], [2, 3, 4], []]
    assert [x.tolist() for x in split_roi_indices([], 2)] == [[], []]
    for invalid in ([0, 2, 1], [-1, 0], [0, 3], [0, .5], [np.nan]):
        with pytest.raises(ValueError):
            split_roi_indices(invalid, 3)


def test_candidates_keep_ignored_empty_gt_and_invalid_boxes_separate():
    cand = empty_candidates()
    cand.update(boxes=np.array([[0, 0, 9, 9], [20, 20, 29, 29],
                               [50, 50, 59, 59], [2, 2, 1, 1],
                               [np.nan, 0, 1, 1]], np.float32))
    cand.update({key: np.ones(5) * .5 for key in ('p', 'q', 's')})
    valid, best, ignored, dominant = candidate_observations(
        cand, annotation([[0, 0, 9, 9]], [[20, 20, 29, 29]]))
    assert valid.tolist() == [True, True, True, False, False]
    np.testing.assert_allclose(best, [1, 0, 0])
    np.testing.assert_allclose(ignored, [0, 1, 0])
    assert dominant.tolist() == [False, True, False]
    _, best, _, _ = candidate_observations(cand, annotation())
    np.testing.assert_array_equal(best, [0, 0, 0])
    # Normal-first ties match the evaluator's concatenation order.
    _, _, _, dominant = candidate_observations(
        cand, annotation([[0, 0, 9, 9]], [[0, 0, 9, 9]]))
    assert not dominant[0]


def test_correlations_ties_constants_small_and_conditional_groups():
    np.testing.assert_allclose(average_ranks([3, 1, 1, 2]), [3, .5, .5, 2])
    assert pearson([1, 2, 3], [3, 2, 1]) == pytest.approx(-1)
    assert pearson([1, 1], [2, 3]) is None
    assert pearson([1], [2]) is None
    assert pearson([], []) is None
    values = np.array([[.2, .3, .1, 0, 0], [.6, .8, .5, .6, 0],
                       [.8, .9, .7, .9, 0], [.9, .8, .6, 0, 1]], np.float32)
    correlation, by_iou, by_score = quality_tables(values)
    counts = {r['group']: r['count'] for r in correlation if r['p_stratum'] == 'all_p'}
    assert counts == dict(all_valid_including_ignored=4,
                          all_valid_excluding_ignored=3,
                          iou_gt_0_excluding_ignored=2,
                          iou_ge_05_excluding_ignored=2)
    assert sum(r['count'] for r in by_iou if r['score'] == 'q') == 3
    assert by_score
    empty, _, _ = quality_tables(np.empty((0, 5)))
    assert all(r['pearson'] is None and r['spearman'] is None for r in empty)


def test_fusion_toggle_preserves_parameters_and_restores_on_failure():
    class ROI:
        quality_score_fusion_enabled = True
        quality_head = object()

    roi = ROI()
    original = roi.quality_head
    with pytest.raises(RuntimeError):
        with fusion_mode(roi, False):
            assert roi.quality_head is original
            assert not roi.quality_score_fusion_enabled
            raise RuntimeError('simulated inference failure')
    assert roi.quality_score_fusion_enabled and roi.quality_head is original


def test_official_matcher_tp_duplicates_ignored_localization_and_background():
    pytest.importorskip('torch')
    ann = annotation([[0, 0, 9, 9]], [[20, 20, 29, 29]])
    dets = np.array([[0, 0, 9, 9, .95], [0, 0, 9, 9, .9],
                     [20, 20, 29, 29, .85], [0, 0, 3, 9, .8],
                     [50, 50, 59, 59, .7]], np.float32)
    result = final_errors(ann, dets, .5)
    assert (result['tp'], result['fp'], result['fn']) == (1, 3, 0)
    assert result['ignored_pred'] == 1
    assert (result['background_fp'], result['localization_fp'], result['duplicate_fp']) == (1, 1, 1)
    assert result['matched'] == {0}
    none = final_errors(ann, dets[:0])
    assert (none['tp'], none['fp'], none['fn']) == (0, 0, 1)
    no_gt = final_errors(annotation(), dets)
    assert (no_gt['tp'], no_gt['fp'], no_gt['fn']) == (0, 5, 0)
    assert totals([result, none])['fn'] == 1


def test_no_reassignment_to_second_best_gt_matches_official_rule():
    pytest.importorskip('torch')
    # The second prediction overlaps two GTs, but its best GT is already
    # covered. It remains a duplicate even though another GT exceeds .5 IoU.
    ann = annotation([[0, 0, 9, 9], [2, 0, 11, 9]])
    dets = np.array([[0, 0, 9, 9, .9], [0, 0, 10, 9, .8]], np.float32)
    result = final_errors(ann, dets)
    assert (result['tp'], result['duplicate_fp'], result['fn']) == (1, 1, 1)


def test_matched_recall_reports_attained_gap_without_extrapolation():
    curves = dict(D0=dict(recall=np.array([.2, .4, .4, .6]),
                          precision=np.array([1., 1., .8, .75])),
                  D1=dict(recall=np.array([.19, .39, .59]),
                          precision=np.array([1., .9, .8])))
    rows = matched_recall_rows(curves)
    assert rows[-1]['target_recall'] == .59
    assert rows[-1]['D0_recall'] == .4
    assert rows[-1]['D1_recall'] == .59
    assert rows[-1]['recall_gap'] == pytest.approx(.19)
    assert not rows[-1]['close_recall']
    assert rows[-1]['precision_delta_D0_minus_D1'] is None
    assert rows[0]['D0_precision'] is None


def test_case_selection_includes_improvement_regression_equal_and_mixed():
    records = []
    for i, ((tp0, fp0), (tp1, fp1)) in enumerate([
            ((2, 0), (1, 1)), ((1, 1), (2, 0)),
            ((1, 1), (1, 1)), ((2, 2), (1, 1))]):
        records.append(dict(image_id=str(i), errors={
            'D0': {.5: dict(tp=tp0, fp=fp0)}, 'D1': {.5: dict(tp=tp1, fp=fp1)}}))
    selected, available = select_cases(records, 4, 42)
    assert available == dict(improved=1, degraded=1, unchanged=1, mixed=1)
    assert [g for g, _ in selected] == list(available)
    reverse, _ = select_cases(list(reversed(records)), 4, 42)
    assert [r['image_id'] for _, r in selected] == [r['image_id'] for _, r in reverse]


def make_real_roi():
    torch = pytest.importorskip('torch')
    from mmdet.models.roi_heads.quality_aware_standard_roi_head import QualityAwareStandardRoIHead
    from mmdet.models.roi_heads.bbox_heads.bbox_head import BBoxHead
    from mmdet.utils import register_all_modules
    register_all_modules(init_default_scope=True)

    class Extractor(torch.nn.Module):
        num_inputs = 1

        def forward(self, x, rois):
            return rois[:, 1:3, None, None] / 10.

    # Use real _bbox_forward, predict_bbox, fusion, coder and NMS methods;
    # only deterministic feature extraction replaces expensive RoIAlign.
    roi = QualityAwareStandardRoIHead.__new__(QualityAwareStandardRoIHead)
    torch.nn.Module.__init__(roi)
    roi.quality_enabled = True
    roi.quality_score_fusion_enabled = True
    roi.quality_alpha = .5
    roi.bbox_roi_extractor = Extractor()
    roi.bbox_head = BBoxHead(in_channels=2, roi_feat_size=1, num_classes=1, with_avg_pool=True,
                            reg_class_agnostic=True)
    roi.quality_head = torch.nn.Sequential(torch.nn.Flatten(1), torch.nn.Linear(2, 1))
    with torch.no_grad():
        roi.bbox_head.fc_cls.weight.copy_(torch.tensor([[.1, .2], [-.1, -.2]]))
        roi.bbox_head.fc_cls.bias.zero_()
        roi.bbox_head.fc_reg.weight.zero_()
        roi.bbox_head.fc_reg.bias.zero_()
        roi.quality_head[-1].weight.fill_(.5)
        roi.quality_head[-1].bias.zero_()
    return torch, roi.eval()


def test_real_roi_capture_alignment_decode_clip_inverse_scale_and_nms_identity():
    torch, roi = make_real_roi()
    from mmengine.config import ConfigDict
    from mmengine.structures import InstanceData
    proposals = [torch.tensor([[4., 8., 20., 24.], [10., 12., 60., 70.]]),
                 torch.empty((0, 4)), torch.tensor([[1., 2., 9., 8.]])]
    results = [InstanceData(bboxes=b) for b in proposals]
    metas = [dict(img_shape=(40, 40), scale_factor=(2., 4.)),
             dict(img_shape=(20, 20), scale_factor=(1., 1.)),
             dict(img_shape=(10, 10), scale_factor=(.5, 2.))]
    cfg = ConfigDict(score_thr=.001, nms=dict(type='nms', iou_threshold=.5), max_per_img=100)
    with torch.inference_mode():
        reference = roi.predict_bbox((torch.zeros(1),), metas, results, cfg, rescale=True)
        with CandidateCapture(roi) as capture:
            actual = roi.predict_bbox((torch.zeros(1),), metas, results, cfg, rescale=True)
            candidates = capture.pop(metas)
            assert not capture.pending
        assert not capture.handles
        for left, right in zip(reference, actual):
            assert torch.equal(left.bboxes, right.bboxes)
            assert torch.equal(left.scores, right.scores)
    assert [len(r['p']) for r in candidates] == [2, 0, 1]
    np.testing.assert_allclose(candidates[0]['proposals'], [[2, 2, 10, 6], [5, 3, 30, 17.5]])
    # Native clipping at resized image boundary happens BEFORE inverse scale.
    np.testing.assert_allclose(candidates[0]['boxes'], [[2, 2, 10, 6], [5, 3, 20, 10]])
    np.testing.assert_allclose(candidates[2]['boxes'], [[2, 1, 18, 4]])
    for candidate, proposal in zip(candidates, proposals):
        features = proposal[:, :2] / 10.
        with torch.no_grad():
            expected_p = roi.bbox_head.fc_cls(features).softmax(-1)[:, 0].numpy()
            expected_q = roi.quality_head[-1](features).sigmoid()[:, 0].numpy()
        np.testing.assert_allclose(candidate['p'], expected_p, rtol=1e-6)
        np.testing.assert_allclose(candidate['q'], expected_q, rtol=1e-6)
        np.testing.assert_allclose(candidate['s'], expected_p * np.sqrt(expected_q), rtol=1e-6)
    assert all(p.grad is None for p in roi.parameters())
    assert all(count == 1 for count in capture.calls.values())


def test_capture_empty_proposals_and_removal_on_exception():
    torch, roi = make_real_roi()
    with torch.inference_mode():
        with CandidateCapture(roi) as capture:
            assert len(capture.pop([{}, {}])) == 2
    with pytest.raises(RuntimeError):
        with CandidateCapture(roi) as capture:
            raise RuntimeError('inference failed')
    assert not capture.handles and not capture.pending
    roi.train()
    with pytest.raises(ValueError):
        with CandidateCapture(roi):
            pass


def test_original_gt_scaled_once_and_source_preserved():
    torch = pytest.importorskip('torch')
    from mmengine.structures import InstanceData
    from mmdet.structures import DetDataSample
    sample = DetDataSample(metainfo=dict(scale_factor=(2., 4.)))
    boxes = torch.tensor([[4., 8., 20., 24.]])
    sample.gt_instances = InstanceData(bboxes=boxes, labels=torch.tensor([0]))
    sample.ignored_instances = InstanceData(bboxes=torch.empty((0, 4)), labels=torch.empty(0, dtype=torch.long))
    original = original_annotation(sample, False)
    rescaled = original_annotation(sample, True)
    np.testing.assert_allclose(original['bboxes'], boxes.numpy())
    np.testing.assert_allclose(rescaled['bboxes'], [[2, 2, 10, 6]])
    assert torch.equal(sample.gt_instances.bboxes, boxes)


def test_source_prediction_calls_use_supported_real_forward_signature():
    path = Path(__file__).resolve().parents[2] / 'tools/analysis_tools/analyze_auxdet_quality.py'
    tree = ast.parse(path.read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == 'model']
    assert len(calls) == 2  # exactly once per D0/D1, not repeated for capture
    for call in calls:
        assert {k.arg for k in call.keywords} == {'inputs', 'data_samples', 'mode'}
        assert next(k.value.value for k in call.keywords if k.arg == 'mode') == 'predict'
    preprocess = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute) and n.func.attr == 'data_preprocessor']
    assert len(preprocess) == 1
    pytest.importorskip('torch')
    import inspect
    from mmdet.models.detectors.base import BaseDetector
    from mmdet.models.detectors.two_stage import TwoStageDetector
    inspect.signature(BaseDetector.forward).bind(None, inputs=None, data_samples=[], mode='predict')
    assert inspect.signature(TwoStageDetector.predict).parameters['rescale'].default is True
