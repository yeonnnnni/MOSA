"""지표의 경계 조건과 샘플 단위 집계를 검증한다. 학습·GPU는 사용하지 않는다."""
import json

import numpy as np
import pytest

try:
    from .scene_metrics import sample_metrics, summarize_records, paired_comparisons, json_safe
except ImportError:
    from scene_metrics import sample_metrics, summarize_records, paired_comparisons, json_safe


def test_perfect_ranking_and_object_vs_point_rate():
    result = sample_metrics(
        pred=[0.9, 0.1, 0.8, 0.1, 0.2, 0.1],
        gt=[1, 0, 0, 0, 0, 0],
        object_ids=[0, 0, 1, 1, 1, 2],
        target_mask=[1, 1, 0, 0, 0, 0],
    )
    assert result["target_auc"] == 1
    assert result["scene_auc"] == 1
    assert result["non_target_point_positive_rate"] == 0.25
    assert result["non_target_object_any_positive_rate"] == 0.5
    assert result["n_non_target_objects"] == 2


def test_ties_and_threshold_boundary():
    result = sample_metrics([0.5] * 4, [1, 0, 0, 0], [0, 0, 1, 1], [1, 1, 0, 0])
    assert result["target_auc"] == 0.5
    assert result["scene_auc"] == 0.5
    assert result["non_target_point_positive_rate"] == 0
    assert result["scene_aiou"] == pytest.approx(0.125)


def test_empty_gt_and_all_positive_are_not_fake_auc_successes():
    empty = sample_metrics([0.2, 0.1], [0, 0], [0, 0], [0, 0])
    assert np.isnan(empty["scene_auc"])
    assert np.isnan(empty["scene_aiou"])
    assert empty["scene_auc_n_valid"] == 0
    assert empty["gt_empty"] == 1
    all_positive = sample_metrics([0.9, 0.9], [1, 1], [0, 0], [1, 1])
    assert np.isnan(all_positive["scene_auc"])
    assert all_positive["scene_aiou"] == pytest.approx(0.9)
    assert all_positive["non_target_object_any_positive_rate_n_valid"] == 0
    assert all_positive["gt_all_positive"] == 1


def test_target_mask_must_cover_whole_objects_and_unknown_gt_is_not_negative():
    with pytest.raises(ValueError, match="whole objects"):
        sample_metrics([0.5, 0.2], [1, 0], [0, 0], [1, 0])
    with pytest.raises(ValueError, match="zero ground truth"):
        sample_metrics([0.5, 0.2], [1, 0.1], [0, 1], [1, 0])
    with pytest.raises(ValueError, match="not logits"):
        sample_metrics([2, 0.2], [1, 0], [0, 0], [1, 1])


def test_summary_means_samples_equally_and_counts_undefined():
    records = [
        dict(method="B0", n_objects=2, layout="apart", sample_id="a", target_auc=1.0, n_points=100,
             scene_auc=0.8, isolated_target_auc=0.9),
        dict(method="B0", n_objects=2, layout="apart", sample_id="b", target_auc=0.0, n_points=1000,
             scene_auc=None, isolated_target_auc=0.8),
    ]
    summary = summarize_records(records)[0]
    assert summary["target_auc"] == 0.5
    assert summary["target_auc_n_valid"] == 2
    assert summary["scene_auc"] == 0.8
    assert summary["scene_auc_n_valid"] == 1
    assert summary["target_auc_drop"] == pytest.approx(0.35)
    assert summary["non_target_point_positive_rate"] is None


def test_pairing_uses_matching_ids_and_rejects_duplicates():
    records = [
        dict(method="B0", sample_id="a", n_objects=2, layout="apart", target_auc=0.2),
        dict(method="B0", sample_id="b", n_objects=2, layout="apart", target_auc=0.9),
        dict(method="M1", sample_id="a", n_objects=2, layout="apart", target_auc=0.5),
        dict(method="M1", sample_id="c", n_objects=2, layout="apart", target_auc=0.1),
    ]
    pair = paired_comparisons(records)[0]
    assert pair["reference"] == "B0" and pair["method"] == "M1"
    assert pair["target_auc_delta"] == pytest.approx(0.3)
    assert pair["target_auc_n_pairs"] == 1
    assert pair["n_reference_only"] == pair["n_method_only"] == 1
    with pytest.raises(ValueError, match="duplicate"):
        paired_comparisons(records + [records[0]])


def test_json_output_never_requires_nonstandard_nan():
    value = json_safe({"number": np.int64(2), "invalid": float("nan"), "array": np.array([0.5])})
    assert json.loads(json.dumps(value, allow_nan=False)) == {"number": 2, "invalid": None, "array": [0.5]}


def test_plot_outputs_use_fixed_range_and_save(tmp_path):
    try:
        from .plot_scene_results import save_qualitative, save_summary_plots
    except ImportError:
        from plot_scene_results import save_qualitative, save_summary_plots
    xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float)
    gt = np.array([1, 0, 0, 0])
    pred = np.array([0.8, 0.1, 0.2, 0.1])
    output = save_qualitative(xyz, gt, {"B0": pred}, tmp_path / "qualitative.png")
    assert (tmp_path / "qualitative.png").stat().st_size > 1000
    records = [dict(sample_metrics(pred, gt, [0, 0, 1, 1], [1, 1, 0, 0]),
                    method="B0", sample_id="a", layout="apart", isolated_target_auc=1)]
    summary = save_summary_plots(records, tmp_path)
    assert summary["summary"][0]["target_auc_n_valid"] == 1
    for filename in ("scene_metrics.png", "scene_metrics.pdf", "scene_metrics_summary.json"):
        assert (tmp_path / filename).is_file()
