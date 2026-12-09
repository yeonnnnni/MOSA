"""저장된 Espresso validation 예측만 CPU에서 paired 비교한다.

실행: python -B -m experiments.summarize_espresso_paired
수학 검증: python -B -m experiments.summarize_espresso_paired --self-test
새 모델 추론이나 test 파일 접근 없이, 완료된 validation 파일을 매번 다시 찾는다.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import tempfile
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
METRICS = ("aIoU", "AUC", "SIM", "MAE")
GROUPS = ("overall", "heldout", "observed")
FACTORS = (100.0, 100.0, 100.0, 1.0)
TIE_TOLERANCE = 1e-10  # NPZ 원래 단위의 수치적 동률 허용치


class IncompleteFile(RuntimeError):
    """평가 파일이 아직 없거나 다른 프로세스에서 작성 중이다."""


@dataclass
class ValidationReference:
    data_root: Path
    shape_ids: np.ndarray
    heldout: np.ndarray
    truth: np.ndarray
    identity: dict


@dataclass
class Run:
    directory: Path
    setting: str
    metrics: np.ndarray
    heldout: np.ndarray
    metadata: dict


def json_read(path):
    return json.loads(Path(path).read_text())


def file_signature(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ino


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def unseen_combinations():
    # torch를 import하지 않고, 이미 감사한 LASO loader의 literal만 읽는다.
    source = ROOT / "espresso/espresso/data.py"
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "LASO_UNSEEN_REMOVED" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError("LASO_UNSEEN_REMOVED 상수를 찾지 못함")


def load_reference(data_root):
    data_root = Path(data_root).resolve()
    path = data_root / "anno_val.pkl"
    raw = path.read_bytes()
    # 사용자가 제공한 로컬 LASO annotation이다. 외부 임의 pickle을 받지 않는다.
    annotations = pickle.loads(raw)
    shape_ids = np.asarray([str(row["shape_id"]) for row in annotations])
    if len(annotations) != 1215 or len(np.unique(shape_ids)) != 516:
        raise ValueError("공식 validation 크기 1215 pairs / 516 shapes와 다름")
    removed = unseen_combinations()
    heldout = np.asarray([
        row["class"].lower() in removed.get(row["affordance"], []) for row in annotations
    ], dtype=bool)
    if int(heldout.sum()) != 386:
        raise ValueError("공식 heldout validation 수 386과 다름")
    truth = np.stack([np.asarray(row["mask"], dtype=np.float32) for row in annotations])
    if truth.shape != (1215, 2048) or not np.isfinite(truth).all():
        raise ValueError("validation GT shape 또는 유한성 오류")
    keys = [
        [i, str(row["shape_id"]), row["class"], row["affordance"]]
        for i, row in enumerate(annotations)
    ]
    identity = dict(
        annotation_path=str(path), annotation_sha256=sha256(raw),
        ordered_pair_keys_sha256=sha256(json.dumps(keys, ensure_ascii=False).encode()),
        shape_order_sha256=sha256("\n".join(shape_ids).encode()),
        n_pairs=len(annotations), n_shapes=len(np.unique(shape_ids)),
        n_heldout=int(heldout.sum()), n_observed=int((~heldout).sum()),
    )
    return ValidationReference(data_root, shape_ids, heldout, truth, identity)


def recompute_order_metrics(predictions, truth):
    """행 순서 검증용 aIoU/SIM/MAE. 저장 예측만 사용하고 추론하지 않는다."""
    if predictions.shape != truth.shape:
        raise ValueError("저장 predictions와 공식 validation GT shape가 다름")
    out = np.empty((len(truth), 3), dtype=np.float64)
    for start in range(0, len(truth), 64):
        pred, gt = predictions[start:start + 64], truth[start:start + 64]
        target = gt >= 0.5
        ious = []
        for threshold in np.linspace(0, 1, 20):
            selected = pred >= threshold
            intersection = np.sum(selected & target, axis=1)
            union = np.sum(selected | target, axis=1)
            ious.append(intersection / np.maximum(union, 1))
        aiou = np.mean(ious, axis=0)
        aiou[target.sum(axis=1) == 0] = np.nan
        sim = np.minimum(
            pred / (pred.sum(axis=1, keepdims=True) + 1e-12),
            gt / (gt.sum(axis=1, keepdims=True) + 1e-12),
        ).sum(axis=1)
        mae = np.abs(pred - gt).mean(axis=1)
        out[start:start + len(pred)] = np.stack((aiou, sim, mae), axis=1)
    return out


def verify_row_order(predictions, metrics, reference):
    checked = recompute_order_metrics(predictions, reference.truth)
    stored = metrics[:, [0, 2, 3]]
    if not np.allclose(checked, stored, rtol=1e-5, atol=3e-7, equal_nan=True):
        raise ValueError("공식 GT 순서로 재계산한 행별 aIoU/SIM/MAE와 NPZ metrics가 다름")
    return float(np.nanmax(np.abs(checked - stored)))


def masks_for(heldout):
    return dict(overall=np.ones(len(heldout), dtype=bool), heldout=heldout, observed=~heldout)


def finite_mean(values):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if len(finite) else None


def read_run(directory, reference, expected_setting=None):
    directory = Path(directory).resolve()
    # 허용한 validation 파일명만 직접 연다. test 경로를 탐색하지 않는다.
    npz_path = directory / "evaluation_val_best.npz"
    summary_path = directory / "evaluation_val_best.json"
    protocol_path = directory / "protocol.json"
    for path in (npz_path, summary_path, protocol_path):
        if not path.is_file():
            raise IncompleteFile(f"아직 없음: {path.name}")
    before = {str(p): file_signature(p) for p in (npz_path, summary_path, protocol_path)}
    try:
        protocol_raw, summary_raw, npz_raw = (
            protocol_path.read_bytes(), summary_path.read_bytes(), npz_path.read_bytes()
        )
        protocol, summary = json.loads(protocol_raw), json.loads(summary_raw)
        with np.load(io.BytesIO(npz_raw), allow_pickle=False) as saved:
            metrics = np.asarray(saved["metrics"], dtype=np.float64)
            heldout = np.asarray(saved["heldout"])
            predictions = np.asarray(saved["predictions"])
            embedded_ids = np.asarray(saved["shape_ids"]) if "shape_ids" in saved.files else None
    except (json.JSONDecodeError, zipfile.BadZipFile, EOFError) as exc:
        raise IncompleteFile(f"작성 중이거나 불완전한 파일: {exc}") from exc
    if any(file_signature(Path(name)) != signature for name, signature in before.items()):
        raise IncompleteFile("읽는 동안 평가 파일이 변경됨; 다음 실행에서 재시도")
    config = protocol["config"]
    setting = config["setting"]
    if setting not in ("seen", "unseen") or (expected_setting and setting != expected_setting):
        raise ValueError("protocol setting 불일치")
    if Path(config["data_root"]).resolve() != reference.data_root:
        raise ValueError("protocol data_root가 기준 LASO 데이터 경로와 다름")
    if protocol["counts"]["val"] != len(reference.truth):
        raise ValueError("protocol validation pair 수 불일치")
    if summary.get("split") != "val" or summary.get("setting") != setting:
        raise ValueError("evaluation summary가 요청한 validation setting이 아님")
    if summary.get("selected_by") != "validation aIoU":
        raise ValueError("validation aIoU로 선택한 best 결과가 아님")
    if summary.get("condition") != "LASO-only; no Affogato pretraining":
        raise ValueError("LASO-only 조건과 다름")
    if metrics.shape != (len(reference.truth), 4) or np.isinf(metrics).any():
        raise ValueError("행별 metrics shape 또는 무한값 오류")
    if heldout.dtype != np.bool_ or not np.array_equal(heldout, reference.heldout):
        raise ValueError("행별 heldout 마스크가 공식 annotation 순서와 다름")
    if embedded_ids is not None and not np.array_equal(embedded_ids.astype(str), reference.shape_ids):
        raise ValueError("NPZ shape ID 순서 불일치")
    if predictions.shape != reference.truth.shape or not np.isfinite(predictions).all():
        raise ValueError("저장 validation 예측 shape 또는 유한성 오류")
    if np.any(predictions < 0) or np.any(predictions > 1):
        raise ValueError("저장 validation 예측이 확률 범위를 벗어남")
    order_error = verify_row_order(predictions, metrics, reference)
    for group, mask in masks_for(heldout).items():
        if summary[group]["n"] != int(mask.sum()):
            raise ValueError(f"summary의 {group} pair 수 불일치")
        for column, (metric, factor) in enumerate(zip(METRICS, FACTORS)):
            value = finite_mean(metrics[mask, column])
            if value is not None and not np.isclose(value * factor, summary[group][metric], atol=1e-5, rtol=1e-7):
                raise ValueError(f"summary와 NPZ의 {group}/{metric} 집계가 다름")
    metadata = dict(
        directory=str(directory), setting=setting, model_seed=config.get("seed"),
        selected_epoch=summary["selected_epoch"], selected_by=summary["selected_by"],
        checkpoint_sha256=summary.get("checkpoint_sha256"),
        npz_sha256=sha256(npz_raw), summary_sha256=sha256(summary_raw),
        protocol_sha256=sha256(protocol_raw), reproduction_options=summary.get("reproduction_options", {}),
        source_files=[str(protocol_path), str(summary_path), str(npz_path)],
        order_verification="official_anno_val_order_and_per_row_aIoU_SIM_MAE",
        explicit_shape_ids_in_npz=embedded_ids is not None,
        maximum_row_metric_error=order_error, summary={g: summary[g] for g in GROUPS},
    )
    return Run(directory, setting, metrics, heldout, metadata)


def cluster_bootstrap(differences, shape_ids, n_bootstrap=2000, seed=42):
    """Shape를 뽑되 추정 대상은 전체 pair 가중 평균 차이로 유지한다."""
    values, shape_ids = np.asarray(differences, dtype=np.float64), np.asarray(shape_ids)
    if values.shape != shape_ids.shape:
        raise ValueError("차이와 shape ID 길이가 다름")
    valid = np.isfinite(values)
    values, shape_ids = values[valid], shape_ids[valid]
    unique, inverse = np.unique(shape_ids, return_inverse=True)
    if not len(unique):
        return dict(n_shapes=0, n_pairs=0, mean_difference=None, ci95=None)
    sums = np.bincount(inverse, weights=values, minlength=len(unique))
    counts = np.bincount(inverse, minlength=len(unique))
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_bootstrap, dtype=np.float64)
    for start in range(0, n_bootstrap, 128):
        size = min(128, n_bootstrap - start)
        draw = rng.integers(0, len(unique), size=(size, len(unique)))
        estimates[start:start + size] = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    return dict(
        n_shapes=len(unique), n_pairs=len(values), mean_difference=float(values.mean()),
        ci95=np.quantile(estimates, [0.025, 0.975]).tolist(), n_bootstrap=n_bootstrap, seed=seed,
        estimator="pair_weighted_mean_with_shape_cluster_resampling",
    )


def paired_summary(baseline, candidate, shape_ids, n_bootstrap=2000, seed=42):
    if baseline.setting != candidate.setting or not np.array_equal(baseline.heldout, candidate.heldout):
        raise ValueError("paired 비교의 setting 또는 heldout 순서가 다름")
    result = {}
    for group_index, (group, mask) in enumerate(masks_for(baseline.heldout).items()):
        group_result = dict(n_pairs=int(mask.sum()), n_shapes=int(len(np.unique(shape_ids[mask]))), metrics={})
        for column, (metric, factor) in enumerate(zip(METRICS, FACTORS)):
            left, right = baseline.metrics[mask, column], candidate.metrics[mask, column]
            valid = np.isfinite(left) & np.isfinite(right)
            delta = right[valid] - left[valid]
            direction = -1 if metric == "MAE" else 1
            gain = direction * delta
            value = dict(
                baseline_mean=finite_mean(left[valid] * factor), candidate_mean=finite_mean(right[valid] * factor),
                mean_difference=finite_mean(delta * factor),
                median_difference=float(np.median(delta) * factor) if len(delta) else None,
                unit="raw" if metric == "MAE" else "percentage_points",
                improved=int(np.sum(gain > TIE_TOLERANCE)), declined=int(np.sum(gain < -TIE_TOLERANCE)),
                tied=int(np.sum(np.abs(gain) <= TIE_TOLERANCE)), valid_pairs=int(valid.sum()),
                excluded_pairs=int((~valid).sum()),
            )
            if metric == "aIoU":
                value["cluster_bootstrap"] = cluster_bootstrap(
                    delta * factor, shape_ids[mask][valid], n_bootstrap, seed + group_index
                )
            group_result["metrics"][metric] = value
        result[group] = group_result
    return dict(
        candidate=candidate.directory.name, setting=candidate.setting,
        baseline=baseline.directory.name, candidate_epoch=candidate.metadata["selected_epoch"],
        baseline_epoch=baseline.metadata["selected_epoch"],
        candidate_model_seed=candidate.metadata["model_seed"], baseline_model_seed=baseline.metadata["model_seed"],
        groups=result,
    )


def number(value, decimals=3, signed=False):
    if value is None:
        return "—"
    return format(value, f"{'+' if signed else ''}.{decimals}f")


def markdown_report(report):
    reference = report["validation_reference"]
    lines = [
        "# Espresso validation paired 비교", "", f"갱신: {report['generated_at']}", "",
        "저장된 validation best 예측을 같은 샘플끼리 비교했다. 모델 추론·GPU·test 파일을 사용하지 않는다. "
        "차이는 후보 − 기존 baseline이며 aIoU/AUC/SIM은 양수, MAE는 음수가 개선이다.", "",
        "## 샘플 순서와 데이터 확인", "",
        f"- 공식 `anno_val.pkl`: {reference['n_pairs']} pairs / {reference['n_shapes']} shapes. "
        f"Heldout {reference['n_heldout']}, observed {reference['n_observed']} pairs.",
        "- Protocol의 데이터 경로·validation 수·setting, NPZ heldout 순서, summary 집계를 검사했다.",
        "- 저장된 예측의 행별 aIoU·SIM·MAE를 공식 GT 순서로 CPU 재계산해 NPZ metrics와 대조했다.",
        "- NPZ에 명시적인 sample ID가 없는 경우, 동일한 GT를 가진 행끼리의 교환까지는 이 검사가 판별하지 못한다. "
        "Shape는 검증한 공식 annotation 행에서 연결한다.",
        f"- Annotation SHA256: `{reference['annotation_sha256']}`.", "",
        "## 기존 baseline", "",
        "| 설정 | 선택 epoch | Val aIoU | Val AUC | Val SIM | Val MAE |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for setting, baseline in report["baselines"].items():
        scores = baseline["summary"]["overall"]
        lines.append(f"| {setting} | {baseline['selected_epoch']} | {scores['aIoU']:.3f} | "
                     f"{scores['AUC']:.3f} | {scores['SIM']:.3f} | {scores['MAE']:.5f} |")
    lines += ["", "## 전체 validation 차이", "",
        "| 후보 | 설정 | 후보 epoch | ΔaIoU (pp) | 95% 탐색 구간 | ΔAUC (pp) | ΔSIM (pp) | ΔMAE |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |"]
    for item in report["comparisons"]:
        metrics = item["groups"]["overall"]["metrics"]
        ci = metrics["aIoU"]["cluster_bootstrap"]["ci95"]
        ci_text = "—" if ci is None else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"
        deltas = [number(metrics[m]["mean_difference"], 5 if m == "MAE" else 3, True) for m in METRICS]
        lines.append(f"| {item['candidate']} | {item['setting']} | {item['candidate_epoch']} | "
                     f"{deltas[0]} | {ci_text} | {deltas[1]} | {deltas[2]} | {deltas[3]} |")
    if not report["comparisons"]:
        lines += ["", "아직 비교 가능한 후보 validation 예측이 없다. 후보 평가가 끝난 뒤 같은 명령을 다시 실행한다."]
    lines += ["", "## 그룹별 aIoU와 개선·하락 pair 수", "",
        "| 후보 | 설정 | 그룹 | 유효 pairs / shapes | ΔaIoU (pp) | 95% 탐색 구간 | 개선 / 하락 / 동률 |",
        "| --- | --- | --- | ---: | ---: | --- | ---: |"]
    for item in report["comparisons"]:
        for group, values in item["groups"].items():
            m = values["metrics"]["aIoU"]
            boot = m["cluster_bootstrap"]
            ci = boot["ci95"]
            ci_text = "—" if ci is None else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"
            lines.append(f"| {item['candidate']} | {item['setting']} | {group} | "
                f"{m['valid_pairs']} / {boot['n_shapes']} | {number(m['mean_difference'], signed=True)} | "
                f"{ci_text} | {m['improved']} / {m['declined']} / {m['tied']} |")
    lines += ["", "## 나머지 지표의 pair 변화", "",
        "아래 MAE 개선 수는 값이 내려간 pair를 센다. 수치적 동률 허용치는 NPZ 원래 단위에서 1e-10이다.", "",
        "| 후보 | 설정 | 그룹 | 지표 | 평균 차이 | 개선 / 하락 / 동률 | 유효 / 제외 pairs |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |"]
    for item in report["comparisons"]:
        for group, values in item["groups"].items():
            for metric in METRICS[1:]:
                m = values["metrics"][metric]
                lines.append(f"| {item['candidate']} | {item['setting']} | {group} | {metric} | "
                    f"{number(m['mean_difference'], 5 if metric == 'MAE' else 3, True)} | "
                    f"{m['improved']} / {m['declined']} / {m['tied']} | {m['valid_pairs']} / {m['excluded_pairs']} |")
    lines += ["", "## Bootstrap 계산과 해석 한계", "",
        f"- 각 그룹의 shape를 복원추출해 소속 pair를 함께 포함한다. {report['bootstrap_repetitions']:,}회, "
        f"기본 seed {report['bootstrap_seed']}. 각 회차는 pair 차이 총합 / 포함된 pair 수로 계산하며, "
        "shape별 평균을 단순 평균하는 방식이 아니다.",
        "- 동일 shape의 여러 질문을 독립 표본으로 과대계산하지 않도록 묶었다. "
        "이 구간은 고정된 checkpoint의 validation 표본 변동만 보는 탐색적 percentile 95% 구간이다.",
        "- 후보·checkpoint를 같은 validation으로 선택했으므로 선택 편향을 보정하지 않았다. "
        "다중 비교도 보정하지 않았고, 학습 seed 변화·학습 재실행의 불확실성을 포함하지 않는다. "
        "따라서 0을 벗어난 구간을 최종 성능 우위의 확정 증거로 쓰지 않는다.",
        "- Seen의 heldout 표시는 Unseen 조건에서 제외하는 조합을 진단용으로 나눈 것이다. "
        "Seen 학습에서 실제로 빠졌다는 뜻은 아니다.",
        "- 평균 이득과 개선 pair 수를 함께 본다. 적은 수의 큰 이득이 평균을 올릴 수 있으며, "
        "더 많은 pair에서 개선됐다는 사실만으로 평균 개선이 보장되지 않는다.", "",
        "## 대기·검증 실패 항목", ""]
    for key, label in (("pending", "대기"), ("invalid", "검증 실패")):
        for item in report[key]:
            lines.append(f"- {label}: `{item['run']}` — {item['reason']}")
    if not report["pending"] and not report["invalid"]:
        lines.append("없음.")
    lines += ["", "반복 실행:", "", "```bash",
        "python -B -m experiments.summarize_espresso_paired", "```", "",
        f"전체 수치와 입력 파일 hash: `{report['output_json']}`.", ""]
    return "\n".join(lines)


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        temporary.write_text(text)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def self_test():
    # 불균등한 cluster 크기: pair 평균(0.25)과 shape 평균(0.5)을 혼동하지 않는지 검증.
    values = np.array([1.0, 0.0, 0.0, 0.0])
    ids = np.array(["a", "b", "b", "b"])
    result = cluster_bootstrap(values, ids, n_bootstrap=2000, seed=17)
    draws = np.random.default_rng(17).integers(0, 2, size=(2000, 2))
    expected = np.array([sum([1.0, 0.0][i] for i in draw) / sum([1, 3][i] for i in draw) for draw in draws])
    assert result["mean_difference"] == 0.25
    np.testing.assert_array_equal(result["ci95"], np.quantile(expected, [0.025, 0.975]))
    constant = cluster_bootstrap(np.full(4, 2.0), ids, n_bootstrap=200, seed=8)
    np.testing.assert_array_equal(constant["ci95"], [2.0, 2.0])
    assert cluster_bootstrap(np.array([np.nan]), np.array(["a"]))["ci95"] is None
    left = np.array([[.1, .7, .4, .3], [.3, .8, .5, .2], [np.nan, np.nan, .6, .1]])
    right = np.array([[.2, .6, .4, .2], [.2, .9, .6, .3], [.5, .9, .4, .1]])
    heldout = np.array([True, False, False])
    meta = dict(selected_epoch=1, model_seed=42)
    a = Run(Path("baseline"), "seen", left, heldout, meta)
    b = Run(Path("candidate"), "seen", right, heldout, meta)
    result = paired_summary(a, b, np.array(["a", "b", "b"]), n_bootstrap=100)
    aiou, mae = (result["groups"]["overall"]["metrics"][key] for key in ("aIoU", "MAE"))
    assert (aiou["valid_pairs"], aiou["excluded_pairs"], aiou["improved"], aiou["declined"]) == (2, 1, 1, 1)
    assert (mae["improved"], mae["declined"], mae["tied"]) == (1, 1, 1)
    assert abs(aiou["mean_difference"]) < 1e-12
    gt = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1]], dtype=np.float32)
    pred = np.array([[.9, .1, .2, .1], [.3, .8, .1, .2], [.1, .2, .7, .9]], dtype=np.float32)
    metric = np.zeros((3, 4))
    metric[:, [0, 2, 3]] = recompute_order_metrics(pred, gt)
    reference = ValidationReference(Path("."), np.array(["a", "b", "c"]), heldout, gt, {})
    assert verify_row_order(pred, metric, reference) == 0
    try:
        verify_row_order(pred[::-1], metric, reference)
    except ValueError:
        pass
    else:
        raise AssertionError("prediction 행 순서 오류를 검출하지 못함")
    # 원자적 출력과 JSON 비유한값 금지도 작은 임시 파일로 확인한다.
    with tempfile.TemporaryDirectory(prefix="espresso_paired_math_") as temporary:
        path = Path(temporary) / "result.json"
        atomic_text(path, json.dumps(result, allow_nan=False))
        assert json_read(path)["groups"]["overall"]["metrics"]["MAE"]["improved"] == 1
    print("합성 검증 통과: pair 평균, cluster bootstrap, NaN 교집합, MAE 방향, 동률, 행 순서 검출, JSON 출력")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, default=ROOT / "runs/baseline_reproduction_20261207")
    parser.add_argument("--candidate-root", type=Path, default=ROOT / "runs/espresso_repro_audit_20261207")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/LASO_dataset")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-md", type=Path, default=ROOT / "doc/espresso_validation_paired_20261207.md")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.bootstrap < 100:
        parser.error("--bootstrap은 최소 100회가 필요함")
    output_json = (args.output_json or args.candidate_root / "validation_paired_summary.json").resolve()
    reference = load_reference(args.data_root)
    report = dict(
        generated_at=datetime.now().astimezone().isoformat(), validation_reference=reference.identity,
        bootstrap_repetitions=args.bootstrap, bootstrap_seed=args.seed, tie_tolerance_raw=TIE_TOLERANCE,
        output_json=str(output_json), baselines={}, candidates={}, comparisons=[], pending=[], invalid=[],
        scope="stored validation predictions only; no model inference or test access",
    )
    baselines = {}
    for setting in ("seen", "unseen"):
        directory = args.baseline_root / f"espresso_{setting}"
        try:
            run = read_run(directory, reference, setting)
        except IncompleteFile as exc:
            report["pending"].append(dict(run=str(directory), reason=str(exc)))
        except (ValueError, KeyError, OSError) as exc:
            report["invalid"].append(dict(run=str(directory), reason=str(exc)))
        else:
            baselines[setting] = run
            report["baselines"][setting] = run.metadata
    if args.candidate_root.exists():
        directories = sorted(p for p in args.candidate_root.iterdir() if p.is_dir() and p.name.endswith(("_seen", "_unseen")))
        for directory in directories:
            setting = "unseen" if directory.name.endswith("_unseen") else "seen"
            if setting not in baselines:
                report["pending"].append(dict(run=str(directory), reason=f"{setting} baseline validation 대기"))
                continue
            try:
                run = read_run(directory, reference, setting)
                comparison = paired_summary(baselines[setting], run, reference.shape_ids, args.bootstrap, args.seed)
            except IncompleteFile as exc:
                report["pending"].append(dict(run=str(directory), reason=str(exc)))
            except (ValueError, KeyError, OSError) as exc:
                report["invalid"].append(dict(run=str(directory), reason=str(exc)))
            else:
                report["candidates"][directory.name] = run.metadata
                report["comparisons"].append(comparison)
    atomic_text(output_json, json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    atomic_text(args.output_md, markdown_report(report))
    print(json.dumps(dict(
        comparisons=len(report["comparisons"]), pending=len(report["pending"]), invalid=report["invalid"],
        output_json=str(output_json), output_md=str(args.output_md.resolve()),
    ), ensure_ascii=False))
    if report["invalid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
