"""저장된 validation score에 사전 지정한 p**gamma만 적용하는 CPU 진단.

gamma는 0.5, 1, 2로 고정한다. 새 모델 추론·학습·test 접근·설정 선택은 하지 않는다.
실행: python -B -m experiments.diagnose_espresso_scores
합성 검증: python -B -m experiments.diagnose_espresso_scores --self-test
"""
from __future__ import annotations

import os

# NumPy/sklearn/선택적인 CPU checkpoint 읽기의 병렬도를 합리적인 수준으로 제한한다.
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "2"

import argparse
import ast
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from experiments.summarize_espresso_paired import (
    ROOT, FACTORS, METRICS, IncompleteFile, atomic_text, file_signature,
    load_reference, masks_for, read_run,
)


GAMMAS = (0.5, 1.0, 2.0)
PERCENTILES = (5, 25, 50, 75, 95, 99)
CANDIDATES = ("sentence_query_seen", "laso_loss_seen", "laso_loss_unseen", "frozen_text_seen")


def official_metric_functions():
    """공식 파일의 순수 평가 함수 3개만 읽는다. 모델·loader는 import하지 않는다."""
    path = ROOT / "baselines/pointrefer/upstream/eval_lyc.py"
    raw = path.read_bytes()
    names = ("calculate_batch_iou_auc", "calculate_batch_sim", "calculate_batch_mae")
    nodes = [node for node in ast.parse(raw).body if isinstance(node, ast.FunctionDef) and node.name in names]
    if len(nodes) != 3:
        raise ValueError("공식 LASO metric 함수 3개를 찾지 못함")
    namespace = {"np": np, "roc_auc_score": roc_auc_score}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    functions = [namespace[name] for name in names]
    return functions, dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), functions=list(names))


def compute_metrics(predictions, truth, functions):
    iou, auc = functions[0](predictions, truth)
    sim, mae = functions[1](predictions, truth), functions[2](predictions, truth)
    return np.stack((iou, auc, sim, mae), axis=1)


def summarize_metrics(values):
    result = {name: float(np.nanmean(values[:, i]) * FACTORS[i]) for i, name in enumerate(METRICS)}
    result["n"] = len(values)
    return result


def distribution(values):
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return dict(n_points=0, mean=None, percentiles={})
    return dict(
        n_points=int(values.size), mean=float(values.mean()), standard_deviation=float(values.std()),
        percentiles={str(q): float(value) for q, value in zip(PERCENTILES, np.percentile(values, PERCENTILES))},
        fraction_at_least_05=float(np.mean(values >= 0.5)),
        fraction_exact_zero=float(np.mean(values == 0)), fraction_exact_one=float(np.mean(values == 1)),
    )


def transform(predictions, gamma):
    if gamma not in GAMMAS:
        raise ValueError("사전 지정한 gamma 0.5, 1, 2만 허용함")
    # gamma=1은 저장 float32를 그대로 둬 공식 원본 결과와 직접 대조한다.
    # 다른 두 변환은 새 양자화 tie를 피하기 위해 float64에서 계산한다.
    return predictions if gamma == 1 else np.power(predictions.astype(np.float64), gamma)


def read_head_parameters(directory, run_metadata):
    """모델을 만들지 않고 checkpoint의 scalar 두 개만 CPU로 읽는다."""
    path = (directory / "ckpt/best.pt").resolve()
    if not path.is_file():
        return dict(status="missing", path=str(path))
    import torch

    torch.set_num_threads(2)
    before = file_signature(path)
    # 이 작업에서 생성한 신뢰된 로컬 checkpoint만 사용한다. CUDA API는 호출하지 않는다.
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if state.get("epoch") != run_metadata["selected_epoch"]:
        raise ValueError("CPU checkpoint epoch가 저장 validation 평가 epoch와 다름")
    model = state["model"]
    log_scale = float(model["logit_scale"].item()) if "logit_scale" in model else None
    bias = float(model["logit_bias"].item()) if "logit_bias" in model else None
    del model, state
    if file_signature(path) != before:
        raise IncompleteFile("CPU로 읽는 동안 best checkpoint가 변경됨")
    return dict(
        status="read_cpu_only", path=str(path), selected_epoch=run_metadata["selected_epoch"],
        logit_scale_log=log_scale, scale=float(np.exp(log_scale)) if log_scale is not None else None,
        bias=bias, initial_scale=10.0, initial_bias=-2.0,
        interpretation="scale*L2_cosine+bias의 scalar; gamma 변환은 이 파라미터를 변경하지 않음",
    )


def diagnose_run(directory, reference, functions, skip_checkpoint=False):
    run = read_run(directory, reference)
    path = directory / "evaluation_val_best.npz"
    before = file_signature(path)
    with np.load(path, allow_pickle=False) as saved:
        predictions = np.array(saved["predictions"], copy=True)
    if file_signature(path) != before:
        raise IncompleteFile("읽는 동안 validation NPZ가 변경됨")
    raw_metrics = compute_metrics(predictions, reference.truth, functions)
    if not np.allclose(raw_metrics, run.metrics, rtol=1e-6, atol=1e-7, equal_nan=True):
        raise ValueError("공식 LASO 함수 재계산이 저장된 validation metrics와 다름")
    positive = reference.truth >= 0.5
    records = []
    for gamma in GAMMAS:
        scores = transform(predictions, gamma)
        metrics = raw_metrics if gamma == 1 else compute_metrics(scores, reference.truth, functions)
        groups = {}
        for group, mask in masks_for(reference.heldout).items():
            summary = summarize_metrics(metrics[mask])
            original = summarize_metrics(raw_metrics[mask])
            groups[group] = dict(
                metrics=summary,
                delta_from_original={metric: summary[metric] - original[metric] for metric in METRICS},
            )
        records.append(dict(
            gamma=gamma, groups=groups,
            auc_maximum_absolute_pair_difference=float(np.nanmax(np.abs(metrics[:, 1] - raw_metrics[:, 1]))),
            score_distribution=dict(
                all=distribution(scores), gt_positive=distribution(scores[positive]),
                gt_negative=distribution(scores[~positive]),
            ),
        ))
        print(f"[진단] {directory.name} gamma={gamma:g}, val aIoU={groups['overall']['metrics']['aIoU']:.3f}, "
              f"AUC={groups['overall']['metrics']['AUC']:.3f}", flush=True)
    head = dict(status="skipped") if skip_checkpoint else read_head_parameters(directory, run.metadata)
    return dict(
        name=directory.name, metadata=run.metadata, head_parameters=head,
        maximum_official_metric_error=float(np.nanmax(np.abs(raw_metrics - run.metrics))),
        transforms=records,
    )


def fmt(value, digits=3, signed=False):
    return "—" if value is None else format(value, f"{'+' if signed else ''}.{digits}f")


def markdown_report(report):
    identity = report["validation_reference"]
    gt = report["ground_truth_distribution"]
    lines = [
        "# Espresso validation score 분포 진단", "", f"갱신: {report['generated_at']}", "",
        "**이 분석은 point의 위치와 점수 순위를 유지한 채 score의 눈금만 바꿨을 때 지표가 어떻게 움직이는지 보는 진단이다.** "
        "저자 구현 재현, 공간 정보 개선, 추가 모델 학습의 성과로 해석하지 않는다. "
        "새 설정이나 test 평가 대상을 고르는 데 이 변환 결과를 사용하지 않는다. "
        "기존 primary criterion인 원본 validation aIoU는 유지한다.", "",
        "## 고정한 진단 조건", "",
        "- 기존 baseline seen/unseen과 sentence_query_seen, laso_loss_seen, laso_loss_unseen, frozen_text_seen의 "
        "저장된 `evaluation_val_best.npz`만 읽었다. GPU·새 추론·test 데이터 접근은 없다.",
        "- 변환은 사전에 정한 `p**0.5`, `p`, `p**2` 세 개뿐이다. 추가 grid나 최적 gamma 선택을 하지 않는다.",
        f"- 공식 validation {identity['n_pairs']} pairs / {identity['n_shapes']} shapes. "
        "Protocol·heldout 순서·GT에 대한 행별 metric 일치를 확인했다.",
        "- 공식 LASO의 순수 metric 함수 3개를 AST로 읽어 그대로 실행했다. 모델과 loader는 import하지 않았다.",
        f"- Metric source SHA256: `{report['metric_source']['sha256']}`.",
        "- 원본은 저장 float32를 유지한다. 두 비선형 변환은 새 rounding tie를 줄이기 위해 float64로 계산한다.",
        "- 아래 분포는 pair의 모든 point를 합친 기술통계다. 같은 물체의 반복 pair를 독립 관측으로 간주한 유의성 검정이 아니다.", "",
        "## 전체 validation 지표", "",
        "aIoU/AUC/SIM 단위는 %, MAE는 원래 단위다. ΔaIoU는 같은 모델의 원본 gamma=1 대비 차이다.", "",
        "| 실행 | gamma | aIoU ↑ | ΔaIoU (pp) | AUC ↑ | SIM ↑ | MAE ↓ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in report["runs"]:
        for item in run["transforms"]:
            group = item["groups"]["overall"]
            m = group["metrics"]
            lines.append(f"| {run['name']} | {item['gamma']:g} | {m['aIoU']:.3f} | "
                f"{group['delta_from_original']['aIoU']:+.3f} | {m['AUC']:.3f} | {m['SIM']:.3f} | {m['MAE']:.5f} |")
    maximum_auc = max((x["auc_maximum_absolute_pair_difference"] for r in report["runs"] for x in r["transforms"]), default=None)
    maximum_parity = max((r["maximum_official_metric_error"] for r in report["runs"]), default=None)
    lines += ["", f"원본과 공식 함수의 최대 행별 오차: `{maximum_parity}`. "
        f"변환 전후 최대 행별 AUC 차이: `{maximum_auc}` (AUC 원래 0~1 단위).", ""]
    by_name = {run["name"]: run for run in report["runs"]}
    if "espresso_seen" in by_name and "laso_loss_seen" in by_name:
        baseline = {x["gamma"]: x for x in by_name["espresso_seen"]["transforms"]}
        loss = {x["gamma"]: x for x in by_name["laso_loss_seen"]["transforms"]}
        base_m, loss_m = baseline[1]["groups"]["overall"]["metrics"], loss[1]["groups"]["overall"]["metrics"]
        base_pos, loss_pos = (x[1]["score_distribution"]["gt_positive"] for x in (baseline, loss))
        lines += ["## laso_loss_seen과 기존 baseline을 직접 비교하면", "",
            f"원본에서 loss 변경 모델은 aIoU {loss_m['aIoU'] - base_m['aIoU']:+.3f} pp이지만 "
            f"AUC {loss_m['AUC'] - base_m['AUC']:+.3f} pp, SIM {loss_m['SIM'] - base_m['SIM']:+.3f} pp, "
            f"MAE {loss_m['MAE'] - base_m['MAE']:+.5f}다. 즉 point 순위와 soft 분포 관련 지표의 개선이 "
            "고정 threshold 평균인 aIoU 개선으로 그대로 이어지지 않았다.", "",
            f"GT 양성 score의 P25는 baseline {base_pos['percentiles']['25']:.4f}에서 "
            f"loss 모델 {loss_pos['percentiles']['25']:.4f}로 높지만, P75는 "
            f"{base_pos['percentiles']['75']:.4f}에서 {loss_pos['percentiles']['75']:.4f}, P95는 "
            f"{base_pos['percentiles']['95']:.4f}에서 {loss_pos['percentiles']['95']:.4f}로 낮다. "
            "양성 score 분포가 더 가운데로 모인 모습이다. 이 집계는 score 차이의 증거이며, "
            "개별 물체의 공간 오류 원인을 확정하는 분석은 아니다.", "",
            f"두 모델에 똑같이 제곱근을 적용하면 aIoU는 baseline "
            f"{baseline[.5]['groups']['overall']['metrics']['aIoU']:.3f}, loss 모델 "
            f"{loss[.5]['groups']['overall']['metrics']['aIoU']:.3f}이 된다. 원본과 순서가 바뀌므로 "
            "aIoU에 따른 모델 순서가 score 눈금에 민감함을 보여준다. "
            f"그러나 loss 모델 자체의 SIM은 {loss_m['SIM']:.3f}에서 "
            f"{loss[.5]['groups']['overall']['metrics']['SIM']:.3f}, MAE는 {loss_m['MAE']:.5f}에서 "
            f"{loss[.5]['groups']['overall']['metrics']['MAE']:.5f}로 악화한다. "
            "이는 전반적인 품질 향상도, 새 모델의 성능 개선 결과도 아니다.", "",
        ]
    lines += ["## GT 양성·음성 point의 score 분포", "",
        "양성은 GT≥0.5, 음성은 GT<0.5이다. 음성 그룹에도 0보다 큰 soft GT가 포함된다. "
        "따라서 음성 score를 무조건 0으로 만드는 것이 최선이라고 가정하지 않는다.", "",
        f"- 전체 GT 양성 비율: {100 * gt['positive_fraction']:.3f}%.",
        f"- GT 양성 평균값: {gt['gt_positive']['mean']:.5f}; GT 음성 평균값: {gt['gt_negative']['mean']:.5f}.", "",
        "| 실행 | gamma | GT 그룹 | Score 평균 | P5 | P25 | 중앙값 | P75 | P95 | Score≥0.5 비율 |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in report["runs"]:
        for item in run["transforms"]:
            for group in ("gt_positive", "gt_negative"):
                d = item["score_distribution"][group]
                q = d["percentiles"]
                values = " | ".join(f"{q[str(p)]:.4f}" for p in (5, 25, 50, 75, 95))
                lines.append(f"| {run['name']} | {item['gamma']:g} | {group} | {d['mean']:.4f} | "
                             f"{values} | {100 * d['fraction_at_least_05']:.2f}% |")
    if "espresso_seen" in by_name:
        values = {x["gamma"]: x for x in by_name["espresso_seen"]["transforms"]}
        original, expanded = (values[g]["score_distribution"] for g in (1, .5))
        lines += ["",
            f"Baseline에 제곱근을 적용하면 GT 양성 평균 score가 {original['gt_positive']['mean']:.4f}에서 "
            f"{expanded['gt_positive']['mean']:.4f}로 올라 GT 양성 평균 {gt['gt_positive']['mean']:.4f}에 "
            f"가까워진다. 동시에 GT 음성 평균 score도 {original['gt_negative']['mean']:.4f}에서 "
            f"{expanded['gt_negative']['mean']:.4f}로 올라 GT 음성 평균 {gt['gt_negative']['mean']:.4f}를 "
            "크게 넘는다. 하나의 전역 변환으로 양성·음성 양쪽을 동시에 맞추기 어렵다는 예다.", "",
            f"반대로 제곱을 적용한 baseline의 MAE는 {values[1]['groups']['overall']['metrics']['MAE']:.5f}에서 "
            f"{values[2]['groups']['overall']['metrics']['MAE']:.5f}로 소폭 낮아지지만 aIoU·SIM은 내려간다. "
            f"GT 음성 point가 {100 * (1 - gt['positive_fraction']):.3f}%를 차지하므로, "
            "대부분의 score를 낮추는 변화가 MAE에는 유리하면서 affordance 영역을 찾는 성능에는 불리할 수 있다.",
        ]
    lines += ["", "## 저장된 best checkpoint의 cosine head", "",
        "가중치를 모델에 로드하지 않고 scalar만 CPU로 읽었다. 초기 scale=10, bias=−2이며, "
        "최종 logit은 scale×cosine+bias다. Gamma 변환은 이 가중치를 수정하지 않는다.", "",
        "| 실행 | 선택 epoch | scale | bias | 상태 |",
        "| --- | ---: | ---: | ---: | --- |"]
    for run in report["runs"]:
        head = run["head_parameters"]
        lines.append(f"| {run['name']} | {run['metadata']['selected_epoch']} | {fmt(head.get('scale'), 5)} | "
                     f"{fmt(head.get('bias'), 5)} | {head['status']} |")
    heads = [run["head_parameters"] for run in report["runs"] if run["head_parameters"].get("scale") is not None]
    if heads:
        lines += ["", f"현재 scale 범위는 {min(h['scale'] for h in heads):.3f}–{max(h['scale'] for h in heads):.3f}, "
            f"bias 범위는 {min(h['bias'] for h in heads):.4f}–{max(h['bias'] for h in heads):.4f}이다. "
            "이 scalar가 극단적으로 발산한 모습은 아니다. 다만 실제 score는 point/text 방향과 함께 결정되므로, "
            "이 값만 보고 모델 간 차이의 원인을 head 하나로 특정할 수 없다."]
    lines += ["", "## 해석", "",
        "1. `p**0.5`는 0과 1 사이 score를 높이고, `p**2`는 낮춘다. "
        "Point의 상대 순위와 위치는 그대로다. AUC는 이 순위에 의존하므로 엄격히 단조인 변환에 보존된다.",
        "2. aIoU는 고정된 probability threshold에서 IoU를 평균한다. 변환 후 threshold t는 원본의 "
        "`t**(1/gamma)`와 대응하므로 같은 순위를 가진 예측도 aIoU가 달라진다. "
        "예를 들어 변환 후 0.5는 원본에서 gamma=0.5이면 0.25, gamma=2이면 약 0.707에 해당한다.",
        "3. SIM은 합이 1이 되게 정규화한 분포를 비교한다. 제곱은 높은 점수에 질량을 더 집중하고 "
        "제곱근은 상대적으로 퍼뜨린다. 따라서 AUC가 같아도 SIM은 변할 수 있다. "
        "MAE는 soft GT와의 절대값 차이이므로 또 다른 방향으로 움직일 수 있다.",
        "4. 이 결과만으로 후보 사이의 차이가 전부 calibration 때문이라고 결론 내릴 수 없다. "
        "모델 간 AUC 차이는 순위 차이도 있음을 뜻한다. Calibration 곡선·확률 모형의 정확성을 따로 측정한 것도 아니다.",
        "5. 이 진단은 label을 보고 변환을 최적화하지 않았다. 표에서 특정 gamma가 좋아 보여도 "
        "새 방법의 성능이나 test 선택 기준으로 사용하지 않는다. 전체 결과와 heldout/observed 수치는 JSON에 보존한다.", "",
        "## 관찰된 민감도", "",
    ]
    for run in report["runs"]:
        changes = [f"gamma={x['gamma']:g}: ΔaIoU {x['groups']['overall']['delta_from_original']['aIoU']:+.3f} pp, "
                   f"ΔSIM {x['groups']['overall']['delta_from_original']['SIM']:+.3f} pp, "
                   f"ΔMAE {x['groups']['overall']['delta_from_original']['MAE']:+.5f}"
                   for x in run["transforms"] if x["gamma"] != 1]
        lines.append(f"- `{run['name']}` — " + "; ".join(changes) + ".")
    lines += ["", "## 대기·실패 항목", ""]
    for status in ("pending", "invalid"):
        for item in report[status]:
            lines.append(f"- {status}: `{item['run']}` — {item['reason']}")
    if not report["pending"] and not report["invalid"]:
        lines.append("없음.")
    lines += ["", "반복 실행:", "", "```bash", "python -B -m experiments.diagnose_espresso_scores", "```", "",
              f"전체 JSON: `{report['output_json']}`.", ""]
    return "\n".join(lines)


def self_test():
    functions, _ = official_metric_functions()
    truth = np.array([[0, 1, 1, 0, .2, .8], [1, 0, .6, .1, 0, .7]], dtype=np.float32)
    pred = np.array([[0, .3, .8, .1, .1, .6], [1, .2, .4, .1, 0, .6]], dtype=np.float32)
    raw = compute_metrics(pred, truth, functions)
    assert transform(pred, 1) is pred
    assert np.array_equal(np.argsort(pred, axis=1), np.argsort(transform(pred, .5), axis=1))
    for gamma in GAMMAS:
        values = compute_metrics(transform(pred, gamma), truth, functions)
        np.testing.assert_array_equal(values[:, 1], raw[:, 1])
        assert np.isfinite(values).all()
    assert not np.array_equal(compute_metrics(transform(pred, 2), truth, functions)[:, 0], raw[:, 0])
    d = distribution(np.array([0.0, .5, 1.0]))
    assert d["mean"] == .5 and d["percentiles"]["50"] == .5 and d["fraction_at_least_05"] == 2 / 3
    try:
        transform(pred, 3)
    except ValueError:
        pass
    else:
        raise AssertionError("지정하지 않은 gamma가 허용됨")
    print("합성 검증 통과: 원본 유지, 단조 순위/AUC 보존, aIoU 변화, 분포 통계, 고정 gamma 제한")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/LASO_dataset")
    parser.add_argument("--output-json", type=Path, default=ROOT / "runs/espresso_repro_audit_20261207/score_diagnosis.json")
    parser.add_argument("--output-md", type=Path, default=ROOT / "doc/espresso_score_diagnosis_20261207.md")
    parser.add_argument("--skip-checkpoint", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    functions, source = official_metric_functions()
    reference = load_reference(args.data_root)
    positive = reference.truth >= 0.5
    report = dict(
        generated_at=datetime.now().astimezone().isoformat(), gammas=list(GAMMAS),
        metric_source=source, validation_reference=reference.identity,
        primary_criterion="original validation aIoU; unchanged", purpose="diagnosis only; not model/test selection",
        output_json=str(args.output_json.resolve()), runs=[], pending=[], invalid=[],
        ground_truth_distribution=dict(
            positive_fraction=float(positive.mean()), gt_positive=distribution(reference.truth[positive]),
            gt_negative=distribution(reference.truth[~positive]),
        ),
    )
    directories = [ROOT / "runs/baseline_reproduction_20261207" / f"espresso_{setting}" for setting in ("seen", "unseen")]
    directories += [ROOT / "runs/espresso_repro_audit_20261207" / name for name in CANDIDATES]
    for directory in directories:
        try:
            item = diagnose_run(directory, reference, functions, args.skip_checkpoint)
        except IncompleteFile as exc:
            report["pending"].append(dict(run=directory.name, reason=str(exc)))
        except (ValueError, KeyError, OSError) as exc:
            report["invalid"].append(dict(run=directory.name, reason=str(exc)))
        else:
            report["runs"].append(item)
    atomic_text(args.output_json, json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    atomic_text(args.output_md, markdown_report(report))
    print(json.dumps(dict(completed=len(report["runs"]), pending=report["pending"], invalid=report["invalid"],
                          output_json=str(args.output_json), output_md=str(args.output_md)), ensure_ascii=False))
    if report["invalid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
