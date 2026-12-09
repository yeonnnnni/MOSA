"""완료된 GPU 2 pilot의 저장 결과만 읽어 한국어 연구 보고서를 만든다.

GPU·모델·학습 데이터 tensor는 읽지 않는다. 완료 marker와 모든 seed 결과가
확인되기 전에는 보고서를 쓰지 않는다. Bootstrap은 고정된 학습 seed 결과의
sample별 평균 차이를 family 단위로 재표집하며, 새로운 객체 일반화 검정이 아니다.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import shlex

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
METRIC_LABELS = {
    "target_auc": "정답 물체 AUC ↑",
    "scene_auc": "전체 장면 AUC ↑",
    "scene_aiou": "장면 aIoU ↑",
    "scene_mae": "장면 MAE ↓",
    "non_target_point_positive_rate": "비표적 양성 점 비율 ↓",
    "non_target_object_any_positive_rate": "비표적 물체 과예측률 ↓",
}


def read_json(path):
    return json.loads(Path(path).read_text())


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def mean_metric(records, metric):
    values = [row[metric] for row in records if finite(row.get(metric))]
    return float(np.mean(values)) if values else None


def stats(values):
    values = [float(value) for value in values if finite(value)]
    return {"mean": float(np.mean(values)) if values else None,
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None, "n_seeds": len(values)}


def fmt(value, digits=4):
    return f"{value:.{digits}f}" if finite(value) else "정의 불가"


def fmt_stats(value, digits=4):
    if value["sd"] is None:
        return fmt(value["mean"], digits)
    return f"{value['mean']:.{digits}f} ± {value['sd']:.{digits}f}"


def load_complete_run(run):
    run = Path(run).resolve()
    marker_path = run / "completed.json"
    if not marker_path.is_file():
        raise RuntimeError("completed.json이 없어 완료 보고서를 생성하지 않습니다.")
    complete = read_json(marker_path)
    if complete.get("status") != "complete":
        raise RuntimeError("완료 상태가 아닙니다.")
    config = read_json(run / "config.json")
    seeds = config["seeds"]
    if len(seeds) != len(set(seeds)) or len(seeds) < 2:
        raise ValueError("서로 다른 두 개 이상의 학습 seed가 필요합니다.")
    results = read_json(run / "method_results.json")
    expected = {(method, seed) for method in ("B1", "M1") for seed in seeds}
    actual = [(entry["method"], entry["seed"]) for entry in results]
    if len(actual) != len(expected) or set(actual) != expected or complete["runs"] != len(expected):
        raise ValueError("방법·seed 결과 또는 완료 run 수가 설정과 다릅니다.")
    baseline = read_json(run / "B0_test_records.json")
    ids = [row["sample_id"] for row in baseline]
    if len(ids) != config["test_scenes"] or len(ids) != len(set(ids)):
        raise ValueError("B0 test sample 수 또는 ID가 올바르지 않습니다.")
    reference = {row["sample_id"]: row for row in baseline}
    records = {("B0", None): baseline}
    by_method = {(entry["method"], entry["seed"]): entry for entry in results}
    for method, seed in sorted(expected):
        directory = run / f"{method}_seed{seed}"
        for filename in ("test_records.json", "laso_test.json", "best.pt", "args.json", "train_summary.json"):
            if not (directory / filename).is_file():
                raise ValueError(f"완료 파일 누락: {directory / filename}")
        rows = read_json(directory / "test_records.json")
        row_ids = [row["sample_id"] for row in rows]
        if len(row_ids) != len(ids) or set(row_ids) != set(ids):
            raise ValueError(f"{method}/{seed} test sample이 B0와 다릅니다.")
        for row in rows:
            if row["method"] != method or row["seed"] != seed:
                raise ValueError("record의 method/seed 메타데이터가 경로와 다릅니다.")
            for key in ("family_id", "n_objects", "layout", "target_mode", "object_ids"):
                if row[key] != reference[row["sample_id"]][key]:
                    raise ValueError(f"paired metadata mismatch: {key}")
        records[(method, seed)] = rows
        if read_json(directory / "laso_test.json") != by_method[(method, seed)]["laso"]:
            raise ValueError("LASO 개별 파일과 method_results가 다릅니다.")
    return {"run": run, "config": config, "complete": complete, "results": by_method,
            "records": records, "baseline_laso": read_json(run / "baseline_laso.json"),
            "protocol": {split: read_json(run / "protocol" / f"{split}.json") for split in ("train", "val", "test")}}


def select(rows, filters):
    return [row for row in rows if all(row.get(key) == value for key, value in filters.items())]


def method_stats(data, method, metric, filters=None):
    filters = filters or {}
    seeds = [None] if method == "B0" else data["config"]["seeds"]
    return stats([mean_metric(select(data["records"][(method, seed)], filters), metric) for seed in seeds])


def family_bootstrap(data, metric, n_boot=5000, seed=20261202):
    """Seed를 sample 안에서 평균하고 family를 cluster로 재표집한다.

    family별 유효 sample 수가 달라도 전체 sample-mean estimand를 유지하기 위해
    family 합/개수를 함께 재표집한다. 한 객체가 여러 family에 재사용될 수 있다.
    """
    seeds = data["config"]["seeds"]
    lookup = {(method, seed): {row["sample_id"]: row for row in data["records"][(method, seed)]}
              for method in ("B1", "M1") for seed in seeds}
    groups = defaultdict(list)
    for row in data["records"][("B0", None)]:
        sid = row["sample_id"]
        deltas = []
        for training_seed in seeds:
            first = lookup[("B1", training_seed)][sid].get(metric)
            second = lookup[("M1", training_seed)][sid].get(metric)
            if finite(first) and finite(second):
                deltas.append(second - first)
        if len(deltas) == len(seeds):
            groups[row["family_id"]].append(float(np.mean(deltas)))
        elif deltas:
            raise ValueError(f"지표 유효성의 seed 간 불일치: {metric}/{sid}")
    if not groups:
        return {"metric": metric, "delta": None, "ci_low": None, "ci_high": None,
                "n_families": 0, "n_samples": 0, "n_boot": n_boot}
    families = sorted(groups)
    sums = np.array([sum(groups[family]) for family in families])
    counts = np.array([len(groups[family]) for family in families])
    generator = np.random.default_rng(seed)
    sampled = generator.integers(0, len(families), size=(n_boot, len(families)))
    boot = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return {"metric": metric, "delta": float(sums.sum() / counts.sum()),
            "ci_low": float(low), "ci_high": float(high), "n_families": len(families),
            "n_samples": int(counts.sum()), "n_boot": n_boot, "bootstrap_seed": seed,
            "contrast": "M1-B1", "training_seeds_averaged_within_sample": list(seeds)}


def aggregate(data, n_boot=5000):
    metrics = {method: {metric: method_stats(data, method, metric) for metric in METRIC_LABELS}
               for method in ("B0", "B1", "M1")}
    laso = {method: stats([data["results"][(method, seed)]["laso"]["aIoU"]
                          for seed in data["config"]["seeds"]]) for method in ("B1", "M1")}
    bootstrap = [family_bootstrap(data, metric, n_boot) for metric in METRIC_LABELS]
    return {"metrics": metrics, "laso": laso, "bootstrap": bootstrap,
            "seed_sd_definition": "sample standard deviation ddof=1 of training-seed means",
            "bootstrap_limitation": "conditional on sampled families and fixed training runs; repeated objects are not IID"}


def seed_mean_records(data):
    """그림용 sample별 seed 평균. 예측 확률 ensemble의 지표가 아니다."""
    output = list(data["records"][("B0", None)])
    seeds = data["config"]["seeds"]
    metric_names = list(METRIC_LABELS) + ["target_mae", "isolated_target_auc"]
    for method in ("B1", "M1"):
        lookup = [{row["sample_id"]: row for row in data["records"][(method, seed)]} for seed in seeds]
        for template in data["records"][(method, seeds[0])]:
            row = dict(template, seed=None, aggregation="mean_of_training_seed_metrics")
            for metric in metric_names:
                row[metric] = mean_metric([entry[template["sample_id"]] for entry in lookup], metric)
                row[f"{metric}_n_valid"] = int(row[metric] is not None)
            output.append(row)
    return output


def render_report(data, aggregation, output, verified_tests):
    config, run = data["config"], data["run"]
    base = data["records"][("B0", None)]
    families = {row["family_id"] for row in base}
    objects = {obj for row in base for obj in row["object_ids"]}
    m = aggregation["metrics"]
    b0 = data["baseline_laso"]["aIoU"]
    def link(path, label):
        return f"[{label}]({os.path.relpath(path, output.parent)})"
    def delta(metric, first="B0", second="M1"):
        return m[second][metric]["mean"] - m[first][metric]["mean"]
    lines = [
        "# GPU 2 첫 비교 실험 결과와 다음 판단", "", "작성일: 2026-12-02", "",
        "이 문서는 실제 저장된 학습·평가 결과를 정리한 연구 기록이다. 발표 슬라이드나 대본은 만들지 않았다. "
        "최종 메서드를 고르기 위한 첫 pilot이며, 제안서의 원래 Affogato 장면 실험 재현과 구분한다.", "",
        "## 1. 지금 확인한 결론", "",
        f"동일한 LASO category 제약 장면에서 B0의 정답 물체 AUC는 {fmt(m['B0']['target_auc']['mean'])}, "
        f"장면 GT로 학습한 B1은 {fmt_stats(m['B1']['target_auc'])}, "
        f"target-only anchor를 추가한 M1은 {fmt_stats(m['M1']['target_auc'])}였다.", "",
        f"M1−B1 차이는 정답 물체 AUC {delta('target_auc', 'B1'):+.4f}, "
        f"장면 aIoU {delta('scene_aiou', 'B1'):+.4f}, "
        f"비표적 양성 점 비율 {delta('non_target_point_positive_rate', 'B1'):+.4f}다. "
        "AUC의 순위 개선, threshold에 의존하는 영역 겹침, 비표적 억제는 따로 판단해야 한다.", "",
        f"기존 LASO aIoU는 {b0:.3f}%이고, B1과 M1의 추가 학습 뒤 값과 하락량은 4절에 별도로 기록했다. "
        "장면 수치 하나만 좋아졌다는 이유로 제안서의 성능 유지 조건을 달성했다고 판단하지 않는다.", "",
        "**이번 결과로 원래 연구 목표인 4-object AUC ≥ 0.69 달성을 주장할 수 없다.** "
        "사용한 데이터와 query가 원제안과 다르며, 일반 행동 문장에 대한 tool 선택 성능도 평가하지 않았다.", "",
        "## 2. 실험 범위와 공통 조건", "",
        "| 항목 | 실제 설정 |", "|---|---|",
        f"| 실행 장치 | 물리 GPU {config['gpu_index']}, UUID `{config['gpu_uuid']}` |",
        f"| 출발 모델 | LASO Seen best checkpoint, 재구현 commit `{config['baseline_commit']}` |",
        f"| 학습/검증/평가 장면 | {config['train_scenes']} / {config['val_scenes']} / {config['test_scenes']} |",
        f"| 평가 family/고유 원본 물체 | {len(families)} families / {len(objects)} object IDs |",
        f"| 배치 조건 | 2·4개 물체 × apart·touching, single·multi target |",
        f"| 점 수 | 장면 전체 {data['protocol']['test']['n_points_total']}점; 2개면 물체당 1,024점, 4개면 512점 |",
        f"| 학습 seed / 데이터 seed | {config['seeds']} / {config['data_seed']} |",
        f"| 학습량 | run당 {config['steps']} steps, batch {config['batch_size']}, 총 {data['complete']['runs']} runs |",
        "| 학습 모듈 | PartField와 Recap-CLIP 동결, decoder만 학습 |",
        f"| Loss | B1: 기존 BCE+Dice. M1: 같은 loss + target-only L1 anchor, λ={config['anchor_weight']} |",
        "| Optimizer | AdamW, lr 1e-4, weight decay 1e-3, warmup 20 steps + cosine, gradient clip 1 |",
        "| Checkpoint 선택 | 학습 step 100/200/300의 validation scene aIoU 최고값. Step 0과 test는 선택에 사용하지 않음 |",
        "| 공정 비교 | 초기 decoder·데이터·batch 샘플링 순서·학습량·optimizer 동일 |",
        "| 캐시 | 동결 encoder의 feature와 text 출력, 동결 B0의 단독 예측을 미리 계산 |", "",
        "Query에 물체 category를 명시했다. 예를 들어 `Point to the part of each knife that you would use to cut something.`처럼 "
        "물어보고, 다른 LASO category는 명사 제약에 따라 비표적으로 처리했다. "
        "LASO에서 특정 affordance annotation이 없다는 이유로 그 물체의 GT를 0으로 만들지 않았다.", "",
        "단독 기준은 B0에 동일 query·동일 원본 점을 넣은 예측이다. M1의 teacher도 이 동결 기준을 사용한다. "
        "모든 방법의 `isolated_target_auc`는 각 방법 자체의 단독 추론 결과가 아니라 이 공통 B0 기준이다.", "",
        "## 3. 전체 장면 결과", "",
        "다음 표는 모두 **0~1 단위**다. AUC는 정확도가 아니다. "
        "B1/M1의 `평균 ± SD`는 seed별 평가 샘플 평균 3개의 평균과 표본 표준편차(ddof=1)다. "
        "B0는 한 번 평가했으며 3회 반복으로 부풀리지 않았다.", "",
        "| 지표 | B0 단일 평가 | B1 평균 ± SD | M1 평균 ± SD |",
        "|---|---:|---:|---:|",
    ]
    for metric, label in METRIC_LABELS.items():
        lines.append(f"| {label} | {fmt_stats(m['B0'][metric])} | {fmt_stats(m['B1'][metric])} | {fmt_stats(m['M1'][metric])} |")
    lines += ["", "비표적 양성 점은 score > 0.5인 비표적 점의 비율이다. 비표적 물체 과예측률은 "
              "한 점이라도 score > 0.5인 비표적 물체의 비율을 샘플별로 계산한 후 평균한 값이다. "
              "비표적이 없는 샘플은 0점 성공으로 처리하지 않고 해당 지표의 집계에서 제외한다.", "",
              "### 물체 수와 배치별 결과", "",
              "| 조건 | 샘플 수 | B0 target AUC | B1 target AUC | M1 target AUC | B0 aIoU | B1 aIoU | M1 aIoU |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for number, layout in sorted({(row['n_objects'], row['layout']) for row in base}):
        filters = {"n_objects": number, "layout": layout}
        values = [fmt_stats(method_stats(data, method, metric, filters)) for metric in ("target_auc", "scene_aiou") for method in ("B0", "B1", "M1")]
        lines.append(f"| {number} / {layout} | {len(select(base, filters))} | " + " | ".join(values) + " |")
    lines += ["", "### Single·multi target별 결과", "",
              "| 정답 물체 조건 | 샘플 수 | B0 target AUC | B1 target AUC | M1 target AUC | B0 aIoU | B1 aIoU | M1 aIoU |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for mode in sorted({row["target_mode"] for row in base}):
        filters = {"target_mode": mode}
        values = [fmt_stats(method_stats(data, method, metric, filters)) for metric in ("target_auc", "scene_aiou") for method in ("B0", "B1", "M1")]
        lines.append(f"| {mode} | {len(select(base, filters))} | " + " | ".join(values) + " |")
    lines += ["", "Multi target AUC는 한 샘플 안의 모든 정답 물체 점을 합쳐 계산한다. "
              "따라서 두 정답 물체를 각각 잘 찾았는지 보장하지 않는다. 물체별 recall과 성공률은 다음 평가에서 보완해야 한다.", "",
              "### 유효 샘플과 mask 집계", "",
              "| 객체 수 / 배치 / target | 샘플 수 | target 점 수/샘플 | 비표적 지표 유효 샘플 | 빈 GT 샘플 | target union 빈 GT |",
              "|---|---:|---:|---:|---:|---:|"]
    groups = sorted({(row["n_objects"], row["layout"], row["target_mode"]) for row in base})
    for number, layout, mode in groups:
        rows = select(base, {"n_objects": number, "layout": layout, "target_mode": mode})
        point_counts = sorted({row["n_target_points"] for row in rows})
        lines.append(f"| {number} / {layout} / {mode} | {len(rows)} | {'/'.join(map(str,point_counts))} | "
                     f"{sum(row['non_target_point_positive_rate_n_valid'] for row in rows)} | "
                     f"{sum(row['gt_empty'] for row in rows)} | {sum(row['target_gt_empty'] for row in rows)} |")
    lines += ["", f"전체 test에서 target AUC 유효 샘플은 {sum(row['target_auc_n_valid'] for row in base)}/{len(base)}, "
              f"비표적 지표 유효 샘플은 {sum(row['non_target_point_positive_rate_n_valid'] for row in base)}/{len(base)}이다. "
              "GT를 0.5로 이진화한 뒤 양성 또는 음성 한쪽이 없으면 AUC는 정의하지 않는다. "
              "개별 target 물체의 positive-empty 횟수는 이 scalar 기록에 없으므로 위 target union 횟수와 혼동하지 않는다.", "",
              "## 4. 기존 LASO 성능 유지 여부", "",
              f"이 표의 aIoU는 **% 단위**, 변화는 **%p 단위**다. 같은 환경에서 재평가한 B0는 {b0:.4f}% "
              f"({data['baseline_laso']['n']} test pairs)였다. 보존 기준은 baseline−1%p인 {b0-1:.4f}% 이상으로 두었다.", "",
              "| 방법 / seed | 선택 step | LASO aIoU (%) | B0 대비 변화 (%p) | 1%p 이내 하락 |",
              "|---|---:|---:|---:|---|"]
    for method in ("B1", "M1"):
        for seed in config["seeds"]:
            result = data["results"][(method, seed)]
            value = result["laso"]["aIoU"]
            lines.append(f"| {method} / {seed} | {result['training']['best_step']} | {value:.4f} | {value-b0:+.4f} | {'충족' if value >= b0-1 else '미충족'} |")
        value = aggregation["laso"][method]
        passed = sum(data["results"][(method, seed)]["laso"]["aIoU"] >= b0-1 for seed in config["seeds"])
        lines.append(f"| {method} 평균 ± SD | — | {fmt_stats(value)} | {value['mean']-b0:+.4f} | {passed}/{len(config['seeds'])} seeds 충족 |")
    lines += ["", "LASO 유지 여부는 장면 AUC 개선과 별개다. 최종 방법으로 채택하기 전에 "
              "단일 물체 데이터 혼합, 학습량, anchor 강도를 validation 기준으로 다시 검토할 근거가 된다. "
              "현재 test를 보고 설정을 고르면 다음 결과는 새로운 독립 평가셋으로 확인해야 한다.", "",
              "## 5. M1−B1 paired 차이의 조건부 구간", "",
              f"동일 sample_id에서 학습 seed {config['seeds']}의 차이를 먼저 평균했다. "
              f"이후 같은 원본 조합의 2/4 objects·apart/touching을 묶은 family {len(families)}개를 "
              f"{aggregation['bootstrap'][0]['n_boot']:,}회 복원 추출했다. 각 family 안의 샘플을 함께 옮기고 "
              "유효 샘플 수를 보존해 전체 샘플 평균 차이의 2.5·97.5 percentile을 구했다.", "",
              "| 지표 | M1−B1 | 조건부 95% bootstrap 구간 | 유효 샘플 / family |",
              "|---|---:|---|---:|"]
    for row in aggregation["bootstrap"]:
        lines.append(f"| {METRIC_LABELS[row['metric']]} | {fmt(row['delta'])} | [{fmt(row['ci_low'])}, {fmt(row['ci_high'])}] | {row['n_samples']} / {row['n_families']} |")
    lines += ["", "이 구간은 **고정된 평가 family와 세 학습 결과에 조건부**다. 같은 물체가 여러 family에 반복되므로 "
              "서로 독립인 객체 표본의 신뢰구간이 아니다. 학습 seed 불확실성 전체를 반영하지 않으며, "
              "이 표로 일반적인 통계적 유의성이나 새로운 객체에 대한 개선을 주장하지 않는다.", "",
              "## 6. 이번 실험의 한계와 다음 행동", "",
              "- 원래 Affogato 전체 데이터를 내려받아 만든 generic-query 장면 benchmark가 아니다. "
              "이번에는 LASO와 category를 명시한 query를 사용했다.",
              "- LASO Seen checkpoint에서 시작해 decoder만 학습했다. Full unseen 재현, 원제안 scene 수치 재현, "
              "새 encoder 또는 grouping 방법의 효과는 검증하지 않았다.",
              "- Train/validation/test의 원본 object ID 중복은 protocol에서 검사했지만, "
              "사전학습 때 해당 물체를 보지 않았다는 뜻은 아니다.",
              "- 모든 scene을 2,048점으로 맞췄으므로 K=4는 물체당 점이 줄어든다. "
              "같은 점의 scale·위치를 나눈 추가 추론은 [정규화 진단](./normalization_diagnostic.md)에 기록했다. "
              "물체 수 사이의 sampling 효과는 별도 통제가 필요하다.",
              "- 낮은 aIoU와 높은 AUC는 함께 나타날 수 있다. 점수의 순위와 실제 threshold 영역을 함께 확인해야 한다.",
              "- M1의 최종 채택은 보류한다. B1 대비 anchor 효과, LASO 보존, 물체별 성공을 함께 만족하는지 확인한다. "
              "추가 원인 진단 결과는 별도 기록으로 관리한다.", "",
              "팀원에게 빠르게 공유할 내용은 [실측 공유 메모](./team_share_actual_results.md), "
              "실행 환경과 checkpoint 사용법은 [재실행 안내](./experiment_reproduction.md)에 있다.", "",
              "## 7. 파일과 재실행 정보", "",
              f"실험 폴더 절대 경로: [pilot_20261202]({run}).", "",
              "| 자료 | 위치 |", "|---|---|"]
    for path, label in ((run/"config.json", "실험 설정"), (run/"completed.json", "완료 기록"),
                        (run/"method_results.json", "방법별 결과"), (run/"B0_test_records.json", "B0 샘플별 결과"),
                        (run/"baseline_laso.json", "기존 LASO 재평가"), (run/"pilot_aggregate.json", "이 보고서의 집계와 bootstrap"),
                        (run/"figures_mean"/"scene_metrics.png", "3개 학습 seed 평균 조건별 그래프"),
                        (run/"figures_seed0"/"scene_000.png", "사전 고정 첫 장면 시각화"),
                        (ROOT/"experiments"/"run_pilot.py", "실험 실행 코드"),
                        (ROOT/"experiments"/"train_scene.py", "학습 코드"),
                        (ROOT/"experiments"/"scene_metrics.py", "평가 코드")):
        lines.append(f"| {label} | {link(path, path.name)} |")
    for method in ("B1", "M1"):
        for seed in config["seeds"]:
            directory = run / f"{method}_seed{seed}"
            lines.append(f"| {method} seed {seed} | {link(directory/'test_records.json','sample 결과')} · {link(directory/'best.pt','best checkpoint')} · {link(directory/'args.json','학습 설정')} |")
    command = ["\"$AFFORDANCE_PYTHON\"", "-m", "experiments.run_pilot", "--out", shlex.quote(str(config["out"]))]
    for key, flag in (("train_scenes", "--train-scenes"), ("val_scenes", "--val-scenes"), ("test_scenes", "--test-scenes"),
                      ("steps", "--steps"), ("batch_size", "--batch-size"), ("feature_batch_size", "--feature-batch-size"),
                      ("anchor_weight", "--anchor-weight"), ("data_seed", "--data-seed")):
        command += [flag, str(config[key])]
    command += ["--seeds"] + list(map(str, config["seeds"]))
    command_lines = [" ".join(command[:5])]
    command_lines += [" ".join(command[index:index+2]) for index in range(5, 21, 2)]
    command_lines += ["--seeds " + " ".join(map(str, config["seeds"]))]
    rendered_command = (" " + chr(92) + "\n  ").join(command_lines)
    lines += ["", "아래는 저장 config의 값을 모두 명시한 재실행 명령이다. "
              "완료된 결과를 덮어쓰지 않도록 재실행할 때는 `--out`에 새로운 디렉터리를 지정한다.", "", "```bash",
              f"cd {shlex.quote(str(ROOT))}", "source scripts/env.sh", rendered_command, "```", "",
              "`scripts/env.sh`가 GPU 2 UUID와 로컬 cache 경로, `LD_PRELOAD`를 설정한다. "
              "CPU 검사는 GPU를 숨긴 별도 process로 수행한다.", "", "```bash",
              'CUDA_VISIBLE_DEVICES="" "$AFFORDANCE_PYTHON" -m pytest experiments/test_scene_data.py experiments/test_scene_metrics.py experiments/test_train_scene.py -q', "```", "",
              f"별도 실행에서 확인된 CPU 테스트 통과 수: **{verified_tests}개**. "
              "이 요약 스크립트는 저장 파일 검증과 CPU bootstrap만 수행하며 모델이나 테스트를 다시 실행하지 않는다.", "",
              f"완료 기록의 학습·평가 구간 시간은 {data['complete']['elapsed_training_eval_s']:.1f}초, "
              f"기록된 peak GPU allocation은 {data['complete']['peak_memory_mib']:.1f} MiB다. "
              "시간에는 초기 다운로드·모델 로딩·feature/teacher cache 준비가 포함되지 않는다. "
              "메모리는 process의 PyTorch allocation 기록이며 장치 전체 사용량과 다르다.", "",
              "대표 조건별 그래프는 각 sample 지표를 3개 학습 seed에서 먼저 평균해 그린 것이다. "
              "예측 확률을 평균한 ensemble의 지표가 아니며, 그림의 n은 학습 반복 수가 아니라 유효 test 샘플 수다. "
              "정성 예시는 seed 0의 사전 고정 첫 장면을 연결했다.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT/"runs"/"pilot_20261202")
    parser.add_argument("--output", type=Path, default=ROOT/"doc"/"gpu2_pilot_results.md")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--verified-tests", type=int, default=17)
    parser.add_argument("--check-only", action="store_true", help="검증·집계만 수행하고 파일은 쓰지 않음")
    args = parser.parse_args()
    if args.bootstrap < 1 or args.verified_tests < 0:
        parser.error("bootstrap은 양수, verified-tests는 음수가 아닌 값이어야 합니다.")
    data = load_complete_run(args.run)
    aggregation = aggregate(data, args.bootstrap)
    output = args.output.resolve()
    report = render_report(data, aggregation, output, args.verified_tests)
    if not args.check_only:
        try:
            from .plot_scene_results import save_summary_plots
        except ImportError:
            from plot_scene_results import save_summary_plots
        averaged = seed_mean_records(data)
        save_summary_plots(averaged, data["run"]/"figures_mean")
        (data["run"]/"seed_mean_records.json").write_text(json.dumps(averaged, indent=2, allow_nan=False) + "\n")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(report)
        temporary.replace(output)
        (data["run"]/"pilot_aggregate.json").write_text(json.dumps(aggregation, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"checked": True, "written": not args.check_only, "output": str(output),
                      "training_runs": len(data["results"]), "test_samples": len(data["records"][("B0", None)]),
                      "bootstrap": aggregation["bootstrap"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
