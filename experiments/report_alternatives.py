"""완료된 대안 실험을 읽어 한국어 결과 문서와 비교 그림을 만든다. GPU는 사용하지 않는다."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path

import numpy as np

try:
    from .summarize_pilot import stats, finite, fmt, fmt_stats
except ImportError:
    from summarize_pilot import stats, finite, fmt, fmt_stats


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("B0", "B1", "M1", "replay_gt", "replay_anchor", "replay_distill", "interpolate", "scene_residual")
DESCRIPTIONS = {
    "B0": "추가 학습 없는 기존 LASO Seen checkpoint",
    "B1": "이전 실험의 장면 GT 추가 학습 checkpoint",
    "M1": "이전 실험의 장면 GT + target-only anchor checkpoint",
    "replay_gt": "장면 GT + 단일 물체 replay GT",
    "replay_anchor": "장면 GT + target anchor + 단일 물체 replay GT",
    "replay_distill": "장면 GT + target anchor + 단일 물체 B0 soft 예측 distillation",
    "interpolate": "B0와 기존 B1/M1 decoder 가중치의 선형 보간",
    "scene_residual": "장면 전용 residual adapter. 단일 물체는 명시적으로 동결 B0 경로를 사용",
}


def read(path):
    return json.loads(Path(path).read_text())


def scalar_mean(rows, key):
    values = [row[key] for row in rows if finite(row.get(key))]
    return float(np.mean(values)) if values else None


def load_run(run):
    run = Path(run).resolve()
    if not (run / "completed.json").is_file():
        raise RuntimeError("completed.json이 없어 최종 보고서를 생성하지 않습니다.")
    completed, config = read(run/"completed.json"), read(run/"config.json")
    locked, results = read(run/"locked_selection.json"), read(run/"test_results.json")
    expected = {(method, seed) for method in METHODS if method != "B0" for seed in config["seeds"]} | {("B0", None)}
    result_map = {(row["method"], row["seed"]): row for row in results}
    if len(results) != len(expected) or set(result_map) != expected or completed["results"] != len(expected):
        raise ValueError("완료된 방법·seed 결과가 설정과 일치하지 않습니다.")
    selected = {(row["method"], row["seed"]): row for row in locked["rows"]}
    if set(selected) != expected:
        raise ValueError("잠근 validation 선택과 test 방법이 다릅니다.")
    records = {}
    for method, seed in expected:
        directory = run / (method if seed is None else f"{method}_seed{seed}")
        rows = read(directory/"test_records.json")
        ids = [row["sample_id"] for row in rows]
        if not rows or len(ids) != len(set(ids)):
            raise ValueError("빈 test 또는 중복 sample ID")
        if any(row["method"] != method or row["seed"] != seed for row in rows):
            raise ValueError("경로와 record의 method/seed가 다릅니다.")
        records[(method, seed)] = rows
    baseline = {row["sample_id"]: row for row in records[("B0", None)]}
    for key, rows in records.items():
        if {row["sample_id"] for row in rows} != set(baseline):
            raise ValueError(f"paired test ID 불일치: {key}")
        for row in rows:
            for field in ("family_id", "n_objects", "layout", "target_mode", "object_ids"):
                if row[field] != baseline[row["sample_id"]][field]:
                    raise ValueError(f"paired metadata 불일치: {key}/{field}")
    replay_audit = read(run/"replay_audit.json")
    if replay_audit.get("question") == "Question0":
        raise ValueError("Question0 replay 결과는 학습·평가 query 분리 수정 전 실행이므로 보고하지 않습니다.")
    return dict(run=run, config=config, completed=completed, locked=locked, results=result_map,
                selected=selected, records=records, split=read(run/"split_audit.json"),
                replay=replay_audit)


def method_stats(data, method, metric, filters=None, scale=1):
    seeds = [None] if method == "B0" else data["config"]["seeds"]
    values = []
    for seed in seeds:
        if metric == "laso_aiou":
            value = data["results"][(method, seed)]["laso"]["aIoU"]
        else:
            rows = [row for row in data["records"][(method, seed)]
                    if all(row.get(key) == value for key, value in (filters or {}).items())]
            value = scalar_mean(rows, metric)
        values.append(value*scale if value is not None else None)
    return stats(values)


def paired_bootstrap(data, method, metric, n_boot=5000):
    """B0 차이를 seed 안에서 계산한 뒤 sample별 평균하고 family 단위 재표집한다."""
    seeds = data["config"]["seeds"]
    lookup = {seed: {row["sample_id"]: row for row in data["records"][(method, seed)]} for seed in seeds}
    grouped = defaultdict(list)
    seed_deltas = {seed: [] for seed in seeds}
    for base in data["records"][("B0", None)]:
        values = []
        for seed in seeds:
            candidate = lookup[seed][base["sample_id"]].get(metric)
            if finite(candidate) and finite(base.get(metric)):
                difference = candidate-base[metric]
                values.append(difference)
                seed_deltas[seed].append(difference)
        if len(values) == len(seeds):
            grouped[base["family_id"]].append(float(np.mean(values)))
    if not grouped:
        return dict(method=method, metric=metric, delta=None, ci_low=None, ci_high=None,
                    n_families=0, n_samples=0, seed_deltas={})
    keys = sorted(grouped)
    sums = np.array([sum(grouped[key]) for key in keys])
    counts = np.array([len(grouped[key]) for key in keys])
    indices = np.random.default_rng(20261202).integers(0, len(keys), (n_boot, len(keys)))
    bootstrap = sums[indices].sum(axis=1)/counts[indices].sum(axis=1)
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return dict(method=method, metric=metric, delta=float(sums.sum()/counts.sum()),
                ci_low=float(low), ci_high=float(high), n_families=len(keys),
                n_samples=int(counts.sum()), n_boot=n_boot,
                seed_deltas={str(seed): float(np.mean(values)) for seed, values in seed_deltas.items()})


def aggregate(data):
    table = {}
    baseline = data["results"][("B0", None)]["laso"]["aIoU"]
    for method in METHODS:
        table[method] = {metric: method_stats(data, method, metric, scale=scale) for metric, scale in
                         (("target_auc", 1), ("scene_auc", 1), ("scene_aiou", 100),
                          ("non_target_point_positive_rate", 100), ("laso_aiou", 1))}
        seeds = [None] if method == "B0" else data["config"]["seeds"]
        table[method]["retention_pass"] = sum(data["results"][(method, seed)]["laso"]["aIoU"] >= baseline-1 for seed in seeds)
        table[method]["n_seeds"] = len(seeds)
        table[method]["laso_delta_pp"] = table[method]["laso_aiou"]["mean"]-baseline
    priority = data["locked"]["validation_priority"]
    unified = next((entry[0] for entry in priority if entry[0] != "scene_residual"), None)
    contrasts = []
    for method in ([unified] if unified else []) + ["scene_residual"]:
        for metric in ("target_auc", "scene_aiou"):
            contrasts.append(paired_bootstrap(data, method, metric))
    return dict(table=table, validation_selected_unified=unified, paired=contrasts)


def save_plot(data, summary, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        from .plot_scene_results import _font
    except ImportError:
        from plot_scene_results import _font
    korean = _font()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)
    baseline = summary["table"]["B0"]["laso_aiou"]["mean"]
    for index, method in enumerate(METHODS):
        row = summary["table"][method]
        y = row["laso_aiou"]
        for ax, metric in zip(axes, ("scene_auc", "scene_aiou")):
            x = row[metric]
            ax.errorbar(x["mean"], y["mean"], xerr=x["sd"] or 0, yerr=y["sd"] or 0,
                        marker="D" if method == "scene_residual" else "o", linestyle="none",
                        capsize=3, markersize=7, color=plt.get_cmap("tab10")(index), label=method)
    for ax in axes:
        ax.axhline(baseline-1, color="gray", linestyle="--", linewidth=1,
                   label="LASO 보존 기준" if korean else "LASO retention threshold")
        ax.set_ylabel("LASO aIoU (%)")
        ax.grid(alpha=0.25)
    axes[0].set_xlabel("장면 AUC" if korean else "Scene AUC")
    axes[1].set_xlabel("장면 aIoU (%)" if korean else "Scene aIoU (%)")
    axes[0].set_title("장면 순위 성능과 기존 능력" if korean else "Scene ranking and retention")
    axes[1].set_title("장면 영역 겹침과 기존 능력" if korean else "Scene overlap and retention")
    axes[1].legend(fontsize=8, loc="best")
    fig.suptitle("대안 비교: 학습 seed 평균 ± 표본 SD" if korean else "Alternatives: training-seed mean ± sample SD")
    directory.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(directory/f"alternatives_tradeoff.{suffix}", dpi=180)
    plt.close(fig)


def render(data, summary, output):
    run, config = data["run"], data["config"]
    baseline = data["records"][("B0", None)]
    def link(path, label):
        return f"[{label}]({os.path.relpath(path, output.parent)})"
    unified = summary["validation_selected_unified"]
    table = summary["table"]
    base_laso = table["B0"]["laso_aiou"]["mean"]
    lines = ["# 기존 능력 보존을 위한 대안 실험 결과", "", "작성일: 2026-12-02", "",
             "GPU 2번에서 새 방법 4개를 각각 3개 seed로 학습하고, 가중치 보간과 기존 비교군을 포함해 총 8개 방법을 비교했다. "
             "Checkpoint와 후보 순위는 새 합성 test 평가 전에 validation으로 고정했다.", "",
             "## 1. 먼저 읽을 판단", "",
             (f"Validation 우선순위에서 외부 routing이 없는 최상위 방법은 **{unified}**다. "
              f"새 장면 test의 target AUC는 {fmt_stats(table[unified]['target_auc'])}, "
              f"장면 aIoU는 {fmt_stats(table[unified]['scene_aiou'],3)}%, "
              f"LASO aIoU는 {fmt_stats(table[unified]['laso_aiou'],3)}%였다. "
              f"Test에서 baseline−1%p 조건을 충족한 seed는 {table[unified]['retention_pass']}/{table[unified]['n_seeds']}개다."
              if unified else "모든 seed에서 validation 보존 조건을 만족한 unified 대안은 없다. 현재 결과만으로 통합 방법을 확정하지 않는다."), "",
             "`scene_residual`은 장면에 residual adapter를 쓰고 단일 물체 LASO 평가에는 동결 B0를 직접 쓴다. "
             "LASO 수치는 가중치가 동결된 단일 입력 경로에서 측정했다. 실제 사용 시 입력 종류에 맞는 경로를 지정해야 한다.", "",
             "## 2. 전체 8개 방법 비교", "",
             "AUC는 0~1, scene aIoU·비표적 양성 점 비율·LASO aIoU는 %다. "
             "`평균 ± SD`는 각 seed의 샘플 평균에 대한 학습 seed 간 표본 표준편차(ddof=1)다. "
             "B0는 한 번 평가했으며 반복 seed로 복제하지 않았다. 비표적이 없는 scene은 비표적 지표에서 제외한다.", "",
             "| 방법 | Target AUC | Scene AUC | Scene aIoU (%) | 비표적 양성 점 (%) | LASO aIoU (%) | LASO 변화 (%p) | 보존 충족 seeds |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        row = table[method]
        cells = [fmt_stats(row[key], 4 if key.endswith("auc") else 3) for key in
                 ("target_auc", "scene_auc", "scene_aiou", "non_target_point_positive_rate", "laso_aiou")]
        lines.append(f"| {method} | " + " | ".join(cells) + f" | {row['laso_delta_pp']:+.3f} | {row['retention_pass']}/{row['n_seeds']} |")
    lines += ["", f"보고용 LASO 보존 기준은 같은 실행의 B0 test {base_laso:.4f}%에서 1%p 낮은 {base_laso-1:.4f}%다. "
              f"Checkpoint를 고를 때 사용한 기준은 **validation** aIoU {data['locked']['val_laso_min_aiou']:.4f}%다. "
              "둘은 서로 다른 split의 값이며 혼용하지 않는다.", "",
              "![대안별 장면 성능과 LASO 보존 비교](" + os.path.relpath(run/"figures"/"alternatives_tradeoff.png", output.parent) + ")", "",
              "그림의 오차 막대는 학습 seed 간 SD다. Residual의 단일 물체 값이 B0와 같은 것은 routing 설계의 결과다.", "",
              "## 3. 실제 비교한 수정과 탐색 범위", "", "| 방법 | 수정 내용 |", "|---|---|"]
    lines += [f"| {method} | {DESCRIPTIONS[method]} |" for method in METHODS]
    lines += ["", f"새로 학습한 네 방법은 seed {config['seeds']}에서 run당 {config['steps']} steps, "
              f"scene batch {config['batch_size']}로 비교했다. Replay 방법은 같은 step마다 단일 물체 batch "
              f"{config['batch_size']}를 추가하므로 scene-only보다 데이터 노출과 계산량이 크다. "
              "동일 optimizer step 수가 동일 계산량을 뜻하지 않는다.", "",
              f"Validation 후보 step은 {config['validation_steps']}다. Epoch 수를 맞춘 비교가 아니라 step budget 비교다. "
              f"보간은 기존 B1/M1 부모별 fraction {config['interpolation_fractions']}를 탐색했다. "
              "기존 B1/M1은 앞선 실험의 선택 checkpoint를 그대로 재평가했고, 새로운 방법은 보존 제약까지 사용해 고르므로 "
              "탐색량과 선택 규칙이 완전히 같지 않다.", "",
              f"Replay는 공식 train에서 {data['replay']['selected_pairs']} pairs / "
              f"{data['replay']['selected_unique_objects']}개 고유 물체를 선택했다. "
              f"물체당 최대 {data['replay']['actual_max_per_object']}개, "
              f"{len(data['replay']['strata'])}개 class-affordance strata를 균형 있게 추출했다. "
              f"Query 선택 정책은 replay audit의 `{data['replay'].get('question', 'audit 확인 필요')}`다. "
              "이번 실행의 768개 예제는 모두 Question1을 사용했다. 초기 실행에서 평가용 Question0을 사용한 것을 발견해 "
              "최종 평가 전에 중단했고, 학습용 문구로 바꿔 전체 비교를 다시 실행했다. "
              "원본 train 빈도에 비례하는 subset은 아니다.", "",
              "### Test를 열기 전에 잠근 validation 우선순위", "",
              "보존 기준을 만족한 candidate 중 scene validation aIoU가 가장 높은 것을 선택했다. "
              "만족 candidate가 전혀 없는 run은 unconstrained 선택임을 validation_eligible=False로 기록했다. "
              "방법 우선순위에는 모든 seed에서 보존 조건을 통과한 새로운 대안만 들어간다.", "",
              "| 잠근 순위 | 방법 | 평균 scene validation aIoU (%) |", "|---:|---|---:|"]
    for index, (method, value) in enumerate(data["locked"]["validation_priority"], 1):
        lines.append(f"| {index} | {method} | {100*value:.4f} |")
    lines += ["", "| 방법 / seed | 선택 step 또는 보간 | Validation 보존 충족 |", "|---|---|---|"]
    for method in METHODS:
        for seed in ([None] if method == "B0" else config["seeds"]):
            row = data["selected"][(method, seed)]
            detail = str(row.get("step", "기존 checkpoint"))
            if "fraction" in row:
                detail = f"{row['parent']} × {row['fraction']}"
            lines.append(f"| {method} / {seed if seed is not None else '단일'} | {detail} | {'충족' if row['validation_eligible'] else '미충족'} |")
    lines += ["", "## 4. 같은 새 장면에서 조건별 비교", "",
              "모든 기존·새 방법을 동일한 새 test scene에 평가했다. 각 셀은 seed 평균 ± SD다.", "",
              "| 조건 | 방법 | 샘플 수 | Target AUC | Scene aIoU (%) | 비표적 양성 점 (%) |",
              "|---|---|---:|---:|---:|---:|"]
    for number, layout in sorted({(row["n_objects"], row["layout"]) for row in baseline}):
        filters = {"n_objects": number, "layout": layout}
        count = sum(all(row[key] == value for key, value in filters.items()) for row in baseline)
        for method in METHODS:
            cells = [fmt_stats(method_stats(data, method, metric, filters, scale), 4 if scale == 1 else 3)
                     for metric, scale in (("target_auc",1), ("scene_aiou",100), ("non_target_point_positive_rate",100))]
            lines.append(f"| {number} / {layout} | {method} | {count} | " + " | ".join(cells) + " |")
    lines += ["", "## 5. B0 대비 paired 차이", "",
              "통합 후보는 잠근 validation 순위로 정했으며, 아래 test 수치로 후보를 바꾸지 않는다. "
              "같은 sample의 seed 차이를 평균한 뒤 family 단위로 5,000회 재표집했다. "
              "각 family의 유효 sample 합과 개수를 함께 재표집해 샘플 평균을 유지했다.", "",
              "| 방법 | 지표 | 평균 차이 | 조건부 95% 구간 | seed별 차이 | samples / families |",
              "|---|---|---:|---|---|---:|"]
    for row in summary["paired"]:
        scale = 100 if row["metric"] == "scene_aiou" else 1
        label = "Scene aIoU (%p)" if scale == 100 else "Target AUC"
        changes = ", ".join(f"{seed}: {value*scale:+.4f}" for seed, value in row["seed_deltas"].items())
        lines.append(f"| {row['method']} | {label} | {row['delta']*scale:+.4f} | "
                     f"[{row['ci_low']*scale:+.4f}, {row['ci_high']*scale:+.4f}] | {changes} | {row['n_samples']} / {row['n_families']} |")
    lines += ["", "이 구간은 원본 물체를 일부 공유하는 합성 장면 family와 이번 학습 결과에 조건부다.", ""]
    inspection = run / "object_inspection/summary.json"
    if inspection.is_file():
        object_summary = read(inspection)
        lines += ["## 6. 여러 정답 물체에서 부위를 얼마나 찾았는가", "",
                  "정답 물체 384건 중 GT 양성점과 음성점이 있는 382건에서 물체별 AUC를 계산했다. "
                  "여러 target이 있는 장면 128개 중 모든 target에 양성점이 남은 126개에서, 각 물체의 정답 점을 "
                  "적어도 하나씩 0.5 초과 점수로 찾은 장면 비율을 확인했다. 학습한 방법은 3개 seed 평균이다.", "",
                  "| 방법 | 물체별 AUC | 정답 점 평균 recall (%) | 모든 target에서 정답 점을 찾은 장면 (%) |",
                  "|---|---:|---:|---:|"]
        for row in object_summary["summary"]:
            if row["n_objects"] is None and row["layout"] is None:
                lines.append(f"| {row['method']} | {row['object_auc_mean']:.4f} | "
                             f"{100*row['object_positive_recall_mean']:.2f} | "
                             f"{100*row['multi_target_all_have_gt_hit_mean']:.2f} |")
        lines += ["", "이 결과는 0.5 기준에서 실제로 활성화된 정답 점이 얼마나 있는지 보여준다. "
                  "Replay distillation은 기존 모델보다 개선됐지만, 복수 target을 전부 찾는 비율은 여전히 낮다.", "",
                  link(inspection, "물체별 집계와 정의") + " · " +
                  link(inspection.parent / "test-000000_k2_touching.png", "2개 물체 예측 비교") + " · " +
                  link(inspection.parent / "test-000000_k4_touching.png", "4개 물체 예측 비교"), ""]
    lines += ["## 7. 해석 범위와 다음 방향", "",
              "새 합성 scene test는 이전 합성 test에 사용한 원본 object와 분리하도록 만들고 audit를 저장했다. "
              "그러나 같은 LASO 원천 데이터의 부분집합이며, 공식 LASO test는 앞선 실험에서 이미 평가한 split을 다시 사용했다. "
              "독립된 새 데이터셋 전체에서 검증한 결과가 아니다. 원본 ID와 좌표 중복에 대한 검사 범위는 split audit를 함께 확인한다.", "",
              "- Category를 명시한 LASO query와 합성 장면 pilot이다. 원제안 Affogato의 일반 행동 query "
              "benchmark 재현이나 0.69 목표 달성으로 바꾸어 주장하지 않는다.",
              "- Full unseen, 새로운 encoder, 실제 실내 scan, 입력 종류를 자동 판단하는 routing은 검증하지 않았다.",
              "- Residual 방식의 이득은 장면 경로에서 판단하고, LASO 보존은 별도 base 경로 유지라는 설계 조건으로 설명한다.",
              (f"- 다음 통합 후보는 validation으로 고른 {unified}를 유지한다. Test에서 보존이 실패한 seed가 있다면 "
               "성공으로 평균 처리하지 않고 학습 데이터 혼합량·loss weight를 새 validation 계획으로 검토한다."
               if unified else "- 통합 후보를 확정하지 않는다. 보존과 장면 개선을 동시에 만족하도록 replay·학습량의 validation 계획을 다시 세운다."),
              "- 추가 하이퍼파라미터를 현재 test 결과에 맞추면 이 test는 개발 자료가 된다. "
              "후속 결론은 별도의 평가 대상으로 확인해야 한다.", "",
              "## 8. 재현 자료", "", f"실험 폴더는 [{run.name}]({run})에 있다.", "",
              "| 자료 | 경로 |", "|---|---|"]
    for name, label in (("config.json","실행 설정"), ("locked_selection.json","Test 전 validation 선택"),
                        ("test_results.json","전체 결과"), ("split_audit.json","새 합성 test 분리 검사"),
                        ("replay_audit.json","Replay 선택 목록"), ("completed.json","완료 기록"),
                        ("report_aggregate.json","보고서 집계와 paired 구간"),
                        ("figures/alternatives_tradeoff.pdf","비교 그림 PDF")):
        lines.append(f"| {label} | {link(run/name,name)} |")
    if (run/"pointcloud_overlap_audit.json").is_file():
        lines.append("| 이전 평가와 점 순서에 관계없는 정확한 좌표 중복 검사 | " +
                     link(run/"pointcloud_overlap_audit.json", "pointcloud_overlap_audit.json") + " |")
    if unified:
        selected_run = max((row for (method, _), row in data["selected"].items()
                            if method == unified and row["validation_eligible"]),
                           key=lambda row: (row["scene"]["scene_aiou"], -row["seed"]))
        lines.append(f"| 해당 방법에서 validation이 가장 높은 seed {selected_run['seed']}의 decoder | " +
                     link(Path(selected_run["checkpoint"]), "selected.pt") + " |")
    for method in METHODS:
        for seed in ([None] if method == "B0" else config["seeds"]):
            directory = run/(method if seed is None else f"{method}_seed{seed}")
            lines.append(f"| {directory.name} 샘플 결과 | {link(directory/'test_records.json','test_records.json')} |")
    lines += ["", "저장 config에 대응하는 명령이다. 새로 실행할 때 `--out`은 아직 없는 경로로 바꾼다.", "", "```bash",
              f"cd {ROOT}", "source scripts/env.sh",
              '"$AFFORDANCE_PYTHON" -m experiments.run_alternatives '
              f"--out {config['out']} --prior-run {config['prior_run']} --steps {config['steps']} "
              f"--replay-size {config['replay_size']} --seeds " + " ".join(map(str,config['seeds'])), "```", "",
              f"새 학습 {data['completed']['training_runs']}회, 전체 평가 결과 {data['completed']['results']}개, "
              f"실행 구간 {data['completed']['elapsed_seconds']:.1f}초, peak PyTorch allocation {data['completed']['peak_mib']:.1f} MiB. "
              "시간은 이 대안 스크립트 내부의 cache 준비·학습·평가를 포함하지만 최초 자산 다운로드 시간은 포함하지 않는다.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT/"runs/alternatives_20261202_clean")
    parser.add_argument("--output", type=Path, default=ROOT/"doc/alternative_method_results.md")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    data = load_run(args.run)
    summary = aggregate(data)
    text = render(data, summary, args.output.resolve())
    if not args.check_only:
        save_plot(data, summary, data["run"]/"figures")
        (data["run"]/"report_aggregate.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix+".tmp")
        temporary.write_text(text)
        temporary.replace(args.output)
    print(json.dumps({"checked": True, "written": not args.check_only,
                      "validation_selected_unified": summary["validation_selected_unified"],
                      "results": len(data["results"]), "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
