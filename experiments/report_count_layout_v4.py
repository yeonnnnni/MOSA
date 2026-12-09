"""완료된 count/layout 평가를 정리한다. Test 점수로 모델을 선택하거나 순위를 정하지 않는다."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def collect(root):
    import numpy as np
    cohorts, excluded = defaultdict(list), []
    for path in sorted(Path(root).rglob("results.json")):
        value = json.loads(path.read_text())
        if "full_evaluation" not in value or "by_condition" not in value:
            continue
        if not value.get("done") or not value.get("finished") or not value.get("full_evaluation"):
            excluded.append((str(path.parent), "부분 평가 또는 미완료"))
            continue
        if value.get("selection_uses_test") is not False or value.get("training_run") is not False:
            raise ValueError(f"평가/선택 계약 불일치: {path}")
        if value["n_samples"] != value["manifest_total_samples"] or value["overall"]["n"] != value["n_samples"]:
            raise ValueError(f"전체 표본 수 불일치: {path}")
        metrics = path.parent/"sample_metrics.npz"
        if digest(metrics) != value["metrics_sha256"]:
            raise ValueError(f"metric 파일 변경: {metrics}")
        with np.load(metrics, allow_pickle=False) as data:
            if len(data["sample_ids"]) != value["n_samples"] or len(set(data["sample_ids"])) != value["n_samples"]:
                raise ValueError(f"표본 ID 중복/개수 불일치: {path}")
            ids_hash = hashlib.sha256("\n".join(data["sample_ids"]).encode()).hexdigest()
            if ids_hash != value["sample_ids_sha256"]:
                raise ValueError(f"표본 ID 순서 변경: {path}")
            if not np.isfinite(data["metrics"]).all() or not np.isfinite(data["target_crop_metrics"]).all():
                raise ValueError(f"비유한 metric: {path}")
        value["result_path"] = str(path)
        value["display_label"] = value.get("label") or path.parent.name
        cohorts[(value["setting"], value["manifest_sha256"], value["sample_ids_sha256"])].append(value)
    return cohorts, excluded


def render(root):
    cohorts, excluded = collect(root)
    lines = ["# 물체 수·순서·배치 추가 평가", "",
             "기존 E의 정의와 checkpoint는 유지한다. 아래 추가 학습 조건은 E 구조의 학습 분포 ablation이다.", "",
             "전체 Test에서 추출한 paired subset의 결과이며, 기존 전체 Test 14,496개 수치와 직접 합치지 않는다. "
             "모델은 validation으로 고정하고 이 표의 Test 값으로 다시 선택하지 않는다.", "",
             "원본 annotation을 공유하는 조건들은 독립 표본이 아니다. 같은 manifest·표본 순서를 가진 결과끼리만 한 표에 묶었다.", ""]
    if not cohorts:
        lines += ["아직 전체 완료된 평가가 없다.", ""]
    for (setting, manifest_sha, _), rows in sorted(cohorts.items()):
        lines += [f"## {setting}: {Path(rows[0]['manifest']).name}", "",
                  f"- 평가 표본: {rows[0]['n_samples']:,}개", f"- Manifest SHA256: `{manifest_sha}`", "",
                  "| 조건 | 전체 aIoU | AUC | SIM | MAE | 대상 crop aIoU | 방해 물체 활성점 비율 | 대상 affordance recall |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            m,d=r["overall"],r["diagnostics"]
            lines.append(f"| {r['display_label']} | {m['aIoU']:.4f} | {m['AUC']:.4f} | {m['SIM']:.4f} | {m['MAE']:.5f} | "
                         f"{r['target_crop']['aIoU']:.4f} | {100*d['distractor_active_fraction']:.3f}% | {100*d['target_affordance_recall']:.3f}% |")
        for field, title in (("by_n_objects", "물체 수별"), ("by_layout", "배치별"),
                             ("by_permutation", "순서별"), ("by_target_slot", "대상 위치별"),
                             ("by_heldout", "heldout 여부별")):
            keys = sorted({key for r in rows for key in r[field]})
            lines += ["", f"### {title} aIoU", "", "| 조건 | "+" | ".join(keys)+" |",
                      "|---|"+"---:|"*len(keys)]
            for r in rows:
                lines.append("| "+r["display_label"]+" | "+" | ".join(
                    f"{r[field][key]['overall']['aIoU']:.4f}" if key in r[field] else "—" for key in keys)+" |")
        lines += ["", "### 세부 조건 aIoU", "",
                  "조건 이름은 suite | 물체 수 | 배치 | 순서 | 간격 순서다. 단일 평균은 조건 구성의 영향을 받으므로 세부 표를 함께 해석한다.", "",
                  "| 조건 | 세부 조건 | n | aIoU | 대상 crop aIoU |", "|---|---|---:|---:|---:|"]
        for r in rows:
            for key, entry in r["by_condition"].items():
                display = key.replace("|", " / ")
                lines.append(f"| {r['display_label']} | {display} | {entry['overall']['n']} | {entry['overall']['aIoU']:.4f} | {entry['target_crop']['aIoU']:.4f} |")
        lines += ["", "### 실행 기록", "", "시간은 cache 추출을 제외한 평가 루프 및 전체 실행 기록이며, 반복 latency benchmark가 아니다.", "",
                  "| 조건 | 선택 epoch | 평가 루프(초) | 전체(초) | peak allocated(GiB) | GPU |", "|---|---:|---:|---:|---:|---|"]
        for r in rows:
            lines.append(f"| {r['display_label']} | {r['selected_epoch']} | {r['inference_seconds']:.2f} | {r['elapsed_seconds']:.2f} | {r['peak_gpu_memory_gib']:.3f} | {r['gpu']} |")
        lines += ["", "결과 출처:", ""]
        for r in rows:
            lines.append(f"- {r['display_label']}: `{r['result_path']}`; checkpoint SHA256 `{r['checkpoint_sha256']}`")
        lines.append("")
    lines += ["## 지표 해석", "",
              "- aIoU/AUC/SIM은 %이고 MAE는 0~1이다. 각 조건의 표본 평균을 사용한다.",
              "- 대상 crop은 전체 장면 예측 후 GT 경계 안의 점만 채점한 진단이다. GT로 물체를 분리해서 추론한 방법이 아니다.",
              "- 방해 물체 활성점 비율은 방해 물체의 모든 점 중 예측 확률≥0.5인 점의 비율이다.",
              "- 대상 affordance recall은 대상 물체의 GT≥0.5인 기능 부위 중 예측≥0.5인 점의 비율이다. 물체 전체 recall이 아니다.",
              "- 물체 수나 배치를 바꾸면 장면 정규화에 따른 물체 크기도 달라진다. 크기 변화와 분리된 순수 count 효과로 단정하지 않는다.",
              "- 단일 seed 결과이며, 미세한 차이를 통계적 유의성으로 해석하지 않는다.", ""]
    if excluded:
        lines += ["## 정량 표에서 제외된 실행", ""]
        lines += [f"- `{path}`: {reason}" for path,reason in excluded]
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args(argv)
    output=args.out or args.root/"newreport.md"
    output.parent.mkdir(parents=True,exist_ok=True)
    temp=output.with_name(output.name+".tmp")
    temp.write_text(render(args.root),encoding="utf-8")
    temp.replace(output)
    print(str(output))


if __name__=="__main__":
    main()
