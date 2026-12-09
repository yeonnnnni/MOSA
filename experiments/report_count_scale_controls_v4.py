"""4·5·6개 크기 대조군의 완료 결과를 검증하고 한국어 보고서와 그림을 만든다."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.evaluate_scene_v3_test import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = {}
    audit = {}
    checked_checkpoints = set()
    for setting in ("seen", "unseen"):
        directory = args.root / setting
        result = json.loads((directory / "results.json").read_text())
        if not result["done"] or result["smoke"] or not result["full_selected_subset"]:
            raise ValueError("완료된 정식 subset만 보고함")
        if result["training"] or result["selection_uses_test"]:
            raise ValueError("고정 평가 조건이 아님")
        if result["counts"] != [4, 5, 6] or result["n_samples"] != 5094:
            raise ValueError("고정 count 대조군 표본 수가 다름")
        if result["metrics_sha256"] != digest(directory / "sample_metrics.npz"):
            raise ValueError("지표 SHA256 불일치")
        if result["protocol_sha256"] != digest(directory / "protocol.json"):
            raise ValueError("평가 protocol SHA256 불일치")
        protocol = json.loads((directory / "protocol.json").read_text())
        for info in protocol["checkpoint_info"].values():
            for prefix in ("", "source_"):
                pair = (info[prefix+"checkpoint"], info[prefix+"checkpoint_sha256"])
                if pair not in checked_checkpoints:
                    if digest(pair[0]) != pair[1]:
                        raise ValueError("고정 checkpoint SHA256 불일치")
                    checked_checkpoints.add(pair)
        if len({i["source_checkpoint_sha256"] for i in protocol["checkpoint_info"].values()}) != 1:
            raise ValueError("A/C/E PartField source가 다름")
        audit[setting] = dict(training=False, selection_uses_test=False,
            checkpoint_info=protocol["checkpoint_info"],
            protocol_sha256=result["protocol_sha256"], metrics_sha256=result["metrics_sha256"],
            source_checkpoint_verified=True,
            n_samples=result["n_samples"], n_annotations=result["n_annotations"], n_shapes=result["n_shapes"])
        results[setting] = result
    args.out.mkdir(parents=True, exist_ok=True)
    from matplotlib import pyplot as plt, font_manager
    font = next((f.name for f in font_manager.fontManager.ttflist if f.name in
                 ("Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic")), None)
    if font:
        plt.rcParams["font.family"] = font
    plt.rcParams["axes.unicode_minus"] = False
    views = ("isolated", "centered", "matched", "target")
    labels = ("일반 단독", "축소 단독", "축소+위치", "장면 대상점")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True, constrained_layout=True)
    for row, setting in enumerate(("seen", "unseen")):
        for col, count in enumerate((4, 5, 6)):
            axis = axes[row, col]
            for name, color in (("A", "#777777"), ("C", "#377eb8"), ("E", "#e1812c")):
                ys = [results[setting]["models"][name][v]["groups"][f"n{count}"]["aIoU"] for v in views]
                axis.plot(range(4), ys, marker="o", color=color, label=name)
            axis.set_title(f"{setting.capitalize()} · {count}개 장면의 대상 물체")
            axis.set_xticks(range(4), labels)
            axis.grid(axis="y", alpha=.25)
            axis.set_ylim(bottom=0)
            if col == 0:
                axis.set_ylabel("대상 2,048점 aIoU (%)")
    axes[0, 0].legend(title="고정 모델")
    fig.suptitle("같은 대상 물체의 크기·위치·주변 물체 변화에 따른 성능", fontsize=17)
    fig.savefig(args.out / "count_scale_controls.png", dpi=180)
    fig.savefig(args.out / "count_scale_controls.pdf")
    plt.close(fig)
    lines = ["# 4·5·6개 장면의 크기·위치 대조군", "",
             "E는 기존 Ours로 고정했다. A는 단일 물체 baseline, C는 local 없는 2·3개 장면 추가 학습 모델이다.",
             "GT 경계로 만든 단독 입력은 원인 진단용이며 Ours의 실제 입력 조건이 아니다.", "",
             "![크기·위치 대조군](count_scale_controls.png)", "",
             "## 비교 조건", "",
             "원본 Test 형상 240개·annotation 566개에 4·5·6개 물체 × 3간격을 대응시킨 5,094개 조건이다. 기존 전체 Test 14,496개 평균과 직접 합치지 않는다.",
             "일반 단독 → 축소 단독 → 축소+위치 단독 → 전체 장면 속 대상점 순서로 같은 대상 2,048점과 soft GT를 채점한다.",
             "장면 전체 열은 주변 물체 점도 포함하므로 채점할 점 집합이 다르다. 그림에는 대상점 네 조건만 표시했다.", "",
             "| 설정 | 장면 물체 수 | 모델 | 일반 단독 | 축소 단독 | 축소+위치 단독 | 장면 대상점 | 장면 전체 |",
             "|---|---:|---|---:|---:|---:|---:|---:|"]
    for setting, result in results.items():
        for count in result["counts"]:
            for name in ("A", "C", "E"):
                values = [result["models"][name][v]["groups"][f"n{count}"]["aIoU"] for v in (*views, "scene")]
                lines.append(f"| {setting.capitalize()} | {count} | {name} | " + " | ".join(f"{v:.2f}" for v in values) + " |")
    lines += ["", "## Baseline A의 대응 변화", "",
              "단위는 %p이며 같은 대상점만 비교한다. 마지막 차이에는 주변 물체에 따른 encoder 특징과 decoder 처리의 변화가 함께 포함된다.", "",
              "| 설정 | 물체 수 | 일반→축소 | 축소→축소+위치 | 축소+위치→장면 대상점 |",
              "|---|---:|---:|---:|---:|"]
    for setting, result in results.items():
        for count in result["counts"]:
            values = [result["models"]["A"][v]["groups"][f"n{count}"]["aIoU"] for v in views]
            lines.append(f"| {setting.capitalize()} | {count} | " + " | ".join(f"{values[i+1]-values[i]:+.2f}" for i in range(3)) + " |")
    lines += ["", "## 해석 범위와 검증", "",
              "- 같은 annotation의 여러 조건은 독립 표본이 아니다. 일반 단독 예측은 각 count/gap에 반복 대응시켰다.",
              "- PartField와 decoder PE의 재정규화를 우회하고 실제 입력을 검사해 축소·위치 조건을 보존했다.",
              "- 단독 특징은 매 입력에서 새로 추출했고 같은 설정 A/C/E가 공유했다. Seen/Unseen 특징은 각각의 PartField 가중치로 추출했다.",
              "- 장면 지표는 같은 checkpoint의 완료된 paired count Test에서 sample ID·annotation·manifest·metrics SHA를 확인하여 재사용했다.",
              "- 단독은 text cache를 사용하고 장면은 기존 text batch 추론을 사용하므로 비트 동일성이나 극소한 수치 차이는 주장하지 않는다.",
              "- 이 결과는 고정 A/C/E의 진단이다. count별 새 학습 모델의 순수 개수 효과를 분리한 것으로 해석하지 않는다.",
              "- 학습이나 Test 기반 checkpoint 재선택은 수행하지 않았다.", "",
              "- [checkpoint 선택 불변 검증 기록](report_audit.json)에 A/C/E의 경로·epoch·SHA를 보존했다. 보고서 생성 시 현재 checkpoint와 source checkpoint 파일도 다시 대조했다.", "",
              f"실행 결과: `{args.root}`", "",
              "재현 코드: `experiments/evaluate_count_scale_controls_v4.py`, `experiments/report_count_scale_controls_v4.py`."]
    (args.out / "report.md").write_text("\n".join(lines)+"\n")
    (args.out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n")
    audit["report_code_sha256"] = digest(__file__)
    (args.out / "report_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2)+"\n")
    print(args.out / "report.md")


if __name__ == "__main__":
    main()
