"""실제 LASO 점군으로 향후 크기·위치·주변 물체 대조 실험을 설명한다.

모델을 실행하지 않는다. 모든 패널은 모델에 전달할 좌표를 같은 축으로 표시한다.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from render_scene_layout_candidates import draw
from render_scene_rule_preview import INK, SUB, font, plt


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "runs/linear_gap_review_20261208/manifest.json")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "doc/linear_gap_review_20261208")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    scene = next(s for s in manifest["scenes"]
                 if s["n_objects"] == 3 and np.isclose(s["gap_ratio"], .03))
    with np.load(scene["npz_file"], allow_pickle=False) as z:
        full = z["normalized_xyz"].copy()
        labels = z["object_index"].copy()
        source = z["isolated_xyz"][0].copy()
    c = full[labels == 0].copy()
    b = c - (c.min(0) + c.max(0)) / 2
    a = source - (source.min(0) + source.max(0)) / 2
    a *= 1.8 / np.ptp(source, axis=0).max()
    relative_length = float(np.ptp(c, axis=0).max() / 1.8)
    assert len(a) == len(b) == len(c) == 2048
    np.testing.assert_array_equal(c, full[labels == 0])
    np.testing.assert_allclose(b, a * relative_length, atol=1e-12, rtol=0)
    arrays = [a, b, c, full]
    identities = [np.zeros(2048, dtype=int)] * 3 + [labels]
    titles = ["A · 원래 단독", "B · 크기만 맞춘 단독",
              "C · 크기·위치 맞춘 단독", "D · 다중 물체 장면"]
    descriptions = ["기존 단독 입력 크기 · 중앙",
                    "장면 속 크기 · 중앙",
                    "장면 속 크기 · 장면 속 위치",
                    "C와 같은 컵 + 가방·의자"]
    font()
    fig, axes = plt.subplots(1, 4, figsize=(20, 7.7))
    fig.subplots_adjust(left=.025, right=.985, top=.72, bottom=.235, wspace=.06)
    fig.text(.035, .96, "추가 실험 계획 · 크기와 위치, 주변 물체의 영향 나누기",
             fontsize=24, weight="bold", color=INK, va="top")
    fig.text(.035, .885, "동일한 컵의 2,048점 · 같은 질문과 GT · 같은 checkpoint로 비교 예정",
             fontsize=13, color=SUB)
    fig.text(.035, .835, "모든 칸은 같은 축 배율. 점선은 모델 공간 [-1, 1]. 아래 그림은 입력 설명이며 예측 결과가 아님.",
             fontsize=12, color=SUB)
    for i, (axis, xyz, ids) in enumerate(zip(axes, arrays, identities)):
        draw(axis, {"normalized_xyz": xyz, "object_index": ids})
        p = axis.get_position()
        center = (p.x0 + p.x1) / 2
        fig.text(center, .765, titles[i], fontsize=15, weight="bold", color=INK, ha="center")
        fig.text(center, .725, descriptions[i], fontsize=11, color=SUB, ha="center")
        length_percent = 100 if i == 0 else 100 * relative_length
        fig.text(center, .255, f"컵 길이: A의 {length_percent:.1f}%", fontsize=12,
                 color=INK, ha="center")
        fig.text(center, .215, f"입력 {len(xyz):,}점", fontsize=11, color=SUB, ha="center")
    fig.text(.035, .145, "A → B: 크기 변화     |     B → C: 위치 변화     |     C → D: 주변 물체 추가",
             fontsize=15, color=INK, weight="bold")
    fig.text(.035, .085, "B/C는 다시 정규화하지 않음. 각 입력에서 특징을 새로 추출하고, 네 조건의 점수는 같은 컵 2,048점에서 비교함.",
             fontsize=12, color=SUB)
    fig.text(.035, .035, "D의 장면 전체 성능과 주변 물체 오탐도 별도 보고. C → D에는 전체 입력 점 수 증가도 함께 포함됨.",
             fontsize=11, color=SUB)
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / "scale_position_context_controls.png"
    fig.savefig(output, dpi=150, facecolor="white")
    plt.close(fig)
    audit = dict(status="입력 설명 그림; 새 간격 조건의 모델 추론은 아직 실행하지 않음",
                 source_scene=scene["scene_id"], source_manifest=str(args.manifest),
                 target_points=2048, full_scene_points=len(full),
                 target_length_fraction_of_standard=relative_length,
                 B_is_only_scaled_A=True, C_is_exact_subset_of_D=True,
                 maximum_B_scaled_A_error=float(np.abs(b - a * relative_length).max()),
                 output_image=str(output))
    (args.manifest.parent / "scale_position_control_preview_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
