"""물체당 2,048점 예시의 실제 baseline 예측을 GT와 고정 색척도로 비교한다."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import textwrap

import numpy as np

from render_scene_rule_preview import (
    ROOT, INK, SUB, PALETTE, CMAP, LAYOUTS, Normalize, ScalarMappable,
    plt, font, draw, shared_limits, load, objects_label,
)


class Results:
    def __init__(self, root: Path, setting: str):
        self.root = root
        self.payload = json.loads((root / setting / "results.json").read_text())
        self.setting = setting
        self.epoch = self.payload["selected_epoch"]
        self.units = self.payload.get("metric_units", "percent")
        self.cases = {(c["scene_id"], c["query_variant"]): c for c in self.payload["cases"]}

    def get(self, scene, variant="template"):
        return self.cases[(scene["scene_id"], variant)]

    def prediction(self, scene, data, variant="template"):
        case = self.get(scene, variant)
        path = Path(case["prediction_file"])
        if not path.is_absolute():
            path = self.root / self.setting / path
        with np.load(path, allow_pickle=False) as array:
            pred = np.asarray(array["pred"])
            assert pred.shape == data["gt"].shape, path
            assert np.all(np.isfinite(pred)) and pred.min() >= 0 and pred.max() <= 1, path
            assert np.allclose(array["xyz"], data["xyz"], atol=1e-6, rtol=1e-6), path
            assert np.array_equal(array["gt"], data["gt"]), path
            assert np.array_equal(array["object_index"], data["object_index"]), path
        return {**data, "gt": pred}

    def percent(self, value):
        return value if self.units == "percent" else 100 * value

    def metric_label(self, case):
        aiou = self.percent(case["metrics"]["aIoU"])
        return f"장면 aIoU {aiou:.2f}%"


def colorbar(fig, y=.065):
    cax = fig.add_axes([.70, y, .26, .011])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=CMAP), cax=cax,
                      orientation="horizontal", ticks=[0, .5, 1])
    cb.ax.tick_params(labelsize=10, length=2)
    cb.set_label("GT와 예측 공통: 회색 0 → 빨강 1", fontsize=11, labelpad=3)


def columns(fig, axes, seen, unseen, title_y):
    names = ["물체 구분", "정답 GT", f"Espresso seen · epoch {seen.epoch}",
             f"Espresso unseen · epoch {unseen.epoch}"]
    for j, title in enumerate(names):
        pos = axes[0][j].get_position()
        fig.text((pos.x0 + pos.x1) / 2, title_y, title, ha="center", fontsize=15,
                 weight="bold", color=INK)


def render_row(fig, axes, scene, data, limits, seen, unseen):
    draw(axes[0], data, limits, colored=True)
    draw(axes[1], data, limits)
    for ax, result in zip(axes[2:], [seen, unseen]):
        draw(ax, result.prediction(scene, data), limits)
        pos = ax.get_position()
        fig.text((pos.x0 + pos.x1) / 2, pos.y0 - .013,
                 result.metric_label(result.get(scene)), ha="center", fontsize=11, color=SUB)


def family_panel(scenes, preview, out, family, seen, unseen):
    selected = [next(s for s in scenes if s["family"] == family and s["layout"] == layout
                     and (s["target_class"], s["affordance"]) == ("mug", "grasp"))
                for layout, _, _ in LAYOUTS]
    datasets = [load(s, preview) for s in selected]
    limits = shared_limits(datasets)
    first = selected[0]
    n, t = first["n_objects"], first["n_targets"]
    fig = plt.figure(figsize=(22, 13))
    axes = [[fig.add_axes([.074 + col * .229, .595 - row * .207, .218, .17])
             for col in range(4)] for row in range(3)]
    fig.text(.045, .97, f"예시 {family}  |  물체 {n}개 · 정답 물체 {t}개", va="top",
             fontsize=25, color=INK, weight="bold")
    fig.text(.965, .963, "단일 물체 학습 baseline · 추가 학습 없음", ha="right", va="top",
             fontsize=15, color=INK)
    fig.text(.045, .917, first["query_en"], fontsize=14, color=SUB)
    fig.text(.045, .883, first["query_ko"], fontsize=17, color=INK, weight="bold")
    fig.text(.045, .846, f"물체당 2,048점 유지 · 장면 전체 {n * 2048:,}점을 한 번에 입력 · GT 물체 ID는 입력하지 않음",
             fontsize=12, color=SUB)
    columns(fig, axes, seen, unseen, .797)
    for row, ((_, label, detail), scene, data) in enumerate(zip(LAYOUTS, selected, datasets)):
        render_row(fig, axes[row], scene, data, limits, seen, unseen)
        pos = axes[row][0].get_position()
        fig.text(.061, (pos.y0 + pos.y1) / 2 + .014, label, ha="right", va="center",
                 fontsize=13, weight="bold", color=INK)
        fig.text(.061, (pos.y0 + pos.y1) / 2 - .017, detail.replace("간격 ", ""),
                 ha="right", va="center", fontsize=11, color=SUB)
    for i, label in enumerate(objects_label(first)):
        fig.text(.074 + i * .12, .115, f"● {label}", color=PALETTE[i], fontsize=12)
    colorbar(fig, .113)
    fig.text(.045, .065, "같은 물체·질문·점·GT를 유지하고 간격만 변경함. 모든 점을 그리며, 점수별 재정규화는 하지 않음.",
             fontsize=12, color=INK)
    fig.text(.045, .031, "설계 확인용 예시 18건 중 일부임. seen/unseen은 checkpoint 학습 조건임. 간격은 검토용 값이며 접촉은 표면 점 정렬임.",
             fontsize=11, color=SUB)
    fig.savefig(out / f"family_{family}_baseline.png", dpi=150, facecolor="white")
    plt.close(fig)


def queries_panel(scenes, preview, out, seen, unseen):
    conditions = [("mug", "grasp"), ("mug", "contain"), ("bag", "lift"), ("chair", "sit")]
    selected = [next(s for s in scenes if s["family"] == "B" and s["layout"] == "near"
                     and (s["target_class"], s["affordance"]) == c) for c in conditions]
    datasets = [load(s, preview) for s in selected]
    assert all(np.array_equal(datasets[0]["xyz"], d["xyz"]) for d in datasets)
    limits = shared_limits(datasets)
    fig = plt.figure(figsize=(22, 16))
    axes = [[fig.add_axes([.055 + col * .234, .664 - row * .182, .223, .11])
             for col in range(4)] for row in range(4)]
    fig.text(.045, .973, "같은 장면에서 질문만 바꾼 baseline 예측", va="top", fontsize=25,
             weight="bold", color=INK)
    fig.text(.045, .935, "단일 물체 학습 baseline · 추가 학습 없음  |  머그컵 A + 가방 + 의자 + 키보드 · 전체 8,192점",
             fontsize=13, color=SUB)
    columns(fig, axes, seen, unseen, .886)
    for row, (scene, data) in enumerate(zip(selected, datasets)):
        pos = axes[row][0].get_position()
        fig.text(.055, pos.y1 + .050, scene["query_en"], fontsize=13, color=SUB)
        fig.text(.055, pos.y1 + .025, scene["query_ko"], fontsize=15, color=INK, weight="bold")
        render_row(fig, axes[row], scene, data, limits, seen, unseen)
    colorbar(fig, .071)
    fig.text(.045, .073, "네 행의 장면 배치와 점 순서는 같음. 질문만 달라짐.", fontsize=12, color=INK)
    fig.text(.045, .029, "설계 확인용 예시 18건 중 4건임. seen/unseen은 checkpoint 학습 조건임. 질문은 직접 작성한 템플릿임. GT·예측은 공통 0~1 색척도.",
             fontsize=11, color=SUB)
    fig.savefig(out / "same_scene_queries_baseline.png", dpi=150, facecolor="white")
    plt.close(fig)


def query_wording_panel(scenes, preview, out, seen):
    selected = [next(s for s in scenes if s["family"] == "B" and s["layout"] == "near"
                     and s["target_class"] == "mug" and s["affordance"] == a)
                for a in ("grasp", "contain")]
    if any((s["scene_id"], "original") not in seen.cases for s in selected):
        return
    datasets = [load(s, preview) for s in selected]
    limits = shared_limits(datasets)
    fig = plt.figure(figsize=(24, 12))
    axes = [[fig.add_axes([.045 + col * .238, .54 - row * .34, .226, .15])
             for col in range(4)] for row in range(2)]
    fig.text(.045, .97, "질문 문구 점검  |  같은 장면·같은 GT·같은 seen baseline", fontsize=25,
             color=INK, weight="bold", va="top")
    fig.text(.045, .918, "단일 물체 학습 baseline · 추가 학습 없음  |  장면 B · 가까운 배치 · 물체 4개 · 전체 8,192점",
             fontsize=14, color=SUB)
    titles = ["물체 구분", "정답 GT", "LASO 원문 Question0", "장면용으로 작성한 템플릿"]
    for col, title in enumerate(titles):
        pos = axes[0][col].get_position()
        fig.text((pos.x0 + pos.x1) / 2, .865, title, ha="center", fontsize=16,
                 color=INK, weight="bold")
    for row, (scene, data) in enumerate(zip(selected, datasets)):
        draw(axes[row][0], data, limits, colored=True)
        draw(axes[row][1], data, limits)
        for col, variant in [(2, "original"), (3, "template")]:
            case = seen.get(scene, variant)
            ax = axes[row][col]
            draw(ax, seen.prediction(scene, data, variant), limits)
            pos = ax.get_position()
            en = "\n".join(textwrap.wrap(case["query_en"], width=57))
            ko = "\n".join(textwrap.wrap(case["query_ko"], width=35))
            fig.text(pos.x0, pos.y1 + .124, en, va="top", fontsize=11, color=SUB, linespacing=1.3)
            fig.text(pos.x0, pos.y1 + .065, ko, va="top", fontsize=12, color=INK, linespacing=1.4)
            fig.text((pos.x0 + pos.x1) / 2, pos.y0 - .015, seen.metric_label(case),
                     ha="center", fontsize=12, color=SUB)
        pos = axes[row][0].get_position()
        fig.text(pos.x0, pos.y1 + .065, "머그컵 잡기" if row == 0 else "머그컵에 물 붓기 / 담기",
                 fontsize=16, weight="bold", color=INK)
    colorbar(fig, .128)
    fig.text(.045, .128, "GT·예측은 동일한 0~1 색척도. 모든 점을 표시함.", fontsize=12, color=INK)
    fig.text(.045, .073, "contain 원문은 '부은 물이 처음 닿는 지점'을 묻고, 템플릿은 '내용물을 담는 부위'를 물음. 두 표현은 의미가 완전히 같지 않음.",
             fontsize=12, color=INK)
    fig.text(.045, .033, "설계 확인용 예시 18건에서 고른 2건의 문구 진단임. 공식 benchmark 성능이 아니며 템플릿 점수 차이를 방법 개선으로 해석하지 않음.",
             fontsize=11, color=SUB)
    fig.savefig(out / "query_wording_baseline.png", dpi=150, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, default=ROOT / "runs/scene_rule_preview_20261208")
    parser.add_argument("--results", type=Path, default=ROOT / "runs/scene_rule_baseline_20261208")
    parser.add_argument("--out", type=Path, default=ROOT / "doc/scene_rule_baseline_20261208")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    font()
    scenes = json.loads((args.preview / "manifest.json").read_text())["scenes"]
    seen, unseen = [Results(args.results, setting) for setting in ("seen", "unseen")]
    for family in ("A", "B", "C"):
        family_panel(scenes, args.preview, args.out, family, seen, unseen)
    queries_panel(scenes, args.preview, args.out, seen, unseen)
    query_wording_panel(scenes, args.preview, args.out, seen)
    print(json.dumps({"output": str(args.out), "images": sorted(p.name for p in args.out.glob("*.png"))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
