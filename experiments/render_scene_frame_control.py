"""같은 크기·위치의 단독 물체 대조군을 실제 추론 좌표와 예측으로 비교한다."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import textwrap

import numpy as np

from render_scene_rule_preview import (
    ROOT, INK, SUB, PALETTE, CMAP, Normalize, ScalarMappable,
    plt, font, basis, draw, shared_limits,
)


class Results:
    def __init__(self, root: Path, setting: str):
        self.root = root
        self.setting = setting
        self.payload = json.loads((root / setting / "results.json").read_text())
        self.epoch = self.payload.get("selected_epoch", self.payload.get("checkpoint_epoch", "?"))
        self.cases = {case["scene_id"]: case for case in self.payload["cases"]}

    def select(self, target_class: str, affordance: str):
        return next(case for case in self.cases.values()
                    if case["family"] == "B" and case["layout"] == "near"
                    and case["target_class"] == target_class and case["affordance"] == affordance)

    def arrays(self, case):
        path = Path(case["prediction_file"])
        if not path.is_absolute():
            path = self.root / self.setting / path
        with np.load(path, allow_pickle=False) as arrays:
            data = {key: arrays[key] for key in arrays.files}
        mask = data["target_mask"].astype(bool)
        assert mask.sum() == 2048 and len(data["gt_target"]) == 2048, path
        assert np.array_equal(data["gt_scene"][mask], data["gt_target"]), path
        assert np.array_equal(data["scene_xyz"][mask], data["matched_xyz"]), path
        for key in ("pred_standard", "pred_matched", "pred_scene", "gt_scene", "gt_target"):
            value = data[key]
            assert np.all(np.isfinite(value)) and value.min() >= 0 and value.max() <= 1, (path, key)
        return data


def plot_data(data, condition, prediction=None):
    if condition == "scene":
        return {"xyz": data["scene_xyz"], "object_index": data["object_index"],
                "gt": data["gt_scene"] if prediction is None else data["pred_scene"]}
    return {"xyz": data[f"{condition}_xyz"], "object_index": np.zeros(2048, dtype=np.int64),
            "gt": data["gt_target"] if prediction is None else data[f"pred_{condition}"]}


def colorbar(fig, x=.735, y=.042):
    cax = fig.add_axes([x, y, .22, .008])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=CMAP), cax=cax,
                     orientation="horizontal", ticks=[0, .5, 1])
    cb.ax.tick_params(labelsize=10, length=2)
    cb.set_label("GT·예측 공통: 회색 0 → 빨강 1", fontsize=10, labelpad=3)


def cube(axis):
    """모든 조건에 동일한 [-1, 1]^3 좌표 틀을 투영한다."""
    vertices = np.array(list(itertools.product([-1., 1.], repeat=3)))
    _, right, up = basis()
    plane = np.stack([right, up], axis=1)
    xy = vertices @ plane
    for i in range(len(vertices)):
        for j in range(i + 1, len(vertices)):
            if np.count_nonzero(vertices[i] != vertices[j]) == 1:
                axis.plot(xy[[i, j], 0], xy[[i, j], 1], color="#e1e6ed", lw=.55, zorder=-5)
    return ((xy[:, 0].min() * 1.04, xy[:, 0].max() * 1.04),
            (xy[:, 1].min() * 1.04, xy[:, 1].max() * 1.04))


def aiou(case, condition):
    return float(case["metrics"]["scene_target" if condition == "scene" else condition]["aIoU"])


def frame_panel(seen: Results, unseen: Results, out: Path):
    seen_case = seen.select("mug", "grasp")
    unseen_case = unseen.select("mug", "grasp")
    data = seen.arrays(seen_case)
    other = unseen.arrays(unseen_case)
    for key in ("standard_xyz", "matched_xyz", "scene_xyz", "gt_target", "gt_scene", "target_mask"):
        assert np.array_equal(data[key], other[key]), key
    fig = plt.figure(figsize=(23, 17))
    fig.text(.035, .972, "같은 컵의 크기·위치를 유지하면?", fontsize=27, weight="bold", color=INK, va="top")
    fig.text(.967, .965, "기존 baseline · 추가 학습 없음", fontsize=14, color=INK, ha="right", va="top")
    fig.text(.035, .925, seen_case["query_en"], fontsize=14, color=SUB)
    fig.text(.035, .894, seen_case["query_ko"], fontsize=17, weight="bold", color=INK)
    fig.text(.035, .861, "LASO 원문 Question0 고정 · 정답 컵 1개 · 머그컵 + 가방 + 의자 + 키보드 · 가까운 배치", fontsize=13, color=SUB)
    fig.text(.035, .834, "각 칸은 모델에 들어간 좌표를 동일한 [−1, 1]³ 틀·시점·배율로 표시함. 컵은 모든 조건에서 같은 2,048점임.", fontsize=12, color=SUB)
    axes = [[fig.add_axes([.19 + j * .198, .595 - i * .235, .186, .19])
             for j in range(4)] for i in range(3)]
    titles = ["입력 물체 구분", "정답 GT", f"Espresso seen · epoch {seen.epoch}",
              f"Espresso unseen · epoch {unseen.epoch}"]
    for ax, title in zip(axes[0], titles):
        pos = ax.get_position()
        fig.text((pos.x0 + pos.x1) / 2, .802, title, ha="center", fontsize=15, weight="bold", color=INK)
    condition_names = [
        ("standard", "① 일반 단독", "컵 자체로 정규화\n컵 2,048점 입력"),
        ("matched", "② 크기·위치 유지", "장면 속 컵 좌표 그대로\n주변 물체만 제거\n컵 2,048점 입력"),
        ("scene", "③ 장면 전체", "주변 물체 포함\n8,192점 입력"),
    ]
    for row, (condition, label, detail) in enumerate(condition_names):
        for col, ax in enumerate(axes[row]):
            limits = cube(ax)
            dd = plot_data(other if col == 3 else data, condition, prediction=col >= 2 or None)
            draw(ax, dd, limits, colored=col == 0)
            if col >= 2:
                case = unseen_case if col == 3 else seen_case
                pos = ax.get_position()
                fig.text((pos.x0 + pos.x1) / 2, .583 - row * .235,
                         f"컵 aIoU {aiou(case, condition):.2f}%", ha="center", fontsize=13, color=INK)
        fig.text(.035, .704 - row * .235, label, fontsize=17, weight="bold", color=INK, va="center")
        fig.text(.035, .674 - row * .235, detail, fontsize=12, color=SUB, va="top", linespacing=1.65)
    fig.text(.035, .073, "세 조건 모두 같은 컵의 2,048점만 채점함. ③은 장면 전체를 추론하고, 표시는 전체 장면·채점은 컵만 수행함.", fontsize=12, color=INK)
    fig.text(.035, .041, "②의 좌표는 다시 정규화하지 않음. 물체 ID는 대조군 구성·채점에만 사용하며 모델 입력에는 넣지 않음.", fontsize=11, color=SUB)
    colorbar(fig, .735, .030)
    fig.savefig(out / "matched_frame_mug.png", dpi=150, facecolor="white")
    plt.close(fig)


def target_panel(result: Results, out: Path):
    conditions = [("mug", "grasp"), ("bag", "lift"), ("chair", "sit")]
    fig = plt.figure(figsize=(23, 16))
    fig.text(.04, .974, f"대상 물체만 확대해서 본 예측  |  Espresso {result.setting}", fontsize=26,
             weight="bold", color=INK, va="top")
    fig.text(.04, .932, "같은 크기로 확대 표시함. 실제 모델 입력 크기·위치는 조건마다 다름. 모든 열의 시점·점 순서·색척도는 같음.",
             fontsize=14, color=SUB)
    fig.text(.04, .902, "LASO 원문 Question0 유지 · 기존 checkpoint 사용 · 추가 학습 없음 · 각 수치는 동일 대상 2,048점의 aIoU", fontsize=12, color=SUB)
    axes = [[fig.add_axes([.055 + col * .235, .603 - row * .242, .218, .164])
             for col in range(4)] for row in range(3)]
    titles = ["정답 GT", "① 일반 단독", "② 장면 크기·위치 유지 단독", "③ 장면 전체 → 대상 점"]
    for ax, title in zip(axes[0], titles):
        pos = ax.get_position()
        fig.text((pos.x0 + pos.x1) / 2, .861, title, fontsize=15, weight="bold", color=INK, ha="center")
    for row, condition in enumerate(conditions):
        case = result.select(*condition)
        data = result.arrays(case)
        canonical = {"xyz": data["standard_xyz"], "object_index": np.zeros(2048, dtype=np.int64),
                     "gt": data["gt_target"]}
        limits = shared_limits([canonical])
        pos = axes[row][0].get_position()
        english = "\n".join(textwrap.wrap(case["query_en"], width=145))
        fig.text(.055, .823 - row * .242, english, fontsize=12, color=SUB, va="top", linespacing=1.3)
        fig.text(.055, .792 - row * .242, case["query_ko"], fontsize=14, weight="bold", color=INK, va="top")
        predictions = [data["gt_target"], data["pred_standard"], data["pred_matched"],
                       data["pred_scene"][data["target_mask"].astype(bool)]]
        for col, (ax, pred) in enumerate(zip(axes[row], predictions)):
            draw(ax, {**canonical, "gt": pred}, limits)
            if col:
                condition_key = ("standard", "matched", "scene")[col - 1]
                pos = ax.get_position()
                fig.text((pos.x0 + pos.x1) / 2, .589 - row * .242,
                         f"aIoU {aiou(case, condition_key):.2f}%", fontsize=13, color=INK, ha="center")
    fig.text(.04, .063, "예시 B · 가까운 배치 · 대상이 아닌 물체의 점은 확대 그림에서만 숨김. ③의 모델에는 전체 8,192점을 입력함.", fontsize=12, color=INK)
    fig.text(.04, .027, "세 물체 예시만으로 전체 데이터셋 성능을 일반화할 수 없음. ②는 크기·위치 효과를 확인하기 위한 진단 대조군임.", fontsize=11, color=SUB)
    colorbar(fig, .735, .041)
    fig.savefig(out / f"target_zoom_{result.setting}.png", dpi=150, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "runs/scene_frame_control_20261208")
    parser.add_argument("--out", type=Path, default=ROOT / "doc/scene_frame_control_20261208")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    font()
    seen, unseen = [Results(args.results, setting) for setting in ("seen", "unseen")]
    frame_panel(seen, unseen, args.out)
    for result in (seen, unseen):
        target_panel(result, args.out)
    print(json.dumps({"output": str(args.out), "images": sorted(p.name for p in args.out.glob("*.png"))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
