"""실제 LASO 점군으로 일렬 배치의 간격 후보를 시각 검토한다.

학습과 추론은 수행하지 않는다. 원본 점군에 평행이동만 적용하고 6개 장면을
만든다. D는 동일한 3개 원본 형상의 bbox 최장변 평균으로 고정한다.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import pickle
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/linear_gap_review_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
import numpy as np
from scipy.spatial import cKDTree

from render_scene_rule_preview import PALETTE, INK, SUB, font
from render_scene_layout_candidates import draw, separate_witness

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/linear_gap_review_20261208"
OUT = ROOT / "doc/linear_gap_review_20261208"
GAPS = [("touch", "접촉", 0.), ("close", "매우 가까움", .03),
        ("moderate", "적당히 떨어짐", .20)]
LABELS = ("컵", "가방", "의자")
ACCENT = "#C62828"


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build():
    prior = ROOT / "runs/scene_layout_candidates_20261208/manifest.json"
    previous = json.loads(prior.read_text())
    case = next(s for s in previous["scenes"] if s["scene_id"] == "line3_touch")
    with np.load(case["npz_file"], allow_pickle=False) as z:
        raw = z["isolated_xyz"].copy()
    original_file = ROOT / "data/LASO_dataset/objects_val.pkl"
    with original_file.open("rb") as stream:
        original = pickle.load(stream)
    for i, obj in enumerate(case["objects"]):
        np.testing.assert_array_equal(raw[i], original[obj["source_id"]])
    del original
    with original_file.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    assert sha == previous["source_objects_sha256"]
    lengths = np.ptp(raw, axis=1).max(axis=1)
    diameter = float(lengths.mean())
    records, arrays = [], {}
    max_shift_error, max_gap_error = 0., 0.
    for count in (2, 3):
        for gap_key, gap_label, ratio in GAPS:
            gap = ratio * diameter
            placed, shifts, contacts = [raw[0].copy()], [np.zeros(3)], []
            for i in range(1, count):
                left, right = placed[-1], raw[i]
                left_id, right_id = int(left[:, 0].argmax()), int(right[:, 0].argmin())
                shift = left[left_id] - right[right_id] + np.array([gap, 0., 0.])
                points = right + shift
                minimum = float(cKDTree(left).query(points)[0].min())
                max_gap_error = max(max_gap_error, abs(minimum - gap))
                np.testing.assert_allclose(minimum, gap, rtol=0, atol=1e-12)
                contacts.append(dict(object_indices=[i-1, i],
                                     point_indices=[(i-1)*2048+left_id, i*2048+right_id],
                                     minimum_surface_point_distance=minimum))
                placed.append(points)
                shifts.append(shift)
            xyz = np.concatenate(placed)
            center = (xyz.min(0) + xyz.max(0)) / 2
            longest = float(np.ptp(xyz, axis=0).max())
            scale = 1.8 / longest
            normalized = (xyz - center) * scale
            assert np.abs(normalized).max() <= .9 + 1e-12
            objects, separation = [], []
            for i in range(count):
                err = float(np.abs(placed[i] - shifts[i] - raw[i]).max())
                max_shift_error = max(max_shift_error, err)
                assert err < 1e-12
                objects.append(dict(key=case["objects"][i]["key"],
                                    source_id=case["objects"][i]["source_id"],
                                    translation=shifts[i].tolist(), points=2048,
                                    source_longest_side=float(lengths[i]),
                                    inverse_translation_error=err))
            for i, j in itertools.combinations(range(count), 2):
                separation.append(dict(objects=[i, j], **separate_witness(placed[i], placed[j])))
            scene_id = f"line{count}_{gap_key}"
            data = dict(xyz=xyz, normalized_xyz=normalized,
                        object_index=np.repeat(np.arange(count), 2048), isolated_xyz=raw[:count],
                        original_point_index=np.tile(np.arange(2048), count))
            file = RUN / f"{scene_id}.npz"
            np.savez_compressed(file, **data)
            arrays[scene_id] = data
            records.append(dict(scene_id=scene_id, n_objects=count, points=count*2048,
                                gap_key=gap_key, gap_label=gap_label, D=diameter,
                                gap_ratio=ratio, gap=gap, normalization_scale=scale,
                                scene_longest_side=longest, bbox_center=center.tolist(),
                                cup_length_fraction_of_single_input=float(lengths[0]/longest),
                                objects=objects, contacts=contacts, separation_checks=separation,
                                npz_file=str(file)))
    for key, _, _ in GAPS:
        np.testing.assert_array_equal(arrays[f"line2_{key}"]["xyz"], arrays[f"line3_{key}"]["xyz"][:4096])
    dump(RUN / "manifest.json", dict(status="제안값 · 미확정 · 시각 검토용",
         source_manifest=str(prior), source_objects_file=str(original_file),
         source_objects_sha256=sha, split="val", n_geometries=6,
         D=diameter, D_definition="동일한 컵·가방·의자 3개 원본 bbox 최장변의 평균을 모든 6조건에서 고정",
         gap_definition="저장된 표면점 사이 최소 거리 d = 비율 × D",
         normalization="장면 전체 bbox 중심을 원점으로 이동하고 최장변을 1.8로 맞추는 공통 배율 적용",
         points_per_object=2048, source_object_scale_preserved=True,
         object_rotation_applied=False,
         limitations=["현재 LASO 저장 좌표의 비율이며 실제 물리적 크기 비율이 아님",
                      "표면점 사이 접촉을 구현하며 바닥·중력·변형·실제 스캔 가림은 모사하지 않음",
                      "색은 물체 구분용이며 GT 또는 예측 점수가 아님",
                      "모든 6조건에서 D를 고정하여 물체 수 변경과 간격 변경을 구분함"],
         scenes=records))
    dump(RUN / "audit.json", dict(passed=True, n_scenes=6,
         original_objects_pickle_exact_match=True, max_inverse_translation_error=max_shift_error,
         max_surface_gap_error=max_gap_error, no_per_object_scale_rotation_or_resampling=True,
         all_convex_hulls_noninterpenetrating=True,
         first_two_objects_exactly_identical_between_two_and_three_object_scenes=True,
         all_normalized_coordinates_within_minus_point9_to_point9=True))
    return records, arrays


def scatter_top(axis, data, size=4.):
    xyz, labels = data["xyz"], data["object_index"]
    order = np.argsort(xyz[:, 1], kind="stable")
    colors = np.array([to_rgb(PALETTE[int(i)]) for i in labels])
    axis.scatter(xyz[order, 0], xyz[order, 2], c=colors[order], s=size, linewidths=0, rasterized=True)
    axis.set_aspect("equal")
    axis.set_axis_off()


def gap_mark(axis, endpoints, width=1.5):
    a, b = endpoints[:, [0, 2]]
    axis.scatter(*a, s=27, facecolors="white", edgecolors=ACCENT, linewidths=width, zorder=8)
    axis.scatter(*b, s=27, facecolors="white", edgecolors=ACCENT, linewidths=width, zorder=8)
    if np.linalg.norm(b-a) > 1e-8:
        axis.plot([a[0], b[0]], [a[1], b[1]], color=ACCENT, lw=width, zorder=7)


def raw_panel(records, arrays):
    fig = plt.figure(figsize=(18, 12.2), facecolor="white")
    fig.text(.045, .966, "일렬 배치의 간격 후보", fontsize=25, weight="bold", color=INK, va="top")
    fig.text(.045, .922, "제안값 · 미확정  |  실제 LASO 점군을 위에서 본 모습 · 정규화 전, 모든 칸의 좌표 배율 동일", fontsize=13.5, color=SUB)
    fig.text(.045, .889, "물체 크기는 그대로 두고 간격만 변경함. 아래 확대 그림에서 컵과 가방의 가장 가까운 표면점을 확인할 수 있음.", fontsize=12.5, color=SUB)
    full = np.concatenate([d["xyz"] for d in arrays.values()])
    xlim = (float(full[:, 0].min())-.15, float(full[:, 0].max())+.15)
    zlim = (float(full[:, 2].min())-.12, float(full[:, 2].max())+.12)
    for j, (_, label, ratio) in enumerate(GAPS):
        x = .045 + j*.32
        fig.text(x+.145, .845, f"{label}  |  d = {ratio:g}D", ha="center", fontsize=17, color=INK, weight="bold")
    for i, count in enumerate((2, 3)):
        base = .485 - i*.34
        fig.text(.045, base+.325, f"물체 {count}개 · {count*2048:,}점", fontsize=14, color=INK, weight="bold")
        for j, (key, _, _) in enumerate(GAPS):
            x = .045+j*.32
            record = next(r for r in records if r["scene_id"] == f"line{count}_{key}")
            data = arrays[record["scene_id"]]
            axis = fig.add_axes([x, base+.115, .29, .205])
            scatter_top(axis, data)
            axis.set(xlim=xlim, ylim=zlim)
            for pair in record["contacts"]:
                gap_mark(axis, data["xyz"][pair["point_indices"]], width=1.1)
            first = data["xyz"][record["contacts"][0]["point_indices"]]
            center = first.mean(0)
            half_x, half_z = .32*record["D"], .19*record["D"]
            axis.add_patch(Rectangle((center[0]-half_x, center[2]-half_z), 2*half_x, 2*half_z,
                                    fill=False, lw=.8, edgecolor="#66727F", linestyle="--"))
            inset = fig.add_axes([x+.055, base+.007, .18, .105])
            scatter_top(inset, data, size=7.)
            inset.set(xlim=(center[0]-half_x, center[0]+half_x),
                      ylim=(center[2]-half_z, center[2]+half_z))
            gap_mark(inset, first)
            inset.set_axis_on()
            inset.set_xticks([]); inset.set_yticks([])
            for spine in inset.spines.values():
                spine.set_color("#B7C0C8")
            fig.text(x+.145, base-.013, f"접점 주변 확대  |  d = {record['gap']:.3f}",
                     ha="center", fontsize=10.5, color=SUB)
    for i, label in enumerate(LABELS):
        fig.text(.045+i*.085, .095, f"● {label}", fontsize=13, color=PALETTE[i])
    fig.text(.36, .095, "빨간 표시: 가장 가까운 표면점 · 확대 그림의 배율도 모두 동일", fontsize=11.5, color=SUB)
    fig.text(.045, .061, "D = 컵·가방·의자의 원본 bbox 최장변 평균 = 1.515. 물체 2개/3개에서 같은 D를 사용함.", fontsize=11.5, color=SUB)
    fig.text(.045, .029, "접촉은 표면점 간 거리 0이며 관통은 없음. 바닥·중력·가림은 모사하지 않음. 색은 물체 구분용임.", fontsize=11.5, color=SUB)
    file = OUT / "linear_gap_candidates_top.png"
    fig.savefig(file, dpi=170, facecolor="white")
    plt.close(fig)
    return file


def model_panel(records, arrays):
    fig, axes = plt.subplots(2, 3, figsize=(18, 11.6))
    fig.subplots_adjust(left=.045, right=.98, top=.80, bottom=.17, wspace=.025, hspace=.30)
    fig.text(.045, .965, "모델에 들어가는 실제 크기 비교", fontsize=25, weight="bold", color=INK, va="top")
    fig.text(.045, .919, "제안값 · 미확정  |  각 장면 전체를 정규화한 좌표 · 모든 칸의 시점과 축 범위 동일", fontsize=13.5, color=SUB)
    fig.text(.045, .884, "장면이 길어질수록 물체가 작아짐. 점선은 모델 공간 [-1, 1]이며 장면의 가장 긴 변은 1.8임.", fontsize=12.5, color=SUB)
    for j, (_, label, ratio) in enumerate(GAPS):
        pos = axes[0, j].get_position()
        fig.text(np.mean(pos.intervalx), .84, f"{label}  |  d = {ratio:g}D", ha="center", fontsize=17, color=INK, weight="bold")
    for i, count in enumerate((2, 3)):
        for j, (key, _, _) in enumerate(GAPS):
            record = next(r for r in records if r["scene_id"] == f"line{count}_{key}")
            draw(axes[i, j], arrays[record["scene_id"]], top=False)
            pos = axes[i, j].get_position()
            if j == 0:
                fig.text(.045, pos.y1+.015, f"물체 {count}개 · {count*2048:,}점", fontsize=14, color=INK, weight="bold")
            fig.text(np.mean(pos.intervalx), pos.y0-.014,
                     f"컵 길이: 일반 단독 입력의 {100*record['cup_length_fraction_of_single_input']:.1f}%", ha="center", fontsize=12, color=INK)
    for i, label in enumerate(LABELS):
        fig.text(.045+i*.085, .102, f"● {label}", fontsize=13, color=PALETTE[i])
    fig.text(.36, .102, "물체마다 2,048점 유지 · 점 삭제 없음 · 개별 회전이나 추가 크기 변경 없음", fontsize=11.5, color=SUB)
    fig.text(.045, .061, "이 그림은 모델 입력 좌표의 시각화임. 성능 예측이나 학습은 수행하지 않음.", fontsize=11.5, color=SUB)
    fig.text(.045, .029, "원본은 LASO 저장 좌표이며 실제 물리적 크기 관계를 뜻하지 않음. 색은 물체 구분용임.", fontsize=11.5, color=SUB)
    file = OUT / "linear_gap_candidates_model_space.png"
    fig.savefig(file, dpi=170, facecolor="white")
    plt.close(fig)
    return file


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    font()
    records, arrays = build()
    outputs = [raw_panel(records, arrays), model_panel(records, arrays)]
    print(json.dumps(dict(manifest=str(RUN / "manifest.json"),
                          images=[str(p) for p in outputs]), ensure_ascii=False))


if __name__ == "__main__":
    main()
