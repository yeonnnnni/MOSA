"""실제 LASO 점군으로 배치·간격 후보를 만들고 같은 축 배율로 시각화한다.

최종 데이터 규칙이 아닌 시각 검토용 후보다. 원본 형상과 2,048점 순서를 유지하고
평행이동으로 배치한 뒤, 장면 전체에 공통 배율만 적용한다.
"""
from __future__ import annotations

import itertools
import hashlib
import json
import os
import pickle
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/scene_layout_candidates_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np
from scipy.spatial import cKDTree

from render_scene_rule_preview import PALETTE, INK, SUB, basis, font, normals

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/scene_layout_candidates_20261208"
OUT = ROOT / "doc/scene_layout_candidates_20261208"
VIEW = np.array((.65, .45, .60))
GAPS = [("touch", "접촉 후보", 0.), ("near", "가까운 후보", .1),
        ("far", "떨어진 후보", .5)]
LAYOUTS = [("line2", "물체 2개 · 일렬", 2),
           ("line3", "물체 3개 · 일렬", 3),
           ("bend3", "물체 3개 · 꺾인 배치", 3)]


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def separate_witness(a, b):
    """분리평면을 찾아 두 점군의 convex hull 비관통을 보수적으로 확인한다."""
    for axis in np.eye(3):
        for sign in (-1., 1.):
            n = axis * sign
            margin = float((b @ n).min() - (a @ n).max())
            if margin >= -1e-12:
                return {"plane_normal": n.tolist(), "separation_margin": margin,
                        "convex_hulls_do_not_interpenetrate": True}
    raise AssertionError("축 방향 분리평면을 찾지 못한 배치는 이 미리보기에 사용하지 않음")


def build():
    source_path = ROOT / "runs/raw_scale_scene_20261208/manifest.json"
    source = json.loads(source_path.read_text())
    case = next(s for s in source["scenes"] if s["family"] == "K3")
    with np.load(case["npz_file"], allow_pickle=False) as z:
        raw = z["isolated_xyz"].copy()
    assert raw.shape == (3, 2048, 3)
    source_keys = [o["key"] for o in case["objects"]]
    original_file = ROOT / "data/LASO_dataset/objects_val.pkl"
    with original_file.open("rb") as stream:
        original_objects = pickle.load(stream)
    for i, obj in enumerate(case["objects"]):
        np.testing.assert_array_equal(raw[i], original_objects[obj["source_id"]])
    del original_objects
    with original_file.open("rb") as stream:
        original_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    assert original_sha == source["source_objects_sha256"]
    lengths = np.ptp(raw, axis=1).max(axis=1)
    records, all_data = [], {}
    max_error = 0.
    for layout, label, count in LAYOUTS:
        diameter = float(lengths[:count].mean())
        for gap_key, gap_label, ratio in GAPS:
            gap = ratio * diameter
            placed, shifts, contacts = [raw[0].copy()], [np.zeros(3)], []
            for i in range(1, count):
                direction = np.array((0., 0., 1.)) if layout == "bend3" and i == 2 else np.array((1., 0., 0.))
                left, right = placed[-1], raw[i]
                left_id = int((left @ direction).argmax())
                right_id = int((right @ direction).argmin())
                shift = left[left_id] - right[right_id] + gap * direction
                points = right + shift
                minimum = float(cKDTree(left).query(points, k=1)[0].min())
                np.testing.assert_allclose(minimum, gap, rtol=0, atol=1e-12)
                contacts.append({"object_indices": [i-1, i], "direction": direction.tolist(),
                                 "point_indices": [(i-1)*2048+left_id, i*2048+right_id],
                                 "minimum_surface_point_distance": minimum})
                placed.append(points)
                shifts.append(shift)
            xyz = np.concatenate(placed)
            center = (xyz.min(0) + xyz.max(0))/2
            longest = float(np.ptp(xyz, axis=0).max())
            scale = 1.8/longest
            normalized = (xyz-center)*scale
            assert np.abs(normalized).max() <= .9+1e-12
            objects, separation = [], []
            for i in range(count):
                restored = placed[i] - shifts[i]
                err = float(np.abs(restored-raw[i]).max())
                max_error = max(max_error, err)
                assert err < 1e-12
                objects.append({"key": source_keys[i], "source_id": case["objects"][i]["source_id"],
                                "translation": shifts[i].tolist(), "points": 2048,
                                "source_longest_side": float(lengths[i]),
                                "inverse_translation_error": err})
            for i, j in itertools.combinations(range(count), 2):
                separation.append({"objects": [i,j], **separate_witness(placed[i],placed[j])})
            inverse_error = float(np.abs(normalized/scale+center-xyz).max())
            assert inverse_error < 1e-12
            scene_id = f"{layout}_{gap_key}"
            data = dict(xyz=xyz, normalized_xyz=normalized,
                        object_index=np.repeat(np.arange(count),2048), isolated_xyz=raw[:count],
                        original_point_index=np.tile(np.arange(2048),count))
            filename = RUN / f"{scene_id}.npz"
            np.savez_compressed(filename, **data)
            all_data[scene_id] = data
            records.append(dict(scene_id=scene_id, layout=layout, layout_label=label,
                                gap_label=gap_label, gap_key=gap_key, n_objects=count,
                                points=count*2048, D=diameter, gap_ratio=ratio, gap=gap,
                                normalization_scale=scale, scene_longest_side=longest,
                                cup_length_fraction_of_single_input=float(lengths[0]/longest),
                                bbox_center=center.tolist(), objects=objects, contacts=contacts,
                                separation_checks=separation, npz_file=str(filename),
                                scene_normalization_inverse_error=inverse_error))
    manifest = dict(status="시각 검토용 후보 · 아직 미확정",
                    source_manifest=str(source_path), split="val", n_geometries=len(records),
                    source_objects_file=str(original_file), source_objects_sha256=original_sha,
                    points_per_object=2048, source_object_scale_preserved=True,
                    object_rotation_applied=False, gap_definition="d = 비율 × D; D는 해당 장면 물체의 원본 bbox 최장변 평균",
                    source_shape_selection="이전 미리보기의 3개 형상 그대로 사용",
                    normalization="장면 전체 중심 이동 후 공통 배율 1.8 / 장면 bbox 최장변 적용",
                    limitations=["접촉은 저장된 표면점 사이 거리 0을 의미함",
                                 "바닥 정렬·중력·실제 스캔 가림을 모델링하지 않은 기하 배치 예시",
                                 "색은 물체 구분 전용이며 GT 또는 예측 점수가 아님",
                                 "현재 LASO 파일의 크기 비율을 보존하며 실제 물리적 크기 비율을 보장하지 않음"],
                    scenes=records)
    dump(RUN / "manifest.json", manifest)
    dump(RUN / "audit.json", dict(passed=True, n_scenes=len(records),
                                  original_objects_pickle_exact_match=True,
                                  max_inverse_translation_error=max_error,
                                  per_object_scale_or_rotation=False,
                                  all_convex_hulls_noninterpenetrating=True,
                                  point_deletion_or_resampling=False,
                                  all_normalized_coordinates_within_minus_point9_to_point9=True))
    return records, all_data


def edges(axis, projection):
    vertices = np.array(list(itertools.product((-1.,1.), repeat=3)))
    for a,b in itertools.combinations(vertices,2):
        if np.count_nonzero(a != b)==1:
            xy=np.stack([a,b])@projection
            axis.plot(*xy.T, color="#B7C0C8", linewidth=.65, linestyle=(0,(3,4)), alpha=.75, zorder=0)


def draw(axis, data, top=False):
    xyz, labels=data["normalized_xyz"],data["object_index"]
    if top:
        projection=np.array([[1.,0.],[0.,0.],[0.,1.]])
        order=np.argsort(xyz[:,1],kind="stable")
        colors=np.array([to_rgb(PALETTE[int(i)]) for i in labels])
        axis.plot([-1,1,1,-1,-1],[-1,-1,1,1,-1],color="#B7C0C8",linewidth=.8,linestyle="--")
        limits=((-1.10,1.10),(-1.10,1.10))
    else:
        view,right,up=basis(VIEW)
        projection=np.stack([right,up],axis=1)
        order=np.argsort(xyz@view,kind="stable")
        ns=normals(xyz,labels)
        ns=np.where((ns@view)[:,None]<0,-ns,ns)
        light=.72*view+.6*up-.34*right
        light/=np.linalg.norm(light)
        colors=np.array([to_rgb(PALETTE[int(i)]) for i in labels])
        colors*= (.67+.33*np.clip(ns@light,0,1))[:,None]
        edges(axis,projection)
        cube=np.array(list(itertools.product((-1.,1.),repeat=3)))@projection
        limits=((cube[:,0].min()-.04,cube[:,0].max()+.04),(cube[:,1].min()-.04,cube[:,1].max()+.04))
    xy=xyz@projection
    axis.scatter(*xy[order].T,c=colors[order],s=5.2 if not top else 3.3,linewidths=0,rasterized=True)
    axis.set(xlim=limits[0],ylim=limits[1],aspect="equal")
    axis.set_axis_off()


def panel(records, data, top=False):
    fig,axes=plt.subplots(3,3,figsize=(18,15.8))
    fig.subplots_adjust(left=.055,right=.98,top=.815,bottom=.15,wspace=.03,hspace=.38)
    title="위에서 본 배치 · 간격 후보" if top else "실제 LASO 점군으로 보는 배치 · 간격 후보"
    fig.text(.055,.965,title,fontsize=25,weight="bold",color=INK,va="top")
    fig.text(.055,.918,"컵·가방·의자의 원본 크기 비율 유지 → 이동만 적용 → 장면 전체를 같은 배율로 정규화",fontsize=14,color=SUB)
    fig.text(.055,.883,"물체마다 2,048점 · 모든 칸의 축 배율 동일 · 점선은 모델 공간 [-1, 1] 범위 · 아직 확정하지 않은 후보",fontsize=12,color=SUB)
    for j,(_,gap_label,ratio) in enumerate(GAPS):
        pos=axes[0,j].get_position()
        fig.text(np.mean(pos.intervalx),.844,f"{gap_label}  |  d = {ratio:g}D",ha="center",fontsize=17,weight="bold",color=INK)
    for i,(layout,label,count) in enumerate(LAYOUTS):
        for j,(gap_key,_,_) in enumerate(GAPS):
            row=next(r for r in records if r["layout"]==layout and r["gap_key"]==gap_key)
            axis=axes[i,j]
            draw(axis,data[row["scene_id"]],top=top)
            p=axis.get_position()
            if j==0:
                fig.text(.055,p.y1+.013,f"{label}  /  {count*2048:,}점",fontsize=14,weight="bold",color=INK)
            note=f"실제 간격 {row['gap']:.3f}  ·  공통 배율 ×{row['normalization_scale']:.3f}"
            fig.text(np.mean(p.intervalx),p.y0-.010,note,ha="center",fontsize=11,color=INK)
            fig.text(np.mean(p.intervalx),p.y0-.034,f"컵 길이: 단독 입력의 {100*row['cup_length_fraction_of_single_input']:.1f}%",ha="center",fontsize=11,color=SUB)
    for i,label in enumerate(("컵","가방","의자")):
        fig.text(.055+i*.08,.103,f"● {label}",color=PALETTE[i],fontsize=13)
    fig.text(.34,.103,"D = 해당 장면 물체들의 원본 bbox 최장변 평균",fontsize=12,color=INK)
    fig.text(.055,.066,"접촉은 저장된 표면점 사이 거리 0. 물체 내부의 크기·모양·점 개수는 유지했고, 물체끼리 관통하지 않음을 확인함.",fontsize=11.5,color=SUB)
    fig.text(.055,.032,"원본 크기는 현재 LASO 파일에 저장된 좌표 기준임. 바닥·중력·가림은 모사하지 않으며, 색은 물체 구분용임.",fontsize=11.5,color=SUB)
    output=OUT/("layout_candidates_top.png" if top else "layout_candidates_3d.png")
    fig.savefig(output,dpi=160,facecolor="white")
    plt.close(fig)
    return output


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    font()
    records,data=build()
    images=[panel(records,data,top=False),panel(records,data,top=True)]
    print(json.dumps({"manifest":str(RUN/"manifest.json"),"images":[str(p) for p in images],
                      "geometries":len(records)},ensure_ascii=False))


if __name__=="__main__":
    main()
