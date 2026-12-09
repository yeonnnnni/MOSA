#!/usr/bin/env python3
"""LASO 원본과 저장된 예측 score에서 개별 구 렌더와 비교 panel을 CPU로 재생성한다."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
import sys
import textwrap

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RECOMMENDED = [3609, 5641, 8724, 13836, 5044, 1346]
VIEWS = {"front": (.28, .35, .89), "back": (-.28, .35, -.89)}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def aiou(pred, gt):
    positive = gt >= .5
    scores = []
    for threshold in np.linspace(0, 1, 20):
        binary = pred >= threshold
        union = np.logical_or(binary, positive).sum()
        scores.append(float(np.logical_and(binary, positive).sum() / union) if union else np.nan)
    return float(np.nanmean(scores) * 100)


def assemble(case_dir, metadata, columns, views):
    """독립적으로 렌더링한 원본 PNG를 축소해 panel을 조립한다. 기존 panel crop은 없다."""
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib.font_manager import findfont
    font_path = findfont("DejaVu Sans")
    font = ImageFont.truetype(font_path, 18)
    small = ImageFont.truetype(font_path, 15)
    cell_w, cell_h = 360, 216
    lines = textwrap.wrap(metadata["query_en"], width=max(45, len(columns) * 30))
    header = 45 + 23 * len(lines)
    canvas = Image.new("RGB", (cell_w * len(columns), header + len(views) * (cell_h + 28) + 30), "white")
    draw = ImageDraw.Draw(canvas)
    for i, line in enumerate(lines):
        draw.text((12, 8 + i * 23), line, fill="#20334b", font=font)
    title_y = header - 27
    for c, name in enumerate(columns):
        label = {"shape": "Object shapes", "GT": "GT"}.get(name, name)
        if name in metadata["metrics"]:
            label += f" / aIoU {metadata['metrics'][name]['aIoU_percent']:.2f}%"
        draw.text((c * cell_w + 10, title_y), label, fill="#20334b", font=small)
    for v, view in enumerate(views):
        for c, name in enumerate(columns):
            source = Image.open(case_dir / view / (name + ".png")).convert("RGBA")
            source.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
            bg = Image.new("RGBA", source.size, "white")
            bg.alpha_composite(source)
            canvas.paste(bg.convert("RGB"), (c * cell_w, header + v * (cell_h + 28)))
        draw.text((10, header + v * (cell_h + 28) + cell_h + 3), view, fill="#5e7085", font=small)
    draw.text((12, canvas.height - 25), f"Test index {metadata['index']} / {metadata['sample_id']} / common score range [0,1]", fill="#5e7085", font=small)
    canvas.save(case_dir / "panel.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="LASO_dataset 폴더: objects_test.pkl, anno_test.pkl, Affordance-Question.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/figures/qualitative")
    parser.add_argument("--indices", nargs="+", default=["recommended"],
                        help="기본 recommended 6개; all이면 85개; 또는 Test index 목록")
    parser.add_argument("--views", nargs="+", choices=list(VIEWS), default=list(VIEWS))
    parser.add_argument("--width", type=int, default=1800)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results/qualitative")
    args = parser.parse_args()
    if args.width < 200 or args.height < 200:
        parser.error("width/height는 각각 200 이상이어야 함")
    data = args.data_root.resolve()
    out = args.out.resolve()
    source = args.results_root.resolve()
    identity = json.loads((source / "source_identity.json").read_text())
    for name, expected in identity["source_sha256"].items():
        path = data / name
        if not path.is_file():
            parser.error(f"LASO 원본 누락: {path}. 코드 ZIP에는 데이터가 포함되지 않음")
        if sha(path) != expected:
            raise RuntimeError(f"평가에 사용한 LASO 원본과 SHA256이 다름: {name}")
    available = {int(p.stem): p for p in (source / "cases").glob("*.json")}
    if args.indices == ["all"]:
        indices = sorted(available)
    elif args.indices == ["recommended"]:
        indices = RECOMMENDED
    else:
        try:
            indices = list(dict.fromkeys(map(int, args.indices)))
        except ValueError:
            parser.error("indices는 recommended, all 또는 숫자 목록이어야 함")
    if not indices or any(i not in available for i in indices):
        parser.error(f"보존된 85개 사례 중에서 선택해야 함. 미보존 index: {[i for i in indices if i not in available]}")
    out.mkdir(parents=True, exist_ok=True)
    # 원본 점군·GT는 배포하지 않는다. 데이터 획득 후 동일 seed 규칙으로 장면을 재구성한다.
    from experiments.scene_dataset_v3 import SceneDatasetV3, build_manifest
    from experiments.render_point_spheres_20261209 import prepare, render
    from experiments.render_scene_rule_preview import CMAP, PALETTE
    from matplotlib.colors import to_rgb
    manifest = build_manifest(data, "test", seed=identity["seed"])
    assert manifest["n_samples"] == identity["n_samples"] == 14496
    generated = out / "generated_scene_manifest.json"
    save_json(generated, manifest)
    dataset = SceneDatasetV3(generated)
    catalog, files, errors = [], [], []
    with np.load(source / "selected_predictions.npz", allow_pickle=False) as predictions:
        for index in indices:
            metadata = json.loads(available[index].read_text())
            row = dataset.sample(index)
            if row["sample_id"] != metadata["sample_id"] or row["query_en"] != metadata["query_en"]:
                raise RuntimeError(f"장면/질문 순서 불일치: index {index}")
            xyz, gt, labels = row["normalized_xyz"], row["gt"], row["object_index"]
            if hashlib.sha256(xyz.tobytes()).hexdigest() != metadata["xyz_sha256"]:
                raise RuntimeError(f"원본 장면 좌표 순서/값 불일치: index {index}")
            if hashlib.sha256(gt.tobytes()).hexdigest() != metadata["gt_sha256"]:
                raise RuntimeError(f"GT 값/순서 불일치: index {index}")
            colors = {"shape": np.asarray([to_rgb(PALETTE[int(label) % len(PALETTE)]) for label in labels]),
                      "shape_gray": np.tile(to_rgb("#bfc4ca"), (len(xyz), 1)),
                      "GT": CMAP(np.clip(gt, 0, 1))[:, :3],
                      "GT_binary": CMAP((gt >= .5).astype(float))[:, :3]}
            models = []
            for model in "ABCDE":
                key = f"{model}_{index}"
                if key not in predictions:
                    continue
                pred = predictions[key]
                if pred.shape != gt.shape or not np.isfinite(pred).all():
                    raise RuntimeError(f"잘못된 예측 score: {key}")
                err = abs(aiou(pred, gt) - metadata["metrics"][model]["aIoU_percent"])
                errors.append(err)
                if err > 1e-6:
                    raise RuntimeError(f"보존 metric과 재구성 점군/GT가 다름: {key}, error {err}")
                colors[model] = CMAP(np.clip(pred, 0, 1))[:, :3]
                models.append(model)
            case_dir = out / f"seen_test_{index:06d}"
            case_dir.mkdir(exist_ok=True)
            for view in args.views:
                prepared = prepare(xyz, direction=VIEWS[view], labels=labels,
                                   canvas=(args.width, args.height))
                for name, rgb in colors.items():
                    path = case_dir / view / (name + ".png")
                    render(prepared, rgb, path)
                    files.append(path)
            save_json(case_dir / "metadata.json", metadata)
            (case_dir / "query_en.txt").write_text(metadata["query_en"] + "\n")
            (case_dir / "query_ko.txt").write_text(metadata["query_ko"] + "\n")
            assemble(case_dir, metadata, ["shape", "GT"] + models, args.views)
            catalog.append(metadata)
            print(json.dumps({"index": index, "models": models, "images": len(colors) * len(args.views)}, ensure_ascii=False), flush=True)
    save_json(out / "case_catalog.json", catalog)
    sections = []
    for row in catalog:
        folder = f"seen_test_{row['index']:06d}"
        sections.append(f"<h2>Test {row['index']} / {html.escape(row['target_class'])}</h2><p>{html.escape(row['query_en'])}<br>{html.escape(row['query_ko'])}</p><a href='{folder}/panel.png'><img loading='lazy' src='{folder}/panel.png' style='width:100%'></a>")
    (out / "index.html").write_text("<!doctype html><html lang='ko'><meta charset='utf-8'><title>Qualitative results</title><body style='max-width:1600px;margin:auto;font-family:sans-serif'><h1>저장된 Test 예측의 직접 재렌더링</h1><p>원본 LASO 좌표·GT와 고정 예측 score를 사용함. 모든 map의 범위는 0~1이며 panel crop 없음.</p>" + "\n".join(sections) + "</body></html>")
    verification = {"done": True, "mode": "CPU direct point-sphere rendering; no model inference",
                    "cases": len(indices), "individual_pngs": len(files), "source_array_hashes_match": True,
                    "maximum_aIoU_percent_error": max(errors, default=0),
                    "stored_results_have_no_coordinates_or_gt_arrays": True,
                    "data_required": "LASO 원본을 별도 받아야 함. 예측 score만으로 object 형태를 복원할 수 없음.",
                    "image_sha256": {str(p.relative_to(out)): sha(p) for p in files}}
    save_json(out / "verification.json", verification)
    print(json.dumps({k: v for k, v in verification.items() if k != "image_sha256"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
