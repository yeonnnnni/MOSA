"""고정 baseline 또는 추가학습 checkpoint의 크기·위치 대조군을 평가한다.

검증된 v3 평가 함수를 재사용한다. GT 물체 경계는 진단용 단독 입력을 만드는
경우에만 쓰며, 전체 장면 예측은 물체 경계를 입력받지 않는다.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import evaluate_scene_dataset_v3 as base
from experiments.scene_dataset_v3 import SceneDatasetV3, digest
from experiments.single_v3_ablation import single_sample


def load_model(checkpoint, setting):
    saved = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=False)
    kind = saved.get('format')
    del saved
    if kind == 'frozen_partfield_text_decoder_v1':
        from experiments.train_scene_v3_frozen import load_scene_v3_checkpoint
        return load_scene_v3_checkpoint(checkpoint, setting=setting, with_vision=True)
    if kind == 'frozen_partfield_local_ablation_v1':
        from experiments.train_scene_v3_ablation import load_ablation_checkpoint
        model, metadata = load_ablation_checkpoint(checkpoint, setting=setting, with_vision=True)
        metadata['evaluation_neighbor_policy'] = (
            'fixed random model path' if metadata['variant'] == 'random' else
            '훈련 cache와 같은 CPU cKDTree; object ID/GT 미사용')
        return model, metadata
    model, epoch = base.build_model(checkpoint, setting)
    return model, {'epoch': epoch, 'format': 'original_full_checkpoint'}


@torch.inference_mode()
def evaluate_single_val(model, manifest, output, checkpoint_metadata):
    """원본 단일 val 1,215 annotation을 한 번씩 평가한다. cache 양자화 없음."""
    started = time.perf_counter()
    source = SceneDatasetV3(manifest)
    unique = {s['source_annotation_index']: s for s in source.samples}
    by_shape = defaultdict(list)
    for sample in unique.values():
        by_shape[sample['target_shape_id']].append(sample)
    rows, predictions, indices = [], [], []
    original_text, n_texts = base.install_text_cache(model, [s['query_en'] for s in unique.values()])
    try:
        for number, sid in enumerate(sorted(by_shape)):
            samples = sorted(by_shape[sid], key=lambda s: s['source_annotation_index'])
            items = [single_sample(source, s) for s in samples]
            xyz = base.tensor(items[0]['xyz'])
            pred = base.predict(model, xyz, [s['query_en'] for s in items])
            for item, values in zip(items, pred):
                score = base.score_maps(values, item['gt'])
                rows.append(dict(source_annotation_index=item['source_annotation_index'],
                                 target_shape_id=sid, target_class=item['target_class'],
                                 affordance=item['affordance'], query_en=item['query_en'],
                                 heldout=bool(item['heldout']), **score))
                predictions.append(values)
                indices.append(item['source_annotation_index'])
            if number == 0 or (number + 1) % 100 == 0 or number + 1 == len(by_shape):
                base.write_json(output / 'single_val_progress.json', dict(
                    completed_shapes=number + 1, total_shapes=len(by_shape),
                    completed_annotations=len(rows), elapsed_seconds=time.perf_counter() - started,
                    updated_at=base.utc_now()))
    finally:
        model.text.forward = original_text
    summaries = {}
    for group, subset in [('all', rows), ('heldout', [r for r in rows if r['heldout']]),
                          ('observed', [r for r in rows if not r['heldout']])]:
        summaries[group] = dict(n_annotations=len(subset), **{
            key: base.mean_valid(subset, key) for key in ('aIoU', 'AUC', 'SIM', 'MAE')})
    base.write_npz(output / 'single_val_predictions.npz',
                   predictions=np.asarray(predictions, dtype=np.float32),
                   source_annotation_indices=np.asarray(indices))
    base.write_json(output / 'single_val_cases.json', rows)
    result = dict(summary=summaries, manifest=str(manifest), manifest_sha256=digest(manifest),
                  checkpoint_metadata=checkpoint_metadata, n_unique_shapes=len(by_shape),
                  n_unique_texts=n_texts, elapsed_seconds=time.perf_counter() - started,
                  input_policy='원본 단독 LASO pc_normalize, 원본 Question0, annotation당 1회',
                  feature_policy='PartField 직접 추출, cache float16 반올림 없음',
                  finished_at=base.utc_now(), finished=True)
    base.write_json(output / 'single_val_results.json', result)
    print(json.dumps({'single_val_finished': True, 'summary': summaries['all']}, ensure_ascii=False), flush=True)


@torch.inference_mode()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--setting', choices=('seen', 'unseen'), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--controls-manifest', type=Path, default=Path(
        '/4T/data/affordance/datasets/laso_scene_v3_20261208/diagnostic_controls.json'))
    p.add_argument('--single-val-manifest', type=Path, default=Path(
        '/4T/data/affordance/datasets/laso_scene_v3_20261208/val.json'))
    p.add_argument('--skip-single-val', action='store_true')
    p.add_argument('--max-geometries', type=int, default=0)
    p.add_argument('--cpu-threads', type=int, default=4)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args(argv)
    output = args.out.resolve()
    if not output.is_relative_to(Path('/4T/data/affordance')):
        raise ValueError('큰 평가 출력은 /4T/data/affordance 아래에 저장해야 함')
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError(f'기존 평가 결과가 있음: {output}')
    output.mkdir(parents=True, exist_ok=True)
    paths = [Path(__file__), ROOT / 'experiments/train_scene_v3_frozen.py',
             ROOT / 'experiments/train_scene_v3_ablation.py',
             ROOT / 'experiments/local_field_ablation.py',
             ROOT / 'experiments/cache_local_neighbors_v3.py',
             ROOT / 'experiments/single_v3_ablation.py']
    hashes = {str(path): digest(path) for path in paths}
    wrapper_identity = dict(checkpoint_sha256=digest(args.checkpoint), setting=args.setting,
        controls_manifest_sha256=digest(args.controls_manifest),
        single_val_manifest_sha256=digest(args.single_val_manifest),
        source_sha256=hashes, skip_single_val=args.skip_single_val,
        max_geometries=args.max_geometries)
    wrapper_path = output / 'ablation_wrapper_protocol.json'
    if wrapper_path.exists() and json.loads(wrapper_path.read_text()) != wrapper_identity:
        raise ValueError('이전 평가와 checkpoint/소스/설정이 다름')
    base.write_json(wrapper_path, wrapper_identity)
    state = {}
    original_builder = base.build_model

    def builder(checkpoint, setting):
        # 원본 full checkpoint일 때 재귀호출을 피한다.
        base.build_model = original_builder
        try:
            model, metadata = load_model(checkpoint, setting)
        finally:
            base.build_model = builder
        state.update(model=model, metadata=metadata, text_forward=model.text.forward)
        return model, metadata['epoch']

    command = [str(Path(__file__)), '--manifest', str(args.controls_manifest),
               '--setting', args.setting, '--checkpoint', str(args.checkpoint), '--out', str(output),
               '--controls-geometries', '1000000000', '--cpu-threads', str(args.cpu_threads), '--resume']
    if args.max_geometries:
        command.extend(['--max-geometries', str(args.max_geometries)])
    original_argv = sys.argv
    base.build_model, sys.argv = builder, command
    try:
        base.main()
    finally:
        base.build_model, sys.argv = original_builder, original_argv
    state['model'].text.forward = state['text_forward']
    if not args.skip_single_val and not (args.resume and (output / 'single_val_results.json').exists()):
        evaluate_single_val(state['model'], args.single_val_manifest, output, state['metadata'])
    if any(digest(Path(name)) != expected for name, expected in hashes.items()):
        raise RuntimeError('평가 도중 관련 소스가 변경됨')
    base.write_json(output / 'ablation_evaluation_complete.json', dict(
        identity=wrapper_identity, checkpoint_metadata=state['metadata'], finished=True,
        finished_at=base.utc_now()))


if __name__ == '__main__':
    main()
