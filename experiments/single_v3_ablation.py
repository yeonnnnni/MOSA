"""v3와 동일한 annotation/질문 순서의 단일 물체 대조군과 검증된 기존 cache.

기존 clean cache는 동일 LASO-only checkpoint에서 추출했다. 원본 단일 물체의
pc_normalize 입력과 점 순서를 그대로 사용하며, 장면 cache를 잘라서 쓰지 않는다.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'espresso'))
sys.path.insert(0, str(ROOT))
from espresso.data import pc_normalize
from experiments.scene_dataset_v3 import digest


def single_sample(source, sample, epoch=None):
    """장면 학습과 같은 annotation/Question을 원본 단일 물체로 반환한다."""
    row = source.sample(sample, epoch=epoch)
    xyz = np.ascontiguousarray(pc_normalize(row['target_xyz']), dtype=np.float32)
    gt = np.ascontiguousarray(row['target_gt'], dtype=np.float32)
    return {**row, 'xyz': xyz, 'gt': gt, 'n_objects': 1, 'n_points': 2048,
            'target_mask': np.ones(2048, dtype=bool),
            'training_geometry': 'single_original_pc_normalize'}


class SingleFeatureCache:
    """checkpoint, source data, shape 순서, encoder 구현 및 probe 검증 reader."""

    def __init__(self, directory, source, checkpoint_sha256):
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory / 'complete.json').read_text())
        self.identity = self.metadata['identity']
        identity = self.identity
        expected_ids = sorted({str(s['target_shape_id']) for s in source.samples})
        expected = {
            'schema_version': 1, 'checkpoint_sha256': checkpoint_sha256,
            'split': source.manifest['source_split'], 'condition': 'clean',
            'shape_ids': expected_ids, 'array_dtype': 'float16',
            'array_shape': [len(expected_ids), 2048, 448],
            'shapes_sha256': hashlib.sha256('\n'.join(expected_ids).encode()).hexdigest(),
        }
        # val의 축소 subset도 전체 val cache에서 읽을 수 있다.
        if source.manifest['source_split'] != 'train':
            cache_ids = identity.get('shape_ids', [])
            if not set(expected_ids).issubset(cache_ids):
                raise ValueError('단일 cache에 평가 대상 형상이 누락됨')
            expected['shape_ids'] = cache_ids
            expected['array_shape'] = [len(cache_ids), 2048, 448]
            expected['shapes_sha256'] = hashlib.sha256('\n'.join(cache_ids).encode()).hexdigest()
        for name, value in expected.items():
            if identity.get(name) != value:
                raise ValueError(f'단일 cache identity 불일치: {name}')
        for name, value in source.manifest['source_sha256'].items():
            if identity['data_sha256'].get(name) != value:
                raise ValueError(f'단일 cache 데이터 hash 불일치: {name}')
        # 좌표 처리와 PartField에 영향을 주는 파일을 모두 검증한다.
        verified_sources = {}
        for name, expected_hash in identity['source_sha256'].items():
            if (name.startswith('espresso/partfield/') or name in (
                    'espresso/espresso/model.py', 'espresso/espresso/data.py',
                    'experiments/geometry_robustness.py',
                    'experiments/train_espresso_baseline.py')):
                actual = digest(ROOT / name)
                if actual != expected_hash:
                    raise ValueError(f'단일 cache encoder/좌표 구현 hash 불일치: {name}')
                verified_sources[name] = actual
        values_path = self.directory / 'features.npy'
        self.values = np.load(values_path, mmap_mode='r', allow_pickle=False)
        if list(self.values.shape) != expected['array_shape'] or self.values.dtype != np.float16:
            raise ValueError('단일 cache 배열 shape/dtype 불일치')
        if values_path.stat().st_size != self.metadata['array_file_bytes']:
            raise ValueError('단일 cache 배열 파일 크기 불일치')
        probe = np.ascontiguousarray(self.values[:min(3, len(self.values))])
        if hashlib.sha256(probe.tobytes()).hexdigest() != self.metadata['first_shapes_sha256']:
            raise ValueError('단일 cache probe hash 불일치')
        if not np.isfinite(probe).all() or not np.all(np.any(probe != 0, axis=(1, 2))):
            raise ValueError('단일 cache probe 유한성/0 검사 실패')
        self.shape_index = {sid: i for i, sid in enumerate(identity['shape_ids'])}
        self.source = source
        self.reuse_audit = dict(
            cache_directory=str(self.directory.resolve()),
            complete_sha256=digest(self.directory / 'complete.json'),
            checkpoint_sha256=checkpoint_sha256,
            verified_source_sha256=verified_sources,
            source_data_sha256=dict(source.manifest['source_sha256']),
            coordinates='원본 LASO pc_normalize; 이후 기존 PartField bbox 정규화',
            feature_source='동일 checkpoint에서 단독 물체 전체를 추출한 clean cache',
            n_shapes=len(self.shape_index), first_three_probe_verified=True)

    def feature_for_shape(self, shape_id):
        return self.values[self.shape_index[str(shape_id)]]

    def coordinates_for_shape(self, shape_id):
        return np.ascontiguousarray(pc_normalize(self.source.objects[str(shape_id)]),
                                    dtype=np.float32)

