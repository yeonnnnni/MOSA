"""원본 캐시 계약을 유지하면서 CPU 유효성 검사와 SHA 복사만 최적화한다."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import cache_count_layout_v4 as base

WORKERS = 8
_SERIAL_CHECK = base.checked_features
_ORIGINAL_RUN = base.run
_ORIGINAL_WRITE = base.write_json
_ORIGINAL_INPUTS = base.GeometryInputs
_POOL = None
_CONTEXT = None


def close_pool():
    global _POOL
    if _POOL is not None:
        _POOL.shutdown(wait=True)
        _POOL = None


def fast_digest(values):
    contiguous = np.ascontiguousarray(values)
    return hashlib.sha256(memoryview(contiguous).cast('B')).hexdigest()


def checked_features(values, count, n):
    global _POOL
    values = np.asarray(values)
    if values.shape != (count, n * 2048, base.FEATURE_DIM) or values.dtype != np.float16:
        raise ValueError(f"특징 shape/dtype 불일치: {values.shape}, {values.dtype}")
    # DataLoader가 첫 batch를 반환한 뒤에만 persistent pool을 만든다.
    if _POOL is None:
        _POOL = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix='feature-check')
    def valid(sample):
        return bool(np.isfinite(sample).all() and np.any(sample != 0))
    if not all(_POOL.map(valid, values)):
        raise FloatingPointError("유한하지 않거나 모두 0인 특징")
    return values


class GeometryInputs(_ORIGINAL_INPUTS):
    def __init__(self, *args, **kwargs):
        # 가변 count의 다음 DataLoader가 fork되기 전에 이전 검사 thread를 정리한다.
        close_pool()
        super().__init__(*args, **kwargs)


def load_journal(directory, arrays):
    """원본 구간 검증을 먼저 마치고 각 완료 chunk를 독립적으로 재검사한다."""
    journal = directory / 'commits.jsonl'
    counts = {int(n): 0 for n in arrays}
    if _CONTEXT is not None:
        _CONTEXT['audit_started'] = True
        _ORIGINAL_WRITE(directory / 'cpu_acceleration_audit.json', _CONTEXT['audit'])
    if not journal.exists():
        return counts, []
    started = time.perf_counter()
    raw = journal.read_bytes()
    valid_length = len(raw) if raw.endswith(b'\n') else raw.rfind(b'\n') + 1
    records = [json.loads(line) for line in raw[:valid_length].splitlines()]
    for row in records:
        n, start, stop = row['n_objects'], row['start'], row['stop']
        if start != counts[n] or not start < stop <= len(arrays[n]):
            raise ValueError('캐시 commit 구간이 연속적이지 않음')
        counts[n] = stop
    def verify(row):
        n, start, stop = row['n_objects'], row['start'], row['stop']
        block = arrays[n][start:stop]
        _SERIAL_CHECK(block, stop - start, n)
        if fast_digest(block) != row['sha256']:
            raise ValueError('완료 구간 캐시 내용 변경 감지')
    # 이 pool은 CUDA 초기화 및 DataLoader fork 전에 반드시 종료된다.
    with ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix='journal-check') as pool:
        for _ in pool.map(verify, records):
            pass
    if valid_length != len(raw):
        with journal.open('r+b') as stream:
            stream.truncate(valid_length)
            stream.flush()
            base.os.fsync(stream.fileno())
    if _CONTEXT is not None:
        _CONTEXT['audit']['resume_validation_seconds'] = time.perf_counter() - started
        _CONTEXT['audit']['resumed_geometries'] = sum(counts.values())
        _ORIGINAL_WRITE(directory / 'cpu_acceleration_audit.json', _CONTEXT['audit'])
    return counts, records


def write_json(path, value):
    path = Path(path)
    if path.name == 'complete.json' and _CONTEXT is not None:
        if base.digest(__file__) != _CONTEXT['audit']['wrapper_sha256']:
            raise RuntimeError('실행 중 CPU wrapper 소스 변경 감지')
        audit = _CONTEXT['audit']
        audit.update(finished=True, completed_at=base.now(),
                     elapsed_seconds=time.perf_counter() - _CONTEXT['started'])
        value = dict(value, runtime_wrapper=dict(audit))
        _ORIGINAL_WRITE(path.parent / 'cpu_acceleration_audit.json', audit)
    return _ORIGINAL_WRITE(path, value)


def run(args):
    global _CONTEXT
    previous_progress = None
    progress = args.out / 'progress.json'
    if progress.exists():
        previous_progress = json.loads(progress.read_text())
    audit = dict(schema='cpu_only_cache_acceleration_v1', finished=False,
        started_at=base.now(), wrapper=str(Path(__file__).resolve()),
        wrapper_sha256=base.digest(__file__), original_sha256=base.digest(base.__file__),
        cpu_check_workers=WORKERS, journal_check_workers=WORKERS,
        command=[sys.executable, *sys.argv], previous_progress=previous_progress,
        note='모델 계산·입력·배치·저장 바이트·원본 identity는 유지. CPU finite/nonzero 검사 병렬화와 SHA 입력 복사 제거만 적용.')
    _CONTEXT = dict(audit=audit, started=time.perf_counter(), audit_started=False)
    try:
        return _ORIGINAL_RUN(args)
    finally:
        close_pool()
        _CONTEXT = None


def main():
    base.checked_features = checked_features
    base.array_digest = fast_digest
    base.load_journal = load_journal
    base.GeometryInputs = GeometryInputs
    base.write_json = write_json
    base.run = run
    base.main()


if __name__ == '__main__':
    main()
