"""공개 Affogato 전체를 검증·추출하고 자체 object holdout을 고정한다."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile
import time
import urllib.request
import zlib

REPO = 'project-affogato/affogato'
REV = '5f0a42e'

def dump(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/'preparation').mkdir(exist_ok=True)
    with urllib.request.urlopen(f'https://huggingface.co/api/datasets/{REPO}/tree/{REV}?recursive=true&expand=false', timeout=60) as f:
        listing = json.load(f)
    dump(a.out/'preparation/source_listing.json', listing)
    files = [x for x in listing if x['path'].endswith('.tar.gz')]
    assert len(files) == 16
    root = Path(__file__).resolve().parents[1]
    reuse = root/'runs/object_first_affogato/inputs'
    def prepare(row):
        name = row['path']
        done = a.out/'preparation'/f'{name}.json'
        if done.exists():
            return json.loads(done.read_text())
        cached = reuse/name
        temporary = a.out/'preparation'/f'{name}.download'
        archive = cached if cached.exists() else temporary
        if not cached.exists():
            url = f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/{name}?download=true'
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(url, timeout=180) as src, temporary.open('wb') as dst:
                        shutil.copyfileobj(src, dst, 4*1024*1024)
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(3)
        assert archive.stat().st_size == row['size'], name
        with archive.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        assert digest == row['lfs']['oid'], name
        ids, other, count = set(), [], 0
        with tarfile.open(archive, 'r|gz') as tar:
            for member in tar:
                match = re.fullmatch(r'([0-9a-f]{32})/(xyzc\.npy|queries\.json)', member.name)
                if not match:
                    if member.isfile():
                        other.append(member.name)
                    continue
                assert member.isfile(), member.name
                target = a.out/member.name
                target.parent.mkdir(exist_ok=True)
                with tar.extractfile(member) as src, target.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
                ids.add(match[1]); count += 1
        assert count == 2*len(ids)
        result = dict(archive=name, sha256=digest, n_objects=len(ids), object_ids=sorted(ids), other_files=other)
        dump(done, result)
        if archive == temporary:
            temporary.unlink()
        print(json.dumps(dict(archive=name, objects=len(ids), complete=True)), flush=True)
        return result
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        results = [f.result() for f in as_completed([pool.submit(prepare, row) for row in files])]
    ids = sorted(i for row in results for i in row['object_ids'])
    assert len(ids) == len(set(ids))
    assert 150000 <= len(ids) <= 150104
    train = [i for i in ids if zlib.crc32(i.encode()) % 1000 >= 7]
    val = [i for i in ids if zlib.crc32(i.encode()) % 1000 < 7]
    for label, group in [('index', ids), ('train_ids', train), ('val_ids', val)]:
        (a.out/f'{label}.txt').write_text('\n'.join(group)+'\n')
    dump(a.out/'manifest.json', dict(repo=REPO, revision=REV, n_objects=len(ids), n_pairs=5*len(ids),
        train_objects=len(train), train_pairs=5*len(train), val_objects=len(val), val_pairs=5*len(val),
        split_rule='crc32(object_id) % 1000 < 7 을 자체 validation으로 제외',
        official_test_split_available=False,
        limitation='공개 파일에는 논문의 human-verified 5K test ID 목록이 없음. 자체 holdout은 공식 test가 아님. LASO 공식 test로 전이 성능을 확인함.',
        n_points=16384, augmentation=False, archive_sha256={r['archive']:r['sha256'] for r in results},
        split_sha256={name:hashlib.sha256((a.out/f'{name}.txt').read_bytes()).hexdigest() for name in ['index','train_ids','val_ids']}))
    print('DATA_READY', a.out, flush=True)

if __name__ == '__main__':
    main()
