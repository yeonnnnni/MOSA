#!/usr/bin/env python3
"""공개 완료된 MOSA checkpoint와 원본 encoder 의존성을 내려받는다."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path


def select(manifest, group, names):
    rows = manifest['checkpoints']
    lookup = {r['name']: r for r in rows}
    if names:
        missing = set(names) - lookup.keys()
        if missing:
            raise ValueError('목록에 없는 모델: ' + ', '.join(sorted(missing)))
        wanted = {lookup[n]['filename'] for n in names}
    else:
        wanted = {r['filename'] for r in rows if group == 'all' or r['group'] == group}
    if not wanted:
        raise ValueError('선택한 checkpoint가 없음')
    while True:
        more = {r['source_filename'] for r in rows if r['filename'] in wanted and r.get('source_filename')}
        if more <= wanted:
            break
        wanted |= more
    return [r for r in rows if r['filename'] in wanted]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path(__file__).resolve().parents[1] / 'provenance/checkpoints.json')
    parser.add_argument('--group', default='main', choices=['main','all'])
    parser.add_argument('--name', action='append', default=[])
    parser.add_argument('--out', type=Path, default=Path('weights'))
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    rows = select(manifest, args.group, args.name)
    print(f'{len(rows)}개, {sum(r["size_bytes"] for r in rows)/1e9:.3f}GB')
    for row in rows:
        print(f'{row["filename"]}: ' + ('공개 완료' if row.get('published') else '업로드 대기'))
    if args.plan:
        return
    pending = [r['filename'] for r in rows if not r.get('published') or not r.get('public_url')]
    if pending:
        raise SystemExit('아직 공개되지 않은 파일이 있음: ' + ', '.join(pending))
    from huggingface_hub import hf_hub_download
    args.out.mkdir(parents=True, exist_ok=True)
    for row in rows:
        dest = args.out / row['filename']
        if dest.is_file():
            with dest.open('rb') as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            if actual != row['sha256']:
                raise RuntimeError('기존 파일 SHA256 불일치: ' + str(dest))
            print('기존 검증 파일 재사용: ' + str(dest))
            continue
        path = Path(hf_hub_download(repo_id=manifest['huggingface_repo_id'], filename=row['remote_path'], revision=row.get('remote_commit', 'main'), local_dir=args.out))
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != row['sha256']:
            raise RuntimeError('SHA256 불일치: ' + row['filename'])
        if path != dest:
            path.replace(dest)
        print('검증 완료: ' + str(dest))


if __name__ == '__main__':
    main()
