"""코드 package의 파일 SHA256과 데이터/가중치 제외 규칙을 확인한다. 표준 라이브러리만 사용한다."""
import argparse
import hashlib
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    a=p.parse_args();root=a.root.resolve();manifest=root/'FILE_MANIFEST.sha256'
    errors=[];count=0
    if not manifest.is_file():raise SystemExit('FILE_MANIFEST.sha256 없음')
    listed=set()
    for line in manifest.read_text().splitlines():
        expected,name=line.split('  ',1);path=root/name;listed.add(name)
        if not path.is_file():errors.append(f'파일 없음: {name}');continue
        with path.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
        if actual!=expected:errors.append(f'SHA256 불일치: {name}')
        count+=1
    for path in root.rglob('*'):
        if path.is_symlink():errors.append(f'symlink 포함: {path.relative_to(root)}')
        if not path.is_file():continue
        rel=str(path.relative_to(root));parts=path.relative_to(root).parts
        if any(x in parts for x in ('.git','.venv','__pycache__','node_modules','.env')):errors.append(f'제외 디렉터리: {rel}')
        if path.suffix.lower() in ('.pt','.pth','.ckpt','.safetensors','.pkl','.npy','.pyc'):errors.append(f'데이터/가중치/생성 파일: {rel}')
        if path.suffix.lower()=='.npz' and parts[0]!='results':errors.append(f'결과 외 NPZ: {rel}')
        if rel!='FILE_MANIFEST.sha256' and rel not in listed:errors.append(f'manifest 미기록 파일: {rel}')
    print(json.dumps(dict(ok=not errors,checked_files=count,errors=errors),ensure_ascii=False,indent=2))
    if errors:raise SystemExit(1)
if __name__=='__main__':main()
