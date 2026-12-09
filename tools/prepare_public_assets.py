"""고정 revision의 공개 encoder 자산을 준비한다. 학습 checkpoint는 내려받지 않는다."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-dir',type=Path,default=ROOT/'.cache/huggingface/hub')
    p.add_argument('--manifest',type=Path,default=ROOT/'runs/asset_manifest.json')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--local-files-only',action='store_true',help='기존 HF cache만 사용하고 네트워크에 접속하지 않음')
    a=p.parse_args()
    spec=json.loads((ROOT/'configs/public_assets.json').read_text())
    if a.dry_run:
        print(json.dumps(spec,ensure_ascii=False,indent=2));return
    from huggingface_hub import hf_hub_download
    result={}
    for key,info in spec.items():
        paths={name:hf_hub_download(info['repo'],name,revision=info['revision'],cache_dir=str(a.cache_dir),local_files_only=a.local_files_only) for name in info['files']}
        result[key]={**info,'files':paths}
    # open_clip에 등록할 구조만 추출한다. encoder 구조와 초기화 순서는 유지한다.
    cfg=json.loads(Path(result['recap']['files']['open_clip_config.json']).read_text())['model_cfg']
    model_config=a.manifest.parent/'Pinned-Recap-CLIP.json'
    model_config.parent.mkdir(parents=True,exist_ok=True)
    model_config.write_text(json.dumps(cfg,indent=2)+'\n')
    result['recap']['local_model_config']=str(model_config.resolve())
    a.manifest.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(f'공개 자산 manifest: {a.manifest}')
if __name__=='__main__':main()
