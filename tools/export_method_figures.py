"""동봉한 method 편집 원본과 PDF를 출력 폴더로 내보낸다. 새 이미지를 합성하지 않는다."""
import argparse
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--out',type=Path,default=ROOT/'outputs/figures/method')
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
for src in (ROOT/'assets/method').iterdir():
    if src.is_file():shutil.copy2(src,a.out/src.name)
print(f'편집 원본 SVG/PPTX 및 확정 PDF: {a.out}')
