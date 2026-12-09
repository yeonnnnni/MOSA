"""최종 논문의 메서드 그림 원본을 출력 폴더로 내보낸다."""
import argparse
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--out',type=Path,default=ROOT/'outputs/figures/method')
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
for src in (ROOT/'assets/method').iterdir():
    if src.is_file():shutil.copy2(src,a.out/src.name)
print(f'최종 메서드 그림: {a.out / "pipeline.png"}')
