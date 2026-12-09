"""최종 논문의 Figure 1–5 원본을 SHA256 검사 후 출력한다."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('outputs/paper_figures'))
    parser.add_argument('--figure',type=int,choices=range(1,6),action='append')
    args=parser.parse_args()
    source=Path(__file__).resolve().parents[1]/'assets/paper_figures'
    manifest=json.loads((source/'manifest.json').read_text())
    args.out.mkdir(parents=True,exist_ok=True)
    for row in manifest['figures']:
        if args.figure and row['figure'] not in args.figure:
            continue
        path=source/row['filename']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:
            raise RuntimeError('그림 SHA256 불일치: '+row['filename'])
        shutil.copy2(path,args.out/path.name)
        print(args.out/path.name)


if __name__=='__main__':main()
