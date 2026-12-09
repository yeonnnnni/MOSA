# 환경 설치

실제 실행은 Python 3.13.9, torch 2.11.0+cu128, torchvision 0.26.0+cu128에서 수행했다. 새 환경의 예시는 다음과 같다.

```bash
conda create -n laso_submission python=3.13.9 -y
conda activate laso_submission
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r environment/requirements.txt
source scripts/env.sh
python tools/prepare_public_assets.py
```

기존 환경 전체 버전은 `package_versions.json`, 장비 정보는 `runtime.json`에 있다. 전체 package 목록을 그대로 설치할 필요는 없다. GPU driver는 CUDA 12.8 runtime을 지원해야 하며, 이 ZIP은 driver나 Conda 환경을 포함하지 않는다. Hugging Face 공개 자산에는 개인 API key가 필요하지 않다. W&B는 기본 비활성화다.
