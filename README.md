# MOSA: Multi-Object Scene Affordance Grounding from Language and 3D Point Clouds

Team 05 · T14: 3D Affordance Prediction · Jeongyeon Lee, Haechan Lee

[프로젝트 페이지](https://yeonnnnni.github.io/MOSA/) · [논문](https://yeonnnnni.github.io/MOSA/assets/paper.pdf) · [모델 다운로드](https://huggingface.co/yeonnni/MOSA) · [데이터셋](DATASET.md)

MOSA는 LASO의 단일 물체 기반 affordance grounding을 다중 물체 장면으로 확장한다. Espresso-3D 기반 재구현에서 **다중 물체 추가 학습**과 **local residual feature refinement**의 효과를 같은 초기 가중치·annotation 노출·optimizer update 예산으로 비교한다. 메인 방법은 **Multi-object + Local**이다. 학습 데이터와 공식 encoder 초기화 자산은 별도로 준비하며, 학습된 메인 checkpoint 10개는 Hugging Face에서 제공한다.

## 환경

실험 환경은 Python 3.13.9, PyTorch 2.11.0+cu128, CUDA runtime 12.8, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition이다. 설치 명령은 [environment/INSTALL.md](environment/INSTALL.md), 의존성은 [environment/requirements.txt](environment/requirements.txt), 전체 버전은 `environment/package_versions.json`에 있다.

## 저장 결과 재생성

저장된 표·그래프는 원본 데이터·가중치·GPU 없이 재생성할 수 있다.

```bash
python tools/reproduce_results.py --results-root results --out outputs/reproduced_results
python tools/export_paper_figures.py --out outputs/paper_figures
```

첫 명령은 표본별 metric을 재집계하고 CSV·Markdown 표와 그래프를 출력한다. 두 번째 명령은 최종 논문의 Figure 1–5를 구성하는 원본 이미지를 내보낸다. 원본 점군과 저장 예측으로 다시 렌더링하는 명령, Table 1–11의 수치 파일과 Figure 1–5의 생성 경로는 [REPRODUCIBILITY.md](REPRODUCIBILITY.md#9-논문-표그림과-재현-명령)에 정리되어 있다.

## 모델 다운로드

```bash
python tools/download_checkpoints.py --group main --out weights
export AFFORDANCE_CHECKPOINT_DIR="$PWD/weights"
export AFFORDANCE_CHECKPOINT_MANIFEST="$PWD/provenance/checkpoints.json"
```

Ours의 Seen/Unseen만 받을 때는 다음 명령을 사용한다. 고정 PartField 복원에 필요한 baseline 두 개도 자동으로 포함한다.

```bash
python tools/download_checkpoints.py   --name E_scene_full_seen_s42 --name E_scene_full_unseen_s42 --out weights
```

모델 이름·선택 epoch·원본 baseline 의존성·SHA256은 [CHECKPOINTS.md](CHECKPOINTS.md) 및 `provenance/checkpoints.json`에 있다. 공개 범위는 메인 A/B/C/D/E의 Seen/Unseen 10개이다. 추가 ablation과 Affogato 초기화 보조 실험은 코드와 결과를 제공한다.

## 데이터·학습·평가

```bash
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/espresso:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export AFFORDANCE_DATA_ROOT="$PWD/data"
export AFFORDANCE_WORK_ROOT="$PWD/work"
export AFFORDANCE_OUTPUT_ROOT="$AFFORDANCE_WORK_ROOT"
export WANDB_MODE=disabled
python scripts/prepare_laso.py --data-dir "$AFFORDANCE_DATA_ROOT"
python -m experiments.scene_dataset_v3   --source "$AFFORDANCE_DATA_ROOT/LASO_dataset"   --out "$AFFORDANCE_WORK_ROOT/datasets/scene_v3" --seed 42
python tools/prepare_public_assets.py
```

물체당 2,048점을 유지하고 2개 또는 3개 물체를 일렬로 배치한다. 세 가지 간격 조건을 사용하고 장면 전체를 정규화한다. 원본 split과 LASO 질문·대상 soft GT를 유지하며 추가 회전·크기 증강은 적용하지 않는다. 자세한 규칙은 [DATASET.md](DATASET.md)에 있다.

각 추가 학습 모델은 같은 설정의 단일 물체 baseline에서 독립적으로 출발한다. 다음 명령은 Seen Ours의 cache 생성·12epoch 추가 학습·validation-selected Test를 실행한다.

```bash
python tools/run_main.py --condition E --setting seen --gpu 0   --data-root "$AFFORDANCE_DATA_ROOT/LASO_dataset"   --work-root "$AFFORDANCE_WORK_ROOT"   --source-checkpoint "$PWD/weights/A_seen.pt" --execute
```

Unseen은 `--setting unseen --source-checkpoint "$PWD/weights/A_unseen.pt"`로 실행한다. `--execute`를 생략하면 실행 계획을 확인할 수 있다. baseline부터 새로 학습하거나 공개 가중치로 추론하는 상세 명령은 [재현 안내](REPRODUCIBILITY.md)에 있다.

## 메인 결과

공통 합성 Test 14,496개에서의 aIoU(%)다. checkpoint는 validation으로 선택했으며, 모든 실험은 seed42 한 번씩 수행했다.

| 비교 조건 | 코드 식별자 | Seen | Unseen |
|---|---|---:|---:|
| Single-object baseline | A | 6.1131 | 5.1085 |
| Single-object adaptation | B | 6.1131 | 5.2328 |
| Multi-object adaptation | C | 15.5916 | 12.9315 |
| Single-object + Local | D | 6.1644 | 5.3822 |
| **Multi-object + Local (Ours)** | **E** | **16.2208** | **13.5285** |

단일 물체 baseline 학습에서는 PartField·text encoder·grounding head를 학습한다. 이후 모든 추가 학습에서 PartField는 고정한다. B→C는 학습 입력을 단일 물체에서 다중 물체로 바꾼 효과이고 C→E는 같은 다중 물체 학습에서 local을 추가한 효과다. Affogato 초기화 결과는 별도 사전학습 예산이 있는 보조 실험으로 보고한다.

## 주요 파일

| 경로 | 역할 |
|---|---|
| `espresso/espresso/model.py` | PartField·Recap-CLIP·grounding head |
| `experiments/scene_dataset_v3.py` | 합성 장면 규칙과 manifest |
| `experiments/local_field_ablation.py` | local residual adapter |
| `experiments/train_scene_v3_frozen.py` | local 없는 다중 물체 추가 학습 |
| `experiments/train_scene_v3_ablation.py` | 단일·다중 및 local ablation 학습 |
| `experiments/evaluate_scene_v3_test.py` | 고정 checkpoint의 전체 Test 평가 |
| `tools/` | 자산 준비·다운로드·실행·수치 및 그림 재생성 |
| `results/` | 완료된 평가 metric·선정 사례 예측·비용 결과 |
| `assets/paper_figures/` | 최종 논문 Figure 1–5 원본 |

코드 출처·원래 설정과의 차이·검증 범위는 [REPRODUCIBILITY.md](REPRODUCIBILITY.md), [PATCHES.md](PATCHES.md), [VERIFICATION.md](VERIFICATION.md)에 있다. 제출 ZIP은 데이터셋·checkpoint·feature cache·가상환경·인증 정보를 포함하지 않는다. 파일 무결성은 `FILE_MANIFEST.sha256`, 배포 ZIP의 Git commit은 `SOURCE_COMMIT.txt`에 기록한다.
