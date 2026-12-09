# 재현 안내와 결과 추적

## 1. 재현 범위

메인 실험은 LASO-only Espresso-3D 재구현을 출발점으로 한다. 단일 물체 A를 만들 때 PartField/text/decoder를 학습하고, B~E 추가 학습에서는 A의 PartField를 고정한다. B→C는 단일 대비 다중 추가 학습, C→E는 같은 장면 학습에서 local 추가 효과다. 모든 조건은 같은 A에서 독립적으로 출발한다.

Espresso 논문의 공개 세부 설정이 충분하지 않은 부분은 구현 가정으로 기록했다. 공식 Espresso 모델 또는 논문 수치의 완벽 재현이라고 부르지 않는다. 메인 방법은 다중 물체 추가 학습과 local residual refinement로 구성된다.

## 2. 코드 출처와 실행 환경

| 항목 | 기록 |
|---|---|
| Espresso 비공식 재구현 source 기반 | https://github.com/LHC0312/espresso-3d-reimplementation , checkout 기준 commit `b33d608d10e1619984cfc90d7b66fb218f9b56bb` |
| PointRefer 공식 metric 대조 | https://github.com/yl3800/LASO , commit `c412ec376310fd9d2de0d3ea06516dea50b9d4e8` |
| PartField source | `espresso/partfield/`에 포함된 실제 사용 source; 파일 hash로 식별 |
| MOSA 공개 코드 | https://github.com/yeonnnnni/MOSA · 배포 ZIP의 정확한 commit은 `SOURCE_COMMIT.txt`에 기록 |
| Python / PyTorch / CUDA runtime | 3.13.9 / 2.11.0+cu128 / 12.8 |
| GPU | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| NumPy / SciPy / scikit-learn | 2.3.5 / 1.16.3 / 1.7.2 |
| open-clip-torch / transformers / timm | 2.32.0 / 4.57.6 / 0.9.10 |
| huggingface-hub / safetensors | 0.36.2 / 0.8.0 |
| matplotlib / numba / Pillow | 3.10.6 / 0.62.1 / 12.0.0 |
| einops / yacs / gdown / wandb | 0.8.1 / 0.1.8 / 6.1.0 / 0.29.0 |

설치 예시는 `environment/INSTALL.md`, 최소 핵심 의존성은 `environment/requirements.txt`, 실행 환경 전체 package snapshot은 `environment/package_versions.json`, 장비/runtime은 `environment/runtime.json`에 있다. 전체 Anaconda package snapshot을 그대로 설치할 필요는 없다. 정확한 source repository 목록은 `provenance/repositories.json`이다.

Conda 환경명은 원래 장비에서 `LASO`다. GPU를 쓰는 명령은 `CUDA_VISIBLE_DEVICES=0`처럼 한 장을 명시한다. 물리 GPU를 하나 노출하면 Python에서는 `cuda:0`으로 보인다.

원래 `scripts/env.sh`에는 서버 전용 Conda·driver 경로가 있었으므로 재현 장비에서는 패키지의 이식용 `scripts/env.sh`를 사용하거나 `PYTHONPATH="$PWD/espresso:$PWD"`와 실제 HF cache 경로를 직접 지정한다. 패키지 기본 GPU는 0이다. 현재 bundled PartField는 `torch_scatter` 대신 PyTorch 연산을 사용하는 source이며, 별도 `torch-scatter`나 PartField 전체 학습 framework 설치를 필수로 요구하지 않는다. 다른 CUDA/GPU 조합까지 검증했다고 주장하지 않는다.

새 출력 경로는 `AFFORDANCE_OUTPUT_ROOT`(기본 package의 `outputs/`) 아래에 둔다. `AFFORDANCE_CHECKPOINT_DIR`은 외부에서 받은 checkpoint 위치(기본 `weights/`)다. Compact checkpoint의 source 경로가 달라졌으면 resolver가 같은 SHA256의 원본 A를 `provenance/checkpoints.json`의 이름으로 이 폴더에서 찾는다. 원래 source SHA256 검증을 생략하지 않는다. `AFFORDANCE_SOURCE_ROOT`는 checkpoint와 무관하며, 기존 manifest에 기록된 **LASO_dataset 원본 데이터 폴더**를 옮겼을 때 사용하는 선택적 override다.

## 3. 데이터 다운로드와 split

LASO 원본 공개 배포본:

- 주소: https://drive.google.com/file/d/1P4CwQeSALtUOgzhg1ILCiKovE-tcXlSu/view
- 다운로드·경로 검사·요약: `python scripts/prepare_laso.py --data-dir "$AFFORDANCE_DATA_ROOT"`
- 필요한 파일: `anno_{train,val,test}.pkl`, `objects_{train,val,test}.pkl`, `Affordance-Question.csv`.
- source train/val/test는 분리한다. Seen train 16,120 annotation, Unseen train 11,558 annotation, 공통 Val 1,215, Test 2,416이다.
- Seen/Unseen은 학습에 포함하는 object–affordance 조합 설정이 다르다. Unseen 전체 Test가 전부 heldout 조합은 아니다.

합성 장면 생성:

```bash
python -m experiments.scene_dataset_v3 \
  --source "$AFFORDANCE_DATA_ROOT/LASO_dataset" \
  --out "$AFFORDANCE_WORK_ROOT/datasets/scene_v3" --seed 42
```

각 물체 2,048점을 유지해 2물체 4,096점, 3물체 6,144점이다. x방향으로 배치하고 전체 bbox 최장변을 1.8로 정규화한다. 개별 추가 회전·크기 증강은 없다. 간격은 해당 장면 물체 bbox 최장변 평균 D에 대해 표면점 사이 최단거리 0D/0.03D/0.20D다. 질문은 기존 LASO 문장을 사용한다. 학습은 원래 질문 선택 schedule, Val/Test는 Question0이다. GT는 대상 물체의 원래 soft [0,1] label을 유지하고 다른 물체점은 0이다. object ID는 생성·분석에만 쓰며 모델 입력에는 넣지 않는다.

생성되는 `seen_train.json`, `unseen_train.json`, `val.json`, `quick_val.json`, `test.json`과 audit를 함께 보존한다. 기본 메인 Test는 원본 2,416 annotation × 2개 물체 수 × 3개 간격 = **14,496 질문–장면 조합**이다. 이를 독립 물체 14,496개라고 표현하지 않는다. Manifest는 원본 데이터 경로와 hash를 포함하므로 다른 장비에서는 새 경로로 재생성하고 cache도 그 manifest에 맞춰 다시 생성한다.

## 4. encoder 초기 자산

| 자산 | Hugging Face repository | 고정 revision |
|---|---|---|
| PartField `model_objaverse.ckpt` | `mikaelaangel/partfield-ckpt` | `90b9b1e08b6a12fdcb6ee26b4854a26235e1765f` |
| Recap-CLIP | `UCSC-VLAA/ViT-L-16-HTxt-Recap-CLIP` | `445500e40a7d73d3f9fde2538c18f7799cc54802` |
| BERT tokenizer | `bert-base-uncased` | `86b5e0934494bd15c9632b12f734a8a67f723594` |

패키지의 `tools/prepare_public_assets.py`로 위 revision을 고정해 준비한다. `--dry-run`으로 계획을 먼저 볼 수 있고 `--manifest runs/asset_manifest.json --cache-dir <cache_dir>`로 위치를 지정한다. 원래 manifest의 다른 서버 절대 경로를 그대로 두면 안 된다. Main A trainer는 이 manifest에서 공식 encoder 자산을 읽고 decoder를 새로 초기화한다. Manifest의 과거 LHC0312 학습 가중치는 main A 초기화에 쓰지 않는다. 원래 `scripts/prepare_assets.py`는 과거 비공식 학습 가중치까지 받으므로 해당 파일을 main A 초기화의 필수 단계로 오해하지 않는다.

## 5. A 생성 또는 기존 학습 checkpoint 사용

원래 main A는 각 설정 50epoch 학습 후 단일 Val-best를 선택했다. Seen epoch 19, Unseen epoch 12다. PartField에는 gradient를 허용하되 BatchNorm/dropout 등은 eval 통계를 유지했다. Main A의 주요 조건은 seed42, global batch64/microbatch32, decoder LR1e-4, text LR5e-6, vision LR1e-5, AdamW weight decay1e-3, warmup300과 cosine, BCE+양성/음성 Dice다.

```bash
CUDA_VISIBLE_DEVICES=0 python -m experiments.train_espresso_vision_finetune \
  --setting seen --out "$AFFORDANCE_WORK_ROOT/A_seen" \
  --data-root "$AFFORDANCE_DATA_ROOT/LASO_dataset" \
  --epochs 50 --batch-size 64 --microbatch 32 --seed 42 \
  --workers 4 --threads 4 --interop-threads 1 \
  --lr 1e-4 --text-lr 5e-6 --vision-lr 1e-5 \
  --weight-decay 1e-3 --warmup 300 \
  --skip-test --save-final-val-predictions --wandb-mode disabled
```

Unseen은 `--setting unseen --out "$AFFORDANCE_WORK_ROOT/A_unseen"`으로 독립 실행한다. 원래 실행에는 다중 GPU로 PartField batch를 분담한 후속 trainer `train_espresso_vision_parallel.py` 재개 이력이 있다. 단일 GPU 명령은 동일 모델·학습 조건을 새로 실행하는 명령이며, 하드웨어·BF16 batch 차이를 포함한 bitwise 재현을 보장하지 않는다. 정확한 실행 이력은 보존된 source protocol/selection을 따른다.

| 이름 | 원래 로컬 경로(출처 설명) | SHA256 |
|---|---|---|
| A Seen best | `/4T/data/affordance/checkpoints/laso_finetuned_baseline/seen/best.pt` | `0cb03f3e2baf6fc30ad5ac3c9f40c4582371e8cf20bcd84996ae04c42843b393` |
| A Unseen best | `/4T/data/affordance/checkpoints/laso_finetuned_baseline/unseen/best.pt` | `07bba3215a4571a8f46ceb4de85fe61fe320a35c22a68c281d13bdead9b8c222` |

메인 A/B/C/D/E의 Seen/Unseen checkpoint 10개는 https://huggingface.co/yeonnni/MOSA 에서 제공한다. `python tools/download_checkpoints.py --group main --out weights`로 다운로드하고 SHA256을 검증한다. `AFFORDANCE_CHECKPOINT_DIR="$PWD/weights"`와 `AFFORDANCE_CHECKPOINT_MANIFEST="$PWD/provenance/checkpoints.json"`을 설정하면 compact checkpoint가 참조하는 source A를 파일명과 SHA256으로 찾는다. 공개 파일 목록과 선택 epoch는 [CHECKPOINTS.md](CHECKPOINTS.md)에 있다.

## 6. feature와 이웃 cache

예시는 Seen이다. Unseen은 해당 A와 train manifest를 사용해 별도 feature를 추출한다. PartField가 다르므로 Seen/Unseen feature를 공유하지 않는다. 공간 이웃은 xyz가 같으면 공유할 수 있다.

```bash
export SCENE_ROOT="$AFFORDANCE_WORK_ROOT/datasets/scene_v3"
export SOURCE_A="$AFFORDANCE_WORK_ROOT/A_seen/ckpt/best.pt"
export CACHE_ROOT="$AFFORDANCE_WORK_ROOT/cache/seen"

CUDA_VISIBLE_DEVICES=0 python -m experiments.cache_scene_v3_training \
  --manifest "$SCENE_ROOT/seen_train.json" --checkpoint "$SOURCE_A" \
  --setting seen --out "$CACHE_ROOT/train" --batch-size 8 --workers 4 --threads 4 --parity
CUDA_VISIBLE_DEVICES=0 python -m experiments.cache_scene_v3_training \
  --manifest "$SCENE_ROOT/val.json" --checkpoint "$SOURCE_A" \
  --setting seen --out "$CACHE_ROOT/val" --batch-size 8 --workers 4 --threads 4 --parity
CUDA_VISIBLE_DEVICES=0 python -m experiments.cache_scene_v3_training \
  --manifest "$SCENE_ROOT/test.json" --checkpoint "$SOURCE_A" \
  --setting seen --out "$CACHE_ROOT/test" --batch-size 8 --workers 4 --threads 4 --parity

CUDA_VISIBLE_DEVICES='' python -m experiments.cache_local_neighbors_v3 \
  --manifest "$SCENE_ROOT/seen_train.json" --out "$AFFORDANCE_WORK_ROOT/neighbors/seen_train" \
  --mode nearest --view scene --workers 8 --seed 42
CUDA_VISIBLE_DEVICES='' python -m experiments.cache_local_neighbors_v3 \
  --manifest "$SCENE_ROOT/val.json" --out "$AFFORDANCE_WORK_ROOT/neighbors/val" \
  --mode nearest --view scene --workers 8 --seed 42
CUDA_VISIBLE_DEVICES='' python -m experiments.cache_local_neighbors_v3 \
  --manifest "$SCENE_ROOT/test.json" --out "$AFFORDANCE_WORK_ROOT/neighbors/test" \
  --mode nearest --view scene --workers 8 --seed 42
```

`complete.json`이 있는 cache만 완료로 취급한다. Feature는 source A·manifest·source hash를 검증하고 FP16으로 저장한다. Feature 추출은 GT에 대한 학습이나 checkpoint 선택이 아니다. 기존 source나 manifest를 바꾸면 cache identity를 검증한 뒤 새로 생성해야 한다.

B/D의 단일 feature는 장면 feature를 잘라 쓰지 않고, 같은 A로 원본 단독 물체를 다시 추출한다.

```bash
CUDA_VISIBLE_DEVICES=0 python -m experiments.cache_espresso_snapshot \
  --checkpoint "$SOURCE_A" --setting seen --split train --conditions clean \
  --data-root "$AFFORDANCE_DATA_ROOT/LASO_dataset" \
  --out "$AFFORDANCE_WORK_ROOT/single_cache/seen" --batch-size 16 --threads 4 --seed 42
```

해당 도구가 만드는 `train_clean`의 실제 위치를 `--single-cache`로 전달한다. D의 이웃 cache는 같은 train manifest에서 `--view single`로 별도 생성한다. Random ablation은 `--mode random --seed 42`로 별도 생성하고 nearest cache를 전달하지 않는다.

## 7. B/C/D/E 및 local ablation 학습

C의 실제 main 실행은 `experiments.train_scene_v3_frozen`을 사용했다. Protocol의 patience는 3이었으나 12epoch까지 완료했다. B/D/E와 세부 local은 아래 trainer에서 patience0으로 12epoch 수행했다. Quick Val에 초기 epoch0도 포함해 aIoU 최대 checkpoint를 선택하고, 선택된 모델의 전체 Val를 마지막에 평가한다.

```bash
CUDA_VISIBLE_DEVICES=0 python -m experiments.train_scene_v3_ablation \
  --checkpoint "$SOURCE_A" --setting seen --train-domain scene --variant full \
  --train-manifest "$SCENE_ROOT/seen_train.json" \
  --quick-val-manifest "$SCENE_ROOT/quick_val.json" --val-manifest "$SCENE_ROOT/val.json" \
  --train-cache "$CACHE_ROOT/train" --val-cache "$CACHE_ROOT/val" \
  --train-neighbor-cache "$AFFORDANCE_WORK_ROOT/neighbors/seen_train" \
  --val-neighbor-cache "$AFFORDANCE_WORK_ROOT/neighbors/val" \
  --out "$AFFORDANCE_WORK_ROOT/E_seen" --epochs 12 --min-epochs 6 --patience 0 \
  --batch-size 64 --microbatch 32 --workers 4 --threads 2 --seed 42 \
  --lr 1e-4 --text-lr 5e-6 --weight-decay 1e-3 --warmup 300 --wandb-mode disabled
```

| 조건 | trainer/인자 변경 |
|---|---|
| B | ablation trainer; `--train-domain single --variant none --single-cache <train_clean>`; train neighbor 인자 생략 |
| C | frozen trainer; `--train-domain`, `--variant`, 두 neighbor 인자 생략; `--patience 3` |
| D | ablation trainer; `--train-domain single --variant full --single-cache <train_clean>`; train neighbor는 single용 |
| E | 위 full scene 명령 |
| 중심점만 | ablation trainer; `--variant center_only` |
| 무작위 이웃 | ablation trainer; `--variant random`; train/val neighbor는 random용 |
| 8/24개 이웃 | ablation trainer; `--variant k8` 또는 `k24` |
| 거리 통계 제거 | ablation trainer; `--variant feature_only` (공간 kNN은 유지) |
| 거리 정보만 | ablation trainer; `--variant distance_only` |
| mean/max 상세 | ablation trainer; `--variant mean_only` 또는 `max_only` |
| 추가 feature 상세 | `train_local_feature_ablation_v3`; `--variant no_center/distance_mean/distance_rms/distance_max/absolute_neighbor` |

모든 조건은 같은 `SOURCE_A`를 사용하고 독립된 `--out`을 지정한다. 같은 annotation 노출/update 수를 맞추는 비교이며 cache 생성시간과 실제 GPU 시간은 다르다. 학습 도중 Test 결과로 checkpoint를 바꾸지 않는다.

## 8. 전체 Test와 지표

```bash
CUDA_VISIBLE_DEVICES=0 python -m experiments.evaluate_scene_v3_test \
  --checkpoint "$AFFORDANCE_WORK_ROOT/E_seen/ckpt/best.pt" --setting seen \
  --manifest "$SCENE_ROOT/test.json" --feature-cache "$CACHE_ROOT/test" \
  --neighbor-cache "$AFFORDANCE_WORK_ROOT/neighbors/test" \
  --microbatch 32 --workers 4 --cpu-threads 2 --out "$AFFORDANCE_WORK_ROOT/test/E_seen"
```

A는 전체 A checkpoint로, C는 frozen compact loader로 자동 복원한다. Test가 14,496개인지와 checkpoint/source SHA256, source setting, sample 순서를 검증한다. `results.json`, `sample_metrics.npz`, protocol과 완료 표시를 보존한다.

- aIoU: GT≥0.5 기준, 예측 threshold 0~1의 20개에서 IoU 평균 후 sample 평균. 단일 threshold0.5 IoU와 다르다.
- AUC: GT≥0.5에 대한 ROC-AUC.
- SIM: L1 정규화한 soft map의 histogram intersection.
- MAE: soft GT와 확률의 평균 절대차.
- aIoU/AUC/SIM 표는 %, MAE는 raw0~1. aIoU 차이는 %p다.
- 원본 annotation을 공유하는 여섯 조건을 독립 물체로 보거나 단일 seed 차이에 통계적 유의성이 있다고 주장하지 않는다.

## 9. 논문 표·그림과 재현 명령

아래 번호는 최종 보고서의 Table 1–11 및 Figure 1–5에 대응한다. 정량 결과는 저장된 JSON/NPZ에서 생성하고, 정성 사례의 개별 점수를 전체 평균처럼 쓰지 않는다.

데이터와 checkpoint 없이 동봉 결과에서 표/그래프를 재생성하는 명령:

```bash
python tools/reproduce_results.py --results-root results --out outputs/reproduced_results
```

이 도구는 main/local sample metric을 다시 평균해 저장된 값과 대조한다. 부록 표와 비용은 동봉된 결과 snapshot을 사용한다. `outputs/reproduced_results/verification.json`에 검증 오차·출력 SHA가 기록된다.

정성 추천6개를 원본 좌표에서 다시 만드는 명령은 다음과 같다. GPU와 모델 checkpoint가 필요 없다. 데이터 파일 hash가 원래 실험에 쓰인 LASO 원본과 같아야 한다.

```bash
python tools/reproduce_qualitative.py \
  --data-root "$AFFORDANCE_DATA_ROOT/LASO_dataset" \
  --out outputs/figures/qualitative --indices recommended --views front back
```

`--indices all`은 동봉된 85개 사례 전체, `--indices 8724 13836`처럼 지정하면 해당 사례만 렌더링한다. 기본 개별 PNG는 1800×1080이며 `--width`, `--height`로 조정한다. 저장된 예측은 85개 사례의 총313개 model–case 조합이며 모든 사례에 A~E가 전부 있는 것은 아니다. 도구가 Test manifest를 seed42로 재구성하고 sample ID·질문·좌표 SHA·GT SHA·개별 aIoU를 검증한 뒤 shape/GT/각 모델의 개별 원본 PNG와 panel을 만든다. `index.html`과 `verification.json`이 함께 생성된다.

| 논문 항목 | 수치·그림 원본 | 명령 또는 출력 |
|---|---|---|
| Table 1 · 메인 aIoU | `results/tables/main_A_to_E_test.csv` | `python tools/reproduce_results.py --out outputs/reproduced_results` |
| Table 2 · 핵심 local ablation | `local_ablation_main.csv`와 `local_ablation_appendix.csv`의 k8/k24 행 | 같은 명령의 `tables/` 출력 |
| Table 3 · Seen 비용 | `results/cost/cost_summary.csv`의 seen·end_to_end/cached_head 행 | 같은 명령의 `tables/cost_summary.csv`; 새 측정은 10절 |
| Table 4 · 메인 전체 metric | `results/tables/main_A_to_E_test.csv` | 같은 명령의 `tables/main_A_to_E_test.csv` |
| Table 5 · 상세 local ablation | `results/tables/local_ablation_appendix.csv` 및 Ours 행 | 같은 명령의 `tables/local_ablation_appendix.csv` |
| Table 6 · 물체 수·간격·observed/held-out | `results/tables/main_A_to_E_subgroups.csv` | 같은 명령의 동일 이름 CSV |
| Table 7 · 크기·위치 입력 대조 | `results/tables/scale_position_controls.csv` | 같은 명령의 동일 이름 CSV |
| Table 8 · count 및 matched singleton | `appendix_count_matrix_seen.csv`, `appendix_count_matrix_unseen.csv`, `appendix_matched_single_matrix_long.csv` | 같은 명령의 `tables/` 출력 |
| Table 9 · 배치 전이 | `results/tables/appendix_layout_mix.csv` | 같은 명령의 동일 이름 CSV |
| Table 10 · Affogato 초기화 | `results/tables/affogato_initialization.csv` | 같은 명령의 동일 이름 CSV |
| Table 11 · Unseen 비용 | `results/cost/cost_summary.csv`의 unseen·end_to_end/cached_head 행 | 같은 명령의 `tables/cost_summary.csv` |
| Figure 1 · Teaser | `assets/paper_figures/figure_01_teaser.png` | `python tools/export_paper_figures.py --figure 1 --out outputs/paper_figures` |
| Figure 2 · 합성 장면 조건 | `assets/paper_figures/figure_02_dataset.png` | 같은 명령의 `--figure 2` |
| Figure 3 · 메서드 | `assets/paper_figures/figure_03_method.png`, `assets/method/pipeline.png` | 같은 명령의 `--figure 3` 또는 `python tools/export_method_figures.py --out outputs/figures/method` |
| Figure 4 · 개선 사례 | `assets/paper_figures/figure_04_improvements.png` | 같은 명령의 `--figure 4`; 원본 점군 재렌더링은 아래 명령 |
| Figure 5 · 실패 사례 | `assets/paper_figures/figure_05_failures.png` | 같은 명령의 `--figure 5`; 원본 점군 재렌더링은 아래 명령 |

`export_paper_figures.py`는 최종 논문에 사용된 편집 완료 원본 이미지를 출력한다. 수치 재계산이나 새 추론을 실행하는 명령은 아니다. `tools/reproduce_qualitative.py`는 원본 LASO 좌표와 저장 예측에서 개별 이미지를 다시 렌더링하며, 최종 논문의 수작업 PPT 배치와 구분한다. 합성 장면 원본을 다시 렌더링하려면 `python tools/render_dataset_assets.py --manifest "$SCENE_ROOT/test.json" --out outputs/figures/dataset`을 사용한다. 메서드 연산은 `experiments/local_field_ablation.py`에 구현되어 있다.

렌더 도구는 원본 point 좌표·soft GT·저장 예측에서 **직접 렌더링**한다. 기존 panel의 픽셀 crop이 아니다. 회색0→빨강1 공통 범위, 같은 시점/정규화로 비교하며 조명·그림자는 표현만 바꾼다. 선정된 성공/실패는 사례 설명이며 발생 빈도 추정이 아니다.

`experiments/`의 과거 렌더·queue source 일부에는 원래 `/4T/data/affordance` 경로와 결과 folder명이 고정되어 있다. 이 파일은 source 보존본이므로 새 장비에서는 `tools/`의 인자화된 도구를 우선 사용한다. 실행 가능한 경로 인자를 제공하지 않는 과거 파일을 임의의 절대 경로로 바로 실행해서는 안 된다. 원본 point cloud는 ZIP에서 제외하지만 결과 metric과 선정 사례의 point별 예측은 `results/`에 보존한다. 따라서 표는 데이터 없이 재생성하고, 정성 이미지는 LASO 원본과 같은 manifest를 준비한 뒤 동봉 예측으로 렌더링한다. 패키지 이식 변경 목록은 `PATCHES.md`에 있다.

Figure 5의 실패 사례는 Seen Test index 8724/13836의 B→C, index5044/1346의 C→E다. 개선 예시는 index3609(B→C), index5641(C→E)다. 개별 사례 선정 후 모델을 재선택하지 않았다.

## 10. C/E 비용 측정

비용 도구는 저장된 Val-selected C/E를 사용하며 새 학습은 하지 않는다. 같은 GPU, batch1, 물체당2,048점, 같은 6형상/질문, BF16 autocast와 TF32 조건에서 비교한다. 각 형상 warmup3회·측정10회, CUDA synchronize를 포함한 30회 wall-time 중앙값과 PyTorch peak allocated를 보고한다.

```bash
CUDA_VISIBLE_DEVICES=0 python tools/benchmark_ce_cost.py \
  --test-root "$AFFORDANCE_WORK_ROOT/test" --manifest "$SCENE_ROOT/test.json" \
  --cache-root "$AFFORDANCE_WORK_ROOT/cache" \
  --neighbor-root "$AFFORDANCE_WORK_ROOT/neighbors/test" \
  --out "$AFFORDANCE_WORK_ROOT/ce_cost" --warmup 3 --repeats 10
```

`--test-root`의 평가 폴더는 main Test job의 `results.json`과 checkpoint를 가리켜야 한다. `--cache-root` 아래에는 `seen/test`, `unseen/test`가 있다. 제공된 protocol·cost JSON은 실제 실측의 입력과 checkpoint hash를 기록한다. 신규 측정의 결과와 기존 동봉 결과를 구분한다.

- End-to-end: PartField + text + decoder + sigmoid. E는 CPU cKDTree kNN과 이웃 H2D를 포함한다.
- Cached head: GPU상주 feature/neighbor를 재사용하고 PartField 제거. Text encoder는 매번 실행한다. Feature 추출·디스크 I/O를 제외한 값이므로 전체 모델 latency로 쓰지 않는다.
- 별도 feature 추출: PartField 시간을 분리한다. 같은 PF source이므로 C/E PF 측정 변동을 구조 차이로 해석하지 않는다.
- Peak memory: `max_memory_allocated`이며 드라이버 전체 VRAM과 다르다. `max_memory_reserved`도 별도 기록한다.
- 기존 12epoch 학습시간 C/E Seen14.57/18.46분, Unseen10.75/14.56분은 concurrent 부하가 달랐던 관측값이다. 같은 조건의 새 training benchmark라고 쓰지 않는다.
- 전체 Test 평균 속도가 아니라 대표 6형상의 반복 추론 측정이다. 모델/data 로딩, 최초 xyz H2D, metric과 디스크 I/O는 제외한다.

## 11. Affogato 초기화 보조 실험

Table 10은 Affogato 사전학습 후 LASO에서 총 50epoch 미세조정을 완료한 run의 단일 물체 validation-best Seen epoch29 / Unseen epoch17에서 A/B/C/E를 평가한 결과다. B/C/E는 대응 source에서 독립적으로 출발하며 PartField 고정·12epoch·seed42·동일 adaptation update 예산을 사용한다. 별도 사전학습 예산이 있으므로 메인 LASO-only와 같은 전체 학습 비용을 가진 비교로 해석하지 않는다.

전체 Test 14,496개 완료 결과와 source checkpoint SHA256은 `results/affogato_initialization/`에, 표는 `results/tables/affogato_initialization.csv`에 있다. 이전 epoch9/5 초기 checkpoint 실험은 Table 10의 결과가 아니다. 보조 실험 가중치는 공개한 메인 10개에 포함하지 않는다.

## 12. 무결성과 검증 범위

- 파일별 SHA256은 `FILE_MANIFEST.sha256`, 배포 코드 commit은 `SOURCE_COMMIT.txt`에 기록한다.
- 메인 checkpoint 10개의 공개 파일명·선택 epoch·source 의존성·SHA256은 `provenance/checkpoints.json`에 있다.
- 원본 결과의 서버 경로는 출처 기록이며, 제공된 `tools/` 명령은 인자로 지정한 데이터·출력 위치를 사용한다.
- 저장 metric 재집계, CPU 검사와 기존 실제 학습·평가 기록을 검증했다. 다른 장비에서 50epoch 학습 전체를 새로 반복한 검증과는 구분한다. 자세한 검사 결과는 [VERIFICATION.md](VERIFICATION.md)에 있다.
