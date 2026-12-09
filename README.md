# MOSA: Multi-Object Scene Affordance Grounding

프로젝트 페이지: https://yeonnnnni.github.io/MOSA/

코드: https://github.com/yeonnnnni/MOSA · checkpoint 목록: [CHECKPOINTS.md](CHECKPOINTS.md) · 논문: [PDF](https://yeonnnnni.github.io/MOSA/assets/paper.pdf)

GitHub Pages는 `main` branch의 `docs/`를 사용한다. 기존 실험 폴더와 제출 ZIP에서 분리해 만든 공개본이다. 연구 결과의 메인 방법은 LASO-only multi-object + local이며, Affogato 초기화는 보조 비교다. checkpoint 공개 상태는 별도로 기록한다. 가중치 공개 범위는 메인 A/B/C/D/E의 Seen/Unseen 10개이며, ablation·보조 실험 가중치는 제외한다.

---

# Team 05 · T14 최종 코드

LASO 단일 물체 기반 Espresso-3D 재구현을 다중 물체 장면으로 확장하고, **다중 물체 추가 학습 효과(B→C)**와 **local residual 추가 효과(C→E)**를 구분해 평가한 코드다. 최종 메인 방법은 **E**다. Espresso 저자의 공식 구현이나 논문 성능의 완벽 재현을 주장하지 않는다.

## 먼저 확인할 사항

- ZIP에는 source, 설정, 실행 도구, 결과 요약·sample metric·선정 사례 예측과 재현 문서를 포함한다. LASO 원본, 합성 point cloud, feature/이웃 cache, 학습 checkpoint, optimizer, 가상환경과 인증 정보는 포함하지 않는다.
- 외부 데이터·공식 encoder 가중치는 별도로 준비해야 한다. 학습된 checkpoint의 목록과 공개 상태는 [CHECKPOINTS.md](CHECKPOINTS.md) 및 `provenance/checkpoints.json`에서 확인한다. 공개 완료된 파일은 `tools/download_checkpoints.py`로 받는다.
- 메인 A는 LASO 단일 물체 학습에서 PartField까지 미세조정한 모델이다. **B~E 추가 학습 단계에서는 이 PartField를 고정**하고 text encoder·decoder와 해당하는 local을 학습한다.
- 메인 전체 Test는 **14,496개 질문–장면 조합**이다. 원본 단일 물체 Test 2,416개 및 부록 count Test 8,490개와 섞지 않는다.
- GPU는 한 실행당 명시적으로 지정한다. 원래 장비에서는 **0/1/2만 사용하며 GPU 3은 사용하지 않는다**.

## 주요 코드

| 경로 | 역할 |
|---|---|
| `espresso/espresso/model.py` | PartField, Recap-CLIP, Espresso-3D decoder와 point별 예측 |
| `espresso/espresso/data.py`, `metrics.py` | LASO 데이터 처리, loss와 평가 지표 |
| `espresso/partfield/` | 기존 checkout에 포함된 PartField 관련 source |
| `experiments/train_espresso_vision_finetune.py` | LASO-only 단일 물체 A 학습 |
| `experiments/scene_dataset_v3.py` | 최종 2/3물체 합성 장면 규칙과 manifest 생성 |
| `experiments/cache_scene_v3_training.py` | 고정한 A의 PartField로 장면 feature 추출 |
| `experiments/cache_local_neighbors_v3.py` | 전체 장면에서 공간 kNN 이웃 생성 |
| `experiments/local_field_ablation.py` | local 및 핵심 ablation 연산 |
| `experiments/train_scene_v3_frozen.py` | C: local 없는 다중 물체 추가 학습 |
| `experiments/train_scene_v3_ablation.py` | B/D/E 및 local ablation 추가 학습 |
| `experiments/evaluate_scene_v3_test.py` | Val로 고정한 checkpoint의 전체 Test 평가 |
| `tools/reproduce_results.py` | 동봉된 결과를 검증하고 표/그래프를 CPU에서 재생성 |
| `tools/reproduce_qualitative.py` | LASO 원본과 동봉된 예측으로 개별 정성 이미지 재생성 |
| `tools/prepare_public_assets.py` | revision을 고정한 공식 encoder 자산 준비 |
| `tools/run_main.py` | A~E 실행 계획 확인 및 실행 |
| `results/` | 메인 Test 결과·metric, 정량표, 비용 실측, 선정 사례 예측 |
| `REPRODUCIBILITY.md` | 데이터·초기화·학습·평가·표/그림 재생성 상세 |

구체적인 패키지 포함 파일과 SHA256 목록은 `FILE_MANIFEST.sha256`을, 수행한 검사는 `VERIFICATION.md`를 기준으로 한다. 원래 학습 source를 임의 변경하지 않고 필요한 실행 경로를 재설정해야 한다.

## 실험 환경

실측 환경은 Python **3.13.9**, PyTorch **2.11.0+cu128**, CUDA runtime **12.8**, NVIDIA **RTX PRO 6000 Blackwell Max-Q Workstation Edition**이다. 설치 명령은 [environment/INSTALL.md](environment/INSTALL.md), 핵심 의존성은 `environment/requirements.txt`, 실제 전체 버전은 `environment/package_versions.json`에 있다. 원래 서버의 절대 경로·Conda activation 설정을 다른 장비에 그대로 복사하지 않는다.

## 가장 짧은 실행 순서

**저장된 결과표·그래프만 다시 만들 때는 GPU·데이터·checkpoint가 필요 없다.** NumPy와 matplotlib가 설치된 Python에서 실행한다.

```bash
python tools/reproduce_results.py --out outputs/reproduced_results
```

새 데이터 생성·학습·추론은 다음 순서다.

패키지 루트에서 사용할 Python 환경을 활성화한 뒤 실행한다. 아래 변수는 예시이며 실제 저장 위치로 바꾼다.

```bash
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/espresso:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export AFFORDANCE_DATA_ROOT="$PWD/data"
export AFFORDANCE_WORK_ROOT="$PWD/work"
export AFFORDANCE_OUTPUT_ROOT="$AFFORDANCE_WORK_ROOT"
export WANDB_MODE=disabled
mkdir -p "$AFFORDANCE_DATA_ROOT" "$AFFORDANCE_WORK_ROOT"

# 1. 공개 LASO 데이터 준비
python scripts/prepare_laso.py --data-dir "$AFFORDANCE_DATA_ROOT"

# 2. 최종 v3 규칙으로 source split을 유지한 합성 manifest 생성
python -m experiments.scene_dataset_v3 \
  --source "$AFFORDANCE_DATA_ROOT/LASO_dataset" \
  --out "$AFFORDANCE_WORK_ROOT/datasets/scene_v3" --seed 42

# 3. 학습 없이 local 연산의 CPU 검사
CUDA_VISIBLE_DEVICES='' python -m experiments.test_local_field_ablation
```

그다음 **공식 encoder 자산 준비 → A 준비/학습 → A별 feature·이웃 cache → B/C/D/E 학습 → Val-selected Test** 순서다. 예를 들어 A Seen을 이미 준비했다면 E의 cache·추가 학습·Test 전체 계획을 다음처럼 확인한다. 아래 명령은 계획만 출력하고 실험은 실행하지 않는다.

```bash
python tools/prepare_public_assets.py --dry-run
python tools/run_main.py --condition E --setting seen --gpu 0 \
  --data-root "$AFFORDANCE_DATA_ROOT/LASO_dataset" \
  --work-root "$AFFORDANCE_WORK_ROOT" \
  --source-checkpoint "$AFFORDANCE_WORK_ROOT/A_seen/ckpt/best.pt"
```

공식 자산을 실제 받으려면 첫 명령에서 `--dry-run`을 빼고, 실제 학습하려면 두 번째 명령에 `--execute`를 추가한다. `--stage cache/train/test`로 단계별 실행도 가능하다. A가 없으면 `--condition A`로 50epoch 단일 학습부터 시작한다. 필요한 모든 인자와 checkpoint 의존성은 [재현 문서](REPRODUCIBILITY.md)에 있다. 예시의 계획 출력만으로 전체 논문 실험이 실행되지는 않는다.

## 메인 비교와 기준값

모든 B~E는 같은 설정의 A에서 **독립적으로** 출발한다. C를 학습한 뒤 E로 이어 학습하지 않는다. 같은 annotation 노출·optimizer update 예산을 맞추며, 실제 wall time까지 같다는 뜻은 아니다.

| 조건 | 추가 학습 입력 | local | Seen Test aIoU % | Unseen Test aIoU % |
|---|---|---|---:|---:|
| A | 없음 | 없음 | 6.1131 | 5.1085 |
| B | 단일 물체 | 없음 | 6.1131 | 5.2328 |
| C | 다중 물체 | 없음 | 15.5916 | 12.9315 |
| D | 단일 물체 | full | 6.1644 | 5.3822 |
| **E · Ours** | **다중 물체** | **full** | **16.2208** | **13.5285** |

Checkpoint는 Quick Val 1,200개에서 선택하고 전체 Val 7,290개를 추가 평가했다. Test로 epoch를 고르지 않는다. Seen B는 epoch 0이 선택되어 A와 같은 예측이다. 단일 seed 42 결과이며 seed 반복이나 유의성 검정은 수행하지 않았다.

Affogato 출발점 실험은 보조 실험이다. 과거 epoch 9/5 초기 모델의 보조 결과와 50epoch 학습 후 Val-best Seen epoch 29 / Unseen epoch 17을 출발점으로 한 후속 실행을 구분한다. 메인 LASO-only E를 대체하지 않는다.

## 제출 전에 남은 확인

1. 최종 paper의 실제 table/figure 번호를 `REPRODUCIBILITY.md`의 내용별 대응표에 연결한다.
2. `provenance/checkpoints.json`의 공개 상태와 다운로드 링크를 확인한다. 제출 ZIP 안에 checkpoint를 넣지 않는다.
3. 이 공개 저장소의 commit은 `git rev-parse HEAD`로 확인한다. 기존 제출 snapshot의 파일 hash는 source 기록으로 보존한다.

