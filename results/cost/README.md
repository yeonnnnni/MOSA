# C/E 동일 조건 추론 비용 실측

이 문서는 기존 Val-selected C/E checkpoint를 다시 학습하지 않고 추론 비용만 측정한 결과다. C는 다중 물체 추가 학습, E는 같은 다중 물체 추가 학습에 local 8/24를 추가한 Ours다.

## 측정 조건

- GPU: NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 물리 GPU 0 한 장.
- Batch 1, 물체당 2,048점. 2물체 4,096점 / 3물체 6,144점, 각 조건에서 서로 다른 대상 형상 3개를 사용했다.
- 같은 입력·질문·점 순서·정규화·precision을 C/E에 사용했다. 물체 ID와 GT는 모델 입력에 사용하지 않았다.
- 각 형상에서 warmup 3회 후 10회 측정했다. 표의 시간은 3형상 × 10회, 총 30회 wall time의 중앙값이다. 반복 전후 CUDA synchronize를 수행했으며 CUDA event 시간도 JSON에 기록했다.
- model.eval(), torch.inference_mode(), CUDA BF16 autocast, FP32 입력/모델, TF32 허용. Text tokenizer와 encoder는 매 호출 실행하고 text feature는 캐시하지 않았다.
- 디스크 I/O, 모델/데이터 로딩, 최초 입력 xyz H2D, metric 계산은 제외했다. E의 온라인 kNN 경로에 포함된 CPU 계산과 이웃 H2D는 측정에 포함했다.
- Peak memory는 PyTorch max_memory_allocated이며 모델 가중치와 GPU상주 입력/feature/neighbor buffer를 포함한다. 같은 6개 진단 입력 buffer가 두 모델에 상주하는 동일 조건이다. max_memory_reserved는 CSV/JSON에 별도 제공한다. 드라이버가 보고하는 전체 VRAM과 다르다.
- PartField 전체 파라미터 106,890,240개, C 전체 448,359,554개 / E 전체 448,414,062개. E의 추가 local 파라미터는 54,508개다.

## 전체 추론 비용

End-to-end는 PartField + text + affordance decoder + sigmoid 전체다. E에는 원래 forward의 CPU cKDTree 이웃 탐색도 포함된다.

| 설정 | 물체 수 / 점 수 | C 전체 추론 ms | E 전체 추론 ms | E 추가 시간 ms | C peak GiB | E peak GiB |
|---|---|---:|---:|---:|---:|---:|
| Seen | 2 / 4,096 | 50.05 | 60.79 | +10.74 | 2.050 | 2.050 |
| Seen | 3 / 6,144 | 50.24 | 66.76 | +16.51 | 2.055 | 2.055 |
| Unseen | 2 / 4,096 | 49.97 | 61.46 | +11.49 | 2.050 | 2.050 |
| Unseen | 3 / 6,144 | 50.39 | 67.15 | +16.76 | 2.055 | 2.055 |

## Feature와 이웃을 재사용할 때의 head 비용

이 표는 PartField feature와 E의 kNN 이웃을 미리 계산해 GPU에 올려둔 상태다. PartField와 이웃 생성·디스크 읽기 비용이 빠지므로 전체 추론 비용으로 표기하면 안 된다. Cached head 측정 전 PartField 모듈을 제거하고 gc.collect()/empty_cache()를 실행했다. Text 인코딩은 포함한다.

| 설정 | 물체 수 | C cached head ms | E cached head ms | C peak GiB | E peak GiB | E head + online kNN ms |
|---|---:|---:|---:|---:|---:|---:|
| Seen | 2 | 4.80 | 5.37 | 1.366 | 1.371 | 17.02 |
| Seen | 3 | 4.70 | 5.76 | 1.375 | 1.385 | 22.85 |
| Unseen | 2 | 4.62 | 5.38 | 1.366 | 1.371 | 16.98 |
| Unseen | 3 | 4.66 | 5.71 | 1.375 | 1.385 | 22.94 |

해석: local 자체의 cached head 증가는 약 0.57–1.06 ms다. 현재 구현에서는 CPU kNN을 매번 다시 만드는 비용이 더 크다. 따라서 반복 실험에서 feature와 이웃 캐시를 재사용하면 빠르지만, 이를 모델 전체의 속도 향상으로 해석하지 않는다.

## PartField 특징 추출 비용

| 설정 | 물체 수 | C의 고정 PartField ms | E의 고정 PartField ms |
|---|---:|---:|---:|
| Seen | 2 | 45.35 | 46.14 |
| Seen | 3 | 45.64 | 46.36 |
| Unseen | 2 | 45.70 | 46.32 |
| Unseen | 3 | 45.94 | 46.69 |

같은 설정의 C/E는 PartField source checkpoint SHA256이 같으며 동일 모듈을 사용한다. 약 1 ms 내외의 추출시간 차이는 새로운 구조의 차이가 아니라 서로 다른 측정 시점의 실행 변동으로 보아야 한다. PartField stage의 메모리는 전체 모델이 GPU에 올라가 있는 상태의 peak이므로 PartField만의 가중치 메모리로 쓰면 안 된다.

## 학습시간: 기존 관측값만 참고

아래는 이전 12 epoch 추가 학습 로그의 전체 실행시간이다. PartField feature 추출은 제외되고 validation/checkpoint 기록이 포함된다. 서로 다른 시점과 동시 실행 부하가 있었으므로 동일 조건의 독립 속도 비교로 주장하지 않는다. 신규 학습은 실행하지 않았다.

| 설정 | C 12 epoch 관측 분 | E 12 epoch 관측 분 |
|---|---:|---:|
| Seen | 14.57 | 18.46 |
| Unseen | 10.75 | 14.56 |

## 검증과 해석 범위

- C/E checkpoint SHA256과 공통 PartField source SHA256을 검증했다. 저장된 Val-selected Seen epoch 11, Unseen epoch 9를 사용했다.
- 24개 model×input 조합에서 출력 shape, finite 값, 원래 입력 정규화를 검증했다. 최대 정규화 좌표 오차는 1.20e-7 이내였다.
- E에 사용하는 원래 neighbor cache와 온라인 cKDTree 결과는 모든 점에서 완전히 일치했다.
- 기존 FP16 feature cache와 batch 1 온라인 BF16 PartField 출력은 bitwise 동일하지 않다. 24개 조합에서 feature 평균 절대차 최대 0.00330, 점수 최대 절대차 0.01565였다. 기존 추출 batch/AMP와 FP16 저장 차이가 있으므로 두 경로를 구분해서 제시했다. 이 실측은 논문 정량 Test 성능을 대체하거나 checkpoint를 재선택하는 평가가 아니다.
- 대표 형상 6개의 반복 추론 비용이며 전체 Test 14,496개 평균 속도 또는 독립 학습 반복 통계가 아니다.
- torch 2.11.0+cu128, CUDA 12.8, Python 3.13.9. 정확한 환경은 protocol.json과 cost_results.json 참조.

## 파일과 재실행

- cost_summary.csv: 조건별 요약표, cost_parameters.csv: 파라미터 수와 checkpoint 출처.
- cost_results.json: 반복별 wall/CUDA event 시간, memory, 검증값 전체.
- benchmark_ce_cost.py: 새 학습 없이 기존 checkpoint로 비용을 다시 측정하는 스크립트.
- benchmark.log: 실제 실행 로그, protocol.json: 사전에 고정한 측정 조건.
- training_observed.json: 과거 12 epoch 실행시간의 출처와 SHA256.

프로젝트 루트에서 실행:

```bash
source scripts/env.sh
CUDA_VISIBLE_DEVICES=0 python tools/benchmark_ce_cost.py --test-root "$AFFORDANCE_WORK_ROOT/test" --manifest "$SCENE_ROOT/test.json" --cache-root "$AFFORDANCE_WORK_ROOT/cache" --neighbor-root "$AFFORDANCE_WORK_ROOT/neighbors/test" --out "$AFFORDANCE_WORK_ROOT/ce_cost" --warmup 3 --repeats 10
```
