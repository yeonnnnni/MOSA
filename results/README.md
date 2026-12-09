# 제출용 고정 결과 snapshot

이 폴더는 완료된 실험의 작은 수치 결과와 선택 사례의 예측 score를 담는다. 데이터셋, 원본 point cloud, GT 배열, 학습 가중치, optimizer, feature cache는 포함하지 않는다. JSON의 원래 절대경로는 실행 출처 기록이며 표 재생성에 그 경로가 필요하지 않다.

- `tables/`: 메인 A~E, local ablation, 크기·위치 대조, 물체 수·배치·matched-single 부록 표와 원본 결과 보고서.
- `main_test/`: 48개 고정 조건의 평가 JSON, checkpoint 선택 기록과 14,496행의 표본별 metric. `sample_metrics.npz`에는 점좌표·GT·예측 map이 없고 aIoU/AUC/SIM/MAE 및 표본 식별자만 있다.
- `cost/`: 동일 장치·입력·정밀도에서 측정한 C/E batch1 추론시간과 최대 GPU 메모리. `cached_head`는 PartField와 이웃 cache를 사용하고, `end_to_end`는 PartField와 E의 온라인 이웃 계산을 포함한다. `training_observed.json`의 추가 학습시간은 동시 부하가 달랐으므로 공정한 단독 속도 측정으로 해석하지 않는다.
- `qualitative/`: Seen Test에서 선택한 85개 사례의 메타데이터와 313개 point-wise 예측 score 배열. LASO 원본 점군·GT는 별도 다운로드 후 동일 장면 규칙으로 복원해야 한다. 예측 score 파일만으로 물체의 형태를 그릴 수는 없다.

표·그래프를 새 학습이나 GPU 없이 재생성:

```bash
python tools/reproduce_results.py --out outputs/reproduced_results
```

이 명령은 메인 A~E와 핵심 local 표를 표본 metric에서 재집계하여 snapshot과 대조하고, 모든 CSV의 Markdown 표 및 메인/local/크기·위치/비용 PNG·PDF를 만든다. 나머지 부록 CSV는 고정 결과 snapshot의 정확한 수치를 사용한다. 이는 결과 재집계이며 모델 Test를 새로 실행한 것이 아니다.

선정 개선 2개·실패 4개의 원본 개별 이미지 및 비교 panel 재생성:

```bash
python tools/reproduce_qualitative.py --data-root /path/to/LASO_dataset --out outputs/figures/qualitative
```

전체 85개는 `--indices all`, 일부는 `--indices 8724 13836`으로 지정한다. 기본 1800×1080 PNG의 전·후면을 만들며 각 점을 직접 구로 렌더링한다. `shape`, `shape_gray`, `GT`, `GT_binary`, 보존된 A~E 개별 map이 각각 저장된다. 기존 panel을 자르는 방식이 아니다. 원본 데이터 SHA, 재구성 좌표·GT SHA, 각 사례 aIoU가 기존 결과와 일치해야만 완료된다. 메인 14,496개 전체 Test와 부록 물체 수 8,490개 Test는 서로 다른 평가집합이다.

추천 사례는 Test index 3609, 5641(개선), 8724, 13836(B→C 악화), 5044, 1346(C→E 악화)이다. 사례는 설명을 위해 선택했으며 평균 성능이나 실패 비율의 대표 표본이라고 해석하지 않는다. 모든 실험은 단일 seed42이고 메인 E를 Ours로 유지한다.
