# 소스 구성 안내

최종 main은 LASO-only A~E이며 E가 Ours다. `README.md`, `REPRODUCIBILITY.md`, `configs/main_protocol.json` 순서로 확인한다.

- 권장 진입점: `tools/run_main.py`(명령 검토/실행), `tools/prepare_public_assets.py`, `tools/reproduce_results.py`, `tools/reproduce_qualitative.py`.
- main 데이터: `experiments/scene_dataset_v3.py`; 원본 split을 유지한 manifest/정규화/GT 구성.
- 모델: `espresso/espresso/model.py`, `experiments/local_field_ablation.py`.
- 추가 학습: `train_scene_v3_frozen.py`(C), `train_scene_v3_ablation.py`(B/D/E/local ablation).
- 학습된 PF cache: `cache_scene_v3_training.py`, `cache_espresso_snapshot.py`; 이웃 cache: `cache_local_neighbors_v3.py`.
- 최종 평가: `evaluate_scene_v3_test.py`, `run_scene_v3_test_job.py`.
- 물체 수/배치/같은 크기·위치 단독 대조군: `*count*`, `*layout*`, `*matched_single*`, `evaluate_test_controls_v3.py`; 조건별 저장 결과는 `results/tables/` 및 원본 수치 기록에 대응한다.
- `experiments/`와 `scripts/`에는 이전 exploratory 실험과 당시 queue도 보존했다. 파일이 포함되어 있다는 이유로 최종 방법으로 사용한 것은 아니다. 과거 `local_aug`, object-conditioning F~L, GPU관리기·자동 예약 파일은 권장 진입점이 아니다. 최종 학습·평가 진입점은 `tools/run_main.py`다.
- `assets/method/`는 편집 가능한 SVG/PPTX와 확정 PDF다. 데이터/정성 그림은 원본 point에서 별도로 재생성한다.

`provenance/original_runs/`는 실제 실험 설정의 출처 기록이다. 그 안의 서버 절대경로는 재현 명령이 아니다. 이동한 데이터/가중치는 문서의 환경변수와 checkpoint inventory로 지정한다. 제출본 경로 수정 내역은 `PATCHES.md`와 `provenance/source_changes.json`에 기록한다.
