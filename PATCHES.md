# 제출본의 경로 이식 변경

이 문서는 원래 실험 코드와 제출본의 차이를 설명한다. 제출본에서 tensor 연산, 모델 구조, loss, seed, epoch, checkpoint 선택 규칙은 바꾸지 않았다.

- `experiments/repro_paths.py`: 출력 디스크를 `AFFORDANCE_OUTPUT_ROOT`로 지정한다. 기본값은 이 폴더의 `outputs/`이다. 원래 `/4T/data/affordance` 전용 guard를 같은 포함 검사로 대체했다.
- compact checkpoint가 기록한 원본 `source_checkpoint` 파일은 원래 경로, `AFFORDANCE_CHECKPOINT_DIR`의 원래 파일명, `provenance/checkpoints.json`의 같은 SHA256에 대응하는 파일명 순서로 찾는다. 기본 디렉터리는 `weights/`이다. checkpoint 자체를 수정하지 않으며 SHA256 검사를 유지한다.
- `AFFORDANCE_SOURCE_ROOT`는 원본 LASO의 `objects_*.pkl`, `anno_*.pkl`, `Affordance-Question.csv`가 있는 디렉터리이다. 저장된 manifest의 머신별 원본 경로를 대체하며 원본 파일 SHA256 검사를 유지한다.
- 위 경로 변경은 메인 B/C/D/E와 feature cache, Test, 물체 수·배치·크기 대조군 및 관련 compact loader에 적용했다. 구체적인 원본/제출본 차이는 `provenance/portability_changes.json`에 기록했다.
- `tools/benchmark_ce_cost.py`는 원래 비용 측정 코드를 복사해 입력 위치를 `--test-root`, `--manifest`, `--cache-root`, `--neighbor-root`로 받도록 했다. C/E, Seen/Unseen, 대표 6개 장면, warmup 3회 및 반복 10회, 측정 stage와 정밀도는 유지했다. 저장된 Test 결과가 참조하는 checkpoint는 SHA256 inventory로 찾는다. 실제 측정에는 GPU와 외부 checkpoint·feature cache·원본 데이터가 필요하다.
- `tools/render_dataset_assets.py`, `tools/render_construction_pipeline.py`는 같은 sphere renderer와 실제 v3 좌표·GT를 사용한다. `--manifest`, `--out`을 지원하고 원본 위치별 `source_scripts/` 복제 의존을 제거했다. 한글 폰트가 없으면 기본 영문 폰트로 실행할 수 있다. construction 그림은 별도 출력 폴더에서도 실행 가능하다.

검증: 수정된 경로 모듈 AST parse, 주요 13개 모듈 CPU import, checkpoint 이동·올바른 SHA lookup·잘못된 SHA 거부·허용 출력 루트 검사·원본 데이터 경로 override를 통과했다. 위 세 도구의 `--help`와 문법 검사를 통과했다. 원본 v3 Test index 6886 (`test_a001147_n3_close`)의 6,144점과 원래 GT를 읽어 CPU에서 sphere PNG를 생성해 확인했다. 이 검증에서 GPU 학습이나 추론은 실행하지 않았다.

추가 제출 도구:

- `scripts/env.sh`는 서버 전용 Conda/driver 설정을 제거하고 portable 환경변수를 설정한다.
- `tools/prepare_public_assets.py`는 원래 실험의 공개 encoder/tokenizer revision을 고정하며 로컬 manifest를 생성한다. 제출본 `espresso/espresso/model.py`의 Recap 초기화는 이 로컬 model config·weight·tokenizer를 사용한다. transformer 구조와 text 처리, decoder 구조는 유지한다. 새 머신의 50epoch 전체 재현을 다시 수행한 것은 아니다.
- `tools/run_main.py`는 A~E의 동일 source checkpoint와 실제 학습 인자를 구성한다. 기본은 명령 출력이다. 실행을 지정하면 manifest/cache/train/Val-selected Test 순으로 진행한다. GPU0/1/2만 받는다.
- `tools/reproduce_results.py`, `tools/reproduce_qualitative.py`는 동봉된 실제 결과와 별도 LASO 원본으로 표/그림을 재생성한다. 원본 데이터와 checkpoint는 포함하지 않는다.
- `assets/method/pipeline.png`는 최종 메서드 그림이며 `tools/export_method_figures.py`가 이를 출력 폴더로 복사한다. `tools/export_paper_figures.py`는 최종 논문 Figure 1–5 원본을 출력한다.
