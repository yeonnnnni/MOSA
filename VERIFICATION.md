# 제출 코드 검증

2026-12-09에 제출 copy에서 아래를 확인했다. 원본 실행 중인 source와 GPU 작업은 변경하지 않았다.

- Python source 239개 AST 검사 통과.
- local 초기 동등성·gradient·이웃/descriptor, Test 표본 순서·집계·checkpoint 선택 검사 등 unittest 12개 통과.
- A trainer의 gradient accumulation CPU 검사: loss 오차 최대 2.22e-16, gradient 오차 최대 4.34e-19. CUDA 초기화 없음.
- 주요 경로 모듈 13개 import, checkpoint 이동·SHA 일치 검색·잘못된 SHA 거부·허용 출력 경계 검사 통과.
- A~E × Seen/Unseen 총10개 실행 계획에서 source/epoch/global batch/domain/local/patience 인자 검사. 실제 새 학습은 실행하지 않음.
- 공개 자산 준비 도구를 기존 HF cache와 고정 revision으로 네트워크 없이 실행해 manifest/config 생성 확인.
- main/local 저장 metric 재집계 최대 오차 5.12e-13. 표와 그래프 5종 PNG/PDF 생성 확인.
- 정성 85개 사례의 sample ID·질문·xyz/GT SHA와 총313개 예측의 aIoU 전수 일치(최대 오차0).
- 원본 point에서 개별 sphere PNG 및 panel 생성·시각 확인. 데이터 구성 그림용 원본 6144점 sphere 렌더도 확인.
- 결과 NPZ49개에는 원본 좌표·GT 배열·feature cache·checkpoint가 없다.
- 인증정보 패턴 검사에서 실키로 의심되는 파일 없음. 가중치·데이터·가상환경·Git 디렉터리·pycache 제외.

ZIP은 CRC 및 파일 SHA256 검사를 거친다. 파일별 기준은 `FILE_MANIFEST.sha256`, 자세한 결과 검증은 `results/smoke_validation/`, 정적·실행 계획 검사는 `provenance/code_smoke.json`이다.

다른 머신에서 50epoch 전체 학습을 새로 완료해 검증한 것은 아니다. 새 학습에는 별도 원본 데이터·공개 encoder 자산·GPU가 필요하다. 학습 checkpoint 공개 URL과 최종 paper의 Table/Figure 번호는 제출 전 등록해야 한다. 현재 root Git HEAD가 없으며 실제 원격 commit을 임의로 기입하지 않았다. repository 링크 제출은 선택 항목이다.
