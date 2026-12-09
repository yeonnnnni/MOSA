# 제출 코드 검증

2026-12-09에 아래 항목을 확인했다.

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

메인 checkpoint 10개는 공개 Hugging Face 저장소의 SHA256과 파일 크기가 원본 목록에 모두 일치했다. 로그인 없는 inventory 접근과 Ours 파일 다운로드에 HTTP200 응답을 확인했다. 공개 GitHub Pages의 HTML·JavaScript·스타일·논문 PDF와 checkpoint 목록도 HTTP200으로 확인했다.

Table 1–11 및 Figure 1–5의 파일·명령 대응은 `REPRODUCIBILITY.md` 9절에 있다. 그림 내보내기는 최종 논문 원본을 복사하며, 점군 재렌더링과 구분한다. 새 학습은 외부 LASO 데이터·공식 encoder 자산·GPU가 필요하다. 다른 머신에서 전체 50epoch 학습을 새로 완료한 검증은 수행하지 않았다.
