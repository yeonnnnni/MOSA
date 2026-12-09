# 논문 정량 결과

MOSA의 메인 비교와 ablation 결과다. 저장된 평가 결과만 읽어 정리했으며 새로운 학습·추론·Test 선택은 하지 않았다. 전체 결과표와 개별 정성 사례 점수는 서로 다르다. 정성 사례의 aIoU를 전체 평균처럼 발표하지 않는다.

## 메인 결과

1. [메인 A~E](MAIN_RESULTS.md): 전체 Test14496, aIoU/AUC/SIM/MAE, 효과 크기, 공정 비교 설명.
2. [local ablation](LOCAL_ABLATION.md): Table 2는 no-adapter/center-only/random/k8/k24/full 비교이며, Table 5는 feature별 상세 비교다.
3. [크기·위치 진단](SCALE_POSITION_CONTROLS.md): 같은 대상 점/GT를 짝지은 입력 조건 진단.
4. [비용 자료 연결](COST_REPORT.md): 별도 직접 측정 cost 폴더를 사용.

## 부록 자료

- [count train/Test 매트릭스](APPENDIX_COUNT_ABLATION.md): 별도8490 Test. 메인 Test와 다름.
- [크기·위치를 맞춘 단독 학습 대조군](APPENDIX_MATCHED_SINGLE.md): S_n의 실제 학습 물체는1개이며 M_n은 n개.
- [배치 혼합 학습](APPENDIX_LAYOUT_MIX.md): count8490/layout3456 두 suite 구분.
- [초기 부분집합 선택 주의](APPENDIX_ORIGINAL_SUBSET_NOTE.md): 혼합 Val 선택의 초기 탐색 결과는 엄격한 count 일반화와 구분.

## 숫자 사용법

- `main_A_to_E_test.csv`는 그래프·표용 정확한 원수치다. 표시용은 소수점2자리(aIoU/AUC/SIM), MAE4자리 정도를 권장한다.
- aIoU/AUC/SIM은 percent, MAE는 raw0~1이다. 차이는 aIoU/AUC/SIM에서 %p로 표시한다.
- aIoU는 GT≥0.5에 대해 예측 임계값0~1의20개에서 IoU를 구해 평균한 뒤 표본 평균을 낸 값이다. 단일0.5 IoU가 아니다.
- AUC는 GT≥0.5 이진 정답에 대한 ROC-AUC다. SIM은 L1 정규화한 두 map의 histogram intersection이며, MAE는 soft GT와 확률의 평균 절대 차이다.
- main은 원래 LASO의 Seen/Unseen 학습 설정별 모델이다. Unseen 전체 Test가 전부 heldout object–affordance 조합은 아니다. `main_A_to_E_subgroups.csv`에서 heldout을 별도로 확인한다.
- 단일 seed42이며 seed 반복·유의성 검정은 없다. 극단적인 정성 사례는 대표 평균이나 오류 비율의 증거가 아니다.

`source_reports/`에는 원본 보고와 주요 결과 JSON만 복사했다. 이 파일 안의 `/4T/...` 경로는 생성 환경의 출처 기록이며 패키지 외부 파일에 접근해야 읽을 수 있다는 뜻이 아니다. 데이터셋·점좌표·feature cache·checkpoint·optimizer·환경·장황한 실행로그는 이 폴더에 포함하지 않았다.

원본 파일과 패키지 사본의 SHA256은 [source_reports/provenance.json](source_reports/provenance.json)에 있다. CSV는 Excel에서도 한글이 보이도록 UTF-8 BOM을 사용했다.

- [Affogato 초기화 결과](affogato_initialization.csv): Table 10의 완료된 전체 Test 결과.
