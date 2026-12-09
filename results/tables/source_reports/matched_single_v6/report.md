# 크기·위치를 맞춘 단독 학습과 다중 학습 비교

갱신: `2026-12-08T14:02:25.539845+00:00` · 완료 **8/8쌍**. 미완료·부분 평가·감사 실패는 수치 비교에 넣지 않았다.

**S_n**: n개 장면에서 대상 물체가 갖는 크기와 위치를 그대로 유지한 2,048점 단독 입력으로 추가 학습한다. PartField 특징도 이 단독 입력에서 다시 추출하며, 학습 중 PartField/decoder 위치 인코딩의 재정규화를 우회한다.

**M_n**: 기존 n개 물체 장면으로 추가 학습한 E 구조 모델이다. 이미 선택한 checkpoint를 바꾸지 않는다. 두 모델 모두 E full, 동일 LASO-only source baseline, 같은 annotation·질문·12epoch·macro64·원래 장면 n 기준 microbatch 분할을 사용한다.

**선택·평가:** 둘 다 같은 전체 장면 n-Val 873개로 checkpoint를 선택한다. Test에서는 둘 다 표준 whole-scene 입력을 사용하며, 같은 8,490표본의 같은 point set·질문·GT에서 채점한다. 다른 물체 점들의 GT는 모두 0이다.

**해석 범위:** 크기·위치를 맞춘 단독 학습 대조군이지만, 다중 입력 문맥과 distractor 음성점에 대한 loss 구성이 함께 달라진다. 순수한 문맥의 인과 효과로 단정할 수 없다. 이전의 `count_scale_controls_v4`는 고정 모델의 추론 입력을 바꾼 실험이고, 이번 S_n은 새로 학습한 모델이다.

## 주 비교: 학습한 물체 수와 같은 Test 조건

Δ가 양수이면 해당 Test 조건에서 M_n의 aIoU가 높다. aIoU는 %, Δ는 %p다.

| 설정 | 학습 n | S_n | M_n | Δ=M−S | S/M 선택 epoch | 상태 |
|---|---:|---:|---:|---:|---|---|
| seen | 2 | 8.0718 | 14.1964 | +6.1246 | 5/8 | 완료 |
| seen | 3 | 4.7755 | 12.0396 | +7.2641 | 5/8 | 완료 |
| seen | 4 | 3.7133 | 10.1965 | +6.4832 | 5/9 | 완료 |
| seen | 5 | 2.4032 | 9.5760 | +7.1728 | 8/8 | 완료 |
| unseen | 2 | 6.5306 | 12.0825 | +5.5519 | 8/9 | 완료 |
| unseen | 3 | 3.6206 | 9.1635 | +5.5429 | 11/9 | 완료 |
| unseen | 4 | 2.7290 | 8.6323 | +5.9033 | 9/9 | 완료 |
| unseen | 5 | 1.7443 | 7.6250 | +5.8806 | 7/9 | 완료 |

![S/M 동일 count 비교 및 전이 차이](/4T/data/affordance/runs/matched_single_count_v6_20261208_2150/report.png)

## Test 물체 수 2~6으로 전이

각 칸은 **S aIoU / M aIoU (Δ)**다. 같은 학습 모델을 Test count별로 나누어 평가한 값이며, Test 점수로 모델을 다시 고르지 않는다.

### seen

| 학습 n | Test2 | Test3 | Test4 | Test5 | Test6 |
|---:|---:|---:|---:|---:|---:|
| 2 | 8.072 / 14.196 (+6.125) | 3.895 / 9.685 (+5.790) | 2.900 / 7.326 (+4.425) | 1.795 / 4.996 (+3.201) | 1.386 / 3.476 (+2.090) |
| 3 | 8.809 / 12.785 (+3.976) | 4.775 / 12.040 (+7.264) | 3.487 / 10.513 (+7.026) | 2.065 / 8.220 (+6.154) | 1.742 / 5.937 (+4.195) |
| 4 | 8.562 / 9.976 (+1.414) | 4.763 / 10.398 (+5.635) | 3.713 / 10.197 (+6.483) | 2.349 / 8.758 (+6.410) | 1.802 / 7.194 (+5.392) |
| 5 | 8.223 / 8.335 (+0.112) | 4.777 / 9.149 (+4.372) | 3.842 / 9.835 (+5.993) | 2.403 / 9.576 (+7.173) | 1.892 / 7.867 (+5.975) |

### unseen

| 학습 n | Test2 | Test3 | Test4 | Test5 | Test6 |
|---:|---:|---:|---:|---:|---:|
| 2 | 6.531 / 12.082 (+5.552) | 3.257 / 8.156 (+4.898) | 2.283 / 6.360 (+4.077) | 1.290 / 4.038 (+2.748) | 1.070 / 2.928 (+1.858) |
| 3 | 6.390 / 9.169 (+2.779) | 3.621 / 9.163 (+5.543) | 2.580 / 8.328 (+5.748) | 1.557 / 6.249 (+4.691) | 1.190 / 4.513 (+3.323) |
| 4 | 6.624 / 7.626 (+1.003) | 3.865 / 8.489 (+4.625) | 2.729 / 8.632 (+5.903) | 1.663 / 7.360 (+5.697) | 1.196 / 6.047 (+4.850) |
| 5 | 6.162 / 5.990 (-0.173) | 3.708 / 6.906 (+3.199) | 2.631 / 7.871 (+5.240) | 1.744 / 7.625 (+5.881) | 1.183 / 6.618 (+5.435) |

## 같은 count에서 표본별 변화

평균 상승이 모든 표본의 상승을 뜻하지 않는다. 아래 비율은 정확한 raw aIoU 차이로 계산하며, 반복 seed나 통계적 유의성 검정은 수행하지 않았다.

| 설정/n | 표본 수 | M 향상 | M 하락 | 동일 | 평균 변화 | 중앙값 | 하락 표본 평균 |
|---|---:|---:|---:|---:|---:|---:|---:|
| seen/n2 | 1698 | 76.80% | 21.50% | 1.71% | +6.125 | +2.240 | -2.891 |
| seen/n3 | 1698 | 79.03% | 18.61% | 2.36% | +7.264 | +2.325 | -2.801 |
| seen/n4 | 1698 | 76.03% | 20.85% | 3.12% | +6.483 | +1.759 | -2.127 |
| seen/n5 | 1698 | 76.62% | 21.08% | 2.30% | +7.173 | +1.409 | -1.206 |
| unseen/n2 | 1698 | 74.73% | 23.50% | 1.77% | +5.552 | +1.671 | -3.010 |
| unseen/n3 | 1698 | 73.03% | 23.62% | 3.36% | +5.543 | +1.091 | -2.451 |
| unseen/n4 | 1698 | 71.79% | 25.21% | 3.00% | +5.903 | +0.821 | -1.476 |
| unseen/n5 | 1698 | 74.09% | 23.09% | 2.83% | +5.881 | +0.887 | -1.287 |

## 같은 count의 간격별 결과

| 설정/n | 간격 | 표본 수 | S | M | Δ |
|---|---|---:|---:|---:|---:|
| seen/n2 | 접촉 | 566 | 8.251 | 14.268 | +6.017 |
| seen/n2 | 매우 가까움 | 566 | 8.406 | 14.204 | +5.798 |
| seen/n2 | 적당히 떨어짐 | 566 | 7.558 | 14.118 | +6.559 |
| seen/n3 | 접촉 | 566 | 4.812 | 11.989 | +7.176 |
| seen/n3 | 매우 가까움 | 566 | 4.929 | 12.156 | +7.227 |
| seen/n3 | 적당히 떨어짐 | 566 | 4.585 | 11.974 | +7.389 |
| seen/n4 | 접촉 | 566 | 4.027 | 10.256 | +6.229 |
| seen/n4 | 매우 가까움 | 566 | 3.791 | 10.195 | +6.404 |
| seen/n4 | 적당히 떨어짐 | 566 | 3.322 | 10.139 | +6.817 |
| seen/n5 | 접촉 | 566 | 2.669 | 9.774 | +7.105 |
| seen/n5 | 매우 가까움 | 566 | 2.471 | 9.666 | +7.194 |
| seen/n5 | 적당히 떨어짐 | 566 | 2.069 | 9.288 | +7.219 |
| unseen/n2 | 접촉 | 566 | 6.684 | 12.067 | +5.382 |
| unseen/n2 | 매우 가까움 | 566 | 6.814 | 12.154 | +5.340 |
| unseen/n2 | 적당히 떨어짐 | 566 | 6.093 | 12.026 | +5.934 |
| unseen/n3 | 접촉 | 566 | 3.858 | 9.022 | +5.163 |
| unseen/n3 | 매우 가까움 | 566 | 3.706 | 9.275 | +5.570 |
| unseen/n3 | 적당히 떨어짐 | 566 | 3.298 | 9.194 | +5.896 |
| unseen/n4 | 접촉 | 566 | 3.047 | 8.654 | +5.607 |
| unseen/n4 | 매우 가까움 | 566 | 2.740 | 8.778 | +6.039 |
| unseen/n4 | 적당히 떨어짐 | 566 | 2.400 | 8.465 | +6.064 |
| unseen/n5 | 접촉 | 566 | 1.916 | 7.837 | +5.921 |
| unseen/n5 | 매우 가까움 | 566 | 1.920 | 7.617 | +5.697 |
| unseen/n5 | 적당히 떨어짐 | 566 | 1.397 | 7.421 | +6.024 |

## 감사·한계

- 완료한 비교쌍은 결과·metric·checkpoint·source·manifest SHA와 sample ID/annotation/geometry/count/gap/대상 슬롯/물체 순서의 정렬을 확인한다. 같은 SHA의 manifest를 사용하므로 두 모델의 Test point set과 정답 정의가 같다.
- 완료한 비교쌍의 학습 예산·annotation 노출·optimizer update·train/Val manifest 및 같은 n-Val 873개 선택 여부를 S/M protocol에서 대조한다. S best를 CPU mmap으로 읽어 표준 scene Val frame과 단독 train frame 기록도 검사한다. 표준 v1 loader CPU strict reload mock에서는 학습용 정규화 우회가 scene 추론에 남지 않았다.
- 원본 annotation을 여러 count/gap에 반복하므로 모든 장면이 통계적으로 독립인 것은 아니다. JSON에 각 그룹의 고유 annotation 수와 ±0.1%p 구간·분위수·진단 지표를 함께 남겼다. ±0.1%p는 편의 기준이다.
- 좌표를 맞추어도 입력점 수, PartField 문맥, local RMS 정규화의 기준, attention 구성, distractor 음성점 loss와 dropout RNG 소비가 달라질 수 있다. 이를 완전히 동일하게 통제한 순수 문맥 실험이라고 주장하지 않는다.
- 대상 crop 지표는 전체 장면 예측 후 대상 점만 채점한 진단이며, GT를 입력에 넣어 분리 추론한 결과가 아니다.
- 기존 E main, M_n 및 Val로 고정한 checkpoint는 변경하지 않았다. Test 비교를 통한 새 모델 선택이나 seed 반복은 하지 않는다.


결과 출처:

- seen n2: S `/4T/data/affordance/runs/matched_single_count_v6_20261208_2150/eval/S_count2_seen_count/results.json` / M `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count2_seen_count/results.json`
- seen n3: S `/4T/data/affordance/runs/matched_single_count_v6_20261208_2150/eval/S_count3_seen_count/results.json` / M `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count3_seen_count/results.json`
- seen n4: S `/4T/data/affordance/runs/matched_single_count_v6_20261208_2150/eval/S_count4_seen_count/results.json` / M `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count4_seen_count/results.json`
- seen n5: S `/4T/data/affordance/runs/matched_single_count_v6_20261208_2150/eval/S_count5_seen_count/results.json` / M `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count5_seen_count/results.json`
- unseen n2: S `/4T/data/affordance/runs/matched_single_count_v6_20261208_2150/eval/S_count2_unseen_count/results.json` / M `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count2_unseen_count/results.json`
- unseen n3: S `/4T/data/affordance/runs/matched_single_count_v6_20261208_2150/eval/S_count3_unseen_count/results.json` / M `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count3_unseen_count/results.json`
- unseen n4: S `/4T/data/affordance/runs/matched_single_count_v6_20261208_2150/eval/S_count4_unseen_count/results.json` / M `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count4_unseen_count/results.json`
- unseen n5: S `/4T/data/affordance/runs/matched_single_count_v6_20261208_2150/eval/S_count5_unseen_count/results.json` / M `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count5_unseen_count/results.json`
