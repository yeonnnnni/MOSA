# 합성 다중 물체 전체 Test 평가 현황

갱신: 2026-12-09 02:11:47 KST

모델 48개 중 완료 48개, 실행 중 0개. 나머지 상태: 없음.

사전 고정된 Val 선택 checkpoint를 전체 Test 14,496개에서 평가. Test로 방법·checkpoint를 선택하지 않음.
모든 결과는 같은 Test 14,496개다. 완료 표시·표본 수·설정과 plan의 checkpoint hash를 검사하고, selection.json이 있으면 고정된 checkpoint SHA·선택 epoch·Test manifest 및 선택 파일 무결성도 대조한다.
Test 성능의 최고 모델을 자동 선정하거나 성능순으로 정렬하지 않는다. 진행 중 수치는 빈칸으로 둔다.

## 전체 Test 결과

aIoU/AUC/SIM은 %, MAE는 원래 값이다. Seen/Unseen은 각각의 원본 baseline에서 시작한 별도 설정이다.

| 조건 | 구분 | 상태 | 선택 epoch | aIoU | AUC | SIM | MAE | n |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | seen | 완료 | 19 | 6.11 | 71.13 | 29.51 | 0.0916 | 14496 |
| C | seen | 완료 | 11 | 15.59 | 90.80 | 53.87 | 0.0492 | 14496 |
| E | seen | 완료 | 11 | 16.22 | 90.99 | 54.33 | 0.0485 | 14496 |
| B | seen | 완료 | 0 | 6.11 | 71.13 | 29.51 | 0.0916 | 14496 |
| D | seen | 완료 | 3 | 6.16 | 71.04 | 29.66 | 0.0890 | 14496 |
| E_scene_k8 | seen | 완료 | 11 | 16.06 | 90.89 | 54.19 | 0.0487 | 14496 |
| E_scene_k24 | seen | 완료 | 11 | 16.11 | 90.98 | 54.28 | 0.0485 | 14496 |
| E_scene_distance_only | seen | 완료 | 11 | 15.74 | 90.83 | 53.97 | 0.0490 | 14496 |
| E_scene_feature_only | seen | 완료 | 11 | 16.22 | 90.99 | 54.33 | 0.0485 | 14496 |
| E_scene_center_only | seen | 완료 | 11 | 15.75 | 90.83 | 53.98 | 0.0490 | 14496 |
| E_scene_random | seen | 완료 | 11 | 15.79 | 90.90 | 54.06 | 0.0489 | 14496 |
| E_scene_mean_only | seen | 완료 | 11 | 16.00 | 90.90 | 54.14 | 0.0486 | 14496 |
| E_scene_max_only | seen | 완료 | 11 | 16.13 | 90.98 | 54.30 | 0.0485 | 14496 |
| E_scene_no_center | seen | 완료 | 11 | 16.14 | 91.00 | 54.40 | 0.0485 | 14496 |
| E_scene_distance_mean | seen | 완료 | 11 | 16.22 | 90.99 | 54.33 | 0.0485 | 14496 |
| E_scene_distance_rms | seen | 완료 | 11 | 16.21 | 90.99 | 54.33 | 0.0485 | 14496 |
| E_scene_distance_max | seen | 완료 | 11 | 16.21 | 90.99 | 54.32 | 0.0485 | 14496 |
| E_scene_absolute_neighbor | seen | 완료 | 11 | 16.17 | 90.97 | 54.29 | 0.0487 | 14496 |
| S_two_only_scene_none | seen | 완료 | 10 | 13.99 | 88.24 | 49.21 | 0.0556 | 14496 |
| S_two_only_scene_full | seen | 완료 | 11 | 15.10 | 89.02 | 50.40 | 0.0550 | 14496 |
| S_three_only_scene_none | seen | 완료 | 11 | 14.97 | 90.32 | 52.26 | 0.0482 | 14496 |
| S_three_only_scene_full | seen | 완료 | 11 | 15.58 | 90.45 | 52.86 | 0.0477 | 14496 |
| S_touch_only_scene_full | seen | 완료 | 12 | 15.95 | 90.84 | 53.97 | 0.0488 | 14496 |
| S_moderate_only_scene_full | seen | 완료 | 11 | 16.20 | 90.88 | 54.00 | 0.0483 | 14496 |
| A | unseen | 완료 | 12 | 5.11 | 71.29 | 28.87 | 0.0929 | 14496 |
| C | unseen | 완료 | 9 | 12.93 | 88.67 | 49.82 | 0.0520 | 14496 |
| E | unseen | 완료 | 9 | 13.53 | 88.80 | 50.12 | 0.0515 | 14496 |
| B | unseen | 완료 | 4 | 5.23 | 70.80 | 29.01 | 0.0910 | 14496 |
| D | unseen | 완료 | 4 | 5.38 | 70.87 | 29.20 | 0.0912 | 14496 |
| E_scene_k8 | unseen | 완료 | 9 | 13.38 | 88.74 | 50.13 | 0.0516 | 14496 |
| E_scene_k24 | unseen | 완료 | 9 | 13.40 | 88.80 | 50.07 | 0.0515 | 14496 |
| E_scene_distance_only | unseen | 완료 | 9 | 13.10 | 88.75 | 50.03 | 0.0518 | 14496 |
| E_scene_feature_only | unseen | 완료 | 9 | 13.53 | 88.79 | 50.12 | 0.0515 | 14496 |
| E_scene_center_only | unseen | 완료 | 9 | 13.11 | 88.75 | 50.02 | 0.0518 | 14496 |
| E_scene_random | unseen | 완료 | 9 | 13.03 | 88.58 | 49.64 | 0.0522 | 14496 |
| E_scene_mean_only | unseen | 완료 | 9 | 13.35 | 88.77 | 50.09 | 0.0515 | 14496 |
| E_scene_max_only | unseen | 완료 | 9 | 13.42 | 88.79 | 50.14 | 0.0515 | 14496 |
| E_scene_no_center | unseen | 완료 | 9 | 13.33 | 88.74 | 50.05 | 0.0516 | 14496 |
| E_scene_distance_mean | unseen | 완료 | 9 | 13.53 | 88.79 | 50.12 | 0.0515 | 14496 |
| E_scene_distance_rms | unseen | 완료 | 9 | 13.53 | 88.79 | 50.12 | 0.0515 | 14496 |
| E_scene_distance_max | unseen | 완료 | 9 | 13.53 | 88.79 | 50.12 | 0.0515 | 14496 |
| E_scene_absolute_neighbor | unseen | 완료 | 9 | 13.47 | 88.79 | 50.20 | 0.0515 | 14496 |
| S_two_only_scene_none | unseen | 완료 | 8 | 12.35 | 87.36 | 47.69 | 0.0551 | 14496 |
| S_two_only_scene_full | unseen | 완료 | 8 | 13.12 | 87.71 | 48.55 | 0.0544 | 14496 |
| S_three_only_scene_none | unseen | 완료 | 8 | 11.88 | 87.41 | 46.85 | 0.0520 | 14496 |
| S_three_only_scene_full | unseen | 완료 | 8 | 12.49 | 87.54 | 47.28 | 0.0515 | 14496 |
| S_touch_only_scene_full | unseen | 완료 | 7 | 13.54 | 88.03 | 48.76 | 0.0529 | 14496 |
| S_moderate_only_scene_full | unseen | 완료 | 12 | 13.18 | 88.70 | 49.92 | 0.0499 | 14496 |

## 물체 수·간격·heldout별 Test aIoU

2물체/3물체는 각각 7,248개, 간격별 4,832개, heldout 4,596개, observed 9,900개다.

| 조건 | 구분 | 2물체 | 3물체 | 접촉 | 가까움 | 떨어짐 | heldout | observed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | seen | 8.03 | 4.19 | 6.22 | 6.29 | 5.83 | 5.97 | 6.18 |
| C | seen | 16.55 | 14.63 | 15.57 | 15.62 | 15.59 | 14.79 | 15.96 |
| E | seen | 17.07 | 15.38 | 16.17 | 16.27 | 16.23 | 15.37 | 16.62 |
| B | seen | 8.03 | 4.19 | 6.22 | 6.29 | 5.83 | 5.97 | 6.18 |
| D | seen | 8.08 | 4.24 | 6.29 | 6.34 | 5.86 | 6.22 | 6.14 |
| E_scene_k8 | seen | 16.94 | 15.18 | 16.01 | 16.10 | 16.06 | 15.20 | 16.45 |
| E_scene_k24 | seen | 16.96 | 15.26 | 16.06 | 16.16 | 16.11 | 15.24 | 16.52 |
| E_scene_distance_only | seen | 16.65 | 14.82 | 15.69 | 15.77 | 15.75 | 14.90 | 16.13 |
| E_scene_feature_only | seen | 17.06 | 15.37 | 16.16 | 16.26 | 16.22 | 15.36 | 16.61 |
| E_scene_center_only | seen | 16.66 | 14.84 | 15.70 | 15.78 | 15.77 | 14.92 | 16.13 |
| E_scene_random | seen | 16.66 | 14.91 | 15.75 | 15.82 | 15.78 | 14.95 | 16.18 |
| E_scene_mean_only | seen | 16.86 | 15.14 | 15.98 | 16.04 | 15.98 | 15.15 | 16.39 |
| E_scene_max_only | seen | 16.98 | 15.27 | 16.07 | 16.17 | 16.14 | 15.26 | 16.52 |
| E_scene_no_center | seen | 16.97 | 15.31 | 16.11 | 16.18 | 16.13 | 15.16 | 16.59 |
| E_scene_distance_mean | seen | 17.06 | 15.37 | 16.16 | 16.26 | 16.23 | 15.37 | 16.61 |
| E_scene_distance_rms | seen | 17.06 | 15.36 | 16.16 | 16.26 | 16.22 | 15.36 | 16.61 |
| E_scene_distance_max | seen | 17.06 | 15.37 | 16.16 | 16.26 | 16.22 | 15.37 | 16.61 |
| E_scene_absolute_neighbor | seen | 17.03 | 15.32 | 16.14 | 16.22 | 16.17 | 15.41 | 16.53 |
| S_two_only_scene_none | seen | 16.74 | 11.24 | 14.11 | 14.14 | 13.73 | 13.37 | 14.28 |
| S_two_only_scene_full | seen | 17.49 | 12.71 | 15.17 | 15.24 | 14.89 | 14.51 | 15.37 |
| S_three_only_scene_none | seen | 14.98 | 14.96 | 14.83 | 15.01 | 15.07 | 14.06 | 15.39 |
| S_three_only_scene_full | seen | 15.51 | 15.66 | 15.45 | 15.62 | 15.68 | 14.51 | 16.08 |
| S_touch_only_scene_full | seen | 16.86 | 15.04 | 15.98 | 16.06 | 15.80 | 15.02 | 16.38 |
| S_moderate_only_scene_full | seen | 16.98 | 15.42 | 16.03 | 16.19 | 16.38 | 15.23 | 16.65 |
| A | unseen | 6.68 | 3.54 | 5.28 | 5.17 | 4.87 | 4.25 | 5.51 |
| C | unseen | 13.66 | 12.20 | 12.85 | 12.98 | 12.97 | 8.09 | 15.18 |
| E | unseen | 14.12 | 12.94 | 13.45 | 13.58 | 13.55 | 8.25 | 15.98 |
| B | unseen | 6.84 | 3.63 | 5.43 | 5.30 | 4.97 | 4.43 | 5.60 |
| D | unseen | 7.03 | 3.73 | 5.58 | 5.45 | 5.11 | 4.60 | 5.75 |
| E_scene_k8 | unseen | 14.03 | 12.73 | 13.30 | 13.43 | 13.40 | 8.22 | 15.77 |
| E_scene_k24 | unseen | 14.01 | 12.80 | 13.32 | 13.47 | 13.42 | 8.20 | 15.82 |
| E_scene_distance_only | unseen | 13.79 | 12.42 | 13.01 | 13.15 | 13.14 | 8.18 | 15.39 |
| E_scene_feature_only | unseen | 14.11 | 12.94 | 13.45 | 13.58 | 13.55 | 8.26 | 15.98 |
| E_scene_center_only | unseen | 13.79 | 12.42 | 13.02 | 13.15 | 13.15 | 8.19 | 15.39 |
| E_scene_random | unseen | 13.69 | 12.37 | 12.92 | 13.08 | 13.09 | 7.91 | 15.41 |
| E_scene_mean_only | unseen | 14.00 | 12.71 | 13.30 | 13.41 | 13.35 | 8.12 | 15.78 |
| E_scene_max_only | unseen | 14.00 | 12.83 | 13.33 | 13.47 | 13.44 | 8.20 | 15.84 |
| E_scene_no_center | unseen | 13.95 | 12.71 | 13.24 | 13.38 | 13.36 | 7.97 | 15.82 |
| E_scene_distance_mean | unseen | 14.11 | 12.94 | 13.45 | 13.58 | 13.55 | 8.24 | 15.98 |
| E_scene_distance_rms | unseen | 14.12 | 12.94 | 13.45 | 13.58 | 13.55 | 8.25 | 15.98 |
| E_scene_distance_max | unseen | 14.12 | 12.94 | 13.46 | 13.59 | 13.55 | 8.26 | 15.98 |
| E_scene_absolute_neighbor | unseen | 14.10 | 12.83 | 13.39 | 13.54 | 13.47 | 8.40 | 15.82 |
| S_two_only_scene_none | unseen | 14.65 | 10.05 | 12.52 | 12.50 | 12.03 | 8.48 | 14.15 |
| S_two_only_scene_full | unseen | 15.09 | 11.14 | 13.29 | 13.26 | 12.80 | 8.97 | 15.04 |
| S_three_only_scene_none | unseen | 11.72 | 12.04 | 11.76 | 11.95 | 11.93 | 7.56 | 13.89 |
| S_three_only_scene_full | unseen | 12.26 | 12.72 | 12.40 | 12.57 | 12.50 | 7.82 | 14.66 |
| S_touch_only_scene_full | unseen | 14.43 | 12.66 | 13.60 | 13.72 | 13.31 | 8.60 | 15.84 |
| S_moderate_only_scene_full | unseen | 13.77 | 12.59 | 12.99 | 13.20 | 13.34 | 7.73 | 15.70 |

## 실행 상태

ETA는 충분한 완료 표본이 있을 때만 현재 속도로 추정하며, GPU 공유·I/O·마지막 집계 시간에 따라 달라진다.
전체 큐 종료시각은 이 추정으로 보장하지 않는다.

| 작업 | GPU | 상태 | 완료 표본 | 경과 | 예상 종료(KST) |
| --- | --- | --- | --- | --- | --- |
| cache_test_seen | 2 | 완료 | — | 736.5분 | — |
| cache_test_unseen | 1 | 완료 | — | 736.5분 | — |
| test_A_seen | 2 | 완료 | 14,496/14,496 | 1.0분 | — |
| test_C_scene_none_seen | 2 | 완료 | 14,496/14,496 | 1.1분 | — |
| test_E_scene_full_seen_s42 | 3 | 완료 | 14,496/14,496 | 1.1분 | — |
| test_B_single_none_seen_s42 | 1 | 완료 | 14,496/14,496 | 1.0분 | — |
| test_D_single_full_seen_s42 | 2 | 완료 | 14,496/14,496 | 1.0분 | — |
| test_E_scene_k8_seen_s42 | 1 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_E_scene_k24_seen_s42 | 3 | 완료 | 14,496/14,496 | 1.0분 | — |
| test_E_scene_distance_only_seen_s42 | 1 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_E_scene_feature_only_seen_s42 | 3 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_E_scene_center_only_seen_s42 | 1 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_E_scene_random_seen_s42 | 3 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_E_scene_mean_only_seen_s42 | 1 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_E_scene_max_only_seen_s42 | 3 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_E_scene_no_center_seen_s42 | 1 | 완료 | 14,496/14,496 | 1.0분 | — |
| test_E_scene_distance_mean_seen_s42 | 3 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_E_scene_distance_rms_seen_s42 | 1 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_E_scene_distance_max_seen_s42 | 3 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_E_scene_absolute_neighbor_seen_s42 | 1 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_S_two_only_scene_none_seen_s42 | 3 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_S_two_only_scene_full_seen_s42 | 0 | 완료 | 14,496/14,496 | 0.8분 | — |
| test_S_three_only_scene_none_seen_s42 | 3 | 완료 | 14,496/14,496 | 0.8분 | — |
| test_S_three_only_scene_full_seen_s42 | 0 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_S_touch_only_scene_full_seen_s42 | 3 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_S_moderate_only_scene_full_seen_s42 | 1 | 완료 | 14,496/14,496 | 0.8분 | — |
| test_A_unseen | 1 | 완료 | 14,496/14,496 | 1.0분 | — |
| test_C_scene_none_unseen | 1 | 완료 | 14,496/14,496 | 1.1분 | — |
| test_E_scene_full_unseen_s42 | 0 | 완료 | 14,496/14,496 | 1.0분 | — |
| test_B_single_none_unseen_s42 | 3 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_D_single_full_unseen_s42 | 0 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_E_scene_k8_unseen_s42 | 2 | 완료 | 14,496/14,496 | 1.0분 | — |
| test_E_scene_k24_unseen_s42 | 0 | 완료 | 14,496/14,496 | 0.8분 | — |
| test_E_scene_distance_only_unseen_s42 | 2 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_E_scene_feature_only_unseen_s42 | 0 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_E_scene_center_only_unseen_s42 | 2 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_E_scene_random_unseen_s42 | 0 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_E_scene_mean_only_unseen_s42 | 2 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_E_scene_max_only_unseen_s42 | 0 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_E_scene_no_center_unseen_s42 | 2 | 완료 | 14,496/14,496 | 1.0분 | — |
| test_E_scene_distance_mean_unseen_s42 | 0 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_E_scene_distance_rms_unseen_s42 | 2 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_E_scene_distance_max_unseen_s42 | 0 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_E_scene_absolute_neighbor_unseen_s42 | 2 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_S_two_only_scene_none_unseen_s42 | 1 | 완료 | 14,496/14,496 | 0.8분 | — |
| test_S_two_only_scene_full_unseen_s42 | 2 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_S_three_only_scene_none_unseen_s42 | 1 | 완료 | 14,496/14,496 | 0.8분 | — |
| test_S_three_only_scene_full_unseen_s42 | 2 | 완료 | 14,496/14,496 | 0.9분 | — |
| test_S_touch_only_scene_full_unseen_s42 | 0 | 완료 | 14,496/14,496 | 0.8분 | — |
| test_S_moderate_only_scene_full_unseen_s42 | 2 | 완료 | 14,496/14,496 | 0.8분 | — |

## 별도 참고: 기존 full Val

아래는 학습 run에 저장된 full Val 7,290개 수치이며 위 Test 표와 다른 평가셋이다. checkpoint는 Quick Val로 선택되었고, 아래 값을 Test로 대체하거나 혼합하지 않는다.

| 조건 | 구분 | full Val aIoU | n |
| --- | --- | ---: | ---: |
| C | seen | 16.31 | 7290 |
| E | seen | 16.96 | 7290 |
| B | seen | 6.08 | 7290 |
| D | seen | 6.14 | 7290 |
| E_scene_k8 | seen | 16.83 | 7290 |
| E_scene_k24 | seen | 16.83 | 7290 |
| E_scene_distance_only | seen | 16.47 | 7290 |
| E_scene_feature_only | seen | 16.96 | 7290 |
| E_scene_center_only | seen | 16.48 | 7290 |
| E_scene_random | seen | 16.53 | 7290 |
| E_scene_mean_only | seen | 16.76 | 7290 |
| E_scene_max_only | seen | 16.85 | 7290 |
| E_scene_no_center | seen | 16.92 | 7290 |
| E_scene_distance_mean | seen | 16.96 | 7290 |
| E_scene_distance_rms | seen | 16.95 | 7290 |
| E_scene_distance_max | seen | 16.95 | 7290 |
| E_scene_absolute_neighbor | seen | 16.89 | 7290 |
| S_two_only_scene_none | seen | 14.64 | 7290 |
| S_two_only_scene_full | seen | 15.82 | 7290 |
| S_three_only_scene_none | seen | 15.56 | 7290 |
| S_three_only_scene_full | seen | 16.18 | 7290 |
| S_touch_only_scene_full | seen | 16.69 | 7290 |
| S_moderate_only_scene_full | seen | 16.84 | 7290 |
| C | unseen | 13.48 | 7290 |
| E | unseen | 14.02 | 7290 |
| B | unseen | 5.20 | 7290 |
| D | unseen | 5.36 | 7290 |
| E_scene_k8 | unseen | 13.94 | 7290 |
| E_scene_k24 | unseen | 13.92 | 7290 |
| E_scene_distance_only | unseen | 13.65 | 7290 |
| E_scene_feature_only | unseen | 14.03 | 7290 |
| E_scene_center_only | unseen | 13.65 | 7290 |
| E_scene_random | unseen | 13.56 | 7290 |
| E_scene_mean_only | unseen | 13.88 | 7290 |
| E_scene_max_only | unseen | 13.91 | 7290 |
| E_scene_no_center | unseen | 13.84 | 7290 |
| E_scene_distance_mean | unseen | 14.02 | 7290 |
| E_scene_distance_rms | unseen | 14.03 | 7290 |
| E_scene_distance_max | unseen | 14.03 | 7290 |
| E_scene_absolute_neighbor | unseen | 13.98 | 7290 |
| S_two_only_scene_none | unseen | 12.82 | 7290 |
| S_two_only_scene_full | unseen | 13.58 | 7290 |
| S_three_only_scene_none | unseen | 12.47 | 7290 |
| S_three_only_scene_full | unseen | 13.12 | 7290 |
| S_touch_only_scene_full | unseen | 13.91 | 7290 |
| S_moderate_only_scene_full | unseen | 13.78 | 7290 |

## 해석과 기록

- A도 같은 feature cache 평가 경로로 다시 평가. 과거 online A 수치를 이 Test 표에 혼합하지 않음.
- 이번 Test 평가를 보고 checkpoint를 재선택하지 않는다. 성능이 낮은 조건도 같은 표에 보존한다.
- 완료한 원자료는 각 result_dir의 results.json이며, 표본별 지표는 evaluator가 별도 저장한다.
- 이 집계기는 CPU에서 로그만 읽고 모델·학습·checkpoint·queue를 변경하지 않는다.
- CSV와 summary.json은 같은 시점의 결과를 저장하며, 개별 표본 예측은 이 집계 파일에 포함하지 않는다.
