# 부록: 일렬 배치 학습과 일렬·꺾인 배치 혼합 학습

메인 E가 Ours이며, 이 표는 E 구조의 배치 분포 ablation이다. line-only3물체 학습 모델과 line/bent 혼합3물체 학습 모델을 같은 source·12epoch·annotation 노출 예산 및 **공통 line-only Val873개**로 비교했다. Test 성능으로 선택 조건을 바꾸지 않았다.

`count`는 별도8,490표본 Test(2~6물체·기본 일렬 배치)다. `layout`은 별도3,456표본 Test(3물체·배치2종·순열6종·간격2종;144annotation)이며 메인14,496개 Test와 다르다. 각 suite는 서로 다른 평가집합이므로 평균과 메인 결과 대비 차이는 suite별로 구분된다.

| 설정 | 학습 배치 | Test suite | 분류 | aIoU | AUC | SIM | MAE | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| seen | line_only_train3 | count | overall | 9.8989 | 86.7755 | 36.9694 | 0.0398 | 8490 |
| seen | line_only_train3 | count | 2 | 12.7851 | 86.8213 | 46.6303 | 0.0520 | 1698 |
| seen | line_only_train3 | count | 3 | 12.0396 | 89.2088 | 43.5507 | 0.0419 | 1698 |
| seen | line_only_train3 | count | 4 | 10.5131 | 88.3906 | 38.4676 | 0.0363 | 1698 |
| seen | line_only_train3 | count | 5 | 8.2196 | 85.8369 | 31.3971 | 0.0348 | 1698 |
| seen | line_only_train3 | count | 6 | 5.9373 | 83.6199 | 24.8012 | 0.0343 | 1698 |
| seen | line_bent_mix_train3 | count | overall | 9.5053 | 87.6727 | 37.5233 | 0.0389 | 8490 |
| seen | line_bent_mix_train3 | count | 2 | 12.4969 | 87.8096 | 47.8974 | 0.0506 | 1698 |
| seen | line_bent_mix_train3 | count | 3 | 11.3084 | 89.0396 | 43.5029 | 0.0416 | 1698 |
| seen | line_bent_mix_train3 | count | 4 | 10.0440 | 89.7175 | 39.3106 | 0.0350 | 1698 |
| seen | line_bent_mix_train3 | count | 5 | 8.0110 | 87.3803 | 31.7632 | 0.0340 | 1698 |
| seen | line_bent_mix_train3 | count | 6 | 5.6664 | 84.4164 | 25.1424 | 0.0334 | 1698 |
| seen | line_only_train3 | layout | overall | 10.9317 | 88.6113 | 38.7372 | 0.0420 | 3456 |
| seen | line_only_train3 | layout | bent | 10.1972 | 86.5216 | 35.7160 | 0.0440 | 1728 |
| seen | line_only_train3 | layout | line | 11.6662 | 90.7010 | 41.7583 | 0.0400 | 1728 |
| seen | line_bent_mix_train3 | layout | overall | 11.2649 | 89.9504 | 41.2151 | 0.0407 | 3456 |
| seen | line_bent_mix_train3 | layout | bent | 11.3356 | 89.6983 | 41.1244 | 0.0412 | 1728 |
| seen | line_bent_mix_train3 | layout | line | 11.1943 | 90.2025 | 41.3059 | 0.0401 | 1728 |
| unseen | line_only_train3 | count | overall | 7.4845 | 85.3607 | 33.9464 | 0.0397 | 8490 |
| unseen | line_only_train3 | count | 2 | 9.1690 | 84.0848 | 42.4230 | 0.0537 | 1698 |
| unseen | line_only_train3 | count | 3 | 9.1635 | 86.7444 | 39.2698 | 0.0424 | 1698 |
| unseen | line_only_train3 | count | 4 | 8.3279 | 87.3637 | 35.4400 | 0.0367 | 1698 |
| unseen | line_only_train3 | count | 5 | 6.2488 | 84.9881 | 28.6572 | 0.0338 | 1698 |
| unseen | line_only_train3 | count | 6 | 4.5134 | 83.6226 | 23.9421 | 0.0317 | 1698 |
| unseen | line_bent_mix_train3 | count | overall | 7.5476 | 84.9663 | 33.9037 | 0.0395 | 8490 |
| unseen | line_bent_mix_train3 | count | 2 | 9.2336 | 84.0775 | 42.8026 | 0.0533 | 1698 |
| unseen | line_bent_mix_train3 | count | 3 | 9.2018 | 85.9719 | 39.0817 | 0.0428 | 1698 |
| unseen | line_bent_mix_train3 | count | 4 | 8.4640 | 86.7382 | 35.3144 | 0.0369 | 1698 |
| unseen | line_bent_mix_train3 | count | 5 | 6.2117 | 84.9172 | 28.7334 | 0.0334 | 1698 |
| unseen | line_bent_mix_train3 | count | 6 | 4.6271 | 83.1269 | 23.5865 | 0.0309 | 1698 |
| unseen | line_only_train3 | layout | overall | 8.8238 | 85.8897 | 35.1631 | 0.0409 | 3456 |
| unseen | line_only_train3 | layout | bent | 7.9718 | 84.1458 | 33.3204 | 0.0409 | 1728 |
| unseen | line_only_train3 | layout | line | 9.6758 | 87.6336 | 37.0059 | 0.0410 | 1728 |
| unseen | line_bent_mix_train3 | layout | overall | 9.5418 | 87.0944 | 36.8896 | 0.0410 | 3456 |
| unseen | line_bent_mix_train3 | layout | bent | 9.4530 | 86.4875 | 36.4894 | 0.0415 | 1728 |
| unseen | line_bent_mix_train3 | layout | line | 9.6305 | 87.7013 | 37.2899 | 0.0406 | 1728 |

Seen과 Unseen의 배치 Test 모두 혼합 학습은 bent를 개선하지만 line 성능이 소폭 낮아졌다. 기본 count Test에서의 개선 방향은 count별로 다르다. 혼합 학습의 개선은 모든 배치에 일관되게 나타나지는 않는다.

정확한 수치: [appendix_layout_mix.csv](appendix_layout_mix.csv). [원본 실행 보고](source_reports/layout_mix_v5/report.md), [통제 감사](source_reports/layout_mix_v5/fairness_audit.json).
