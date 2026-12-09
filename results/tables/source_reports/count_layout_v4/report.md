# 물체 수·순서·배치 추가 평가

기존 E의 정의와 checkpoint는 유지한다. 아래 추가 학습 조건은 E 구조의 학습 분포 ablation이다.

전체 Test에서 추출한 paired subset의 결과이며, 기존 전체 Test 14,496개 수치와 직접 합치지 않는다. 모델은 validation으로 고정하고 이 표의 Test 값으로 다시 선택하지 않는다.

원본 annotation을 공유하는 조건들은 독립 표본이 아니다. 같은 manifest·표본 순서를 가진 결과끼리만 한 표에 묶었다.

## seen: test_layout.json

- 평가 표본: 3,456개
- Manifest SHA256: `a01874490486575be32de8abfff1d551325c8209b83f8e4f2ee1bcf0c36436eb`

| 조건 | 전체 aIoU | AUC | SIM | MAE | 대상 crop aIoU | 방해 물체 활성점 비율 | 대상 affordance recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 3.6264 | 66.7021 | 17.8324 | 0.07891 | 5.0179 | 1.754% | 11.467% |
| C | 10.2852 | 87.9638 | 38.2820 | 0.04192 | 11.2654 | 0.209% | 23.847% |
| E_count2 | 9.8915 | 85.4201 | 34.1244 | 0.04955 | 11.3951 | 0.388% | 24.320% |
| E_count3 | 10.9317 | 88.6113 | 38.7372 | 0.04197 | 11.9075 | 0.224% | 25.582% |
| E_count4 | 8.9379 | 87.4747 | 36.4417 | 0.03911 | 9.7950 | 0.200% | 18.127% |
| E_count5 | 7.7306 | 85.5188 | 34.1189 | 0.03893 | 8.4759 | 0.156% | 14.355% |
| E | 11.0670 | 88.6685 | 39.0360 | 0.04134 | 12.0868 | 0.194% | 25.109% |

### 물체 수별 aIoU

| 조건 | 3 |
|---|---:|
| A | 3.6264 |
| C | 10.2852 |
| E_count2 | 9.8915 |
| E_count3 | 10.9317 |
| E_count4 | 8.9379 |
| E_count5 | 7.7306 |
| E | 11.0670 |

### 배치별 aIoU

| 조건 | bent | line |
|---|---:|---:|
| A | 3.6983 | 3.5545 |
| C | 9.6984 | 10.8721 |
| E_count2 | 9.9349 | 9.8482 |
| E_count3 | 10.1972 | 11.6662 |
| E_count4 | 8.1666 | 9.7092 |
| E_count5 | 6.7881 | 8.6732 |
| E | 10.5546 | 11.5793 |

### 순서별 aIoU

| 조건 | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| A | 2.5744 | 2.6987 | 3.7048 | 4.7348 | 3.4419 | 4.6038 |
| C | 10.0017 | 9.9960 | 10.4204 | 10.7795 | 10.0232 | 10.4906 |
| E_count2 | 10.4357 | 10.5243 | 9.0735 | 9.9914 | 9.2113 | 10.1130 |
| E_count3 | 10.4999 | 10.8914 | 11.0860 | 10.9860 | 11.3656 | 10.7615 |
| E_count4 | 8.6880 | 9.0612 | 9.0776 | 8.9423 | 8.9279 | 8.9304 |
| E_count5 | 7.3645 | 7.7797 | 8.0783 | 7.6157 | 8.1856 | 7.3601 |
| E | 10.8144 | 10.6874 | 11.3714 | 11.4148 | 10.9542 | 11.1596 |

### 대상 위치별 aIoU

| 조건 | 0 | 1 | 2 |
|---|---:|---:|---:|
| A | 2.6365 | 3.5733 | 4.6693 |
| C | 9.9988 | 10.2218 | 10.6351 |
| E_count2 | 10.4800 | 9.1424 | 10.0522 |
| E_count3 | 10.6956 | 11.2258 | 10.8737 |
| E_count4 | 8.8746 | 9.0027 | 8.9364 |
| E_count5 | 7.5721 | 8.1319 | 7.4879 |
| E | 10.7509 | 11.1628 | 11.2872 |

### heldout 여부별 aIoU

| 조건 | False | True |
|---|---:|---:|
| A | 3.3218 | 4.6925 |
| C | 10.0913 | 10.9641 |
| E_count2 | 9.5075 | 11.2358 |
| E_count3 | 10.6007 | 12.0902 |
| E_count4 | 8.5326 | 10.3564 |
| E_count5 | 7.5640 | 8.3140 |
| E | 10.8387 | 11.8659 |

### 세부 조건 aIoU

조건 이름은 suite | 물체 수 | 배치 | 순서 | 간격 순서다. 단일 평균은 조건 구성의 영향을 받으므로 세부 표를 함께 해석한다.

| 조건 | 세부 조건 | n | aIoU | 대상 crop aIoU |
|---|---|---:|---:|---:|
| A | layout_order / n3 / bent / 0 / close | 144 | 2.8055 | 4.1623 |
| A | layout_order / n3 / bent / 0 / moderate | 144 | 2.1545 | 3.2057 |
| A | layout_order / n3 / bent / 1 / close | 144 | 2.6080 | 4.3892 |
| A | layout_order / n3 / bent / 1 / moderate | 144 | 2.0717 | 3.6128 |
| A | layout_order / n3 / bent / 2 / close | 144 | 2.7180 | 4.1974 |
| A | layout_order / n3 / bent / 2 / moderate | 144 | 2.1669 | 3.1946 |
| A | layout_order / n3 / bent / 3 / close | 144 | 6.5598 | 7.9181 |
| A | layout_order / n3 / bent / 3 / moderate | 144 | 6.2162 | 7.3041 |
| A | layout_order / n3 / bent / 4 / close | 144 | 2.5054 | 4.4688 |
| A | layout_order / n3 / bent / 4 / moderate | 144 | 2.0569 | 3.6134 |
| A | layout_order / n3 / bent / 5 / close | 144 | 5.7585 | 6.9068 |
| A | layout_order / n3 / bent / 5 / moderate | 144 | 6.7581 | 8.0091 |
| A | layout_order / n3 / line / 0 / close | 144 | 2.9945 | 4.4599 |
| A | layout_order / n3 / line / 0 / moderate | 144 | 2.3431 | 4.0188 |
| A | layout_order / n3 / line / 1 / close | 144 | 3.0105 | 4.2547 |
| A | layout_order / n3 / line / 1 / moderate | 144 | 3.1045 | 4.4616 |
| A | layout_order / n3 / line / 2 / close | 144 | 5.2073 | 6.6224 |
| A | layout_order / n3 / line / 2 / moderate | 144 | 4.7269 | 5.9831 |
| A | layout_order / n3 / line / 3 / close | 144 | 3.2072 | 4.7886 |
| A | layout_order / n3 / line / 3 / moderate | 144 | 2.9559 | 4.1721 |
| A | layout_order / n3 / line / 4 / close | 144 | 4.6065 | 5.9261 |
| A | layout_order / n3 / line / 4 / moderate | 144 | 4.5988 | 5.8238 |
| A | layout_order / n3 / line / 5 / close | 144 | 2.9853 | 4.4970 |
| A | layout_order / n3 / line / 5 / moderate | 144 | 2.9133 | 4.4396 |
| C | layout_order / n3 / bent / 0 / close | 144 | 8.6760 | 9.7463 |
| C | layout_order / n3 / bent / 0 / moderate | 144 | 9.2373 | 10.0766 |
| C | layout_order / n3 / bent / 1 / close | 144 | 9.5965 | 10.7055 |
| C | layout_order / n3 / bent / 1 / moderate | 144 | 9.2438 | 10.3189 |
| C | layout_order / n3 / bent / 2 / close | 144 | 10.3024 | 11.3154 |
| C | layout_order / n3 / bent / 2 / moderate | 144 | 9.2781 | 10.3345 |
| C | layout_order / n3 / bent / 3 / close | 144 | 10.3726 | 11.8961 |
| C | layout_order / n3 / bent / 3 / moderate | 144 | 10.2843 | 12.0353 |
| C | layout_order / n3 / bent / 4 / close | 144 | 10.3386 | 11.2001 |
| C | layout_order / n3 / bent / 4 / moderate | 144 | 8.9934 | 10.2245 |
| C | layout_order / n3 / bent / 5 / close | 144 | 9.2199 | 10.6556 |
| C | layout_order / n3 / bent / 5 / moderate | 144 | 10.8377 | 11.9959 |
| C | layout_order / n3 / line / 0 / close | 144 | 10.8079 | 11.7231 |
| C | layout_order / n3 / line / 0 / moderate | 144 | 11.2855 | 12.0205 |
| C | layout_order / n3 / line / 1 / close | 144 | 10.6499 | 11.3525 |
| C | layout_order / n3 / line / 1 / moderate | 144 | 10.4938 | 11.1322 |
| C | layout_order / n3 / line / 2 / close | 144 | 11.5922 | 12.6275 |
| C | layout_order / n3 / line / 2 / moderate | 144 | 10.5089 | 11.4500 |
| C | layout_order / n3 / line / 3 / close | 144 | 11.7163 | 12.6264 |
| C | layout_order / n3 / line / 3 / moderate | 144 | 10.7448 | 11.5418 |
| C | layout_order / n3 / line / 4 / close | 144 | 10.3177 | 11.0028 |
| C | layout_order / n3 / line / 4 / moderate | 144 | 10.4429 | 10.9938 |
| C | layout_order / n3 / line / 5 / close | 144 | 10.6082 | 11.5188 |
| C | layout_order / n3 / line / 5 / moderate | 144 | 11.2966 | 11.8749 |
| E_count2 | layout_order / n3 / bent / 0 / close | 144 | 9.8014 | 11.2263 |
| E_count2 | layout_order / n3 / bent / 0 / moderate | 144 | 9.9143 | 11.2848 |
| E_count2 | layout_order / n3 / bent / 1 / close | 144 | 10.5157 | 11.8790 |
| E_count2 | layout_order / n3 / bent / 1 / moderate | 144 | 10.4946 | 11.7034 |
| E_count2 | layout_order / n3 / bent / 2 / close | 144 | 11.1541 | 12.7609 |
| E_count2 | layout_order / n3 / bent / 2 / moderate | 144 | 9.6777 | 11.0201 |
| E_count2 | layout_order / n3 / bent / 3 / close | 144 | 9.1067 | 11.1624 |
| E_count2 | layout_order / n3 / bent / 3 / moderate | 144 | 9.3065 | 11.5787 |
| E_count2 | layout_order / n3 / bent / 4 / close | 144 | 10.9708 | 12.0888 |
| E_count2 | layout_order / n3 / bent / 4 / moderate | 144 | 9.8969 | 11.0761 |
| E_count2 | layout_order / n3 / bent / 5 / close | 144 | 8.1512 | 10.1544 |
| E_count2 | layout_order / n3 / bent / 5 / moderate | 144 | 10.2291 | 11.6994 |
| E_count2 | layout_order / n3 / line / 0 / close | 144 | 10.8839 | 12.2416 |
| E_count2 | layout_order / n3 / line / 0 / moderate | 144 | 11.1431 | 12.5213 |
| E_count2 | layout_order / n3 / line / 1 / close | 144 | 10.6034 | 11.6051 |
| E_count2 | layout_order / n3 / line / 1 / moderate | 144 | 10.4833 | 11.4183 |
| E_count2 | layout_order / n3 / line / 2 / close | 144 | 8.1832 | 11.0822 |
| E_count2 | layout_order / n3 / line / 2 / moderate | 144 | 7.2791 | 9.3666 |
| E_count2 | layout_order / n3 / line / 3 / close | 144 | 11.1386 | 12.3168 |
| E_count2 | layout_order / n3 / line / 3 / moderate | 144 | 10.4140 | 11.3315 |
| E_count2 | layout_order / n3 / line / 4 / close | 144 | 8.3060 | 10.2392 |
| E_count2 | layout_order / n3 / line / 4 / moderate | 144 | 7.6716 | 9.5348 |
| E_count2 | layout_order / n3 / line / 5 / close | 144 | 11.4251 | 12.4934 |
| E_count2 | layout_order / n3 / line / 5 / moderate | 144 | 10.6467 | 11.6978 |
| E_count3 | layout_order / n3 / bent / 0 / close | 144 | 9.4212 | 10.5022 |
| E_count3 | layout_order / n3 / bent / 0 / moderate | 144 | 9.4497 | 10.3794 |
| E_count3 | layout_order / n3 / bent / 1 / close | 144 | 10.3648 | 11.4411 |
| E_count3 | layout_order / n3 / bent / 1 / moderate | 144 | 10.2966 | 11.4417 |
| E_count3 | layout_order / n3 / bent / 2 / close | 144 | 10.7110 | 11.7391 |
| E_count3 | layout_order / n3 / bent / 2 / moderate | 144 | 9.9245 | 10.9792 |
| E_count3 | layout_order / n3 / bent / 3 / close | 144 | 10.5979 | 12.3052 |
| E_count3 | layout_order / n3 / bent / 3 / moderate | 144 | 10.3059 | 12.1879 |
| E_count3 | layout_order / n3 / bent / 4 / close | 144 | 10.5339 | 11.2245 |
| E_count3 | layout_order / n3 / bent / 4 / moderate | 144 | 10.3129 | 11.2657 |
| E_count3 | layout_order / n3 / bent / 5 / close | 144 | 9.6568 | 10.9409 |
| E_count3 | layout_order / n3 / bent / 5 / moderate | 144 | 10.7917 | 12.2202 |
| E_count3 | layout_order / n3 / line / 0 / close | 144 | 11.6128 | 12.5010 |
| E_count3 | layout_order / n3 / line / 0 / moderate | 144 | 11.5159 | 12.3129 |
| E_count3 | layout_order / n3 / line / 1 / close | 144 | 11.3581 | 12.3367 |
| E_count3 | layout_order / n3 / line / 1 / moderate | 144 | 11.5461 | 12.4067 |
| E_count3 | layout_order / n3 / line / 2 / close | 144 | 12.4419 | 13.3929 |
| E_count3 | layout_order / n3 / line / 2 / moderate | 144 | 11.2666 | 12.2090 |
| E_count3 | layout_order / n3 / line / 3 / close | 144 | 12.0733 | 12.7883 |
| E_count3 | layout_order / n3 / line / 3 / moderate | 144 | 10.9667 | 11.6639 |
| E_count3 | layout_order / n3 / line / 4 / close | 144 | 11.8942 | 12.4710 |
| E_count3 | layout_order / n3 / line / 4 / moderate | 144 | 12.7214 | 13.1473 |
| E_count3 | layout_order / n3 / line / 5 / close | 144 | 11.0761 | 11.7420 |
| E_count3 | layout_order / n3 / line / 5 / moderate | 144 | 11.5215 | 12.1814 |
| E_count4 | layout_order / n3 / bent / 0 / close | 144 | 7.9519 | 8.7418 |
| E_count4 | layout_order / n3 / bent / 0 / moderate | 144 | 8.1059 | 8.8200 |
| E_count4 | layout_order / n3 / bent / 1 / close | 144 | 8.3449 | 9.4497 |
| E_count4 | layout_order / n3 / bent / 1 / moderate | 144 | 8.0182 | 8.8056 |
| E_count4 | layout_order / n3 / bent / 2 / close | 144 | 8.1615 | 9.1306 |
| E_count4 | layout_order / n3 / bent / 2 / moderate | 144 | 7.8243 | 8.8165 |
| E_count4 | layout_order / n3 / bent / 3 / close | 144 | 8.2764 | 9.6369 |
| E_count4 | layout_order / n3 / bent / 3 / moderate | 144 | 8.0078 | 9.3427 |
| E_count4 | layout_order / n3 / bent / 4 / close | 144 | 8.7829 | 9.5080 |
| E_count4 | layout_order / n3 / bent / 4 / moderate | 144 | 8.3478 | 9.1027 |
| E_count4 | layout_order / n3 / bent / 5 / close | 144 | 7.8038 | 8.6404 |
| E_count4 | layout_order / n3 / bent / 5 / moderate | 144 | 8.3740 | 9.1079 |
| E_count4 | layout_order / n3 / line / 0 / close | 144 | 8.9895 | 9.7295 |
| E_count4 | layout_order / n3 / line / 0 / moderate | 144 | 9.7046 | 10.2864 |
| E_count4 | layout_order / n3 / line / 1 / close | 144 | 9.9538 | 10.7258 |
| E_count4 | layout_order / n3 / line / 1 / moderate | 144 | 9.9279 | 10.5560 |
| E_count4 | layout_order / n3 / line / 2 / close | 144 | 10.4933 | 11.4323 |
| E_count4 | layout_order / n3 / line / 2 / moderate | 144 | 9.8312 | 10.7039 |
| E_count4 | layout_order / n3 / line / 3 / close | 144 | 9.9259 | 10.8891 |
| E_count4 | layout_order / n3 / line / 3 / moderate | 144 | 9.5592 | 10.7413 |
| E_count4 | layout_order / n3 / line / 4 / close | 144 | 8.5763 | 9.3985 |
| E_count4 | layout_order / n3 / line / 4 / moderate | 144 | 10.0044 | 10.6729 |
| E_count4 | layout_order / n3 / line / 5 / close | 144 | 9.4175 | 10.1406 |
| E_count4 | layout_order / n3 / line / 5 / moderate | 144 | 10.1264 | 10.7006 |
| E_count5 | layout_order / n3 / bent / 0 / close | 144 | 6.7991 | 7.4546 |
| E_count5 | layout_order / n3 / bent / 0 / moderate | 144 | 6.9632 | 7.6911 |
| E_count5 | layout_order / n3 / bent / 1 / close | 144 | 6.8431 | 7.3940 |
| E_count5 | layout_order / n3 / bent / 1 / moderate | 144 | 6.9881 | 7.6375 |
| E_count5 | layout_order / n3 / bent / 2 / close | 144 | 7.4535 | 8.2384 |
| E_count5 | layout_order / n3 / bent / 2 / moderate | 144 | 7.0704 | 7.9532 |
| E_count5 | layout_order / n3 / bent / 3 / close | 144 | 6.1087 | 6.9258 |
| E_count5 | layout_order / n3 / bent / 3 / moderate | 144 | 5.7827 | 6.6510 |
| E_count5 | layout_order / n3 / bent / 4 / close | 144 | 8.0288 | 8.6065 |
| E_count5 | layout_order / n3 / bent / 4 / moderate | 144 | 7.2327 | 7.9517 |
| E_count5 | layout_order / n3 / bent / 5 / close | 144 | 5.9004 | 6.6299 |
| E_count5 | layout_order / n3 / bent / 5 / moderate | 144 | 6.2869 | 7.0248 |
| E_count5 | layout_order / n3 / line / 0 / close | 144 | 7.5316 | 8.1913 |
| E_count5 | layout_order / n3 / line / 0 / moderate | 144 | 8.1640 | 8.7933 |
| E_count5 | layout_order / n3 / line / 1 / close | 144 | 8.8149 | 9.6854 |
| E_count5 | layout_order / n3 / line / 1 / moderate | 144 | 8.4729 | 9.2629 |
| E_count5 | layout_order / n3 / line / 2 / close | 144 | 9.0126 | 9.8627 |
| E_count5 | layout_order / n3 / line / 2 / moderate | 144 | 8.7767 | 9.6377 |
| E_count5 | layout_order / n3 / line / 3 / close | 144 | 9.0351 | 9.8338 |
| E_count5 | layout_order / n3 / line / 3 / moderate | 144 | 9.5363 | 10.5324 |
| E_count5 | layout_order / n3 / line / 4 / close | 144 | 7.8267 | 8.5874 |
| E_count5 | layout_order / n3 / line / 4 / moderate | 144 | 9.6541 | 10.3100 |
| E_count5 | layout_order / n3 / line / 5 / close | 144 | 8.1703 | 8.8344 |
| E_count5 | layout_order / n3 / line / 5 / moderate | 144 | 9.0826 | 9.7312 |
| E | layout_order / n3 / bent / 0 / close | 144 | 9.7169 | 10.8315 |
| E | layout_order / n3 / bent / 0 / moderate | 144 | 10.3673 | 11.2108 |
| E | layout_order / n3 / bent / 1 / close | 144 | 10.7861 | 11.9806 |
| E | layout_order / n3 / bent / 1 / moderate | 144 | 9.8416 | 11.0651 |
| E | layout_order / n3 / bent / 2 / close | 144 | 11.7221 | 12.5599 |
| E | layout_order / n3 / bent / 2 / moderate | 144 | 10.1458 | 11.2533 |
| E | layout_order / n3 / bent / 3 / close | 144 | 10.7416 | 12.3682 |
| E | layout_order / n3 / bent / 3 / moderate | 144 | 10.9230 | 12.7318 |
| E | layout_order / n3 / bent / 4 / close | 144 | 11.2577 | 12.1303 |
| E | layout_order / n3 / bent / 4 / moderate | 144 | 10.0029 | 11.2143 |
| E | layout_order / n3 / bent / 5 / close | 144 | 9.8213 | 11.3747 |
| E | layout_order / n3 / bent / 5 / moderate | 144 | 11.3292 | 12.5782 |
| E | layout_order / n3 / line / 0 / close | 144 | 11.4792 | 12.4668 |
| E | layout_order / n3 / line / 0 / moderate | 144 | 11.6944 | 12.5416 |
| E | layout_order / n3 / line / 1 / close | 144 | 11.2604 | 12.0704 |
| E | layout_order / n3 / line / 1 / moderate | 144 | 10.8614 | 11.5733 |
| E | layout_order / n3 / line / 2 / close | 144 | 12.5728 | 13.6425 |
| E | layout_order / n3 / line / 2 / moderate | 144 | 11.0451 | 12.1410 |
| E | layout_order / n3 / line / 3 / close | 144 | 12.3008 | 13.2897 |
| E | layout_order / n3 / line / 3 / moderate | 144 | 11.6938 | 12.3888 |
| E | layout_order / n3 / line / 4 / close | 144 | 11.5081 | 12.1855 |
| E | layout_order / n3 / line / 4 / moderate | 144 | 11.0480 | 11.6958 |
| E | layout_order / n3 / line / 5 / close | 144 | 11.4779 | 12.2265 |
| E | layout_order / n3 / line / 5 / moderate | 144 | 12.0102 | 12.5618 |

### 실행 기록

시간은 cache 추출을 제외한 평가 루프 및 전체 실행 기록이며, 반복 latency benchmark가 아니다.

| 조건 | 선택 epoch | 평가 루프(초) | 전체(초) | peak allocated(GiB) | GPU |
|---|---:|---:|---:|---:|---|
| A | 19 | 14.76 | 22.77 | 1.800 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| C | 11 | 13.99 | 26.46 | 1.800 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| E_count2 | 8 | 26.11 | 41.53 | 1.933 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| E_count3 | 8 | 24.80 | 40.27 | 1.933 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| E_count4 | 9 | 18.58 | 32.40 | 1.933 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| E_count5 | 8 | 20.08 | 33.36 | 1.933 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| E | 11 | 16.88 | 29.09 | 1.933 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |

결과 출처:

- A: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/A_seen_layout/results.json`; checkpoint SHA256 `0cb03f3e2baf6fc30ad5ac3c9f40c4582371e8cf20bcd84996ae04c42843b393`
- C: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/C_seen_layout/results.json`; checkpoint SHA256 `ce328abb6b452e4e2a90dbc20a2d1593809f1967e7ab02314d7820fdb47f35cf`
- E_count2: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count2_seen_layout/results.json`; checkpoint SHA256 `2f4460f0639e72de58f9722316a0274cdcb093dc8a9c37bc49ebeb2bdd1f0958`
- E_count3: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count3_seen_layout/results.json`; checkpoint SHA256 `c90878d92a6c725a0985e8d389ad9362ce3f21bbc72a8335055892f022689afc`
- E_count4: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count4_seen_layout/results.json`; checkpoint SHA256 `4a67927c65ce5f7874c70c732f3675c53b97fbfac6f6104771aeb599a81df808`
- E_count5: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count5_seen_layout/results.json`; checkpoint SHA256 `08194c1e512a9b0e1f8524237a07bde6cc15d51b8ac1ab71aa68dae4f451289b`
- E: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_seen_layout/results.json`; checkpoint SHA256 `0291b4accad7076c9d24001638e277e25603c9f9ab01c499270fb8da93a5aa31`

## seen: test.json

- 평가 표본: 8,490개
- Manifest SHA256: `ea3d5ac2feeeb0b583e7e486ccacd8599e8a896a61940af90b9f39bc8b686072`

| 조건 | 전체 aIoU | AUC | SIM | MAE | 대상 crop aIoU | 방해 물체 활성점 비율 | 대상 affordance recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 2.7940 | 63.1111 | 16.6288 | 0.07774 | 4.0370 | 2.041% | 8.052% |
| C | 8.9441 | 86.7805 | 36.5673 | 0.03912 | 9.8469 | 0.188% | 20.304% |
| E_count2 | 7.9359 | 82.3811 | 31.0724 | 0.04916 | 9.2969 | 0.448% | 19.146% |
| E_count3 | 9.8989 | 86.7755 | 36.9694 | 0.03984 | 10.8746 | 0.239% | 23.024% |
| E_count4 | 9.3047 | 88.1504 | 37.6294 | 0.03766 | 10.0299 | 0.149% | 21.551% |
| E_count5 | 8.9525 | 87.7376 | 36.8768 | 0.03631 | 9.7524 | 0.111% | 19.088% |
| E | 9.6082 | 87.2416 | 37.2863 | 0.03838 | 10.5429 | 0.178% | 21.474% |

### 물체 수별 aIoU

| 조건 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|
| A | 6.3378 | 2.9447 | 2.2500 | 1.3764 | 1.0611 |
| C | 13.4417 | 11.0677 | 8.8194 | 6.8673 | 4.5244 |
| E_count2 | 14.1964 | 9.6849 | 7.3259 | 4.9961 | 3.4764 |
| E_count3 | 12.7851 | 12.0396 | 10.5131 | 8.2196 | 5.9373 |
| E_count4 | 9.9761 | 10.3983 | 10.1965 | 8.7582 | 7.1942 |
| E_count5 | 8.3351 | 9.1491 | 9.8350 | 9.5760 | 7.8672 |
| E | 13.8664 | 11.6033 | 9.7099 | 7.6853 | 5.1761 |

### 배치별 aIoU

| 조건 | line |
|---|---:|
| A | 2.7940 |
| C | 8.9441 |
| E_count2 | 7.9359 |
| E_count3 | 9.8989 |
| E_count4 | 9.3047 |
| E_count5 | 8.9525 |
| E | 9.6082 |

### 순서별 aIoU

| 조건 | base |
|---|---:|
| A | 2.7940 |
| C | 8.9441 |
| E_count2 | 7.9359 |
| E_count3 | 9.8989 |
| E_count4 | 9.3047 |
| E_count5 | 8.9525 |
| E | 9.6082 |

### 대상 위치별 aIoU

| 조건 | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| A | 3.2219 | 4.0893 | 2.3957 | 1.3021 | 0.3633 | 0.7216 |
| C | 9.6757 | 10.3586 | 8.4451 | 8.0045 | 5.6689 | 3.5017 |
| E_count2 | 8.6744 | 9.6124 | 7.2811 | 6.7301 | 4.4305 | 2.4878 |
| E_count3 | 10.3285 | 10.8820 | 9.9992 | 9.2584 | 7.1318 | 5.3689 |
| E_count4 | 9.2380 | 9.9385 | 9.6822 | 9.1899 | 7.8763 | 5.7904 |
| E_count5 | 8.1961 | 9.3227 | 9.3617 | 10.0116 | 8.8635 | 6.3542 |
| E | 10.2489 | 10.9717 | 9.3533 | 8.6112 | 6.5038 | 3.9034 |

### heldout 여부별 aIoU

| 조건 | False | True |
|---|---:|---:|
| A | 2.6159 | 3.3855 |
| C | 8.3964 | 10.7626 |
| E_count2 | 7.2950 | 10.0644 |
| E_count3 | 9.3280 | 11.7947 |
| E_count4 | 8.7005 | 11.3110 |
| E_count5 | 8.4621 | 10.5808 |
| E | 8.9604 | 11.7593 |

### 세부 조건 aIoU

조건 이름은 suite | 물체 수 | 배치 | 순서 | 간격 순서다. 단일 평균은 조건 구성의 영향을 받으므로 세부 표를 함께 해석한다.

| 조건 | 세부 조건 | n | aIoU | 대상 crop aIoU |
|---|---|---:|---:|---:|
| A | object_count / n2 / line / base / close | 566 | 6.6526 | 7.9250 |
| A | object_count / n2 / line / base / moderate | 566 | 5.8889 | 7.1959 |
| A | object_count / n2 / line / base / touch | 566 | 6.4720 | 7.9377 |
| A | object_count / n3 / line / base / close | 566 | 3.1033 | 4.3926 |
| A | object_count / n3 / line / base / moderate | 566 | 2.9687 | 4.2464 |
| A | object_count / n3 / line / base / touch | 566 | 2.7621 | 4.0778 |
| A | object_count / n4 / line / base / close | 566 | 2.2651 | 3.5323 |
| A | object_count / n4 / line / base / moderate | 566 | 2.0999 | 3.4962 |
| A | object_count / n4 / line / base / touch | 566 | 2.3850 | 3.8024 |
| A | object_count / n5 / line / base / close | 566 | 1.4084 | 2.6608 |
| A | object_count / n5 / line / base / moderate | 566 | 1.1736 | 2.3723 |
| A | object_count / n5 / line / base / touch | 566 | 1.5471 | 2.8649 |
| A | object_count / n6 / line / base / close | 566 | 1.0967 | 1.9743 |
| A | object_count / n6 / line / base / moderate | 566 | 1.0125 | 1.9757 |
| A | object_count / n6 / line / base / touch | 566 | 1.0741 | 2.1013 |
| C | object_count / n2 / line / base / close | 566 | 13.4510 | 13.8408 |
| C | object_count / n2 / line / base / moderate | 566 | 13.3253 | 13.6600 |
| C | object_count / n2 / line / base / touch | 566 | 13.5489 | 13.9633 |
| C | object_count / n3 / line / base / close | 566 | 11.0445 | 11.7899 |
| C | object_count / n3 / line / base / moderate | 566 | 11.0680 | 11.7303 |
| C | object_count / n3 / line / base / touch | 566 | 11.0907 | 11.9425 |
| C | object_count / n4 / line / base / close | 566 | 8.8873 | 9.8265 |
| C | object_count / n4 / line / base / moderate | 566 | 8.3932 | 9.4541 |
| C | object_count / n4 / line / base / touch | 566 | 9.1777 | 10.1945 |
| C | object_count / n5 / line / base / close | 566 | 7.1221 | 8.3506 |
| C | object_count / n5 / line / base / moderate | 566 | 6.2764 | 7.2580 |
| C | object_count / n5 / line / base / touch | 566 | 7.2034 | 8.4460 |
| C | object_count / n6 / line / base / close | 566 | 4.8730 | 6.1403 |
| C | object_count / n6 / line / base / moderate | 566 | 3.8291 | 4.8293 |
| C | object_count / n6 / line / base / touch | 566 | 4.8711 | 6.2783 |
| E_count2 | object_count / n2 / line / base / close | 566 | 14.2036 | 14.6769 |
| E_count2 | object_count / n2 / line / base / moderate | 566 | 14.1179 | 14.5456 |
| E_count2 | object_count / n2 / line / base / touch | 566 | 14.2678 | 14.7412 |
| E_count2 | object_count / n3 / line / base / close | 566 | 9.7295 | 11.2485 |
| E_count2 | object_count / n3 / line / base / moderate | 566 | 9.3064 | 10.7553 |
| E_count2 | object_count / n3 / line / base / touch | 566 | 10.0188 | 11.5142 |
| E_count2 | object_count / n4 / line / base / close | 566 | 7.4805 | 9.2454 |
| E_count2 | object_count / n4 / line / base / moderate | 566 | 6.7968 | 8.4721 |
| E_count2 | object_count / n4 / line / base / touch | 566 | 7.7003 | 9.5128 |
| E_count2 | object_count / n5 / line / base / close | 566 | 5.4240 | 7.1373 |
| E_count2 | object_count / n5 / line / base / moderate | 566 | 4.3235 | 5.6228 |
| E_count2 | object_count / n5 / line / base / touch | 566 | 5.2409 | 7.0519 |
| E_count2 | object_count / n6 / line / base / close | 566 | 3.6550 | 5.2856 |
| E_count2 | object_count / n6 / line / base / moderate | 566 | 2.9040 | 4.0766 |
| E_count2 | object_count / n6 / line / base / touch | 566 | 3.8704 | 5.5675 |
| E_count3 | object_count / n2 / line / base / close | 566 | 13.0122 | 13.4312 |
| E_count3 | object_count / n2 / line / base / moderate | 566 | 12.6878 | 13.0410 |
| E_count3 | object_count / n2 / line / base / touch | 566 | 12.6552 | 13.1371 |
| E_count3 | object_count / n3 / line / base / close | 566 | 12.1557 | 12.8317 |
| E_count3 | object_count / n3 / line / base / moderate | 566 | 11.9745 | 12.6862 |
| E_count3 | object_count / n3 / line / base / touch | 566 | 11.9886 | 12.8524 |
| E_count3 | object_count / n4 / line / base / close | 566 | 10.5594 | 11.5049 |
| E_count3 | object_count / n4 / line / base / moderate | 566 | 10.1716 | 11.2795 |
| E_count3 | object_count / n4 / line / base / touch | 566 | 10.8081 | 11.8332 |
| E_count3 | object_count / n5 / line / base / close | 566 | 8.5933 | 9.8690 |
| E_count3 | object_count / n5 / line / base / moderate | 566 | 7.3817 | 8.6535 |
| E_count3 | object_count / n5 / line / base / touch | 566 | 8.6839 | 9.9506 |
| E_count3 | object_count / n6 / line / base / close | 566 | 6.3979 | 7.8549 |
| E_count3 | object_count / n6 / line / base / moderate | 566 | 4.9361 | 6.1086 |
| E_count3 | object_count / n6 / line / base / touch | 566 | 6.4780 | 8.0854 |
| E_count4 | object_count / n2 / line / base / close | 566 | 9.9837 | 10.3471 |
| E_count4 | object_count / n2 / line / base / moderate | 566 | 10.2095 | 10.5178 |
| E_count4 | object_count / n2 / line / base / touch | 566 | 9.7352 | 10.0568 |
| E_count4 | object_count / n3 / line / base / close | 566 | 10.3935 | 10.9383 |
| E_count4 | object_count / n3 / line / base / moderate | 566 | 10.6346 | 11.1798 |
| E_count4 | object_count / n3 / line / base / touch | 566 | 10.1669 | 10.7627 |
| E_count4 | object_count / n4 / line / base / close | 566 | 10.1948 | 10.9858 |
| E_count4 | object_count / n4 / line / base / moderate | 566 | 10.1387 | 10.9085 |
| E_count4 | object_count / n4 / line / base / touch | 566 | 10.2561 | 10.9717 |
| E_count4 | object_count / n5 / line / base / close | 566 | 9.0080 | 9.8123 |
| E_count4 | object_count / n5 / line / base / moderate | 566 | 8.3640 | 9.2343 |
| E_count4 | object_count / n5 / line / base / touch | 566 | 8.9027 | 9.8524 |
| E_count4 | object_count / n6 / line / base / close | 566 | 7.5493 | 8.7162 |
| E_count4 | object_count / n6 / line / base / moderate | 566 | 6.3921 | 7.3525 |
| E_count4 | object_count / n6 / line / base / touch | 566 | 7.6411 | 8.8131 |
| E_count5 | object_count / n2 / line / base / close | 566 | 8.3427 | 8.6657 |
| E_count5 | object_count / n2 / line / base / moderate | 566 | 8.4710 | 8.7789 |
| E_count5 | object_count / n2 / line / base / touch | 566 | 8.1917 | 8.5379 |
| E_count5 | object_count / n3 / line / base / close | 566 | 9.1777 | 9.7653 |
| E_count5 | object_count / n3 / line / base / moderate | 566 | 9.2915 | 9.9432 |
| E_count5 | object_count / n3 / line / base / touch | 566 | 8.9781 | 9.6550 |
| E_count5 | object_count / n4 / line / base / close | 566 | 9.8435 | 10.7115 |
| E_count5 | object_count / n4 / line / base / moderate | 566 | 9.8867 | 10.7872 |
| E_count5 | object_count / n4 / line / base / touch | 566 | 9.7747 | 10.6073 |
| E_count5 | object_count / n5 / line / base / close | 566 | 9.6656 | 10.6020 |
| E_count5 | object_count / n5 / line / base / moderate | 566 | 9.2878 | 10.1887 |
| E_count5 | object_count / n5 / line / base / touch | 566 | 9.7744 | 10.7824 |
| E_count5 | object_count / n6 / line / base / close | 566 | 8.1164 | 9.3426 |
| E_count5 | object_count / n6 / line / base / moderate | 566 | 7.2922 | 8.4381 |
| E_count5 | object_count / n6 / line / base / touch | 566 | 8.1930 | 9.4795 |
| E | object_count / n2 / line / base / close | 566 | 13.9361 | 14.3165 |
| E | object_count / n2 / line / base / moderate | 566 | 13.6901 | 14.0503 |
| E | object_count / n2 / line / base / touch | 566 | 13.9731 | 14.3903 |
| E | object_count / n3 / line / base / close | 566 | 11.6307 | 12.3392 |
| E | object_count / n3 / line / base / moderate | 566 | 11.6203 | 12.2405 |
| E | object_count / n3 / line / base / touch | 566 | 11.5589 | 12.4562 |
| E | object_count / n4 / line / base / close | 566 | 9.7370 | 10.7635 |
| E | object_count / n4 / line / base / moderate | 566 | 9.3731 | 10.4868 |
| E | object_count / n4 / line / base / touch | 566 | 10.0198 | 11.0986 |
| E | object_count / n5 / line / base / close | 566 | 8.1147 | 9.2862 |
| E | object_count / n5 / line / base / moderate | 566 | 6.8662 | 7.9398 |
| E | object_count / n5 / line / base / touch | 566 | 8.0751 | 9.3250 |
| E | object_count / n6 / line / base / close | 566 | 5.5758 | 6.9494 |
| E | object_count / n6 / line / base / moderate | 566 | 4.2916 | 5.3576 |
| E | object_count / n6 / line / base / touch | 566 | 5.6609 | 7.1430 |

### 실행 기록

시간은 cache 추출을 제외한 평가 루프 및 전체 실행 기록이며, 반복 latency benchmark가 아니다.

| 조건 | 선택 epoch | 평가 루프(초) | 전체(초) | peak allocated(GiB) | GPU |
|---|---:|---:|---:|---:|---|
| A | 19 | 37.86 | 46.64 | 2.311 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| C | 11 | 38.90 | 51.45 | 2.311 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| E_count2 | 8 | 66.13 | 79.47 | 2.577 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| E_count3 | 8 | 65.67 | 81.48 | 2.577 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| E_count4 | 9 | 45.74 | 59.95 | 2.577 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| E_count5 | 8 | 46.94 | 60.08 | 2.577 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| E | 11 | 45.12 | 57.66 | 2.577 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |

결과 출처:

- A: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/A_seen_count/results.json`; checkpoint SHA256 `0cb03f3e2baf6fc30ad5ac3c9f40c4582371e8cf20bcd84996ae04c42843b393`
- C: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/C_seen_count/results.json`; checkpoint SHA256 `ce328abb6b452e4e2a90dbc20a2d1593809f1967e7ab02314d7820fdb47f35cf`
- E_count2: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count2_seen_count/results.json`; checkpoint SHA256 `2f4460f0639e72de58f9722316a0274cdcb093dc8a9c37bc49ebeb2bdd1f0958`
- E_count3: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count3_seen_count/results.json`; checkpoint SHA256 `c90878d92a6c725a0985e8d389ad9362ce3f21bbc72a8335055892f022689afc`
- E_count4: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count4_seen_count/results.json`; checkpoint SHA256 `4a67927c65ce5f7874c70c732f3675c53b97fbfac6f6104771aeb599a81df808`
- E_count5: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count5_seen_count/results.json`; checkpoint SHA256 `08194c1e512a9b0e1f8524237a07bde6cc15d51b8ac1ab71aa68dae4f451289b`
- E: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_seen_count/results.json`; checkpoint SHA256 `0291b4accad7076c9d24001638e277e25603c9f9ab01c499270fb8da93a5aa31`

## unseen: test_layout.json

- 평가 표본: 3,456개
- Manifest SHA256: `a01874490486575be32de8abfff1d551325c8209b83f8e4f2ee1bcf0c36436eb`

| 조건 | 전체 aIoU | AUC | SIM | MAE | 대상 crop aIoU | 방해 물체 활성점 비율 | 대상 affordance recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 2.9990 | 66.3592 | 17.9750 | 0.07534 | 4.2331 | 1.005% | 8.232% |
| C | 8.8473 | 86.2261 | 36.0732 | 0.04160 | 9.6981 | 0.111% | 18.982% |
| E_count2 | 8.8279 | 83.9758 | 33.2340 | 0.04416 | 9.8621 | 0.174% | 18.409% |
| E_count3 | 8.8238 | 85.8897 | 35.1631 | 0.04093 | 9.7151 | 0.136% | 18.469% |
| E_count4 | 7.8779 | 84.9497 | 33.9876 | 0.03911 | 8.7828 | 0.154% | 15.690% |
| E_count5 | 6.4359 | 83.6693 | 31.8444 | 0.03743 | 7.1473 | 0.103% | 10.964% |
| E | 9.5482 | 86.5758 | 36.5259 | 0.04134 | 10.4235 | 0.120% | 20.106% |

### 물체 수별 aIoU

| 조건 | 3 |
|---|---:|
| A | 2.9990 |
| C | 8.8473 |
| E_count2 | 8.8279 |
| E_count3 | 8.8238 |
| E_count4 | 7.8779 |
| E_count5 | 6.4359 |
| E | 9.5482 |

### 배치별 aIoU

| 조건 | bent | line |
|---|---:|---:|
| A | 3.0076 | 2.9903 |
| C | 8.1426 | 9.5521 |
| E_count2 | 8.6229 | 9.0330 |
| E_count3 | 7.9718 | 9.6758 |
| E_count4 | 7.2026 | 8.5532 |
| E_count5 | 5.8887 | 6.9830 |
| E | 8.8196 | 10.2767 |

### 순서별 aIoU

| 조건 | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| A | 2.3032 | 2.2093 | 3.4167 | 3.4417 | 3.3020 | 3.3208 |
| C | 8.5212 | 9.5665 | 8.8327 | 8.6293 | 8.7474 | 8.7869 |
| E_count2 | 9.3164 | 10.1632 | 7.9469 | 8.7201 | 8.2260 | 8.5949 |
| E_count3 | 8.3918 | 9.3770 | 8.9914 | 8.4279 | 8.9290 | 8.8256 |
| E_count4 | 7.3107 | 7.7373 | 8.5278 | 7.6227 | 8.0067 | 8.0622 |
| E_count5 | 5.9972 | 6.3476 | 7.0201 | 6.3128 | 6.4897 | 6.4480 |
| E | 9.3092 | 10.2463 | 9.7501 | 9.1005 | 9.4713 | 9.4117 |

### 대상 위치별 aIoU

| 조건 | 0 | 1 | 2 |
|---|---:|---:|---:|
| A | 2.2563 | 3.3593 | 3.3813 |
| C | 9.0438 | 8.7901 | 8.7081 |
| E_count2 | 9.7398 | 8.0865 | 8.6575 |
| E_count3 | 8.8844 | 8.9602 | 8.6268 |
| E_count4 | 7.5240 | 8.2672 | 7.8425 |
| E_count5 | 6.1724 | 6.7549 | 6.3804 |
| E | 9.7778 | 9.6107 | 9.2561 |

### heldout 여부별 aIoU

| 조건 | False | True |
|---|---:|---:|
| A | 3.1329 | 2.5300 |
| C | 9.9662 | 4.9313 |
| E_count2 | 9.8243 | 5.3405 |
| E_count3 | 10.0210 | 4.6336 |
| E_count4 | 8.9849 | 4.0034 |
| E_count5 | 7.4788 | 2.7856 |
| E | 10.6867 | 5.5635 |

### 세부 조건 aIoU

조건 이름은 suite | 물체 수 | 배치 | 순서 | 간격 순서다. 단일 평균은 조건 구성의 영향을 받으므로 세부 표를 함께 해석한다.

| 조건 | 세부 조건 | n | aIoU | 대상 crop aIoU |
|---|---|---:|---:|---:|
| A | layout_order / n3 / bent / 0 / close | 144 | 2.2847 | 3.9095 |
| A | layout_order / n3 / bent / 0 / moderate | 144 | 2.1851 | 3.1780 |
| A | layout_order / n3 / bent / 1 / close | 144 | 2.4893 | 4.2602 |
| A | layout_order / n3 / bent / 1 / moderate | 144 | 1.9592 | 3.4911 |
| A | layout_order / n3 / bent / 2 / close | 144 | 2.6696 | 3.9960 |
| A | layout_order / n3 / bent / 2 / moderate | 144 | 2.3534 | 3.2716 |
| A | layout_order / n3 / bent / 3 / close | 144 | 4.8222 | 6.2415 |
| A | layout_order / n3 / bent / 3 / moderate | 144 | 4.4999 | 5.6259 |
| A | layout_order / n3 / bent / 4 / close | 144 | 2.2008 | 3.3538 |
| A | layout_order / n3 / bent / 4 / moderate | 144 | 2.0053 | 3.1643 |
| A | layout_order / n3 / bent / 5 / close | 144 | 4.0230 | 4.8954 |
| A | layout_order / n3 / bent / 5 / moderate | 144 | 4.5987 | 5.8107 |
| A | layout_order / n3 / line / 0 / close | 144 | 2.6307 | 4.1420 |
| A | layout_order / n3 / line / 0 / moderate | 144 | 2.1123 | 3.4004 |
| A | layout_order / n3 / line / 1 / close | 144 | 2.4368 | 3.5856 |
| A | layout_order / n3 / line / 1 / moderate | 144 | 1.9521 | 3.1595 |
| A | layout_order / n3 / line / 2 / close | 144 | 4.3208 | 5.9169 |
| A | layout_order / n3 / line / 2 / moderate | 144 | 4.3231 | 5.4209 |
| A | layout_order / n3 / line / 3 / close | 144 | 2.1957 | 3.5620 |
| A | layout_order / n3 / line / 3 / moderate | 144 | 2.2490 | 3.2095 |
| A | layout_order / n3 / line / 4 / close | 144 | 4.6124 | 5.8121 |
| A | layout_order / n3 / line / 4 / moderate | 144 | 4.3894 | 5.5020 |
| A | layout_order / n3 / line / 5 / close | 144 | 2.4792 | 3.5190 |
| A | layout_order / n3 / line / 5 / moderate | 144 | 2.1823 | 3.1656 |
| C | layout_order / n3 / bent / 0 / close | 144 | 7.7776 | 8.6428 |
| C | layout_order / n3 / bent / 0 / moderate | 144 | 7.6706 | 8.4835 |
| C | layout_order / n3 / bent / 1 / close | 144 | 9.2689 | 9.8184 |
| C | layout_order / n3 / bent / 1 / moderate | 144 | 9.1405 | 9.8528 |
| C | layout_order / n3 / bent / 2 / close | 144 | 8.4398 | 9.3100 |
| C | layout_order / n3 / bent / 2 / moderate | 144 | 8.0596 | 8.9280 |
| C | layout_order / n3 / bent / 3 / close | 144 | 8.1270 | 9.3968 |
| C | layout_order / n3 / bent / 3 / moderate | 144 | 7.6093 | 8.7598 |
| C | layout_order / n3 / bent / 4 / close | 144 | 8.0672 | 8.9973 |
| C | layout_order / n3 / bent / 4 / moderate | 144 | 8.0841 | 8.8781 |
| C | layout_order / n3 / bent / 5 / close | 144 | 7.6018 | 8.4246 |
| C | layout_order / n3 / bent / 5 / moderate | 144 | 7.8642 | 8.8354 |
| C | layout_order / n3 / line / 0 / close | 144 | 9.1089 | 10.0531 |
| C | layout_order / n3 / line / 0 / moderate | 144 | 9.5274 | 10.4070 |
| C | layout_order / n3 / line / 1 / close | 144 | 10.1167 | 10.7727 |
| C | layout_order / n3 / line / 1 / moderate | 144 | 9.7398 | 10.5445 |
| C | layout_order / n3 / line / 2 / close | 144 | 9.7718 | 10.9938 |
| C | layout_order / n3 / line / 2 / moderate | 144 | 9.0597 | 10.1998 |
| C | layout_order / n3 / line / 3 / close | 144 | 9.4901 | 10.2443 |
| C | layout_order / n3 / line / 3 / moderate | 144 | 9.2907 | 9.9664 |
| C | layout_order / n3 / line / 4 / close | 144 | 9.6910 | 10.4480 |
| C | layout_order / n3 / line / 4 / moderate | 144 | 9.1472 | 9.8439 |
| C | layout_order / n3 / line / 5 / close | 144 | 10.0427 | 10.7027 |
| C | layout_order / n3 / line / 5 / moderate | 144 | 9.6389 | 10.2516 |
| E_count2 | layout_order / n3 / bent / 0 / close | 144 | 8.5067 | 9.5621 |
| E_count2 | layout_order / n3 / bent / 0 / moderate | 144 | 8.7329 | 9.4897 |
| E_count2 | layout_order / n3 / bent / 1 / close | 144 | 10.1456 | 10.8824 |
| E_count2 | layout_order / n3 / bent / 1 / moderate | 144 | 9.6478 | 10.4893 |
| E_count2 | layout_order / n3 / bent / 2 / close | 144 | 9.6763 | 10.6969 |
| E_count2 | layout_order / n3 / bent / 2 / moderate | 144 | 8.7605 | 9.8167 |
| E_count2 | layout_order / n3 / bent / 3 / close | 144 | 8.2474 | 9.6780 |
| E_count2 | layout_order / n3 / bent / 3 / moderate | 144 | 7.3354 | 8.5634 |
| E_count2 | layout_order / n3 / bent / 4 / close | 144 | 9.1584 | 10.0801 |
| E_count2 | layout_order / n3 / bent / 4 / moderate | 144 | 8.7426 | 9.7221 |
| E_count2 | layout_order / n3 / bent / 5 / close | 144 | 6.7950 | 8.2162 |
| E_count2 | layout_order / n3 / bent / 5 / moderate | 144 | 7.7258 | 9.3706 |
| E_count2 | layout_order / n3 / line / 0 / close | 144 | 9.9399 | 10.7529 |
| E_count2 | layout_order / n3 / line / 0 / moderate | 144 | 10.0860 | 10.8863 |
| E_count2 | layout_order / n3 / line / 1 / close | 144 | 11.1098 | 11.9571 |
| E_count2 | layout_order / n3 / line / 1 / moderate | 144 | 9.7496 | 10.6533 |
| E_count2 | layout_order / n3 / line / 2 / close | 144 | 7.4421 | 9.1371 |
| E_count2 | layout_order / n3 / line / 2 / moderate | 144 | 5.9089 | 7.1407 |
| E_count2 | layout_order / n3 / line / 3 / close | 144 | 9.9791 | 10.6964 |
| E_count2 | layout_order / n3 / line / 3 / moderate | 144 | 9.3184 | 9.9424 |
| E_count2 | layout_order / n3 / line / 4 / close | 144 | 8.2225 | 9.5144 |
| E_count2 | layout_order / n3 / line / 4 / moderate | 144 | 6.7804 | 7.9092 |
| E_count2 | layout_order / n3 / line / 5 / close | 144 | 10.3305 | 11.2494 |
| E_count2 | layout_order / n3 / line / 5 / moderate | 144 | 9.5285 | 10.2836 |
| E_count3 | layout_order / n3 / bent / 0 / close | 144 | 7.4661 | 8.3250 |
| E_count3 | layout_order / n3 / bent / 0 / moderate | 144 | 7.3850 | 8.1329 |
| E_count3 | layout_order / n3 / bent / 1 / close | 144 | 8.5819 | 9.1816 |
| E_count3 | layout_order / n3 / bent / 1 / moderate | 144 | 8.6383 | 9.6039 |
| E_count3 | layout_order / n3 / bent / 2 / close | 144 | 8.3109 | 9.1834 |
| E_count3 | layout_order / n3 / bent / 2 / moderate | 144 | 7.8594 | 8.7674 |
| E_count3 | layout_order / n3 / bent / 3 / close | 144 | 7.8947 | 9.0068 |
| E_count3 | layout_order / n3 / bent / 3 / moderate | 144 | 7.3070 | 8.4430 |
| E_count3 | layout_order / n3 / bent / 4 / close | 144 | 8.5784 | 9.3486 |
| E_count3 | layout_order / n3 / bent / 4 / moderate | 144 | 8.1184 | 8.9537 |
| E_count3 | layout_order / n3 / bent / 5 / close | 144 | 7.6048 | 8.3445 |
| E_count3 | layout_order / n3 / bent / 5 / moderate | 144 | 7.9161 | 8.7161 |
| E_count3 | layout_order / n3 / line / 0 / close | 144 | 9.2064 | 10.2152 |
| E_count3 | layout_order / n3 / line / 0 / moderate | 144 | 9.5096 | 10.5713 |
| E_count3 | layout_order / n3 / line / 1 / close | 144 | 10.3399 | 11.2027 |
| E_count3 | layout_order / n3 / line / 1 / moderate | 144 | 9.9477 | 10.9893 |
| E_count3 | layout_order / n3 / line / 2 / close | 144 | 10.1084 | 11.0922 |
| E_count3 | layout_order / n3 / line / 2 / moderate | 144 | 9.6870 | 10.6421 |
| E_count3 | layout_order / n3 / line / 3 / close | 144 | 9.4475 | 10.3493 |
| E_count3 | layout_order / n3 / line / 3 / moderate | 144 | 9.0627 | 9.9631 |
| E_count3 | layout_order / n3 / line / 4 / close | 144 | 9.6614 | 10.4856 |
| E_count3 | layout_order / n3 / line / 4 / moderate | 144 | 9.3577 | 10.2284 |
| E_count3 | layout_order / n3 / line / 5 / close | 144 | 9.8233 | 10.6695 |
| E_count3 | layout_order / n3 / line / 5 / moderate | 144 | 9.9583 | 10.7461 |
| E_count4 | layout_order / n3 / bent / 0 / close | 144 | 6.8527 | 7.7740 |
| E_count4 | layout_order / n3 / bent / 0 / moderate | 144 | 6.4354 | 7.3534 |
| E_count4 | layout_order / n3 / bent / 1 / close | 144 | 7.3551 | 8.2380 |
| E_count4 | layout_order / n3 / bent / 1 / moderate | 144 | 7.1410 | 8.1219 |
| E_count4 | layout_order / n3 / bent / 2 / close | 144 | 8.1136 | 9.0484 |
| E_count4 | layout_order / n3 / bent / 2 / moderate | 144 | 7.3672 | 8.3071 |
| E_count4 | layout_order / n3 / bent / 3 / close | 144 | 7.4839 | 8.6271 |
| E_count4 | layout_order / n3 / bent / 3 / moderate | 144 | 6.8113 | 7.8418 |
| E_count4 | layout_order / n3 / bent / 4 / close | 144 | 6.9908 | 7.7243 |
| E_count4 | layout_order / n3 / bent / 4 / moderate | 144 | 7.1700 | 7.9348 |
| E_count4 | layout_order / n3 / bent / 5 / close | 144 | 7.3720 | 8.2141 |
| E_count4 | layout_order / n3 / bent / 5 / moderate | 144 | 7.3383 | 8.1338 |
| E_count4 | layout_order / n3 / line / 0 / close | 144 | 7.6022 | 8.6756 |
| E_count4 | layout_order / n3 / line / 0 / moderate | 144 | 8.3527 | 9.1496 |
| E_count4 | layout_order / n3 / line / 1 / close | 144 | 8.1094 | 9.1197 |
| E_count4 | layout_order / n3 / line / 1 / moderate | 144 | 8.3435 | 9.4846 |
| E_count4 | layout_order / n3 / line / 2 / close | 144 | 9.4576 | 10.5677 |
| E_count4 | layout_order / n3 / line / 2 / moderate | 144 | 9.1726 | 10.2032 |
| E_count4 | layout_order / n3 / line / 3 / close | 144 | 8.3595 | 9.2417 |
| E_count4 | layout_order / n3 / line / 3 / moderate | 144 | 7.8361 | 8.7551 |
| E_count4 | layout_order / n3 / line / 4 / close | 144 | 8.4452 | 9.2726 |
| E_count4 | layout_order / n3 / line / 4 / moderate | 144 | 9.4209 | 10.1462 |
| E_count4 | layout_order / n3 / line / 5 / close | 144 | 8.7443 | 9.4725 |
| E_count4 | layout_order / n3 / line / 5 / moderate | 144 | 8.7943 | 9.3796 |
| E_count5 | layout_order / n3 / bent / 0 / close | 144 | 5.9112 | 6.6534 |
| E_count5 | layout_order / n3 / bent / 0 / moderate | 144 | 5.6625 | 6.4238 |
| E_count5 | layout_order / n3 / bent / 1 / close | 144 | 6.0331 | 6.6164 |
| E_count5 | layout_order / n3 / bent / 1 / moderate | 144 | 5.6335 | 6.2718 |
| E_count5 | layout_order / n3 / bent / 2 / close | 144 | 6.3249 | 7.0974 |
| E_count5 | layout_order / n3 / bent / 2 / moderate | 144 | 5.7107 | 6.5027 |
| E_count5 | layout_order / n3 / bent / 3 / close | 144 | 6.0186 | 6.9474 |
| E_count5 | layout_order / n3 / bent / 3 / moderate | 144 | 5.5534 | 6.3491 |
| E_count5 | layout_order / n3 / bent / 4 / close | 144 | 6.1453 | 6.8343 |
| E_count5 | layout_order / n3 / bent / 4 / moderate | 144 | 5.8686 | 6.5100 |
| E_count5 | layout_order / n3 / bent / 5 / close | 144 | 5.8580 | 6.6387 |
| E_count5 | layout_order / n3 / bent / 5 / moderate | 144 | 5.9448 | 6.6621 |
| E_count5 | layout_order / n3 / line / 0 / close | 144 | 5.6594 | 6.4467 |
| E_count5 | layout_order / n3 / line / 0 / moderate | 144 | 6.7555 | 7.4233 |
| E_count5 | layout_order / n3 / line / 1 / close | 144 | 6.6966 | 7.3722 |
| E_count5 | layout_order / n3 / line / 1 / moderate | 144 | 7.0272 | 7.7759 |
| E_count5 | layout_order / n3 / line / 2 / close | 144 | 8.2051 | 9.0015 |
| E_count5 | layout_order / n3 / line / 2 / moderate | 144 | 7.8396 | 8.5231 |
| E_count5 | layout_order / n3 / line / 3 / close | 144 | 7.0686 | 7.8106 |
| E_count5 | layout_order / n3 / line / 3 / moderate | 144 | 6.6106 | 7.2377 |
| E_count5 | layout_order / n3 / line / 4 / close | 144 | 6.4206 | 7.0911 |
| E_count5 | layout_order / n3 / line / 4 / moderate | 144 | 7.5243 | 8.1129 |
| E_count5 | layout_order / n3 / line / 5 / close | 144 | 6.9442 | 7.5528 |
| E_count5 | layout_order / n3 / line / 5 / moderate | 144 | 7.0449 | 7.6808 |
| E | layout_order / n3 / bent / 0 / close | 144 | 8.5826 | 9.4835 |
| E | layout_order / n3 / bent / 0 / moderate | 144 | 8.4638 | 9.2127 |
| E | layout_order / n3 / bent / 1 / close | 144 | 9.8247 | 10.3689 |
| E | layout_order / n3 / bent / 1 / moderate | 144 | 9.6734 | 10.4134 |
| E | layout_order / n3 / bent / 2 / close | 144 | 9.1945 | 10.1001 |
| E | layout_order / n3 / bent / 2 / moderate | 144 | 9.0236 | 9.8949 |
| E | layout_order / n3 / bent / 3 / close | 144 | 8.5227 | 9.8958 |
| E | layout_order / n3 / bent / 3 / moderate | 144 | 8.0970 | 9.3594 |
| E | layout_order / n3 / bent / 4 / close | 144 | 8.9098 | 9.8922 |
| E | layout_order / n3 / bent / 4 / moderate | 144 | 8.6296 | 9.4886 |
| E | layout_order / n3 / bent / 5 / close | 144 | 8.0852 | 8.9334 |
| E | layout_order / n3 / bent / 5 / moderate | 144 | 8.8287 | 9.9020 |
| E | layout_order / n3 / line / 0 / close | 144 | 9.9141 | 10.8402 |
| E | layout_order / n3 / line / 0 / moderate | 144 | 10.2763 | 11.2262 |
| E | layout_order / n3 / line / 1 / close | 144 | 11.0188 | 11.6174 |
| E | layout_order / n3 / line / 1 / moderate | 144 | 10.4683 | 11.2552 |
| E | layout_order / n3 / line / 2 / close | 144 | 10.7341 | 11.9034 |
| E | layout_order / n3 / line / 2 / moderate | 144 | 10.0484 | 11.1146 |
| E | layout_order / n3 / line / 3 / close | 144 | 10.0784 | 10.8719 |
| E | layout_order / n3 / line / 3 / moderate | 144 | 9.7040 | 10.3875 |
| E | layout_order / n3 / line / 4 / close | 144 | 10.5801 | 11.3921 |
| E | layout_order / n3 / line / 4 / moderate | 144 | 9.7657 | 10.5414 |
| E | layout_order / n3 / line / 5 / close | 144 | 10.4819 | 11.1786 |
| E | layout_order / n3 / line / 5 / moderate | 144 | 10.2509 | 10.8915 |

### 실행 기록

시간은 cache 추출을 제외한 평가 루프 및 전체 실행 기록이며, 반복 latency benchmark가 아니다.

| 조건 | 선택 epoch | 평가 루프(초) | 전체(초) | peak allocated(GiB) | GPU |
|---|---:|---:|---:|---:|---|
| A | 12 | 24.44 | 36.10 | 1.800 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| C | 9 | 22.10 | 36.75 | 1.800 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| E_count2 | 9 | 27.56 | 45.22 | 1.933 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| E_count3 | 9 | 25.24 | 40.91 | 1.933 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| E_count4 | 9 | 25.21 | 44.62 | 1.933 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| E_count5 | 9 | 22.02 | 38.14 | 1.933 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| E | 9 | 29.60 | 47.91 | 1.933 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |

결과 출처:

- A: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/A_unseen_layout/results.json`; checkpoint SHA256 `07bba3215a4571a8f46ceb4de85fe61fe320a35c22a68c281d13bdead9b8c222`
- C: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/C_unseen_layout/results.json`; checkpoint SHA256 `ca777395e8bb4e943de8a7bf766bd93e4e8fd5296708913ad3e1c50e74de7397`
- E_count2: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count2_unseen_layout/results.json`; checkpoint SHA256 `d18b258251e16aea74ccbe3838c72308a27e9c1d0403e5b569916ad40eb30796`
- E_count3: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count3_unseen_layout/results.json`; checkpoint SHA256 `c8c3be8551fbd13194d10fc1adbf5e1a72616e2377c374f8c59bf31d5017f7f2`
- E_count4: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count4_unseen_layout/results.json`; checkpoint SHA256 `36587ee3661da6c4b145dedac531c7261b68b441806c32d9d3d7f2f2b0dfd924`
- E_count5: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count5_unseen_layout/results.json`; checkpoint SHA256 `456fec7753da159da93a52b6144600ef0b20c875dc8ac0cac8b4456810ca5007`
- E: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_unseen_layout/results.json`; checkpoint SHA256 `67eaf6f16bc09ce752523eb6e4b87c3d12d12d3b33a1512f08a1caaae26d7300`

## unseen: test.json

- 평가 표본: 8,490개
- Manifest SHA256: `ea3d5ac2feeeb0b583e7e486ccacd8599e8a896a61940af90b9f39bc8b686072`

| 조건 | 전체 aIoU | AUC | SIM | MAE | 대상 crop aIoU | 방해 물체 활성점 비율 | 대상 affordance recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 2.2786 | 63.8429 | 17.0743 | 0.07756 | 3.4177 | 1.437% | 5.749% |
| C | 7.1459 | 85.5680 | 34.1503 | 0.04021 | 8.0902 | 0.144% | 15.261% |
| E_count2 | 6.7128 | 81.4975 | 30.0079 | 0.04303 | 7.8458 | 0.210% | 13.683% |
| E_count3 | 7.4845 | 85.3607 | 33.9464 | 0.03965 | 8.4450 | 0.143% | 16.323% |
| E_count4 | 7.6309 | 85.9417 | 34.9279 | 0.03775 | 8.4411 | 0.122% | 16.436% |
| E_count5 | 7.0019 | 85.9059 | 34.6322 | 0.03627 | 7.6542 | 0.079% | 14.209% |
| E | 7.8399 | 86.0290 | 34.8172 | 0.03978 | 8.8228 | 0.149% | 16.758% |

### 물체 수별 aIoU

| 조건 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|
| A | 4.8017 | 2.5810 | 1.9402 | 1.1209 | 0.9493 |
| C | 10.6144 | 8.8098 | 7.2815 | 5.3063 | 3.7174 |
| E_count2 | 12.0825 | 8.1556 | 6.3600 | 4.0384 | 2.9276 |
| E_count3 | 9.1690 | 9.1635 | 8.3279 | 6.2488 | 4.5134 |
| E_count4 | 7.6264 | 8.4894 | 8.6323 | 7.3600 | 6.0465 |
| E_count5 | 5.9898 | 6.9063 | 7.8710 | 7.6250 | 6.6176 |
| E | 11.2047 | 9.5361 | 8.1306 | 6.0487 | 4.2792 |

### 배치별 aIoU

| 조건 | line |
|---|---:|
| A | 2.2786 |
| C | 7.1459 |
| E_count2 | 6.7128 |
| E_count3 | 7.4845 |
| E_count4 | 7.6309 |
| E_count5 | 7.0019 |
| E | 7.8399 |

### 순서별 aIoU

| 조건 | base |
|---|---:|
| A | 2.2786 |
| C | 7.1459 |
| E_count2 | 6.7128 |
| E_count3 | 7.4845 |
| E_count4 | 7.6309 |
| E_count5 | 7.0019 |
| E | 7.8399 |

### 대상 위치별 aIoU

| 조건 | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| A | 2.3529 | 3.4835 | 2.1099 | 1.1624 | 0.3283 | 0.3953 |
| C | 8.1254 | 7.9250 | 6.9442 | 6.5132 | 3.7906 | 2.4962 |
| E_count2 | 7.8715 | 7.6631 | 6.0061 | 5.6198 | 3.8573 | 2.3866 |
| E_count3 | 8.2252 | 7.7418 | 7.7481 | 7.5011 | 4.8495 | 2.9589 |
| E_count4 | 7.5941 | 7.8281 | 8.0560 | 8.3316 | 6.1134 | 4.5968 |
| E_count5 | 6.7984 | 6.9195 | 7.4282 | 7.7604 | 6.8464 | 4.6811 |
| E | 8.8762 | 8.5851 | 7.7673 | 7.0307 | 4.5355 | 2.8158 |

### heldout 여부별 aIoU

| 조건 | False | True |
|---|---:|---:|
| A | 2.4132 | 1.8316 |
| C | 7.9719 | 4.4031 |
| E_count2 | 7.2980 | 4.7696 |
| E_count3 | 8.4792 | 4.1816 |
| E_count4 | 8.7777 | 3.8228 |
| E_count5 | 8.1520 | 3.1829 |
| E | 8.7146 | 4.9350 |

### 세부 조건 aIoU

조건 이름은 suite | 물체 수 | 배치 | 순서 | 간격 순서다. 단일 평균은 조건 구성의 영향을 받으므로 세부 표를 함께 해석한다.

| 조건 | 세부 조건 | n | aIoU | 대상 crop aIoU |
|---|---|---:|---:|---:|
| A | object_count / n2 / line / base / close | 566 | 5.0831 | 6.4756 |
| A | object_count / n2 / line / base / moderate | 566 | 4.3833 | 5.6521 |
| A | object_count / n2 / line / base / touch | 566 | 4.9388 | 6.4348 |
| A | object_count / n3 / line / base / close | 566 | 2.5832 | 3.7323 |
| A | object_count / n3 / line / base / moderate | 566 | 2.6146 | 3.6134 |
| A | object_count / n3 / line / base / touch | 566 | 2.5451 | 3.6677 |
| A | object_count / n4 / line / base / close | 566 | 1.9053 | 2.9998 |
| A | object_count / n4 / line / base / moderate | 566 | 1.8261 | 2.9190 |
| A | object_count / n4 / line / base / touch | 566 | 2.0891 | 3.2595 |
| A | object_count / n5 / line / base / close | 566 | 1.1637 | 2.3261 |
| A | object_count / n5 / line / base / moderate | 566 | 0.9541 | 1.9624 |
| A | object_count / n5 / line / base / touch | 566 | 1.2447 | 2.4839 |
| A | object_count / n6 / line / base / close | 566 | 1.0039 | 1.9575 |
| A | object_count / n6 / line / base / moderate | 566 | 0.9479 | 1.8964 |
| A | object_count / n6 / line / base / touch | 566 | 0.8961 | 1.8849 |
| C | object_count / n2 / line / base / close | 566 | 10.6204 | 11.0532 |
| C | object_count / n2 / line / base / moderate | 566 | 10.6954 | 11.0130 |
| C | object_count / n2 / line / base / touch | 566 | 10.5275 | 10.9611 |
| C | object_count / n3 / line / base / close | 566 | 8.9888 | 9.7830 |
| C | object_count / n3 / line / base / moderate | 566 | 8.5827 | 9.4023 |
| C | object_count / n3 / line / base / touch | 566 | 8.8578 | 9.7744 |
| C | object_count / n4 / line / base / close | 566 | 7.4453 | 8.4975 |
| C | object_count / n4 / line / base / moderate | 566 | 6.8611 | 7.9082 |
| C | object_count / n4 / line / base / touch | 566 | 7.5383 | 8.5765 |
| C | object_count / n5 / line / base / close | 566 | 5.5920 | 6.7700 |
| C | object_count / n5 / line / base / moderate | 566 | 4.7661 | 5.8828 |
| C | object_count / n5 / line / base / touch | 566 | 5.5607 | 6.8676 |
| C | object_count / n6 / line / base / close | 566 | 4.0354 | 5.3765 |
| C | object_count / n6 / line / base / moderate | 566 | 3.0341 | 4.0706 |
| C | object_count / n6 / line / base / touch | 566 | 4.0827 | 5.4165 |
| E_count2 | object_count / n2 / line / base / close | 566 | 12.1543 | 12.5200 |
| E_count2 | object_count / n2 / line / base / moderate | 566 | 12.0264 | 12.3452 |
| E_count2 | object_count / n2 / line / base / touch | 566 | 12.0667 | 12.4414 |
| E_count2 | object_count / n3 / line / base / close | 566 | 8.4306 | 9.6526 |
| E_count2 | object_count / n3 / line / base / moderate | 566 | 7.5607 | 8.5720 |
| E_count2 | object_count / n3 / line / base / touch | 566 | 8.4755 | 9.7514 |
| E_count2 | object_count / n4 / line / base / close | 566 | 6.5855 | 7.9672 |
| E_count2 | object_count / n4 / line / base / moderate | 566 | 5.7112 | 6.9084 |
| E_count2 | object_count / n4 / line / base / touch | 566 | 6.7833 | 8.2706 |
| E_count2 | object_count / n5 / line / base / close | 566 | 4.4216 | 5.8620 |
| E_count2 | object_count / n5 / line / base / moderate | 566 | 3.1877 | 4.3100 |
| E_count2 | object_count / n5 / line / base / touch | 566 | 4.5058 | 6.1034 |
| E_count2 | object_count / n6 / line / base / close | 566 | 3.2205 | 4.7944 |
| E_count2 | object_count / n6 / line / base / moderate | 566 | 2.2228 | 3.1835 |
| E_count2 | object_count / n6 / line / base / touch | 566 | 3.3396 | 5.0053 |
| E_count3 | object_count / n2 / line / base / close | 566 | 9.2292 | 9.6715 |
| E_count3 | object_count / n2 / line / base / moderate | 566 | 9.2847 | 9.7101 |
| E_count3 | object_count / n2 / line / base / touch | 566 | 8.9932 | 9.4698 |
| E_count3 | object_count / n3 / line / base / close | 566 | 9.2752 | 10.0508 |
| E_count3 | object_count / n3 / line / base / moderate | 566 | 9.1937 | 10.0389 |
| E_count3 | object_count / n3 / line / base / touch | 566 | 9.0216 | 9.9682 |
| E_count3 | object_count / n4 / line / base / close | 566 | 8.5453 | 9.5838 |
| E_count3 | object_count / n4 / line / base / moderate | 566 | 7.7160 | 8.7872 |
| E_count3 | object_count / n4 / line / base / touch | 566 | 8.7224 | 9.8003 |
| E_count3 | object_count / n5 / line / base / close | 566 | 6.6178 | 7.8135 |
| E_count3 | object_count / n5 / line / base / moderate | 566 | 5.3608 | 6.4121 |
| E_count3 | object_count / n5 / line / base / touch | 566 | 6.7678 | 8.0629 |
| E_count3 | object_count / n6 / line / base / close | 566 | 4.9161 | 6.2845 |
| E_count3 | object_count / n6 / line / base / moderate | 566 | 3.6113 | 4.6435 |
| E_count3 | object_count / n6 / line / base / touch | 566 | 5.0128 | 6.3783 |
| E_count4 | object_count / n2 / line / base / close | 566 | 7.7144 | 8.1269 |
| E_count4 | object_count / n2 / line / base / moderate | 566 | 7.7519 | 8.0780 |
| E_count4 | object_count / n2 / line / base / touch | 566 | 7.4130 | 7.8062 |
| E_count4 | object_count / n3 / line / base / close | 566 | 8.3897 | 9.0286 |
| E_count4 | object_count / n3 / line / base / moderate | 566 | 8.7872 | 9.5052 |
| E_count4 | object_count / n3 / line / base / touch | 566 | 8.2912 | 9.0307 |
| E_count4 | object_count / n4 / line / base / close | 566 | 8.7784 | 9.7017 |
| E_count4 | object_count / n4 / line / base / moderate | 566 | 8.4647 | 9.3867 |
| E_count4 | object_count / n4 / line / base / touch | 566 | 8.6539 | 9.5330 |
| E_count4 | object_count / n5 / line / base / close | 566 | 7.5323 | 8.5027 |
| E_count4 | object_count / n5 / line / base / moderate | 566 | 6.8075 | 7.6778 |
| E_count4 | object_count / n5 / line / base / touch | 566 | 7.7401 | 8.7532 |
| E_count4 | object_count / n6 / line / base / close | 566 | 6.3505 | 7.4631 |
| E_count4 | object_count / n6 / line / base / moderate | 566 | 5.2850 | 6.3671 |
| E_count4 | object_count / n6 / line / base / touch | 566 | 6.5041 | 7.6560 |
| E_count5 | object_count / n2 / line / base / close | 566 | 6.0936 | 6.3619 |
| E_count5 | object_count / n2 / line / base / moderate | 566 | 6.0499 | 6.2806 |
| E_count5 | object_count / n2 / line / base / touch | 566 | 5.8259 | 6.0950 |
| E_count5 | object_count / n3 / line / base / close | 566 | 6.7858 | 7.2888 |
| E_count5 | object_count / n3 / line / base / moderate | 566 | 7.1870 | 7.6935 |
| E_count5 | object_count / n3 / line / base / touch | 566 | 6.7462 | 7.3108 |
| E_count5 | object_count / n4 / line / base / close | 566 | 7.9205 | 8.7850 |
| E_count5 | object_count / n4 / line / base / moderate | 566 | 7.8056 | 8.5152 |
| E_count5 | object_count / n4 / line / base / touch | 566 | 7.8869 | 8.6340 |
| E_count5 | object_count / n5 / line / base / close | 566 | 7.6171 | 8.3438 |
| E_count5 | object_count / n5 / line / base / moderate | 566 | 7.4209 | 8.1261 |
| E_count5 | object_count / n5 / line / base / touch | 566 | 7.8369 | 8.6438 |
| E_count5 | object_count / n6 / line / base / close | 566 | 6.7549 | 7.7194 |
| E_count5 | object_count / n6 / line / base / moderate | 566 | 6.2606 | 7.2046 |
| E_count5 | object_count / n6 / line / base / touch | 566 | 6.8371 | 7.8110 |
| E | object_count / n2 / line / base / close | 566 | 11.2255 | 11.6235 |
| E | object_count / n2 / line / base / moderate | 566 | 11.2787 | 11.6006 |
| E | object_count / n2 / line / base / touch | 566 | 11.1098 | 11.5370 |
| E | object_count / n3 / line / base / close | 566 | 9.7135 | 10.5159 |
| E | object_count / n3 / line / base / moderate | 566 | 9.2933 | 10.1006 |
| E | object_count / n3 / line / base / touch | 566 | 9.6014 | 10.5539 |
| E | object_count / n4 / line / base / close | 566 | 8.3409 | 9.4015 |
| E | object_count / n4 / line / base / moderate | 566 | 7.5897 | 8.7562 |
| E | object_count / n4 / line / base / touch | 566 | 8.4612 | 9.5490 |
| E | object_count / n5 / line / base / close | 566 | 6.4354 | 7.6278 |
| E | object_count / n5 / line / base / moderate | 566 | 5.2760 | 6.3993 |
| E | object_count / n5 / line / base / touch | 566 | 6.4349 | 7.8015 |
| E | object_count / n6 / line / base / close | 566 | 4.6881 | 6.1856 |
| E | object_count / n6 / line / base / moderate | 566 | 3.3899 | 4.4409 |
| E | object_count / n6 / line / base / touch | 566 | 4.7596 | 6.2482 |

### 실행 기록

시간은 cache 추출을 제외한 평가 루프 및 전체 실행 기록이며, 반복 latency benchmark가 아니다.

| 조건 | 선택 epoch | 평가 루프(초) | 전체(초) | peak allocated(GiB) | GPU |
|---|---:|---:|---:|---:|---|
| A | 12 | 80.81 | 99.33 | 2.311 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| C | 9 | 76.88 | 99.33 | 2.311 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| E_count2 | 9 | 90.01 | 105.80 | 2.577 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| E_count3 | 9 | 89.51 | 104.96 | 2.577 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| E_count4 | 9 | 61.68 | 77.85 | 2.577 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| E_count5 | 9 | 52.80 | 68.77 | 2.577 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| E | 9 | 77.75 | 99.34 | 2.577 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |

결과 출처:

- A: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/A_unseen_count/results.json`; checkpoint SHA256 `07bba3215a4571a8f46ceb4de85fe61fe320a35c22a68c281d13bdead9b8c222`
- C: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/C_unseen_count/results.json`; checkpoint SHA256 `ca777395e8bb4e943de8a7bf766bd93e4e8fd5296708913ad3e1c50e74de7397`
- E_count2: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count2_unseen_count/results.json`; checkpoint SHA256 `d18b258251e16aea74ccbe3838c72308a27e9c1d0403e5b569916ad40eb30796`
- E_count3: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count3_unseen_count/results.json`; checkpoint SHA256 `c8c3be8551fbd13194d10fc1adbf5e1a72616e2377c374f8c59bf31d5017f7f2`
- E_count4: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count4_unseen_count/results.json`; checkpoint SHA256 `36587ee3661da6c4b145dedac531c7261b68b441806c32d9d3d7f2f2b0dfd924`
- E_count5: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_count5_unseen_count/results.json`; checkpoint SHA256 `456fec7753da159da93a52b6144600ef0b20c875dc8ac0cac8b4456810ca5007`
- E: `/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval/E_unseen_count/results.json`; checkpoint SHA256 `67eaf6f16bc09ce752523eb6e4b87c3d12d12d3b33a1512f08a1caaae26d7300`

## 지표 해석

- aIoU/AUC/SIM은 %이고 MAE는 0~1이다. 각 조건의 표본 평균을 사용한다.
- 대상 crop은 전체 장면 예측 후 GT 경계 안의 점만 채점한 진단이다. GT로 물체를 분리해서 추론한 방법이 아니다.
- 방해 물체 활성점 비율은 방해 물체의 모든 점 중 예측 확률≥0.5인 점의 비율이다.
- 대상 affordance recall은 대상 물체의 GT≥0.5인 기능 부위 중 예측≥0.5인 점의 비율이다. 물체 전체 recall이 아니다.
- 물체 수나 배치를 바꾸면 장면 정규화에 따른 물체 크기도 달라진다. 크기 변화와 분리된 순수 count 효과로 단정하지 않는다.
- 단일 seed 결과이며, 미세한 차이를 통계적 유의성으로 해석하지 않는다.
