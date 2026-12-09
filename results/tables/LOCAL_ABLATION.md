# local ablation: 메인과 부록 구분

## 메인 슬라이드 추천 표

모두 합성 다중 물체 추가 학습이며 같은 전체 Test 14,496개에서 평가했다. C/center-only/random/full의 비교로 추가 파라미터, 임의 이웃, 가까운 이웃의 영향을 구분한다.

| 조건 | 설정 | aIoU ↑ | AUC ↑ | SIM ↑ | MAE ↓ |
| --- | --- | --- | --- | --- | --- |
| C | seen | 15.5916 | 90.8050 | 53.8723 | 0.0492 |
| E_scene_center_only | seen | 15.7481 | 90.8290 | 53.9767 | 0.0490 |
| E_scene_random | seen | 15.7852 | 90.8984 | 54.0611 | 0.0489 |
| E | seen | 16.2208 | 90.9860 | 54.3261 | 0.0485 |
| C | unseen | 12.9315 | 88.6655 | 49.8222 | 0.0520 |
| E_scene_center_only | unseen | 13.1068 | 88.7457 | 50.0247 | 0.0518 |
| E_scene_random | unseen | 13.0315 | 88.5837 | 49.6378 | 0.0522 |
| E | unseen | 13.5285 | 88.7968 | 50.1204 | 0.0515 |

- center-only: 이웃 없이 같은 폭의 residual adapter를 둔 대조군이다.
- random: self를 제외한 무작위 24개 점을 고정 선택하고, 실제 거리로 정렬한 앞8개와 전체24개를 쓴다. nearest kNN 조건과 비교한다.
- full(E): 중심 feature + 이웃 feature 차이 요약 + 거리 요약이다. 8/24는 각 점이 보는 이웃 수다. 8/24개의 물체나 part로 분리하는 방식이 아니다.
- local의 정보 제거 ablation은 descriptor를 같은 166차원으로 두고 제거 block을 0으로 채워 총 파라미터 수를 유지했다. 다만 활성 입력/일부 weight의 gradient는 달라진다.
- PartField도 이미 공간 문맥을 사용한다. “기존에는 주변 정보를 전혀 안 봤다”라고 설명하면 안 된다. 추가 local aggregation의 관측 효과를 검증한 것이다.

## 부록용 세부 ablation

| 조건 | 설정 | aIoU ↑ | AUC ↑ | SIM ↑ | MAE ↓ |
| --- | --- | --- | --- | --- | --- |
| E_scene_k8 | seen | 16.0567 | 90.8933 | 54.1859 | 0.0487 |
| E_scene_k24 | seen | 16.1109 | 90.9809 | 54.2777 | 0.0485 |
| E_scene_feature_only | seen | 16.2162 | 90.9911 | 54.3263 | 0.0485 |
| E_scene_distance_only | seen | 15.7383 | 90.8260 | 53.9738 | 0.0490 |
| E_scene_mean_only | seen | 16.0000 | 90.8999 | 54.1411 | 0.0486 |
| E_scene_max_only | seen | 16.1251 | 90.9769 | 54.2969 | 0.0485 |
| E_scene_no_center | seen | 16.1369 | 91.0024 | 54.3951 | 0.0485 |
| E_scene_distance_mean | seen | 16.2173 | 90.9877 | 54.3255 | 0.0485 |
| E_scene_distance_rms | seen | 16.2141 | 90.9884 | 54.3252 | 0.0485 |
| E_scene_distance_max | seen | 16.2139 | 90.9852 | 54.3211 | 0.0485 |
| E_scene_absolute_neighbor | seen | 16.1739 | 90.9678 | 54.2863 | 0.0487 |
| E_scene_k8 | unseen | 13.3767 | 88.7413 | 50.1317 | 0.0516 |
| E_scene_k24 | unseen | 13.4021 | 88.7972 | 50.0747 | 0.0515 |
| E_scene_feature_only | unseen | 13.5288 | 88.7933 | 50.1225 | 0.0515 |
| E_scene_distance_only | unseen | 13.1038 | 88.7518 | 50.0287 | 0.0518 |
| E_scene_mean_only | unseen | 13.3531 | 88.7650 | 50.0907 | 0.0515 |
| E_scene_max_only | unseen | 13.4164 | 88.7898 | 50.1353 | 0.0515 |
| E_scene_no_center | unseen | 13.3298 | 88.7388 | 50.0480 | 0.0516 |
| E_scene_distance_mean | unseen | 13.5266 | 88.7934 | 50.1180 | 0.0515 |
| E_scene_distance_rms | unseen | 13.5288 | 88.7936 | 50.1227 | 0.0515 |
| E_scene_distance_max | unseen | 13.5323 | 88.7932 | 50.1215 | 0.0515 |
| E_scene_absolute_neighbor | unseen | 13.4692 | 88.7873 | 50.1990 | 0.0515 |

## 주장 가능한 범위

- E는 center-only/random보다 높은 평균 aIoU를 보였다. 가까운 이웃 feature 보강의 관측상 이점을 뒷받침한다.
- 8+24는 k8 또는 k24만 쓴 경우보다 약간 높다. 두 크기가 반드시 필요하다고 단정할 크기의 차이는 아니다.
- 거리 통계를 제거한 feature-only와 E는 사실상 같은 평균 성능이다. 따라서 거리 통계가 개선의 핵심이거나 꼭 필요하다는 주장은 하지 않는다. feature-only도 이웃 선택에는 공간 거리 kNN을 사용한다.
- distance-only는 중심 feature가 남아 있다. “feature를 아예 사용하지 않았다”라고 쓰면 안 된다.
- 평균 상승은 개별 표본 전체의 개선이나 통계적 유의성을 뜻하지 않는다.

수치: [local_ablation_main.csv](local_ablation_main.csv), [local_ablation_appendix.csv](local_ablation_appendix.csv). 각 조건 설명은 CSV의 description 열에 있다.
