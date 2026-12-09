# local 입력 feature의 추가 ablation

2026-12-08. 기존 실행과 독립된 새 모듈 `local_feature_ablation_v3.py`를 사용함. 이미 실행 중인 trainer, local 모듈, feature·이웃 cache는 변경하지 않음. 아래 각 조건을 Seen/Unseen에서 **seed42 한 번씩**, 총 10개 실행으로 비교할 예정이며 seed 반복은 추가하지 않음.

기준은 `full` local의 중심 point feature, 8/24개 이웃 feature 차이의 mean/max, 이웃 거리의 mean/RMS/max임. 모든 추가 조건은 동일한 166차원 descriptor, 54,508 parameters, 같은 초기 단일 물체 checkpoint, 고정 PartField, 같은 합성 Train/Val과 학습 예산을 사용함. 가까운 이웃 캐시도 재사용함.

| 조건 | 기준 full에서 바꾸는 내용 | 검증할 가설 |
|---|---|---|
| `no_center` | 중심 feature를 직접 넣는 첫 32차원만 0으로 만듦 | 이웃 차이와 거리 외에 중심 feature의 별도 연결이 필요한가? |
| `distance_mean` | 거리 요약에서 mean만 남기고 RMS/max를 0으로 만듦 | 평균 거리 하나만으로 충분한가? |
| `distance_rms` | 거리 요약에서 RMS만 남기고 mean/max를 0으로 만듦 | 평균 제곱 거리의 제곱근 하나만으로 충분한가? |
| `distance_max` | 거리 요약에서 max만 남기고 mean/RMS를 0으로 만듦 | 이웃 영역의 최장 거리 하나만으로 충분한가? |
| `absolute_neighbor` | 이웃과 중심 feature의 차이 대신 이웃 feature 자체의 mean/max를 사용함 | 상대적인 feature 차이를 쓰는 것이 절대 feature 요약보다 유용한가? |

`no_center`는 모델 전체에서 중심 점 정보를 없애는 실험이 아님. 이웃과의 feature 차이를 계산할 때 중심 feature를 빼는 연산과, 원래 feature에 residual을 더하는 연결은 유지함. 중심 feature의 **추가 직접 연결**만 제거하는 실험임.

세 가지 거리 통계 실험은 feature 차이 mean/max를 그대로 유지함. `absolute_neighbor`도 중심 feature와 거리 요약은 유지함. 제거한 descriptor는 0으로 채우며, 이후 LayerNorm은 166차원 전체를 정규화함. 총 parameter 수가 같더라도 0인 입력과 LayerNorm 때문에 유효 표현력까지 동일하다고 주장할 수는 없음.

원래 24개 이웃은 가까운 순서이고 8개는 그 앞부분임. `distance_max`는 k8에서는 여덟 번째, k24에서는 스물네 번째 이웃의 거리임. `absolute_neighbor`는 기존의 `neighbor - center` tensor에 center를 다시 더해 neighbor를 복원하므로, float32의 미세한 반올림 차이가 생길 수 있음.

검증 명령:

```bash
cd /home/user/Desktop/JY_workspace/affordance
source scripts/env.sh
/home/user/anaconda3/envs/LASO/bin/python -m experiments.test_local_feature_ablation_v3
```

검증은 중심 block 제거, 거리 통계별 마스크와 다른 feature 유지, 절대 이웃 요약의 정확성, 동일 parameter/state_dict 구조, zero-init, 두 step 후 gradient, 저장·복원 출력 일치, 다른 projection 폭과 단일 점 입력을 포함함. 실제 성능은 아직 측정 전이며, 이 문서는 실행할 조건과 해석 범위를 기록한 것임.
