# MOSA checkpoint 안내

논문의 메인 비교 및 추가 ablation에서 validation으로 선택한 checkpoint 62개를 기록한다. 모든 epoch의 저장본이나 미채택 object-conditioning 실험은 포함하지 않는다. 원본 파일을 변환하지 않고 그대로 배포하며 SHA256을 보존한다.

업로드 대상은 `https://huggingface.co/yeonnni/MOSA`다. 현재 업로드 준비 단계이며, 아래 목록만으로 다운로드 가능하다는 뜻은 아니다. 실제 공개가 완료된 파일만 `provenance/checkpoints.json`의 `published=true`와 `public_url`로 표시한다.

## 다운로드

```bash
python tools/download_checkpoints.py --group main --out weights --plan
# 필요한 파일의 공개 완료 후 --plan을 빼면 실제 다운로드와 SHA256 검사를 수행한다.
python tools/download_checkpoints.py --group main --out weights
export AFFORDANCE_CHECKPOINT_DIR="$PWD/weights"
export AFFORDANCE_CHECKPOINT_MANIFEST="$PWD/provenance/checkpoints.json"
```

`--group all`은 논문 전체 62개, 나머지 그룹은 `local`, `count`, `matched_single`, `layout`, `affogato50`이다. 그룹 선택 시 compact checkpoint가 필요로 하는 원본 A도 자동으로 포함한다. `--name E_scene_full_seen_s42 --name E_scene_full_unseen_s42`처럼 필요한 모델만 지정할 수도 있다.

## 원본 baseline 의존성

메인 Ours는 `E_scene_full_seen_s42.pt`와 `E_scene_full_unseen_s42.pt`다. B~E와 local/count/layout 대조군은 PartField를 생략한 compact 형식이므로 `A_seen.pt` 또는 `A_unseen.pt`가 함께 필요하다. Affogato 초기화 보조 실험은 `Affogato50_A_seen.pt` 또는 `Affogato50_A_unseen.pt`를 사용한다. 파일 내부의 source SHA256과 원본을 일치시키며 원본 가중치는 수정하지 않는다.

## 데이터

LASO 원본은 `scripts/prepare_laso.py`로 공식 배포본을 준비한다. 합성 장면은 `experiments.scene_dataset_v3`에서 seed42, 원본 split, 물체당 2,048점, 2/3물체, 세 가지 간격 조건으로 재생성한다. 구체적인 명령은 `REPRODUCIBILITY.md`에 있다. 전체 데이터와 feature cache를 checkpoint 저장소에 중복 업로드하지 않는다.

## 모델 목록

| 파일 | 그룹 | 설정 | 선택 epoch | GB | 함께 필요한 source |
|---|---|---|---:|---:|---|
| `A_seen.pt` | main | seen | 19 | 5.342 | `자체 포함` |
| `A_unseen.pt` | main | unseen | 12 | 5.342 | `자체 포함` |
| `B_single_none_seen_s42.pt` | main | seen | 0 | 1.366 | `A_seen.pt` |
| `B_single_none_unseen_s42.pt` | main | unseen | 4 | 1.366 | `A_unseen.pt` |
| `C_scene_none_seen.pt` | main | seen | 11 | 1.366 | `A_seen.pt` |
| `C_scene_none_unseen.pt` | main | unseen | 9 | 1.366 | `A_unseen.pt` |
| `D_single_full_seen_s42.pt` | main | seen | 3 | 1.366 | `A_seen.pt` |
| `D_single_full_unseen_s42.pt` | main | unseen | 4 | 1.366 | `A_unseen.pt` |
| `E_scene_absolute_neighbor_seen_s42.pt` | local | seen | 11 | 1.366 | `A_seen.pt` |
| `E_scene_absolute_neighbor_unseen_s42.pt` | local | unseen | 9 | 1.366 | `A_unseen.pt` |
| `E_scene_center_only_seen_s42.pt` | local | seen | 11 | 1.366 | `A_seen.pt` |
| `E_scene_center_only_unseen_s42.pt` | local | unseen | 9 | 1.366 | `A_unseen.pt` |
| `E_scene_distance_max_seen_s42.pt` | local | seen | 11 | 1.366 | `A_seen.pt` |
| `E_scene_distance_max_unseen_s42.pt` | local | unseen | 9 | 1.366 | `A_unseen.pt` |
| `E_scene_distance_mean_seen_s42.pt` | local | seen | 11 | 1.366 | `A_seen.pt` |
| `E_scene_distance_mean_unseen_s42.pt` | local | unseen | 9 | 1.366 | `A_unseen.pt` |
| `E_scene_distance_only_seen_s42.pt` | local | seen | 11 | 1.366 | `A_seen.pt` |
| `E_scene_distance_only_unseen_s42.pt` | local | unseen | 9 | 1.366 | `A_unseen.pt` |
| `E_scene_distance_rms_seen_s42.pt` | local | seen | 11 | 1.366 | `A_seen.pt` |
| `E_scene_distance_rms_unseen_s42.pt` | local | unseen | 9 | 1.366 | `A_unseen.pt` |
| `E_scene_feature_only_seen_s42.pt` | local | seen | 11 | 1.366 | `A_seen.pt` |
| `E_scene_feature_only_unseen_s42.pt` | local | unseen | 9 | 1.366 | `A_unseen.pt` |
| `E_scene_full_seen_s42.pt` | main | seen | 11 | 1.366 | `A_seen.pt` |
| `E_scene_full_unseen_s42.pt` | main | unseen | 9 | 1.366 | `A_unseen.pt` |
| `E_scene_k24_seen_s42.pt` | local | seen | 11 | 1.366 | `A_seen.pt` |
| `E_scene_k24_unseen_s42.pt` | local | unseen | 9 | 1.366 | `A_unseen.pt` |
| `E_scene_k8_seen_s42.pt` | local | seen | 11 | 1.366 | `A_seen.pt` |
| `E_scene_k8_unseen_s42.pt` | local | unseen | 9 | 1.366 | `A_unseen.pt` |
| `E_scene_max_only_seen_s42.pt` | local | seen | 11 | 1.366 | `A_seen.pt` |
| `E_scene_max_only_unseen_s42.pt` | local | unseen | 9 | 1.366 | `A_unseen.pt` |
| `E_scene_mean_only_seen_s42.pt` | local | seen | 11 | 1.366 | `A_seen.pt` |
| `E_scene_mean_only_unseen_s42.pt` | local | unseen | 9 | 1.366 | `A_unseen.pt` |
| `E_scene_no_center_seen_s42.pt` | local | seen | 11 | 1.366 | `A_seen.pt` |
| `E_scene_no_center_unseen_s42.pt` | local | unseen | 9 | 1.366 | `A_unseen.pt` |
| `E_scene_random_seen_s42.pt` | local | seen | 11 | 1.366 | `A_seen.pt` |
| `E_scene_random_unseen_s42.pt` | local | unseen | 9 | 1.366 | `A_unseen.pt` |
| `E_count2_seen.pt` | count | seen | 8 | 1.366 | `A_seen.pt` |
| `E_count2_unseen.pt` | count | unseen | 9 | 1.366 | `A_unseen.pt` |
| `E_count3_seen.pt` | count | seen | 8 | 1.366 | `A_seen.pt` |
| `E_count3_unseen.pt` | count | unseen | 9 | 1.366 | `A_unseen.pt` |
| `E_count4_seen.pt` | count | seen | 9 | 1.366 | `A_seen.pt` |
| `E_count4_unseen.pt` | count | unseen | 9 | 1.366 | `A_unseen.pt` |
| `E_count5_seen.pt` | count | seen | 8 | 1.366 | `A_seen.pt` |
| `E_count5_unseen.pt` | count | unseen | 9 | 1.366 | `A_unseen.pt` |
| `S_count2_seen.pt` | matched_single | seen | 5 | 1.366 | `A_seen.pt` |
| `S_count2_unseen.pt` | matched_single | unseen | 8 | 1.366 | `A_unseen.pt` |
| `S_count3_seen.pt` | matched_single | seen | 5 | 1.366 | `A_seen.pt` |
| `S_count3_unseen.pt` | matched_single | unseen | 11 | 1.366 | `A_unseen.pt` |
| `S_count4_seen.pt` | matched_single | seen | 5 | 1.366 | `A_seen.pt` |
| `S_count4_unseen.pt` | matched_single | unseen | 9 | 1.366 | `A_unseen.pt` |
| `S_count5_seen.pt` | matched_single | seen | 8 | 1.366 | `A_seen.pt` |
| `S_count5_unseen.pt` | matched_single | unseen | 7 | 1.366 | `A_unseen.pt` |
| `E_layout_mix_seen.pt` | layout | seen | 8 | 1.366 | `A_seen.pt` |
| `E_layout_mix_unseen.pt` | layout | unseen | 9 | 1.366 | `A_unseen.pt` |
| `Affogato50_A_seen.pt` | affogato50 | seen | 29 | 1.794 | `자체 포함` |
| `Affogato50_B_seen.pt` | affogato50 | seen | 0 | 1.366 | `Affogato50_A_seen.pt` |
| `Affogato50_C_seen.pt` | affogato50 | seen | 11 | 1.366 | `Affogato50_A_seen.pt` |
| `Affogato50_E_seen.pt` | affogato50 | seen | 9 | 1.366 | `Affogato50_A_seen.pt` |
| `Affogato50_A_unseen.pt` | affogato50 | unseen | 17 | 1.794 | `자체 포함` |
| `Affogato50_B_unseen.pt` | affogato50 | unseen | 0 | 1.366 | `Affogato50_A_unseen.pt` |
| `Affogato50_C_unseen.pt` | affogato50 | unseen | 10 | 1.366 | `Affogato50_A_unseen.pt` |
| `Affogato50_E_unseen.pt` | affogato50 | unseen | 10 | 1.366 | `Affogato50_A_unseen.pt` |
