# MOSA checkpoint 안내

논문의 메인 A/B/C/D/E 비교에서 validation으로 선택한 Seen/Unseen checkpoint 10개만 공개한다. 추가 ablation·보조 실험 52개의 가중치는 공개 범위에서 제외했다. 관련 실험 코드는 제공하므로 학습으로 재생성할 수 있다. 원본 파일을 변환하지 않고 그대로 배포하며 SHA256을 보존한다.

업로드 대상은 `https://huggingface.co/yeonnni/MOSA`다. 현재 업로드 진행 단계이며, 아래 목록만으로 다운로드 가능하다는 뜻은 아니다. 실제 공개가 완료된 파일만 `provenance/checkpoints.json`의 `published=true`와 `public_url`로 표시한다.

## 다운로드

```bash
python tools/download_checkpoints.py --group main --out weights --plan
# 필요한 파일의 공개 완료 후 --plan을 빼면 실제 다운로드와 SHA256 검사를 수행한다.
python tools/download_checkpoints.py --group main --out weights
export AFFORDANCE_CHECKPOINT_DIR="$PWD/weights"
export AFFORDANCE_CHECKPOINT_MANIFEST="$PWD/provenance/checkpoints.json"
```

`--group main` 또는 `--group all`은 공개한 메인 10개만 선택한다. `--name E_scene_full_seen_s42 --name E_scene_full_unseen_s42`처럼 필요한 모델만 지정하면 대응 source A도 자동으로 포함한다.

## 원본 baseline 의존성

메인 Ours는 `E_scene_full_seen_s42.pt`와 `E_scene_full_unseen_s42.pt`다. B~E와 local/count/layout 대조군은 PartField를 생략한 compact 형식이므로 `A_seen.pt` 또는 `A_unseen.pt`가 함께 필요하다. Affogato 초기화 보조 실험과 ablation 가중치는 이번 공개본에 포함하지 않는다. 파일 내부의 source SHA256과 원본을 일치시키며 원본 가중치는 수정하지 않는다.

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
| `E_scene_full_seen_s42.pt` | main | seen | 11 | 1.366 | `A_seen.pt` |
| `E_scene_full_unseen_s42.pt` | main | unseen | 9 | 1.366 | `A_unseen.pt` |
