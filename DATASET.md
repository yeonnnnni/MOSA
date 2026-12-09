# 데이터셋과 합성 장면 생성

MOSA는 LASO의 단일 물체 point cloud를 조합해 언어 기반 다중 물체 affordance grounding을 평가한다. 원본 train/validation/test split과 Seen/Unseen 학습 설정을 유지한다.

## LASO 원본

- [LASO 공식 프로젝트](https://github.com/yl3800/LASO)
- [원본 데이터 다운로드](https://drive.google.com/file/d/1P4CwQeSALtUOgzhg1ILCiKovE-tcXlSu/view)

저장소 루트에서 다음 명령으로 다운로드와 파일 검사를 수행한다.

```bash
export AFFORDANCE_DATA_ROOT="$PWD/data"
export AFFORDANCE_WORK_ROOT="$PWD/work"
python scripts/prepare_laso.py --data-dir "$AFFORDANCE_DATA_ROOT"
```

원본은 `LASO_dataset` 아래의 `objects_{train,val,test}.pkl`, `anno_{train,val,test}.pkl`, `Affordance-Question.csv`로 구성된다.

## 합성 장면

```bash
export PYTHONPATH="$PWD/espresso:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m experiments.scene_dataset_v3 \
  --source "$AFFORDANCE_DATA_ROOT/LASO_dataset" \
  --out "$AFFORDANCE_WORK_ROOT/datasets/scene_v3" --seed 42
```

| 항목 | 설정 |
|---|---|
| 물체 수 | 2개 또는 3개 |
| 점 수 | 물체당 2,048개, 장면당 4,096개 또는 6,144개 |
| 배치 | 일렬 평행이동, 추가 회전·크기 증강 없음 |
| 간격 | Touching / Close / Separated |
| 장면 정규화 | 전체 bounding box의 최장변을 1.8로 맞추는 단일 isotropic scale |
| 질문 | LASO 원문. 학습 Question1–Question14, validation/test Question0 |
| GT | 질문 대상의 원본 soft label을 유지하고 다른 물체의 점은 0 |
| 메인 Test | 원본 Test annotation 2,416개 × 물체 수 2조건 × 간격 3조건 = 14,496개 |

정확한 간격 정의와 범주 제외 규칙은 [`experiments/scene_dataset_v3.py`](experiments/scene_dataset_v3.py)에 있다. 물체 ID와 대상 mask는 합성·평가에 사용하며 모델 입력으로 제공하지 않는다. 합성 point cloud 전체를 중복 배포하는 대신 원본 LASO와 생성 코드로 장면을 재구성한다.

학습·평가 명령은 [재현 안내](REPRODUCIBILITY.md), 학습된 메인 모델은 [Hugging Face](https://huggingface.co/yeonnni/MOSA)에서 제공한다.
