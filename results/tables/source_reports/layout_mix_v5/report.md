# E 구조의 line/bent 혼합 학습 추가 분석

기존 E는 Ours로 고정함. 아래는 추가 ablation의 실행 상태이며 최종 성능 주장이 아님.

갱신: 2026-12-08T12:42:57.207992+00:00

| 작업 | 상태 | GPU |
|---|---|---|
| neighbors_seen | done | None |
| cache_seen | done | 2 |
| feature_bundle_seen | done | — |
| neighbor_bundle_seen | done | None |
| train_seen | done | 0 |
| eval_count_seen | done | 0 |
| eval_layout_seen | done | 0 |
| cleanup_seen | done | — |
| neighbors_unseen | done | None |
| cache_unseen | done | 1 |
| feature_bundle_unseen | done | — |
| neighbor_bundle_unseen | done | None |
| train_unseen | done | 1 |
| eval_count_unseen | done | 1 |
| eval_layout_unseen | done | 1 |
| cleanup_unseen | done | — |

공통 line-only Val873, 원본 annotation당 매 epoch 한 번, 12epoch, 세 간격 및 같은 source A를 사용함.
기존 count3 line-only checkpoint를 대조군으로 재사용하고 같은 Test count/layout manifest로 평가함.
