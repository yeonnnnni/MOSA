# Reproduction Guide and Result Provenance

## 1. Scope

The main experiments start from a LASO-only Espresso-3D-based implementation. The single-object baseline A jointly trains PartField, the text encoder, and the decoder. Adaptation conditions B–E freeze A's PartField encoder. B→C compares single-object and multi-object adaptation; C→E measures the effect of local refinement under the same scene-training protocol. All adaptation conditions start independently from the same A checkpoint for their setting.

Implementation assumptions are documented where the Espresso paper does not provide sufficient detail. This release is a paper-informed implementation, without a claim of equivalence to the authors' code or exact reproduction of all published metrics. The main method combines multi-object adaptation with local residual refinement.

## 2. Code Provenance and Environment

| Item | Record |
|---|---|
| Unofficial Espresso implementation used as a source base | https://github.com/LHC0312/espresso-3d-reimplementation , checkout commit `b33d608d10e1619984cfc90d7b66fb218f9b56bb` |
| Official PointRefer metric reference | https://github.com/yl3800/LASO , commit `c412ec376310fd9d2de0d3ea06516dea50b9d4e8` |
| PartField source | The source used in the experiments is included in `espresso/partfield/` and identified by file hashes |
| Public MOSA code | https://github.com/yeonnnnni/MOSA · The exact commit of a distributed archive is recorded in `SOURCE_COMMIT.txt` |
| Python / PyTorch / CUDA runtime | 3.13.9 / 2.11.0+cu128 / 12.8 |
| GPU | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| NumPy / SciPy / scikit-learn | 2.3.5 / 1.16.3 / 1.7.2 |
| open-clip-torch / transformers / timm | 2.32.0 / 4.57.6 / 0.9.10 |
| huggingface-hub / safetensors | 0.36.2 / 0.8.0 |
| matplotlib / numba / Pillow | 3.10.6 / 0.62.1 / 12.0.0 |
| einops / yacs / gdown / wandb | 0.8.1 / 0.1.8 / 6.1.0 / 0.29.0 |

Installation examples are in `environment/INSTALL.md`; core dependencies are in `environment/requirements.txt`. The full package snapshot and hardware/runtime records are in `environment/package_versions.json` and `environment/runtime.json`. Installing the entire Anaconda package snapshot is unnecessary. Source repositories are recorded in `provenance/repositories.json`.

The original machine used a Conda environment named `LASO`. GPU commands explicitly expose one device, for example with `CUDA_VISIBLE_DEVICES=0`. A single exposed physical GPU appears as `cuda:0` inside Python.

The original `scripts/env.sh` contained machine-specific Conda and driver paths. On another machine, use the portable version included in this package, or set `PYTHONPATH="$PWD/espresso:$PWD"` and the actual Hugging Face cache location directly. The package defaults to GPU 0. The bundled PartField source uses native PyTorch operations in place of `torch_scatter`; a separate `torch-scatter` installation or the full PartField training framework is not required. Other CUDA/GPU combinations have not been validated.

New outputs are written under `AFFORDANCE_OUTPUT_ROOT`, which defaults to the package's `outputs/` directory. `AFFORDANCE_CHECKPOINT_DIR` specifies downloaded checkpoints and defaults to `weights/`. If a compact checkpoint's recorded source path is unavailable, the resolver searches this directory for the original A checkpoint using the file name in `provenance/checkpoints.json` and verifies the same SHA256. Source-hash verification remains enabled. `AFFORDANCE_SOURCE_ROOT` is an optional override for relocating the original **LASO_dataset data directory** recorded in a manifest; it does not specify a checkpoint directory.

## 3. Data Download and Splits

Original public LASO release:

- Download: https://drive.google.com/file/d/1P4CwQeSALtUOgzhg1ILCiKovE-tcXlSu/view
- Download, path validation, and summary: `python scripts/prepare_laso.py --data-dir "$AFFORDANCE_DATA_ROOT"`
- Required files: `anno_{train,val,test}.pkl`, `objects_{train,val,test}.pkl`, and `Affordance-Question.csv`.
- Source training, validation, and test splits remain separate. Seen training uses 16,120 annotations; Unseen training uses 11,558. Both settings use the common 1,215-annotation validation split and 2,416-annotation test split.
- Seen and Unseen differ in the object–affordance combinations included in training. The overall Unseen test split also contains observed combinations; it is not composed exclusively of held-out combinations.

Generate synthetic scenes:

```bash
python -m experiments.scene_dataset_v3 \
  --source "$AFFORDANCE_DATA_ROOT/LASO_dataset" \
  --out "$AFFORDANCE_WORK_ROOT/datasets/scene_v3" --seed 42
```

Each object retains 2,048 points, giving 4,096 points for two-object scenes and 6,144 for three-object scenes. Objects are arranged along the x-axis, and the longest side of the full scene bounding box is normalized to 1.8. No additional per-object rotation or scale augmentation is applied. Surface gaps are 0D, 0.03D, or 0.20D, where D is the mean longest bounding-box side of the objects in that scene. Questions retain the original LASO wording. Training follows the original question-selection schedule; validation and test use Question0. Target objects retain their original soft labels in [0,1], and all distractor points receive zero. Object IDs are used for scene construction and analysis only and are not model inputs.

Preserve the generated `seen_train.json`, `unseen_train.json`, `val.json`, `quick_val.json`, and `test.json` manifests together with the audit records. The main test suite contains 2,416 source annotations × 2 object counts × 3 gaps = **14,496 question–scene combinations**, rather than 14,496 independent objects. Manifests record source paths and hashes. When relocating the dataset, regenerate manifests for the new location and create matching caches.

## 4. Encoder Initialization Assets

| Asset | Hugging Face repository | Pinned revision |
|---|---|---|
| PartField `model_objaverse.ckpt` | `mikaelaangel/partfield-ckpt` | `90b9b1e08b6a12fdcb6ee26b4854a26235e1765f` |
| Recap-CLIP | `UCSC-VLAA/ViT-L-16-HTxt-Recap-CLIP` | `445500e40a7d73d3f9fde2538c18f7799cc54802` |
| BERT tokenizer | `bert-base-uncased` | `86b5e0934494bd15c9632b12f734a8a67f723594` |

Use `tools/prepare_public_assets.py` to prepare these assets at the pinned revisions. `--dry-run` displays the plan; `--manifest runs/asset_manifest.json --cache-dir <cache_dir>` selects the output locations. Generate paths appropriate to the current machine. The main A trainer loads the official encoder assets from this manifest and initializes the decoder randomly. Previously trained LHC0312 weights referenced by historical manifests are not used to initialize main A. The legacy `scripts/prepare_assets.py` also downloads those unofficial trained weights and is not a required step for main A initialization.

## 5. Training A or Using the Released Baselines

The original main baselines were trained for 50 epochs per setting, then selected by single-object validation performance: epoch 19 for Seen and epoch 12 for Unseen. PartField parameters received gradients while its BatchNorm/dropout modules remained in evaluation mode. Main A uses seed 42, global batch size 64, microbatch size 32, decoder learning rate 1e-4, text learning rate 5e-6, vision learning rate 1e-5, AdamW weight decay 1e-3, 300 warm-up steps followed by cosine scheduling, and BCE plus positive/negative Dice losses.

```bash
CUDA_VISIBLE_DEVICES=0 python -m experiments.train_espresso_vision_finetune \
  --setting seen --out "$AFFORDANCE_WORK_ROOT/A_seen" \
  --data-root "$AFFORDANCE_DATA_ROOT/LASO_dataset" \
  --epochs 50 --batch-size 64 --microbatch 32 --seed 42 \
  --workers 4 --threads 4 --interop-threads 1 \
  --lr 1e-4 --text-lr 5e-6 --vision-lr 1e-5 \
  --weight-decay 1e-3 --warmup 300 \
  --skip-test --save-final-val-predictions --wandb-mode disabled
```

Run Unseen independently with `--setting unseen --out "$AFFORDANCE_WORK_ROOT/A_unseen"`. The original execution history includes a resume with `train_espresso_vision_parallel.py`, which distributed PartField batches across multiple GPUs. The command above starts a fresh single-GPU run with the same model and training settings. Bitwise equivalence across hardware and BF16 batch execution is not guaranteed. Preserved source protocols and selection records document the original execution history.

| Name | Original local path, for provenance | SHA256 |
|---|---|---|
| A Seen best | `/4T/data/affordance/checkpoints/laso_finetuned_baseline/seen/best.pt` | `0cb03f3e2baf6fc30ad5ac3c9f40c4582371e8cf20bcd84996ae04c42843b393` |
| A Unseen best | `/4T/data/affordance/checkpoints/laso_finetuned_baseline/unseen/best.pt` | `07bba3215a4571a8f46ceb4de85fe61fe320a35c22a68c281d13bdead9b8c222` |

The ten main A/B/C/D/E checkpoints for Seen and Unseen are available at https://huggingface.co/yeonnni/MOSA. Download and verify them with `python tools/download_checkpoints.py --group main --out weights`. Set `AFFORDANCE_CHECKPOINT_DIR="$PWD/weights"` and `AFFORDANCE_CHECKPOINT_MANIFEST="$PWD/provenance/checkpoints.json"` to resolve a compact checkpoint's source A by file name and SHA256. Released file names and selected epochs are listed in [CHECKPOINTS.md](CHECKPOINTS.md).

## 6. Feature and Neighbor Caches

The examples below use Seen. Extract Unseen features separately using its corresponding A checkpoint and training manifest. Feature caches cannot be shared across settings because the PartField weights differ. Spatial neighbors can be shared when the xyz coordinates are identical.

```bash
export SCENE_ROOT="$AFFORDANCE_WORK_ROOT/datasets/scene_v3"
export SOURCE_A="$AFFORDANCE_WORK_ROOT/A_seen/ckpt/best.pt"
export CACHE_ROOT="$AFFORDANCE_WORK_ROOT/cache/seen"

CUDA_VISIBLE_DEVICES=0 python -m experiments.cache_scene_v3_training \
  --manifest "$SCENE_ROOT/seen_train.json" --checkpoint "$SOURCE_A" \
  --setting seen --out "$CACHE_ROOT/train" --batch-size 8 --workers 4 --threads 4 --parity
CUDA_VISIBLE_DEVICES=0 python -m experiments.cache_scene_v3_training \
  --manifest "$SCENE_ROOT/val.json" --checkpoint "$SOURCE_A" \
  --setting seen --out "$CACHE_ROOT/val" --batch-size 8 --workers 4 --threads 4 --parity
CUDA_VISIBLE_DEVICES=0 python -m experiments.cache_scene_v3_training \
  --manifest "$SCENE_ROOT/test.json" --checkpoint "$SOURCE_A" \
  --setting seen --out "$CACHE_ROOT/test" --batch-size 8 --workers 4 --threads 4 --parity

CUDA_VISIBLE_DEVICES='' python -m experiments.cache_local_neighbors_v3 \
  --manifest "$SCENE_ROOT/seen_train.json" --out "$AFFORDANCE_WORK_ROOT/neighbors/seen_train" \
  --mode nearest --view scene --workers 8 --seed 42
CUDA_VISIBLE_DEVICES='' python -m experiments.cache_local_neighbors_v3 \
  --manifest "$SCENE_ROOT/val.json" --out "$AFFORDANCE_WORK_ROOT/neighbors/val" \
  --mode nearest --view scene --workers 8 --seed 42
CUDA_VISIBLE_DEVICES='' python -m experiments.cache_local_neighbors_v3 \
  --manifest "$SCENE_ROOT/test.json" --out "$AFFORDANCE_WORK_ROOT/neighbors/test" \
  --mode nearest --view scene --workers 8 --seed 42
```

A cache is complete only when `complete.json` is present. Feature extraction validates the source A checkpoint, manifest, and source hashes, then stores features in FP16. It does not train on ground-truth labels or select checkpoints. When a source or manifest changes, validate cache identity and regenerate the affected caches.

Single-object features for B/D are extracted from the original isolated objects using the same A checkpoint, rather than cropped from scene features.

```bash
CUDA_VISIBLE_DEVICES=0 python -m experiments.cache_espresso_snapshot \
  --checkpoint "$SOURCE_A" --setting seen --split train --conditions clean \
  --data-root "$AFFORDANCE_DATA_ROOT/LASO_dataset" \
  --out "$AFFORDANCE_WORK_ROOT/single_cache/seen" --batch-size 16 --threads 4 --seed 42
```

Pass the actual `train_clean` directory produced by this tool to `--single-cache`. For D, generate a separate neighbor cache from the same training manifest with `--view single`. Generate random-neighbor ablation caches separately with `--mode random --seed 42`; do not supply nearest-neighbor caches to that variant.

## 7. Training B/C/D/E and Local Ablations

The main C run used `experiments.train_scene_v3_frozen`. Its protocol specified patience 3, but the run completed all 12 epochs. B/D/E and the detailed local ablations used the trainer below with patience 0 for 12 epochs. Checkpoint selection maximizes Quick Val aIoU, including the initial epoch-0 checkpoint. The selected checkpoint is then evaluated on the full validation set.

```bash
CUDA_VISIBLE_DEVICES=0 python -m experiments.train_scene_v3_ablation \
  --checkpoint "$SOURCE_A" --setting seen --train-domain scene --variant full \
  --train-manifest "$SCENE_ROOT/seen_train.json" \
  --quick-val-manifest "$SCENE_ROOT/quick_val.json" --val-manifest "$SCENE_ROOT/val.json" \
  --train-cache "$CACHE_ROOT/train" --val-cache "$CACHE_ROOT/val" \
  --train-neighbor-cache "$AFFORDANCE_WORK_ROOT/neighbors/seen_train" \
  --val-neighbor-cache "$AFFORDANCE_WORK_ROOT/neighbors/val" \
  --out "$AFFORDANCE_WORK_ROOT/E_seen" --epochs 12 --min-epochs 6 --patience 0 \
  --batch-size 64 --microbatch 32 --workers 4 --threads 2 --seed 42 \
  --lr 1e-4 --text-lr 5e-6 --weight-decay 1e-3 --warmup 300 --wandb-mode disabled
```

| Condition | Trainer / argument changes |
|---|---|
| B | Ablation trainer; `--train-domain single --variant none --single-cache <train_clean>`; omit the training-neighbor argument |
| C | Frozen trainer; omit `--train-domain`, `--variant`, and both neighbor arguments; use `--patience 3` |
| D | Ablation trainer; `--train-domain single --variant full --single-cache <train_clean>`; use the single-object training-neighbor cache |
| E | Full scene command above |
| Center only | Ablation trainer; `--variant center_only` |
| Random neighbors | Ablation trainer; `--variant random`; use random train/validation neighbor caches |
| 8 or 24 neighbors | Ablation trainer; `--variant k8` or `k24` |
| Without distance statistics | Ablation trainer; `--variant feature_only` (spatial kNN is retained) |
| Distance only | Ablation trainer; `--variant distance_only` |
| Mean/max pooling variants | Ablation trainer; `--variant mean_only` or `max_only` |
| Additional feature variants | `train_local_feature_ablation_v3`; `--variant no_center/distance_mean/distance_rms/distance_max/absolute_neighbor` |

Use the same `SOURCE_A` for all conditions within a setting and a separate `--out` directory for each run. Comparisons match annotation exposure and optimizer-update counts; cache preparation and actual GPU time can differ. Test results are not used to change checkpoint selection during training.

## 8. Full Test Evaluation and Metrics

```bash
CUDA_VISIBLE_DEVICES=0 python -m experiments.evaluate_scene_v3_test \
  --checkpoint "$AFFORDANCE_WORK_ROOT/E_seen/ckpt/best.pt" --setting seen \
  --manifest "$SCENE_ROOT/test.json" --feature-cache "$CACHE_ROOT/test" \
  --neighbor-cache "$AFFORDANCE_WORK_ROOT/neighbors/test" \
  --microbatch 32 --workers 4 --cpu-threads 2 --out "$AFFORDANCE_WORK_ROOT/test/E_seen"
```

The evaluator restores A from its full checkpoint and C through the frozen compact-checkpoint loader. It checks the 14,496-sample test count, checkpoint/source SHA256 hashes, source setting, and sample order. Preserve `results.json`, `sample_metrics.npz`, the protocol, and completion records.

- aIoU: binarize ground truth at GT≥0.5, average IoU over 20 prediction thresholds from 0 to 1, then average across samples. This differs from IoU at a single threshold of 0.5.
- AUC: ROC-AUC against GT≥0.5.
- SIM: histogram intersection of L1-normalized soft maps.
- MAE: mean absolute difference between soft ground truth and predicted probabilities.
- Tables report aIoU/AUC/SIM as percentages and MAE on its raw 0–1 scale. Differences in aIoU are expressed in percentage points.
- The six scene conditions sharing a source annotation are not independent objects. Single-seed differences are not claimed to establish statistical significance.

## 9. Paper Tables, Figures, and Reproduction Commands

The mappings below correspond to Tables 1–11 and Figures 1–5 in the final paper. Quantitative outputs are derived from stored JSON/NPZ results. Individual qualitative-example scores are distinct from aggregate test averages.

Reconstruct tables and plots from the bundled results without data or checkpoints:

```bash
python tools/reproduce_results.py --results-root results --out outputs/reproduced_results
```

This tool reaverages main/local per-sample metrics and compares them with the stored aggregates. Appendix tables and costs use the bundled result snapshots. Verification errors and output hashes are recorded in `outputs/reproduced_results/verification.json`.

Rerender the six recommended qualitative examples from their original coordinates with the following command. No GPU or model checkpoints are required. Data-file hashes must match the LASO release used in the original experiments.

```bash
python tools/reproduce_qualitative.py \
  --data-root "$AFFORDANCE_DATA_ROOT/LASO_dataset" \
  --out outputs/figures/qualitative --indices recommended --views front back
```

Use `--indices all` for all 85 bundled cases, or specify individual indices such as `--indices 8724 13836`. Individual PNGs default to 1800×1080; adjust them with `--width` and `--height`. Stored predictions cover 313 model–case combinations across 85 cases; not every case includes all A–E models. The tool reconstructs the test manifest with seed 42 and verifies sample IDs, questions, coordinate hashes, ground-truth hashes, and per-case aIoU. It then renders individual shape, ground-truth, and model images, comparison panels, `index.html`, and `verification.json`.

| Paper item | Source results / images | Command or output |
|---|---|---|
| Table 1 · Main aIoU | `results/tables/main_A_to_E_test.csv` | `python tools/reproduce_results.py --out outputs/reproduced_results` |
| Table 2 · Core local ablation | `local_ablation_main.csv` and the k8/k24 rows in `local_ablation_appendix.csv` | `tables/` output from the same command |
| Table 3 · Seen cost | Seen `end_to_end`/`cached_head` rows in `results/cost/cost_summary.csv` | `tables/cost_summary.csv` from the same command; see Section 10 for new measurements |
| Table 4 · Full main metrics | `results/tables/main_A_to_E_test.csv` | `tables/main_A_to_E_test.csv` from the same command |
| Table 5 · Detailed local ablation | `results/tables/local_ablation_appendix.csv` and the Ours row | `tables/local_ablation_appendix.csv` from the same command |
| Table 6 · Object counts, gaps, and observed/held-out pairs | `results/tables/main_A_to_E_subgroups.csv` | CSV with the same name from the same command |
| Table 7 · Scale/position input controls | `results/tables/scale_position_controls.csv` | CSV with the same name from the same command |
| Table 8 · Count transfer and matched singletons | `appendix_count_matrix_seen.csv`, `appendix_count_matrix_unseen.csv`, `appendix_matched_single_matrix_long.csv` | `tables/` output from the same command |
| Table 9 · Layout transfer | `results/tables/appendix_layout_mix.csv` | CSV with the same name from the same command |
| Table 10 · Affogato initialization | `results/tables/affogato_initialization.csv` | CSV with the same name from the same command |
| Table 11 · Unseen cost | Unseen `end_to_end`/`cached_head` rows in `results/cost/cost_summary.csv` | `tables/cost_summary.csv` from the same command |
| Figure 1 · Teaser | `assets/paper_figures/figure_01_teaser.png` | `python tools/export_paper_figures.py --figure 1 --out outputs/paper_figures` |
| Figure 2 · Synthetic scene conditions | `assets/paper_figures/figure_02_dataset.png` | The same command with `--figure 2` |
| Figure 3 · Method | `assets/paper_figures/figure_03_method.png`, `assets/method/pipeline.png` | The same command with `--figure 3`, or `python tools/export_method_figures.py --out outputs/figures/method` |
| Figure 4 · Improvements | `assets/paper_figures/figure_04_improvements.png` | The same command with `--figure 4`; use the qualitative command above to rerender original point clouds |
| Figure 5 · Failures | `assets/paper_figures/figure_05_failures.png` | The same command with `--figure 5`; use the qualitative command above to rerender original point clouds |

`export_paper_figures.py` exports the final edited image assets used in the paper; it does not recompute metrics or run new inference. `tools/reproduce_qualitative.py` rerenders individual images from original LASO coordinates and stored predictions, separately from the paper's manually edited PowerPoint layouts. To render synthetic scene assets, use `python tools/render_dataset_assets.py --manifest "$SCENE_ROOT/test.json" --out outputs/figures/dataset`. The local method is implemented in `experiments/local_field_ablation.py`.

Rendering uses original point coordinates, soft ground truth, and stored predictions directly. Images are not cropped from existing panels. Comparisons share the same viewpoint, normalization, and gray-0-to-red-1 score scale. Lighting and shadows affect presentation only. Selected successes and failures illustrate individual cases and do not estimate their prevalence.

Some archived rendering and queue scripts in `experiments/` retain original `/4T/data/affordance` paths and result-directory names. Use the parameterized `tools/` commands on another machine. Legacy scripts without configurable path arguments require path adaptation before execution. Original point clouds are excluded from the archive; metrics and per-point predictions for selected cases are preserved in `results/`. Tables can therefore be reconstructed without data, while qualitative rerendering requires the matching LASO release and manifest. Portability changes are documented in `PATCHES.md`.

Figure 5 uses Seen Test indices 8724/13836 for B→C regressions and 5044/1346 for C→E regressions. Improvement examples are indices 3609 (B→C) and 5641 (C→E). Models were not reselected after choosing these examples.

## 10. Measuring C/E Cost

The benchmark uses the stored validation-selected C/E checkpoints without additional training. It compares the same six shapes/questions on the same GPU with batch size 1, 2,048 points per object, BF16 autocast, and the same TF32 settings. Each input receives three warm-ups and ten measured calls. For each object-count group, the report gives the median of 30 CUDA-synchronized wall-time measurements and peak PyTorch allocated memory.

```bash
CUDA_VISIBLE_DEVICES=0 python tools/benchmark_ce_cost.py \
  --test-root "$AFFORDANCE_WORK_ROOT/test" --manifest "$SCENE_ROOT/test.json" \
  --cache-root "$AFFORDANCE_WORK_ROOT/cache" \
  --neighbor-root "$AFFORDANCE_WORK_ROOT/neighbors/test" \
  --out "$AFFORDANCE_WORK_ROOT/ce_cost" --warmup 3 --repeats 10
```

Evaluation directories under `--test-root` must identify the main test jobs' `results.json` files and checkpoints. `--cache-root` contains `seen/test` and `unseen/test`. The bundled protocol and cost JSON files record the actual measurement inputs and checkpoint hashes. Newly collected measurements are separate from the bundled measurements.

- End-to-end: PartField + text encoder + decoder + sigmoid. E also includes CPU cKDTree kNN and neighbor host-to-device transfer.
- Cached head: reuses GPU-resident features/neighbors and excludes PartField. The text encoder runs on every call. These measurements exclude feature extraction and disk I/O and therefore do not represent full-model latency.
- Separate feature extraction: measures PartField time independently. C/E use the same PartField source; variation in these timings does not indicate an architectural difference.
- Peak memory: `max_memory_allocated`, which differs from total device memory reported by the driver. `max_memory_reserved` is recorded separately.
- Observed 12-epoch C/E training times were 14.57/18.46 minutes for Seen and 10.75/14.56 minutes for Unseen under different concurrent workloads. These are not controlled training benchmarks.
- Measurements cover repeated inference on six representative shapes rather than average throughput over the full test set. Model/data loading, initial xyz host-to-device transfer, metrics, and disk I/O are excluded.

## 11. Affogato-Initialized Auxiliary Experiment

Table 10 evaluates A/B/C/E initialized from the single-object validation-best checkpoints of completed 50-epoch LASO fine-tuning runs after Affogato pretraining: Seen epoch 29 and Unseen epoch 17. B/C/E start independently from their corresponding source checkpoint, using frozen PartField, 12 adaptation epochs, seed 42, and the same adaptation-update budget. This experiment includes an additional pretraining budget and is not an equal-total-compute comparison with the LASO-only main experiments.

Completed results on all 14,496 test examples and source checkpoint SHA256 hashes are stored in `results/affogato_initialization/`; the table is in `results/tables/affogato_initialization.csv`. Table 10 does not use the earlier epoch-9/5 initialization experiment. Auxiliary weights are not included among the ten released main checkpoints.

## 12. Integrity and Verification Scope

- Per-file SHA256 hashes are recorded in `FILE_MANIFEST.sha256`; distributed code archives record their Git commit in `SOURCE_COMMIT.txt`.
- Released file names, selected epochs, source dependencies, and SHA256 hashes for the ten main checkpoints are listed in `provenance/checkpoints.json`.
- Original server paths in result records provide provenance. The supplied `tools/` commands use data and output locations passed as arguments.
- Verification covers stored-metric reaggregation, CPU checks, and records of completed training and evaluation. It does not constitute a fresh repetition of all 50 training epochs on another machine. See [VERIFICATION.md](VERIFICATION.md) for detailed checks.
