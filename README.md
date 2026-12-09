# MOSA: Multi-Object Scene Affordance Grounding from Language and 3D Point Clouds

Team 05 · T14: 3D Affordance Prediction · Jeongyeon Lee, Haechan Lee

[Project Page](https://yeonnnnni.github.io/MOSA/) · [Paper](https://yeonnnnni.github.io/MOSA/assets/paper.pdf?v=3de66ea98f3d) · [Checkpoints](https://huggingface.co/yeonnni/MOSA) · [Dataset](DATASET.md)

MOSA extends language-guided affordance grounding from isolated LASO objects to multi-object scenes. Using an Espresso-3D-based implementation, we compare **multi-object adaptation** and **local residual feature refinement** under matched initialization, annotation exposure, and optimizer-update budgets. Our main method is **Multi-object + Local**. Training data and official encoder initialization assets are obtained separately; the ten main trained checkpoints are available on Hugging Face.

## Environment

The experiments used Python 3.13.9, PyTorch 2.11.0+cu128, CUDA runtime 12.8, and an NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition GPU. See [environment/INSTALL.md](environment/INSTALL.md) for installation commands, [environment/requirements.txt](environment/requirements.txt) for dependencies, and `environment/package_versions.json` for the full package snapshot.

## Reconstructing Stored Results

The stored tables and plots can be reconstructed without the original dataset, checkpoints, or a GPU.

```bash
python tools/reproduce_results.py --results-root results --out outputs/reproduced_results
python tools/export_paper_figures.py --out outputs/paper_figures
```

The first command reaggregates per-sample metrics and exports CSV tables, Markdown tables, and plots. The second exports the original image assets used in Figures 1–5 of the final paper. Commands for rerendering from the original point clouds and stored predictions, together with the source files for Tables 1–11 and Figures 1–5, are listed in [REPRODUCIBILITY.md](REPRODUCIBILITY.md#9-paper-tables-figures-and-reproduction-commands).

## Downloading Checkpoints

```bash
python tools/download_checkpoints.py --group main --out weights
export AFFORDANCE_CHECKPOINT_DIR="$PWD/weights"
export AFFORDANCE_CHECKPOINT_MANIFEST="$PWD/provenance/checkpoints.json"
```

To download only Ours for Seen and Unseen, use the following command. It automatically includes the two source baselines required to restore the frozen PartField encoder.

```bash
python tools/download_checkpoints.py   --name E_scene_full_seen_s42 --name E_scene_full_unseen_s42 --out weights
```

Model names, selected epochs, source-baseline dependencies, and SHA256 hashes are recorded in [CHECKPOINTS.md](CHECKPOINTS.md) and `provenance/checkpoints.json`. The release contains ten main checkpoints: A/B/C/D/E for Seen and Unseen. Code and results are also provided for the additional ablations and the Affogato-initialized auxiliary experiment.

## Data, Training, and Evaluation

```bash
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/espresso:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export AFFORDANCE_DATA_ROOT="$PWD/data"
export AFFORDANCE_WORK_ROOT="$PWD/work"
export AFFORDANCE_OUTPUT_ROOT="$AFFORDANCE_WORK_ROOT"
export WANDB_MODE=disabled
python scripts/prepare_laso.py --data-dir "$AFFORDANCE_DATA_ROOT"
python -m experiments.scene_dataset_v3   --source "$AFFORDANCE_DATA_ROOT/LASO_dataset"   --out "$AFFORDANCE_WORK_ROOT/datasets/scene_v3" --seed 42
python tools/prepare_public_assets.py
```

Each scene contains two or three objects arranged in a line, retaining 2,048 points per object. We use three gap conditions and normalize the entire scene jointly. Source splits, original LASO questions, and target soft labels are preserved. No additional rotation or scale augmentation is applied. See [DATASET.md](DATASET.md) for the construction rules.

Each adaptation model starts independently from the same single-object baseline for its setting. The following command prepares caches, runs 12 epochs of Seen adaptation for Ours, and evaluates the validation-selected checkpoint on Test.

```bash
python tools/run_main.py --condition E --setting seen --gpu 0   --data-root "$AFFORDANCE_DATA_ROOT/LASO_dataset"   --work-root "$AFFORDANCE_WORK_ROOT"   --source-checkpoint "$PWD/weights/A_seen.pt" --execute
```

For Unseen, use `--setting unseen --source-checkpoint "$PWD/weights/A_unseen.pt"`. Omit `--execute` to inspect the execution plan. See the [reproduction guide](REPRODUCIBILITY.md) for detailed commands to train a baseline from its encoder initializations or run inference with the released checkpoints.

## Main Results

aIoU (%) on the same 14,496 synthetic Test examples. Checkpoints are selected using validation data. Each experiment uses a single run with seed 42.

| Condition | Code identifier | Seen | Unseen |
|---|---|---:|---:|
| Single-object baseline | A | 6.1131 | 5.1085 |
| Single-object adaptation | B | 6.1131 | 5.2328 |
| Multi-object adaptation | C | 15.5916 | 12.9315 |
| Single-object + Local | D | 6.1644 | 5.3822 |
| **Multi-object + Local (Ours)** | **E** | **16.2208** | **13.5285** |

The single-object baseline jointly trains PartField, the text encoder, and the grounding head. PartField is frozen during all subsequent adaptation experiments. B→C measures the effect of replacing single-object adaptation inputs with multi-object scenes. C→E measures the effect of adding local refinement under the same multi-object training protocol. Affogato-initialized results are reported separately because they include an additional pretraining budget.

## Key Files

| Path | Purpose |
|---|---|
| `espresso/espresso/model.py` | PartField, Recap-CLIP, and the grounding head |
| `experiments/scene_dataset_v3.py` | Synthetic scene construction and manifests |
| `experiments/local_field_ablation.py` | Local residual adapter |
| `experiments/train_scene_v3_frozen.py` | Multi-object adaptation without local refinement |
| `experiments/train_scene_v3_ablation.py` | Single-/multi-object adaptation and local ablations |
| `experiments/evaluate_scene_v3_test.py` | Full Test evaluation of a fixed checkpoint |
| `tools/` | Asset preparation, downloads, execution, and result/figure reconstruction |
| `results/` | Completed evaluation metrics, selected-case predictions, and cost measurements |
| `assets/paper_figures/` | Original assets for Figures 1–5 of the final paper |

Source provenance, implementation differences, and verification scope are documented in [REPRODUCIBILITY.md](REPRODUCIBILITY.md), [PATCHES.md](PATCHES.md), and [VERIFICATION.md](VERIFICATION.md). The submission archive excludes datasets, checkpoints, feature caches, virtual environments, and credentials. File hashes are recorded in `FILE_MANIFEST.sha256`; the Git commit associated with a distributed archive is recorded in `SOURCE_COMMIT.txt`.
