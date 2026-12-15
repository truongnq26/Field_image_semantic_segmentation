# Crop-Bed and Wheel-Corridor Semantic Segmentation

Research code for a three-model, three-seed semantic segmentation benchmark for bed-straddling agricultural robots. This package contains dataset-conversion utilities, model configurations, training support, evaluation scripts, and scientific visualization tools.

**Dataset:** [A field-image dataset and semantic segmentation benchmarks for crop-bed and wheel-corridor perception in agricultural robots](https://doi.org/10.5281/zenodo.25220132).

**Associated research article:** citation and DOI will be updated after publication.

Images, annotations, checkpoints, Python environments, and the MMSegmentation/MMCV source installations are distributed separately. Segmentation outputs are not verified collision-free driving commands.

## 1. Dataset

According to the [Zenodo record](https://doi.org/10.5281/zenodo.25220132), the dataset contains **2,875 annotated RGB images**: a main collection of 2,762 images and an independently acquired collection of 113 images. Images were acquired in Ha Dong, Hanoi, Vietnam, using a Logitech MX Brio camera recording 1920 × 1080 video at 30 FPS. The main collection covers September–October 2026; the independent collection was acquired on 21 November 2026.

The main collection includes cabbage, cauliflower, kohlrabi, and cucumber at different growth stages and under different illumination, vegetation coverage, and soil conditions. The task is **operational-region segmentation**, not individual-plant segmentation or crop-species recognition.

| Pixel ID | Config label | Definition |
|---|---|---|
| 0 | `background` | Background under the annotation policy; included in evaluation |
| 1 | `Target corridor` | The two wheel corridors immediately adjacent to the selected bed, combined into one class |
| 2 | `Target crop row` | The entire selected crop bed, including planted rows and intervening soil |
| 3 | `Non target field` | Other cultivated regions outside the target area |
| 255 | Ignore | Ignored/unannotated or padded pixels; excluded from evaluation, not a fifth class |

X-AnyLabeling annotations are LabelMe-compatible JSON polygons. Masks must be single-channel integer PNG files, **not RGB visualization masks**. The record states that final released masks contain IDs 0–3. The converter additionally supports uncovered pixels as 255: polygon coordinates are rounded and clipped, polygons are filled in source order, and later polygons overwrite earlier ones. Inspect generated pixel statistics rather than assuming full coverage.

### Locked partition

| Subset | Images | Acquisition-derived groups | Role |
|---|---:|---:|---|
| Training | 1,898 | 35 | Optimization and training-only class-weight estimation |
| Validation | 432 | 8 | Checkpoint selection and early stopping |
| Test A | 432 | 8 | Internal held-out evaluation |
| Test B | 113 | Separately acquired | Independent transfer evaluation |

Preserve the released group assignments. Do not randomly redistribute individual video frames. Training seeds 42, 43, and 44 do **not** change dataset membership. Group separation reduces temporal leakage but does not itself prove physical-row or field independence. A separate acquisition date does not establish that Test B comes from a different farm.

**Dataset access:** on 15 December 2026, the Zenodo API reported restricted access and exposed no downloadable file list to an unauthenticated request. Request access through the record. Its metadata lists CC BY 4.0 for the dataset; confirm the downloaded release and access conditions. Archive filenames and download commands are not assumed here.

## 2. Repository structure

```text
research/
  configs/data_row_v2_1/          Three models × seeds 42, 43, 44
  scripts/                       Conversion, verification, evaluation and figures
  hooks/                         Low-learning-rate early stopping
  models/                        Custom losses and model support
  transforms/                    Optional transformations
  external/agri_pidnet_official/ Third-party implementation and license
```

The bundled third-party Agri-PIDNet README describes its upstream cotton-field experiments, **not this benchmark**. Do not substitute its dataset, class mapping, split, or training settings for the local configs. The presence of an optional augmentation module does not mean it is enabled in the benchmark.

## 3. Environment and path requirements

Commands below use **Linux Bash**, including an SSH terminal from Windows, not Windows `cmd.exe`. They run in the foreground without `.sh` launchers.

The extracted folder is a code distribution, not a standalone runtime. Configs and several scripts retain absolute paths rooted at `/home/pc/mmseg_AI`. Running from the extracted folder does not automatically redirect outputs there. Prepare this layout, or consistently adapt all hard-coded paths and config inheritance paths:

```text
/home/pc/mmseg_AI/
  env/bin/python             Compatible Python environment
  repo/                      MMSegmentation source, including tools/train.py
  pretrained/                ImageNet initialization files
  data/data_row_v2_1/         Frozen semantic dataset and metadata
  research/                  Source code from this release
```

Do not overwrite an existing installation or reuse completed work directories. Changing the shell variable `PROJECT` alone does not relocate paths embedded in Python/config files.

### Reference software snapshot

The following were inspected on the development machine on 15 December 2026. This is a **current snapshot**, not proof that every historical run used identical packages.

| Component | Observed version |
|---|---|
| Python | 3.11 |
| PyTorch | 2.7.1+cu128 |
| torchvision | 0.22.1+cu128 |
| MMCV | 2.1.0 |
| MMEngine | 0.10.7 |
| MMSegmentation | 1.2.2 |
| NumPy | 2.4.6 |
| OpenCV | 4.11.0.86 |

The inspected MMSegmentation HEAD was `b040e147adfa027bbc071b624bedf0ae84dfc922`; a commit ID alone does not capture local modifications. MMCV compiled operations must match the PyTorch/CUDA/GPU environment. Additional utilities require Pillow, Matplotlib, Shapely, and python-docx as applicable. A validated clean-machine installer and complete dependency lock are not included. Record the environment, GPU/CPU, driver, framework patches, and dependency hashes for each reproduction.

```bash
export PROJECT=/home/pc/mmseg_AI
export MMSEG_PY="$PROJECT/env/bin/python"
export CFG_DIR="$PROJECT/research/configs/data_row_v2_1"
export CUBLAS_WORKSPACE_CONFIG=:4096:8

env -u LD_LIBRARY_PATH "$MMSEG_PY" -c "import torch, mmcv, mmengine, mmseg; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0)); print(mmcv.__version__, mmengine.__version__, mmseg.__version__)"
```

Removing `LD_LIBRARY_PATH` is retained from the development-machine workflow; it is not a universal CUDA installation fix.

## 4. Data preparation and verification

After obtaining authorized access, preserve the corrected annotations, image files, split lists, and manifests. Expected layout:

```text
data/data_row_v2_1/
  images/{train,val,test}/
  masks/{train,val,test}/
  annotations_source/{train,val,test}/
  splits/{train,val,test,test_old,test_new}.txt
  manifest.json
  stats.json
  BUILD_COMPLETE
```

`test_old` and `test_new` are historical subsets of **Test A**, not Test B.

### Replay polygon-to-mask conversion

Use the exact frozen manifest and matching source images/JSON files. `--source` must contain precisely the main-collection folders expected by the manifest; keep Test B outside it. The output directory must not exist.

```bash
env -u LD_LIBRARY_PATH "$MMSEG_PY" "$PROJECT/research/scripts/build_data_row_v2.py" \
  --source /ABSOLUTE/PATH/TO/MAIN_COLLECTION_LABELME \
  --replay-manifest /ABSOLUTE/PATH/TO/RELEASED/manifest.json \
  --output "$PROJECT/data/data_row_v2_1" \
  --version data_row_v2_1_20261124
```

Replay checks source-image, annotation, and generated-mask hashes while retaining group/split identities. It does not create a new split. Archive SHA256 hashes and split lists, not just a dataset version name.

**Legacy verification dependency:** `verify_data_row_v2.py` also reads `/home/pc/mmseg_AI/research/experiments/data_row_v2_20261124/provenance/previous_manifest.json` to check historical membership. This file was excluded from the clean code package. Obtain the matching provenance before verification; do not substitute an arbitrary manifest. Its availability in the restricted Zenodo files has not been verified.

```bash
test -f "$PROJECT/research/experiments/data_row_v2_20261124/provenance/previous_manifest.json"
env -u LD_LIBRARY_PATH "$MMSEG_PY" "$PROJECT/research/scripts/verify_data_row_v2.py" \
  --data-root "$PROJECT/data/data_row_v2_1"
```

The removed provenance is recoverable from the development machine's external code archive. Public reproduction requires this dependency to be supplied or the verification workflow to be revised explicitly. The verifier expects `annotations_source`, not a renamed `annotations` folder. Its checks do not constitute a full semantic-label audit or prove absence of near-duplicate images.

## 5. Model and optimization protocol

These settings describe the supplied local configs, not necessarily the original model publications.

| Model | Backbone/implementation | Initialization | Base LR |
|---|---|---|---:|
| SegFormer-B0 | Mix Transformer B0 | ImageNet: `mit_b0_20220624-7e0fe6dd.pth` | 6e-5 |
| DeepLabv3+ | Dilated ResNet-34 | ImageNet: `resnet34_8xb32_in1k_20210831-f257d4e6.pth` | 1e-4 |
| Agri-PIDNet-S | CA-MKIR, SaE-D2T and BWR-Bag enabled | **From scratch in this local protocol** | 5e-4 |

The initialization files are not included; obtain the exact weights and record source URLs and SHA256 hashes. The Agri initialization statement is not a claim about the protocol in its original paper.

All models use AdamW, betas (0.9, 0.999), weight decay 0.01, batch size 2, gradient clipping at norm 1.0, and mixed precision. SegFormer uses a 10× head learning-rate multiplier and configured zero-decay positional/norm groups. Not all optimizer groups therefore use the base LR.

### Preprocessing, augmentation and losses

- Training crop: height 512 × width 1024.
- Random resize: width 1920 × height 1080 reference, ratio 0.75–1.10, aspect ratio preserved.
- Random crop (`cat_max_ratio=0.90`), horizontal flip probability 0.5, rotation probability 0.15 within ±3 degrees, and photometric distortion.
- Evaluation resize: width 1280 × height 720, aspect ratio preserved; whole-image inference, no test-time augmentation.
- Training-only class weights: `[1.29344295, 0.95498034, 0.89410318, 0.85747353]`, using normalized inverse-square-root pixel frequency. Recompute for a different dataset version.
- SegFormer: weighted cross-entropy (1.0) and masked Dice (0.5).
- DeepLabv3+: the same main losses and auxiliary cross-entropy (0.4).
- Agri: configured CE (0.40), AgriDice (0.25), Lovasz (0.15), boundary supervision (0.20), and OHEM (`thresh=0.7`, `min_kept=16384`). Consult the custom implementation for the complete loss execution path.

The comparison shares data and a training budget but does not use identical initialization, LR, losses, or architecture-specific behavior. Disclose these differences when interpreting performance.

### Schedule and early stopping

One equivalent epoch is 1,898 / 2 = 949 iterations. This is an iteration-based training schedule, not a guarantee of exhaustive epoch-wise traversal.

| Setting | Value |
|---|---:|
| Training seeds | 42, 43, 44 |
| Maximum iterations | 75,920 (80 equivalent epochs) |
| Validation interval | 1,898 iterations |
| Linear warm-up | 1,898 iterations |
| Polynomial LR decay | Power 0.9, ending at iteration 37,960 |
| Final LR target | 1e-6 |
| Early-stop patience | 5 eligible validation checks |
| Significant improvement | More than 0.05 mIoU percentage points |

Warm-up starts at 0.01× LR for SegFormer/DeepLab and 0.001× for Agri. Patience is counted only **after iteration 37,960**, when every optimizer group has LR ≤ 1.01e-6. Significant improvements are tracked throughout training and reset patience. Without improvement, the earliest plateau stop is approximately iteration 47,450; several runs stopping there can be expected under this policy.

Best-checkpoint saving uses maximum validation mIoU, separately from the significant-improvement threshold for patience. Never choose checkpoints by test results. SegFormer/DeepLab request deterministic execution; Agri sets `deterministic=False` due to CUDA operations in its implementation. Seeds do not ensure bitwise reproducibility across hardware/software.

## 6. Train and test all nine runs

Complete data, provenance, environment, path and pretrained checks first. The commands run three models × three seeds sequentially, followed by Test A evaluation and a five-image figure after each run. Existing work directories cause preflight to stop instead of overwriting results.

```bash
(
set -euo pipefail
export PROJECT=/home/pc/mmseg_AI
export MMSEG_PY="$PROJECT/env/bin/python"
export CFG_DIR="$PROJECT/research/configs/data_row_v2_1"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$PROJECT/repo"

for MODEL in segformer_b0 deeplabv3plus_r34 agri_pidnet_s; do
  RUN_NAME="$MODEL"
  if [ "$MODEL" = deeplabv3plus_r34 ]; then RUN_NAME=deeplab_r34; fi
  for SEED in 42 43 44; do
    test -f "$CFG_DIR/${MODEL}_4class_seed${SEED}.py"
    test ! -e "$PROJECT/research/work_dirs/data_row_v2_1/$RUN_NAME/seed$SEED"
  done
done
env -u LD_LIBRARY_PATH "$MMSEG_PY" -c "import torch; assert torch.cuda.is_available()"
env -u LD_LIBRARY_PATH "$MMSEG_PY" "$PROJECT/research/scripts/verify_data_row_v2.py" --data-root "$PROJECT/data/data_row_v2_1"

for MODEL in segformer_b0 deeplabv3plus_r34 agri_pidnet_s; do
  for SEED in 42 43 44; do
    CONFIG="$CFG_DIR/${MODEL}_4class_seed${SEED}.py"
    env -u LD_LIBRARY_PATH "$MMSEG_PY" tools/train.py "$CONFIG"
    env -u LD_LIBRARY_PATH "$MMSEG_PY" "$PROJECT/research/scripts/evaluate_data_row.py" "$CONFIG" --subsets test
  done
done
)
```

For historical subgroups, use `--subsets test test_old test_new` only if the corresponding split lists exist. Normal early stopping is a successful completion, not a training failure.

### Resume an interrupted run

Use only when a checkpoint was saved and training was interrupted. Do not resume normally completed/early-stopped runs or change data/configs mid-run.

```bash
MODEL=segformer_b0
SEED=42
CONFIG="$CFG_DIR/${MODEL}_4class_seed${SEED}.py"
cd "$PROJECT/repo"
env -u LD_LIBRARY_PATH "$MMSEG_PY" tools/train.py "$CONFIG" --resume
```

### Evaluate an existing run

```bash
env -u LD_LIBRARY_PATH "$MMSEG_PY" "$PROJECT/research/scripts/evaluate_data_row.py" \
  "$CONFIG" --subsets test
```

The evaluator requires exactly one `best_mIoU_iter_*.pth`, or an explicit `--checkpoint /ABSOLUTE/PATH/TO/CHECKPOINT.pth`. Only supply a validation-selected checkpoint.

## 7. Metrics, figures and reporting

Report evaluator mIoU, per-class IoU, Dice/F-score and class accuracy, including background and excluding ignore pixels. Aggregate each metric as mean ± sample standard deviation across all three training seeds. Do not report only the best test seed. Dataset-level mIoU is not interchangeable with mean per-image mIoU.

Run outputs are under `research/work_dirs/data_row_v2_1/<model>/seed<seed>/`; DeepLab uses the directory name `deeplab_r34`. Evaluation creates `evaluation/<timestamp>/`, containing `test_console.log`, `evaluation_plan.json`, `visual_5x3/contact_sheet_5x3.jpg`, and `EVALUATION_COMPLETE` on success.

The contact sheet has **five rows × three columns: RGB / ground truth / prediction**. Image-selection seed 42 is fixed across models and is distinct from the training seed. Label deliberately selected failure/success cases separately from random examples.

```bash
env -u LD_LIBRARY_PATH "$MMSEG_PY" "$PROJECT/research/scripts/test_visualize_5x3.py" \
  "$CONFIG" /ABSOLUTE/PATH/TO/VALIDATION_BEST.pth \
  --data-root "$PROJECT/data/data_row_v2_1" --split test \
  --count 5 --seed 42 --output-dir /ABSOLUTE/PATH/TO/NEW_FIGURE_DIRECTORY

env -u LD_LIBRARY_PATH "$MMSEG_PY" "$PROJECT/research/scripts/plot_training_nine_seeds.py" \
  --root "$PROJECT/research/work_dirs/data_row_v2_1" \
  --output "$PROJECT/research/results/training_curves"
```

`collect_completed_v2_1.py` and `benchmark_completed_v2_1.py` retain the analysis implementations; review their hard-coded inputs/output paths before running. Timing reports must specify hardware, software, input shape, batch size, precision, warm-up, CUDA synchronization and timing boundary. Forward-pass FPS, end-to-end segmentation FPS, video decoding FPS and robot-control FPS are different measurements. Report parameter/FLOP counting methods and input shape.

Evaluate Test B separately with the same validation-selected checkpoints, class mapping and preprocessing. No verified automatic Test B command is provided here because the restricted archive layout was not available for inspection. If Test B has already guided model development, disclose this and acquire a new untouched set for a final blind generalization claim.

Quantitative results are intentionally not transcribed in this documentation update. Populate manuscript tables from verified logs, not example figures or upstream benchmarks.

## 8. Release checklist and limitations

- [ ] Confirm authorized access to dataset files and checksums.
- [ ] Distribute exact split lists, frozen manifests, statistics and required historical provenance.
- [ ] Record source revision, framework patches, complete dependency lock, hardware and driver.
- [ ] Identify pretrained weights by source and SHA256.
- [ ] Retain nine resolved configs, logs, validation-selected checkpoints and test outputs.
- [ ] Report Test A/Test B separately and disclose development exposure to Test B.
- [ ] Independently validate clean-machine setup and data replay.
- [ ] Update the article citation after publication.

These are release requirements, not claims of completion. **The clean code bundle alone currently does not enable a fully independent end-to-end reproduction.**

## 9. Citation and licensing

Please use the dataset citation exported by [Zenodo](https://doi.org/10.5281/zenodo.25220132), including version-specific DOI **10.5281/zenodo.25220132** and the deposited author metadata. The dataset title is *A field-image dataset and semantic segmentation benchmarks for crop-bed and wheel-corridor perception in agricultural robots* (2026).

**Research article citation: to be updated after publication.** No journal, volume, pages or article DOI are assigned here.

The dataset license does not automatically license this code. Preserve the bundled third-party license and respect MMSegmentation/MMCV/model licenses. An explicit license for the authors' own code should be added before public redistribution.
