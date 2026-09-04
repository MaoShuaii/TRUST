# RPADDLE

Official implementation of **RPADDLE**, a robust transductive few-shot
learning method designed for few-shot episodes with incomplete class
coverage and open-set query contamination.

This repository contains the complete experimental pipeline used for the
ICASSP 2027 work:

1. configure datasets and train/validation/test splits;
2. extract pretrained visual features;
3. sample common few-shot episodes;
4. run RPADDLE and baseline methods;
5. aggregate paper tables;
6. perform paired bootstrap analysis over common episodes.

The codebase is organized around **stable YAML defaults + command-line
overrides**. Dataset paths and method hyperparameters stay centralized in
configuration files, while run-specific choices such as datasets, splits,
shots, outlier levels, backbones, methods, and trial counts can be changed
directly from the command line.

---

## 1. Repository structure

```text
RPADDLE/
├── README.md
├── SMOKE_TEST.md
├── requirements.txt
├── .gitignore
│
├── configs/
│   ├── datasets.yaml
│   ├── features.yaml
│   ├── default.yaml
│   ├── aggregation.yaml
│   └── paired_analysis.yaml
│
├── scripts/
│   ├── extract_features.py
│   ├── aggregate_results.py
│   ├── paired_analysis.py
│   └── test_full_pipeline.py
│
├── src/
│   ├── data/
│   │   ├── episodes.py
│   │   └── io.py
│   │
│   ├── features/
│   │   ├── models.py
│   │   └── extractor.py
│   │
│   ├── methods/
│   │   ├── paddle.py
│   │   ├── bdcspn.py
│   │   ├── tim.py
│   │   ├── alpha_tim.py
│   │   ├── oslo.py
│   │   ├── laplacianshot.py
│   │   ├── ici.py
│   │   └── rpaddle.py
│   │
│   ├── evaluation/
│   │   ├── aggregation.py
│   │   └── bootstrap.py
│   │
│   └── runner.py
│
└── run_experiments.py
```

---


## Project data and feature layout

Raw data, split definitions, and generated feature representations are kept
outside `src/`.

```text
RPADDLE/
├── data/
│   ├── DTD/
│   │   ├── <images ...>
│   │   ├── train.csv
│   │   ├── val.csv
│   │   └── test.csv
│   │
│   └── OxfordPets/
│       ├── <images ...>
│       └── split.json
│
├── features/
│   ├── DTD/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   │
│   └── OxfordPets/
│       ├── train/
│       ├── val/
│       └── test/
│
├── configs/
├── scripts/
├── src/
└── results/
```

Split definitions stay **with the corresponding dataset**. No separate
top-level `splits/` directory is required.

`configs/datasets.yaml` is the single source of truth for raw-data and
feature locations:

```yaml
default_split: test

datasets:
  DTD:
    root: ./data/DTD
    split_type: csv_files
    splits:
      train: ./data/DTD/train.csv
      val: ./data/DTD/val.csv
      test: ./data/DTD/test.csv
    feature_root: ./features/DTD

  OxfordPets:
    root: ./data/OxfordPets
    split_type: json_split
    split_file: ./data/OxfordPets/split.json
    feature_root: ./features/OxfordPets
```

For example, extracting the test split automatically writes to:

```text
features/DTD/test/
features/OxfordPets/test/
```

while keeping the original feature filenames such as:

```text
test_dinov2_base_cls.pt
test_dinov2_base_mean.pt
```

### Reproducible episode sampling

The experiment seed is explicitly recorded in `configs/default.yaml`:

```yaml
reproducibility:
  seed: 0
```

The runner initializes Python, NumPy, and PyTorch RNGs from this value before
each shot/outlier experimental condition. This preserves the current
aligned experiment behavior.

To reproduce an existing run, keep the same:

- `reproducibility.seed`;
- dataset contents and split files;
- extracted feature files;
- shot/outlier grid;
- backbone order and selected methods;
- code version and relevant software environment.

A one-off seed can be supplied without editing YAML:

```bash
python run_experiments.py \
    --seed 0 \
    ...
```

Each condition directory also receives:

```text
resolved_config.yaml
```

which records the actual seed, episode parameters, dataset feature paths,
method presets, backbone selection, device, and number of trials used for
that run.


---

## 2. Installation

Python 3.10 or later is recommended.

```bash
git clone <YOUR_REPOSITORY_URL>
cd RPADDLE

python -m venv .venv
```

Linux / macOS:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For full experiments, a CUDA-enabled PyTorch installation is recommended.

---

## 3. Dataset and split configuration

Dataset locations are centralized in:

```text
configs/datasets.yaml
```

The default split is `test`.

A typical configuration is:

```yaml
default_split: test

datasets:
  DTD:
    root: ./data/DTD
    splits:
      train: ./data/DTD/train.csv
      val: ./data/DTD/val.csv
      test: ./data/DTD/test.csv
    output_dir: ./features/DTD

  OxfordPets:
    root: ./data/OxfordPets
    splits:
      train: ./splits/OxfordPets/train.csv
      val: ./splits/OxfordPets/val.csv
      test: ./splits/OxfordPets/test.csv
    output_dir: ./features/OxfordPets
```

### Split-file format

The current CSV split loader expects **two columns without a header**:

```text
<label>,<filename>
```

For example:

```csv
banded,b0123.jpg
banded,b0456.jpg
blotchy,b0789.jpg
```

The loader searches for each image in common layouts such as:

```text
<root>/<label>/<filename>
<root>/<label>/images/<filename>
<root>/images/<filename>
<root>/<filename>
```

This allows one dataset root to be shared by train, validation, and test
splits without moving images into separate directories.

### Inspect configured datasets

```bash
python scripts/extract_features.py --list-datasets
```

The command prints each dataset root, train/val/test split file, output
directory, and the configured default split.

---


## Split-file formats

The feature extractor supports the two split conventions used by the
project.

### Separate CSV files

Configure:

```yaml
DTD:
  root: ./data/DTD
  split_type: csv_files
  splits:
    train: ./data/DTD/train.csv
    val: ./data/DTD/val.csv
    test: ./data/DTD/test.csv
  csv:
    header: auto
    path_col: filename
    label_col: label
  output_dir: ./features/DTD
```

Both of these CSV layouts are accepted.

Original two-column no-header format:

```text
banded,b0123.jpg
banded,b0456.jpg
blotchy,b0789.jpg
```

Header-based format:

```text
label,filename
banded,b0123.jpg
banded,b0456.jpg
```

`header: auto` detects the format automatically.

### One JSON split file

Configure:

```yaml
OxfordPets:
  root: ./data/OxfordPets
  split_type: json_split
  split_file: ./data/OxfordPets/split.json
  output_dir: ./features/OxfordPets
```

The JSON file contains all splits:

```json
{
  "train": [
    ["images/a.jpg", 0, "class_a"]
  ],
  "val": [
    ["images/b.jpg", 1, "class_b"]
  ],
  "test": [
    ["images/c.jpg", 0, "class_a"]
  ]
}
```

This is the split-list representation used by the original generic
feature-extraction implementation. Dictionary samples such as

```json
{"filename": "images/a.jpg", "label": "class_a"}
```

are also accepted.

In both cases, select the actual split in exactly the same way:

```bash
python scripts/extract_features.py \
    --datasets DTD OxfordPets \
    --split test \
    --models paper
```

The extractor resolves each dataset's split mechanism independently.


---

## 4. Backbone and feature-representation registry

The paper uses **16 fixed feature representations** generated from
**12 pretrained models**.

| Family | Models | Pooling | Representations |
|---|---|---|---:|
| DeiT | Tiny, Small | CLS + mean | 4 |
| DINOv2 | Small, Base | CLS + mean | 4 |
| ResNet | 18, 34, 50 | GAP | 3 |
| ConvNeXt | Tiny, Small, Base | GAP | 3 |
| Swin | Tiny, Small | mean | 2 |
| **Total** | **12 models** |  | **16** |

The canonical paper representations are:

```text
test_deit_tiny_cls
test_deit_tiny_mean
test_deit_small_cls
test_deit_small_mean

test_dinov2_small_cls
test_dinov2_small_mean
test_dinov2_base_cls
test_dinov2_base_mean

test_resnet18_gap
test_resnet34_gap
test_resnet50_gap

test_convnext_tiny_gap
test_convnext_small_gap
test_convnext_base_gap

test_swin_tiny_mean
test_swin_small_mean
```

The prefix depends on the selected split. For example:

```text
train_dinov2_base_cls.pt
val_dinov2_base_cls.pt
test_dinov2_base_cls.pt
```

`deit_base` is retained as an optional extractor but is not part of the
paper's 16-representation protocol.

Inspect available models:

```bash
python scripts/extract_features.py --list-models
```

Inspect the canonical paper representations:

```bash
python scripts/extract_features.py --list-paper-representations
```

---

## 5. Feature extraction

Feature-extraction defaults are stored in:

```text
configs/features.yaml
```

They control settings such as:

```yaml
model_set: paper
models: null
batch_size: 64
num_workers: 4
device: cuda
normalize: true
overwrite: false
```

Dataset paths and split files are intentionally kept in
`configs/datasets.yaml`, not in `features.yaml`.

### Extract one dataset

Extract the default `test` split of DTD using the paper feature set:

```bash
python scripts/extract_features.py \
    --datasets DTD \
    --models paper
```

Extract OxfordPets:

```bash
python scripts/extract_features.py \
    --datasets OxfordPets \
    --models paper
```

### Extract multiple datasets in one command

The extractor can process several datasets sequentially:

```bash
python scripts/extract_features.py \
    --datasets DTD OxfordPets \
    --models paper
```

Because `default_split: test`, the command above extracts the test split
for both datasets.

If `--datasets` is omitted, all datasets defined in
`configs/datasets.yaml` are processed:

```bash
python scripts/extract_features.py \
    --models paper
```

Each dataset keeps its own configured output directory.

### Select another split

Extract validation features:

```bash
python scripts/extract_features.py \
    --datasets DTD OxfordPets \
    --split val \
    --models paper
```

Extract training features:

```bash
python scripts/extract_features.py \
    --datasets DTD OxfordPets \
    --split train \
    --models paper
```

### Extract only selected models

For a quick validation with DINOv2-Base:

```bash
python scripts/extract_features.py \
    --datasets DTD \
    --models dinov2_base
```

This produces:

```text
test_dinov2_base_cls.pt
test_dinov2_base_mean.pt
```

### Runtime overrides

```bash
python scripts/extract_features.py \
    --datasets DTD OxfordPets \
    --models paper \
    --batch-size 128 \
    --num-workers 8 \
    --device cuda:0
```

### Single-dataset path overrides

For one selected dataset, paths can be overridden without editing YAML:

```bash
python scripts/extract_features.py \
    --datasets DTD \
    --dataset-path /data/DTD \
    --split-file /data/splits/dtd_test.csv \
    --output-dir ./temporary_dtd_features \
    --models dinov2_base
```

`--dataset-path`, `--split-file`, and `--output-dir` are intentionally
restricted to single-dataset extraction because applying one path override
to several datasets would be ambiguous.

### Existing feature files

Existing outputs are skipped by default.

To force regeneration:

```bash
python scripts/extract_features.py \
    --datasets DTD \
    --models paper \
    --overwrite
```

---

## 6. Method naming

Repository names follow the manuscript convention.

| Repository name | Meaning |
|---|---|
| `rpaddle` | Main RPADDLE setting, beta = 1.5 |
| `rpaddle_beta` | beta = 2.0 counterpart |
| `rpaddle_fixed_scale` | beta = 1.5 with fixed latent scale |
| `rpaddle_identity` | identity precision |
| `rpaddle_diagonal` | diagonal precision |
| `rpaddle_trace_class` | class-wise trace shrinkage |
| `rpaddle_trace_global` | global trace shrinkage |
| `oslo` | OSLO baseline |

Ablations share the same parameterized implementation whenever possible.
Their hyperparameter presets are defined in:

```text
configs/default.yaml
```

Inspect all configured methods:

```bash
python run_experiments.py --list-methods
```

---

## 7. Few-shot experiment runner

The main experiment defaults and method presets are stored in:

```text
configs/default.yaml
```

Run-specific choices are normally supplied from the command line.

### Inspect configured datasets

```bash
python run_experiments.py --list-datasets
```

### Inspect available feature files

```bash
python run_experiments.py --list-backbones
```

### Quick real-data validation

Before running the full paper grid, validate one representation and a few
episodes:

```bash
python run_experiments.py \
    --datasets DTD \
    --shots 5 \
    --outliers 0 5 \
    --trials 2 \
    --methods paddle oslo rpaddle \
    --backbones test_dinov2_base_cls
```

### Full experimental grid

```bash
python run_experiments.py \
    --datasets DTD OxfordPets \
    --shots 5 10 15 \
    --outliers 0 5 10 15 \
    --trials 100 \
    --methods tim alpha_tim ici paddle oslo rpaddle \
    --backbones paper \
    --output-root ./supplementary_results
```

The runner automatically creates one directory per shot/outlier
condition:

```text
supplementary_results/
├── test_different_methods_N_eff_0outliers_5shots/
├── test_different_methods_N_eff_5outliers_5shots/
├── test_different_methods_N_eff_10outliers_5shots/
├── test_different_methods_N_eff_15outliers_5shots/
├── ...
└── test_different_methods_N_eff_15outliers_15shots/
```

Within each condition, all compared methods receive the same sampled
episode, preserving the pairing required for the later statistical
analysis.

### Main CLI overrides

```text
--datasets
--shots
--outliers
--trials
--methods
--backbones
--device
--seed
--n-way
--n-eff
--n-query
--output-root
```

The standard method output is:

```text
accuracy, AUROC, AUPR, runtime
```

---

## 8. Paper-result aggregation

Aggregation defaults are stored in:

```text
configs/aggregation.yaml
```

Run:

```bash
python scripts/aggregate_results.py \
    --parent-dir ./supplementary_results \
    --output-dir ./results/paper \
    --shots 5 10 15 \
    --outliers 0 5 10 15 \
    --exclude-backbones dinov3 \
    --fixed-backbone test_dinov2_base_cls
```

The aggregation pipeline produces files such as:

```text
combined_results_raw.csv
combined_results_filtered.csv
backbone_exclusion_summary.csv

table1_per_backbone.csv
table1_summary_long.csv
table1_summary_wide.csv
table1_fixed_backbone.csv
table1_paired_comparison.csv

table2_open_set_long.csv
table2_open_set_wide.csv

outlier_analysis.csv
backbone_summary.csv
backbone_shot_summary.csv
aggregation_summary.csv
```

The paper-wide standard deviation in Table 1 is computed across retained
feature representations after averaging trials and contamination levels
at the required level.

---

## 9. Paired bootstrap analysis

Paired-bootstrap defaults are stored in:

```text
configs/paired_analysis.yaml
```

The paper-default reference method is:

```text
rpaddle
```

Run:

```bash
python scripts/paired_analysis.py \
    --csv-path ./results/paper/combined_results_filtered.csv \
    --reference-method rpaddle \
    --compare-with tim paddle oslo \
    --mode after_outlier_average \
    --accuracy-outliers 0 5 10 15 \
    --detection-outliers 5 10 15 \
    --bootstrap 10000 \
    --confidence 0.95
```

### `after_outlier_average`

This is the paper-default mode.

For each metric:

1. average the configured outlier levels within each trial;
2. retain common trials shared by both compared methods;
3. compute paired differences for each backbone;
4. compute per-backbone paired bootstrap confidence intervals;
5. for the overall summary, average backbone differences within each
   trial;
6. bootstrap the resulting common trial-level differences.

This preserves the 100 common episodes as the statistical pairing unit
instead of treating `backbone x trial` observations as independent.

For Accuracy, the default contamination levels are:

```text
0, 5, 10, 15
```

For AUROC and AUPR:

```text
5, 10, 15
```

because the no-outlier condition does not define an open-set detection
task.

---

# 10. Real end-to-end example

This section shows the complete workflow for reproducing a real
DTD + OxfordPets experiment from images to final statistical tables.

## Step 1 — Prepare dataset configuration

Edit only the permanent dataset paths in:

```text
configs/datasets.yaml
```

For example:

```yaml
default_split: test

datasets:
  DTD:
    root: /datasets/DTD
    splits:
      train: /datasets/splits/DTD/train.csv
      val: /datasets/splits/DTD/val.csv
      test: /datasets/splits/DTD/test.csv
    output_dir: ./features/DTD

  OxfordPets:
    root: /datasets/OxfordPets
    splits:
      train: /datasets/splits/OxfordPets/train.csv
      val: /datasets/splits/OxfordPets/val.csv
      test: /datasets/splits/OxfordPets/test.csv
    output_dir: ./features/OxfordPets
```

Verify:

```bash
python scripts/extract_features.py --list-datasets
```

## Step 2 — Extract test features for both datasets

Extract the exact paper feature set:

```bash
python scripts/extract_features.py \
    --datasets DTD OxfordPets \
    --split test \
    --models paper \
    --batch-size 64 \
    --device cuda:0
```

Expected outputs include:

```text
extracted_dtd_features/
├── test_deit_tiny_cls.pt
├── test_deit_tiny_mean.pt
├── ...
└── test_swin_small_mean.pt

extracted_OxfordPets_features/
├── test_deit_tiny_cls.pt
├── test_deit_tiny_mean.pt
├── ...
└── test_swin_small_mean.pt
```

Verify what is available:

```bash
python run_experiments.py --list-backbones
```

## Step 3 — Run a small real-data sanity check

Before launching the full grid:

```bash
python run_experiments.py \
    --datasets DTD OxfordPets \
    --shots 5 \
    --outliers 0 5 \
    --trials 3 \
    --methods paddle oslo rpaddle \
    --backbones test_dinov2_base_cls \
    --device cuda:0 \
    --output-root ./sanity_results
```

Check that the generated CSV files contain reasonable Accuracy, AUROC,
AUPR, and runtime values.

## Step 4 — Run the full paper grid

```bash
python run_experiments.py \
    --datasets DTD OxfordPets \
    --shots 5 10 15 \
    --outliers 0 5 10 15 \
    --trials 100 \
    --methods tim alpha_tim ici paddle oslo rpaddle \
    --backbones paper \
    --device cuda:0 \
    --seed 0 \
    --output-root ./supplementary_results
```

This generates the complete:

```text
2 datasets
x 16 feature representations
x 3 shot settings
x 4 contamination levels
x 100 common episodes
```

evaluation grid for the selected methods.

## Step 5 — Aggregate paper tables

```bash
python scripts/aggregate_results.py \
    --parent-dir ./supplementary_results \
    --output-dir ./results/paper \
    --shots 5 10 15 \
    --outliers 0 5 10 15 \
    --exclude-backbones dinov3 \
    --fixed-backbone test_dinov2_base_cls
```

The main combined file for later statistics is:

```text
results/paper/combined_results_filtered.csv
```

## Step 6 — Run paired bootstrap analysis

```bash
python scripts/paired_analysis.py \
    --csv-path ./results/paper/combined_results_filtered.csv \
    --output-dir ./results/paper/paired_bootstrap \
    --reference-method rpaddle \
    --compare-with tim paddle oslo \
    --mode after_outlier_average \
    --accuracy-outliers 0 5 10 15 \
    --detection-outliers 5 10 15 \
    --bootstrap 10000 \
    --confidence 0.95 \
    --random-state 42
```

The resulting CSVs contain per-backbone and overall paired bootstrap
statistics over the common episodes.

The complete real pipeline is therefore:

```text
raw images
    |
    v
configs/datasets.yaml
    |
    v
scripts/extract_features.py
    |
    v
test_*.pt features
    |
    v
run_experiments.py
    |
    v
per-trial CSV results
    |
    v
scripts/aggregate_results.py
    |
    v
paper tables + combined_results_filtered.csv
    |
    v
scripts/paired_analysis.py
    |
    v
paired bootstrap confidence intervals
```

---

## 11. Smoke test

A synthetic end-to-end smoke test is provided:

```bash
python scripts/test_full_pipeline.py
```

It validates:

- repository imports;
- method registration;
- YAML defaults plus CLI overrides;
- dataset selection;
- shot/outlier grid execution;
- method and backbone filtering;
- common-episode experiment execution;
- per-trial CSV generation;
- aggregation;
- paired bootstrap.

The smoke test does not download Hugging Face checkpoints. Real feature
extraction requires network access or locally cached pretrained models.

To keep the generated temporary workspace:

```bash
python scripts/test_full_pipeline.py --keep
```

---

## 12. Reproducibility notes

For the paper experiments:

- use the same sampled episode for all compared methods;
- preserve the trial index across methods;
- keep feature-representation names unchanged;
- use the canonical paper representation set for reported results;
- exclude DINOv3 from final paper aggregation when following the current
  manuscript protocol;
- use outlier as the positive class for open-set AUROC/AUPR;
- use `combined_results_filtered.csv` as the default paired-bootstrap
  input after final backbone filtering;
- do not treat backbone x trial observations as independent bootstrap
  samples.

---

## 13. Adding a new dataset

Add a new entry to:

```text
configs/datasets.yaml
```

For example:

```yaml
datasets:
  NewDataset:
    root: /data/NewDataset
    splits:
      train: /data/splits/new_train.csv
      val: /data/splits/new_val.csv
      test: /data/splits/new_test.csv
    output_dir: ./extracted_newdataset_features
```

Then extract features directly:

```bash
python scripts/extract_features.py \
    --datasets NewDataset \
    --models paper
```

---

## 14. Adding a new backbone

Add the Hugging Face model ID and supported pooling mode to:

```text
src/features/models.py
```

If it belongs to the paper protocol, explicitly add it to the paper model
registry. Otherwise keep it as an optional model.

---

## 15. Adding a new method

1. implement it under `src/methods/`;
2. export it from `src/methods/__init__.py`;
3. register it in `src/runner.py`;
4. add a preset to `configs/default.yaml`.

Prefer one parameterized implementation plus YAML presets over duplicating
the same method into many nearly identical Python functions.

---

## 16. Large files and Git

The repository intentionally excludes:

```text
datasets
raw images
precomputed .pt features
checkpoints
large raw experiment outputs
```

through `.gitignore`.

Compact paper-ready outputs under:

```text
results/paper/
```

may be committed when desired.

---

## Citation

Citation information will be added after the ICASSP 2027 manuscript
metadata is finalized.


See `ALIGNMENT_AUDIT.md` for behavior-preservation details.
