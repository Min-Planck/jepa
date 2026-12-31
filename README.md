# JEPA-ETC

Encrypted Traffic Classification (ETC) benchmark comparing I-JEPA (`jepa`) against an untrained ViT (`vit_randinit`), YaTC (`yatc`), ET-BERT (`et_bert`), Random Forest, and Label Spreading on frozen 5-fold splits.

- Experimental protocol: [docs/Experiment_Setup.pdf](docs/Experiment_Setup.pdf)
- Codebase reading guide (Vietnamese): [docs/Huong_Dan_Doc_Code.pdf](docs/Huong_Dan_Doc_Code.pdf)

## Installation

Requires Python 3.11+.

### Local (Windows PowerShell with `uv`)

```powershell
uv venv .venv --python 3.11
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
```

Run commands directly via `.venv\Scripts\python.exe main.py ...` (or activate with `.venv\Scripts\Activate.ps1` and run `jepa-etc ...`).

### Google Colab / Remote GPU

Install `tokenizers<1.0` and install the package with `--no-deps` so pip keeps Colab's pre-installed GPU PyTorch build while still resolving `hatchling` cleanly in its build environment:

```bash
git clone <repo-url> jepa && cd jepa
!pip install -q "tokenizers>=0.19,<1.0"
!pip install -q -e . --no-deps
```

`python main.py ...` also auto-adds `src/` to `sys.path`, so running `!python main.py run-all` directly works after installing `tokenizers<1.0` even without an editable install.

Mount Google Drive in Colab and write the manifest, checkpoints, and summaries directly to Drive using `--feather`, `--manifest`, and `--output-dir` so runs survive session resets:

```python
from google.colab import drive

drive.mount("/content/drive")
```

```bash
python main.py prepare-splits --config configs/data.yaml --feather /content/drive/MyDrive/jepa/flows.feather --manifest /content/drive/MyDrive/jepa/outputs/manifests/splits.json
python main.py pretrain --method jepa --config configs/jepa.yaml --fold all --device cuda --feather /content/drive/MyDrive/jepa/flows.feather --manifest /content/drive/MyDrive/jepa/outputs/manifests/splits.json --output-dir /content/drive/MyDrive/jepa/outputs/jepa
python main.py evaluate --method jepa --config configs/jepa.yaml --fold all --device cuda --feather /content/drive/MyDrive/jepa/flows.feather --manifest /content/drive/MyDrive/jepa/outputs/manifests/splits.json --output-dir /content/drive/MyDrive/jepa/outputs/jepa
```

## Dataset Format (`.feather`)

Default path: `data/flows.feather` (configured in [configs/data.yaml](configs/data.yaml) or overridden with `--feather`). Multiple `.feather` files can be combined before splitting by passing multiple paths (`--feather f1.feather f2.feather f3.feather`), a directory (`--feather data/`), or a YAML list for `feather_path` in [configs/data.yaml](configs/data.yaml).

| Requirement | Default / Rule |
| --- | --- |
| Flow ID column | `flow_id` (`flow_id_col`); non-null, non-bool, integer-valued (or integer-convertible finite values). |
| Label column | `Label` (`label_col`); non-null, non-bool, integer-valued (or integer-convertible finite values). |
| Byte columns | Exactly `bytes_per_packet` (`256`) additional columns with numeric values in `[0, 255]`. When loading multiple files, byte column names and order must match. Infinities raise an error; `NaN` is replaced with `0`. |
| Flow shaping | Rows are grouped by `flow_id` within each file. Each flow keeps the first `packets_per_flow` (`20`) packets and zero-pads shorter flows to `(20, 256)` (`uint8`). |
| Multi-file IDs | For a single file, original `flow_id` values are preserved. For multiple files, paths are sorted canonically by filename so explicit file lists match directory mode regardless of argument order, and each file's grouped valid flows receive deterministic globally unique IDs (`0..N_valid-1`, excluding dropped inconsistent `flow_id` groups) so repeated `flow_id` values across files stay distinct before byte-level deduplication. |
| Deduplication | `flow_id` groups with inconsistent labels are dropped. Across flows, exact duplicate packet tensors with the same label keep the first occurrence (sorted by `flow_id`); conflicting labels drop all copies. |

`prepare-splits` saves a deterministic BLAKE2b `dataset_hash` in `splits.json`. Subsequent commands validate this hash and reject mismatched datasets or checkpoints.

## Running the Pipeline

Invoke the CLI via `python main.py <command>` (Windows PowerShell: `.venv\Scripts\python.exe main.py <command>`) or `jepa-etc <command>` when the environment is activated.

### Run Full Pipeline (`run-all`)

Toggle algorithms (`classical`, `vit_randinit`, `jepa`, `yatc`, `et_bert`) via `enabled: true/false` in [configs/experiment.yaml](configs/experiment.yaml):

```yaml
data_config: "configs/data.yaml"
output_dir: "outputs/experiment"
fold: "all"
device: "auto"
resume: true

algorithms:
  classical:
    enabled: true
    config: "configs/classical.yaml"
  vit_randinit:
    enabled: true
    config: "configs/jepa.yaml"
  jepa:
    enabled: true
    config: "configs/jepa.yaml"
  yatc:
    enabled: true
    config: "configs/yatc.yaml"
  et_bert:
    enabled: true
    config: "configs/et_bert.yaml"
```

```powershell
.venv\Scripts\python.exe main.py run-all --config configs/experiment.yaml
```

Override defaults from the CLI as needed (for example, on Colab/Drive or for a quick smoke test):

```bash
python main.py run-all --config configs/experiment.yaml --feather data/f1.feather data/f2.feather --fold 0 --epochs 1 --device cuda --output-dir /content/drive/MyDrive/jepa/outputs/experiment
```

With `resume: true` (the default), `run-all` validates and reuses an existing `splits.json` manifest (`{output_dir}/splits.json` unless `--manifest` or `manifest_path` is set) and skips SSL pre-training for folds whose checkpoint already exists and matches `(method, fold_id, dataset_hash)`. Pass `--no-resume` to regenerate splits and retrain all requested folds. Each enabled algorithm writes to `{output_dir}/{algorithm}/` (so `jepa` and `vit_randinit` stay isolated even when sharing `configs/jepa.yaml`), and `run-all` writes combined summaries to `{output_dir}/all_methods_summary.json` and `{output_dir}/all_methods_summary.csv` and prints a Markdown table to stdout.

### 1. Freeze Fold Splits

```powershell
.venv\Scripts\python.exe main.py prepare-splits --config configs/data.yaml
```

Generates 5-fold stratified splits (`80%` train / `20%` test) grouped by `flow_id`, with `finetune_ratios: [0.01, 0.05, 0.10, 0.20]` and `n_draws: 3` stratified draws per ratio strictly inside each fold's train split.

### 2. Evaluate Classical Baselines

```powershell
.venv\Scripts\python.exe main.py evaluate --method classical --config configs/classical.yaml --fold all
```

### 3. Pre-train SSL Models

Pre-training runs strictly on each fold's train split (`D_unlabel`). For `et_bert`, the BPE tokenizer is also fitted only on the fold's train split.

```powershell
.venv\Scripts\python.exe main.py pretrain --method jepa --config configs/jepa.yaml --fold all --device auto
.venv\Scripts\python.exe main.py pretrain --method yatc --config configs/yatc.yaml --fold all --device auto
.venv\Scripts\python.exe main.py pretrain --method et_bert --config configs/et_bert.yaml --fold all --device auto
```

Use `--epochs N` for short smoke tests or `--fold 0` / `--fold 0,1` to run a subset of folds.

### 4. Evaluate Frozen Representations

`evaluate` loads each fold's checkpoint from `output_dir` (or `--output-dir`), plus `et_bert_fold{k}_tokenizer.json` for `et_bert`. `vit_randinit` requires no pre-training checkpoint and evaluates an untrained `JEPAModel` using `configs/jepa.yaml`.

```powershell
.venv\Scripts\python.exe main.py evaluate --method jepa --config configs/jepa.yaml --fold all --device auto
.venv\Scripts\python.exe main.py evaluate --method vit_randinit --config configs/jepa.yaml --fold all --device auto
.venv\Scripts\python.exe main.py evaluate --method yatc --config configs/yatc.yaml --fold all --device auto
.venv\Scripts\python.exe main.py evaluate --method et_bert --config configs/et_bert.yaml --fold all --device auto
```

### 5. Export Splits for Upstream Parity Checks (Optional)

```powershell
.venv\Scripts\python.exe main.py export-upstream --config configs/data.yaml --fold 0 --format et_bert_tsv --out-dir outputs/upstream_export
.venv\Scripts\python.exe main.py export-upstream --config configs/data.yaml --fold 0 --format yatc_mfr --out-dir outputs/upstream_export
```

### CLI Reference

| Subcommand | Flags and Defaults |
| --- | --- |
| `prepare-splits` | `--config configs/data.yaml`, `--feather`, `--manifest` |
| `pretrain` | `--method {jepa,yatc,et_bert}` (required), `--config` (required), `--fold all`, `--device auto`, `--feather`, `--manifest`, `--epochs`, `--output-dir` |
| `evaluate` | `--method {classical,jepa,vit_randinit,yatc,et_bert}` (required), `--config` (required), `--fold all`, `--device auto`, `--feather`, `--manifest`, `--output-dir` |
| `export-upstream` | `--config configs/data.yaml`, `--fold 0`, `--format {et_bert_tsv,yatc_mfr}` (required), `--out-dir outputs/upstream_export`, `--feather`, `--manifest` |
| `run-all` | `--config configs/experiment.yaml`, `--feather`, `--manifest`, `--fold`, `--device`, `--epochs`, `--output-dir`, `--no-resume` |

`--fold` on `pretrain`, `evaluate`, and `run-all` accepts a single integer (`0`), a comma-separated list (`0,2`), or `all`. `--device` accepts `auto`, `cpu`, or `cuda` (or any PyTorch device string). On `run-all`, omitted `--fold`, `--device`, and `--output-dir` fall back to `configs/experiment.yaml`; `--no-resume` forces `resume=False`.

## Outputs and Metrics

| Step | Output Path | Contents |
| --- | --- | --- |
| `prepare-splits` | `outputs/manifests/splits.json` | Dedup counts, `dataset_hash`, fold indices, and fine-tune draw indices (override via `--manifest`). |
| `pretrain --method jepa` | `{output_dir}/jepa_fold{k}.pt` | Model `state_dict`, config, `input_shape`, `dataset_hash`, and per-epoch `history`. |
| `pretrain --method jepa` | `{output_dir}/jepa_fold{k}_history.json` | Per-epoch loss and collapse diagnostics on up to 256 train-fold flows. |
| `pretrain --method yatc` | `{output_dir}/yatc_fold{k}.pt` | Model `state_dict`, config, `input_shape`, `dataset_hash`, and per-epoch `history`. |
| `pretrain --method et_bert` | `{output_dir}/et_bert_fold{k}.pt` | Model `state_dict`, config, `tokenizer_filename`, `vocab_size`, `special_ids`, `dataset_hash`, and `history`. |
| `pretrain --method et_bert` | `{output_dir}/et_bert_fold{k}_tokenizer.json` | Train-fold-only bi-gram hex BPE tokenizer. |
| `evaluate` (`--fold all`) | `{output_dir}/{method}_records.json`, `{output_dir}/{method}_summary.json` | Per-(fold, ratio, draw, probe) records and aggregated summaries. |
| `evaluate` (subset folds) | `{output_dir}/{method}_fold_{slug}_records.json`, `{output_dir}/{method}_fold_{slug}_summary.json` | Same schema, where `{slug}` joins selected folds with `_` (e.g., `0` or `0_2`). |
| `export-upstream` | `{out_dir}/fold{k}_et_bert_tsv/{train,test}_dataset.tsv` | TSV with header `label\ttext_a` for upstream ET-BERT. |
| `export-upstream` | `{out_dir}/fold{k}_yatc_mfr/{train,test}_mfr.npz` | Compressed `.npz` with `grids` (`(N, 1, 40, 40)` `float32`), `labels`, and `flow_ids`. |
| `run-all` | `{output_dir}/splits.json` | Frozen fold manifest (override via `--manifest` or `manifest_path` in `configs/experiment.yaml`). |
| `run-all` | `{output_dir}/{algorithm}/` | Per-algorithm checkpoints, records, and summary JSON files. |
| `run-all` | `{output_dir}/all_methods_summary.{json,csv}` | Combined aggregated summaries across all enabled algorithms (written atomically), plus a Markdown table on stdout. |

Default `output_dir` values match each config: `outputs/jepa`, `outputs/yatc`, `outputs/et_bert`, and `outputs/classical`.

### Classification Metrics

- `*_summary.json` groups runs by `(method, probe, ratio)` and reports `n_runs`, `accuracy_mean`, `accuracy_std`, `macro_f1_mean`, and `macro_f1_std` (population std, `ddof=0`).
- **All-class (3-class)** scores evaluate over every test label present in `D_test`.
- **QUIC-only (`Label 1 vs 2`)** scores (`quic_accuracy_mean`, `quic_accuracy_std`, `quic_macro_f1_mean`, `quic_macro_f1_std`) restrict evaluation to test samples whose ground-truth label is in `quic_labels` (`[1, 2]` in [configs/data.yaml](configs/data.yaml)).
- `evaluate --method classical` writes `classical_summary.json` containing rows for both `random_forest` and `label_spreading` with `probe: "direct"`.
- `evaluate --method jepa` queries the frozen EMA target encoder (no `[CLS]` token) with `nearest_centroid`, `linear`, and `attentive` probes.

### Collapse Diagnostics

Collapse metrics are logged per epoch in `jepa_fold{k}_history.json` and per fold on test-split embeddings in `*_records.json` (for `jepa`, `vit_randinit`, `yatc`, and `et_bert`). They are not aggregated into `*_summary.json`.

| Metric | Meaning | Collapse Signal |
| --- | --- | --- |
| `embed_std_mean` | Mean per-dimension standard deviation across flow embeddings. | Approaches `0`. |
| `embed_std_min` | Minimum per-dimension standard deviation. | Approaches `0` (dead dimension). |
| `effective_rank` | RankMe entropy-based effective rank from centered embedding singular values. | Approaches `1.0`. |
| `cosine_sim_mean` | Mean off-diagonal pairwise cosine similarity (up to 512 sampled flows). | Approaches `1.0`. |

## Key Config Toggles

Configs live in [configs/data.yaml](configs/data.yaml), [configs/jepa.yaml](configs/jepa.yaml), [configs/yatc.yaml](configs/yatc.yaml), [configs/et_bert.yaml](configs/et_bert.yaml), and [configs/classical.yaml](configs/classical.yaml).

| Config Key | File(s) | Default | Options and Notes |
| --- | --- | --- | --- |
| `masking.strategy` | `jepa.yaml` | `"multi_block"` | `"multi_block"` (I-JEPA random block targets) or `"packet_block"` (contiguous packet rows; supports `target_packets_per_block`, default `3`). |
| `training.sigreg_weight` | `jepa.yaml` | `0.0` | Weight on sliced isotropic Gaussian Epps-Pulley regularizer (LeJEPA SIGReg) applied to mean-pooled context embeddings when `> 0.0`. |
| `encoder.type` | `jepa.yaml` | `"vit"` | `"vit"` (no `[CLS]`) or `"cnn_lstm"` (per-packet Conv1d + LSTM; supports `lstm_layers: 2`, `bidirectional: true`; requires `eval.linear_last_n_layers: 1`). |
| `input_layout` | `jepa.yaml`, `yatc.yaml` | `"flow_20x256"` | `"flow_20x256"` (`(1, 20, 256)`) or `"mfr_40x40"` (first 5 packets x up to 320 bytes, zero-padded and reshaped to `(1, 40, 40)`). With `"mfr_40x40"`, set `patch_size` to divide `(40, 40)` (e.g., `[4, 4]`), because `[1, 16]` does not divide `40`. |
| `feature_mode` | `classical.yaml` | `"lengths"` | `"lengths"` (inferred packet lengths), `"raw_bytes"` (flattened bytes normalized to `[0, 1]`), or `"lengths_and_bytes"`. |

## Tests and Lint

```powershell
.venv\Scripts\pytest.exe
.venv\Scripts\ruff.exe check .
.venv\Scripts\ruff.exe format --check .
```
