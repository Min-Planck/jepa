from __future__ import annotations

import csv
import io
import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

import torch

from jepa_etc.data.loader import load_feather_flows
from jepa_etc.data.splits import validate_manifest_invariants
from jepa_etc.runners.config_utils import load_yaml_config, parse_fold_selection, resolve_device
from jepa_etc.runners.evaluate import (
    _resolve_tokenizer_path,
    _validate_checkpoint_provenance,
    run_evaluate,
)
from jepa_etc.runners.prepare_splits import run_prepare_splits
from jepa_etc.runners.pretrain import run_pretrain
from jepa_etc.types import FoldManifest

ALGORITHM_ORDER: tuple[str, ...] = ("classical", "vit_randinit", "jepa", "yatc", "et_bert")
SSL_METHODS: frozenset[str] = frozenset({"jepa", "yatc", "et_bert"})
_PRETRAIN_CONFIG_FIELDS: tuple[str, ...] = (
    "seed",
    "input_layout",
    "patch_size",
    "encoder",
    "predictor",
    "masking",
    "model",
    "tokenizer",
    "training",
)

_BASE_CSV_COLUMNS: tuple[str, ...] = (
    "method",
    "probe",
    "ratio",
    "n_runs",
    "accuracy_mean",
    "accuracy_std",
    "macro_f1_mean",
    "macro_f1_std",
)
_QUIC_CSV_COLUMNS: tuple[str, ...] = (
    "quic_accuracy_mean",
    "quic_accuracy_std",
    "quic_macro_f1_mean",
    "quic_macro_f1_std",
)


def _parse_experiment_config(exp_cfg: dict) -> tuple[list[tuple[str, str]], bool]:
    resume = exp_cfg.get("resume", True)
    if not isinstance(resume, bool):
        raise ValueError(f"resume must be a boolean, got {resume!r}")

    algorithms = exp_cfg.get("algorithms")
    if not isinstance(algorithms, dict):
        raise ValueError("algorithms must be a mapping in experiment config")

    unknown = [name for name in algorithms if name not in ALGORITHM_ORDER]
    if unknown:
        raise ValueError(f"Unknown algorithm(s) in experiment config: {unknown}")

    for name, entry in algorithms.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Algorithm entry '{name}' must be a mapping")
        enabled = entry.get("enabled")
        if not isinstance(enabled, bool):
            raise ValueError(
                f"Algorithm '{name}' field 'enabled' must be a boolean, got {enabled!r}"
            )
        cfg_path = entry.get("config")
        if not isinstance(cfg_path, str) or not cfg_path.strip():
            raise ValueError(
                f"Algorithm '{name}' field 'config' must be a non-empty string, got {cfg_path!r}"
            )

    selected = [
        (name, algorithms[name]["config"])
        for name in ALGORITHM_ORDER
        if name in algorithms and algorithms[name]["enabled"]
    ]
    if not selected:
        raise ValueError("No algorithms enabled in experiment config")

    return selected, resume


def _format_summary_csv(summary: list[dict]) -> str:
    fieldnames = list(_BASE_CSV_COLUMNS)
    if any(k in row for row in summary for k in _QUIC_CSV_COLUMNS):
        fieldnames.extend(_QUIC_CSV_COLUMNS)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(summary)
    return buf.getvalue()


def _write_summaries_atomic(out_root: Path, summary: list[dict]) -> tuple[Path, Path]:
    json_content = json.dumps(summary, indent=2, allow_nan=False)
    csv_content = _format_summary_csv(summary)
    json_path = out_root / "all_methods_summary.json"
    csv_path = out_root / "all_methods_summary.csv"
    out_root.mkdir(parents=True, exist_ok=True)
    tmp_files: list[Path] = []
    try:
        for target_path, content in ((json_path, json_content), (csv_path, csv_content)):
            with tempfile.NamedTemporaryFile(
                dir=out_root,
                prefix=f".{target_path.name}.",
                suffix=".tmp",
                delete=False,
                mode="w",
                encoding="utf-8",
                newline="",
            ) as fh:
                tmp_path = Path(fh.name)
                tmp_files.append(tmp_path)
                fh.write(content)
                fh.flush()
                os.fsync(fh.fileno())
        os.replace(tmp_files[0], json_path)
        os.replace(tmp_files[1], csv_path)
    except Exception:
        for tmp_path in tmp_files:
            if tmp_path.exists():
                tmp_path.unlink()
        raise
    return json_path, csv_path


def _format_markdown_table(summary: list[dict]) -> str:
    has_quic = any("quic_macro_f1_mean" in row for row in summary)
    headers = ["method", "probe", "ratio", "n_runs", "accuracy", "macro_f1"]
    if has_quic:
        headers.extend(["quic_accuracy", "quic_macro_f1"])
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in summary:
        cells = [
            str(row["method"]),
            str(row["probe"]),
            f"{row['ratio']:.2f}",
            str(row["n_runs"]),
            f"{row['accuracy_mean']:.4f} +/- {row['accuracy_std']:.4f}",
            f"{row['macro_f1_mean']:.4f} +/- {row['macro_f1_std']:.4f}",
        ]
        if has_quic:
            if "quic_accuracy_mean" in row and "quic_macro_f1_mean" in row:
                cells.extend(
                    [
                        f"{row['quic_accuracy_mean']:.4f} +/- {row['quic_accuracy_std']:.4f}",
                        f"{row['quic_macro_f1_mean']:.4f} +/- {row['quic_macro_f1_std']:.4f}",
                    ]
                )
            else:
                cells.extend(["n/a", "n/a"])
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _expected_input_shape(algo_cfg: dict, data_cfg: dict) -> list[int]:
    layout = algo_cfg.get("input_layout", "flow_20x256")
    if layout == "mfr_40x40":
        return [40, 40]
    if layout == "flow_20x256":
        return [
            int(data_cfg.get("packets_per_flow", 20)),
            int(data_cfg.get("bytes_per_packet", 256)),
        ]
    raise ValueError(f"Unsupported input layout: {layout}")


def _validate_manifest_params(manifest: FoldManifest, manifest_path: Path, data_cfg: dict) -> None:
    expected_n_folds = int(data_cfg.get("n_folds", 5))
    expected_ratios = [float(r) for r in data_cfg.get("finetune_ratios", [0.01, 0.05, 0.10, 0.20])]
    expected_n_draws = int(data_cfg.get("n_draws", 3))
    expected_seed = int(data_cfg.get("seed", 42))

    mismatches: list[str] = []
    if manifest.n_folds != expected_n_folds:
        mismatches.append(f"n_folds ({manifest.n_folds} != {expected_n_folds})")
    if manifest.ratios != expected_ratios:
        mismatches.append(f"finetune_ratios ({manifest.ratios} != {expected_ratios})")
    if manifest.n_draws != expected_n_draws:
        mismatches.append(f"n_draws ({manifest.n_draws} != {expected_n_draws})")
    if manifest.seed != expected_seed:
        mismatches.append(f"seed ({manifest.seed} != {expected_seed})")
    if mismatches:
        raise ValueError(
            f"Resumed manifest {manifest_path} does not match data config: "
            f"{', '.join(mismatches)}; pass --no-resume or a different --manifest"
        )


def _find_missing_ssl_folds(
    algo_name: str,
    algo_out_dir: Path,
    selected_folds: list[int],
    dataset_hash: str,
    *,
    algo_cfg: dict,
    data_cfg: dict,
    epochs_override: int | None,
) -> list[int]:
    expected_input_shape = (
        None if algo_name == "et_bert" else _expected_input_shape(algo_cfg, data_cfg)
    )
    effective_cfg = (
        algo_cfg
        if epochs_override is None
        else {**algo_cfg, "training": {**algo_cfg["training"], "epochs": epochs_override}}
    )
    missing: list[int] = []
    for fid in selected_folds:
        ckpt_path = algo_out_dir / f"{algo_name}_fold{fid}.pt"
        if not ckpt_path.exists():
            missing.append(fid)
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if not isinstance(ckpt, dict):
            raise ValueError(f"Expected dict checkpoint at {ckpt_path}, got {type(ckpt).__name__}")
        _validate_checkpoint_provenance(
            ckpt,
            method=algo_name,
            fold_id=fid,
            dataset_hash=dataset_hash,
            input_shape=expected_input_shape,
        )
        if not isinstance(ckpt.get("state_dict"), dict):
            raise ValueError(f"Checkpoint {ckpt_path} is missing a valid 'state_dict' mapping")
        if algo_name == "et_bert":
            raw_vocab = ckpt.get("vocab_size")
            if isinstance(raw_vocab, bool) or not isinstance(raw_vocab, int):
                raise ValueError(f"Checkpoint {ckpt_path} has invalid 'vocab_size': {raw_vocab!r}")
            if not isinstance(ckpt.get("special_ids"), dict):
                raise ValueError(f"Checkpoint {ckpt_path} is missing a valid 'special_ids' mapping")
            _resolve_tokenizer_path(algo_out_dir, ckpt.get("tokenizer_filename"))

        ckpt_cfg = ckpt.get("config")
        if not isinstance(ckpt_cfg, dict):
            raise ValueError(
                f"Checkpoint {ckpt_path} is missing a valid 'config' mapping; "
                "pass --no-resume or use a different --output-dir"
            )
        mismatched = [
            key for key in _PRETRAIN_CONFIG_FIELDS if effective_cfg.get(key) != ckpt_cfg.get(key)
        ]
        if mismatched:
            raise ValueError(
                f"Checkpoint {ckpt_path} pretrain config mismatch for {mismatched}; "
                "pass --no-resume or use a different --output-dir"
            )
    return missing


def run_all_experiments(
    experiment_config_path: str | Path = "configs/experiment.yaml",
    fold_arg: str | int | None = None,
    device_arg: str | None = None,
    feather_override: str | Path | Sequence[str | Path] | None = None,
    manifest_override: str | None = None,
    epochs_override: int | None = None,
    output_dir_override: str | None = None,
    resume_override: bool | None = None,
) -> list[dict]:
    exp_cfg = load_yaml_config(experiment_config_path)
    enabled_algos, cfg_resume = _parse_experiment_config(exp_cfg)

    if resume_override is not None and not isinstance(resume_override, bool):
        raise ValueError(f"resume must be a boolean, got {resume_override!r}")
    use_resume = cfg_resume if resume_override is None else resume_override

    if epochs_override is not None and (
        isinstance(epochs_override, bool)
        or not isinstance(epochs_override, int)
        or epochs_override < 1
    ):
        raise ValueError(f"epochs must be an integer >= 1, got {epochs_override!r}")

    data_cfg_path = exp_cfg.get("data_config")
    if not isinstance(data_cfg_path, str) or not data_cfg_path.strip():
        raise ValueError(f"data_config must be a non-empty string, got {data_cfg_path!r}")
    data_cfg = load_yaml_config(data_cfg_path)
    if feather_override is not None:
        feather_path = feather_override
    else:
        raw_feather = data_cfg.get("feather_path")
        if not raw_feather or (isinstance(raw_feather, str) and not raw_feather.strip()):
            raise ValueError(f"data_config {data_cfg_path} is missing required 'feather_path'")
        feather_path = raw_feather

    if output_dir_override is not None:
        if not isinstance(output_dir_override, str) or not output_dir_override.strip():
            raise ValueError(f"output_dir must be a non-empty string, got {output_dir_override!r}")
        output_dir = Path(output_dir_override)
    else:
        raw_out = exp_cfg.get("output_dir")
        if not isinstance(raw_out, str) or not raw_out.strip():
            raise ValueError(f"output_dir must be a non-empty string, got {raw_out!r}")
        output_dir = Path(raw_out)

    if manifest_override is not None:
        if not isinstance(manifest_override, str) or not manifest_override.strip():
            raise ValueError(f"manifest_path must be a non-empty string, got {manifest_override!r}")
        manifest_path = Path(manifest_override)
    elif exp_cfg.get("manifest_path") is not None:
        raw_manifest = exp_cfg["manifest_path"]
        if not isinstance(raw_manifest, str) or not raw_manifest.strip():
            raise ValueError(f"manifest_path must be a non-empty string, got {raw_manifest!r}")
        manifest_path = Path(raw_manifest)
    else:
        manifest_path = output_dir / "splits.json"

    raw_fold = fold_arg if fold_arg is not None else exp_cfg.get("fold", "all")
    if isinstance(raw_fold, bool):
        raise ValueError(f"fold must be a non-empty string or integer, got {raw_fold!r}")
    if isinstance(raw_fold, int):
        fold_sel = str(raw_fold)
    elif isinstance(raw_fold, str) and raw_fold.strip():
        fold_sel = raw_fold.strip()
    else:
        raise ValueError(f"fold must be a non-empty string or integer, got {raw_fold!r}")
    selected_folds = parse_fold_selection(fold_sel, int(data_cfg.get("n_folds", 5)))

    raw_device = device_arg if device_arg is not None else exp_cfg.get("device", "auto")
    if not isinstance(raw_device, str) or not raw_device.strip():
        raise ValueError(f"device must be a non-empty string, got {raw_device!r}")
    device_sel = raw_device.strip()
    try:
        resolve_device(device_sel)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"Invalid device selection {device_sel!r}: {exc}") from exc

    algo_configs: dict[str, dict] = {}
    for algo_name, algo_cfg_path in enabled_algos:
        algo_cfg = load_yaml_config(algo_cfg_path)
        if algo_name in SSL_METHODS:
            training = algo_cfg.get("training")
            if not isinstance(training, dict):
                raise ValueError(
                    f"Algorithm '{algo_name}' config {algo_cfg_path} "
                    "must define a 'training' mapping"
                )
            if epochs_override is None:
                raw_epochs = training.get("epochs")
                if (
                    isinstance(raw_epochs, bool)
                    or not isinstance(raw_epochs, int)
                    or raw_epochs < 1
                ):
                    raise ValueError(
                        f"Algorithm '{algo_name}' training.epochs must be an integer >= 1, "
                        f"got {raw_epochs!r}"
                    )
        algo_configs[algo_name] = algo_cfg

    if use_resume and manifest_path.exists():
        dataset, _ = load_feather_flows(
            feather_path=feather_path,
            flow_id_col=data_cfg.get("flow_id_col", "flow_id"),
            label_col=data_cfg.get("label_col", "Label"),
            packets_per_flow=int(data_cfg.get("packets_per_flow", 20)),
            bytes_per_packet=int(data_cfg.get("bytes_per_packet", 256)),
            deduplicate=True,
        )
        manifest = FoldManifest.load(manifest_path)
        validate_manifest_invariants(dataset, manifest)
        _validate_manifest_params(manifest, manifest_path, data_cfg)
        print(
            f"Reusing verified manifest {manifest_path} "
            f"(dataset_hash={manifest.dataset_hash[:12]}...)",
            flush=True,
        )
    else:
        manifest = run_prepare_splits(
            data_config_path=data_cfg_path,
            feather_override=feather_path,
            manifest_override=str(manifest_path),
        )

    combined_summary: list[dict] = []
    for algo_name, algo_cfg_path in enabled_algos:
        print(
            f"=== [run-all] {algo_name} (fold={fold_sel}, device={device_sel}) ===",
            flush=True,
        )
        algo_out_dir = output_dir / algo_name
        if algo_name in SSL_METHODS:
            if use_resume:
                folds_to_train = _find_missing_ssl_folds(
                    algo_name,
                    algo_out_dir,
                    selected_folds,
                    manifest.dataset_hash,
                    algo_cfg=algo_configs[algo_name],
                    data_cfg=data_cfg,
                    epochs_override=epochs_override,
                )
            else:
                folds_to_train = selected_folds

            if folds_to_train:
                run_pretrain(
                    method=algo_name,
                    config_path=algo_cfg_path,
                    fold_arg=",".join(str(fid) for fid in folds_to_train),
                    device_arg=device_sel,
                    feather_override=feather_path,
                    manifest_override=str(manifest_path),
                    epochs_override=epochs_override,
                    output_dir_override=str(algo_out_dir),
                    data_config_override=data_cfg_path,
                )
            else:
                print(
                    f"[{algo_name}] all requested folds {selected_folds} have valid checkpoints; "
                    "skipping pretrain",
                    flush=True,
                )

        _, algo_summary = run_evaluate(
            method=algo_name,
            config_path=algo_cfg_path,
            fold_arg=fold_sel,
            device_arg=device_sel,
            feather_override=feather_path,
            manifest_override=str(manifest_path),
            output_dir_override=str(algo_out_dir),
            data_config_override=data_cfg_path,
        )
        combined_summary.extend(algo_summary)

    _write_summaries_atomic(output_dir, combined_summary)
    print("\n" + _format_markdown_table(combined_summary), flush=True)
    return combined_summary
