from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from jepa_etc.data.adapters import (
    BigramBPETokenizer,
    extract_classical_features,
    to_flow_grid,
)
from jepa_etc.data.loader import load_feather_flows
from jepa_etc.data.splits import validate_manifest_invariants
from jepa_etc.eval.collapse import compute_collapse_metrics
from jepa_etc.eval.metrics import aggregate_run_records, compute_eval_score, compute_quic_score
from jepa_etc.eval.probes import (
    fit_predict_attentive_probe,
    fit_predict_linear_probe,
    fit_predict_nearest_centroid,
)
from jepa_etc.models.classical import fit_predict_label_spreading, fit_predict_random_forest
from jepa_etc.models.et_bert import build_etbert_from_config
from jepa_etc.models.jepa.model import build_jepa_from_config
from jepa_etc.models.yatc import build_yatc_from_config
from jepa_etc.runners.config_utils import (
    load_yaml_config,
    parse_fold_selection,
    resolve_device,
    set_seed,
)
from jepa_etc.types import CollapseMetrics, FoldManifest, RunRecord


@torch.no_grad()
def _extract_grid_tokens(
    model,
    grids: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
    last_n_layers: int = 1,
) -> torch.Tensor:
    model.eval()
    chunks: list[torch.Tensor] = []
    for start in range(0, grids.shape[0], batch_size):
        batch = grids[start : start + batch_size].to(device)
        chunks.append(model.encode_features(batch, last_n_layers=last_n_layers).cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def _extract_etbert_tokens(
    model,
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
    last_n_layers: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    chunks: list[torch.Tensor] = []
    ids_t = torch.from_numpy(input_ids).long()
    mask_t = torch.from_numpy(attention_mask).long()
    for start in range(0, ids_t.shape[0], batch_size):
        b_ids = ids_t[start : start + batch_size].to(device)
        b_mask = mask_t[start : start + batch_size].to(device)
        chunks.append(model.encode_features((b_ids, b_mask), last_n_layers=last_n_layers).cpu())
    return torch.cat(chunks, dim=0), mask_t


def _resolve_tokenizer_path(out_dir: Path, filename: str) -> Path:
    if not isinstance(filename, str) or not filename or Path(filename).name != filename:
        raise ValueError(f"Invalid tokenizer filename in checkpoint: {filename!r}")
    out_root = out_dir.resolve()
    candidate = (out_root / filename).resolve()
    if not candidate.is_relative_to(out_root) or candidate == out_root:
        raise ValueError(f"Tokenizer path escapes output directory: {filename!r}")
    if not candidate.is_file():
        raise FileNotFoundError(f"Tokenizer file not found in {out_root}: {filename!r}")
    return candidate


def _validate_checkpoint_provenance(
    ckpt: dict,
    *,
    method: str,
    fold_id: int,
    dataset_hash: str,
    input_shape: list[int] | None = None,
) -> None:
    if ckpt.get("method") != method:
        raise ValueError(
            f"Checkpoint method mismatch: expected {method!r}, got {ckpt.get('method')!r}"
        )
    raw_fold = ckpt.get("fold_id")
    if isinstance(raw_fold, bool) or not isinstance(raw_fold, int) or raw_fold != fold_id:
        raise ValueError(f"Checkpoint fold_id mismatch: expected {fold_id}, got {raw_fold!r}")
    if ckpt.get("dataset_hash") != dataset_hash:
        raise ValueError(
            f"Checkpoint dataset_hash mismatch: expected {dataset_hash!r}, "
            f"got {ckpt.get('dataset_hash')!r}"
        )
    if input_shape is not None and list(ckpt.get("input_shape", [])) != input_shape:
        raise ValueError(
            f"Checkpoint input_shape mismatch: expected {input_shape}, "
            f"got {ckpt.get('input_shape')!r}"
        )


def _evaluate_frozen_tokens(
    method: str,
    fold_id: int,
    train_indices: list[int],
    test_indices: list[int],
    finetune_draws: dict[str, list[list[int]]],
    all_labels: np.ndarray,
    train_tokens: torch.Tensor,
    test_tokens: torch.Tensor,
    train_mask: torch.Tensor | None,
    test_mask: torch.Tensor | None,
    eval_cfg: dict,
    quic_labels: tuple[int, ...],
    collapse: CollapseMetrics | None,
    seed: int,
    device: torch.device | None = None,
) -> list[RunRecord]:
    train_pos = {global_idx: local_idx for local_idx, global_idx in enumerate(train_indices)}
    y_test = all_labels[test_indices]
    probes = eval_cfg.get("probes", ["nearest_centroid", "linear", "attentive"])
    probe_device = device if device is not None else train_tokens.device
    records: list[RunRecord] = []

    for ratio_key, draws in finetune_draws.items():
        ratio = float(ratio_key)
        for draw_id, draw_global_indices in enumerate(draws):
            local_idx = [train_pos[g] for g in draw_global_indices]
            ft_tokens = train_tokens[local_idx]
            ft_mask = train_mask[local_idx] if train_mask is not None else None
            y_ft = all_labels[draw_global_indices]
            run_seed = seed + fold_id * 1000 + draw_id

            for probe_name in probes:
                if probe_name == "nearest_centroid":
                    y_pred = fit_predict_nearest_centroid(
                        ft_tokens, y_ft, test_tokens, ft_mask, test_mask
                    )
                elif probe_name == "linear":
                    y_pred = fit_predict_linear_probe(
                        ft_tokens.to(probe_device),
                        y_ft,
                        test_tokens.to(probe_device),
                        ft_mask.to(probe_device) if ft_mask is not None else None,
                        test_mask.to(probe_device) if test_mask is not None else None,
                        epochs=int(eval_cfg.get("linear_epochs", 50)),
                        lr=float(eval_cfg.get("linear_lr", 0.01)),
                        seed=run_seed,
                    )
                elif probe_name == "attentive":
                    y_pred = fit_predict_attentive_probe(
                        ft_tokens.to(probe_device),
                        y_ft,
                        test_tokens.to(probe_device),
                        ft_mask.to(probe_device) if ft_mask is not None else None,
                        test_mask.to(probe_device) if test_mask is not None else None,
                        epochs=int(eval_cfg.get("attentive_epochs", 50)),
                        lr=float(eval_cfg.get("attentive_lr", 0.003)),
                        seed=run_seed,
                    )
                else:
                    raise ValueError(f"Unsupported probe: {probe_name}")

                records.append(
                    RunRecord(
                        method=method,
                        probe=probe_name,
                        fold_id=fold_id,
                        ratio=ratio,
                        draw_id=draw_id,
                        all_classes=compute_eval_score(y_test, y_pred),
                        quic_only=compute_quic_score(y_test, y_pred, quic_labels=quic_labels),
                        collapse=collapse,
                    )
                )
    return records


def run_evaluate(
    method: str,
    config_path: str | Path,
    fold_arg: str = "all",
    device_arg: str = "auto",
    feather_override: str | Path | Sequence[str | Path] | None = None,
    manifest_override: str | None = None,
    output_dir_override: str | None = None,
    data_config_override: str | Path | None = None,
) -> tuple[list[RunRecord], list[dict]]:
    cfg = load_yaml_config(config_path)
    data_cfg_path = data_config_override if data_config_override is not None else cfg["data_config"]
    data_cfg = load_yaml_config(data_cfg_path)
    feather_path = feather_override if feather_override is not None else data_cfg["feather_path"]
    manifest_path = manifest_override or data_cfg["manifest_path"]
    quic_labels = tuple(int(x) for x in data_cfg.get("quic_labels", [1, 2]))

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

    device = resolve_device(device_arg)
    out_dir = Path(output_dir_override or cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    selected_folds = parse_fold_selection(fold_arg, manifest.n_folds)
    seed = int(cfg.get("seed", 42))

    all_records: list[RunRecord] = []

    for fold_id in selected_folds:
        set_seed(seed + fold_id)
        fold = manifest.folds[fold_id]

        if method == "classical":
            feats = extract_classical_features(
                dataset.packets, feature_mode=cfg.get("feature_mode", "lengths")
            )
            x_test = feats[fold.test_indices]
            y_test = dataset.labels[fold.test_indices]
            rf_cfg = cfg["random_forest"]
            ls_cfg = cfg["label_spreading"]

            for ratio_key, draws in fold.finetune_draws.items():
                ratio = float(ratio_key)
                for draw_id, draw_indices in enumerate(draws):
                    draw_set = set(draw_indices)
                    unlabel_indices = [i for i in fold.train_indices if i not in draw_set]

                    rf_pred = fit_predict_random_forest(
                        feats[draw_indices],
                        dataset.labels[draw_indices],
                        x_test,
                        n_estimators=int(rf_cfg.get("n_estimators", 300)),
                        seed=seed + fold_id * 100 + draw_id,
                        n_jobs=int(rf_cfg.get("n_jobs", -1)),
                    )
                    all_records.append(
                        RunRecord(
                            method="random_forest",
                            probe="direct",
                            fold_id=fold_id,
                            ratio=ratio,
                            draw_id=draw_id,
                            all_classes=compute_eval_score(y_test, rf_pred),
                            quic_only=compute_quic_score(y_test, rf_pred, quic_labels=quic_labels),
                        )
                    )

                    ls_pred = fit_predict_label_spreading(
                        feats[draw_indices],
                        dataset.labels[draw_indices],
                        feats[unlabel_indices],
                        x_test,
                        kernel=str(ls_cfg.get("kernel", "knn")),
                        n_neighbors=int(ls_cfg.get("n_neighbors", 10)),
                        max_iter=int(ls_cfg.get("max_iter", 30)),
                    )
                    all_records.append(
                        RunRecord(
                            method="label_spreading",
                            probe="direct",
                            fold_id=fold_id,
                            ratio=ratio,
                            draw_id=draw_id,
                            all_classes=compute_eval_score(y_test, ls_pred),
                            quic_only=compute_quic_score(y_test, ls_pred, quic_labels=quic_labels),
                        )
                    )
            continue

        eval_cfg = cfg.get("eval", {})
        last_n = int(eval_cfg.get("linear_last_n_layers", 1))

        if method in ("jepa", "vit_randinit"):
            layout = cfg.get("input_layout", "flow_20x256")
            train_grids = torch.from_numpy(
                to_flow_grid(dataset.packets[fold.train_indices], layout=layout)
            )
            test_grids = torch.from_numpy(
                to_flow_grid(dataset.packets[fold.test_indices], layout=layout)
            )
            _, _, h, w = train_grids.shape
            model = build_jepa_from_config(cfg, input_height=h, input_width=w).to(device)
            if method == "jepa":
                ckpt = torch.load(
                    out_dir / f"jepa_fold{fold_id}.pt", map_location=device, weights_only=True
                )
                _validate_checkpoint_provenance(
                    ckpt,
                    method="jepa",
                    fold_id=fold_id,
                    dataset_hash=manifest.dataset_hash,
                    input_shape=[h, w],
                )
                model.load_state_dict(ckpt["state_dict"])

            train_tokens = _extract_grid_tokens(model, train_grids, device, last_n_layers=last_n)
            test_tokens = _extract_grid_tokens(model, test_grids, device, last_n_layers=last_n)
            collapse = compute_collapse_metrics(test_tokens)
            all_records.extend(
                _evaluate_frozen_tokens(
                    method=method,
                    fold_id=fold_id,
                    train_indices=fold.train_indices,
                    test_indices=fold.test_indices,
                    finetune_draws=fold.finetune_draws,
                    all_labels=dataset.labels,
                    train_tokens=train_tokens,
                    test_tokens=test_tokens,
                    train_mask=None,
                    test_mask=None,
                    eval_cfg=eval_cfg,
                    quic_labels=quic_labels,
                    collapse=collapse,
                    seed=seed,
                    device=device,
                )
            )

        elif method == "yatc":
            layout = cfg.get("input_layout", "flow_20x256")
            train_grids = torch.from_numpy(
                to_flow_grid(dataset.packets[fold.train_indices], layout=layout)
            )
            test_grids = torch.from_numpy(
                to_flow_grid(dataset.packets[fold.test_indices], layout=layout)
            )
            _, _, h, w = train_grids.shape
            model = build_yatc_from_config(cfg, input_height=h, input_width=w).to(device)
            ckpt = torch.load(
                out_dir / f"yatc_fold{fold_id}.pt", map_location=device, weights_only=True
            )
            _validate_checkpoint_provenance(
                ckpt,
                method="yatc",
                fold_id=fold_id,
                dataset_hash=manifest.dataset_hash,
                input_shape=[h, w],
            )
            model.load_state_dict(ckpt["state_dict"])

            train_tokens = _extract_grid_tokens(model, train_grids, device, last_n_layers=last_n)
            test_tokens = _extract_grid_tokens(model, test_grids, device, last_n_layers=last_n)
            collapse = compute_collapse_metrics(test_tokens)
            all_records.extend(
                _evaluate_frozen_tokens(
                    method="yatc",
                    fold_id=fold_id,
                    train_indices=fold.train_indices,
                    test_indices=fold.test_indices,
                    finetune_draws=fold.finetune_draws,
                    all_labels=dataset.labels,
                    train_tokens=train_tokens,
                    test_tokens=test_tokens,
                    train_mask=None,
                    test_mask=None,
                    eval_cfg=eval_cfg,
                    quic_labels=quic_labels,
                    collapse=collapse,
                    seed=seed,
                    device=device,
                )
            )

        elif method == "et_bert":
            ckpt = torch.load(
                out_dir / f"et_bert_fold{fold_id}.pt", map_location=device, weights_only=True
            )
            _validate_checkpoint_provenance(
                ckpt,
                method="et_bert",
                fold_id=fold_id,
                dataset_hash=manifest.dataset_hash,
            )
            tok_path = _resolve_tokenizer_path(out_dir, ckpt.get("tokenizer_filename"))
            tokenizer = BigramBPETokenizer.load(tok_path)
            special = ckpt["special_ids"]
            model = build_etbert_from_config(
                cfg,
                vocab_size=int(ckpt["vocab_size"]),
                pad_id=special["pad_id"],
                cls_id=special["cls_id"],
                sep_id=special["sep_id"],
                mask_id=special["mask_id"],
            ).to(device)
            model.load_state_dict(ckpt["state_dict"])

            max_len = int(cfg["tokenizer"].get("max_seq_len", 512))
            tr_ids, tr_mask = tokenizer.encode_flows(
                dataset.packets[fold.train_indices], max_seq_len=max_len
            )
            te_ids, te_mask = tokenizer.encode_flows(
                dataset.packets[fold.test_indices], max_seq_len=max_len
            )
            train_tokens, train_mask_t = _extract_etbert_tokens(
                model, tr_ids, tr_mask, device, last_n_layers=last_n
            )
            test_tokens, test_mask_t = _extract_etbert_tokens(
                model, te_ids, te_mask, device, last_n_layers=last_n
            )
            collapse = compute_collapse_metrics(test_tokens, token_mask=test_mask_t)
            all_records.extend(
                _evaluate_frozen_tokens(
                    method="et_bert",
                    fold_id=fold_id,
                    train_indices=fold.train_indices,
                    test_indices=fold.test_indices,
                    finetune_draws=fold.finetune_draws,
                    all_labels=dataset.labels,
                    train_tokens=train_tokens,
                    test_tokens=test_tokens,
                    train_mask=train_mask_t,
                    test_mask=test_mask_t,
                    eval_cfg=eval_cfg,
                    quic_labels=quic_labels,
                    collapse=collapse,
                    seed=seed,
                    device=device,
                )
            )
        else:
            raise ValueError(f"Unsupported evaluate method: {method}")

    summary = aggregate_run_records(all_records)
    if fold_arg == "all":
        stem = method
    else:
        slug = "_".join(str(f) for f in selected_folds)
        stem = f"{method}_fold_{slug}"
    (out_dir / f"{stem}_records.json").write_text(
        json.dumps([asdict(r) for r in all_records], indent=2), encoding="utf-8"
    )
    (out_dir / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for row in summary:
        quic_part = ""
        if "quic_macro_f1_mean" in row:
            quic_part = (
                f" | quic_f1={row['quic_macro_f1_mean']:.4f}+/-{row['quic_macro_f1_std']:.4f}"
            )
        print(
            f"[{row['method']} | {row['probe']} | ratio={row['ratio']:.2f}] "
            f"acc={row['accuracy_mean']:.4f}+/-{row['accuracy_std']:.4f} "
            f"macro_f1={row['macro_f1_mean']:.4f}+/-{row['macro_f1_std']:.4f}{quic_part}",
            flush=True,
        )
    return all_records, summary
