from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from jepa_etc.data.adapters import BigramBPETokenizer, to_flow_grid
from jepa_etc.data.loader import load_feather_flows
from jepa_etc.data.splits import validate_manifest_invariants
from jepa_etc.eval.collapse import compute_collapse_metrics
from jepa_etc.models.et_bert import build_etbert_from_config
from jepa_etc.models.jepa.collators import build_mask_collator
from jepa_etc.models.jepa.model import build_jepa_from_config
from jepa_etc.models.yatc import build_yatc_from_config
from jepa_etc.runners.config_utils import (
    load_yaml_config,
    parse_fold_selection,
    resolve_device,
    set_seed,
)
from jepa_etc.training.schedulers import cosine_lr_schedule, linear_schedule
from jepa_etc.types import FoldManifest


class _GridDataset(torch.utils.data.Dataset):
    def __init__(self, grids: torch.Tensor) -> None:
        self.grids = grids

    def __len__(self) -> int:
        return int(self.grids.shape[0])

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.grids[idx]


def _resolve_log_every(train_cfg: dict) -> int:
    raw = train_cfg.get("log_every", 1)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise ValueError(f"training.log_every must be an integer >= 1, got {raw!r}")
    return raw


def _build_adamw_param_groups(named_params, weight_decay: float) -> list[dict]:
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, param in named_params:
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "mask_token" in name.split("."):
            no_decay.append(param)
        else:
            decay.append(param)
    groups: list[dict] = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay, "use_weight_decay": True})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0, "use_weight_decay": False})
    return groups


def _save_checkpoint_atomic(payload: dict, ckpt_path: Path) -> Path:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_name(f"{ckpt_path.name}.tmp")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, ckpt_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return ckpt_path


def _pretrain_jepa_fold(
    train_grids: torch.Tensor,
    cfg: dict,
    fold_id: int,
    device: torch.device,
    out_dir: Path,
    dataset_hash: str,
) -> Path:
    _, _, h, w = train_grids.shape
    model = build_jepa_from_config(cfg, input_height=h, input_width=w).to(device)
    train_cfg = cfg["training"]
    mask_cfg = cfg["masking"]

    collator = build_mask_collator(
        strategy=mask_cfg.get("strategy", "multi_block"),
        grid_h=model.context_encoder.grid_h,
        grid_w=model.context_encoder.grid_w,
        patch_size=model.context_encoder.patch_size,
        cfg=mask_cfg,
        seed=int(cfg.get("seed", 42)) + fold_id,
    )
    batch_size = min(int(train_cfg["batch_size"]), len(train_grids))
    loader = DataLoader(
        _GridDataset(train_grids),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        collate_fn=collator,
    )

    epochs = int(train_cfg["epochs"])
    log_every = _resolve_log_every(train_cfg)
    epoch_w = len(str(epochs))
    total_steps = max(1, epochs * len(loader))
    warmup_steps = int(train_cfg.get("warmup_epochs", 0)) * len(loader)
    base_lr = float(train_cfg["lr"])
    min_lr = float(train_cfg.get("min_lr", 1e-6))
    wd_start = float(train_cfg.get("wd_start", 0.04))
    wd_end = float(train_cfg.get("wd_end", 0.40))
    ema_start = float(train_cfg.get("ema_start", 0.996))
    ema_end = float(train_cfg.get("ema_end", 1.0))
    loss_type = str(train_cfg.get("loss_type", "smooth_l1"))
    sigreg_weight = float(train_cfg.get("sigreg_weight", 0.0))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))

    named_trainable = [
        (f"context_encoder.{n}", p) for n, p in model.context_encoder.named_parameters()
    ] + [(f"predictor.{n}", p) for n, p in model.predictor.named_parameters()]
    trainable = [p for _, p in named_trainable if p.requires_grad]
    optimizer = torch.optim.AdamW(
        _build_adamw_param_groups(named_trainable, weight_decay=wd_start),
        lr=base_lr,
    )

    history: list[dict] = []
    global_step = 0
    diag_count = min(256, len(train_grids))
    diag_gen = torch.Generator().manual_seed(int(cfg.get("seed", 42)) + fold_id)
    diag_idx = torch.randperm(len(train_grids), generator=diag_gen)[:diag_count]
    diag_grids = train_grids[diag_idx].to(device)

    print(
        f"[JEPA fold {fold_id}] starting pretrain | epochs={epochs} samples={len(train_grids)} "
        f"batch_size={batch_size} steps/epoch={len(loader)} device={device}",
        flush=True,
    )
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        model.train()
        loss_sum = 0.0
        pred_loss_sum = 0.0
        sigreg_loss_sum = 0.0
        steps = 0
        last_lr = base_lr
        last_wd = wd_start
        last_ema = ema_start
        for batch in loader:
            lr = cosine_lr_schedule(global_step, total_steps, warmup_steps, base_lr, min_lr)
            wd = linear_schedule(global_step, total_steps, wd_start, wd_end)
            ema = linear_schedule(global_step, total_steps, ema_start, ema_end)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
                if pg.get("use_weight_decay", False):
                    pg["weight_decay"] = wd

            batch_dev = type(batch)(
                grids=batch.grids.to(device),
                context_masks=batch.context_masks.to(device),
                target_masks=[m.to(device) for m in batch.target_masks],
                target_valid_masks=[v.to(device) for v in batch.target_valid_masks],
            )
            optimizer.zero_grad()
            loss, metrics = model.forward_pretrain(
                batch_dev,
                loss_type=loss_type,
                sigreg_weight=sigreg_weight,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss in JEPA fold {fold_id} epoch {epoch + 1} step {steps}"
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
            optimizer.step()
            model.update_ema(ema)

            loss_sum += float(loss.detach().item())
            pred_loss_sum += float(metrics["pred_loss"])
            sigreg_loss_sum += float(metrics["sigreg_loss"])
            last_lr = lr
            last_wd = wd
            last_ema = ema
            steps += 1
            global_step += 1

        model.eval()
        with torch.no_grad():
            feats = model.encode_features(diag_grids)
            collapse = compute_collapse_metrics(feats)
        elapsed = time.perf_counter() - epoch_start
        denom = max(1, steps)
        mean_loss = loss_sum / denom
        mean_pred = pred_loss_sum / denom
        mean_sigreg = sigreg_loss_sum / denom
        epoch_num = epoch + 1
        history.append(
            {
                "epoch": epoch_num,
                "loss": mean_loss,
                "pred_loss": mean_pred,
                "sigreg_loss": mean_sigreg,
                **asdict(collapse),
                "lr": last_lr,
                "wd": last_wd,
                "ema": last_ema,
                "epoch_sec": elapsed,
            }
        )
        if epoch_num == 1 or epoch_num % log_every == 0 or epoch_num == epochs:
            print(
                f"[JEPA fold {fold_id}] epoch {epoch_num:0{epoch_w}d}/{epochs} | "
                f"loss={mean_loss:.4f} (pred={mean_pred:.4f} sigreg={mean_sigreg:.4f}) | "
                f"std={collapse.embed_std_mean:.4f} (min={collapse.embed_std_min:.4f}) "
                f"eff_rank={collapse.effective_rank:.2f} cos={collapse.cosine_sim_mean:.4f} | "
                f"lr={last_lr:.2e} wd={last_wd:.3f} ema={last_ema:.4f} | {elapsed:.1f}s",
                flush=True,
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"jepa_fold{fold_id}.pt"
    _save_checkpoint_atomic(
        {
            "method": "jepa",
            "fold_id": fold_id,
            "dataset_hash": dataset_hash,
            "config": cfg,
            "input_shape": [h, w],
            "state_dict": model.state_dict(),
            "history": history,
        },
        ckpt_path,
    )
    (out_dir / f"jepa_fold{fold_id}_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    last = history[-1]
    print(
        f"[JEPA fold {fold_id}] saved {ckpt_path} | loss={last['loss']:.4f} "
        f"std={last['embed_std_mean']:.4f} eff_rank={last['effective_rank']:.2f}",
        flush=True,
    )
    return ckpt_path


def _pretrain_yatc_fold(
    train_grids: torch.Tensor,
    cfg: dict,
    fold_id: int,
    device: torch.device,
    out_dir: Path,
    dataset_hash: str,
) -> Path:
    _, _, h, w = train_grids.shape
    model = build_yatc_from_config(cfg, input_height=h, input_width=w).to(device)
    train_cfg = cfg["training"]
    batch_size = min(int(train_cfg["batch_size"]), len(train_grids))
    loader = DataLoader(TensorDataset(train_grids), batch_size=batch_size, shuffle=True)

    epochs = int(train_cfg["epochs"])
    log_every = _resolve_log_every(train_cfg)
    epoch_w = len(str(epochs))
    total_steps = max(1, epochs * len(loader))
    warmup_steps = int(train_cfg.get("warmup_epochs", 0)) * len(loader)
    base_lr = float(train_cfg["lr"])
    min_lr = float(train_cfg.get("min_lr", 1e-6))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))

    optimizer = torch.optim.AdamW(
        _build_adamw_param_groups(
            model.named_parameters(),
            weight_decay=float(train_cfg.get("weight_decay", 0.05)),
        ),
        lr=base_lr,
    )

    history: list[dict] = []
    global_step = 0
    print(
        f"[YaTC fold {fold_id}] starting pretrain | epochs={epochs} samples={len(train_grids)} "
        f"batch_size={batch_size} steps/epoch={len(loader)} device={device}",
        flush=True,
    )
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        model.train()
        loss_sum = 0.0
        steps = 0
        last_lr = base_lr
        for (grids,) in loader:
            lr = cosine_lr_schedule(global_step, total_steps, warmup_steps, base_lr, min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            optimizer.zero_grad()
            loss, _ = model.forward_pretrain(grids.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss in YaTC fold {fold_id} epoch {epoch + 1} step {steps}"
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            loss_sum += float(loss.detach().item())
            last_lr = lr
            steps += 1
            global_step += 1
        elapsed = time.perf_counter() - epoch_start
        mean_loss = loss_sum / max(1, steps)
        epoch_num = epoch + 1
        history.append(
            {
                "epoch": epoch_num,
                "loss": mean_loss,
                "lr": last_lr,
                "epoch_sec": elapsed,
            }
        )
        if epoch_num == 1 or epoch_num % log_every == 0 or epoch_num == epochs:
            print(
                f"[YaTC fold {fold_id}] epoch {epoch_num:0{epoch_w}d}/{epochs} | "
                f"loss={mean_loss:.4f} | lr={last_lr:.2e} | {elapsed:.1f}s",
                flush=True,
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"yatc_fold{fold_id}.pt"
    _save_checkpoint_atomic(
        {
            "method": "yatc",
            "fold_id": fold_id,
            "dataset_hash": dataset_hash,
            "config": cfg,
            "input_shape": [h, w],
            "state_dict": model.state_dict(),
            "history": history,
        },
        ckpt_path,
    )
    print(
        f"[YaTC fold {fold_id}] saved {ckpt_path} | loss={history[-1]['loss']:.4f}",
        flush=True,
    )
    return ckpt_path


def _pretrain_etbert_fold(
    train_packets,
    cfg: dict,
    fold_id: int,
    device: torch.device,
    out_dir: Path,
    dataset_hash: str,
) -> Path:
    tok_cfg = cfg["tokenizer"]
    tokenizer = BigramBPETokenizer.fit(
        train_packets,
        vocab_size=int(tok_cfg.get("vocab_size", 65536)),
        min_frequency=int(tok_cfg.get("min_frequency", 2)),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = tokenizer.save(out_dir / f"et_bert_fold{fold_id}_tokenizer.json")

    input_ids, attention_mask = tokenizer.encode_flows(
        train_packets,
        max_seq_len=int(tok_cfg.get("max_seq_len", 512)),
    )
    ids_t = torch.from_numpy(input_ids).long()
    mask_t = torch.from_numpy(attention_mask).long()

    model = build_etbert_from_config(
        cfg,
        vocab_size=tokenizer.vocab_size,
        pad_id=tokenizer.pad_id,
        cls_id=tokenizer.cls_id,
        sep_id=tokenizer.sep_id,
        mask_id=tokenizer.mask_id,
    ).to(device)

    train_cfg = cfg["training"]
    batch_size = min(int(train_cfg["batch_size"]), len(ids_t))
    loader = DataLoader(TensorDataset(ids_t, mask_t), batch_size=batch_size, shuffle=True)

    epochs = int(train_cfg["epochs"])
    log_every = _resolve_log_every(train_cfg)
    epoch_w = len(str(epochs))
    total_steps = max(1, epochs * len(loader))
    warmup_steps = int(train_cfg.get("warmup_epochs", 0)) * len(loader)
    base_lr = float(train_cfg["lr"])
    min_lr = float(train_cfg.get("min_lr", 1e-6))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))

    optimizer = torch.optim.AdamW(
        _build_adamw_param_groups(
            model.named_parameters(),
            weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        ),
        lr=base_lr,
    )

    history: list[dict] = []
    global_step = 0
    print(
        f"[ET-BERT fold {fold_id}] starting pretrain | epochs={epochs} samples={len(ids_t)} "
        f"batch_size={batch_size} steps/epoch={len(loader)} device={device}",
        flush=True,
    )
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        model.train()
        loss_sum = 0.0
        steps = 0
        last_lr = base_lr
        for b_ids, b_mask in loader:
            lr = cosine_lr_schedule(global_step, total_steps, warmup_steps, base_lr, min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            optimizer.zero_grad()
            loss, _ = model.forward_pretrain(b_ids.to(device), b_mask.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss in ET-BERT fold {fold_id} epoch {epoch + 1} step {steps}"
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            loss_sum += float(loss.detach().item())
            last_lr = lr
            steps += 1
            global_step += 1
        elapsed = time.perf_counter() - epoch_start
        mean_loss = loss_sum / max(1, steps)
        epoch_num = epoch + 1
        history.append(
            {
                "epoch": epoch_num,
                "loss": mean_loss,
                "lr": last_lr,
                "epoch_sec": elapsed,
            }
        )
        if epoch_num == 1 or epoch_num % log_every == 0 or epoch_num == epochs:
            print(
                f"[ET-BERT fold {fold_id}] epoch {epoch_num:0{epoch_w}d}/{epochs} | "
                f"loss={mean_loss:.4f} | lr={last_lr:.2e} | {elapsed:.1f}s",
                flush=True,
            )

    ckpt_path = out_dir / f"et_bert_fold{fold_id}.pt"
    _save_checkpoint_atomic(
        {
            "method": "et_bert",
            "fold_id": fold_id,
            "dataset_hash": dataset_hash,
            "config": cfg,
            "tokenizer_filename": tok_path.name,
            "vocab_size": tokenizer.vocab_size,
            "special_ids": {
                "pad_id": tokenizer.pad_id,
                "cls_id": tokenizer.cls_id,
                "sep_id": tokenizer.sep_id,
                "mask_id": tokenizer.mask_id,
            },
            "state_dict": model.state_dict(),
            "history": history,
        },
        ckpt_path,
    )
    print(
        f"[ET-BERT fold {fold_id}] saved {ckpt_path} | loss={history[-1]['loss']:.4f}",
        flush=True,
    )
    return ckpt_path


def run_pretrain(
    method: str,
    config_path: str | Path,
    fold_arg: str = "all",
    device_arg: str = "auto",
    feather_override: str | Path | Sequence[str | Path] | None = None,
    manifest_override: str | None = None,
    epochs_override: int | None = None,
    output_dir_override: str | None = None,
    data_config_override: str | Path | None = None,
) -> list[Path]:
    cfg = load_yaml_config(config_path)
    if epochs_override is not None:
        cfg["training"]["epochs"] = epochs_override
    epochs = int(cfg["training"]["epochs"])
    if epochs < 1:
        raise ValueError(f"training.epochs must be >= 1, got {epochs}")
    _resolve_log_every(cfg["training"])

    data_cfg_path = data_config_override if data_config_override is not None else cfg["data_config"]
    data_cfg = load_yaml_config(data_cfg_path)
    feather_path = feather_override if feather_override is not None else data_cfg["feather_path"]
    manifest_path = manifest_override or data_cfg["manifest_path"]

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
    selected_folds = parse_fold_selection(fold_arg, manifest.n_folds)

    saved: list[Path] = []
    for fold_id in selected_folds:
        set_seed(int(cfg.get("seed", 42)) + fold_id)
        fold = manifest.folds[fold_id]
        train_packets = dataset.packets[fold.train_indices]

        if method == "jepa":
            grids = torch.from_numpy(
                to_flow_grid(train_packets, layout=cfg.get("input_layout", "flow_20x256"))
            )
            saved.append(
                _pretrain_jepa_fold(grids, cfg, fold_id, device, out_dir, manifest.dataset_hash)
            )
        elif method == "yatc":
            grids = torch.from_numpy(
                to_flow_grid(train_packets, layout=cfg.get("input_layout", "flow_20x256"))
            )
            saved.append(
                _pretrain_yatc_fold(grids, cfg, fold_id, device, out_dir, manifest.dataset_hash)
            )
        elif method == "et_bert":
            saved.append(
                _pretrain_etbert_fold(
                    train_packets, cfg, fold_id, device, out_dir, manifest.dataset_hash
                )
            )
        else:
            raise ValueError(f"Unsupported pretrain method: {method}")

    return saved
