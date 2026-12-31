from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from jepa_etc.cli import main as cli_main
from jepa_etc.runners import run_all_experiments
from jepa_etc.runners.config_utils import parse_fold_selection
from jepa_etc.runners.evaluate import _validate_checkpoint_provenance, run_evaluate
from jepa_etc.runners.export_upstream import run_export_upstream
from jepa_etc.runners.pretrain import (
    _build_adamw_param_groups,
    _save_checkpoint_atomic,
    run_pretrain,
)


def _write_synthetic_project(tmp_path: Path, n_per_class: int = 8) -> dict[str, Path]:
    rng = np.random.default_rng(123)
    n_packets = 6
    n_bytes = 32
    cols = [f"b{i}" for i in range(n_bytes)]
    rows = []
    fid = 1
    for lbl in (0, 1, 2):
        for _ in range(n_per_class):
            for p in range(n_packets):
                vals = rng.integers(1, 255, size=n_bytes, dtype=np.uint8)
                vals[0] = np.uint8(lbl * 60 + 10)
                vals[1] = np.uint8(p + 1)
                rows.append(
                    {
                        "flow_id": fid,
                        "Label": lbl,
                        **{c: float(vals[i]) for i, c in enumerate(cols)},
                    }
                )
            fid += 1
    feather_path = tmp_path / "data.feather"
    pd.DataFrame(rows).to_feather(feather_path)

    manifest_path = tmp_path / "manifest.json"
    data_cfg_path = tmp_path / "data.yaml"
    data_cfg_path.write_text(
        yaml.safe_dump(
            {
                "feather_path": str(feather_path),
                "manifest_path": str(manifest_path),
                "flow_id_col": "flow_id",
                "label_col": "Label",
                "packets_per_flow": n_packets,
                "bytes_per_packet": n_bytes,
                "n_folds": 2,
                "finetune_ratios": [0.5],
                "n_draws": 1,
                "quic_labels": [1, 2],
                "seed": 42,
            }
        ),
        encoding="utf-8",
    )

    jepa_cfg_path = tmp_path / "jepa.yaml"
    jepa_cfg_path.write_text(
        yaml.safe_dump(
            {
                "data_config": str(data_cfg_path),
                "output_dir": str(tmp_path / "default_jepa"),
                "seed": 42,
                "input_layout": "flow_20x256",
                "patch_size": [1, 16],
                "encoder": {
                    "type": "vit",
                    "embed_dim": 16,
                    "depth": 2,
                    "num_heads": 4,
                    "mlp_ratio": 2.0,
                },
                "predictor": {"embed_dim": 8, "depth": 1, "num_heads": 4, "mlp_ratio": 2.0},
                "masking": {
                    "strategy": "multi_block",
                    "num_targets": 2,
                    "target_scale": [0.15, 0.2],
                    "target_aspect_ratio": [0.75, 1.5],
                    "context_scale": [0.85, 1.0],
                    "exclude_padding": True,
                },
                "training": {
                    "epochs": 1,
                    "batch_size": 8,
                    "lr": 0.001,
                    "min_lr": 0.0001,
                    "warmup_epochs": 0,
                    "wd_start": 0.04,
                    "wd_end": 0.4,
                    "ema_start": 0.99,
                    "ema_end": 1.0,
                    "loss_type": "smooth_l1",
                    "sigreg_weight": 0.0,
                    "grad_clip": 1.0,
                },
                "eval": {
                    "probes": ["nearest_centroid", "linear", "attentive"],
                    "linear_last_n_layers": 1,
                    "linear_epochs": 2,
                    "linear_lr": 0.01,
                    "attentive_epochs": 2,
                    "attentive_lr": 0.01,
                },
            }
        ),
        encoding="utf-8",
    )

    cnn_cfg = yaml.safe_load(jepa_cfg_path.read_text(encoding="utf-8"))
    cnn_cfg["output_dir"] = str(tmp_path / "default_cnn")
    cnn_cfg["encoder"] = {
        "type": "cnn_lstm",
        "embed_dim": 16,
        "lstm_layers": 1,
        "bidirectional": True,
    }
    cnn_cfg["masking"] = {
        "strategy": "packet_block",
        "num_targets": 1,
        "target_packets_per_block": 2,
    }
    cnn_cfg_path = tmp_path / "jepa_cnn.yaml"
    cnn_cfg_path.write_text(yaml.safe_dump(cnn_cfg), encoding="utf-8")

    yatc_cfg_path = tmp_path / "yatc.yaml"
    yatc_cfg_path.write_text(
        yaml.safe_dump(
            {
                "data_config": str(data_cfg_path),
                "output_dir": str(tmp_path / "default_yatc"),
                "seed": 42,
                "input_layout": "flow_20x256",
                "patch_size": [1, 16],
                "model": {
                    "embed_dim": 16,
                    "depth": 2,
                    "num_heads": 4,
                    "decoder_embed_dim": 8,
                    "decoder_depth": 1,
                    "decoder_num_heads": 4,
                    "mlp_ratio": 2.0,
                    "mask_ratio": 0.5,
                },
                "training": {
                    "epochs": 1,
                    "batch_size": 8,
                    "lr": 0.001,
                    "min_lr": 0.0001,
                    "warmup_epochs": 0,
                    "weight_decay": 0.05,
                    "grad_clip": 1.0,
                },
                "eval": {
                    "probes": ["nearest_centroid", "linear"],
                    "linear_last_n_layers": 1,
                    "linear_epochs": 2,
                    "linear_lr": 0.01,
                },
            }
        ),
        encoding="utf-8",
    )

    et_cfg_path = tmp_path / "et_bert.yaml"
    et_cfg_path.write_text(
        yaml.safe_dump(
            {
                "data_config": str(data_cfg_path),
                "output_dir": str(tmp_path / "default_et"),
                "seed": 42,
                "tokenizer": {"vocab_size": 128, "min_frequency": 1, "max_seq_len": 32},
                "model": {
                    "embed_dim": 16,
                    "depth": 2,
                    "num_heads": 4,
                    "mlp_ratio": 2.0,
                    "mask_prob": 0.15,
                    "use_sbp": False,
                },
                "training": {
                    "epochs": 1,
                    "batch_size": 8,
                    "lr": 0.001,
                    "min_lr": 0.0001,
                    "warmup_epochs": 0,
                    "weight_decay": 0.01,
                    "grad_clip": 1.0,
                },
                "eval": {
                    "probes": ["nearest_centroid", "linear"],
                    "linear_last_n_layers": 1,
                    "linear_epochs": 2,
                    "linear_lr": 0.01,
                },
            }
        ),
        encoding="utf-8",
    )

    cli_main(["prepare-splits", "--config", str(data_cfg_path)])
    return {
        "feather": feather_path,
        "manifest": manifest_path,
        "data_cfg": data_cfg_path,
        "jepa_cfg": jepa_cfg_path,
        "cnn_cfg": cnn_cfg_path,
        "yatc_cfg": yatc_cfg_path,
        "et_cfg": et_cfg_path,
    }


def test_cli_pretrain_evaluate_output_dir_scoping_and_weights_only(tmp_path: Path) -> None:
    paths = _write_synthetic_project(tmp_path)
    jepa_out = tmp_path / "custom_jepa"
    cli_main(
        [
            "pretrain",
            "--method",
            "jepa",
            "--config",
            str(paths["jepa_cfg"]),
            "--fold",
            "0,1",
            "--device",
            "cpu",
            "--output-dir",
            str(jepa_out),
        ]
    )
    assert not (tmp_path / "default_jepa").exists()
    ckpt0 = torch.load(jepa_out / "jepa_fold0.pt", map_location="cpu", weights_only=True)
    assert "dataset_hash" in ckpt0 and len(ckpt0["dataset_hash"]) == 64
    assert not (jepa_out / "jepa_fold0.pt.tmp").exists()

    # Per-fold evaluation writes fold-scoped filenames and does not overwrite prior folds.
    cli_main(
        [
            "evaluate",
            "--method",
            "jepa",
            "--config",
            str(paths["jepa_cfg"]),
            "--fold",
            "0",
            "--device",
            "cpu",
            "--output-dir",
            str(jepa_out),
        ]
    )
    cli_main(
        [
            "evaluate",
            "--method",
            "jepa",
            "--config",
            str(paths["jepa_cfg"]),
            "--fold",
            "1",
            "--device",
            "cpu",
            "--output-dir",
            str(jepa_out),
        ]
    )
    assert (jepa_out / "jepa_fold_0_records.json").is_file()
    assert (jepa_out / "jepa_fold_0_summary.json").is_file()
    assert (jepa_out / "jepa_fold_1_records.json").is_file()
    assert (jepa_out / "jepa_fold_1_summary.json").is_file()
    assert not (jepa_out / "jepa_records.json").exists()

    cli_main(
        [
            "evaluate",
            "--method",
            "jepa",
            "--config",
            str(paths["jepa_cfg"]),
            "--fold",
            "all",
            "--device",
            "cpu",
            "--output-dir",
            str(jepa_out),
        ]
    )
    assert (jepa_out / "jepa_records.json").is_file()
    assert (jepa_out / "jepa_summary.json").is_file()

    # Checkpoint provenance mismatches must fail loudly.
    orig_ckpt = torch.load(jepa_out / "jepa_fold0.pt", map_location="cpu", weights_only=True)
    for field, bad_val, match in [
        ("method", "yatc", "method"),
        ("fold_id", 1, "fold_id"),
        ("dataset_hash", "f" * 64, "dataset_hash"),
        ("input_shape", [20, 256], "input_shape"),
    ]:
        tampered = {**orig_ckpt, field: bad_val}
        torch.save(tampered, jepa_out / "jepa_fold0.pt")
        with pytest.raises(ValueError, match=match):
            run_evaluate(
                "jepa",
                paths["jepa_cfg"],
                fold_arg="0",
                device_arg="cpu",
                output_dir_override=str(jepa_out),
            )
    torch.save(orig_ckpt, jepa_out / "jepa_fold0.pt")


def test_et_bert_portable_tokenizer_and_traversal_blocked(tmp_path: Path) -> None:
    paths = _write_synthetic_project(tmp_path)
    et_out = tmp_path / "et_out"
    run_pretrain(
        "et_bert", paths["et_cfg"], fold_arg="0", device_arg="cpu", output_dir_override=str(et_out)
    )

    ckpt = torch.load(et_out / "et_bert_fold0.pt", map_location="cpu", weights_only=True)
    assert "tokenizer_path" not in ckpt
    assert ckpt["tokenizer_filename"] == "et_bert_fold0_tokenizer.json"

    moved = tmp_path / "et_moved"
    shutil.move(str(et_out), str(moved))
    records, _ = run_evaluate(
        "et_bert", paths["et_cfg"], fold_arg="0", device_arg="cpu", output_dir_override=str(moved)
    )
    assert records
    assert all(r.collapse is not None for r in records)

    # Path traversal and absolute paths in tokenizer_filename must be rejected.
    external = tmp_path / "external_tok.json"
    shutil.copy(moved / "et_bert_fold0_tokenizer.json", external)
    for bad_name in ("../external_tok.json", str(external)):
        bad_ckpt = {**ckpt, "tokenizer_filename": bad_name}
        torch.save(bad_ckpt, moved / "et_bert_fold0.pt")
        with pytest.raises(ValueError, match="tokenizer filename"):
            run_evaluate(
                "et_bert",
                paths["et_cfg"],
                fold_arg="0",
                device_arg="cpu",
                output_dir_override=str(moved),
            )


def test_jepa_cnn_lstm_uses_encoder_patch_size_and_yatc_round_trip(tmp_path: Path) -> None:
    paths = _write_synthetic_project(tmp_path)
    cnn_out = tmp_path / "cnn_out"
    # Config has patch_size=[1, 16] while CNNLSTMEncoder uses (1, 32).
    run_pretrain(
        "jepa", paths["cnn_cfg"], fold_arg="0", device_arg="cpu", output_dir_override=str(cnn_out)
    )
    records, _ = run_evaluate(
        "jepa", paths["cnn_cfg"], fold_arg="0", device_arg="cpu", output_dir_override=str(cnn_out)
    )
    assert records

    yatc_out = tmp_path / "yatc_out"
    run_pretrain(
        "yatc", paths["yatc_cfg"], fold_arg="0", device_arg="cpu", output_dir_override=str(yatc_out)
    )
    yatc_ckpt = torch.load(yatc_out / "yatc_fold0.pt", map_location="cpu", weights_only=True)
    assert "dataset_hash" in yatc_ckpt
    yatc_records, _ = run_evaluate(
        "yatc", paths["yatc_cfg"], fold_arg="0", device_arg="cpu", output_dir_override=str(yatc_out)
    )
    assert yatc_records


def test_validation_guards_atomic_save_nonfinite_loss_and_adamw_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _write_synthetic_project(tmp_path)

    with pytest.raises(ValueError, match="Empty fold selection"):
        parse_fold_selection("", 5)
    with pytest.raises(ValueError, match="Empty fold selection"):
        parse_fold_selection(" , ", 5)

    with pytest.raises(ValueError, match="epochs"):
        run_pretrain("jepa", paths["jepa_cfg"], fold_arg="0", device_arg="cpu", epochs_override=0)

    with pytest.raises(ValueError, match="out of range"):
        run_export_upstream(
            paths["data_cfg"], fold_id=2, export_format="yatc_mfr", out_dir=tmp_path / "exp"
        )
    with pytest.raises(ValueError, match="out of range"):
        run_export_upstream(
            paths["data_cfg"], fold_id=-1, export_format="yatc_mfr", out_dir=tmp_path / "exp"
        )

    # Atomic save cleans up sibling .tmp on error and preserves previous checkpoint.
    ckpt_path = tmp_path / "atomic.pt"
    _save_checkpoint_atomic({"v": 1}, ckpt_path)
    assert json.loads(json.dumps(torch.load(ckpt_path, weights_only=True))) == {"v": 1}

    def _boom(*_args, **_kwargs) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", _boom)
    with pytest.raises(OSError, match="disk full"):
        _save_checkpoint_atomic({"v": 2}, ckpt_path)
    assert not ckpt_path.with_name("atomic.pt.tmp").exists()

    monkeypatch.undo()
    from jepa_etc.models.yatc import YaTCMAE

    def _nan_loss(self, grids, mask_ratio=None):
        del mask_ratio
        return grids.sum() * float("nan"), {"loss": float("nan")}

    monkeypatch.setattr(YaTCMAE, "forward_pretrain", _nan_loss)
    with pytest.raises(FloatingPointError, match="Non-finite loss"):
        run_pretrain(
            "yatc",
            paths["yatc_cfg"],
            fold_arg="0",
            device_arg="cpu",
            output_dir_override=str(tmp_path / "nan_out"),
        )

    # AdamW param groups isolate biases, LayerNorm 1D params, and mask_token.
    class _Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(4, 4)
            self.norm = torch.nn.LayerNorm(4)
            self.mask_token = torch.nn.Parameter(torch.zeros(1, 1, 4))

    tiny = _Tiny()
    groups = _build_adamw_param_groups(tiny.named_parameters(), weight_decay=0.1)
    assert len(groups) == 2
    decay_grp = next(g for g in groups if g["use_weight_decay"])
    nodecay_grp = next(g for g in groups if not g["use_weight_decay"])
    assert decay_grp["weight_decay"] == 0.1
    assert nodecay_grp["weight_decay"] == 0.0
    assert {id(p) for p in decay_grp["params"]} == {id(tiny.linear.weight)}
    assert {id(p) for p in nodecay_grp["params"]} == {
        id(tiny.linear.bias),
        id(tiny.norm.weight),
        id(tiny.norm.bias),
        id(tiny.mask_token),
    }


def test_jepa_diag_grids_samples_beyond_prefix_256(tmp_path: Path) -> None:
    from jepa_etc.runners.pretrain import _pretrain_jepa_fold

    cfg = {
        "seed": 42,
        "patch_size": [1, 16],
        "encoder": {"type": "vit", "embed_dim": 16, "depth": 1, "num_heads": 4, "mlp_ratio": 2.0},
        "predictor": {"embed_dim": 8, "depth": 1, "num_heads": 4, "mlp_ratio": 2.0},
        "masking": {
            "strategy": "multi_block",
            "num_targets": 1,
            "target_scale": [0.15, 0.2],
            "target_aspect_ratio": [0.75, 1.5],
            "context_scale": [0.85, 1.0],
            "exclude_padding": False,
        },
        "training": {"epochs": 1, "batch_size": 260, "lr": 0.001, "grad_clip": 1.0},
    }
    grids = torch.zeros(260, 1, 4, 32)
    grids[256:] = torch.linspace(0.5, 1.0, 4 * 4 * 32).reshape(4, 1, 4, 32)

    out_dir = tmp_path / "diag_out"
    _pretrain_jepa_fold(
        grids, cfg, fold_id=0, device=torch.device("cpu"), out_dir=out_dir, dataset_hash="a" * 64
    )
    history = json.loads((out_dir / "jepa_fold0_history.json").read_text(encoding="utf-8"))
    assert history[0]["embed_std_mean"] > 0.0


def test_cli_multi_feather_end_to_end_prepare_pretrain_evaluate(tmp_path: Path) -> None:
    from jepa_etc.types import FoldManifest

    paths = _write_synthetic_project(tmp_path)
    parts_dir = tmp_path / "parts"
    parts_dir.mkdir()
    rng = np.random.default_rng(7)
    n_packets = 6
    n_bytes = 32
    cols = [f"b{i}" for i in range(n_bytes)]

    feather_files: list[Path] = []
    for part_idx, lbl in enumerate((0, 1, 2)):
        rows = []
        # Reuse identical flow_id=1..8 in every file to verify cross-file isolation.
        for fid in range(1, 9):
            for p in range(n_packets):
                vals = rng.integers(1, 255, size=n_bytes, dtype=np.uint8)
                vals[0] = np.uint8(lbl * 60 + 10)
                vals[1] = np.uint8(p + 1)
                rows.append(
                    {
                        "flow_id": fid,
                        "Label": lbl,
                        **{c: float(vals[i]) for i, c in enumerate(cols)},
                    }
                )
        fp = parts_dir / f"part_{part_idx}.feather"
        pd.DataFrame(rows).to_feather(fp)
        feather_files.append(fp)

    f1, f2, f3 = feather_files
    manifest_list = tmp_path / "manifest_list.json"
    manifest_dir = tmp_path / "manifest_dir.json"
    manifest_yaml = tmp_path / "manifest_yaml.json"
    out_dir = tmp_path / "multi_jepa"

    cli_main(
        [
            "prepare-splits",
            "--config",
            str(paths["data_cfg"]),
            "--feather",
            str(f1),
            str(f2),
            str(f3),
            "--manifest",
            str(manifest_list),
        ]
    )
    m_list = FoldManifest.load(manifest_list)
    assert m_list.n_raw_flows == 24
    assert m_list.n_dedup_flows == 24
    assert m_list.source_path == "; ".join(str(p.resolve()) for p in feather_files)

    cli_main(
        [
            "prepare-splits",
            "--config",
            str(paths["data_cfg"]),
            "--feather",
            str(parts_dir),
            "--manifest",
            str(manifest_dir),
        ]
    )
    m_dir = FoldManifest.load(manifest_dir)
    assert m_dir.dataset_hash == m_list.dataset_hash

    yaml_data_cfg = yaml.safe_load(paths["data_cfg"].read_text(encoding="utf-8"))
    yaml_data_cfg["feather_path"] = [str(p) for p in feather_files]
    yaml_data_cfg["manifest_path"] = str(manifest_yaml)
    multi_data_cfg_path = tmp_path / "data_multi.yaml"
    multi_data_cfg_path.write_text(yaml.safe_dump(yaml_data_cfg), encoding="utf-8")
    cli_main(["prepare-splits", "--config", str(multi_data_cfg_path)])
    m_yaml = FoldManifest.load(manifest_yaml)
    assert m_yaml.dataset_hash == m_list.dataset_hash

    cli_main(
        [
            "pretrain",
            "--method",
            "jepa",
            "--config",
            str(paths["jepa_cfg"]),
            "--fold",
            "0",
            "--device",
            "cpu",
            "--feather",
            str(f1),
            str(f2),
            str(f3),
            "--manifest",
            str(manifest_list),
            "--output-dir",
            str(out_dir),
        ]
    )
    cli_main(
        [
            "evaluate",
            "--method",
            "jepa",
            "--config",
            str(paths["jepa_cfg"]),
            "--fold",
            "0",
            "--device",
            "cpu",
            "--feather",
            str(f1),
            str(f2),
            str(f3),
            "--manifest",
            str(manifest_list),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert (out_dir / "jepa_fold0.pt").is_file()
    assert (out_dir / "jepa_fold_0_records.json").is_file()
    assert (out_dir / "jepa_fold_0_summary.json").is_file()

    manifest_repeated = tmp_path / "manifest_repeated.json"
    cli_main(
        [
            "prepare-splits",
            "--config",
            str(paths["data_cfg"]),
            "--feather",
            str(f1),
            "--feather",
            str(f2),
            "--feather",
            str(f3),
            "--manifest",
            str(manifest_repeated),
        ]
    )
    m_repeated = FoldManifest.load(manifest_repeated)
    assert m_repeated.n_raw_flows == 24
    assert m_repeated.n_dedup_flows == 24
    assert m_repeated.dataset_hash == m_list.dataset_hash
    assert m_repeated.source_path == m_list.source_path


def test_cli_repeated_feather_accumulates_all_subcommands() -> None:
    from jepa_etc.cli import build_parser

    parser = build_parser()
    cases = [
        ["prepare-splits"],
        ["pretrain", "--method", "jepa", "--config", "configs/jepa.yaml"],
        ["evaluate", "--method", "jepa", "--config", "configs/jepa.yaml"],
        ["export-upstream", "--format", "yatc_mfr"],
        ["run-all"],
    ]
    for base in cases:
        args = parser.parse_args(
            [*base, "--feather", "f0.feather", "--feather", "f1.feather", "--feather", "f2.feather"]
        )
        assert args.feather == ["f0.feather", "f1.feather", "f2.feather"]


def _write_experiment_cfg(
    tmp_path: Path,
    paths: dict[str, Path],
    *,
    enabled_map: dict[str, bool] | None = None,
    resume: object = True,
    fold: str = "0",
    device: str = "cpu",
    output_dir: Path | None = None,
    manifest_path: Path | None = None,
) -> Path:
    classical_cfg_path = tmp_path / "classical.yaml"
    if not classical_cfg_path.exists():
        classical_cfg_path.write_text(
            yaml.safe_dump(
                {
                    "data_config": str(paths["data_cfg"]),
                    "output_dir": str(tmp_path / "default_classical"),
                    "seed": 42,
                    "feature_mode": "lengths",
                    "random_forest": {"n_estimators": 5, "n_jobs": 1},
                    "label_spreading": {"kernel": "knn", "n_neighbors": 3, "max_iter": 10},
                }
            ),
            encoding="utf-8",
        )
    flags = {
        "classical": False,
        "vit_randinit": False,
        "jepa": True,
        "yatc": False,
        "et_bert": False,
    }
    if enabled_map is not None:
        flags.update(enabled_map)
    cfg_map = {
        "classical": str(classical_cfg_path),
        "vit_randinit": str(paths["jepa_cfg"]),
        "jepa": str(paths["jepa_cfg"]),
        "yatc": str(paths["yatc_cfg"]),
        "et_bert": str(paths["et_cfg"]),
    }
    payload: dict = {
        "data_config": str(paths["data_cfg"]),
        "output_dir": str(output_dir or (tmp_path / "exp_out")),
        "fold": fold,
        "device": device,
        "resume": resume,
        "algorithms": {name: {"enabled": flags[name], "config": cfg_map[name]} for name in cfg_map},
    }
    if manifest_path is not None:
        payload["manifest_path"] = str(manifest_path)
    exp_cfg_path = tmp_path / "experiment.yaml"
    exp_cfg_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return exp_cfg_path


def test_run_all_selective_execution_and_summary_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = _write_synthetic_project(tmp_path)
    out_dir = tmp_path / "exp_selective"
    exp_cfg = _write_experiment_cfg(
        tmp_path,
        paths,
        enabled_map={
            "classical": True,
            "vit_randinit": True,
            "jepa": True,
            "yatc": False,
            "et_bert": False,
        },
        fold="0",
        output_dir=out_dir,
    )

    summary = run_all_experiments(exp_cfg)
    stdout = capsys.readouterr().out

    assert (out_dir / "splits.json").is_file()
    assert (out_dir / "classical" / "classical_fold_0_summary.json").is_file()
    assert (out_dir / "vit_randinit" / "vit_randinit_fold_0_summary.json").is_file()
    assert (out_dir / "jepa" / "jepa_fold0.pt").is_file()
    assert (out_dir / "jepa" / "jepa_fold_0_summary.json").is_file()
    assert not (out_dir / "yatc").exists()
    assert not (out_dir / "et_bert").exists()

    methods = {row["method"] for row in summary}
    assert methods == {"random_forest", "label_spreading", "vit_randinit", "jepa"}

    json_summary = json.loads((out_dir / "all_methods_summary.json").read_text(encoding="utf-8"))
    assert json_summary == summary
    assert not (out_dir / "all_methods_summary.json.tmp").exists()

    with (out_dir / "all_methods_summary.csv").open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == [
            "method",
            "probe",
            "ratio",
            "n_runs",
            "accuracy_mean",
            "accuracy_std",
            "macro_f1_mean",
            "macro_f1_std",
            "quic_accuracy_mean",
            "quic_accuracy_std",
            "quic_macro_f1_mean",
            "quic_macro_f1_std",
        ]
        csv_rows = list(reader)
    assert len(csv_rows) == len(summary)
    assert {r["method"] for r in csv_rows} == methods
    assert not (out_dir / "all_methods_summary.csv.tmp").exists()

    assert "| method | probe | ratio | n_runs | accuracy | macro_f1 |" in stdout
    assert "| jepa |" in stdout
    assert "| vit_randinit |" in stdout
    assert "=== [run-all] classical (fold=0, device=cpu) ===" in stdout
    assert "=== [run-all] vit_randinit (fold=0, device=cpu) ===" in stdout
    assert "=== [run-all] jepa (fold=0, device=cpu) ===" in stdout


def test_run_all_resume_reuses_manifest_and_checkpoints_and_rejects_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import jepa_etc.runners.run_all as run_all_mod

    paths = _write_synthetic_project(tmp_path)
    out_dir = tmp_path / "exp_resume"
    exp_cfg = _write_experiment_cfg(
        tmp_path,
        paths,
        enabled_map={"jepa": True},
        fold="0",
        resume=True,
        output_dir=out_dir,
    )

    run_all_experiments(exp_cfg)
    manifest_path = out_dir / "splits.json"
    ckpt0_path = out_dir / "jepa" / "jepa_fold0.pt"
    manifest_mtime = manifest_path.stat().st_mtime_ns
    ckpt0_mtime = ckpt0_path.stat().st_mtime_ns

    pretrain_calls: list[str] = []
    prepare_calls: list[str] = []
    real_pretrain = run_all_mod.run_pretrain
    real_prepare = run_all_mod.run_prepare_splits

    def _spy_pretrain(*args, **kwargs):
        pretrain_calls.append(kwargs["fold_arg"])
        return real_pretrain(*args, **kwargs)

    def _spy_prepare(*args, **kwargs):
        prepare_calls.append(str(kwargs.get("manifest_override")))
        return real_prepare(*args, **kwargs)

    monkeypatch.setattr(run_all_mod, "run_pretrain", _spy_pretrain)
    monkeypatch.setattr(run_all_mod, "run_prepare_splits", _spy_prepare)

    # Full cache hit: skips both prepare-splits and pretrain.
    run_all_experiments(exp_cfg)
    assert prepare_calls == []
    assert pretrain_calls == []
    assert manifest_path.stat().st_mtime_ns == manifest_mtime
    assert ckpt0_path.stat().st_mtime_ns == ckpt0_mtime

    # Partial resume: fold 0 cached, only fold 1 is pretrained.
    run_all_experiments(exp_cfg, fold_arg="0,1")
    assert prepare_calls == []
    assert pretrain_calls == ["1"]
    assert ckpt0_path.stat().st_mtime_ns == ckpt0_mtime
    assert (out_dir / "jepa" / "jepa_fold1.pt").is_file()

    # Mismatched checkpoint provenance fails loudly on resume.
    orig_ckpt = torch.load(ckpt0_path, map_location="cpu", weights_only=True)
    for field, bad_val, match in [
        ("method", "yatc", "method"),
        ("fold_id", 1, "fold_id"),
        ("dataset_hash", "0" * 64, "dataset_hash"),
    ]:
        torch.save({**orig_ckpt, field: bad_val}, ckpt0_path)
        with pytest.raises(ValueError, match=match):
            run_all_experiments(exp_cfg, fold_arg="0")
    torch.save(orig_ckpt, ckpt0_path)

    # Mismatched manifest dataset_hash fails loudly on resume.
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_data["dataset_hash"] = "f" * 64
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        run_all_experiments(exp_cfg, fold_arg="0")


def test_run_all_boundary_validation(tmp_path: Path) -> None:
    paths = _write_synthetic_project(tmp_path)
    out_dir = tmp_path / "exp_invalid"
    base_cfg = yaml.safe_load(
        _write_experiment_cfg(tmp_path, paths, output_dir=out_dir).read_text(encoding="utf-8")
    )

    def _run_with(mutated: dict, match: str) -> None:
        p = tmp_path / "bad_exp.yaml"
        p.write_text(yaml.safe_dump(mutated), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            run_all_experiments(p)

    _run_with({**base_cfg, "algorithms": ["jepa"]}, "algorithms")
    _run_with(
        {
            **base_cfg,
            "algorithms": {
                **base_cfg["algorithms"],
                "unknown_algo": {"enabled": True, "config": "x"},
            },
        },
        "unknown_algo",
    )
    _run_with(
        {**base_cfg, "algorithms": {**base_cfg["algorithms"], "jepa": "configs/jepa.yaml"}},
        "jepa",
    )
    for bad_enabled in (1, "true", None):
        _run_with(
            {
                **base_cfg,
                "algorithms": {
                    **base_cfg["algorithms"],
                    "jepa": {"enabled": bad_enabled, "config": str(paths["jepa_cfg"])},
                },
            },
            "enabled",
        )
    for bad_config in ("", "   ", 123, None):
        _run_with(
            {
                **base_cfg,
                "algorithms": {
                    **base_cfg["algorithms"],
                    "jepa": {"enabled": True, "config": bad_config},
                },
            },
            "config",
        )
    all_disabled = {k: {**v, "enabled": False} for k, v in base_cfg["algorithms"].items()}
    _run_with(
        {**base_cfg, "algorithms": all_disabled}, "No algorithms enabled in experiment config"
    )
    _run_with({**base_cfg, "resume": "yes"}, "resume")
    _run_with({**base_cfg, "resume": 1}, "resume")


def test_cli_run_all_multi_feather_overrides_and_no_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import jepa_etc.runners.run_all as run_all_mod

    paths = _write_synthetic_project(tmp_path)
    parts_dir = tmp_path / "exp_parts"
    parts_dir.mkdir()
    rng = np.random.default_rng(11)
    cols = [f"b{i}" for i in range(32)]
    feather_files: list[Path] = []
    for part_idx, lbl in enumerate((0, 1, 2)):
        rows = []
        for fid in range(1, 9):
            for p in range(6):
                vals = rng.integers(1, 255, size=32, dtype=np.uint8)
                vals[0] = np.uint8(lbl * 60 + 10)
                vals[1] = np.uint8(p + 1)
                rows.append(
                    {
                        "flow_id": fid,
                        "Label": lbl,
                        **{c: float(vals[i]) for i, c in enumerate(cols)},
                    }
                )
        fp = parts_dir / f"part_{part_idx}.feather"
        pd.DataFrame(rows).to_feather(fp)
        feather_files.append(fp)

    out_dir = tmp_path / "cli_exp_out"
    exp_cfg = _write_experiment_cfg(
        tmp_path,
        paths,
        enabled_map={"jepa": True},
        fold="0,1",
        resume=True,
        output_dir=tmp_path / "unused_out",
    )

    cli_main(
        [
            "run-all",
            "--config",
            str(exp_cfg),
            "--feather",
            str(feather_files[0]),
            str(feather_files[1]),
            "--feather",
            str(feather_files[2]),
            "--fold",
            "0",
            "--epochs",
            "1",
            "--device",
            "cpu",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert not (tmp_path / "unused_out").exists()
    assert (out_dir / "splits.json").is_file()
    assert (out_dir / "jepa" / "jepa_fold0.pt").is_file()
    assert not (out_dir / "jepa" / "jepa_fold1.pt").exists()
    assert (out_dir / "all_methods_summary.json").is_file()
    assert (out_dir / "all_methods_summary.csv").is_file()

    # --no-resume must re-run prepare-splits and pretrain even when artifacts exist.
    calls: list[str] = []
    real_prepare = run_all_mod.run_prepare_splits
    real_pretrain = run_all_mod.run_pretrain

    def _spy_prepare(*args, **kwargs):
        calls.append("prepare")
        return real_prepare(*args, **kwargs)

    def _spy_pretrain(*args, **kwargs):
        calls.append("pretrain")
        return real_pretrain(*args, **kwargs)

    monkeypatch.setattr(run_all_mod, "run_prepare_splits", _spy_prepare)
    monkeypatch.setattr(run_all_mod, "run_pretrain", _spy_pretrain)

    cli_main(
        [
            "run-all",
            "--config",
            str(exp_cfg),
            "--feather",
            str(feather_files[0]),
            str(feather_files[1]),
            str(feather_files[2]),
            "--fold",
            "0",
            "--epochs",
            "1",
            "--device",
            "cpu",
            "--output-dir",
            str(out_dir),
            "--no-resume",
        ]
    )
    assert calls == ["prepare", "pretrain"]


def test_run_all_propagates_data_config_override(tmp_path: Path) -> None:
    paths = _write_synthetic_project(tmp_path)
    override_data_cfg = yaml.safe_load(paths["data_cfg"].read_text(encoding="utf-8"))
    override_data_cfg["quic_labels"] = [9, 10]
    override_data_cfg_path = tmp_path / "data_override.yaml"
    override_data_cfg_path.write_text(yaml.safe_dump(override_data_cfg), encoding="utf-8")

    # Point algo data_config at a nonexistent file to prove both pretrain and evaluate use override.
    jepa_cfg = yaml.safe_load(paths["jepa_cfg"].read_text(encoding="utf-8"))
    jepa_cfg["data_config"] = str(tmp_path / "missing_data.yaml")
    jepa_override_cfg = tmp_path / "jepa_override.yaml"
    jepa_override_cfg.write_text(yaml.safe_dump(jepa_cfg), encoding="utf-8")

    out_dir = tmp_path / "exp_data_override"
    exp_cfg_path = _write_experiment_cfg(
        tmp_path,
        paths,
        enabled_map={"jepa": True},
        fold="0",
        output_dir=out_dir,
    )
    exp_cfg = yaml.safe_load(exp_cfg_path.read_text(encoding="utf-8"))
    exp_cfg["data_config"] = str(override_data_cfg_path)
    exp_cfg["algorithms"]["jepa"]["config"] = str(jepa_override_cfg)
    exp_cfg_path.write_text(yaml.safe_dump(exp_cfg), encoding="utf-8")

    summary = run_all_experiments(exp_cfg_path)
    assert summary
    assert all("quic_macro_f1_mean" not in row for row in summary)


def test_run_all_resume_rejects_epochs_config_and_input_shape_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import jepa_etc.runners.run_all as run_all_mod

    paths = _write_synthetic_project(tmp_path)
    out_dir = tmp_path / "exp_cfg_drift"
    exp_cfg = _write_experiment_cfg(
        tmp_path,
        paths,
        enabled_map={"jepa": True},
        fold="0",
        resume=True,
        output_dir=out_dir,
    )

    run_all_experiments(exp_cfg, epochs_override=1)

    eval_called = False
    real_eval = run_all_mod.run_evaluate

    def _spy_eval(*args, **kwargs):
        nonlocal eval_called
        eval_called = True
        return real_eval(*args, **kwargs)

    monkeypatch.setattr(run_all_mod, "run_evaluate", _spy_eval)

    # Resuming with changed --epochs must fail loudly with guidance.
    with pytest.raises(ValueError, match="--no-resume.*--output-dir"):
        run_all_experiments(exp_cfg, epochs_override=2)
    assert not eval_called

    # Resuming after changing sigreg_weight in YAML must fail loudly.
    jepa_cfg = yaml.safe_load(paths["jepa_cfg"].read_text(encoding="utf-8"))
    orig_sigreg = jepa_cfg["training"]["sigreg_weight"]
    jepa_cfg["training"]["sigreg_weight"] = 0.25
    paths["jepa_cfg"].write_text(yaml.safe_dump(jepa_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="--no-resume"):
        run_all_experiments(exp_cfg, epochs_override=1)
    assert not eval_called
    jepa_cfg["training"]["sigreg_weight"] = orig_sigreg
    paths["jepa_cfg"].write_text(yaml.safe_dump(jepa_cfg), encoding="utf-8")

    # Resuming with tampered input_shape must be caught before run_evaluate.
    ckpt_path = out_dir / "jepa" / "jepa_fold0.pt"
    orig_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    torch.save({**orig_ckpt, "input_shape": [40, 40]}, ckpt_path)
    with pytest.raises(ValueError, match="input_shape"):
        run_all_experiments(exp_cfg, epochs_override=1)
    assert not eval_called


def test_run_all_resume_rejects_manifest_split_param_drift(tmp_path: Path) -> None:
    paths = _write_synthetic_project(tmp_path)
    out_dir = tmp_path / "exp_manifest_drift"
    exp_cfg = _write_experiment_cfg(
        tmp_path,
        paths,
        enabled_map={"jepa": True},
        fold="0",
        resume=True,
        output_dir=out_dir,
    )
    run_all_experiments(exp_cfg)
    orig_data_cfg = yaml.safe_load(paths["data_cfg"].read_text(encoding="utf-8"))

    for field, bad_val in [("n_draws", 2), ("seed", 999)]:
        mutated = {**orig_data_cfg, field: bad_val}
        paths["data_cfg"].write_text(yaml.safe_dump(mutated), encoding="utf-8")
        with pytest.raises(ValueError, match="--no-resume|--manifest"):
            run_all_experiments(exp_cfg)
    paths["data_cfg"].write_text(yaml.safe_dump(orig_data_cfg), encoding="utf-8")


def test_run_all_et_bert_resume_catches_missing_tokenizer_and_bad_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import jepa_etc.runners.run_all as run_all_mod

    paths = _write_synthetic_project(tmp_path)
    out_dir = tmp_path / "exp_et_bert"
    exp_cfg = _write_experiment_cfg(
        tmp_path,
        paths,
        enabled_map={"jepa": False, "et_bert": True},
        fold="0",
        resume=True,
        output_dir=out_dir,
    )
    summary = run_all_experiments(exp_cfg)
    assert {r["method"] for r in summary} == {"et_bert"}

    eval_called = False
    real_eval = run_all_mod.run_evaluate

    def _spy_eval(*args, **kwargs):
        nonlocal eval_called
        eval_called = True
        return real_eval(*args, **kwargs)

    monkeypatch.setattr(run_all_mod, "run_evaluate", _spy_eval)

    ckpt_path = out_dir / "et_bert" / "et_bert_fold0.pt"
    tok_path = out_dir / "et_bert" / "et_bert_fold0_tokenizer.json"
    orig_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    for bad_patch, match in [
        ({"state_dict": "bad"}, "state_dict"),
        ({"vocab_size": True}, "vocab_size"),
        ({"special_ids": []}, "special_ids"),
    ]:
        torch.save({**orig_ckpt, **bad_patch}, ckpt_path)
        with pytest.raises(ValueError, match=match):
            run_all_experiments(exp_cfg)
        assert not eval_called
    torch.save(orig_ckpt, ckpt_path)

    tok_path.unlink()
    with pytest.raises(FileNotFoundError, match="Tokenizer file not found"):
        run_all_experiments(exp_cfg)
    assert not eval_called


def test_run_all_upfront_boundary_checks_and_bool_fold_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import jepa_etc.runners.run_all as run_all_mod

    paths = _write_synthetic_project(tmp_path)
    out_dir = tmp_path / "should_not_exist"
    exp_cfg = _write_experiment_cfg(
        tmp_path,
        paths,
        enabled_map={"jepa": True},
        fold="0",
        output_dir=out_dir,
    )

    def _fail_disk(*_args, **_kwargs):
        raise AssertionError("Disk/data loader should not be touched on invalid arguments")

    monkeypatch.setattr(run_all_mod, "load_feather_flows", _fail_disk)
    monkeypatch.setattr(run_all_mod, "run_prepare_splits", _fail_disk)

    with pytest.raises(ValueError, match="Duplicate"):
        parse_fold_selection("0,0", 5)

    for kwargs, match in [
        ({"output_dir_override": ""}, "output_dir"),
        ({"output_dir_override": "   "}, "output_dir"),
        ({"manifest_override": ""}, "manifest"),
        ({"manifest_override": "   "}, "manifest"),
        ({"fold_arg": "0,0"}, "Duplicate"),
        ({"fold_arg": "99"}, "out of range"),
        ({"device_arg": "bogus"}, "device"),
        ({"epochs_override": True}, "epochs"),
        ({"epochs_override": 0}, "epochs"),
        ({"resume_override": "yes"}, "resume"),
    ]:
        with pytest.raises(ValueError, match=match):
            run_all_experiments(exp_cfg, **kwargs)
    assert not out_dir.exists()

    # Missing feather_path in data_config must raise ValueError, not KeyError.
    no_feather_cfg = yaml.safe_load(paths["data_cfg"].read_text(encoding="utf-8"))
    no_feather_cfg.pop("feather_path")
    no_feather_path = tmp_path / "data_no_feather.yaml"
    no_feather_path.write_text(yaml.safe_dump(no_feather_cfg), encoding="utf-8")
    exp_no_feather = yaml.safe_load(exp_cfg.read_text(encoding="utf-8"))
    exp_no_feather["data_config"] = str(no_feather_path)
    exp_no_feather_path = tmp_path / "exp_no_feather.yaml"
    exp_no_feather_path.write_text(yaml.safe_dump(exp_no_feather), encoding="utf-8")
    with pytest.raises(ValueError, match="feather_path"):
        run_all_experiments(exp_no_feather_path)

    # Boolean epochs in SSL algo YAML must fail upfront when epochs_override is None.
    bad_jepa = yaml.safe_load(paths["jepa_cfg"].read_text(encoding="utf-8"))
    bad_jepa["training"]["epochs"] = True
    bad_jepa_path = tmp_path / "jepa_bad_epochs.yaml"
    bad_jepa_path.write_text(yaml.safe_dump(bad_jepa), encoding="utf-8")
    exp_bad_epochs = yaml.safe_load(exp_cfg.read_text(encoding="utf-8"))
    exp_bad_epochs["algorithms"]["jepa"]["config"] = str(bad_jepa_path)
    exp_bad_epochs_path = tmp_path / "exp_bad_epochs.yaml"
    exp_bad_epochs_path.write_text(yaml.safe_dump(exp_bad_epochs), encoding="utf-8")
    with pytest.raises(ValueError, match="epochs"):
        run_all_experiments(exp_bad_epochs_path)

    # Strict int check rejects bool fold_id even though False == 0 in Python.
    with pytest.raises(ValueError, match="fold_id"):
        _validate_checkpoint_provenance(
            {"method": "jepa", "fold_id": False, "dataset_hash": "a" * 64},
            method="jepa",
            fold_id=0,
            dataset_hash="a" * 64,
        )


def test_run_all_summaries_atomic_rejects_nan_without_partial_writes(tmp_path: Path) -> None:
    from jepa_etc.runners.run_all import _write_summaries_atomic

    out_dir = tmp_path / "summary_out"
    good_row = {
        "method": "jepa",
        "probe": "linear",
        "ratio": 0.5,
        "n_runs": 1,
        "accuracy_mean": 0.5,
        "accuracy_std": 0.0,
        "macro_f1_mean": 0.5,
        "macro_f1_std": 0.0,
    }
    json_path, csv_path = _write_summaries_atomic(out_dir, [good_row])
    orig_json = json_path.read_text(encoding="utf-8")
    orig_csv = csv_path.read_text(encoding="utf-8")

    bad_row = {**good_row, "macro_f1_mean": float("nan")}
    with pytest.raises(ValueError):
        _write_summaries_atomic(out_dir, [bad_row])

    assert json_path.read_text(encoding="utf-8") == orig_json
    assert csv_path.read_text(encoding="utf-8") == orig_csv
    assert list(out_dir.glob("*.tmp")) == []


def test_main_py_bootstraps_src_without_editable_install(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    src_dir = (repo_root / "src").resolve()
    main_py = repo_root / "main.py"
    script = (
        "import runpy, sys\n"
        "from pathlib import Path\n"
        f"src = Path({str(src_dir)!r}).resolve()\n"
        "sys.path[:] = [p for p in sys.path if not p or Path(p).resolve() != src]\n"
        "for name in list(sys.modules):\n"
        "    if name == 'jepa_etc' or name.startswith('jepa_etc.'):\n"
        "        del sys.modules[name]\n"
        f"sys.argv = [{str(main_py)!r}, '--help']\n"
        f"runpy.run_path({str(main_py)!r}, run_name='__main__')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "usage: jepa-etc" in proc.stdout


def test_pretrain_per_epoch_monitoring_and_log_every(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = _write_synthetic_project(tmp_path)
    capsys.readouterr()

    # Default log_every=1 across JEPA, YaTC, and ET-BERT (2 epochs).
    jepa_out = tmp_path / "mon_jepa"
    run_pretrain(
        "jepa",
        paths["jepa_cfg"],
        fold_arg="0",
        device_arg="cpu",
        epochs_override=2,
        output_dir_override=str(jepa_out),
    )
    jepa_out_text = capsys.readouterr().out
    assert "[JEPA fold 0] starting pretrain |" in jepa_out_text
    for token in (
        "epoch 1/2",
        "epoch 2/2",
        "loss=",
        "pred=",
        "sigreg=",
        "std=",
        "min=",
        "eff_rank=",
        "cos=",
        "lr=",
        "wd=",
        "ema=",
        "saved ",
    ):
        assert token in jepa_out_text
    jepa_history = json.loads((jepa_out / "jepa_fold0_history.json").read_text(encoding="utf-8"))
    assert len(jepa_history) == 2
    assert {
        "epoch",
        "loss",
        "pred_loss",
        "sigreg_loss",
        "embed_std_mean",
        "embed_std_min",
        "effective_rank",
        "cosine_sim_mean",
        "lr",
        "wd",
        "ema",
        "epoch_sec",
    }.issubset(jepa_history[0].keys())
    assert jepa_history[0]["epoch_sec"] >= 0.0

    yatc_out = tmp_path / "mon_yatc"
    run_pretrain(
        "yatc",
        paths["yatc_cfg"],
        fold_arg="0",
        device_arg="cpu",
        epochs_override=2,
        output_dir_override=str(yatc_out),
    )
    yatc_out_text = capsys.readouterr().out
    assert "[YaTC fold 0] starting pretrain |" in yatc_out_text
    for token in ("epoch 1/2", "epoch 2/2", "loss=", "lr=", "saved "):
        assert token in yatc_out_text
    yatc_ckpt = torch.load(yatc_out / "yatc_fold0.pt", map_location="cpu", weights_only=True)
    assert {"epoch", "loss", "lr", "epoch_sec"}.issubset(yatc_ckpt["history"][0].keys())

    et_out = tmp_path / "mon_et"
    run_pretrain(
        "et_bert",
        paths["et_cfg"],
        fold_arg="0",
        device_arg="cpu",
        epochs_override=2,
        output_dir_override=str(et_out),
    )
    et_out_text = capsys.readouterr().out
    assert "[ET-BERT fold 0] starting pretrain |" in et_out_text
    for token in ("epoch 1/2", "epoch 2/2", "loss=", "lr=", "saved "):
        assert token in et_out_text
    et_ckpt = torch.load(et_out / "et_bert_fold0.pt", map_location="cpu", weights_only=True)
    assert {"epoch", "loss", "lr", "epoch_sec"}.issubset(et_ckpt["history"][0].keys())

    # log_every=2 on 4 epochs logs epochs 1, 2, and 4 (omitting 3).
    jepa_cfg = yaml.safe_load(paths["jepa_cfg"].read_text(encoding="utf-8"))
    jepa_cfg["training"]["log_every"] = 2
    jepa_log2_cfg = tmp_path / "jepa_log2.yaml"
    jepa_log2_cfg.write_text(yaml.safe_dump(jepa_cfg), encoding="utf-8")
    jepa_log2_out = tmp_path / "mon_jepa_log2"
    run_pretrain(
        "jepa",
        jepa_log2_cfg,
        fold_arg="0",
        device_arg="cpu",
        epochs_override=4,
        output_dir_override=str(jepa_log2_out),
    )
    log2_text = capsys.readouterr().out
    assert "epoch 1/4" in log2_text
    assert "epoch 2/4" in log2_text
    assert "epoch 3/4" not in log2_text
    assert "epoch 4/4" in log2_text
    log2_history = json.loads(
        (jepa_log2_out / "jepa_fold0_history.json").read_text(encoding="utf-8")
    )
    assert [row["epoch"] for row in log2_history] == [1, 2, 3, 4]

    # Invalid log_every values fail loudly at validation boundary.
    for bad_val in (0, -1, True, 1.5):
        bad_cfg = yaml.safe_load(paths["jepa_cfg"].read_text(encoding="utf-8"))
        bad_cfg["training"]["log_every"] = bad_val
        bad_cfg_path = tmp_path / "jepa_bad_log_every.yaml"
        bad_cfg_path.write_text(yaml.safe_dump(bad_cfg), encoding="utf-8")
        with pytest.raises(ValueError, match="log_every"):
            run_pretrain(
                "jepa",
                bad_cfg_path,
                fold_arg="0",
                device_arg="cpu",
                output_dir_override=str(tmp_path / "mon_bad"),
            )
