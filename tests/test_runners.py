from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from jepa_etc.cli import main as cli_main
from jepa_etc.runners.config_utils import parse_fold_selection
from jepa_etc.runners.evaluate import run_evaluate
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
    ]
    for base in cases:
        args = parser.parse_args(
            [*base, "--feather", "f0.feather", "--feather", "f1.feather", "--feather", "f2.feather"]
        )
        assert args.feather == ["f0.feather", "f1.feather", "f2.feather"]
