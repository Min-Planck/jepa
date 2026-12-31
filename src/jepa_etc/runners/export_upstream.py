from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from jepa_etc.data.adapters import flow_to_bigram_text, to_flow_grid
from jepa_etc.data.loader import load_feather_flows
from jepa_etc.data.splits import validate_manifest_invariants
from jepa_etc.runners.config_utils import load_yaml_config
from jepa_etc.types import FoldManifest


def run_export_upstream(
    data_config_path: str | Path,
    fold_id: int,
    export_format: str,
    out_dir: str | Path,
    feather_override: str | Path | Sequence[str | Path] | None = None,
    manifest_override: str | None = None,
) -> Path:
    """Export one frozen fold to ET-BERT .tsv or YaTC MFR .npz for upstream parity checks."""
    cfg = load_yaml_config(data_config_path)
    feather_path = feather_override if feather_override is not None else cfg["feather_path"]
    manifest_path = manifest_override or cfg["manifest_path"]

    dataset, _ = load_feather_flows(
        feather_path=feather_path,
        flow_id_col=cfg.get("flow_id_col", "flow_id"),
        label_col=cfg.get("label_col", "Label"),
        packets_per_flow=int(cfg.get("packets_per_flow", 20)),
        bytes_per_packet=int(cfg.get("bytes_per_packet", 256)),
        deduplicate=True,
    )
    manifest = FoldManifest.load(manifest_path)
    validate_manifest_invariants(dataset, manifest)
    if not (0 <= fold_id < len(manifest.folds)):
        raise ValueError(f"Fold {fold_id} out of range [0, {len(manifest.folds) - 1}]")
    fold = manifest.folds[fold_id]

    target_dir = Path(out_dir) / f"fold{fold_id}_{export_format}"
    target_dir.mkdir(parents=True, exist_ok=True)

    if export_format == "et_bert_tsv":
        for split_name, indices in (("train", fold.train_indices), ("test", fold.test_indices)):
            lines = ["label\ttext_a"]
            for idx in indices:
                text = flow_to_bigram_text(dataset.packets[idx])
                lines.append(f"{int(dataset.labels[idx])}\t{text}")
            (target_dir / f"{split_name}_dataset.tsv").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
    elif export_format == "yatc_mfr":
        for split_name, indices in (("train", fold.train_indices), ("test", fold.test_indices)):
            grids = to_flow_grid(dataset.packets[indices], layout="mfr_40x40")
            np.savez_compressed(
                target_dir / f"{split_name}_mfr.npz",
                grids=grids,
                labels=dataset.labels[indices],
                flow_ids=dataset.flow_ids[indices],
            )
    else:
        raise ValueError(f"Unsupported export_format: {export_format}")

    print(f"Exported fold {fold_id} ({export_format}) to {target_dir}")
    return target_dir
