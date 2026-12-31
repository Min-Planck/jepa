from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from jepa_etc.data.loader import load_feather_flows, resolve_feather_paths
from jepa_etc.data.splits import build_fold_manifest
from jepa_etc.runners.config_utils import load_yaml_config
from jepa_etc.types import FoldManifest


def run_prepare_splits(
    data_config_path: str | Path,
    feather_override: str | Path | Sequence[str | Path] | None = None,
    manifest_override: str | None = None,
) -> FoldManifest:
    cfg = load_yaml_config(data_config_path)
    feather_path = feather_override if feather_override is not None else cfg["feather_path"]
    manifest_path = manifest_override or cfg["manifest_path"]
    paths = resolve_feather_paths(feather_path)
    source_path = str(paths[0]) if len(paths) == 1 else "; ".join(str(p) for p in paths)

    dataset, stats = load_feather_flows(
        feather_path=paths,
        flow_id_col=cfg.get("flow_id_col", "flow_id"),
        label_col=cfg.get("label_col", "Label"),
        packets_per_flow=int(cfg.get("packets_per_flow", 20)),
        bytes_per_packet=int(cfg.get("bytes_per_packet", 256)),
        deduplicate=True,
    )
    manifest = build_fold_manifest(
        dataset=dataset,
        stats=stats,
        source_path=source_path,
        n_folds=int(cfg.get("n_folds", 5)),
        ratios=[float(r) for r in cfg.get("finetune_ratios", [0.01, 0.05, 0.10, 0.20])],
        n_draws=int(cfg.get("n_draws", 3)),
        seed=int(cfg.get("seed", 42)),
    )
    out = manifest.save(manifest_path)
    print(
        f"Saved manifest to {out} | raw={stats.n_raw_flows} dedup={stats.n_dedup_flows} "
        f"exact_removed={stats.n_exact_duplicates_removed} "
        f"conflicting_removed={stats.n_conflicting_flows_removed} "
        f"folds={manifest.n_folds} ratios={manifest.ratios} draws={manifest.n_draws}",
        flush=True,
    )
    return manifest
