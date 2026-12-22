from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from jepa_etc.types import FlowDataset


@dataclass(frozen=True)
class DedupStats:
    n_raw_flows: int
    n_dedup_flows: int
    n_exact_duplicates_removed: int
    n_conflicting_flows_removed: int


def deduplicate_flows(dataset: FlowDataset) -> tuple[FlowDataset, DedupStats]:
    """Drop exact duplicate flows (keep first) and all copies of conflicting flows."""
    order = np.argsort(dataset.flow_ids, kind="stable")
    flow_ids = dataset.flow_ids[order]
    packets = dataset.packets[order]
    labels = dataset.labels[order]

    digest_to_indices: dict[bytes, list[int]] = {}
    for idx in range(len(flow_ids)):
        digest = hashlib.blake2b(packets[idx].tobytes(), digest_size=16).digest()
        digest_to_indices.setdefault(digest, []).append(idx)

    keep_indices: list[int] = []
    exact_removed = 0
    conflicting_removed = 0

    for indices in digest_to_indices.values():
        unique_labels = {int(labels[i]) for i in indices}
        if len(unique_labels) > 1:
            conflicting_removed += len(indices)
            continue
        keep_indices.append(indices[0])
        exact_removed += len(indices) - 1

    keep_indices.sort()
    deduped = FlowDataset(
        flow_ids=flow_ids[keep_indices],
        packets=packets[keep_indices],
        labels=labels[keep_indices],
    )
    stats = DedupStats(
        n_raw_flows=len(flow_ids),
        n_dedup_flows=len(deduped),
        n_exact_duplicates_removed=exact_removed,
        n_conflicting_flows_removed=conflicting_removed,
    )
    return deduped, stats


def _validate_int_column(series: pd.Series, col_name: str) -> np.ndarray:
    if series.isna().any():
        raise ValueError(f"Column '{col_name}' contains null/NaN values")
    if pd.api.types.is_bool_dtype(series):
        raise ValueError(f"Column '{col_name}' must be integer-valued, got bool")
    if pd.api.types.is_integer_dtype(series):
        return series.to_numpy(dtype=np.int64)
    if pd.api.types.is_float_dtype(series):
        arr = series.to_numpy(dtype=np.float64)
    else:
        try:
            numeric = pd.to_numeric(series, errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Column '{col_name}' must contain integer-convertible values"
            ) from exc
        if numeric.isna().any():
            raise ValueError(f"Column '{col_name}' contains null/NaN values")
        if pd.api.types.is_integer_dtype(numeric):
            return numeric.to_numpy(dtype=np.int64)
        arr = numeric.to_numpy(dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"Column '{col_name}' contains non-finite values")
    if not np.all(arr == np.trunc(arr)):
        raise ValueError(f"Column '{col_name}' contains non-integer values")
    return arr.astype(np.int64)


def load_feather_flows(
    feather_path: str | Path,
    flow_id_col: str = "flow_id",
    label_col: str = "Label",
    packets_per_flow: int = 20,
    bytes_per_packet: int = 256,
    deduplicate: bool = True,
) -> tuple[FlowDataset, DedupStats]:
    path = Path(feather_path)
    if not path.exists():
        raise FileNotFoundError(f"Feather dataset not found: {path}")

    df = pd.read_feather(path)
    if flow_id_col not in df.columns or label_col not in df.columns:
        raise ValueError(
            f"Expected columns '{flow_id_col}' and '{label_col}' in {path}, "
            f"found {list(df.columns[:10])}..."
        )

    byte_cols = [c for c in df.columns if c not in (flow_id_col, label_col)]
    if len(byte_cols) != bytes_per_packet:
        if len(byte_cols) < bytes_per_packet:
            raise ValueError(f"Expected {bytes_per_packet} byte columns, got {len(byte_cols)}")
        unexpected = byte_cols[bytes_per_packet:]
        raise ValueError(
            f"Expected exactly {bytes_per_packet} byte columns, got {len(byte_cols)}; "
            f"unexpected columns: {unexpected[:10]}"
        )

    raw_bytes = df[byte_cols].to_numpy(dtype=np.float64)
    if np.isinf(raw_bytes).any():
        raise ValueError("Byte columns contain infinite values")
    finite_bytes = np.nan_to_num(raw_bytes, nan=0.0)
    if (finite_bytes < 0.0).any() or (finite_bytes > 255.0).any():
        raise ValueError("Byte column values must be within [0, 255]")
    byte_matrix = finite_bytes.astype(np.uint8)

    raw_flow_ids = _validate_int_column(df[flow_id_col], flow_id_col)
    raw_labels = _validate_int_column(df[label_col], label_col)

    grouped_ids: list[int] = []
    grouped_packets: list[np.ndarray] = []
    grouped_labels: list[int] = []
    inconsistent_flow_ids = 0

    df_idx = pd.Series(np.arange(len(df))).groupby(raw_flow_ids, sort=True, dropna=False)
    for fid, row_positions in df_idx:
        pos = row_positions.to_numpy(dtype=np.int64)
        flow_lbls = np.unique(raw_labels[pos])
        if flow_lbls.size != 1:
            inconsistent_flow_ids += 1
            continue

        pkt_block = np.zeros((packets_per_flow, bytes_per_packet), dtype=np.uint8)
        take = min(len(pos), packets_per_flow)
        pkt_block[:take] = byte_matrix[pos[:take]]

        grouped_ids.append(int(fid))
        grouped_packets.append(pkt_block)
        grouped_labels.append(int(flow_lbls[0]))

    if not grouped_ids:
        raise ValueError(f"No valid flows found in {path}")

    raw_dataset = FlowDataset(
        flow_ids=np.asarray(grouped_ids, dtype=np.int64),
        packets=np.stack(grouped_packets, axis=0),
        labels=np.asarray(grouped_labels, dtype=np.int64),
    )

    if not deduplicate:
        stats = DedupStats(
            n_raw_flows=len(raw_dataset) + inconsistent_flow_ids,
            n_dedup_flows=len(raw_dataset),
            n_exact_duplicates_removed=0,
            n_conflicting_flows_removed=inconsistent_flow_ids,
        )
        return raw_dataset, stats

    deduped, stats = deduplicate_flows(raw_dataset)
    combined_stats = DedupStats(
        n_raw_flows=stats.n_raw_flows + inconsistent_flow_ids,
        n_dedup_flows=stats.n_dedup_flows,
        n_exact_duplicates_removed=stats.n_exact_duplicates_removed,
        n_conflicting_flows_removed=stats.n_conflicting_flows_removed + inconsistent_flow_ids,
    )
    return deduped, combined_stats
