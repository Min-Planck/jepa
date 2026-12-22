from __future__ import annotations

import hashlib

import numpy as np
from sklearn.model_selection import StratifiedKFold

from jepa_etc.data.loader import DedupStats
from jepa_etc.types import FlowDataset, FoldManifest, FoldSplit


def compute_dataset_hash(dataset: FlowDataset) -> str:
    """Compute a deterministic BLAKE2b digest over sorted (flow_id, label, packets)."""
    row_hashes: list[bytes] = []
    for idx in range(len(dataset)):
        row = hashlib.blake2b(digest_size=32)
        row.update(int(dataset.flow_ids[idx]).to_bytes(8, byteorder="little", signed=True))
        row.update(int(dataset.labels[idx]).to_bytes(8, byteorder="little", signed=True))
        pkt = np.ascontiguousarray(dataset.packets[idx])
        row.update(pkt.shape[0].to_bytes(4, byteorder="little"))
        row.update(pkt.shape[1].to_bytes(4, byteorder="little"))
        row.update(pkt.tobytes())
        row_hashes.append(row.digest())
    row_hashes.sort()
    hasher = hashlib.blake2b(digest_size=32)
    hasher.update(len(row_hashes).to_bytes(8, byteorder="little"))
    for digest in row_hashes:
        hasher.update(digest)
    return hasher.hexdigest()


def _stratified_subsample(
    train_indices: np.ndarray,
    train_labels: np.ndarray,
    ratio: float,
    rng: np.random.Generator,
) -> list[int]:
    if not (0.0 < ratio <= 1.0):
        raise ValueError(f"Finetune ratio must be in (0, 1], got {ratio}")

    classes, counts = np.unique(train_labels, return_counts=True)
    target_total = max(len(classes), int(round(len(train_indices) * ratio)))
    target_total = min(target_total, len(train_indices))

    raw_alloc = (counts / counts.sum()) * target_total
    alloc = np.maximum(1, np.floor(raw_alloc).astype(int))
    alloc = np.minimum(alloc, counts)

    diff = target_total - int(alloc.sum())
    if diff > 0:
        remainders = raw_alloc - np.floor(raw_alloc)
        order = np.argsort(-remainders)
        for idx in order:
            if diff == 0:
                break
            if alloc[idx] < counts[idx]:
                alloc[idx] += 1
                diff -= 1
    elif diff < 0:
        order = np.argsort(-alloc)
        for idx in order:
            if diff == 0:
                break
            if alloc[idx] > 1:
                alloc[idx] -= 1
                diff += 1

    chosen: list[int] = []
    for cls, k in zip(classes, alloc, strict=True):
        cls_positions = np.flatnonzero(train_labels == cls)
        picked = rng.choice(cls_positions, size=int(k), replace=False)
        chosen.extend(train_indices[picked].tolist())

    chosen.sort()
    return chosen


def build_fold_manifest(
    dataset: FlowDataset,
    stats: DedupStats,
    source_path: str,
    n_folds: int = 5,
    ratios: list[float] | None = None,
    n_draws: int = 3,
    seed: int = 42,
) -> FoldManifest:
    if ratios is None:
        ratios = [0.01, 0.05, 0.10, 0.20]
    if not ratios:
        raise ValueError("ratios must be non-empty")

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds: list[FoldSplit] = []

    for fold_id, (train_idx, test_idx) in enumerate(skf.split(dataset.flow_ids, dataset.labels)):
        train_idx_sorted = np.sort(train_idx)
        test_idx_sorted = np.sort(test_idx)
        train_labels = dataset.labels[train_idx_sorted]

        finetune_draws: dict[str, list[list[int]]] = {}
        for ratio_idx, ratio in enumerate(ratios):
            ratio_key = f"{ratio:g}"
            if ratio_key in finetune_draws:
                raise ValueError(f"Duplicate ratio key '{ratio_key}' produced by ratios={ratios}")
            draws: list[list[int]] = []
            for draw_id in range(n_draws):
                draw_seed = seed + fold_id * 1000 + ratio_idx * 100 + draw_id
                rng = np.random.default_rng(draw_seed)
                draws.append(_stratified_subsample(train_idx_sorted, train_labels, ratio, rng))
            finetune_draws[ratio_key] = draws

        folds.append(
            FoldSplit(
                fold_id=fold_id,
                train_indices=train_idx_sorted.tolist(),
                test_indices=test_idx_sorted.tolist(),
                finetune_draws=finetune_draws,
            )
        )

    manifest = FoldManifest(
        source_path=source_path,
        n_raw_flows=stats.n_raw_flows,
        n_dedup_flows=stats.n_dedup_flows,
        n_exact_duplicates_removed=stats.n_exact_duplicates_removed,
        n_conflicting_flows_removed=stats.n_conflicting_flows_removed,
        n_folds=n_folds,
        ratios=list(ratios),
        n_draws=n_draws,
        seed=seed,
        dataset_hash=compute_dataset_hash(dataset),
        folds=folds,
    )
    validate_manifest_invariants(dataset, manifest)
    return manifest


def validate_manifest_invariants(dataset: FlowDataset, manifest: FoldManifest) -> None:
    n = len(dataset)
    if manifest.n_dedup_flows != n:
        raise ValueError(
            f"Manifest flow count {manifest.n_dedup_flows} does not match dataset size {n}"
        )
    if len(manifest.folds) != manifest.n_folds:
        raise ValueError(
            f"Manifest has {len(manifest.folds)} folds, expected n_folds={manifest.n_folds}"
        )
    if manifest.n_draws < 1:
        raise ValueError(f"Manifest n_draws must be >= 1, got {manifest.n_draws}")

    expected_all = set(range(n))
    seen_test_indices: set[int] = set()
    for fold in manifest.folds:
        train_set = set(fold.train_indices)
        test_set = set(fold.test_indices)
        if len(train_set) != len(fold.train_indices):
            raise ValueError(f"Fold {fold.fold_id} has duplicate train_indices")
        if len(test_set) != len(fold.test_indices):
            raise ValueError(f"Fold {fold.fold_id} has duplicate test_indices")
        if train_set & test_set:
            raise ValueError(f"Fold {fold.fold_id} has overlapping train/test indices")
        if (train_set | test_set) != expected_all:
            raise ValueError(f"Fold {fold.fold_id} does not partition all {n} flows")

        train_flow_ids = set(dataset.flow_ids[fold.train_indices].tolist())
        test_flow_ids = set(dataset.flow_ids[fold.test_indices].tolist())
        if train_flow_ids & test_flow_ids:
            raise ValueError(f"Fold {fold.fold_id} leaks flow_ids across train and test")

        if not fold.finetune_draws:
            raise ValueError(f"Fold {fold.fold_id} has empty finetune_draws")

        for ratio_key, draws in fold.finetune_draws.items():
            if len(draws) != manifest.n_draws:
                raise ValueError(
                    f"Fold {fold.fold_id} ratio {ratio_key} has {len(draws)} draws, "
                    f"expected {manifest.n_draws}"
                )
            for draw_id, draw in enumerate(draws):
                draw_set = set(draw)
                if not draw_set.issubset(train_set):
                    raise ValueError(
                        f"Fold {fold.fold_id} ratio {ratio_key} draw {draw_id} "
                        "contains indices outside train_indices"
                    )
                if draw_set & test_set:
                    raise ValueError(
                        f"Fold {fold.fold_id} ratio {ratio_key} draw {draw_id} leaks into test"
                    )
                if len(draw_set) != len(draw):
                    raise ValueError(
                        f"Fold {fold.fold_id} ratio {ratio_key} draw {draw_id} has duplicates"
                    )

        seen_test_indices.update(test_set)

    if len(seen_test_indices) != n:
        raise ValueError(f"Test folds cover {len(seen_test_indices)} unique indices, expected {n}")
    for idx, fold in enumerate(manifest.folds):
        if fold.fold_id != idx:
            raise ValueError(f"Expected fold_id={idx} at position {idx}, got {fold.fold_id}")

    expected_hash = compute_dataset_hash(dataset)
    if manifest.dataset_hash != expected_hash:
        raise ValueError("Manifest dataset_hash does not match dataset contents")
