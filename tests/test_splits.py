from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jepa_etc.data.loader import deduplicate_flows, load_feather_flows, resolve_feather_paths
from jepa_etc.data.splits import build_fold_manifest, validate_manifest_invariants
from jepa_etc.types import FlowDataset, FoldManifest


def _make_dataset(
    n_per_class: int = 10,
    num_classes: int = 3,
    packets_per_flow: int = 4,
    bytes_per_packet: int = 16,
    seed: int = 0,
) -> FlowDataset:
    rng = np.random.default_rng(seed)
    total = n_per_class * num_classes
    packets = rng.integers(1, 256, size=(total, packets_per_flow, bytes_per_packet), dtype=np.uint8)
    labels = np.repeat(np.arange(num_classes, dtype=np.int64), n_per_class)
    flow_ids = np.arange(100, 100 + total, dtype=np.int64)
    return FlowDataset(flow_ids=flow_ids, packets=packets, labels=labels)


def test_deduplicate_flows_drops_exact_and_conflicting() -> None:
    pkt_a = np.full((2, 8), 11, dtype=np.uint8)
    pkt_b = np.full((2, 8), 22, dtype=np.uint8)
    pkt_c = np.full((2, 8), 33, dtype=np.uint8)

    dataset = FlowDataset(
        flow_ids=np.array([10, 20, 30, 40, 50], dtype=np.int64),
        packets=np.stack([pkt_a, pkt_a, pkt_b, pkt_b, pkt_c], axis=0),
        labels=np.array([0, 0, 1, 2, 1], dtype=np.int64),
    )

    deduped, stats = deduplicate_flows(dataset)

    assert stats.n_raw_flows == 5
    assert stats.n_dedup_flows == 2
    assert stats.n_exact_duplicates_removed == 1
    assert stats.n_conflicting_flows_removed == 2
    assert deduped.flow_ids.tolist() == [10, 50]
    assert deduped.labels.tolist() == [0, 1]


def test_load_feather_flows_round_trip_and_nan_handling(tmp_path: Path) -> None:
    n_bytes = 8
    cols = [f"b{i}" for i in range(n_bytes)]
    rows = [
        {"flow_id": 1, "Label": 0, **{c: float(10 + i) for i, c in enumerate(cols)}},
        {"flow_id": 1, "Label": 0, **{c: float(20 + i) for i, c in enumerate(cols)}},
        {"flow_id": 1, "Label": 0, **{c: float(30 + i) for i, c in enumerate(cols)}},
        {
            "flow_id": 2,
            "Label": 1,
            **{c: np.nan if i == 0 else float(40 + i) for i, c in enumerate(cols)},
        },
        {"flow_id": 3, "Label": 0, **{c: float(10 + i) for i, c in enumerate(cols)}},
        {"flow_id": 3, "Label": 0, **{c: float(20 + i) for i, c in enumerate(cols)}},
        {"flow_id": 4, "Label": 1, **{c: 55.0 for c in cols}},
        {"flow_id": 4, "Label": 2, **{c: 55.0 for c in cols}},
        {"flow_id": 5, "Label": 1, **{c: 77.0 for c in cols}},
        {"flow_id": 6, "Label": 2, **{c: 77.0 for c in cols}},
    ]
    feather_path = tmp_path / "flows.feather"
    pd.DataFrame(rows).to_feather(feather_path)

    dataset, stats = load_feather_flows(
        feather_path=feather_path,
        packets_per_flow=2,
        bytes_per_packet=n_bytes,
        deduplicate=True,
    )

    assert stats.n_raw_flows == 6
    assert stats.n_dedup_flows == 2
    assert stats.n_exact_duplicates_removed == 1
    assert stats.n_conflicting_flows_removed == 3
    assert dataset.flow_ids.tolist() == [1, 2]
    assert dataset.labels.tolist() == [0, 1]
    assert dataset.packets.shape == (2, 2, n_bytes)
    assert dataset.packets.dtype == np.uint8
    assert dataset.packets[0, 0, 0] == 10
    assert dataset.packets[0, 1, 0] == 20
    assert dataset.packets[1, 0, 0] == 0
    assert dataset.packets[1, 0, 1] == 41
    assert np.all(dataset.packets[1, 1] == 0)


def test_build_fold_manifest_invariants_and_round_trip(tmp_path: Path) -> None:
    dataset = _make_dataset(n_per_class=10, num_classes=3)
    _, stats = deduplicate_flows(dataset)

    manifest = build_fold_manifest(
        dataset=dataset,
        stats=stats,
        source_path="synthetic.feather",
        n_folds=5,
        ratios=[0.1, 0.25, 0.5],
        n_draws=3,
        seed=42,
    )

    manifest_path = tmp_path / "manifest.json"
    manifest.save(manifest_path)
    loaded = FoldManifest.load(manifest_path)

    assert loaded == manifest
    validate_manifest_invariants(dataset, loaded)

    all_test: list[int] = []
    for fold in loaded.folds:
        train_set = set(fold.train_indices)
        test_set = set(fold.test_indices)
        assert not (train_set & test_set)
        train_fids = set(dataset.flow_ids[fold.train_indices].tolist())
        test_fids = set(dataset.flow_ids[fold.test_indices].tolist())
        assert not (train_fids & test_fids)
        all_test.extend(fold.test_indices)
        for draws in fold.finetune_draws.values():
            for draw in draws:
                draw_set = set(draw)
                assert draw_set.issubset(train_set)
                assert not (draw_set & test_set)
                assert len(draw_set) == len(draw)

    assert sorted(all_test) == list(range(len(dataset)))


def test_validate_manifest_invariants_rejects_corrupted_manifests() -> None:
    dataset = _make_dataset(n_per_class=6, num_classes=3)
    _, stats = deduplicate_flows(dataset)
    valid = build_fold_manifest(
        dataset=dataset,
        stats=stats,
        source_path="synthetic.feather",
        n_folds=3,
        ratios=[0.5],
        n_draws=1,
        seed=7,
    )
    f0 = valid.folds[0]

    wrong_count = replace(valid, n_dedup_flows=len(dataset) - 1)
    with pytest.raises(ValueError, match="does not match dataset size"):
        validate_manifest_invariants(dataset, wrong_count)

    overlap_fold = replace(f0, train_indices=[*f0.train_indices, f0.test_indices[0]])
    with pytest.raises(ValueError, match="overlapping train/test"):
        validate_manifest_invariants(
            dataset, replace(valid, folds=[overlap_fold, *valid.folds[1:]])
        )

    incomplete_fold = replace(f0, train_indices=f0.train_indices[:-1])
    with pytest.raises(ValueError, match="does not partition"):
        validate_manifest_invariants(
            dataset, replace(valid, folds=[incomplete_fold, *valid.folds[1:]])
        )

    leaked_ft_draw = [[*f0.finetune_draws["0.5"][0][:-1], f0.test_indices[0]]]
    leaked_ft_fold = replace(f0, finetune_draws={"0.5": leaked_ft_draw})
    with pytest.raises(ValueError, match="outside train_indices"):
        validate_manifest_invariants(
            dataset, replace(valid, folds=[leaked_ft_fold, *valid.folds[1:]])
        )

    dup_idx = f0.finetune_draws["0.5"][0][0]
    dup_ft_fold = replace(f0, finetune_draws={"0.5": [[dup_idx, dup_idx]]})
    with pytest.raises(ValueError, match="has duplicates"):
        validate_manifest_invariants(dataset, replace(valid, folds=[dup_ft_fold, *valid.folds[1:]]))

    dup_test_folds = [valid.folds[0], valid.folds[0], valid.folds[2]]
    with pytest.raises(ValueError, match="unique indices"):
        validate_manifest_invariants(dataset, replace(valid, folds=dup_test_folds))

    leaked_fids = dataset.flow_ids.copy()
    leaked_fids[f0.test_indices[0]] = leaked_fids[f0.train_indices[0]]
    leaked_dataset = FlowDataset(
        flow_ids=leaked_fids, packets=dataset.packets, labels=dataset.labels
    )
    with pytest.raises(ValueError, match="leaks flow_ids"):
        validate_manifest_invariants(leaked_dataset, valid)


def test_load_feather_flows_rejects_extra_columns_and_invalid_values(tmp_path: Path) -> None:
    cols = [f"b{i}" for i in range(4)]
    base_row = {"flow_id": 1, "Label": 0, **{c: 10.0 for c in cols}}

    extra_path = tmp_path / "extra.feather"
    pd.DataFrame([{**base_row, "extra_meta": 1.0}]).to_feather(extra_path)
    with pytest.raises(ValueError, match="unexpected columns"):
        load_feather_flows(extra_path, packets_per_flow=2, bytes_per_packet=4)

    for bad_name, bad_fid in [
        ("nan_fid", np.nan),
        ("inf_fid", np.inf),
        ("float_fid", 1.5),
        ("str_fid", "abc"),
    ]:
        bad_path = tmp_path / f"{bad_name}.feather"
        pd.DataFrame([{**base_row, "flow_id": bad_fid}]).to_feather(bad_path)
        with pytest.raises(ValueError, match="flow_id"):
            load_feather_flows(bad_path, packets_per_flow=2, bytes_per_packet=4)

    for bad_name, bad_lbl in [
        ("nan_lbl", np.nan),
        ("inf_lbl", np.inf),
        ("float_lbl", 0.5),
        ("str_lbl", "x"),
    ]:
        bad_path = tmp_path / f"{bad_name}.feather"
        pd.DataFrame([{**base_row, "Label": bad_lbl}]).to_feather(bad_path)
        with pytest.raises(ValueError, match="Label"):
            load_feather_flows(bad_path, packets_per_flow=2, bytes_per_packet=4)

    for bad_name, bad_byte in [("inf_byte", np.inf), ("neg_byte", -1.0), ("big_byte", 256.0)]:
        bad_path = tmp_path / f"{bad_name}.feather"
        pd.DataFrame([{**base_row, "b0": bad_byte}]).to_feather(bad_path)
        with pytest.raises(ValueError, match="Byte column"):
            load_feather_flows(bad_path, packets_per_flow=2, bytes_per_packet=4)


def test_build_fold_manifest_dataset_hash_and_ratio_keys(tmp_path: Path) -> None:
    from jepa_etc.data.splits import compute_dataset_hash

    dataset = _make_dataset(n_per_class=6, num_classes=3, seed=1)
    perm = np.random.default_rng(99).permutation(len(dataset))
    permuted = dataset.subset(perm)

    h1 = compute_dataset_hash(dataset)
    h2 = compute_dataset_hash(permuted)
    assert len(h1) == 64
    assert h1 == h2

    packets_mut = dataset.packets.copy()
    packets_mut[0, 0, 0] ^= 1
    mutated = FlowDataset(flow_ids=dataset.flow_ids, packets=packets_mut, labels=dataset.labels)
    assert compute_dataset_hash(mutated) != h1

    _, stats = deduplicate_flows(dataset)
    with pytest.raises(ValueError, match="Duplicate ratio key"):
        build_fold_manifest(
            dataset=dataset,
            stats=stats,
            source_path="synthetic.feather",
            n_folds=3,
            ratios=[0.1, 0.10],
            n_draws=1,
        )

    manifest = build_fold_manifest(
        dataset=dataset,
        stats=stats,
        source_path="synthetic.feather",
        n_folds=3,
        ratios=[1e-5, 2e-5],
        n_draws=1,
    )
    assert "1e-05" in manifest.folds[0].finetune_draws
    assert "2e-05" in manifest.folds[0].finetune_draws

    no_hash_path = tmp_path / "no_hash.json"
    import json

    raw = json.loads(manifest.save(no_hash_path).read_text(encoding="utf-8"))
    del raw["dataset_hash"]
    no_hash_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="dataset_hash"):
        FoldManifest.load(no_hash_path)


def test_validate_manifest_invariants_hardened_checks() -> None:
    dataset = _make_dataset(n_per_class=6, num_classes=3, seed=3)
    _, stats = deduplicate_flows(dataset)
    valid = build_fold_manifest(
        dataset=dataset,
        stats=stats,
        source_path="synthetic.feather",
        n_folds=3,
        ratios=[0.5],
        n_draws=2,
        seed=7,
    )
    f0 = valid.folds[0]

    with pytest.raises(ValueError, match="n_folds"):
        validate_manifest_invariants(dataset, replace(valid, n_folds=2))

    swapped = [
        replace(valid.folds[0], fold_id=1),
        replace(valid.folds[1], fold_id=0),
        valid.folds[2],
    ]
    with pytest.raises(ValueError, match="fold_id"):
        validate_manifest_invariants(dataset, replace(valid, folds=swapped))

    dup_train = replace(f0, train_indices=[*f0.train_indices, f0.train_indices[0]])
    with pytest.raises(ValueError, match="duplicate train_indices"):
        validate_manifest_invariants(dataset, replace(valid, folds=[dup_train, *valid.folds[1:]]))

    dup_test = replace(f0, test_indices=[*f0.test_indices, f0.test_indices[0]])
    with pytest.raises(ValueError, match="duplicate test_indices"):
        validate_manifest_invariants(dataset, replace(valid, folds=[dup_test, *valid.folds[1:]]))

    oob_train = replace(f0, train_indices=[-1, *f0.train_indices[1:]])
    with pytest.raises(ValueError, match="does not partition"):
        validate_manifest_invariants(dataset, replace(valid, folds=[oob_train, *valid.folds[1:]]))

    with pytest.raises(ValueError, match="dataset_hash"):
        validate_manifest_invariants(dataset, replace(valid, dataset_hash="0" * 64))

    empty_ft = replace(f0, finetune_draws={})
    with pytest.raises(ValueError, match="empty finetune_draws"):
        validate_manifest_invariants(dataset, replace(valid, folds=[empty_ft, *valid.folds[1:]]))

    wrong_draws = replace(f0, finetune_draws={"0.5": [f0.finetune_draws["0.5"][0]]})
    with pytest.raises(ValueError, match="expected 2"):
        validate_manifest_invariants(dataset, replace(valid, folds=[wrong_draws, *valid.folds[1:]]))


def _write_byte_feather(path: Path, rows: list[dict]) -> Path:
    pd.DataFrame(rows).to_feather(path)
    return path


def test_resolve_feather_paths_single_dir_list_and_errors(tmp_path: Path) -> None:
    parts_dir = tmp_path / "parts"
    parts_dir.mkdir()
    cols = [f"b{i}" for i in range(4)]
    row = {"flow_id": 1, "Label": 0, **{c: 1.0 for c in cols}}
    f_c = _write_byte_feather(parts_dir / "c.feather", [row])
    f_a = _write_byte_feather(parts_dir / "a.feather", [row])
    f_b = _write_byte_feather(parts_dir / "b.feather", [row])
    (parts_dir / "notes.txt").write_text("ignore", encoding="utf-8")

    assert resolve_feather_paths(f_a) == [f_a.resolve()]
    assert resolve_feather_paths(parts_dir) == [f_a.resolve(), f_b.resolve(), f_c.resolve()]
    assert resolve_feather_paths([f_c, f_a, f_b]) == [
        f_a.resolve(),
        f_b.resolve(),
        f_c.resolve(),
    ]

    with pytest.raises(FileNotFoundError):
        resolve_feather_paths(tmp_path / "missing.feather")

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    (empty_dir / "readme.txt").write_text("none", encoding="utf-8")
    with pytest.raises(ValueError, match="No .feather files"):
        resolve_feather_paths(empty_dir)

    with pytest.raises(ValueError, match="No .feather"):
        resolve_feather_paths([])

    with pytest.raises(FileNotFoundError, match="not found"):
        resolve_feather_paths([f_a, tmp_path / "missing.feather"])

    with pytest.raises(ValueError, match="directory"):
        resolve_feather_paths([parts_dir])

    with pytest.raises(ValueError, match="directory"):
        resolve_feather_paths([f_a, parts_dir])

    with pytest.raises(ValueError, match="Duplicate"):
        resolve_feather_paths([f_a, f_a])

    with pytest.raises(ValueError, match="Duplicate"):
        resolve_feather_paths([f_a, parts_dir / ".." / "parts" / "a.feather"])

    for bad_input in ("", "   ", ["a.feather", ""], {"a.feather": 1}, None, 123, b"abc", [123]):
        with pytest.raises(ValueError):
            resolve_feather_paths(bad_input)  # type: ignore[arg-type]


def test_load_feather_flows_combines_three_files_without_flow_id_collisions(
    tmp_path: Path,
) -> None:
    parts_dir = tmp_path / "parts"
    parts_dir.mkdir()
    n_bytes = 4
    cols = [f"b{i}" for i in range(n_bytes)]

    def _row(fid: int, lbl: int, val: int) -> dict:
        return {"flow_id": fid, "Label": lbl, **{c: float(val + i) for i, c in enumerate(cols)}}

    part_a = _write_byte_feather(
        parts_dir / "part_a.feather",
        [
            _row(1, 0, 10),
            _row(1, 0, 11),
            _row(2, 1, 20),
            _row(3, 1, 30),
            _row(9, 0, 90),
            _row(9, 1, 91),
        ],
    )
    part_b = _write_byte_feather(
        parts_dir / "part_b.feather",
        [
            _row(1, 1, 40),
            _row(1, 1, 41),
            _row(2, 1, 20),
            _row(4, 2, 30),
        ],
    )
    part_c = _write_byte_feather(
        parts_dir / "part_c.feather",
        [
            _row(1, 2, 50),
            _row(2, 2, 60),
            _row(2, 2, 61),
        ],
    )

    ds_list, stats_list = load_feather_flows(
        feather_path=[part_a, part_b, part_c],
        packets_per_flow=2,
        bytes_per_packet=n_bytes,
        deduplicate=True,
    )
    ds_rev, stats_rev = load_feather_flows(
        feather_path=[part_c, part_b, part_a],
        packets_per_flow=2,
        bytes_per_packet=n_bytes,
        deduplicate=True,
    )
    ds_dir, stats_dir = load_feather_flows(
        feather_path=parts_dir,
        packets_per_flow=2,
        bytes_per_packet=n_bytes,
        deduplicate=True,
    )

    from jepa_etc.data.splits import compute_dataset_hash

    assert stats_list == stats_rev == stats_dir
    assert stats_list.n_raw_flows == 9
    assert stats_list.n_dedup_flows == 5
    assert stats_list.n_exact_duplicates_removed == 1
    assert stats_list.n_conflicting_flows_removed == 3
    assert ds_list.flow_ids.tolist() == [0, 1, 3, 6, 7]
    assert ds_list.labels.tolist() == [0, 1, 1, 2, 2]
    assert ds_list.packets[0, 0, 0] == 10
    assert ds_list.packets[0, 1, 0] == 11
    assert ds_list.packets[2, 0, 0] == 40
    assert ds_list.packets[2, 1, 0] == 41
    assert ds_list.packets[3, 0, 0] == 50
    assert np.all(ds_list.packets[3, 1] == 0)
    assert np.array_equal(ds_list.flow_ids, ds_dir.flow_ids)
    assert np.array_equal(ds_list.packets, ds_dir.packets)
    assert np.array_equal(ds_list.labels, ds_dir.labels)
    assert np.array_equal(ds_rev.flow_ids, ds_list.flow_ids)
    assert np.array_equal(ds_rev.packets, ds_list.packets)
    assert np.array_equal(ds_rev.labels, ds_list.labels)
    assert (
        compute_dataset_hash(ds_rev)
        == compute_dataset_hash(ds_list)
        == compute_dataset_hash(ds_dir)
    )

    ds_raw, stats_raw = load_feather_flows(
        feather_path=[part_a, part_b, part_c],
        packets_per_flow=2,
        bytes_per_packet=n_bytes,
        deduplicate=False,
    )
    assert stats_raw.n_raw_flows == 9
    assert stats_raw.n_dedup_flows == 8
    assert stats_raw.n_conflicting_flows_removed == 1
    assert ds_raw.flow_ids.tolist() == list(range(8))

    ds_single, _ = load_feather_flows(
        feather_path=part_c,
        packets_per_flow=2,
        bytes_per_packet=n_bytes,
        deduplicate=True,
    )
    assert ds_single.flow_ids.tolist() == [1, 2]


def test_load_feather_flows_rejects_mismatched_byte_columns(tmp_path: Path) -> None:
    cols_a = ["b0", "b1", "b2", "b3"]
    cols_renamed = ["b0", "b1", "b2", "b_alt"]
    cols_reordered = ["b0", "b2", "b1", "b3"]

    f_a = _write_byte_feather(
        tmp_path / "a.feather", [{"flow_id": 1, "Label": 0, **{c: 1.0 for c in cols_a}}]
    )
    f_renamed = _write_byte_feather(
        tmp_path / "renamed.feather",
        [{"flow_id": 1, "Label": 0, **{c: 2.0 for c in cols_renamed}}],
    )
    f_reordered = _write_byte_feather(
        tmp_path / "reordered.feather",
        [{"flow_id": 1, "Label": 0, **{c: 3.0 for c in cols_reordered}}],
    )

    with pytest.raises(ValueError, match="Byte column mismatch"):
        load_feather_flows([f_a, f_renamed], packets_per_flow=2, bytes_per_packet=4)

    with pytest.raises(ValueError, match="Byte column mismatch"):
        load_feather_flows([f_a, f_reordered], packets_per_flow=2, bytes_per_packet=4)
