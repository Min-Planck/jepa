from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jepa_etc.data.adapters import (
    BigramBPETokenizer,
    extract_classical_features,
    flow_to_bigram_text,
    infer_packet_lengths,
    to_flow_grid,
)


def test_to_flow_grid_layouts_and_normalization() -> None:
    packets = np.zeros((3, 20, 256), dtype=np.uint8)
    packets[0, 0, 0] = 255
    packets[1, 4, 255] = 128
    packets[2, 5, 0] = 200

    flow_grid = to_flow_grid(packets, layout="flow_20x256")
    assert flow_grid.shape == (3, 1, 20, 256)
    assert flow_grid.dtype == np.float32
    assert flow_grid.min() == 0.0
    assert flow_grid.max() == pytest.approx(1.0)
    assert flow_grid[0, 0, 0, 0] == pytest.approx(1.0)
    assert flow_grid[1, 0, 4, 255] == pytest.approx(128.0 / 255.0)

    mfr_grid = to_flow_grid(packets, layout="mfr_40x40")
    assert mfr_grid.shape == (3, 1, 40, 40)
    assert mfr_grid.dtype == np.float32
    assert mfr_grid[0, 0, 0, 0] == pytest.approx(1.0)
    # Packet index 4 starts at byte offset 4 * 320 = 1280; byte 255 lands at 1535 = (38, 15).
    assert mfr_grid[1, 0, 38, 15] == pytest.approx(128.0 / 255.0)
    # Packet index 5 is excluded from MFR 5-packet layout.
    assert np.all(mfr_grid[2] == 0.0)

    with pytest.raises(ValueError, match="Unsupported input layout"):
        to_flow_grid(packets, layout="unknown")
    with pytest.raises(ValueError, match="Expected 3D packets"):
        to_flow_grid(packets[0], layout="flow_20x256")


def test_infer_packet_lengths_empty_partial_and_full() -> None:
    packets = np.zeros((1, 4, 256), dtype=np.uint8)
    packets[0, 1, 2] = 7
    packets[0, 1, 9] = 1
    packets[0, 2, 255] = 255
    packets[0, 3, 0] = 42

    lengths = infer_packet_lengths(packets)
    assert lengths.shape == (1, 4)
    assert lengths.dtype == np.float32
    np.testing.assert_array_equal(lengths, np.array([[0.0, 10.0, 256.0, 1.0]], dtype=np.float32))

    with pytest.raises(ValueError, match="Expected 3D packets"):
        infer_packet_lengths(packets[0])


def test_extract_classical_features_modes() -> None:
    packets = np.zeros((2, 3, 8), dtype=np.uint8)
    packets[0, 0, :4] = 255
    packets[1, 2, 7] = 128

    f_len = extract_classical_features(packets, "lengths")
    f_raw = extract_classical_features(packets, "raw_bytes")
    f_both = extract_classical_features(packets, "lengths_and_bytes")

    assert f_len.shape == (2, 3)
    assert f_raw.shape == (2, 24)
    assert f_both.shape == (2, 27)
    assert f_both[0, 0] == pytest.approx(0.5)
    assert f_raw[1, 23] == pytest.approx(128.0 / 255.0)

    with pytest.raises(ValueError, match="Unsupported classical feature_mode"):
        extract_classical_features(packets, "invalid")


def test_bigram_bpe_tokenizer_fit_on_train_only_and_round_trip(tmp_path: Path) -> None:
    train_packets = np.zeros((6, 2, 8), dtype=np.uint8)
    train_packets[:, 0, :4] = np.array([0xAA, 0xBB, 0xCC, 0xDD], dtype=np.uint8)
    train_packets[:, 1, :4] = np.array([0x11, 0x22, 0x33, 0x44], dtype=np.uint8)

    assert flow_to_bigram_text(train_packets[0]) == "aabb bbcc ccdd 1122 2233 3344"

    tokenizer = BigramBPETokenizer.fit(train_packets, vocab_size=64, min_frequency=2)
    vocab = tokenizer._tokenizer.get_vocab()
    assert "aabb" in vocab
    assert "dead" not in vocab

    tok_path = tmp_path / "tokenizer.json"
    tokenizer.save(tok_path)
    reloaded = BigramBPETokenizer.load(tok_path)

    assert reloaded.vocab_size == tokenizer.vocab_size
    assert reloaded.pad_id == tokenizer.pad_id
    assert reloaded.unk_id == tokenizer.unk_id
    assert reloaded.cls_id == tokenizer.cls_id
    assert reloaded.sep_id == tokenizer.sep_id
    assert reloaded.mask_id == tokenizer.mask_id

    ids_orig, mask_orig = tokenizer.encode_flows(train_packets[:2], max_seq_len=12)
    ids_load, mask_load = reloaded.encode_flows(train_packets[:2], max_seq_len=12)

    np.testing.assert_array_equal(ids_orig, ids_load)
    np.testing.assert_array_equal(mask_orig, mask_load)
    assert ids_orig.shape == (2, 12)
    assert mask_orig.shape == (2, 12)
    assert np.all(ids_orig[:, 0] == tokenizer.cls_id)
    assert np.all(mask_orig[:, 0] == 1)
    assert np.any(ids_orig == tokenizer.sep_id)
    assert np.all(ids_orig[mask_orig == 0] == tokenizer.pad_id)
