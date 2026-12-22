from __future__ import annotations

import numpy as np
import pytest
import torch

from jepa_etc.models.classical import fit_predict_label_spreading, fit_predict_random_forest
from jepa_etc.models.et_bert import ETBERTModel
from jepa_etc.models.yatc import YaTCMAE


def test_yatc_mae_90pct_mask_forward_backward_and_encode() -> None:
    torch.manual_seed(0)
    model = YaTCMAE(
        input_height=8,
        input_width=64,
        patch_size=(1, 16),
        embed_dim=32,
        depth=4,
        num_heads=4,
        decoder_embed_dim=16,
        decoder_depth=2,
        decoder_num_heads=4,
        mlp_ratio=2.0,
        mask_ratio=0.90,
    )
    grids = torch.rand(3, 1, 8, 64)

    tokens = model.encoder.patchify_tokens(grids)
    visible, mask, _ = model.random_masking(tokens, mask_ratio=0.90)
    assert visible.shape == (3, 3, 32)
    assert mask.shape == (3, 32)
    assert torch.all(mask.sum(dim=1) == 29)

    loss, metrics = model.forward_pretrain(grids)
    assert torch.isfinite(loss)
    assert metrics["loss"] == pytest.approx(loss.item())
    loss.backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.encoder.parameters()
    )
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.decoder_blocks.parameters()
    )

    model.eval()
    assert model.encode_features(grids, last_n_layers=1).shape == (3, 32, 32)
    assert model.encode_features(grids, last_n_layers=4).shape == (3, 32, 128)


@pytest.mark.parametrize("use_sbp", [False, True])
def test_et_bert_mbm_and_optional_sbp_smoke(use_sbp: bool) -> None:
    torch.manual_seed(0)
    model = ETBERTModel(
        vocab_size=32,
        max_seq_len=24,
        embed_dim=32,
        depth=4,
        num_heads=4,
        mlp_ratio=2.0,
        pad_id=0,
        cls_id=2,
        sep_id=3,
        mask_id=4,
        mask_prob=0.15,
        use_sbp=use_sbp,
    )
    input_ids = torch.randint(5, 32, (4, 16))
    input_ids[:, 0] = 2
    input_ids[:, -1] = 3
    attention_mask = torch.ones_like(input_ids)
    input_ids[0, -3:] = 0
    attention_mask[0, -3:] = 0
    sbp_labels = torch.tensor([0, 1, 0, 1], dtype=torch.long) if use_sbp else None

    loss, metrics = model.forward_pretrain(input_ids, attention_mask, sbp_labels=sbp_labels)
    assert torch.isfinite(loss)
    if use_sbp:
        assert metrics["sbp_loss"] > 0.0
    else:
        assert metrics["sbp_loss"] == 0.0
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    model.eval()
    assert model.encode_features((input_ids, attention_mask), last_n_layers=1).shape == (4, 16, 32)
    assert model.encode_features(input_ids, last_n_layers=4).shape == (4, 16, 128)


def test_classical_baselines_on_separable_features() -> None:
    rng = np.random.default_rng(42)
    centers = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]], dtype=np.float32)

    def _sample(n_per_class: int) -> tuple[np.ndarray, np.ndarray]:
        xs = [centers[c] + rng.normal(scale=0.3, size=(n_per_class, 2)) for c in range(3)]
        ys = [np.full(n_per_class, c, dtype=np.int64) for c in range(3)]
        return np.concatenate(xs, axis=0).astype(np.float32), np.concatenate(ys, axis=0)

    x_ft, y_ft = _sample(12)
    x_unlabel, _ = _sample(20)
    x_test, y_test = _sample(15)

    rf_pred = fit_predict_random_forest(x_ft, y_ft, x_test, n_estimators=50, seed=42, n_jobs=1)
    assert (rf_pred == y_test).mean() == 1.0

    ls_pred = fit_predict_label_spreading(
        x_ft, y_ft, x_unlabel, x_test, kernel="knn", n_neighbors=5
    )
    assert (ls_pred == y_test).mean() == 1.0

    ls_pred_empty = fit_predict_label_spreading(
        x_ft, y_ft, np.empty((0, 2), dtype=np.float32), x_test, kernel="knn", n_neighbors=5
    )
    assert (ls_pred_empty == y_test).mean() == 1.0


def test_et_bert_empty_mask_zero_loss_sbp_guard_and_masked_only_mlm() -> None:
    torch.manual_seed(0)
    model = ETBERTModel(
        vocab_size=32,
        max_seq_len=16,
        embed_dim=16,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
        pad_id=0,
        cls_id=2,
        sep_id=3,
        mask_id=4,
        mask_prob=0.15,
        use_sbp=True,
    )
    input_ids = torch.tensor([[2, 3, 0, 0], [2, 3, 0, 0]], dtype=torch.long)
    attention_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 0, 0]], dtype=torch.long)

    with pytest.raises(ValueError, match="sbp_labels"):
        model.forward_pretrain(input_ids, attention_mask, sbp_labels=None)

    model_no_sbp = ETBERTModel(
        vocab_size=32,
        max_seq_len=16,
        embed_dim=16,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
        pad_id=0,
        cls_id=2,
        sep_id=3,
        mask_id=4,
        mask_prob=0.15,
        use_sbp=False,
    )
    loss, metrics = model_no_sbp.forward_pretrain(input_ids, attention_mask)
    assert torch.isfinite(loss)
    assert loss.item() == 0.0
    assert metrics["mbm_loss"] == 0.0
    loss.backward()
    assert any(p.grad is not None for p in model_no_sbp.parameters())

    seen_rows: list[int] = []

    def _hook(_mod, inp, _out) -> None:
        seen_rows.append(int(inp[0].shape[0]))

    handle = model_no_sbp.mlm_head.register_forward_hook(_hook)
    try:
        real_ids = torch.randint(5, 32, (4, 12))
        real_ids[:, 0] = 2
        real_ids[:, -1] = 3
        real_mask = torch.ones_like(real_ids)
        loss_real, _ = model_no_sbp.forward_pretrain(real_ids, real_mask)
        assert torch.isfinite(loss_real)
    finally:
        handle.remove()
    assert len(seen_rows) == 1
    assert 1 <= seen_rows[0] < 4 * 12
