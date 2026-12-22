from __future__ import annotations

import pytest
import torch

from jepa_etc.models.jepa.collators import MultiBlockMaskCollator, PacketBlockMaskCollator
from jepa_etc.models.jepa.losses import jepa_prediction_loss, sigreg_loss
from jepa_etc.models.jepa.model import build_jepa_from_config
from jepa_etc.training.schedulers import cosine_lr_schedule, linear_schedule


def _tiny_jepa_cfg(encoder_type: str = "vit") -> dict:
    return {
        "patch_size": [1, 16],
        "encoder": {
            "type": encoder_type,
            "embed_dim": 32,
            "depth": 4,
            "num_heads": 4,
            "mlp_ratio": 2.0,
            "lstm_layers": 1,
            "bidirectional": True,
        },
        "predictor": {
            "embed_dim": 16,
            "depth": 2,
            "num_heads": 4,
            "mlp_ratio": 2.0,
        },
    }


def test_multi_block_mask_collator_invariants() -> None:
    grids = [torch.rand(1, 8, 64) for _ in range(4)]
    grids[0][:, 4:, :] = 0.0

    collator = MultiBlockMaskCollator(
        grid_h=8,
        grid_w=4,
        patch_size=(1, 16),
        num_targets=3,
        target_scale=(0.15, 0.25),
        target_aspect_ratio=(0.75, 1.5),
        context_scale=(0.85, 1.0),
        exclude_padding=True,
        seed=123,
    )
    batch = collator(grids)

    assert batch.grids.shape == (4, 1, 8, 64)
    assert batch.context_masks.ndim == 2 and batch.context_masks.shape[0] == 4
    assert len(batch.target_masks) == 3
    assert len(batch.target_valid_masks) == 3

    tgt_len = batch.target_masks[0].shape[1]
    for t_mask, v_mask in zip(batch.target_masks, batch.target_valid_masks, strict=True):
        assert t_mask.shape == (4, tgt_len)
        assert v_mask.shape == (4, tgt_len)
        assert v_mask.dtype == torch.bool

    for i in range(4):
        ctx_set = set(batch.context_masks[i].tolist())
        tgt_union: set[int] = set()
        for t_mask, v_mask in zip(batch.target_masks, batch.target_valid_masks, strict=True):
            tgt_union.update(t_mask[i].tolist())
            if i == 0:
                rows = t_mask[i] // 4
                expected_valid = rows < 4
                assert torch.equal(v_mask[i], expected_valid)
        assert ctx_set.isdisjoint(tgt_union)


def test_packet_block_mask_collator_invariants() -> None:
    grids = [torch.ones(1, 10, 64) for _ in range(3)]
    grids[1][:, 6:, :] = 0.0

    collator = PacketBlockMaskCollator(
        grid_h=10,
        grid_w=4,
        patch_size=(1, 16),
        num_targets=2,
        target_packets_per_block=2,
        exclude_padding=True,
        seed=9,
    )
    batch = collator(grids)

    assert batch.context_masks.shape[0] == 3
    assert len(batch.target_masks) == 2

    for t_mask in batch.target_masks:
        assert t_mask.shape == (3, 2 * 4)
        for i in range(3):
            rows = sorted({idx // 4 for idx in t_mask[i].tolist()})
            assert len(rows) == 2 and rows[1] - rows[0] == 1

    for i in range(3):
        ctx_set = set(batch.context_masks[i].tolist())
        tgt_union = {idx for t_mask in batch.target_masks for idx in t_mask[i].tolist()}
        assert ctx_set.isdisjoint(tgt_union)
        if i == 1:
            for t_mask, v_mask in zip(batch.target_masks, batch.target_valid_masks, strict=True):
                expected_valid = (t_mask[i] // 4) < 6
                assert torch.equal(v_mask[i], expected_valid)


def test_jepa_stop_grad_ema_and_target_encoder_features() -> None:
    torch.manual_seed(0)
    model = build_jepa_from_config(_tiny_jepa_cfg("vit"), input_height=8, input_width=64)

    for p in model.target_encoder.parameters():
        assert not p.requires_grad

    collator = MultiBlockMaskCollator(grid_h=8, grid_w=4, patch_size=(1, 16), num_targets=2, seed=0)
    batch = collator([torch.rand(1, 8, 64) for _ in range(4)])

    target_before = [p.clone() for p in model.target_encoder.parameters()]
    loss, metrics = model.forward_pretrain(batch, loss_type="smooth_l1", sigreg_weight=0.1)
    assert torch.isfinite(loss)
    assert metrics["sigreg_loss"] >= 0.0
    loss.backward()

    assert all(p.grad is None for p in model.target_encoder.parameters())
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.context_encoder.parameters()
    )
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.predictor.parameters()
    )

    # Perturb context encoder weights; encode_features must still read frozen target_encoder.
    x = torch.rand(2, 1, 8, 64)
    model.eval()
    feat_l1_before = model.encode_features(x, last_n_layers=1)
    feat_l4_before = model.encode_features(x, last_n_layers=4)
    assert feat_l1_before.shape == (2, 32, 32)
    assert feat_l4_before.shape == (2, 32, 128)

    with torch.no_grad():
        for p in model.context_encoder.parameters():
            p.add_(0.5)

    assert torch.equal(model.encode_features(x, last_n_layers=1), feat_l1_before)
    assert torch.equal(model.encode_features(x, last_n_layers=4), feat_l4_before)

    # momentum=1.0 keeps target unchanged; momentum=0.5 moves strictly closer; momentum=0.0 matches exactly.
    model.update_ema(1.0)
    for p_old, p_new in zip(target_before, model.target_encoder.parameters(), strict=True):
        assert torch.equal(p_old, p_new)

    def _l2_gap() -> float:
        return sum(
            float((pc - pt).norm().item())
            for pc, pt in zip(
                model.context_encoder.parameters(),
                model.target_encoder.parameters(),
                strict=True,
            )
        )

    gap0 = _l2_gap()
    model.update_ema(0.5)
    gap1 = _l2_gap()
    assert gap1 == pytest.approx(0.5 * gap0, rel=1e-4)

    model.update_ema(0.0)
    assert _l2_gap() == pytest.approx(0.0, abs=1e-6)
    assert not torch.equal(model.encode_features(x, last_n_layers=1), feat_l1_before)
    with torch.no_grad():
        ctx_feat = model.context_encoder.encode_features(x, last_n_layers=1)
        tgt_feat = model.encode_features(x, last_n_layers=1)
    assert torch.allclose(tgt_feat, ctx_feat)


def test_jepa_prediction_loss_and_sigreg_gradients() -> None:
    pred = [torch.zeros(2, 4, 8)]
    tgt = [torch.tensor([[[0.0] * 8] * 2 + [[10.0] * 8] * 2] * 2)]
    valid = [torch.tensor([[True, True, False, False], [True, True, False, False]])]

    assert jepa_prediction_loss(pred, tgt, valid_masks=valid, loss_type="mse").item() == 0.0
    assert jepa_prediction_loss(pred, tgt, valid_masks=valid, loss_type="l1").item() == 0.0
    assert jepa_prediction_loss(
        pred, tgt, valid_masks=None, loss_type="mse"
    ).item() == pytest.approx(50.0)

    with pytest.raises(ValueError, match="same number of blocks"):
        jepa_prediction_loss(pred, [], loss_type="mse")
    with pytest.raises(ValueError, match="Unsupported JEPA loss_type"):
        jepa_prediction_loss(pred, tgt, loss_type="huber")

    torch.manual_seed(0)
    emb = torch.randn(32, 16, requires_grad=True)
    reg_iso = sigreg_loss(emb)
    assert torch.isfinite(reg_iso)
    reg_iso.backward()
    assert emb.grad is not None and torch.isfinite(emb.grad).all()
    assert emb.grad.abs().sum().item() > 0.0

    collapsed = torch.ones(32, 16)
    reg_col = sigreg_loss(collapsed)
    assert reg_col.item() > reg_iso.item()


def test_jepa_cnn_lstm_encoder_smoke() -> None:
    torch.manual_seed(1)
    model = build_jepa_from_config(_tiny_jepa_cfg("cnn_lstm"), input_height=6, input_width=32)
    grids = torch.rand(2, 1, 6, 32)
    collator = PacketBlockMaskCollator(
        grid_h=6,
        grid_w=1,
        patch_size=(1, 32),
        num_targets=1,
        target_packets_per_block=2,
        seed=1,
    )
    batch = collator([grids[0], grids[1]])
    loss, _ = model.forward_pretrain(batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.context_encoder.parameters()
    )

    feats = model.encode_features(grids)
    assert feats.shape == (2, 6, 32)


def test_schedulers_boundary_values() -> None:
    assert cosine_lr_schedule(
        0, total_steps=1, warmup_steps=0, base_lr=0.1, min_lr=0.01
    ) == pytest.approx(0.1)
    assert cosine_lr_schedule(
        0, total_steps=10, warmup_steps=4, base_lr=1.0, min_lr=0.0
    ) == pytest.approx(0.25)
    assert cosine_lr_schedule(
        3, total_steps=10, warmup_steps=4, base_lr=1.0, min_lr=0.0
    ) == pytest.approx(1.0)
    assert cosine_lr_schedule(
        4, total_steps=10, warmup_steps=4, base_lr=1.0, min_lr=0.0
    ) == pytest.approx(1.0)
    assert cosine_lr_schedule(
        7, total_steps=10, warmup_steps=4, base_lr=1.0, min_lr=0.0
    ) == pytest.approx(0.5)
    assert cosine_lr_schedule(
        10, total_steps=10, warmup_steps=4, base_lr=1.0, min_lr=0.1
    ) == pytest.approx(0.1)
    assert cosine_lr_schedule(
        99, total_steps=10, warmup_steps=4, base_lr=1.0, min_lr=0.1
    ) == pytest.approx(0.1)

    assert linear_schedule(0, total_steps=1, start_val=0.2, end_val=0.8) == pytest.approx(0.8)
    assert linear_schedule(-5, total_steps=5, start_val=0.2, end_val=1.0) == pytest.approx(0.2)
    assert linear_schedule(0, total_steps=5, start_val=0.2, end_val=1.0) == pytest.approx(0.2)
    assert linear_schedule(2, total_steps=5, start_val=0.2, end_val=1.0) == pytest.approx(0.6)
    assert linear_schedule(4, total_steps=5, start_val=0.2, end_val=1.0) == pytest.approx(1.0)
    assert linear_schedule(10, total_steps=5, start_val=0.2, end_val=1.0) == pytest.approx(1.0)


def test_collators_uniform_subsampling_and_full_cover_guards() -> None:
    grids = [torch.rand(1, 4, 64) for _ in range(4)]

    full_cover_mb = MultiBlockMaskCollator(
        grid_h=4,
        grid_w=4,
        patch_size=(1, 16),
        num_targets=1,
        target_scale=(1.0, 1.0),
        target_aspect_ratio=(1.0, 1.0),
        seed=0,
    )
    with pytest.raises(ValueError, match="disjoint context"):
        full_cover_mb(grids)

    with pytest.raises(ValueError, match="grid_h >= 2"):
        PacketBlockMaskCollator(grid_h=1, grid_w=2, patch_size=(1, 16))
    with pytest.raises(ValueError, match="num_targets >= 1"):
        PacketBlockMaskCollator(grid_h=4, grid_w=2, patch_size=(1, 16), num_targets=0)

    full_cover_pb = PacketBlockMaskCollator(
        grid_h=4,
        grid_w=2,
        patch_size=(1, 16),
        num_targets=20,
        target_packets_per_block=3,
        seed=0,
    )
    with pytest.raises(ValueError, match="disjoint context rows"):
        full_cover_pb([torch.rand(1, 4, 32)])

    # Check tail rows are uniformly sampled rather than systematically truncated.
    pb = PacketBlockMaskCollator(
        grid_h=10,
        grid_w=1,
        patch_size=(1, 32),
        num_targets=2,
        target_packets_per_block=2,
        exclude_padding=False,
        seed=42,
    )
    sample_grids = [torch.ones(1, 10, 32) for _ in range(8)]
    row_counts = torch.zeros(10, dtype=torch.long)
    for _ in range(200):
        batch = pb(sample_grids)
        for i in range(8):
            ctx_set = set(batch.context_masks[i].tolist())
            tgt_set = {idx for t in batch.target_masks for idx in t[i].tolist()}
            assert ctx_set.isdisjoint(tgt_set)
            for idx in batch.context_masks[i].tolist():
                row_counts[idx] += 1
    assert row_counts[9].item() > 0.7 * row_counts[0].item()


def test_cnn_lstm_patch_size_and_last_n_layers_guard() -> None:
    model = build_jepa_from_config(_tiny_jepa_cfg("cnn_lstm"), input_height=6, input_width=32)
    assert model.context_encoder.patch_size == (1, 32)
    grids = torch.rand(2, 1, 6, 32)
    with pytest.raises(ValueError, match="last_n_layers=1"):
        model.encode_features(grids, last_n_layers=2)
