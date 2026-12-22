from __future__ import annotations

import numpy as np
import pytest
import torch

from jepa_etc.eval.collapse import compute_collapse_metrics
from jepa_etc.eval.metrics import aggregate_run_records, compute_quic_score
from jepa_etc.eval.probes import (
    fit_predict_attentive_probe,
    fit_predict_linear_probe,
    fit_predict_nearest_centroid,
)
from jepa_etc.types import EvalScore, RunRecord


def test_compute_collapse_metrics_collapsed_vs_isotropic() -> None:
    collapsed = torch.ones(32, 16)
    m_col = compute_collapse_metrics(collapsed)
    assert m_col.embed_std_mean == pytest.approx(0.0, abs=1e-6)
    assert m_col.embed_std_min == pytest.approx(0.0, abs=1e-6)
    assert m_col.effective_rank == pytest.approx(1.0, abs=1e-5)
    assert m_col.cosine_sim_mean == pytest.approx(1.0, abs=1e-5)

    torch.manual_seed(0)
    isotropic = torch.randn(256, 16)
    m_iso = compute_collapse_metrics(isotropic)
    assert m_iso.embed_std_mean > 0.8
    assert m_iso.embed_std_min > 0.6
    assert m_iso.effective_rank > 12.0
    assert abs(m_iso.cosine_sim_mean) < 0.1

    tokens_3d = isotropic.view(64, 4, 16)
    m_3d = compute_collapse_metrics(tokens_3d)
    assert m_3d.effective_rank > 12.0

    with pytest.raises(ValueError, match="N >= 2"):
        compute_collapse_metrics(torch.randn(1, 8))


def test_probes_on_separable_token_sequences_with_padding_noise() -> None:
    torch.manual_seed(42)
    labels = np.array([0, 2, 5], dtype=np.int64)
    dim = 12
    seq_len = 6

    def _make_split(n_per_class: int) -> tuple[torch.Tensor, np.ndarray, torch.Tensor]:
        xs: list[torch.Tensor] = []
        ys: list[int] = []
        masks: list[torch.Tensor] = []
        for idx, lbl in enumerate(labels):
            base = torch.zeros(n_per_class, seq_len, dim)
            base[:, :3, idx * 4 : (idx + 1) * 4] = 3.0
            # Put large confounding signal in masked padding positions.
            base[:, 3:, :] = -20.0
            noise = 0.1 * torch.randn(n_per_class, seq_len, dim)
            xs.append(base + noise)
            ys.extend([int(lbl)] * n_per_class)
            m = torch.zeros(n_per_class, seq_len, dtype=torch.long)
            m[:, :3] = 1
            masks.append(m)
        return torch.cat(xs, dim=0), np.asarray(ys, dtype=np.int64), torch.cat(masks, dim=0)

    x_tr, y_tr, m_tr = _make_split(16)
    x_te, y_te, m_te = _make_split(10)

    nc_pred = fit_predict_nearest_centroid(x_tr, y_tr, x_te, m_tr, m_te)
    assert (nc_pred == y_te).mean() == 1.0

    lin_pred = fit_predict_linear_probe(x_tr, y_tr, x_te, m_tr, m_te, epochs=40, lr=0.05, seed=0)
    assert (lin_pred == y_te).mean() == 1.0

    att_pred = fit_predict_attentive_probe(x_tr, y_tr, x_te, m_tr, m_te, epochs=40, lr=0.02, seed=0)
    assert (att_pred == y_te).mean() == 1.0


def test_compute_quic_score_and_aggregate_run_records() -> None:
    y_true = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    y_pred = np.array([0, 1, 1, 2, 2, 2], dtype=np.int64)
    quic = compute_quic_score(y_true, y_pred, quic_labels=(1, 2))
    assert quic is not None
    # On subset [1, 1, 2, 2] vs [1, 2, 2, 2]: acc=3/4, f1(1)=2/3, f1(2)=4/5 -> macro_f1=11/15.
    assert quic.accuracy == pytest.approx(0.75)
    assert quic.macro_f1 == pytest.approx((2.0 / 3.0 + 4.0 / 5.0) / 2.0)

    assert compute_quic_score(np.array([0, 0]), np.array([0, 0]), quic_labels=(1, 2)) is None

    records = [
        RunRecord(
            method="jepa",
            probe="linear",
            fold_id=0,
            ratio=0.1,
            draw_id=0,
            all_classes=EvalScore(accuracy=0.80, macro_f1=0.70),
            quic_only=EvalScore(accuracy=0.60, macro_f1=0.50),
        ),
        RunRecord(
            method="jepa",
            probe="linear",
            fold_id=1,
            ratio=0.1,
            draw_id=0,
            all_classes=EvalScore(accuracy=1.00, macro_f1=0.90),
            quic_only=EvalScore(accuracy=0.80, macro_f1=0.70),
        ),
        RunRecord(
            method="yatc",
            probe="linear",
            fold_id=0,
            ratio=0.1,
            draw_id=0,
            all_classes=EvalScore(accuracy=0.50, macro_f1=0.40),
            quic_only=None,
        ),
    ]
    summary = aggregate_run_records(records)
    assert len(summary) == 2

    jepa_row, yatc_row = summary
    assert jepa_row["method"] == "jepa"
    assert jepa_row["n_runs"] == 2
    assert jepa_row["accuracy_mean"] == pytest.approx(0.90)
    assert jepa_row["accuracy_std"] == pytest.approx(0.10)
    assert jepa_row["macro_f1_mean"] == pytest.approx(0.80)
    assert jepa_row["macro_f1_std"] == pytest.approx(0.10)
    assert jepa_row["quic_accuracy_mean"] == pytest.approx(0.70)
    assert jepa_row["quic_accuracy_std"] == pytest.approx(0.10)
    assert jepa_row["quic_macro_f1_mean"] == pytest.approx(0.60)
    assert jepa_row["quic_macro_f1_std"] == pytest.approx(0.10)

    assert yatc_row["method"] == "yatc"
    assert "quic_accuracy_mean" not in yatc_row


def test_compute_collapse_metrics_mask_and_nonfinite_rejection() -> None:
    torch.manual_seed(0)
    tokens = torch.randn(32, 8, 12)
    mask = torch.zeros(32, 8, dtype=torch.long)
    mask[:, :4] = 1
    expected = compute_collapse_metrics(tokens[:, :4, :])

    noisy = tokens.clone()
    noisy[:, 4:, :] = 1e4
    actual = compute_collapse_metrics(noisy, token_mask=mask)
    assert actual.embed_std_mean == pytest.approx(expected.embed_std_mean, rel=1e-5)
    assert actual.effective_rank == pytest.approx(expected.effective_rank, rel=1e-5)
    assert actual.cosine_sim_mean == pytest.approx(expected.cosine_sim_mean, rel=1e-5)

    bad = tokens.clone()
    bad[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        compute_collapse_metrics(bad)

    bad_inf = tokens.clone()
    bad_inf[0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        compute_collapse_metrics(bad_inf)

    with pytest.raises(ValueError, match="token_mask shape"):
        compute_collapse_metrics(tokens, token_mask=mask[:, :3])


def test_probes_align_inputs_to_train_device() -> None:
    torch.manual_seed(0)
    x_tr = torch.randn(6, 4, 8)
    y_tr = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    x_te = torch.randn(3, 4, 8)
    m_tr = torch.ones(6, 4, dtype=torch.long)
    m_te = torch.ones(3, 4, dtype=torch.long)

    calls: list[torch.device] = []
    orig_to = torch.Tensor.to

    def _spy_to(self, *args, **kwargs):
        if args and isinstance(args[0], torch.device):
            calls.append(args[0])
        elif "device" in kwargs and isinstance(kwargs["device"], torch.device):
            calls.append(kwargs["device"])
        return orig_to(self, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.Tensor, "to", _spy_to)
        fit_predict_nearest_centroid(x_tr, y_tr, x_te, m_tr, m_te)
        assert len(calls) >= 3
        calls.clear()
        fit_predict_linear_probe(x_tr, y_tr, x_te, m_tr, m_te, epochs=2, seed=0)
        assert len(calls) >= 3
        calls.clear()
        fit_predict_attentive_probe(x_tr, y_tr, x_te, m_tr, m_te, epochs=2, seed=0)
        assert len(calls) >= 3
