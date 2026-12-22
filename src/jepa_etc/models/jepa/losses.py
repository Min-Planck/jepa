from __future__ import annotations

import torch
import torch.nn.functional as F


def jepa_prediction_loss(
    predictions: list[torch.Tensor],
    targets: list[torch.Tensor],
    valid_masks: list[torch.Tensor] | None = None,
    loss_type: str = "smooth_l1",
) -> torch.Tensor:
    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must have the same number of blocks")

    block_losses: list[torch.Tensor] = []
    for idx, (pred, tgt) in enumerate(zip(predictions, targets, strict=True)):
        if loss_type == "smooth_l1":
            elem = F.smooth_l1_loss(pred, tgt, reduction="none").mean(dim=-1)
        elif loss_type == "l1":
            elem = F.l1_loss(pred, tgt, reduction="none").mean(dim=-1)
        elif loss_type == "mse":
            elem = F.mse_loss(pred, tgt, reduction="none").mean(dim=-1)
        else:
            raise ValueError(f"Unsupported JEPA loss_type: {loss_type}")

        if valid_masks is not None:
            mask = valid_masks[idx].to(dtype=elem.dtype)
            denom = mask.sum().clamp_min(1.0)
            block_losses.append((elem * mask).sum() / denom)
        else:
            block_losses.append(elem.mean())

    return torch.stack(block_losses).mean()


def sigreg_loss(
    embeddings: torch.Tensor,
    num_slices: int = 128,
    num_knots: int = 17,
    t_max: float = 3.0,
) -> torch.Tensor:
    """Sliced isotropic Gaussian Epps-Pulley regularizer (LeJEPA SIGReg collapse guard)."""
    if embeddings.ndim != 2:
        embeddings = embeddings.reshape(-1, embeddings.shape[-1])
    n, d = embeddings.shape
    if n < 2:
        return embeddings.new_zeros(())

    directions = torch.randn(d, num_slices, device=embeddings.device, dtype=embeddings.dtype)
    directions = directions / directions.norm(dim=0, keepdim=True).clamp_min(1e-8)
    proj = embeddings @ directions

    knots = torch.linspace(
        -t_max, t_max, num_knots, device=embeddings.device, dtype=embeddings.dtype
    )
    phase = proj.unsqueeze(-1) * knots.view(1, 1, -1)
    ecf_real = torch.cos(phase).mean(dim=0)
    ecf_imag = torch.sin(phase).mean(dim=0)

    target_cf = torch.exp(-0.5 * (knots**2)).view(1, -1)
    weight = torch.exp(-0.5 * (knots**2)).view(1, -1)
    err = ((ecf_real - target_cf) ** 2 + ecf_imag**2) * weight
    return torch.trapezoid(err, knots, dim=-1).mean()
