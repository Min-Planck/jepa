from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from jepa_etc.types import CollapseMetrics


@torch.no_grad()
def compute_collapse_metrics(
    embeddings: torch.Tensor,
    max_cosine_samples: int = 512,
    token_mask: torch.Tensor | None = None,
) -> CollapseMetrics:
    """Measure representation collapse via per-dim std, RankMe effective rank, and pairwise cosine."""
    x = embeddings.detach().float()
    if not torch.isfinite(x).all():
        raise ValueError("Embeddings contain non-finite values")
    if x.ndim == 3:
        if token_mask is None:
            x = x.mean(dim=1)
        else:
            if token_mask.shape != x.shape[:2]:
                raise ValueError(
                    f"token_mask shape {tuple(token_mask.shape)} does not match "
                    f"embeddings prefix {tuple(x.shape[:2])}"
                )
            mask = token_mask.to(device=x.device, dtype=x.dtype).unsqueeze(-1)
            x = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
    elif token_mask is not None:
        raise ValueError(f"token_mask is only valid for 3D embeddings, got {tuple(x.shape)}")
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError(f"Expected 2D embeddings with N >= 2, got {tuple(x.shape)}")

    std = x.std(dim=0, unbiased=False)
    std_mean = float(std.mean().item())
    std_min = float(std.min().item())

    centered = x - x.mean(dim=0, keepdim=True)
    singular_vals = torch.linalg.svdvals(centered)
    sv_sum = singular_vals.sum()
    if float(sv_sum.item()) <= 1e-12:
        eff_rank = 1.0
    else:
        probs = (singular_vals / sv_sum).clamp_min(1e-12)
        entropy = float(-(probs * probs.log()).sum().item())
        eff_rank = float(math.exp(entropy))

    sample = x[:max_cosine_samples]
    normed = F.normalize(sample, dim=-1, eps=1e-8)
    sim_mat = normed @ normed.T
    n = sim_mat.shape[0]
    off_diag_sum = sim_mat.sum() - sim_mat.diagonal().sum()
    cosine_mean = float((off_diag_sum / max(1, n * (n - 1))).item())

    return CollapseMetrics(
        embed_std_mean=std_mean,
        embed_std_min=std_min,
        effective_rank=eff_rank,
        cosine_sim_mean=cosine_mean,
    )
