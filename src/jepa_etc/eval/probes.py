from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _pool_tokens(
    tokens: torch.Tensor,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if tokens.ndim == 2:
        return tokens
    if token_mask is None:
        return tokens.mean(dim=1)
    mask = token_mask.unsqueeze(-1).to(dtype=tokens.dtype)
    return (tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)


@torch.no_grad()
def fit_predict_nearest_centroid(
    train_tokens: torch.Tensor,
    y_train: np.ndarray,
    test_tokens: torch.Tensor,
    train_mask: torch.Tensor | None = None,
    test_mask: torch.Tensor | None = None,
) -> np.ndarray:
    device = train_tokens.device
    test_tokens = test_tokens.to(device)
    train_mask = train_mask.to(device) if train_mask is not None else None
    test_mask = test_mask.to(device) if test_mask is not None else None

    z_train = F.normalize(_pool_tokens(train_tokens, train_mask).float(), dim=-1, eps=1e-8)
    z_test = F.normalize(_pool_tokens(test_tokens, test_mask).float(), dim=-1, eps=1e-8)

    classes = np.unique(y_train)
    centroids: list[torch.Tensor] = []
    for cls in classes:
        cls_idx = torch.as_tensor(np.flatnonzero(y_train == cls), device=z_train.device)
        centroid = F.normalize(z_train[cls_idx].mean(dim=0, keepdim=True), dim=-1, eps=1e-8)
        centroids.append(centroid)

    centroid_mat = torch.cat(centroids, dim=0)
    sims = z_test @ centroid_mat.T
    pred_idx = sims.argmax(dim=-1).cpu().numpy()
    return classes[pred_idx]


def fit_predict_linear_probe(
    train_tokens: torch.Tensor,
    y_train: np.ndarray,
    test_tokens: torch.Tensor,
    train_mask: torch.Tensor | None = None,
    test_mask: torch.Tensor | None = None,
    epochs: int = 50,
    lr: float = 0.01,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> np.ndarray:
    torch.manual_seed(seed)
    device = train_tokens.device
    test_tokens = test_tokens.to(device)
    train_mask = train_mask.to(device) if train_mask is not None else None
    test_mask = test_mask.to(device) if test_mask is not None else None
    classes = np.unique(y_train)
    cls_to_idx = {int(c): i for i, c in enumerate(classes)}
    y_train_t = torch.tensor([cls_to_idx[int(y)] for y in y_train], dtype=torch.long, device=device)

    x_train = _pool_tokens(train_tokens.detach(), train_mask).float()
    x_test = _pool_tokens(test_tokens.detach(), test_mask).float()

    mean = x_train.mean(dim=0, keepdim=True)
    std = x_train.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    head = nn.Linear(x_train.shape[-1], len(classes)).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)

    head.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = F.cross_entropy(head(x_train), y_train_t)
        loss.backward()
        optimizer.step()

    head.eval()
    with torch.no_grad():
        pred_idx = head(x_test).argmax(dim=-1).cpu().numpy()
    return classes[pred_idx]


class AttentiveProbeHead(nn.Module):
    """Single-layer cross-attention pooling probe (V-JEPA / I-JEPA diagnostic)."""

    def __init__(self, embed_dim: int, num_classes: int, num_heads: int = 4) -> None:
        super().__init__()
        heads = num_heads
        while heads > 1 and embed_dim % heads != 0:
            heads -= 1
        self.query = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.query, std=0.02)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=heads,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(
        self,
        tokens: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self.query.expand(tokens.shape[0], -1, -1)
        pooled, _ = self.cross_attn(
            q,
            tokens,
            tokens,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        return self.classifier(self.norm(pooled.squeeze(1)))


def fit_predict_attentive_probe(
    train_tokens: torch.Tensor,
    y_train: np.ndarray,
    test_tokens: torch.Tensor,
    train_mask: torch.Tensor | None = None,
    test_mask: torch.Tensor | None = None,
    epochs: int = 50,
    lr: float = 0.003,
    weight_decay: float = 1e-4,
    batch_size: int = 64,
    seed: int = 42,
) -> np.ndarray:
    torch.manual_seed(seed)
    device = train_tokens.device
    test_tokens = test_tokens.to(device)
    train_mask = train_mask.to(device) if train_mask is not None else None
    test_mask = test_mask.to(device) if test_mask is not None else None
    classes = np.unique(y_train)
    cls_to_idx = {int(c): i for i, c in enumerate(classes)}
    y_train_t = torch.tensor([cls_to_idx[int(y)] for y in y_train], dtype=torch.long, device=device)

    x_train = train_tokens.detach().float()
    x_test = test_tokens.detach().float()
    if x_train.ndim == 2:
        x_train = x_train.unsqueeze(1)
        x_test = x_test.unsqueeze(1)

    train_kpm = (train_mask == 0) if train_mask is not None else None
    test_kpm = (test_mask == 0) if test_mask is not None else None

    probe = AttentiveProbeHead(x_train.shape[-1], len(classes)).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)

    n = x_train.shape[0]
    probe.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            kpm = train_kpm[idx] if train_kpm is not None else None
            logits = probe(x_train[idx], key_padding_mask=kpm)
            loss = F.cross_entropy(logits, y_train_t[idx])
            loss.backward()
            optimizer.step()

    probe.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, x_test.shape[0], batch_size):
            end = start + batch_size
            kpm = test_kpm[start:end] if test_kpm is not None else None
            logits = probe(x_test[start:end], key_padding_mask=kpm)
            preds.append(logits.argmax(dim=-1).cpu().numpy())

    pred_idx = np.concatenate(preds, axis=0)
    return classes[pred_idx]
