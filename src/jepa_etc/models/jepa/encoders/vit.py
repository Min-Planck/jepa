from __future__ import annotations

import math

import torch
import torch.nn as nn


def build_2d_sincos_pos_embed(
    embed_dim: int,
    grid_h: int,
    grid_w: int,
) -> torch.Tensor:
    if embed_dim % 4 != 0:
        raise ValueError(f"embed_dim must be divisible by 4 for 2D sin-cos, got {embed_dim}")
    half = embed_dim // 2
    quarter = half // 2

    omega = torch.arange(quarter, dtype=torch.float32) / quarter
    omega = 1.0 / (10000.0**omega)

    ys = torch.arange(grid_h, dtype=torch.float32)
    xs = torch.arange(grid_w, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

    out_y = torch.einsum("n,d->nd", grid_y.reshape(-1), omega)
    out_x = torch.einsum("n,d->nd", grid_x.reshape(-1), omega)

    emb_y = torch.cat([torch.sin(out_y), torch.cos(out_y)], dim=1)
    emb_x = torch.cat([torch.sin(out_x), torch.cos(out_x)], dim=1)
    return torch.cat([emb_y, emb_x], dim=1)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        normed = self.norm1(x)
        attn_out, _ = self.attn(
            normed,
            normed,
            normed,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class ViTEncoder(nn.Module):
    """No-[CLS] Vision Transformer matching I-JEPA's masked-context / full-target contract."""

    def __init__(
        self,
        input_height: int = 20,
        input_width: int = 256,
        patch_size: tuple[int, int] = (1, 16),
        in_channels: int = 1,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        ph, pw = patch_size
        if input_height % ph != 0 or input_width % pw != 0:
            raise ValueError(
                f"Input ({input_height}, {input_width}) must be divisible by patch_size {patch_size}"
            )
        self.input_height = input_height
        self.input_width = input_width
        self.patch_size = (ph, pw)
        self.grid_h = input_height // ph
        self.grid_w = input_width // pw
        self.num_patches = self.grid_h * self.grid_w
        self.embed_dim = embed_dim

        self.patch_embed = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )
        pos_embed = build_2d_sincos_pos_embed(embed_dim, self.grid_h, self.grid_w)
        self.register_buffer("pos_embed", pos_embed.unsqueeze(0), persistent=False)

        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                fan_in = m.in_channels * m.kernel_size[0] * m.kernel_size[1]
                nn.init.normal_(m.weight, std=math.sqrt(1.0 / fan_in))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def patchify_tokens(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        return tokens + self.pos_embed

    def encode_full(
        self,
        x: torch.Tensor,
        last_n_layers: int = 1,
    ) -> torch.Tensor:
        tokens = self.patchify_tokens(x)
        if last_n_layers <= 1:
            for blk in self.blocks:
                tokens = blk(tokens)
            return self.norm(tokens)

        collected: list[torch.Tensor] = []
        start_idx = max(0, len(self.blocks) - last_n_layers)
        for idx, blk in enumerate(self.blocks):
            tokens = blk(tokens)
            if idx >= start_idx:
                collected.append(self.norm(tokens))
        return torch.cat(collected, dim=-1)

    def encode_masked(
        self,
        x: torch.Tensor,
        context_indices: torch.Tensor,
    ) -> torch.Tensor:
        tokens = self.patchify_tokens(x)
        gather_idx = context_indices.unsqueeze(-1).expand(-1, -1, self.embed_dim)
        visible = torch.gather(tokens, dim=1, index=gather_idx)
        for blk in self.blocks:
            visible = blk(visible)
        return self.norm(visible)

    def encode_features(
        self,
        batch: torch.Tensor,
        last_n_layers: int = 1,
    ) -> torch.Tensor:
        return self.encode_full(batch, last_n_layers=last_n_layers)
