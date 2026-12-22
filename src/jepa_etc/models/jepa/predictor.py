from __future__ import annotations

import torch
import torch.nn as nn

from jepa_etc.models.jepa.encoders.vit import TransformerBlock, build_2d_sincos_pos_embed


class JEPAPredictor(nn.Module):
    """Narrow bottleneck Transformer predictor that predicts each target block independently."""

    def __init__(
        self,
        num_patches: int,
        grid_h: int,
        grid_w: int,
        encoder_embed_dim: int = 192,
        predictor_embed_dim: int = 96,
        depth: int = 4,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        if predictor_embed_dim > encoder_embed_dim:
            raise ValueError(
                f"Predictor width ({predictor_embed_dim}) should form a bottleneck <= "
                f"encoder width ({encoder_embed_dim})"
            )
        self.num_patches = num_patches
        self.encoder_embed_dim = encoder_embed_dim
        self.predictor_embed_dim = predictor_embed_dim

        self.in_proj = nn.Linear(encoder_embed_dim, predictor_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        pos_embed = build_2d_sincos_pos_embed(predictor_embed_dim, grid_h, grid_w)
        self.register_buffer("pos_embed", pos_embed.unsqueeze(0), persistent=False)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(predictor_embed_dim, num_heads, mlp_ratio=mlp_ratio)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(predictor_embed_dim)
        self.out_proj = nn.Linear(predictor_embed_dim, encoder_embed_dim)

    def predict_block(
        self,
        context_embeddings: torch.Tensor,
        context_indices: torch.Tensor,
        target_indices: torch.Tensor,
    ) -> torch.Tensor:
        b = context_embeddings.shape[0]
        ctx = self.in_proj(context_embeddings)
        pos = self.pos_embed.expand(b, -1, -1)

        ctx_pos = torch.gather(
            pos,
            dim=1,
            index=context_indices.unsqueeze(-1).expand(-1, -1, self.predictor_embed_dim),
        )
        tgt_pos = torch.gather(
            pos,
            dim=1,
            index=target_indices.unsqueeze(-1).expand(-1, -1, self.predictor_embed_dim),
        )

        ctx_tokens = ctx + ctx_pos
        tgt_tokens = self.mask_token.expand(b, target_indices.shape[1], -1) + tgt_pos

        seq = torch.cat([ctx_tokens, tgt_tokens], dim=1)
        for blk in self.blocks:
            seq = blk(seq)
        seq = self.norm(seq)

        pred_targets = seq[:, ctx_tokens.shape[1] :, :]
        return self.out_proj(pred_targets)

    def forward(
        self,
        context_embeddings: torch.Tensor,
        context_indices: torch.Tensor,
        target_masks: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        return [
            self.predict_block(context_embeddings, context_indices, tgt_idx)
            for tgt_idx in target_masks
        ]
