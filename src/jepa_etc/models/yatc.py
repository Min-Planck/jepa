from __future__ import annotations

import torch
import torch.nn as nn

from jepa_etc.models.jepa.encoders.vit import (
    TransformerBlock,
    ViTEncoder,
    build_2d_sincos_pos_embed,
)


class YaTCMAE(nn.Module):
    """PyTorch 2.x MAE Traffic Transformer matching NSSL-SJTU/YaTC on a shared ViT backbone."""

    def __init__(
        self,
        input_height: int = 20,
        input_width: int = 256,
        patch_size: tuple[int, int] = (1, 16),
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 6,
        decoder_embed_dim: int = 96,
        decoder_depth: int = 4,
        decoder_num_heads: int = 6,
        mlp_ratio: float = 4.0,
        mask_ratio: float = 0.90,
    ) -> None:
        super().__init__()
        self.encoder = ViTEncoder(
            input_height=input_height,
            input_width=input_width,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
        )
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.patch_dim = patch_size[0] * patch_size[1]

        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        dec_pos = build_2d_sincos_pos_embed(
            decoder_embed_dim, self.encoder.grid_h, self.encoder.grid_w
        )
        self.register_buffer("decoder_pos_embed", dec_pos.unsqueeze(0), persistent=False)

        self.decoder_blocks = nn.ModuleList(
            [
                TransformerBlock(decoder_embed_dim, decoder_num_heads, mlp_ratio=mlp_ratio)
                for _ in range(decoder_depth)
            ]
        )
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, self.patch_dim)

    def patchify(self, grids: torch.Tensor) -> torch.Tensor:
        b, _, h, w = grids.shape
        ph, pw = self.patch_size
        gh, gw = h // ph, w // pw
        return grids.reshape(b, gh, ph, gw, pw).permute(0, 1, 3, 2, 4).reshape(b, gh * gw, ph * pw)

    def random_masking(
        self,
        tokens: torch.Tensor,
        mask_ratio: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n, d = tokens.shape
        len_keep = max(1, int(n * (1.0 - mask_ratio)))
        noise = torch.rand(b, n, device=tokens.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep = ids_shuffle[:, :len_keep]
        visible = torch.gather(tokens, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, d))

        mask = torch.ones(b, n, device=tokens.device)
        mask[:, :len_keep] = 0.0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return visible, mask, ids_restore

    def forward_pretrain(
        self,
        grids: torch.Tensor,
        mask_ratio: float | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        ratio = self.mask_ratio if mask_ratio is None else mask_ratio
        tokens = self.encoder.patchify_tokens(grids)
        visible, mask, ids_restore = self.random_masking(tokens, ratio)

        for blk in self.encoder.blocks:
            visible = blk(visible)
        latent = self.encoder.norm(visible)

        dec = self.decoder_embed(latent)
        n_masked = ids_restore.shape[1] - dec.shape[1]
        mask_tokens = self.mask_token.expand(dec.shape[0], n_masked, -1)
        dec_full = torch.cat([dec, mask_tokens], dim=1)
        dec_full = torch.gather(
            dec_full,
            dim=1,
            index=ids_restore.unsqueeze(-1).expand(-1, -1, dec.shape[-1]),
        )
        dec_full = dec_full + self.decoder_pos_embed

        for blk in self.decoder_blocks:
            dec_full = blk(dec_full)
        pred = self.decoder_pred(self.decoder_norm(dec_full))

        target = self.patchify(grids)
        loss_per_patch = ((pred - target) ** 2).mean(dim=-1)
        loss = (loss_per_patch * mask).sum() / mask.sum().clamp_min(1.0)
        return loss, {"loss": float(loss.detach().item())}

    def encode_features(
        self,
        batch: torch.Tensor,
        last_n_layers: int = 1,
    ) -> torch.Tensor:
        return self.encoder.encode_features(batch, last_n_layers=last_n_layers)


def build_yatc_from_config(
    cfg: dict,
    input_height: int,
    input_width: int,
) -> YaTCMAE:
    m = cfg["model"]
    ph, pw = tuple(cfg.get("patch_size", [1, 16]))
    return YaTCMAE(
        input_height=input_height,
        input_width=input_width,
        patch_size=(ph, pw),
        embed_dim=int(m["embed_dim"]),
        depth=int(m["depth"]),
        num_heads=int(m["num_heads"]),
        decoder_embed_dim=int(m["decoder_embed_dim"]),
        decoder_depth=int(m["decoder_depth"]),
        decoder_num_heads=int(m["decoder_num_heads"]),
        mlp_ratio=float(m.get("mlp_ratio", 4.0)),
        mask_ratio=float(m.get("mask_ratio", 0.90)),
    )
