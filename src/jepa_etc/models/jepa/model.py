from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_etc.models.jepa.collators import JEPABatch
from jepa_etc.models.jepa.encoders.cnn_lstm import CNNLSTMEncoder
from jepa_etc.models.jepa.encoders.vit import ViTEncoder
from jepa_etc.models.jepa.losses import jepa_prediction_loss, sigreg_loss
from jepa_etc.models.jepa.predictor import JEPAPredictor


class JEPAModel(nn.Module):
    """I-JEPA model: online context encoder, stop-grad EMA target encoder, bottleneck predictor."""

    def __init__(
        self,
        context_encoder: ViTEncoder | CNNLSTMEncoder,
        predictor: JEPAPredictor,
    ) -> None:
        super().__init__()
        self.context_encoder = context_encoder
        self.target_encoder = copy.deepcopy(context_encoder)
        for param in self.target_encoder.parameters():
            param.requires_grad_(False)
        self.predictor = predictor
        self.embed_dim = context_encoder.embed_dim

    @torch.no_grad()
    def update_ema(self, momentum: float) -> None:
        for param_c, param_t in zip(
            self.context_encoder.parameters(),
            self.target_encoder.parameters(),
            strict=True,
        ):
            param_t.data.mul_(momentum).add_(param_c.data, alpha=1.0 - momentum)

    def forward_pretrain(
        self,
        batch: JEPABatch,
        loss_type: str = "smooth_l1",
        sigreg_weight: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        with torch.no_grad():
            target_full = self.target_encoder.encode_full(batch.grids)
            target_full = F.layer_norm(target_full, (target_full.shape[-1],))
            target_blocks = [
                torch.gather(
                    target_full,
                    dim=1,
                    index=t_mask.unsqueeze(-1).expand(-1, -1, target_full.shape[-1]),
                )
                for t_mask in batch.target_masks
            ]

        context_emb = self.context_encoder.encode_masked(batch.grids, batch.context_masks)
        pred_blocks = self.predictor(context_emb, batch.context_masks, batch.target_masks)

        pred_loss = jepa_prediction_loss(
            predictions=pred_blocks,
            targets=target_blocks,
            valid_masks=batch.target_valid_masks,
            loss_type=loss_type,
        )

        total_loss = pred_loss
        reg_val = 0.0
        if sigreg_weight > 0.0:
            reg = sigreg_loss(context_emb.mean(dim=1))
            total_loss = pred_loss + sigreg_weight * reg
            reg_val = float(reg.detach().item())

        return total_loss, {
            "loss": float(total_loss.detach().item()),
            "pred_loss": float(pred_loss.detach().item()),
            "sigreg_loss": reg_val,
        }

    def encode_features(
        self,
        batch: torch.Tensor,
        last_n_layers: int = 1,
    ) -> torch.Tensor:
        """I-JEPA downstream evaluation always freezes and queries the EMA target encoder."""
        return self.target_encoder.encode_features(batch, last_n_layers=last_n_layers)


def build_jepa_from_config(
    cfg: dict,
    input_height: int,
    input_width: int,
) -> JEPAModel:
    enc_cfg = cfg["encoder"]
    pred_cfg = cfg["predictor"]
    patch_h, patch_w = tuple(cfg.get("patch_size", [1, 16]))

    enc_type = enc_cfg.get("type", "vit")
    if enc_type == "vit":
        encoder: ViTEncoder | CNNLSTMEncoder = ViTEncoder(
            input_height=input_height,
            input_width=input_width,
            patch_size=(patch_h, patch_w),
            embed_dim=int(enc_cfg["embed_dim"]),
            depth=int(enc_cfg["depth"]),
            num_heads=int(enc_cfg["num_heads"]),
            mlp_ratio=float(enc_cfg.get("mlp_ratio", 4.0)),
        )
    elif enc_type == "cnn_lstm":
        encoder = CNNLSTMEncoder(
            num_packets=input_height,
            bytes_per_packet=input_width,
            embed_dim=int(enc_cfg["embed_dim"]),
            lstm_layers=int(enc_cfg.get("lstm_layers", 2)),
            bidirectional=bool(enc_cfg.get("bidirectional", True)),
        )
    else:
        raise ValueError(f"Unsupported JEPA encoder type: {enc_type}")

    predictor = JEPAPredictor(
        num_patches=encoder.num_patches,
        grid_h=encoder.grid_h,
        grid_w=encoder.grid_w,
        encoder_embed_dim=encoder.embed_dim,
        predictor_embed_dim=int(pred_cfg["embed_dim"]),
        depth=int(pred_cfg["depth"]),
        num_heads=int(pred_cfg["num_heads"]),
        mlp_ratio=float(pred_cfg.get("mlp_ratio", 4.0)),
    )
    return JEPAModel(context_encoder=encoder, predictor=predictor)
