from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_etc.models.jepa.encoders.vit import TransformerBlock


class ETBERTModel(nn.Module):
    """PyTorch 2.x BERT Transformer for bi-gram BPE traffic tokens (15% MBM + optional SBP)."""

    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int = 512,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        pad_id: int = 0,
        cls_id: int = 2,
        sep_id: int = 3,
        mask_id: int = 4,
        mask_prob: float = 0.15,
        use_sbp: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.embed_dim = embed_dim
        self.pad_id = pad_id
        self.cls_id = cls_id
        self.sep_id = sep_id
        self.mask_id = mask_id
        self.mask_prob = mask_prob
        self.use_sbp = use_sbp

        self.token_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.pos_embed = nn.Embedding(max_seq_len, embed_dim)
        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.mlm_head = nn.Linear(embed_dim, vocab_size)
        self.sbp_head = nn.Linear(embed_dim, 2) if use_sbp else None

    def encode_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        last_n_layers: int = 1,
    ) -> torch.Tensor:
        b, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(b, -1)
        x = self.token_embed(input_ids) + self.pos_embed(positions)
        key_padding_mask = (
            (attention_mask == 0) if attention_mask is not None else (input_ids == self.pad_id)
        )

        if last_n_layers <= 1:
            for blk in self.blocks:
                x = blk(x, key_padding_mask=key_padding_mask)
            return self.norm(x)

        collected: list[torch.Tensor] = []
        start_idx = max(0, len(self.blocks) - last_n_layers)
        for idx, blk in enumerate(self.blocks):
            x = blk(x, key_padding_mask=key_padding_mask)
            if idx >= start_idx:
                collected.append(self.norm(x))
        return torch.cat(collected, dim=-1)

    def _mask_tokens_mbm(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = input_ids.device
        masked_ids = input_ids.clone()
        labels = torch.full_like(input_ids, -100)

        special = (
            (input_ids == self.pad_id)
            | (input_ids == self.cls_id)
            | (input_ids == self.sep_id)
            | (attention_mask == 0)
        )
        prob_matrix = torch.full(input_ids.shape, self.mask_prob, device=device)
        prob_matrix.masked_fill_(special, 0.0)
        mask_positions = torch.bernoulli(prob_matrix).bool()

        if not mask_positions.any():
            candidate = (~special).nonzero(as_tuple=False)
            if candidate.numel() > 0:
                first = candidate[0]
                mask_positions[first[0], first[1]] = True

        labels[mask_positions] = input_ids[mask_positions]

        rand = torch.rand(input_ids.shape, device=device)
        replace_mask = mask_positions & (rand < 0.8)
        masked_ids[replace_mask] = self.mask_id

        replace_random = mask_positions & (rand >= 0.8) & (rand < 0.9)
        if replace_random.any():
            random_tokens = torch.randint(
                low=min(5, self.vocab_size - 1),
                high=self.vocab_size,
                size=input_ids.shape,
                device=device,
            )
            masked_ids[replace_random] = random_tokens[replace_random]

        return masked_ids, labels

    def forward_pretrain(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        sbp_labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        masked_ids, mlm_labels = self._mask_tokens_mbm(input_ids, attention_mask)
        hidden = self.encode_tokens(masked_ids, attention_mask=attention_mask)
        mask_pos = mlm_labels != -100
        if mask_pos.any():
            masked_logits = self.mlm_head(hidden[mask_pos])
            mbm_loss = F.cross_entropy(masked_logits, mlm_labels[mask_pos])
        else:
            mbm_loss = hidden.sum() * 0.0

        total_loss = mbm_loss
        sbp_val = 0.0
        if self.use_sbp:
            if sbp_labels is None:
                raise ValueError("sbp_labels must be provided when use_sbp=True")
            if self.sbp_head is None:
                raise RuntimeError("sbp_head is not initialized while use_sbp=True")
            sbp_logits = self.sbp_head(hidden[:, 0, :])
            sbp_loss = F.cross_entropy(sbp_logits, sbp_labels)
            total_loss = mbm_loss + sbp_loss
            sbp_val = float(sbp_loss.detach().item())

        return total_loss, {
            "loss": float(total_loss.detach().item()),
            "mbm_loss": float(mbm_loss.detach().item()),
            "sbp_loss": sbp_val,
        }

    def encode_features(
        self,
        batch: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        last_n_layers: int = 1,
    ) -> torch.Tensor:
        if isinstance(batch, tuple):
            input_ids, attention_mask = batch
        else:
            input_ids = batch
            attention_mask = (input_ids != self.pad_id).long()
        return self.encode_tokens(
            input_ids, attention_mask=attention_mask, last_n_layers=last_n_layers
        )


def build_etbert_from_config(
    cfg: dict,
    vocab_size: int,
    pad_id: int = 0,
    cls_id: int = 2,
    sep_id: int = 3,
    mask_id: int = 4,
) -> ETBERTModel:
    m = cfg["model"]
    tok = cfg["tokenizer"]
    return ETBERTModel(
        vocab_size=vocab_size,
        max_seq_len=int(tok["max_seq_len"]),
        embed_dim=int(m["embed_dim"]),
        depth=int(m["depth"]),
        num_heads=int(m["num_heads"]),
        mlp_ratio=float(m.get("mlp_ratio", 4.0)),
        pad_id=pad_id,
        cls_id=cls_id,
        sep_id=sep_id,
        mask_id=mask_id,
        mask_prob=float(m.get("mask_prob", 0.15)),
        use_sbp=bool(m.get("use_sbp", False)),
    )
