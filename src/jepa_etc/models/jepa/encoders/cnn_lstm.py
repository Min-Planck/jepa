from __future__ import annotations

import torch
import torch.nn as nn


class CNNLSTMEncoder(nn.Module):
    """Optional ablation encoder: per-packet Conv1d (GroupNorm) + bidirectional LSTM across packets."""

    def __init__(
        self,
        num_packets: int = 20,
        bytes_per_packet: int = 256,
        embed_dim: int = 192,
        lstm_layers: int = 2,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        if bidirectional and embed_dim % 2 != 0:
            raise ValueError(f"embed_dim must be even when bidirectional=True, got {embed_dim}")
        self.grid_h = num_packets
        self.grid_w = 1
        self.num_patches = num_packets
        self.embed_dim = embed_dim
        self.bytes_per_packet = bytes_per_packet
        self.patch_size = (1, bytes_per_packet)

        self.packet_cnn = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv1d(64, embed_dim, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, embed_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        hidden_size = embed_dim // 2 if bidirectional else embed_dim
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.norm = nn.LayerNorm(embed_dim)

    def _encode_packets(self, x: torch.Tensor) -> torch.Tensor:
        b, _, p, width = x.shape
        flat = x.reshape(b * p, 1, width)
        pkt_emb = self.packet_cnn(flat).squeeze(-1)
        return pkt_emb.reshape(b, p, self.embed_dim)

    def encode_full(self, x: torch.Tensor, last_n_layers: int = 1) -> torch.Tensor:
        if last_n_layers != 1:
            raise ValueError(f"CNNLSTMEncoder only supports last_n_layers=1, got {last_n_layers}")
        pkt_seq = self._encode_packets(x)
        out, _ = self.lstm(pkt_seq)
        return self.norm(out)

    def encode_masked(
        self,
        x: torch.Tensor,
        context_indices: torch.Tensor,
    ) -> torch.Tensor:
        pkt_seq = self._encode_packets(x)
        b, p, d = pkt_seq.shape
        masked_seq = self.mask_token.expand(b, p, d).clone()
        gather_idx = context_indices.unsqueeze(-1).expand(-1, -1, d)
        visible_src = torch.gather(pkt_seq, dim=1, index=gather_idx)
        masked_seq.scatter_(dim=1, index=gather_idx, src=visible_src)
        out, _ = self.lstm(masked_seq)
        normed = self.norm(out)
        return torch.gather(normed, dim=1, index=gather_idx)

    def encode_features(
        self,
        batch: torch.Tensor,
        last_n_layers: int = 1,
    ) -> torch.Tensor:
        return self.encode_full(batch, last_n_layers=last_n_layers)
