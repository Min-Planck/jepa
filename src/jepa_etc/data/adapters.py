from __future__ import annotations

from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer


def to_flow_grid(packets: np.ndarray, layout: str = "flow_20x256") -> np.ndarray:
    """Convert uint8 (N, P, B) packets into a float32 (N, 1, H, W) tensor in [0, 1]."""
    if packets.ndim != 3:
        raise ValueError(f"Expected 3D packets (N, P, B), got {packets.shape}")

    if layout == "flow_20x256":
        return (packets.astype(np.float32) / 255.0)[:, None, :, :]

    if layout == "mfr_40x40":
        n, p, b = packets.shape
        out = np.zeros((n, 5, 320), dtype=np.uint8)
        take_p = min(p, 5)
        take_b = min(b, 320)
        out[:, :take_p, :take_b] = packets[:, :take_p, :take_b]
        grid = out.reshape(n, 40, 40)
        return (grid.astype(np.float32) / 255.0)[:, None, :, :]

    raise ValueError(f"Unsupported input layout: {layout}")


def infer_packet_lengths(packets: np.ndarray) -> np.ndarray:
    """Infer packet lengths from last non-zero byte index per packet (0 for empty packets)."""
    if packets.ndim != 3:
        raise ValueError(f"Expected 3D packets (N, P, B), got {packets.shape}")
    nonzero = packets != 0
    has_any = nonzero.any(axis=2)
    b = packets.shape[2]
    rev_first = np.argmax(nonzero[:, :, ::-1], axis=2)
    lengths = np.where(has_any, b - rev_first, 0)
    return lengths.astype(np.float32)


def extract_classical_features(
    packets: np.ndarray,
    feature_mode: str = "lengths",
) -> np.ndarray:
    if feature_mode == "lengths":
        return infer_packet_lengths(packets)
    if feature_mode == "raw_bytes":
        return packets.reshape(packets.shape[0], -1).astype(np.float32) / 255.0
    if feature_mode == "lengths_and_bytes":
        lengths = infer_packet_lengths(packets) / float(packets.shape[2])
        raw = packets.reshape(packets.shape[0], -1).astype(np.float32) / 255.0
        return np.concatenate([lengths, raw], axis=1)
    raise ValueError(f"Unsupported classical feature_mode: {feature_mode}")


def flow_to_bigram_text(flow_packets: np.ndarray) -> str:
    """Convert one flow's (P, B) uint8 packets into space-separated bi-gram hex tokens."""
    tokens: list[str] = []
    lengths = infer_packet_lengths(flow_packets[None, :, :])[0].astype(int)
    for pkt_idx in range(flow_packets.shape[0]):
        length = int(lengths[pkt_idx])
        if length < 2:
            continue
        pkt = flow_packets[pkt_idx, :length]
        hex_str = pkt.tobytes().hex()
        for i in range(0, len(hex_str) - 3, 2):
            tokens.append(hex_str[i : i + 4])
    return " ".join(tokens)


class BigramBPETokenizer:
    """Train-fold-only bi-gram hex BPE tokenizer matching ET-BERT's Datagram2Token."""

    PAD_TOKEN = "[PAD]"
    UNK_TOKEN = "[UNK]"
    CLS_TOKEN = "[CLS]"
    SEP_TOKEN = "[SEP]"
    MASK_TOKEN = "[MASK]"
    SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, CLS_TOKEN, SEP_TOKEN, MASK_TOKEN]

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tokenizer = tokenizer
        self.pad_id = int(tokenizer.token_to_id(self.PAD_TOKEN))
        self.unk_id = int(tokenizer.token_to_id(self.UNK_TOKEN))
        self.cls_id = int(tokenizer.token_to_id(self.CLS_TOKEN))
        self.sep_id = int(tokenizer.token_to_id(self.SEP_TOKEN))
        self.mask_id = int(tokenizer.token_to_id(self.MASK_TOKEN))

    @property
    def vocab_size(self) -> int:
        return int(self._tokenizer.get_vocab_size())

    @classmethod
    def fit(
        cls,
        train_packets: np.ndarray,
        vocab_size: int = 65536,
        min_frequency: int = 2,
    ) -> BigramBPETokenizer:
        tokenizer = Tokenizer(BPE(unk_token=cls.UNK_TOKEN))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=list(cls.SPECIAL_TOKENS),
        )
        corpus = (flow_to_bigram_text(train_packets[i]) for i in range(train_packets.shape[0]))
        tokenizer.train_from_iterator(corpus, trainer=trainer)
        return cls(tokenizer)

    def encode_flows(
        self,
        packets: np.ndarray,
        max_seq_len: int = 512,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = packets.shape[0]
        input_ids = np.full((n, max_seq_len), self.pad_id, dtype=np.int64)
        attention_mask = np.zeros((n, max_seq_len), dtype=np.int64)

        texts = [flow_to_bigram_text(packets[i]) for i in range(n)]
        encodings = self._tokenizer.encode_batch(texts)

        inner_limit = max_seq_len - 2
        for i, enc in enumerate(encodings):
            ids = [self.cls_id, *enc.ids[:inner_limit], self.sep_id]
            seq_len = len(ids)
            input_ids[i, :seq_len] = ids
            attention_mask[i, :seq_len] = 1

        return input_ids, attention_mask

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self._tokenizer.save(str(out))
        return out

    @classmethod
    def load(cls, path: str | Path) -> BigramBPETokenizer:
        return cls(Tokenizer.from_file(str(path)))
