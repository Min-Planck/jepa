from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class JEPABatch:
    grids: torch.Tensor
    context_masks: torch.Tensor
    target_masks: list[torch.Tensor]
    target_valid_masks: list[torch.Tensor]


def compute_patch_nonpad_mask(
    grids: torch.Tensor,
    patch_size: tuple[int, int],
) -> torch.Tensor:
    """Return boolean (B, N) mask where True means the patch contains at least one non-zero byte."""
    b, _, h, w = grids.shape
    ph, pw = patch_size
    gh, gw = h // ph, w // pw
    patches = grids.reshape(b, gh, ph, gw, pw).permute(0, 1, 3, 2, 4).reshape(b, gh * gw, ph * pw)
    return patches.abs().sum(dim=-1) > 0


def _subsample_uniform(indices: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    if indices.size == size:
        return indices
    return np.sort(rng.choice(indices, size=size, replace=False))


class MultiBlockMaskCollator:
    """I-JEPA batch collator producing uniform-length context and M target masks per mini-batch."""

    _MAX_SAMPLE_ATTEMPTS = 32

    def __init__(
        self,
        grid_h: int,
        grid_w: int,
        patch_size: tuple[int, int],
        num_targets: int = 4,
        target_scale: tuple[float, float] = (0.15, 0.20),
        target_aspect_ratio: tuple[float, float] = (0.75, 1.50),
        context_scale: tuple[float, float] = (0.85, 1.00),
        min_keep: int = 4,
        exclude_padding: bool = True,
        seed: int = 42,
    ) -> None:
        if grid_h < 1 or grid_w < 1:
            raise ValueError(f"grid dimensions must be >= 1, got ({grid_h}, {grid_w})")
        if num_targets < 1:
            raise ValueError(f"MultiBlockMaskCollator requires num_targets >= 1, got {num_targets}")
        if min_keep < 1:
            raise ValueError(f"MultiBlockMaskCollator requires min_keep >= 1, got {min_keep}")
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.patch_size = patch_size
        self.num_targets = num_targets
        self.target_scale = target_scale
        self.target_aspect_ratio = target_aspect_ratio
        self.context_scale = context_scale
        self.min_keep = min_keep
        self.exclude_padding = exclude_padding
        self._rng = np.random.default_rng(seed)

    def _sample_block_size(
        self,
        scale_range: tuple[float, float],
        aspect_range: tuple[float, float],
    ) -> tuple[int, int]:
        scale = float(self._rng.uniform(scale_range[0], scale_range[1]))
        aspect = float(self._rng.uniform(aspect_range[0], aspect_range[1]))
        num_patches = self.grid_h * self.grid_w
        target_area = max(1.0, num_patches * scale)
        h = int(round(math.sqrt(target_area / aspect)))
        w = int(round(math.sqrt(target_area * aspect)))
        h = max(1, min(self.grid_h, h))
        w = max(1, min(self.grid_w, w))
        return h, w

    def _sample_block_indices(self, bh: int, bw: int) -> np.ndarray:
        top = int(self._rng.integers(0, self.grid_h - bh + 1))
        left = int(self._rng.integers(0, self.grid_w - bw + 1))
        rows = np.arange(top, top + bh)[:, None]
        cols = np.arange(left, left + bw)[None, :]
        return (rows * self.grid_w + cols).reshape(-1)

    def __call__(self, samples: list[torch.Tensor]) -> JEPABatch:
        grids = torch.stack(samples, dim=0)
        batch_size = grids.shape[0]
        num_patches = self.grid_h * self.grid_w

        tgt_h, tgt_w = self._sample_block_size(self.target_scale, self.target_aspect_ratio)
        ctx_h, ctx_w = self._sample_block_size(self.context_scale, (1.0, 1.0))

        per_sample_targets: list[list[np.ndarray]] = [[] for _ in range(self.num_targets)]
        per_sample_contexts: list[np.ndarray] = []

        for _ in range(batch_size):
            sampled_targets: list[np.ndarray] | None = None
            complement = np.empty(0, dtype=np.int64)
            target_union: set[int] = set()
            for _attempt in range(self._MAX_SAMPLE_ATTEMPTS):
                candidate_targets: list[np.ndarray] = []
                target_union = set()
                for _m in range(self.num_targets):
                    t_idx = self._sample_block_indices(tgt_h, tgt_w)
                    candidate_targets.append(t_idx)
                    target_union.update(t_idx.tolist())
                complement = np.asarray(
                    [i for i in range(num_patches) if i not in target_union],
                    dtype=np.int64,
                )
                if complement.size > 0:
                    sampled_targets = candidate_targets
                    break
            if sampled_targets is None:
                raise ValueError(
                    f"Could not sample disjoint context patches after "
                    f"{self._MAX_SAMPLE_ATTEMPTS} attempts "
                    f"(grid=({self.grid_h}, {self.grid_w}), num_targets={self.num_targets}, "
                    f"target_block=({tgt_h}, {tgt_w}))"
                )
            for m, t_idx in enumerate(sampled_targets):
                per_sample_targets[m].append(t_idx)

            ctx_raw = self._sample_block_indices(ctx_h, ctx_w)
            ctx_clean = np.asarray(
                [idx for idx in ctx_raw.tolist() if idx not in target_union],
                dtype=np.int64,
            )
            if ctx_clean.size < self.min_keep:
                ctx_clean = complement
            per_sample_contexts.append(ctx_clean)

        min_ctx_len = min(len(c) for c in per_sample_contexts)
        context_masks = torch.stack(
            [
                torch.from_numpy(_subsample_uniform(c, min_ctx_len, self._rng)).long()
                for c in per_sample_contexts
            ],
            dim=0,
        )
        target_masks = [
            torch.stack([torch.from_numpy(t).long() for t in block_list], dim=0)
            for block_list in per_sample_targets
        ]

        if self.exclude_padding:
            nonpad = compute_patch_nonpad_mask(grids, self.patch_size)
            target_valid_masks = [
                torch.gather(nonpad, dim=1, index=t_mask) for t_mask in target_masks
            ]
        else:
            target_valid_masks = [
                torch.ones_like(t_mask, dtype=torch.bool) for t_mask in target_masks
            ]

        return JEPABatch(
            grids=grids,
            context_masks=context_masks,
            target_masks=target_masks,
            target_valid_masks=target_valid_masks,
        )


class PacketBlockMaskCollator:
    """Protocol-structured masker: predicts contiguous masked packet rows from context packets."""

    _MAX_SAMPLE_ATTEMPTS = 32

    def __init__(
        self,
        grid_h: int,
        grid_w: int,
        patch_size: tuple[int, int],
        num_targets: int = 2,
        target_packets_per_block: int = 3,
        exclude_padding: bool = True,
        seed: int = 42,
    ) -> None:
        if grid_h < 2:
            raise ValueError(f"PacketBlockMaskCollator requires grid_h >= 2, got {grid_h}")
        if grid_w < 1:
            raise ValueError(f"PacketBlockMaskCollator requires grid_w >= 1, got {grid_w}")
        if num_targets < 1:
            raise ValueError(
                f"PacketBlockMaskCollator requires num_targets >= 1, got {num_targets}"
            )
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.patch_size = patch_size
        self.num_targets = num_targets
        self.target_packets_per_block = max(1, min(grid_h - 1, target_packets_per_block))
        self.exclude_padding = exclude_padding
        self._rng = np.random.default_rng(seed)

    def __call__(self, samples: list[torch.Tensor]) -> JEPABatch:
        grids = torch.stack(samples, dim=0)
        batch_size = grids.shape[0]
        span = self.target_packets_per_block

        per_sample_targets: list[list[np.ndarray]] = [[] for _ in range(self.num_targets)]
        per_sample_contexts: list[np.ndarray] = []

        for _ in range(batch_size):
            sampled_targets: list[np.ndarray] | None = None
            visible_rows: list[int] = []
            for _attempt in range(self._MAX_SAMPLE_ATTEMPTS):
                candidate_targets: list[np.ndarray] = []
                masked_rows: set[int] = set()
                for _m in range(self.num_targets):
                    start_row = int(self._rng.integers(0, self.grid_h - span + 1))
                    rows = np.arange(start_row, start_row + span)
                    masked_rows.update(rows.tolist())
                    cols = np.arange(self.grid_w)
                    t_idx = (rows[:, None] * self.grid_w + cols[None, :]).reshape(-1)
                    candidate_targets.append(t_idx)
                visible_rows = [r for r in range(self.grid_h) if r not in masked_rows]
                if visible_rows:
                    sampled_targets = candidate_targets
                    break
            if sampled_targets is None:
                raise ValueError(
                    f"Could not sample disjoint context rows after "
                    f"{self._MAX_SAMPLE_ATTEMPTS} attempts "
                    f"(grid_h={self.grid_h}, num_targets={self.num_targets}, span={span})"
                )
            for m, t_idx in enumerate(sampled_targets):
                per_sample_targets[m].append(t_idx)

            cols = np.arange(self.grid_w)
            ctx_idx = (np.asarray(visible_rows)[:, None] * self.grid_w + cols[None, :]).reshape(-1)
            per_sample_contexts.append(ctx_idx)

        min_ctx_len = min(len(c) for c in per_sample_contexts)
        context_masks = torch.stack(
            [
                torch.from_numpy(_subsample_uniform(c, min_ctx_len, self._rng)).long()
                for c in per_sample_contexts
            ],
            dim=0,
        )
        target_masks = [
            torch.stack([torch.from_numpy(t).long() for t in block_list], dim=0)
            for block_list in per_sample_targets
        ]

        if self.exclude_padding:
            nonpad = compute_patch_nonpad_mask(grids, self.patch_size)
            target_valid_masks = [
                torch.gather(nonpad, dim=1, index=t_mask) for t_mask in target_masks
            ]
        else:
            target_valid_masks = [
                torch.ones_like(t_mask, dtype=torch.bool) for t_mask in target_masks
            ]

        return JEPABatch(
            grids=grids,
            context_masks=context_masks,
            target_masks=target_masks,
            target_valid_masks=target_valid_masks,
        )


def build_mask_collator(
    strategy: str,
    grid_h: int,
    grid_w: int,
    patch_size: tuple[int, int],
    cfg: dict,
    seed: int = 42,
) -> MultiBlockMaskCollator | PacketBlockMaskCollator:
    if strategy == "multi_block":
        return MultiBlockMaskCollator(
            grid_h=grid_h,
            grid_w=grid_w,
            patch_size=patch_size,
            num_targets=int(cfg.get("num_targets", 4)),
            target_scale=tuple(cfg.get("target_scale", [0.15, 0.20])),
            target_aspect_ratio=tuple(cfg.get("target_aspect_ratio", [0.75, 1.50])),
            context_scale=tuple(cfg.get("context_scale", [0.85, 1.00])),
            exclude_padding=bool(cfg.get("exclude_padding", True)),
            seed=seed,
        )
    if strategy == "packet_block":
        return PacketBlockMaskCollator(
            grid_h=grid_h,
            grid_w=grid_w,
            patch_size=patch_size,
            num_targets=int(cfg.get("num_targets", 2)),
            target_packets_per_block=int(cfg.get("target_packets_per_block", 3)),
            exclude_padding=bool(cfg.get("exclude_padding", True)),
            seed=seed,
        )
    raise ValueError(f"Unknown JEPA masking strategy: {strategy}")
