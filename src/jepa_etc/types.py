from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class FlowDataset:
    flow_ids: np.ndarray
    packets: np.ndarray
    labels: np.ndarray

    def __post_init__(self) -> None:
        if self.flow_ids.ndim != 1:
            raise ValueError(f"flow_ids must be 1D, got shape {self.flow_ids.shape}")
        if self.packets.ndim != 3:
            raise ValueError(f"packets must be 3D (N, P, B), got shape {self.packets.shape}")
        if self.labels.ndim != 1:
            raise ValueError(f"labels must be 1D, got shape {self.labels.shape}")
        n = self.flow_ids.shape[0]
        if self.packets.shape[0] != n or self.labels.shape[0] != n:
            raise ValueError(
                f"Mismatched sample counts: flow_ids={n}, "
                f"packets={self.packets.shape[0]}, labels={self.labels.shape[0]}"
            )
        if self.packets.dtype != np.uint8:
            raise ValueError(f"packets must have dtype uint8, got {self.packets.dtype}")

    def __len__(self) -> int:
        return int(self.flow_ids.shape[0])

    @property
    def num_classes(self) -> int:
        return int(np.unique(self.labels).size)

    def subset(self, indices: list[int] | np.ndarray) -> FlowDataset:
        idx = np.asarray(indices, dtype=np.int64)
        return FlowDataset(
            flow_ids=self.flow_ids[idx],
            packets=self.packets[idx],
            labels=self.labels[idx],
        )


@dataclass(frozen=True)
class FoldSplit:
    fold_id: int
    train_indices: list[int]
    test_indices: list[int]
    finetune_draws: dict[str, list[list[int]]]


@dataclass(frozen=True)
class FoldManifest:
    source_path: str
    n_raw_flows: int
    n_dedup_flows: int
    n_exact_duplicates_removed: int
    n_conflicting_flows_removed: int
    n_folds: int
    ratios: list[float]
    n_draws: int
    seed: int
    dataset_hash: str
    folds: list[FoldSplit]

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> FoldManifest:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if "dataset_hash" not in raw:
            raise ValueError(
                f"Manifest {path} is missing required 'dataset_hash' field; regenerate with prepare-splits"
            )
        folds = [FoldSplit(**f) for f in raw["folds"]]
        return cls(
            source_path=raw["source_path"],
            n_raw_flows=raw["n_raw_flows"],
            n_dedup_flows=raw["n_dedup_flows"],
            n_exact_duplicates_removed=raw["n_exact_duplicates_removed"],
            n_conflicting_flows_removed=raw["n_conflicting_flows_removed"],
            n_folds=raw["n_folds"],
            ratios=raw["ratios"],
            n_draws=raw["n_draws"],
            seed=raw["seed"],
            dataset_hash=raw["dataset_hash"],
            folds=folds,
        )


@dataclass(frozen=True)
class CollapseMetrics:
    embed_std_mean: float
    embed_std_min: float
    effective_rank: float
    cosine_sim_mean: float


@dataclass(frozen=True)
class EvalScore:
    accuracy: float
    macro_f1: float


@dataclass(frozen=True)
class RunRecord:
    method: str
    probe: str
    fold_id: int
    ratio: float
    draw_id: int
    all_classes: EvalScore
    quic_only: EvalScore | None = None
    collapse: CollapseMetrics | None = None
