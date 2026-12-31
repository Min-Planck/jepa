from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import yaml


def load_yaml_config(path: str | Path) -> dict:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}")
    return data


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def parse_fold_selection(fold_arg: str, n_folds: int) -> list[int]:
    if fold_arg == "all":
        return list(range(n_folds))
    selected = [int(part.strip()) for part in fold_arg.split(",") if part.strip()]
    if not selected:
        raise ValueError(f"Empty fold selection: {fold_arg!r}")
    for f in selected:
        if not (0 <= f < n_folds):
            raise ValueError(f"Fold {f} out of range [0, {n_folds - 1}]")
    if len(set(selected)) != len(selected):
        raise ValueError(f"Duplicate fold indices in selection: {fold_arg!r}")
    return selected
