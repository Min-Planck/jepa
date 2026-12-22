from __future__ import annotations

import math


def cosine_lr_schedule(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr: float = 1e-6,
) -> float:
    if total_steps <= 1:
        return base_lr
    step = max(0, min(step, total_steps))
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = float(step - warmup_steps) / float(denom)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def linear_schedule(
    step: int,
    total_steps: int,
    start_val: float,
    end_val: float,
) -> float:
    if total_steps <= 1:
        return end_val
    progress = max(0.0, min(1.0, float(step) / float(total_steps - 1)))
    return start_val + (end_val - start_val) * progress
