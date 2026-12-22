from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from jepa_etc.types import EvalScore, RunRecord


def compute_eval_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[int] | None = None,
) -> EvalScore:
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    return EvalScore(accuracy=acc, macro_f1=macro_f1)


def compute_quic_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    quic_labels: tuple[int, ...] = (1, 2),
) -> EvalScore | None:
    mask = np.isin(y_true, quic_labels)
    if not np.any(mask):
        return None
    return compute_eval_score(y_true[mask], y_pred[mask], labels=list(quic_labels))


def aggregate_run_records(records: list[RunRecord]) -> list[dict]:
    groups: dict[tuple[str, str, float], list[RunRecord]] = defaultdict(list)
    for rec in records:
        groups[(rec.method, rec.probe, rec.ratio)].append(rec)

    summary: list[dict] = []
    for (method, probe, ratio), group in sorted(groups.items()):
        accs = np.asarray([r.all_classes.accuracy for r in group], dtype=np.float64)
        f1s = np.asarray([r.all_classes.macro_f1 for r in group], dtype=np.float64)

        row: dict = {
            "method": method,
            "probe": probe,
            "ratio": ratio,
            "n_runs": len(group),
            "accuracy_mean": float(accs.mean()),
            "accuracy_std": float(accs.std(ddof=0)),
            "macro_f1_mean": float(f1s.mean()),
            "macro_f1_std": float(f1s.std(ddof=0)),
        }

        quic_runs = [r.quic_only for r in group if r.quic_only is not None]
        if quic_runs:
            q_accs = np.asarray([q.accuracy for q in quic_runs], dtype=np.float64)
            q_f1s = np.asarray([q.macro_f1 for q in quic_runs], dtype=np.float64)
            row["quic_accuracy_mean"] = float(q_accs.mean())
            row["quic_accuracy_std"] = float(q_accs.std(ddof=0))
            row["quic_macro_f1_mean"] = float(q_f1s.mean())
            row["quic_macro_f1_std"] = float(q_f1s.std(ddof=0))

        summary.append(row)
    return summary
