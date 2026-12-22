from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import LabelSpreading


def fit_predict_random_forest(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    n_estimators: int = 300,
    seed: int = 42,
    n_jobs: int = -1,
) -> np.ndarray:
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=seed,
        n_jobs=n_jobs,
    )
    clf.fit(x_train, y_train)
    return clf.predict(x_test)


def fit_predict_label_spreading(
    x_finetune: np.ndarray,
    y_finetune: np.ndarray,
    x_unlabel: np.ndarray,
    x_test: np.ndarray,
    kernel: str = "knn",
    n_neighbors: int = 10,
    max_iter: int = 30,
) -> np.ndarray:
    if len(x_unlabel) > 0:
        x_combined = np.concatenate([x_finetune, x_unlabel], axis=0)
        y_combined = np.concatenate(
            [y_finetune.astype(np.int64), np.full(len(x_unlabel), -1, dtype=np.int64)],
            axis=0,
        )
    else:
        x_combined = x_finetune
        y_combined = y_finetune.astype(np.int64)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_combined)
    x_test_scaled = scaler.transform(x_test)

    eff_neighbors = min(n_neighbors, max(1, len(x_train_scaled) - 1))
    model = LabelSpreading(
        kernel=kernel,
        n_neighbors=eff_neighbors,
        max_iter=max_iter,
    )
    model.fit(x_train_scaled, y_combined)
    return model.predict(x_test_scaled)
