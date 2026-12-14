"""Независимая сверка метрик и числа наблюдений после запуска."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from openpyxl import load_workbook

root = Path("results")
scores = pd.read_csv(root / "scores.csv")
assert len(scores) == 36 and not scores.duplicated(["task", "model"]).any()
book = load_workbook("results_Comparison.xlsx", read_only=True)
assert book["Metrics"].max_row == 37
for row in scores.itertuples():
    with np.load(root / f"{row.task}_{row.model}.npz") as f:
        y, p = f["actual"], f["pred"]
        assert y.shape == p.shape
        assert len(y) == (10000 if row.task == "binary" else 300)
        np.testing.assert_allclose(row.Accuracy, np.all(y == p, axis=1).mean())
        np.testing.assert_allclose(row.FineAccuracy, accuracy_score(y[:, 0], p[:, 0]))
        if row.task == "multi":
            np.testing.assert_allclose(
                row.CoarseAccuracy, accuracy_score(y[:, 1], p[:, 1])
            )
        if row.task == "binary":
            assert y.sum() == 500
        else:
            assert np.all(np.bincount(y[:, 0]) == 100)
print("Проверены 36 результатов и состав тестовых выборок.")
