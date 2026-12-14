"""Матрицы ошибок, кривые обучения и сводная таблица."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from openpyxl.styles import Font, PatternFill
from openpyxl.formatting.rule import ColorScaleRule

out = Path("results")
classes = {
    "binary": ["остальные", "водные"],
    "category": ["бобр", "дельфин", "тюлень"],
    "onehot": ["бобр", "дельфин", "тюлень"],
    "multi": ["шимпанзе", "мужчина", "бобр"],
    "coarse": ["крупные", "люди", "водные"],
}


def save(name):
    plt.tight_layout()
    plt.savefig(out / (name + ".png"), dpi=145, bbox_inches="tight")
    plt.close()


def build():
    scores, hist, search = [
        pd.read_csv(out / (s + ".csv")) for s in ["scores", "history", "search"]
    ]
    scores["Config"] = scores.Config.str.replace(r"\s+", " ", regex=True)
    order = ["KNN", "SVM", "Tree", "Forest", "Bagging", "Boost", "CNN1", "CNN2", "CNN3"]
    pivot = scores.pivot(index="model", columns="task", values="Accuracy").loc[
        order, ["binary", "category", "onehot", "multi"]
    ]
    print(pivot)
    matrices = []
    for key, labels in classes.items():
        task = "multi" if key == "coarse" else key
        dim = int(key == "coarse")
        _, axes = plt.subplots(3, 3, figsize=(10, 9))
        for ax, name in zip(axes.flat, order):
            data = np.load(out / f"{task}_{name}.npz")
            a, b = data["actual"][:, dim], data["pred"][:, dim]
            cm = confusion_matrix(a, b, labels=np.arange(len(labels)))
            rel = cm / cm.sum(1, keepdims=True)
            ax.imshow(rel, cmap="Blues", vmin=0, vmax=1)
            for (i, j), v in np.ndenumerate(cm):
                ax.text(
                    j,
                    i,
                    str(v),
                    ha="center",
                    va="center",
                    color="white" if rel[i, j] > 0.57 else "#122537",
                )
                matrices.append([key, name, labels[i], labels[j], int(v)])
            ax.set(
                xticks=range(len(labels)),
                yticks=range(len(labels)),
                xticklabels=labels,
                yticklabels=labels,
                title=f"{name}   {(a == b).mean():.1%}",
            )
            ax.tick_params(labelsize=8)
        save("cm_" + key)
        if key == "coarse":
            continue
        _, axes = plt.subplots(2, 3, figsize=(11, 5))
        for col, name in enumerate(order[-3:]):
            g = hist[(hist.task == task) & (hist.model == name)]
            for row, metric in enumerate(["loss", "acc"]):
                ax = axes[row, col]
                for part, color in [("train", "#146b7c"), ("val", "#d5692e")]:
                    ax.plot(g.epoch, g[part + "_" + metric], label=part, color=color)
                ax.set(title=name + " • " + metric, xlabel="Эпоха")
                ax.legend(fontsize=8)
        save("learning_" + key)
    fig, ax = plt.subplots(figsize=(8, 4.7))
    ax.imshow(pivot.values, cmap="YlGnBu", vmin=0.3, vmax=1, aspect="auto")
    ax.set(
        xticks=range(4),
        xticklabels=["Бинарная", "Категории", "One-hot", "Две метки"],
        yticks=range(9),
        yticklabels=order,
    )
    for (i, j), v in np.ndenumerate(pivot.values):
        ax.text(
            j,
            i,
            f"{v:.2%}",
            color="white" if v > 0.72 else "#11213b",
            ha="center",
            va="center",
        )
    save("accuracy")
    sheets = {
        "Accuracy": pivot.reset_index(),
        "Metrics": scores,
        "Search": search,
        "Learning": hist,
        "Confusion": pd.DataFrame(
            matrices, columns=["task", "model", "actual", "predicted", "count"]
        ),
    }
    with pd.ExcelWriter("results_Comparison.xlsx", engine="openpyxl") as writer:
        for key, df in sheets.items():
            df.to_excel(writer, sheet_name=key, index=False)
            ws = writer.sheets[key]
            ws.freeze_panes = "B2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(color="FFFFFF", bold=True)
                cell.fill = PatternFill("solid", fgColor="17576B")
                ws.column_dimensions[cell.column_letter].width = (
                    85 if cell.value.lower() == "config" else 20
                )
            if key == "Accuracy":
                for row in ws.iter_rows(min_row=2, min_col=2):
                    for cell in row:
                        cell.number_format = "0.00%"
                for col in "BCDE":
                    ws.conditional_formatting.add(
                        f"{col}2:{col}10",
                        ColorScaleRule(
                            start_type="min",
                            start_color="FFE3CD",
                            end_type="max",
                            end_color="90D7C6",
                        ),
                    )


if __name__ == "__main__":
    build()
