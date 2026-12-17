import csv
from collections.abc import Sequence
from dataclasses import asdict, fields
from pathlib import Path
from statistics import mean
from typing import TypeVar

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter, ScalarFormatter

from .datasets import Dataset
from .experiment import (
    DECISION_MAP_LIMITS,
    ESTIMATOR_LIMITS,
    Fold,
    FoldScore,
    Summary,
    fit_model,
    select_sizes,
)


TRAIN_COLOR = "#AE541F"
VALIDATION_COLOR = "#006D85"
CLASS_COLORS = ("#245f99", "#bc462f")
CsvRow = TypeVar("CsvRow", FoldScore, Summary)


def write_csv(path: Path, row_type: type[CsvRow], rows: Sequence[CsvRow]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[field.name for field in fields(row_type)])
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


def percent(value: float) -> str:
    return f"{100 * value:.2f}".replace(".", ",")


def write_latex(
    path: Path, datasets: Sequence[Dataset], summaries: Sequence[Summary]
) -> None:
    by_size = {(row.dataset, row.estimator_limit): row for row in summaries}
    headings = [rf"\multicolumn{{2}}{{c}}{{\textbf{{{data.name}}}}}" for data in datasets]
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}crrrr@{}}",
        r"\hline",
        "Лимит & " + " & ".join(headings) + r" \\",
        r"деревьев & Обучение & Валидация & Обучение & Валидация \\",
        r"\hline",
    ]
    for limit in ESTIMATOR_LIMITS:
        cells = [str(limit)]
        for dataset in datasets:
            row = by_size[dataset.name, limit]
            train = rf"{percent(row.train_mean)} $\pm$ {percent(row.train_std)}"
            validation = rf"{percent(row.validation_mean)} $\pm$ {percent(row.validation_std)}"
            cells.extend([train, validation])
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\hline", r"\end{tabular*}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_validation_scores(
    path: Path, scores: Sequence[FoldScore], summaries: Sequence[Summary]
) -> None:
    values = {
        (row.dataset, row.fold, row.estimator_limit): row.validation_balanced_accuracy
        for row in scores
    }
    completed = sum(row.fitted_estimators == row.estimator_limit for row in scores)
    lines = [
        rf"\newcommand{{\fullFits}}{{{completed}}}",
        rf"\newcommand{{\totalFits}}{{{len(scores)}}}",
    ]
    for dataset in dict.fromkeys(row.dataset for row in scores):
        rows = [row for row in summaries if row.dataset == dataset]
        best, compact = select_sizes(rows)
        lines.extend([
            rf"\expandafter\def\csname best:{dataset}\endcsname{{{best.estimator_limit}}}",
            rf"\expandafter\def\csname compact:{dataset}\endcsname{{{compact.estimator_limit}}}",
            rf"\expandafter\def\csname score:{dataset}\endcsname{{{percent(best.validation_mean)}}}",
        ])
        folds = sorted({row.fold for row in scores if row.dataset == dataset})
        for start, end in [(1, 10), (50, 200)]:
            differences = [
                values[dataset, fold, end] - values[dataset, fold, start]
                for fold in folds
            ]
            key = f"{dataset}:{start}:{end}"
            gain = percent(mean(differences))
            lines.append(rf"\expandafter\def\csname gain:{key}\endcsname{{{gain}}}")
            wins = sum(difference > 1e-12 for difference in differences)
            lines.append(rf"\expandafter\def\csname wins:{key}\endcsname{{{wins}}}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_figure(figure: Figure, path: Path) -> None:
    figure.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    figure.savefig(path.with_suffix(".png"), dpi=180)


def style_axes(axis: Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["bottom", "left"]].set_color("#A8B6BF")
    axis.tick_params(color="#A8B6BF", labelcolor="#253B49")
    axis.minorticks_off()


def plot_quality(
    path: Path, datasets: Sequence[Dataset], summaries: Sequence[Summary]
) -> None:
    figure = Figure(figsize=(8.6, 3.5), layout="constrained")
    axes = figure.subplots(1, len(datasets), sharey=True, squeeze=False)
    for axis, dataset in zip(axes[0], datasets, strict=True):
        rows = [row for row in summaries if row.dataset == dataset.name]
        limits = [row.estimator_limit for row in rows]
        axis.plot(
            limits,
            [row.train_mean for row in rows],
            "s--",
            markersize=4.5,
            color=TRAIN_COLOR,
            label="Обучение",
        )
        axis.errorbar(
            limits,
            [row.validation_mean for row in rows],
            yerr=[row.validation_std for row in rows],
            fmt="o-",
            capsize=3,
            markersize=5,
            elinewidth=1.1,
            color=VALIDATION_COLOR,
            label="Валидация ± 1 ст. откл.",
        )
        axis.set_xscale("log")
        axis.set_xticks(limits)
        axis.xaxis.set_major_formatter(ScalarFormatter())
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.set_title(dataset.name, loc="left", weight="bold", color="#163F54")
        axis.set_xlabel("Лимит числа деревьев")
        axis.grid(axis="y", color="#DFE7EB")
        style_axes(axis)
    axes[0, 0].set_ylabel("Сбалансированная точность")
    axes[0, 0].legend(loc="lower right", frameon=False, fontsize=9.5)
    save_figure(figure, path)


def plot_decision_maps(path: Path, dataset: Dataset, fold: Fold) -> None:
    train, validation = fold
    lower = dataset.features.min(axis=0) - 0.2
    upper = dataset.features.max(axis=0) + 0.2
    grid_x, grid_y = np.meshgrid(
        np.linspace(lower[0], upper[0], 240),
        np.linspace(lower[1], upper[1], 240),
    )
    grid = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    figure = Figure(figsize=(8.6, 2.85), layout="constrained")
    axes = figure.subplots(1, len(DECISION_MAP_LIMITS), sharex=True, sharey=True)
    background = ListedColormap(["#dbeafa", "#f7e1d7"])
    validation_features = dataset.features[validation]
    validation_labels = dataset.labels[validation]
    for axis, limit in zip(axes, DECISION_MAP_LIMITS, strict=True):
        model = fit_model(dataset.features[train], dataset.labels[train], limit)
        prediction = model.predict(grid).reshape(grid_x.shape)
        axis.contourf(
            grid_x, grid_y, prediction, levels=[-0.5, 0.5, 1.5], cmap=background
        )
        axis.contour(
            grid_x, grid_y, prediction, levels=[0.5], colors="#354E5C", linewidths=0.9
        )
        for label, color in enumerate(CLASS_COLORS):
            points = validation_features[validation_labels == label]
            axis.scatter(
                *points.T,
                s=13,
                marker=("o", "^")[label],
                color=color,
                edgecolors="white",
                linewidths=0.25,
                label=f"Класс {label}",
            )
        axis.set_aspect("equal")
        axis.set_title(
            f"Число деревьев — {len(model.estimators_)}",
            fontsize=10,
            weight="bold",
            color="#163F54",
        )
        axis.set_xlabel("Признак 1", fontsize=9)
        style_axes(axis)
    axes[0].set_ylabel("Признак 2")
    axes[-1].legend(loc="upper right", fontsize=8, borderpad=0.3, handletextpad=0.1)
    save_figure(figure, path)
