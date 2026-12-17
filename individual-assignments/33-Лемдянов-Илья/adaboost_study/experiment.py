from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby
from statistics import mean, stdev

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

from .datasets import Dataset


ESTIMATOR_LIMITS = (1, 5, 10, 25, 50, 100, 200)
DECISION_MAP_LIMITS = (1, 25, 200)
N_SPLITS = 5
RANDOM_STATE = 42
LEARNING_RATE = 1.0
Fold = tuple[NDArray[np.intp], NDArray[np.intp]]


@dataclass(frozen=True)
class FoldScore:
    dataset: str
    fold: int
    estimator_limit: int
    fitted_estimators: int
    train_balanced_accuracy: float
    validation_balanced_accuracy: float


@dataclass(frozen=True)
class Summary:
    dataset: str
    estimator_limit: int
    fitted_estimators_min: int
    fitted_estimators_max: int
    train_mean: float
    train_std: float
    validation_mean: float
    validation_std: float


def make_folds(dataset: Dataset) -> list[Fold]:
    unique_features, group_ids = np.unique(dataset.features, axis=0, return_inverse=True)
    rng = np.random.default_rng(RANDOM_STATE)
    shuffled_ids = rng.permutation(len(unique_features))[group_ids]
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=False)
    return list(splitter.split(dataset.features, dataset.labels, shuffled_ids))


def fit_model(
    features: NDArray[np.float64], labels: NDArray[np.int64], estimator_limit: int
) -> AdaBoostClassifier:
    model = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1),
        n_estimators=estimator_limit,
        learning_rate=LEARNING_RATE,
        random_state=RANDOM_STATE,
    )
    return model.fit(features, labels)


def evaluate(dataset: Dataset, folds: Sequence[Fold]) -> list[FoldScore]:
    scores = []
    for fold_number, (train, validation) in enumerate(folds, start=1):
        x_train, y_train = dataset.features[train], dataset.labels[train]
        x_validation = dataset.features[validation]
        y_validation = dataset.labels[validation]

        for estimator_limit in ESTIMATOR_LIMITS:
            model = fit_model(x_train, y_train, estimator_limit)
            scores.append(
                FoldScore(
                    dataset=dataset.name,
                    fold=fold_number,
                    estimator_limit=estimator_limit,
                    fitted_estimators=len(model.estimators_),
                    train_balanced_accuracy=float(
                        balanced_accuracy_score(y_train, model.predict(x_train))
                    ),
                    validation_balanced_accuracy=float(
                        balanced_accuracy_score(y_validation, model.predict(x_validation))
                    ),
                )
            )
    return scores


def summarize(scores: Sequence[FoldScore]) -> list[Summary]:
    def key(score: FoldScore) -> tuple[str, int]:
        return score.dataset, score.estimator_limit

    summaries = []
    for (dataset, estimator_limit), group in groupby(sorted(scores, key=key), key=key):
        rows = list(group)
        fitted = [row.fitted_estimators for row in rows]
        train = [row.train_balanced_accuracy for row in rows]
        validation = [row.validation_balanced_accuracy for row in rows]
        summaries.append(
            Summary(
                dataset=dataset,
                estimator_limit=estimator_limit,
                fitted_estimators_min=min(fitted),
                fitted_estimators_max=max(fitted),
                train_mean=mean(train),
                train_std=stdev(train),
                validation_mean=mean(validation),
                validation_std=stdev(validation),
            )
        )
    return summaries


def select_sizes(rows: Sequence[Summary], tolerance: float = 0.01) -> tuple[Summary, Summary]:
    best = max(rows, key=lambda row: row.validation_mean)
    eligible = (row for row in rows if row.validation_mean >= best.validation_mean - tolerance)
    compact = min(eligible, key=lambda row: row.estimator_limit)
    return best, compact
