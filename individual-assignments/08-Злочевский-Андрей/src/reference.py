"""Независимая численная проверка методов на NumPy.

Это НЕ sklearn и не замена его API для промышленной работы. Модуль нужен,
чтобы проверять результаты даже в окружении без установленного sklearn.
"""
import numpy as np


class ReferenceScaler:
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.var_ = X.var(axis=0, ddof=0)
        self.scale_ = np.sqrt(self.var_)
        self.scale_[self.scale_ == 0] = 1.0
        self.n_samples_seen_ = len(X)
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class ReferenceKNN:
    """Евклидово расстояние, k=5, равные веса, при ничьей меньший класс."""
    def fit(self, X, y):
        self.X = np.asarray(X, dtype=float).copy()
        self.y = np.asarray(y, dtype=int).copy()
        self.classes_ = np.unique(self.y)
        return self

    def predict(self, X):
        distances = ((np.asarray(X)[:, None, :] - self.X[None, :, :]) ** 2).sum(axis=2)
        neighbors = np.argsort(distances, axis=1, kind="stable")[:, :5]
        votes = self.y[neighbors]
        return np.array([self.classes_[np.argmax([(row == c).sum()
                                                  for c in self.classes_])]
                         for row in votes])


class ReferencePipeline:
    """Независимая иллюстрация порядка fit/transform; не sklearn.Pipeline."""
    def __init__(self):
        self.named_steps = {"scale": ReferenceScaler(), "model": ReferenceKNN()}

    def fit(self, X, y):
        transformed = self.named_steps["scale"].fit_transform(X)
        self.named_steps["model"].fit(transformed, y)
        return self

    def predict(self, X):
        return self.named_steps["model"].predict(self.named_steps["scale"].transform(X))


def reference_metrics(y, pred):
    precision, recall, f1 = [], [], []
    for label in np.unique(np.concatenate([y, pred])):
        tp = np.count_nonzero((y == label) & (pred == label))
        fp = np.count_nonzero((y != label) & (pred == label))
        fn = np.count_nonzero((y == label) & (pred != label))
        p = tp / (tp + fp) if tp + fp else 0
        r = tp / (tp + fn) if tp + fn else 0
        precision.append(p)
        recall.append(r)
        f1.append(2 * p * r / (p + r) if p + r else 0)
    return {"Accuracy": float(np.mean(y == pred)),
            "Precision": float(np.mean(precision)),
            "Recall": float(np.mean(recall)),
            "F1": float(np.mean(f1))}
