from __future__ import annotations

import numpy as np


def standardize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    return (x - mean) / scale


def pairwise_distances(x: np.ndarray) -> np.ndarray:
    squares = np.sum(x * x, axis=1)
    d2 = squares[:, None] + squares[None, :] - 2 * x @ x.T
    np.maximum(d2, 0, out=d2)
    return np.sqrt(d2)


def neighbor_graph(x: np.ndarray, n_neighbors: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """Вернуть симметричные веса W и локальные масштабы sigma."""
    n = len(x)
    if not 2 <= n_neighbors < n:
        raise ValueError("Нужно 2 <= n_neighbors < число объектов")
    distances = pairwise_distances(x)
    np.fill_diagonal(distances, np.inf)
    neighbors = np.argpartition(distances, n_neighbors - 1, axis=1)[:, :n_neighbors]
    row = np.arange(n)[:, None]
    local_d = distances[row, neighbors]
    rho = np.min(local_d, axis=1)
    target = np.log2(n_neighbors)
    lo = np.full(n, 1e-8)
    hi = np.full(n, max(1.0, float(np.max(local_d))) * 100)
    shifted = np.maximum(0.0, local_d - rho[:, None])
    for _ in range(64):
        mid = (lo + hi) / 2
        totals = np.exp(-shifted / mid[:, None]).sum(axis=1)
        lo = np.where(totals < target, mid, lo)
        hi = np.where(totals >= target, mid, hi)
    sigma = (lo + hi) / 2
    directed = np.zeros((n, n), dtype=np.float64)
    directed[row, neighbors] = np.exp(-shifted / sigma[:, None])
    weights = directed + directed.T - directed * directed.T
    np.fill_diagonal(weights, 0.0)
    return weights, sigma


def fit_ab(min_dist: float = 0.1, spread: float = 1.0) -> tuple[float, float]:
    """Подбор a,b к целевой кривой без scipy.optimize."""
    if min_dist < 0 or spread <= 0:
        raise ValueError("min_dist >= 0 и spread > 0 обязательны")
    grid = np.linspace(0, 3 * spread, 300)
    target = np.exp(-np.maximum(0, grid - min_dist) / spread)

    def error(log_a: float, log_b: float) -> float:
        a, b = np.exp(log_a), np.exp(log_b)
        curve = 1 / (1 + a * grid ** (2 * b))
        return float(np.mean((curve - target) ** 2))

    point = np.log(np.array([1.5, 0.9]))
    step = 0.5
    for _ in range(80):
        candidates = [point, point + [step, 0], point - [step, 0],
                      point + [0, step], point - [0, step]]
        best = min(candidates, key=lambda p: error(*p))
        if np.array_equal(best, point):
            step *= 0.5
        else:
            point = best
        if step < 1e-7:
            break
    return tuple(np.exp(point))


def embed(x: np.ndarray, n_neighbors: int = 15, min_dist: float = 0.1,
          spread: float = 1.0, epochs: int = 200,
          random_state: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Построить граф и двумерную карту; вернуть (Y, W)."""
    rng = np.random.default_rng(random_state)
    weights, _ = neighbor_graph(x, n_neighbors)
    a, b = fit_ab(min_dist, spread)
    edges_i, edges_j = np.nonzero(np.triu(weights, 1))
    edge_weights = weights[edges_i, edges_j]
    probabilities = edge_weights / edge_weights.sum()

    # Случайный старт: допустимый вариант инициализации UMAP.
    y = rng.normal(0, 1.0, size=(len(x), 2))
    samples_per_epoch = len(x) * 2
    for epoch in range(epochs):
        eta = 0.08 * (1 - epoch / epochs)
        selected = rng.choice(len(edges_i), size=samples_per_epoch,
                              p=probabilities)
        i, j = edges_i[selected], edges_j[selected]
        delta = y[i] - y[j]
        r2 = np.maximum(np.sum(delta * delta, axis=1), 1e-6)
        q = 1 / (1 + a * r2 ** b)
        pull = (-2 * a * b * r2 ** (b - 1) * q)[:, None] * delta
        pull = np.clip(eta * pull, -0.1, 0.1)
        np.add.at(y, i, pull)
        np.add.at(y, j, -pull)

        k = rng.integers(len(x), size=samples_per_epoch * 2)
        neg_i = np.repeat(i, 2)
        delta = y[neg_i] - y[k]
        r2 = np.maximum(np.sum(delta * delta, axis=1), 1e-6)
        q = 1 / (1 + a * r2 ** b)
        push = (2 * b * q / (0.001 + r2))[:, None] * delta
        push[neg_i == k] = 0
        np.add.at(y, neg_i, np.clip(0.1 * eta * push, -0.02, 0.02))
        y -= y.mean(axis=0)
    return y, weights


def pca_2d(x: np.ndarray) -> np.ndarray:
    centered = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt[:2].T
