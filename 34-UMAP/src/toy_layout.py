import numpy as np
from from_scratch_umap import fit_ab

# Input: rounded graph weights from the hand calculation.
W = np.array([
    [0, 1, .473471, .391994],
    [1, 0, .656326, .473471],
    [.473471, .656326, 0, 1],
    [.391994, .473471, 1, 0],
], dtype=float)
min_dist, spread = .1, 1.0
epochs, eta0, negatives = 100, 1.0, 5
rng = np.random.default_rng(42)

# Block 1: initial 2D coordinates from the graph Laplacian.
degree = W.sum(axis=1)
L = np.eye(len(W)) - W / np.sqrt(np.outer(degree, degree))
_, vectors = np.linalg.eigh(L)
Y = vectors[:, 1:3].copy()  # skip the first eigenvector

# Block 2: fit smooth q(r) to min_dist and spread.
a, b = fit_ab(min_dist, spread)

# Block 3: select strong edges more often.
i_edge, j_edge = np.triu_indices(len(W), k=1)
weights = W[i_edge, j_edge]
probabilities = weights / weights.sum()

# Block 4: attraction and repulsion update Y.
for epoch in range(epochs):
    eta = eta0 * (1 - epoch / epochs)
    for _ in range(len(weights)):
        edge = rng.choice(len(weights), p=probabilities)
        i, j = i_edge[edge], j_edge[edge]
        delta = Y[i] - Y[j]
        r2 = delta @ delta
        if r2 > 0:
            q = 1 / (1 + a * r2 ** b)
            pull = -2 * a * b * r2 ** (b - 1) * q * delta
            step = eta * np.clip(pull, -4, 4)
            Y[i] += step
            Y[j] -= step

        for _ in range(negatives):
            k = rng.integers(len(W))
            if k == i:
                continue
            delta = Y[i] - Y[k]
            r2 = delta @ delta
            q = 1 / (1 + a * r2 ** b)
            push = 2 * b * q * delta / (.001 + r2)
            Y[i] += eta * np.clip(push, -4, 4)

print("a, b:", round(a, 6), round(b, 6))
print("Y:\n", np.round(Y, 3))
