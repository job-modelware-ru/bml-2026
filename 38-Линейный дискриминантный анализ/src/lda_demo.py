import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def numerical_example():
    class_a = np.array([(1, 0), (-1, 0), (0, 1), (0, -1)])
    class_b = class_a + [4, 2]
    mean_a, mean_b = class_a.mean(axis=0), class_b.mean(axis=0)
    # The classes have equal sample sizes, so the pooled sample covariance is their average.
    covariance = (np.cov(class_a.T) + np.cov(class_b.T)) / 2
    weights = np.linalg.solve(covariance, mean_b - mean_a)
    threshold = weights @ ((mean_a + mean_b) / 2)
    points = np.array([(1, 2), (3, 1)])
    classes = np.where(points @ weights > threshold, "B", "A")
    print("Means:", mean_a, mean_b)
    print("Pooled covariance:\n", covariance)
    print("Weights:", weights, "Threshold:", threshold)
    print("New points:", points.tolist(), "Classes:", classes.tolist())

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(*class_a.T, color="#215a98", label="Класс A")
    ax.scatter(*class_b.T, color="#9b4a22", label="Класс B")
    line_x = np.linspace(0, 3, 100)
    line_y = (threshold - weights[0] * line_x) / weights[1]
    ax.plot(line_x, line_y, color="#272727", label="Граница LDA")
    ax.scatter(*points.T, color="#272727", marker="x", label="Новые точки")
    ax.set(xlabel="x₁", ylabel="x₂", ylim=(-1.5, 3.8), aspect="equal")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def iris_example():
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    lda = LinearDiscriminantAnalysis()
    logistic = LogisticRegression(max_iter=1000)
    scores = {}
    for name, model in [("LDA", lda), ("Logistic regression", logistic)]:
        model.fit(X_train, y_train)
        scores[name] = accuracy_score(y_test, model.predict(X_test))
        print(f"{name}: {scores[name]:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    colors = ["#215a98", "#9b4a22", "#643889"]
    projections = [PCA(n_components=2).fit(X_train), lda]
    for ax, projection, title in zip(axes, projections, ["PCA", "LDA"]):
        projected = projection.transform(X_test)
        for label, color in enumerate(colors):
            ax.scatter(*projected[y_test == label].T, color=color, label=label, s=24)
        ax.set(title=title, xlabel="Компонента 1", ylabel="Компонента 2")
    axes[1].legend(title="Класс", loc="best")
    return fig, scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, help="Save figures instead of displaying them")
    args = parser.parse_args()

    example = numerical_example()
    iris, _ = iris_example()
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        example.savefig(args.output_dir / "example.png", dpi=180)
        iris.savefig(args.output_dir / "iris.png", dpi=180)
    else:
        plt.show()
