from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from from_scratch_umap import embed, pca_2d, standardize


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    with np.load(root / "assets" / "digits_data.npz") as data:
        x = standardize(data["X"])
        labels = data["labels"]
    pca = pca_2d(x)
    projected, weights = embed(x, n_neighbors=15, min_dist=0.1,
                               epochs=200, random_state=42)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    for ax, coords, title in zip(axes, (pca, projected),
                                 ("PCA (NumPy)", "UMAP (свой код)")):
        dots = ax.scatter(coords[:, 0], coords[:, 1], c=labels,
                          cmap="tab10", s=7, alpha=.7, vmin=-.5, vmax=9.5)
        ax.set(title=title, xlabel="Координата 1", ylabel="Координата 2")
    fig.colorbar(dots, ax=axes, ticks=range(10), label="Цифра (только для цвета)")
    output = root / "digits_umap_pca.png"
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"X: {x.shape}; Y: {projected.shape}; ненулевых связей: {np.count_nonzero(weights)//2}")
    print(output)


if __name__ == "__main__":
    main()
