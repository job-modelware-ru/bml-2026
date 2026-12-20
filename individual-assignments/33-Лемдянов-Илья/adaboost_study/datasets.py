from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import make_moons


SPAMBASE_PATH = Path(__file__).resolve().parents[1] / "data" / "spambase.data"


@dataclass(frozen=True)
class Dataset:
    name: str
    features: NDArray[np.float64]
    labels: NDArray[np.int64]


def load_datasets() -> tuple[Dataset, ...]:
    spambase = np.loadtxt(SPAMBASE_PATH, delimiter=",")
    if spambase.shape != (4601, 58) or not np.isfinite(spambase).all():
        raise ValueError(f"Некорректный формат данных в {SPAMBASE_PATH}")
    if not np.array_equal(np.unique(spambase[:, -1]), [0, 1]):
        raise ValueError("Ожидались метки 0 и 1 в Spambase")

    moon_features, moon_labels = make_moons(
        n_samples=1200, noise=0.25, random_state=42
    )
    return (
        Dataset("Spambase", spambase[:, :-1], spambase[:, -1].astype(np.int64)),
        Dataset("Make Moons", moon_features, moon_labels.astype(np.int64)),
    )
