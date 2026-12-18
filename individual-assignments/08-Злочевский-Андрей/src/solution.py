"""Задание 08. Утечка данных при стандартизации до разбиения.

Основной режим: scikit-learn. Режим reference — независимая проверка на NumPy.
Запуск: python src/solution.py [--backend sklearn|reference] [--output ...]
"""
import argparse
import json
from pathlib import Path
import numpy as np
from reference import ReferenceScaler, ReferenceKNN, ReferencePipeline, reference_metrics

FEATURES = [
    "alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium",
    "total_phenols", "flavanoids", "nonflavanoid_phenols", "proanthocyanins",
    "color_intensity", "hue", "od280/od315_of_diluted_wines", "proline",
]
METRICS = ("Accuracy", "Precision", "Recall", "F1")
METHODS = ("До split", "После split", "Pipeline")
SEED = 42
STRESS_FEATURE = FEATURES.index("flavanoids")
STRESS_LEVELS = (0, 1, 3, 10, 30, 100)


def backend_components(backend):
    """Изолируем только реализацию алгоритмов; выборки и настройки одинаковы."""
    if backend == "sklearn":
        from sklearn.preprocessing import StandardScaler
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

        def model():
            return KNeighborsClassifier(n_neighbors=5, weights="uniform", algorithm="brute",
                                        metric="euclidean")

        def pipeline():
            return Pipeline([("scale", StandardScaler()), ("model", model())])

        def metrics(y, pred):
            return {
                "Accuracy": accuracy_score(y, pred),
                "Precision": precision_score(y, pred, average="macro", zero_division=0),
                "Recall": recall_score(y, pred, average="macro", zero_division=0),
                "F1": f1_score(y, pred, average="macro", zero_division=0),
            }
        return StandardScaler, model, pipeline, metrics
    if backend == "reference":
        return ReferenceScaler, ReferenceKNN, ReferencePipeline, reference_metrics
    raise ValueError(f"Unknown backend: {backend}")


def load_data():
    """Локальная копия Wine: сеть не нужна. Последний столбец — метка класса."""
    data = np.loadtxt(Path(__file__).parent / "data" / "wine_data.csv",
                      delimiter=",", skiprows=1)
    X, y = data[:, :-1], data[:, -1].astype(int)
    assert X.shape == (178, 13) and set(y) == {0, 1, 2}
    return X, y


def split_indices(y, seed=SEED, test_fraction=0.25):
    """Стратифицированные индексы с фиксированным seed, общие для всех методов."""
    rng = np.random.default_rng(seed)
    train, test = [], []
    for label in np.unique(y):
        indices = rng.permutation(np.flatnonzero(y == label))
        n_test = int(np.ceil(len(indices) * test_fraction))
        test.extend(indices[:n_test])
        train.extend(indices[n_test:])
    train, test = np.sort(train), np.sort(test)
    assert len(np.intersect1d(train, test)) == 0
    assert len(train) + len(test) == len(y)
    return train, test


def compare_protocols(X, y, train, test, backend="sklearn"):
    """Меняется только порядок обучения скейлера; модель и индексы одинаковы."""
    Scaler, make_model, make_pipeline, metrics = backend_components(backend)

    # 1. Ошибка: fit на всех объектах, включая контрольные.
    leaky = Scaler()
    X_all_scaled = leaky.fit_transform(X)
    train_leaky = X_all_scaled[train]
    wrong = make_model().fit(train_leaky, y[train])
    pred_wrong = wrong.predict(X_all_scaled[test])

    # 2. Правильно: сначала разбиение, fit только на train, один transform.
    clean = Scaler()
    train_clean = clean.fit_transform(X[train])
    right = make_model().fit(train_clean, y[train])
    pred_right = right.predict(clean.transform(X[test]))

    # 3. Правильно + безопаснее для CV: соединить скейлер и модель.
    pipe = make_pipeline()
    pipe.fit(X[train], y[train])
    pred_pipe = pipe.predict(X[test])

    pipe_scaler = pipe.named_steps["scale"]
    assert np.allclose(pipe_scaler.mean_, clean.mean_)
    assert np.allclose(pipe_scaler.scale_, clean.scale_)
    assert np.array_equal(pred_pipe, pred_right)
    assert int(leaky.n_samples_seen_) == len(X)
    assert int(clean.n_samples_seen_) == len(train)
    return {
        "metrics": {name: metrics(y[test], pred) for name, pred in
                    zip(METHODS, (pred_wrong, pred_right, pred_pipe))},
        "predictions": (pred_wrong, pred_right, pred_pipe),
        "scalers": (leaky, clean, pipe_scaler),
        "scaled_train": (train_leaky, train_clean),
    }


def numerical_example(backend="sklearn"):
    Scaler, _, _, _ = backend_components(backend)
    X_train = np.array([[1.], [2.], [3.]])
    X_test = np.array([[100.]])
    correct = Scaler().fit(X_train)
    wrong = Scaler().fit(np.vstack([X_train, X_test]))
    return {
        "train": X_train.ravel().tolist(), "test": X_test.ravel().tolist(),
        "clean_mean": float(correct.mean_[0]), "clean_scale": float(correct.scale_[0]),
        "leaky_mean": float(wrong.mean_[0]), "leaky_scale": float(wrong.scale_[0]),
        "clean_train_z": correct.transform(X_train).ravel().tolist(),
        "leaky_train_z": wrong.transform(X_train).ravel().tolist(),
        "clean_test_z": float(correct.transform(X_test)[0, 0]),
        "leaky_test_z": float(wrong.transform(X_test)[0, 0]),
    }


def toy_geometry(backend="sklearn"):
    """Двухмерная демонстрация 1-NN: изменение чужого test меняет класс probe."""
    Scaler, _, _, _ = backend_components(backend)
    train = np.array([[0., 0.], [4., 2.]])
    probe = np.array([[3., 0.2]])
    result = []
    for other in (np.array([[2., 1.]]), np.array([[2., 100.]])):
        for label, fit_data in (("После split", train),
                                ("До split", np.vstack([train, probe, other]))):
            scaler = Scaler().fit(fit_data)
            distances = np.linalg.norm(scaler.transform(train) - scaler.transform(probe), axis=1)
            result.append({"other_y": float(other[0, 1]), "method": label,
                           "scale": scaler.scale_.tolist(), "distances": distances.tolist(),
                           "predicted_class": int(distances.argmin())})
    return result


def run_study(backend="sklearn"):
    X, y = load_data()
    train, test = split_indices(y)
    main = compare_protocols(X, y, train, test, backend)
    _, _, _, metrics = backend_components(backend)
    wrong, right, _ = main["scalers"]

    # Фиксированный стресс-тест: меняем ОДНО тестовое значение.
    # Оцениваем остальные тестовые объекты отдельно, чтобы исключить прямой
    # эффект изменения признака у самого выброса.
    stress_row = test[0]
    keep = test != stress_row
    stress_results = []
    for level in STRESS_LEVELS:
        X_stress = X.copy()
        X_stress[stress_row, STRESS_FEATURE] += level * right.scale_[STRESS_FEATURE]
        assert np.array_equal(X_stress[train], X[train])
        experiment = compare_protocols(X_stress, y, train, test, backend)
        l, c, _ = experiment["scalers"]
        pred_l, pred_c, pred_p = experiment["predictions"]
        assert np.array_equal(pred_c[keep], main["predictions"][1][keep])
        assert np.array_equal(pred_p[keep], main["predictions"][2][keep])
        assert np.allclose(c.mean_, right.mean_) and np.allclose(c.scale_, right.scale_)
        stress_results.append({
            "level": level,
            "value": float(X_stress[stress_row, STRESS_FEATURE]),
            "mean_leaky": float(l.mean_[STRESS_FEATURE]),
            "mean_clean": float(c.mean_[STRESS_FEATURE]),
            "scale_leaky": float(l.scale_[STRESS_FEATURE]),
            "scale_clean": float(c.scale_[STRESS_FEATURE]),
            "changed_leaky": int(np.count_nonzero(pred_l[keep] != main["predictions"][0][keep])),
            "changed_clean": int(np.count_nonzero(pred_c[keep] != main["predictions"][1][keep])),
            "train_shift_leaky": float(np.max(np.abs(experiment["scaled_train"][0] - main["scaled_train"][0]))),
            "train_shift_clean": float(np.max(np.abs(experiment["scaled_train"][1] - main["scaled_train"][1]))),
            "metrics_untouched": {name: metrics(y[test][keep], p[keep])
                                  for name, p in zip(METHODS, (pred_l, pred_c, pred_p))},
            "metrics_all": experiment["metrics"],
        })

    # 30 заранее заданных seed. Сравнение парное, без выбора удачного split.
    repeats = []
    for seed in range(30):
        tr, te = split_indices(y, seed=seed)
        result = compare_protocols(X, y, tr, te, backend)
        repeats.append({"seed": seed, "metrics": result["metrics"]})
    differences = np.array([100 * (r["metrics"][METHODS[0]]["Accuracy"]
                                   - r["metrics"][METHODS[1]]["Accuracy"])
                            for r in repeats])
    summary = {method: {metric: {
        "mean": float(np.mean([r["metrics"][method][metric] for r in repeats])),
        "std": float(np.std([r["metrics"][method][metric] for r in repeats], ddof=1)),
    } for metric in METRICS} for method in METHODS}

    feature_rows = [{
        "name": name, "mean_leaky": float(wrong.mean_[j]), "mean_clean": float(right.mean_[j]),
        "scale_leaky": float(wrong.scale_[j]), "scale_clean": float(right.scale_[j]),
        "scale_ratio": float(wrong.scale_[j] / right.scale_[j]),
    } for j, name in enumerate(FEATURES)]
    return {
        "backend": backend, "dataset": "Wine", "n": len(X), "p": X.shape[1],
        "train_size": len(train), "test_size": len(test),
        "class_counts": np.bincount(y).tolist(),
        "train_counts": np.bincount(y[train]).tolist(), "test_counts": np.bincount(y[test]).tolist(),
        "seed": SEED, "k": 5, "numerical": numerical_example(backend),
        "toy_geometry": toy_geometry(backend),
        "main_metrics": main["metrics"],
        "n_samples_seen": [int(s.n_samples_seen_) for s in main["scalers"]],
        "prediction_disagreements": int(np.count_nonzero(main["predictions"][0] != main["predictions"][1])),
        "features": feature_rows,
        "stress_feature": FEATURES[STRESS_FEATURE], "stress_row": int(stress_row),
        "untouched_test_size": int(keep.sum()), "stress": stress_results,
        "repeats": repeats, "repeat_summary": summary,
        "gap_pp": {"mean": float(differences.mean()), "min": float(differences.min()),
                   "max": float(differences.max()),
                   "positive": int((differences > 0).sum()),
                   "zero": int((differences == 0).sum()),
                   "negative": int((differences < 0).sum()),
                   "values": differences.tolist()},
    }


def print_metrics(metrics):
    print(f"{'Метод':<18}" + "".join(f"{m:>12}" for m in METRICS))
    for method, row in metrics.items():
        print(f"{method:<18}" + "".join(f"{row[m]:12.4f}" for m in METRICS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["sklearn", "reference"], default="sklearn")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    result = run_study(args.backend)
    print(f"Backend: {result['backend']} | train={result['train_size']} | test={result['test_size']}")
    print_metrics(result["main_metrics"])
    print("Gap across 30 splits (percentage points):", result["gap_pp"]["mean"])
    for row in result["stress"]:
        print("Stress:", row["level"], "sigma; changed untouched predictions:",
              row["changed_leaky"], row["changed_clean"])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
