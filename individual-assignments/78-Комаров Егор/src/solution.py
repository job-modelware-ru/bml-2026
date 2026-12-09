import math
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from scipy import stats

from sklearn.base import clone
from sklearn.datasets import (
    load_breast_cancer,
    load_digits,
    load_iris,
    load_wine,
    make_classification,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
    cross_val_score,
    cross_validate,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
N_JOBS = joblib.cpu_count()
FIGURES = Path(__file__).resolve().parent / "figures"
FIGURES.mkdir(exist_ok=True)


def save_figure(name):
    path = FIGURES / f"{name}.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"[график сохранён: {path.name}]")


BLUE, ORANGE, AQUA, RED, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#e34948", "#8a5cc7"
INK, INK_2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"

plt.rcParams.update({
    "figure.dpi": 110, "font.size": 9.5, "axes.titlesize": 10.5, "axes.titlecolor": INK,
    "axes.labelcolor": INK_2, "axes.edgecolor": AXIS, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK_2, "ytick.color": INK_2, "legend.frameon": False, "lines.linewidth": 2,
})

DATASETS = {
    "iris": load_iris(return_X_y=True),
    "wine": load_wine(return_X_y=True),
    "breast_cancer": load_breast_cancer(return_X_y=True),
    "digits": load_digits(return_X_y=True),
}
for name, (X, y) in DATASETS.items():
    print(f"{name:14s} объектов={X.shape[0]:5d}  признаков={X.shape[1]:3d}  классов={len(np.unique(y))}")

MODELS = {
    "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    "kNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
    "SVC (RBF)": make_pipeline(StandardScaler(), SVC()),
    "DecisionTree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "GaussianNB": GaussianNB(),
}


def k_fold_indices(n, n_splits):
    sizes = np.full(n_splits, n // n_splits)
    sizes[: n % n_splits] += 1
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    for start, stop in zip(bounds[:-1], bounds[1:]):
        test = np.arange(start, stop)
        yield np.setdiff1d(np.arange(n), test), test


def k_fold_scores(model, X, y, n_splits, splits=None):
    splits = splits if splits is not None else k_fold_indices(len(y), n_splits)
    scores = []
    for train, test in splits:
        fitted = clone(model).fit(X[train], y[train])
        scores.append(fitted.score(X[test], y[test]))
    return np.array(scores)


X_wine, y_wine = DATASETS["wine"]
for n_splits in (3, 10):
    own_splits = list(k_fold_indices(len(y_wine), n_splits))
    library_splits = list(KFold(n_splits).split(X_wine))
    same_splits = all(np.array_equal(a[1], b[1]) for a, b in zip(own_splits, library_splits))
    cv = StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_STATE)
    model = MODELS["LogisticRegression"]
    own = k_fold_scores(model, X_wine, y_wine, n_splits, cv.split(X_wine, y_wine))
    library = cross_val_score(model, X_wine, y_wine, cv=cv)
    print(f"K = {n_splits:2d}: блоки совпадают с KFold: {same_splits};  "
          f"max |own - cross_val_score| = {np.abs(own - library).max():.1e};  оценка = {own.mean():.4f}")


rows = []
for n_splits in (2, 3, 5, 10, 20):
    n = len(y_wine)
    train_size, test_size = n - n // n_splits, n // n_splits
    rows.append({
        "K": n_splits,
        "обучение, доля": round(1 - 1 / n_splits, 3),
        "обучение (wine)": f"{n - math.ceil(n / n_splits)}–{train_size}",
        "контроль (wine)": f"{test_size}–{math.ceil(n / n_splits)}",
        "шаг accuracy блока, п.п.": round(100 / test_size, 1),
        "общая часть обучающих выборок": round((n_splits - 2) / (n_splits - 1), 3),
        "обучений": n_splits,
    })
print(pd.DataFrame(rows).to_string(index=False))


X_syn, y_syn = make_classification(n_samples=40_000, n_features=20, n_informative=6, n_redundant=4,
                                   class_sep=0.8, flip_y=0.03, random_state=RANDOM_STATE)
POPULATIONS = {
    "synthetic": (X_syn, y_syn, 100, np.arange(20_000, 40_000)),
    "breast_cancer": (*DATASETS["breast_cancer"], 100, None),
    "digits": (*DATASETS["digits"], 200, None),
}


def draw_sample(population, rng, size=None):
    X, y, n, test = POPULATIONS[population]
    pool = np.arange(20_000) if test is not None else np.arange(len(y))
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=size or n, random_state=rng.randint(2**31 - 1))
    sample = pool[next(splitter.split(pool, y[pool]))[0]]
    test = test if test is not None else np.setdiff1d(pool, sample)
    return X[sample], y[sample], X[test], y[test]


def subsample(X, y, size, rng):
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=size, random_state=rng.randint(2**31 - 1))
    index = next(splitter.split(X, y))[0]
    return X[index], y[index]


def learning_curve_repeat(population, model, sizes, seed):
    rng = np.random.RandomState(seed)
    X_s, y_s, X_t, y_t = draw_sample(population, rng)
    scores = []
    for size in sizes:
        X_m, y_m = (X_s, y_s) if size == len(y_s) else subsample(X_s, y_s, size, rng)
        scores.append(clone(model).fit(X_m, y_m).score(X_t, y_t))
    return scores


def run_chunk(function, args, seeds):
    return [function(*args, seed) for seed in seeds]


def parallel_repeats(function, args, n_repeats, first_seed=0):
    chunks = np.array_split(np.arange(first_seed, first_seed + n_repeats), 4 * N_JOBS)
    results = Parallel(n_jobs=N_JOBS)(delayed(run_chunk)(function, args, chunk) for chunk in chunks)
    return [record for chunk in results for record in chunk]


LC_REPEATS = 100
LC_FRACTIONS = np.array([0.3, 0.5, 2 / 3, 0.8, 0.9, 1.0])
curves = {}
for population, (_, _, n, _) in POPULATIONS.items():
    sizes = np.round(n * LC_FRACTIONS).astype(int)
    for model_name, model in MODELS.items():
        scores = np.array(parallel_repeats(learning_curve_repeat, (population, model, sizes), LC_REPEATS))
        curves[population, model_name] = pd.DataFrame(scores, columns=sizes)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
colors = dict(zip(MODELS, [BLUE, ORANGE, AQUA, RED, VIOLET]))
for ax, (population, (_, _, n, _)) in zip(axes, POPULATIONS.items()):
    for model_name in MODELS:
        curve = curves[population, model_name].mean()
        ax.plot(curve.index, curve.values, marker="o", ms=3.5, color=colors[model_name], label=model_name)
    for n_splits, ls in ((3, ":"), (10, "--")):
        ax.axvline(n * (n_splits - 1) / n_splits, color=INK_2, ls=ls, lw=1)
        ax.text(n * (n_splits - 1) / n_splits, ax.get_ylim()[0], f" K={n_splits}", color=INK_2,
                fontsize=8, va="bottom", rotation=90)
    ax.set_title(f"{population}, n = {n}")
    ax.set_xlabel("размер обучающей выборки m")
axes[0].set_ylabel("ожидаемая accuracy")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(MODELS), bbox_to_anchor=(0.5, -0.04))
fig.suptitle("Кривые обучения: средняя accuracy модели, обученной на m объектах", color=INK)
plt.tight_layout(rect=(0, 0.04, 1, 1))
save_figure("1_learning_curves")


def lc_difference(population, model_name, k):
    curve = curves[population, model_name]
    n = POPULATIONS[population][2]
    difference = 100 * (curve[round(n * (k - 1) / k)] - curve[n])
    return difference.mean(), difference.std() / np.sqrt(len(difference))


predicted_bias = pd.DataFrame({
    (population, model_name): {f"K={k}": "{:+.2f} ± {:.2f}".format(*lc_difference(population, model_name, k))
                               for k in (3, 10)}
    for population in POPULATIONS for model_name in MODELS}).T
print("Acc(n(K-1)/K) - Acc(n), п.п. (среднее ± стандартная ошибка):")
print(predicted_bias.to_string())


K_VALUES = [2, 3, 5, 10, 20]
N_REPEATS = 150


def simulate(population, model, seed):
    warnings.filterwarnings("ignore", message="The least populated class")
    rng = np.random.RandomState(seed)
    X_s, y_s, X_t, y_t = draw_sample(population, rng)
    record = {"true": clone(model).fit(X_s, y_s).score(X_t, y_t)}
    for n_splits in K_VALUES:
        for partition in (0, 1) if n_splits in (3, 10) else (0,):
            cv = StratifiedKFold(n_splits, shuffle=True, random_state=1000 * seed + partition)
            scores = k_fold_scores(model, X_s, y_s, n_splits, cv.split(X_s, y_s))
            record[n_splits, partition] = scores
    return record


start = time.time()
simulations = {}
for population in POPULATIONS:
    for model_name, model in MODELS.items():
        simulations[population, model_name] = parallel_repeats(simulate, (population, model), N_REPEATS,
                                                               first_seed=10_000)
print(f"{len(simulations)} сочетаний × {N_REPEATS} выборок, {time.time() - start:.0f} с")


def estimates(records, n_splits, partition=0):
    return np.array([r[n_splits, partition].mean() for r in records])


def summarize(records, n_splits):
    true = np.array([r["true"] for r in records])
    if n_splits == "3×2":
        estimate = (estimates(records, 3, 0) + estimates(records, 3, 1)) / 2
    else:
        estimate = estimates(records, n_splits)
    return {
        "смещение": 100 * np.mean(estimate - true),
        "std": 100 * estimate.std(),
        "RMSE": 100 * np.sqrt(np.mean((estimate - true) ** 2)),
        "corr": np.corrcoef(estimate, true)[0, 1],
    }


summary = pd.DataFrame({(population, model_name, n_splits): summarize(records, n_splits)
                        for (population, model_name), records in simulations.items()
                        for n_splits in K_VALUES + ["3×2"]}).T
summary.index.names = ["data", "model", "K"]
headline = summary.xs(3, level="K").join(summary.xs(10, level="K"), lsuffix=" K=3", rsuffix=" K=10")
headline = headline[[f"{m} K={k}" for m in ("смещение", "std", "RMSE", "corr") for k in (3, 10)]]
print(headline.round(2).to_string())

bias_se = {population: np.median([100 * np.std(estimates(records, 3) - [r["true"] for r in records])
                                  / np.sqrt(N_REPEATS) for (p, _), records in simulations.items() if p == population])
           for population in POPULATIONS}
print("\nстандартная ошибка смещения (медиана), п.п.:", {p: round(v, 2) for p, v in bias_se.items()})
print("\nсреднее по пяти моделям:")
print(summary.drop(columns="corr").unstack("K").groupby(level="data", sort=False).mean()
      .loc[:, [(m, k) for m in ("смещение", "std", "RMSE") for k in (3, 10)]].round(2).to_string())


rows = []
for (population, model_name), records in simulations.items():
    difference = 100 * (estimates(records, 3) - estimates(records, 10))
    predicted = lc_difference(population, model_name, 3)[0] - lc_difference(population, model_name, 10)[0]
    rows.append({"data": population, "model": model_name,
                 "CV3 - CV10, п.п.": f"{difference.mean():+.2f} ± {difference.std() / np.sqrt(len(difference)):.2f}",
                 "прогноз по кривой обучения": round(predicted, 2),
                 "доля выборок, где CV3 < CV10": round(np.mean(difference < 0), 2)})
print(pd.DataFrame(rows).to_string(index=False))


fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
numeric_k = summary.drop("3×2", level="K")
mean_over_models = numeric_k.groupby(level=["data", "K"]).mean()
for ax, metric in zip(axes, ["смещение", "std", "RMSE"]):
    for population, color in zip(POPULATIONS, [BLUE, ORANGE, AQUA]):
        values = mean_over_models.loc[population, metric]
        ax.plot(values.index.astype(int), values.values, marker="o", ms=5, color=color, label=population)
    ax.set_xscale("log")
    ax.set_xticks(K_VALUES, K_VALUES)
    ax.minorticks_off()
    ax.set_xlabel("число блоков K")
    ax.set_title(f"{metric}, п.п.")
axes[0].axhline(0, color=INK_2, lw=0.8)
axes[2].legend()
fig.suptitle("Качество оценки K-fold CV относительно accuracy модели, обученной на всей выборке "
             "(среднее по пяти моделям)", color=INK)
plt.tight_layout()
save_figure("2_cv_quality_vs_k")


rmse = summary["RMSE"].unstack("K")[[3, "3×2", 10]]
rmse.columns = ["3-fold", "3-fold × 2", "10-fold"]
print("RMSE, п.п.; обучений: 3, 6, 10")
print(rmse.round(2).to_string())


rows = []
for (population, model_name), records in simulations.items():
    for n_splits in (3, 10):
        a, b = estimates(records, n_splits, 0), estimates(records, n_splits, 1)
        total = (a.var() + b.var()) / 2
        within = np.mean((a - b) ** 2) / 2
        rows.append({"data": population, "model": model_name, "K": n_splits,
                     "std общее": 100 * np.sqrt(total), "std от выборки": 100 * np.sqrt(max(total - within, 0)),
                     "std от разбиения": 100 * np.sqrt(within), "доля разбиения": within / total})
decomposition = pd.DataFrame(rows).set_index(["data", "model", "K"]).unstack("K")
print(decomposition.round(2).to_string())


def interval_halfwidth(scores, corrected):
    k = len(scores)
    factor = 1 / k + 1 / (k - 1) if corrected else 1 / k
    return stats.t.ppf(0.975, k - 1) * scores.std(ddof=1) * np.sqrt(factor)


rows = []
for (population, model_name), records in simulations.items():
    true = np.array([r["true"] for r in records])
    for n_splits in (3, 10):
        for corrected in (False, True):
            centre = estimates(records, n_splits)
            half = np.array([interval_halfwidth(r[n_splits, 0], corrected) for r in records])
            rows.append({"data": population, "model": model_name, "K": n_splits,
                         "интервал": "Надо–Бенжио" if corrected else "наивный",
                         "покрытие": np.mean(np.abs(centre - true) <= half),
                         "покрытие E[acc]": np.mean(np.abs(centre - true.mean()) <= half),
                         "ширина, п.п.": 200 * half.mean()})
intervals = pd.DataFrame(rows)
coverage = intervals.groupby(["K", "интервал"])[["покрытие", "покрытие E[acc]", "ширина, п.п."]].mean()
print("Среднее по 15 сочетаниям (номинальный уровень 0,95):")
print(coverage.round(3).to_string())
print()
print(intervals.pivot_table(index=["data", "model"], columns=["K", "интервал"], values="покрытие")
      .round(2).to_string())

fig, ax = plt.subplots(figsize=(7.5, 3.8))
labels = list(simulations)
positions = np.arange(len(labels))
for offset, (n_splits, method, color, marker) in zip(
        (-0.27, -0.09, 0.09, 0.27),
        [(3, "наивный", ORANGE, "o"), (3, "Надо–Бенжио", ORANGE, "s"),
         (10, "наивный", BLUE, "o"), (10, "Надо–Бенжио", BLUE, "s")]):
    values = (intervals[(intervals["K"] == n_splits) & (intervals["интервал"] == method)]
              .set_index(["data", "model"]).loc[labels, "покрытие"])
    ax.scatter(positions + offset, values, color=color, marker=marker, s=24,
               facecolor=color if marker == "s" else "white", label=f"K={n_splits}, {method}")
ax.axhline(0.95, color=INK_2, ls="--", lw=1)
ax.set_xticks(positions, [f"{p}\n{m}" for p, m in labels], rotation=90, fontsize=7.5)
ax.set_ylabel("покрытие")
ax.set_title("Доля 95 %-интервалов, накрывших accuracy модели, обученной на всей выборке")
ax.legend(ncol=2, fontsize=8, loc="lower left")
plt.tight_layout()
save_figure("3_interval_coverage")


FIXED_MODELS = ["LogisticRegression", "kNN", "SVC (RBF)", "DecisionTree"]
N_PARTITIONS = 30


def partition_scores(data_name, model_name, n_splits, seed):
    X, y = DATASETS[data_name]
    cv = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    return k_fold_scores(MODELS[model_name], X, y, n_splits, cv.split(X, y)).mean()


start = time.time()
partition_runs = {}
for data_name in DATASETS:
    for model_name in FIXED_MODELS:
        for n_splits in (3, 10):
            partition_runs[data_name, model_name, n_splits] = np.array(
                parallel_repeats(partition_scores, (data_name, model_name, n_splits), N_PARTITIONS * (3 if n_splits == 3 else 1)))

rows = []
for data_name in DATASETS:
    for model_name in FIXED_MODELS:
        three, ten = partition_runs[data_name, model_name, 3], partition_runs[data_name, model_name, 10]
        three_x3 = three.reshape(-1, 3).mean(axis=1)
        rows.append({"data": data_name, "model": model_name,
                     "среднее 3-fold": three.mean(), "среднее 10-fold": ten.mean(),
                     "разность, п.п.": 100 * (three.mean() - ten.mean()),
                     "std 3-fold": 100 * three.std(), "std 3-fold×3": 100 * three_x3.std(),
                     "std 10-fold": 100 * ten.std()})
fixed = pd.DataFrame(rows).set_index(["data", "model"])
print(f"{N_PARTITIONS} случайных разбиений на каждое K, {time.time() - start:.0f} с")
print(fixed.round(3).to_string())


SEARCHES = {
    "SVC": (make_pipeline(StandardScaler(), SVC()),
            [{"svc__C": c, "svc__gamma": g} for c in (0.1, 1, 10, 100) for g in (0.001, 0.01, 0.1, 1)]),
    "DecisionTree": (DecisionTreeClassifier(random_state=RANDOM_STATE),
                     [{"max_depth": d} for d in (1, 2, 3, 4, 6, 8, 12, None)]),
}
SELECTION_POPULATIONS = ["synthetic", "digits"]
SELECTION_REPEATS = 100


def selection_repeat(population, search_name, seed):
    rng = np.random.RandomState(seed)
    X_s, y_s, X_t, y_t = draw_sample(population, rng)
    model, grid = SEARCHES[search_name]
    true = np.array([clone(model).set_params(**params).fit(X_s, y_s).score(X_t, y_t) for params in grid])
    record = {"true": true}
    for n_splits in (3, 10):
        splits = list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X_s, y_s))
        record[n_splits] = np.array([k_fold_scores(clone(model).set_params(**params), X_s, y_s, n_splits, splits).mean()
                                     for params in grid])
    return record


start = time.time()
selection = {(population, search_name): parallel_repeats(selection_repeat, (population, search_name),
                                                         SELECTION_REPEATS, first_seed=20_000)
             for population in SELECTION_POPULATIONS for search_name in SEARCHES}
print(f"{time.time() - start:.0f} с")

rows = []
for (population, search_name), records in selection.items():
    oracle = np.array([r["true"].max() for r in records])
    chosen = {k: np.array([r[k].argmax() for r in records]) for k in (3, 10)}
    for n_splits in (3, 10):
        selected_true = np.array([r["true"][i] for r, i in zip(records, chosen[n_splits])])
        best_score = np.array([r[n_splits].max() for r in records])
        rows.append({"data": population, "search": search_name, "K": n_splits,
                     "accuracy выбранной": selected_true.mean(),
                     "потеря от оракула, п.п.": 100 * (oracle - selected_true).mean(),
                     "best_score - accuracy, п.п.": 100 * (best_score - selected_true).mean(),
                     "совпадение выбора 3 и 10": np.mean(chosen[3] == chosen[10])})
selection_summary = pd.DataFrame(rows).set_index(["data", "search", "K"])
print(selection_summary.round(3).to_string())


fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
for ax, population in zip(axes, SELECTION_POPULATIONS):
    records = selection[population, "DecisionTree"]
    grid = SEARCHES["DecisionTree"][1]
    labels = [str(p["max_depth"]) for p in grid]
    width = 0.27
    oracle_counts = np.bincount([r["true"].argmax() for r in records], minlength=len(grid))
    for offset, (key, color, label) in zip((-width, 0, width), [
            ("oracle", INK_2, "лучшая по контролю"), (3, ORANGE, "выбор 3-fold"), (10, BLUE, "выбор 10-fold")]):
        counts = oracle_counts if key == "oracle" else np.bincount([r[key].argmax() for r in records],
                                                                   minlength=len(grid))
        ax.bar(np.arange(len(grid)) + offset, counts / len(records), width, color=color, label=label)
    ax.set_xticks(range(len(grid)), labels)
    ax.set_xlabel("max_depth")
    ax.set_title(f"{population}: выбранная глубина дерева")
axes[0].set_ylabel("доля выборок")
axes[1].legend()
plt.tight_layout()
save_figure("4_tree_depth_selection")


X_digits, y_digits = DATASETS["digits"]
TIMED = {
    "LogisticRegression": MODELS["LogisticRegression"],
    "SVC (RBF)": MODELS["SVC (RBF)"],
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
}
rows = []
for model_name, model in TIMED.items():
    times = {}
    for n_splits in (3, 10):
        cv = StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_STATE)
        result = cross_validate(model, X_digits, y_digits, cv=cv, n_jobs=1)
        times[n_splits] = result["fit_time"].sum() + result["score_time"].sum()
    rows.append({"model": model_name, "3-fold, с": times[3], "10-fold, с": times[10],
                 "отношение": times[10] / times[3]})
print(pd.DataFrame(rows).round(2).to_string(index=False))
print(f"\nотношение суммарных объёмов обучающих выборок: {10 * 0.9 / (3 * 2 / 3):.1f}")
