"""Эксперимент: влияние аугментации на классификацию цифр."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import shift
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

SIZES = [50, 100, 200, 500, 1000]
SEEDS = [42, 43, 44, 45, 46]
SHIFTS = [(0, 1), (0, -1), (1, 0), (-1, 0)]
RESULTS = Path(__file__).resolve().parents[1] / 'results'


def augment_data(X, y, strength=1.0):
    """Исходные изображения + четыре смещения без переноса через край."""
    variants = [X]
    for direction in SHIFTS:
        variants.append(np.stack([shift(img, tuple(strength*d for d in direction), order=1,
                                        mode='constant', cval=0) for img in X]))
    return np.concatenate(variants), np.tile(y, 5)


def evaluate(X, y, X_test, y_test):
    model = LogisticRegression(max_iter=2000, C=1.0, random_state=42)
    model.fit(X.reshape(-1, 64), y)
    pred = model.predict(X_test.reshape(-1, 64))
    return accuracy_score(y_test, pred), f1_score(y_test, pred, average='macro')


def run_experiment():
    digits = load_digits()
    X, y = digits.images / 16.0, digits.target
    rows = []
    for seed in SEEDS:
        X_pool, X_test, y_pool, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=seed)
        for n in SIZES:
            X_train, _, y_train, _ = train_test_split(
                X_pool, y_pool, train_size=n, stratify=y_pool, random_state=seed)
            X_aug, y_aug = augment_data(X_train, y_train)
            # Контроль: повторение без новых преобразований.
            # При фиксированном C повторение также меняет эффективную регуляризацию.
            variants = {'baseline': (X_train, y_train),
                        'repeat': (np.tile(X_train, (5, 1, 1)), np.tile(y_train, 5)),
                        'augmentation': (X_aug, y_aug),
                        'mild': augment_data(X_train, y_train, 0.5)}
            for method, (images, labels) in variants.items():
                acc, f1 = evaluate(images, labels, X_test, y_test)
                rows.append(dict(seed=seed, n_original=n, n_train=len(labels),
                                 method=method, accuracy=acc, macro_f1=f1))
    return rows


def summarize(rows):
    summary = []
    for n in SIZES:
        for method in ['baseline', 'repeat', 'augmentation', 'mild']:
            subset = [r for r in rows if r['n_original']==n and r['method']==method]
            a = np.array([r['accuracy'] for r in subset])
            f = np.array([r['macro_f1'] for r in subset])
            summary.append(dict(n_original=n, method=method, accuracy_mean=a.mean(),
                                accuracy_std=a.std(ddof=1), macro_f1_mean=f.mean(),
                                macro_f1_std=f.std(ddof=1)))
    return summary


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def plot_examples():
    digits = load_digits()
    X = digits.images / 16.0
    indices = [np.flatnonzero(digits.target == d)[0] for d in [1, 3, 7]]
    images, labels = X[indices], digits.target[indices]
    augmented, _ = augment_data(images, labels)
    fig, axes = plt.subplots(3, 5, figsize=(9, 5.5))
    for i in range(3):
        for j, name in enumerate(['Original', 'Right', 'Left', 'Down', 'Up']):
            axes[i,j].imshow(augmented[j*3+i], cmap='gray', vmin=0, vmax=1)
            axes[i,j].axis('off')
            if i==0: axes[i,j].set_title(name)
    fig.tight_layout(); fig.savefig(RESULTS/'augmentation_examples.png', dpi=180); plt.close(fig)


def plot_results(summary):
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, label in [('baseline','Original'), ('repeat','Repeated x5'), ('augmentation','Shift 1 px'), ('mild','Shift 0.5 px')]:
        s = [r for r in summary if r['method']==method]
        ax.errorbar(SIZES, [r['accuracy_mean']*100 for r in s],
                    yerr=[r['accuracy_std']*100 for r in s], marker='o', capsize=3, label=label)
    ax.set(xlabel='Original training samples', ylabel='Test accuracy (%)', xscale='log', title='Mean accuracy over 5 splits (± sample SD)')
    ax.set_xticks(SIZES, labels=SIZES); ax.legend(); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(RESULTS/'learning_curve.png', dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,4))
    s = [r for r in summary if r['n_original']==200]
    bars = ax.bar(['Original','Repeated x5','Shift 1 px','Shift 0.5 px'], [100*r['accuracy_mean'] for r in s], yerr=[100*r['accuracy_std'] for r in s], capsize=4)
    ax.bar_label(bars, fmt='%.1f%%', padding=5); ax.set_ylim(0,105)
    ax.set_ylabel('Test accuracy (%)'); ax.set_title('200 original samples, 5 splits')
    fig.tight_layout(); fig.savefig(RESULTS/'accuracy_comparison.png', dpi=180); plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    rows = run_experiment(); summary = summarize(rows)
    save_csv(RESULTS/'metrics.csv', rows); save_csv(RESULTS/'summary.csv', summary)
    plot_examples(); plot_results(summary)
    for r in summary:
        print(f"{r['n_original']:4d} {r['method']:12s} accuracy={r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f}; F1={r['macro_f1_mean']:.4f}")

if __name__ == '__main__':
    main()
