from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


WINDOWS = (1, 3, 5, 9, 15, 25, 41)
N_POINTS = 400
N_RUNS = 100
JUMP_AT = 220
SIGMA = 0.75
SEED = 42


def moving_average(values, window):
    weights = np.full(window, 1 / window)
    return np.convolve(values, weights, mode="valid")


def rmse(errors):
    return np.sqrt(np.mean(errors**2))


def save_plot(t, signal, observed, examples, errors, plot_path):
    fig, (whole, detail, metrics) = plt.subplots(
        3, 1, figsize=(9, 9), layout="constrained"
    )
    colors = {3: "#267f99", 9: "#c96319", 41: "#824a9e"}

    for ax in (whole, detail):
        ax.plot(t, observed, color="0.76", lw=1, label="Ряд с шумом")
        ax.plot(t, signal, color="0.15", lw=1.6, label="Чистый сигнал")
        for window, color in colors.items():
            example = examples[window]
            ax.plot(
                t[-len(example):], example,
                color=color, lw=1.5, label=f"Окно {window}"
            )
        ax.set(xlabel="Отсчёт", ylabel="Значение")
        ax.grid(alpha=0.2)

    whole.set(title="Сглаживание ряда", xlim=(0, t[-1]))
    whole.legend(loc="upper left", ncol=2)
    detail.axvline(JUMP_AT, ls=":", color="0.35", lw=1)
    left, right = JUMP_AT - 25, JUMP_AT + 55
    local_values = observed[left:right + 1]
    detail.set(title="Участок вокруг скачка", xlim=(left, right),
               ylim=(local_values.min() - 0.3, local_values.max() + 0.3))

    total, noise, distortion = np.array(errors).T
    metrics.plot(WINDOWS, total, "o-", color="0.15", label="Общая RMSE")
    metrics.plot(WINDOWS, noise, "s--", color="#267f99", label="Остаточный шум")
    metrics.plot(
        WINDOWS, distortion, "^--", color="#c96319", label="Искажение сигнала"
    )
    metrics.set(
        title="Ошибки при разных размерах окна",
        xlabel="Размер окна", ylabel="RMSE", xticks=WINDOWS, ylim=(0, None)
    )
    metrics.grid(axis="y", alpha=0.2)
    metrics.legend(loc="upper center")

    plot_path.parent.mkdir(exist_ok=True)
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def main():
    t = np.arange(N_POINTS)
    signal = 0.006 * t + np.sin(2 * np.pi * t / 120) + 2.5 * (t >= JUMP_AT)
    rng = np.random.default_rng(SEED)
    observed = signal + rng.normal(0, SIGMA, size=(N_RUNS, N_POINTS))

    # У всех окон метрики считаются с одной и той же точки.
    start = max(WINDOWS) - 1
    target = signal[start:]
    errors = []
    examples = {}
    print("Окно | Общая RMSE | Шум | Искажение | Шагов до половины скачка")
    for window in WINDOWS:
        offset = start - (window - 1)
        clean_average = moving_average(signal, window)[offset:]
        averages = np.array([moving_average(row, window) for row in observed])
        examples[window] = averages[0]
        averages = averages[:, offset:]

        total = rmse(averages - target)
        noise = rmse(averages - clean_average)
        distortion = rmse(clean_average - target)
        errors.append((total, noise, distortion))
        delay = (window - 1) // 2
        print(f"{window:4} | {total:10.3f} | {noise:.3f} | {distortion:9.3f} | {delay:4}")

    best = WINDOWS[np.argmin([row[0] for row in errors])]
    print(f"Минимальная RMSE среди проверенных окон: {best}")

    plot_path = Path(__file__).resolve().parents[1] / "media" / "moving_average.png"
    save_plot(t, signal, observed[0], examples, errors, plot_path)


if __name__ == "__main__":
    main()
