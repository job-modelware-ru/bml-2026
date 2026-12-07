"""One-step-ahead forecasting example for a time-series presentation.

Run: python src/forecast_demo.py
Dependencies: numpy, pandas, scikit-learn, matplotlib.
Results and two figures are written to the repository root.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def main():
    # Задаём тренд, две периодичности и независимый шум
    rng = np.random.default_rng(SEED)
    n = 280
    time_idx = np.arange(n)
    trend = 20 + 0.05 * time_idx
    season = (4 * np.sin(2 * np.pi * time_idx / 7)
              + 1.5 * np.sin(2 * np.pi * time_idx / 30))
    values = trend + season + rng.normal(0, 1.2, n)

    frame = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=n, freq="D"),
        "time_idx": time_idx,
        "y": values,
        "trend": trend,
        "season": season,
    })

    # Все признаки для дня t используют только известное к t-1
    for lag in (1, 2, 7):
        frame[f"lag_{lag}"] = frame["y"].shift(lag)
    frame["mean_7"] = frame["y"].shift(1).rolling(7).mean()
    frame = frame.dropna().reset_index(drop=True)
    features = ["time_idx", "lag_1", "lag_2", "lag_7", "mean_7"]

    # Последние 20% дат — итоговая тестовая выборка
    split = int(len(frame) * 0.8)
    train, test = frame.iloc[:split], frame.iloc[split:]
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(train[features], train["y"])
    forecast = model.predict(test[features])
    naive_forecast = test["lag_1"].to_numpy()

    print(f"Train: {len(train)} days; test: {len(test)} days")
    for name, estimate in (("Ridge", forecast), ("Naive", naive_forecast)):
        mae = mean_absolute_error(test["y"], estimate)
        rmse = np.sqrt(mean_squared_error(test["y"], estimate))
        print(f"{name}: MAE={mae:.3f}, RMSE={rmse:.3f}")

    # Временные разбиения: тестовые 55 дней здесь не используются
    cv_mae = []
    for fit_idx, val_idx in TimeSeriesSplit(n_splits=4).split(train):
        fold_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        fold_model.fit(train.iloc[fit_idx][features], train.iloc[fit_idx]["y"])
        estimate = fold_model.predict(train.iloc[val_idx][features])
        cv_mae.append(mean_absolute_error(train.iloc[val_idx]["y"], estimate))
    print(f"TimeSeriesSplit CV: mean MAE={np.mean(cv_mae):.3f}")

    # График компонент: эти кривые известны из генератора данных
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    axes[0].plot(frame["date"], frame["y"], label="Observed", linewidth=1)
    axes[0].plot(frame["date"], frame["trend"], label="Trend", linewidth=2)
    axes[0].set_ylabel("Series value")
    axes[0].legend()
    axes[1].plot(frame["date"], frame["season"], label="Seasonal component")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Seasonality")
    axes[1].legend()
    fig.suptitle("Synthetic additive series: trend + seasonality + noise")
    fig.tight_layout()
    fig.savefig(ROOT / "ts_components.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Ежедневный одношаговый прогноз: предыдущий факт уже доступен
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(test["date"], test["y"], label="Observed", linewidth=1.8)
    ax.plot(test["date"], forecast, label="Ridge (one-step)", linewidth=1.5)
    ax.plot(test["date"], naive_forecast,
            label="Naive (last value)", alpha=0.65)
    ax.set(title="Holdout: one-step-ahead forecasts",
           xlabel="Date", ylabel="Series value")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "ts_forecast.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved ts_components.png and ts_forecast.png")


if __name__ == "__main__":
    main()
