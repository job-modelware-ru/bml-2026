import numpy as np
from sklearn.mixture import GaussianMixture


def make_data(seed=42):
    rng = np.random.default_rng(seed)
    centers = [[-3.0, -0.5], [0.4, 2.0], [2.4, -1.5]]
    covariances = [
        [[1.7, 0.85], [0.85, 1.2]],
        [[1.0, -0.50], [-0.50, 1.35]],
        [[1.4, 0.70], [0.70, 1.1]],
    ]
    counts = [320, 320, 280]
    parts = [rng.multivariate_normal(mean, cov, n)
             for mean, cov, n in zip(centers, covariances, counts)]
    data = np.vstack(parts)
    return data[rng.permutation(len(data))]


def main():
    data = make_data()
    model = GaussianMixture(n_components=3, covariance_type="full",
                            n_init=5, max_iter=400, random_state=42)
    model.fit(data)
    print("GaussianMixture: мягкая кластеризация")
    print("Число обучающих объектов:", len(data))
    print("Центры:", np.round(model.means_, 3))
    print("Введите две координаты через пробел (Enter — завершение).")

    while True:
        raw = input("x1 x2: ").strip()
        if not raw:
            break
        try:
            coords = [float(v.replace(",", ".")) for v in raw.split()]
            if len(coords) != 2:
                raise ValueError("нужны две координаты")
            point = np.array(coords).reshape(1, -1)
            probabilities = model.predict_proba(point)[0]
            cluster = model.predict(point)[0]
            print("Вероятности:", np.round(probabilities, 4))
            print("Сумма:", round(float(probabilities.sum()), 4))
            print("Наиболее вероятная компонента:", cluster)
            print("Логарифм плотности:", round(float(model.score_samples(point)[0]), 4))
        except ValueError as exc:
            print("Ошибка ввода:", exc)


if __name__ == "__main__":
    main()
