import numpy as np

# Первые шесть точек обучающие, седьмая — тестовая
series = np.array([8, 4, 0, -2, -2, -1, 1], dtype=float)
X = np.array([[series[t - 1], series[t - 2]] for t in range(2, 6)])
y_train = series[2:6]

# Решаем нормальное уравнение для модели без свободного члена
xtx = X.T @ X
xty = X.T @ y_train
w = np.linalg.solve(xtx, xty)

# Прогноз по двум последним обучающим наблюдениям
pred = np.array([series[5], series[4]]) @ w
mae = abs(series[6] - pred)

# Проверяем собственные корни авторегрессионного полинома 1 - w1 z - w2 z^2
roots = np.roots([-w[1], -w[0], 1.0])

print('X^T X =\n', xtx)
print('X^T y =', xty)
print('w =', w)
print(f'test prediction = {pred:.3f}; actual = {series[6]:.3f}; MAE = {mae:.3f}')
print('roots =', roots, 'absolute values =', np.abs(roots))
assert np.allclose(w, [1.0, -0.5])
assert np.isclose(mae, 1.0)
assert np.all(np.abs(roots) > 1.0)
