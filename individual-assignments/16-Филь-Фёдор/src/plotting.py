"""Два SVG-графика средствами стандартной библиотеки Python.

Это только отрисовка: модели, метрики и калибровочные кривые считает scikit-learn.
SVG позволяет обойтись без matplotlib и других дополнительных библиотек.
"""

from html import escape


COLORS = ("#2563eb", "#db6b26")
LEFT, TOP, WIDTH, HEIGHT = 90, 110, 800, 400


def text(x, y, value, size=18, anchor="start", color="#24324a"):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
        f'fill="{color}">{escape(str(value))}</text>'
    )


def line(x1, y1, x2, y2, color="#dce3ed", extra=""):
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
        f'stroke="{color}" {extra}/>'
    )


def canvas(title, names):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="640" '
        'viewBox="0 0 1000 640" style="max-width:100%;height:auto" role="img">',
        f'<title>{escape(title)}</title>',
        '<rect width="1000" height="640" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
        text(LEFT, 36, title, size=26),
    ]
    for i, name in enumerate(names):
        x = LEFT + i * 390
        parts += [line(x, 70, x + 24, 70, COLORS[i], 'stroke-width="4"'),
                  text(x + 34, 76, name)]
    return parts


def finish(parts, x_label, y_label):
    parts += [
        text(LEFT + WIDTH / 2, 588, x_label, anchor="middle"),
        f'<text transform="translate(26,{TOP + HEIGHT / 2}) rotate(-90)" '
        f'font-size="18" text-anchor="middle">{escape(y_label)}</text>',
        text(LEFT, 624, "Тестовая выборка: 719 изображений. P(чётная цифра).", size=15),
        '</g></svg>',
    ]
    return "\n".join(parts)


def calibration_svg(curves, counts):
    """curves: имя -> (fraction_of_positives, mean_predicted_probability)."""
    parts = canvas("Калибровочные кривые", curves)
    for i in range(6):
        value = i / 5
        x, y = LEFT + WIDTH * value, TOP + HEIGHT * (1 - value)
        parts += [line(x, TOP, x, TOP + HEIGHT),
                  line(LEFT, y, LEFT + WIDTH, y),
                  text(x, TOP + HEIGHT + 30, f"{value:.1f}", anchor="middle"),
                  text(LEFT - 14, y + 6, f"{value:.1f}", anchor="end")]
    parts += [line(LEFT, TOP + HEIGHT, LEFT + WIDTH, TOP, "#64748b",
                   'stroke-width="2" stroke-dasharray="7 6"'),
              text(LEFT + 18, TOP + 26, "Пунктир: идеальная калибровка", size=16)]
    for i, (name, (fraction, mean)) in enumerate(curves.items()):
        points = [(LEFT + WIDTH * float(x), TOP + HEIGHT * (1 - float(y)))
                  for x, y in zip(mean, fraction)]
        coordinates = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        parts.append(f'<polyline points="{coordinates}" fill="none" '
                     f'stroke="{COLORS[i]}" stroke-width="3"/>')
        nonempty = [count for count in counts[name] if count]
        for (x, y), count, p, f in zip(points, nonempty, mean, fraction):
            hint = (f'{name}: n={count}, p={p:.3f}, доля чётных={f:.3f}')
            parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" '
                         f'fill="{COLORS[i]}" stroke="white" stroke-width="1">'
                         f'<title>{escape(hint)}</title></circle>')
    return finish(parts, "Средняя предсказанная вероятность",
                  "Фактическая доля чётных цифр")


def histogram_svg(counts):
    parts = canvas("Число прогнозов в каждом интервале", counts)
    maximum = max(count for values in counts.values() for count in values)
    scale_max = ((maximum // 50) + 1) * 50
    for i in range(6):
        value = scale_max * i / 5
        y = TOP + HEIGHT * (1 - value / scale_max)
        parts += [line(LEFT, y, LEFT + WIDTH, y),
                  text(LEFT - 14, y + 6, f"{value:.0f}", anchor="end")]
    n_bins = len(next(iter(counts.values())))
    step = WIDTH / n_bins
    bar_width = step * 0.34
    for j in range(n_bins):
        middle = LEFT + (j + 0.5) * step
        parts.append(text(middle, TOP + HEIGHT + 32,
                          f"{j / n_bins:.1f}–{(j + 1) / n_bins:.1f}",
                          size=13, anchor="middle"))
        for i, values in enumerate(counts.values()):
            count = values[j]
            height = HEIGHT * count / scale_max
            x = middle + (i - 1) * bar_width
            y = TOP + HEIGHT - height
            parts += [f'<rect x="{x:.2f}" y="{y:.2f}" '
                      f'width="{bar_width - 2:.2f}" height="{height:.2f}" '
                      f'fill="{COLORS[i]}"/>',
                      text(x + (bar_width - 2) / 2, y - 7, count,
                           size=13, anchor="middle")]
    return finish(parts, "Интервал предсказанной вероятности",
                  "Число изображений")
