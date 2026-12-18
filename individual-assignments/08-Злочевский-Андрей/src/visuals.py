"""Графики исследования, построенные из фактических численных результатов."""
from io import BytesIO
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from solution import METHODS, METRICS

BG, TEXT, MUTED, GRID = "#F8FAFC", "#142238", "#526478", "#DDE5EE"
RED, BLUE, GREEN = "#D45C47", "#3974B7", "#188D81"
COLORS = (RED, BLUE, GREEN)


def font(size, bold=False):
    names = (["C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "DejaVuSans-Bold.ttf"]
             if bold else
             ["C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/System/Library/Fonts/Supplemental/Arial.ttf", "DejaVuSans.ttf"])
    for path in names:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    raise RuntimeError("Установите Arial или DejaVu Sans для отображения графиков.")


def canvas(title, subtitle):
    im = Image.new("RGB", (1320, 670), BG)
    d = ImageDraw.Draw(im)
    d.text((50, 30), title, font=font(36, True), fill=TEXT)
    d.text((50, 79), subtitle, font=font(23), fill=MUTED)
    return im, d


def label(d, xy, text, size=22, fill=TEXT, anchor="lm", bold=False):
    d.text(xy, str(text), font=font(size, bold), fill=fill, anchor=anchor)


def legend(d, items, y=620):
    x = 70
    for color, name in items:
        d.rounded_rectangle((x, y-10, x+23, y+10), 4, fill=color)
        label(d, (x+32, y), name, 22)
        x += 55 + int(d.textlength(name, font=font(22)))


def png(im):
    b = BytesIO()
    im.save(b, format="PNG")
    return b.getvalue()


def metrics_chart(result):
    im, d = canvas("Качество классификации на Wine",
                   f"Одинаковое разбиение: seed={result['seed']}, тест — {result['test_size']} объектов")
    left, top, right, bottom = 105, 154, 1270, 545
    for tick in range(0, 101, 20):
        y = bottom - tick/100*(bottom-top)
        d.line((left,y,right,y), fill=GRID, width=2)
        label(d, (left-14,y), f"{tick}%", 19, MUTED, "rm")
    width = (right-left)/4
    for j, metric in enumerate(METRICS):
        center = left+width*(j+0.5)
        for i, method in enumerate(METHODS):
            v = result["main_metrics"][method][metric]
            x = center + (i-1)*65
            y = bottom-v*(bottom-top)
            d.rounded_rectangle((x-28, y, x+28, bottom), 4, fill=COLORS[i])
            label(d, (x,y-14), f"{100*v:.1f}", 19, COLORS[i], "ms", True)
        label(d, (center,bottom+24), metric, 23, TEXT, "mt", True)
    legend(d, [(RED,"До split"),(BLUE,"После split"),(GREEN,"Pipeline / эквивалент")])
    return png(im)


def repeat_chart(result):
    im, d = canvas("Утечка не гарантирует рост Accuracy",
                   "30 парных разбиений; разница = Accuracy до split − после split")
    counts = [result["gap_pp"][k] for k in ("negative", "zero", "positive")]
    colors = [RED, "#8495A8", GREEN]
    labels = ["Снижение", "Без изменений", "Рост"]
    coordinates = [330, 660, 990]
    left, right, top, bottom = 120, 1240, 150, 510
    for tick in range(0,31,5):
        y = bottom-tick/30*(bottom-top)
        d.line((left,y,right,y), fill=GRID, width=2)
        label(d,(left-15,y),tick,19,MUTED,"rm")
    for x, v, color, name in zip(coordinates, counts, colors, labels):
        y = bottom-v/30*(bottom-top)
        d.rounded_rectangle((x-75,y,x+75,bottom),7,fill=color)
        label(d,(x,y-10),v,30,color,"ms",True)
        label(d,(x,bottom+20),name,25,TEXT,"mt",True)
    gap = result["gap_pp"]
    label(d,(660,620),f"Средняя разница: {gap['mean']:+.2f} п.п.    |    Диапазон: {gap['min']:+.2f} … {gap['max']:+.2f} п.п.",
          23,MUTED,"mm")
    return png(im)


def stress_chart(result):
    im, d = canvas("Один тестовый выброс меняет обучение",
                   f"Признак {result['stress_feature']}; train и остальные 44 тестовых объекта неизменны")
    rows = result["stress"]
    left, right, top, bottom = 110, 1250, 160, 530
    max_scale = max(max(r["scale_leaky"], r["scale_clean"]) for r in rows)
    ymax = max(8, int(max_scale)+1)
    for tick in range(0,ymax+1,2):
        y=bottom-tick/ymax*(bottom-top)
        d.line((left,y,right,y), fill=GRID,width=2)
        label(d,(left-14,y),tick,20,MUTED,"rm")
    label(d,(left,top-16),"σ скейлера",20,MUTED,"ls")
    xs = [left+(right-left)*i/(len(rows)-1) for i in range(len(rows))]
    for key,color in (("scale_leaky",RED),("scale_clean",BLUE)):
        points=[(x,bottom-r[key]/ymax*(bottom-top)) for x,r in zip(xs,rows)]
        d.line(points,fill=color,width=5)
        for x,y in points:
            d.ellipse((x-7,y-7,x+7,y+7),fill=color)
        x,y=points[-1]
        label(d,(x-10,y-13),f"{rows[-1][key]:.2f}",25,color,"rs",True)
    for x,row in zip(xs,rows):
        label(d,(x,bottom+17),f"+{row['level']}σ",22,TEXT,"mt")
    label(d,(660,578),"Уровни эксперимента (неравномерные шаги)",19,MUTED,"mm")
    legend(d,[(RED,"Fit на всех объектах"),(BLUE,"Fit только на train")],y=608)
    return png(im)


def geometry_chart(result):
    im, d = canvas("Предсказание может измениться из-за чужого test",
                   "Контролируемый пример 1-NN: расстояния от неизменной точки к двум классам")
    rows=result["toy_geometry"]
    left, right = 95, 1260
    max_dist=3.0
    for i, (row, group) in enumerate(zip(rows, ["До выброса: корректно", "До выброса: с утечкой",
                                                "После выброса: корректно", "После выброса: с утечкой"])):
        y=143+i*113
        label(d,(left,y+5),group,23,TEXT,"lm",True)
        label(d,(right,y+5),f"Класс {row['predicted_class']}",25,
              RED if i==3 else BLUE,"rm",True)
        for j,(dist,color) in enumerate(zip(row["distances"],(BLUE,RED))):
            yy=y+27+j*28
            label(d,(left,yy+11),str(j),19,color,"lm",True)
            end=left+35+dist/max_dist*815
            d.rounded_rectangle((left+35,yy,end,yy+22),5,fill=color)
            label(d,(end+12,yy+11),f"{dist:.2f}",20,color)
    label(d,(660,620),"Длина полосы = расстояние; ближайший класс определяется минимумом.",23,MUTED,"mm")
    return png(im)


def render_figures(result, output_dir=None):
    figures = {
        "metrics": metrics_chart(result),
        "repeated_splits": repeat_chart(result),
        "outlier": stress_chart(result),
        "geometry": geometry_chart(result),
    }
    if output_dir is not None:
        directory=Path(output_dir)
        directory.mkdir(parents=True,exist_ok=True)
        for name,value in figures.items():
            (directory/f"{name}.png").write_bytes(value)
    return figures
