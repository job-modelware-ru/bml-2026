import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from .datasets import load_datasets
from .experiment import FoldScore, Summary, evaluate, make_folds, summarize
from .outputs import (
    plot_decision_maps,
    plot_quality,
    write_csv,
    write_latex,
    write_validation_scores,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m adaboost_study",
        description="Сравнение размеров ансамбля AdaBoost",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="каталог результатов (по умолчанию results)",
    )
    output_dir = parser.parse_args().output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets = load_datasets()
    spambase, moons = datasets
    spambase_folds = make_folds(spambase)
    moon_folds = make_folds(moons)

    print(f"{spambase.name}: обучение и кросс-валидация", flush=True)
    scores = evaluate(spambase, spambase_folds)
    print(f"{moons.name}: обучение и кросс-валидация", flush=True)
    scores.extend(evaluate(moons, moon_folds))
    summaries = summarize(scores)

    with TemporaryDirectory(prefix=".run-", dir=output_dir) as temporary_dir:
        staging = Path(temporary_dir)
        write_csv(staging / "fold_scores.csv", FoldScore, scores)
        write_csv(staging / "summary.csv", Summary, summaries)
        write_latex(staging / "quality_table.tex", datasets, summaries)
        write_validation_scores(staging / "validation_scores.tex", scores, summaries)
        plot_quality(staging / "quality", datasets, summaries)
        plot_decision_maps(staging / "decision_maps", moons, moon_folds[0])
        for artifact in staging.iterdir():
            artifact.replace(output_dir / artifact.name)

    print(f"Результаты сохранены в {output_dir}")


if __name__ == "__main__":
    main()
