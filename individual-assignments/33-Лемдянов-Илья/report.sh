#!/bin/sh
set -eu

cd "$(dirname "$0")"

for file in quality_table.tex validation_scores.tex quality.pdf decision_maps.pdf; do
    if [ ! -s "results/$file" ]; then
        printf 'Отсутствует или пуст файл results/%s. Сначала выполните ./run.sh\n' "$file" >&2
        exit 1
    fi
done

if [ -x .venv/bin/tectonic ]; then
    tectonic=.venv/bin/tectonic
elif command -v tectonic >/dev/null 2>&1; then
    tectonic=tectonic
else
    printf '%s\n' 'Для сборки установите Tectonic и добавьте его в PATH.' >&2
    exit 1
fi

build_dir=$(mktemp -d .build.XXXXXXXX)
trap 'rm -rf -- "$build_dir"' 0
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

if [ -z "${FONTCONFIG_FILE:-}" ] && [ ! -f /etc/fonts/fonts.conf ]; then
    printf '%s\n' '<fontconfig/>' > "$build_dir/fonts.conf"
    export FONTCONFIG_FILE="$PWD/$build_dir/fonts.conf"
fi

"$tectonic" --outdir "$build_dir" main.tex
mv -f "$build_dir/main.pdf" report.pdf
printf '%s\n' 'Отчёт собран в report.pdf'
