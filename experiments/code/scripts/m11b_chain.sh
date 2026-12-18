#!/usr/bin/env bash
# M11 Б: ГП-цепочка (M11_prereg_B.md §5). Ждёт конца частей А + Г, затем по порядку: влияние препроцессинга →
# CV A1 (5 фолдов, затравки 0–2) → абляция «без токенов» (3 × 5) → итоговые A1 × 4, A2, Б-4 → статическая проверка TFLite.
# Запуск: cd ~/uzsign/osnovnaya_model && setsid nohup bash scripts/m11b_chain.sh >> runs/m11b_chain.log 2>&1 < /dev/null &
# Повторный запуск продолжает: готовые прогоны run_all пропускает, оборванные переименовывает (_oborvan_*).
export PATH=$HOME/.local/share/mise/installs/python/3.14.7/bin:$PATH  # урок 30: каталог 3.14.7, не ссылка 3.14 (её двигает omarchy update → mise up); голый python с 11.11 — системный без numpy/torch
python -c 'import numpy, torch' 2> /dev/null || { echo "!!! ОШИБКА: $(command -v python) без numpy/torch (урок 30, ERRORS_LESSONS.md) — стоп"; exit 1; }
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src:../uzsign_e1/src
say() { echo "[$(date '+%F %T')] $*"; }

# 1. Ожидание А + Г: только маркер runs/M11_AG.done и ГП без вычислительных процессов python
# (запасной выход «ГП свободна 30 мин» снят 02.11: после перезагрузки ПК ГП свободна, а А + Г не окончены)
while true; do
  busy=$(nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -c python)
  [ -f runs/M11_AG.done ] && [ "$busy" -eq 0 ] && break
  sleep 120
done
say "=== ГП свободна (маркер: $([ -f runs/M11_AG.done ] && echo да || echo нет)), старт M11 Б"

run() {  # $1 — шаблон конфига
  say "=== run_all M11B $1"
  python scripts/run_all.py --jobs 2 --jobs-small 2 --only M11B --match "$1" || say "!!! ОШИБКА run_all $1"
}
run asl_cv_a1_recept
run asl_cv_a1
run asl_cv_a1_bez_tokenov
run 'asl_final_*'

# 2. TFLite с динамической осью n_frames + проверка в tflite-runtime 2.9.1 (scripts/m11b_export.sh; ЦП)
bash scripts/m11b_export.sh || say "!!! ОШИБКА m11b_export.sh"
say "=== цепочка M11 Б завершена"
