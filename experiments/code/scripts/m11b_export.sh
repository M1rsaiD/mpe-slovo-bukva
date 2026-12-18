#!/usr/bin/env bash
# M11 Б: итоговые модели → TFLite (вход [n,543,3], выход [250]) и ворота §4 в tflite-runtime 2.9.1 (M11_prereg_B.md,
# «Проверка TFLite»). Только ЦП. Вызывается из m11b_chain.sh или вручную: cd osnovnaya_model && bash scripts/m11b_export.sh
# Готовые (есть check.json) пропускает. Выход: runs/M11B/tflite/<имя>/{model.tflite,check.json}, лог — рядом.
export PATH=$HOME/.local/share/mise/installs/python/3.14.7/bin:$PATH  # урок 30: каталог 3.14.7, не ссылка 3.14 (её двигает omarchy update → mise up); голый python с 11.11 — системный без numpy/torch
python -c 'import numpy, torch' 2> /dev/null || { echo "!!! ОШИБКА: $(command -v python) без numpy/torch (урок 30, ERRORS_LESSONS.md) — стоп"; exit 1; }
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src:../uzsign_e1/src CUDA_VISIBLE_DEVICES=
say() { echo "[$(date '+%F %T')] $*"; }
F=runs/M11B
LIM="systemd-run --user --scope --quiet -p MemoryMax=20G -p MemorySwapMax=1G"
one() {  # $1 — имя, далее --ckpt ...
  local n=$1 d=$F/tflite/$1; shift
  [ -f $d/check.json ] && { say "TFLite $n — готово"; return; }
  mkdir -p $d
  until [ "$(free -g | awk '/^Mem:/{print $7}')" -ge 25 ]; do sleep 60; done   # доступно ≥ 25 ГБ — иначе ждать
  say "=== TFLite $n"
  # отдельная область с лимитом памяти: при превышении падает только экспорт, не обучение и не сессия
  { $LIM python scripts/m11b_export.py torch "$@" --out $d --split splits/asl_signs_cv5.json --fold fold1 --part test --n-check 1000 \
    && $LIM mise exec python@3.10 -- python scripts/m11b_export.py tf --out $d \
    && $LIM mise exec python@3.9 -- python scripts/m11b_export.py check --out $d; } > $d/export.log 2>&1 \
    || say "!!! ОШИБКА/ворота TFLite $n (см. $d/export.log)"
}
one b1_a1 --ckpt $F/asl_final_a1/all/seed0/best.pt
one b2_a1x4 $(for s in 0 1 2 3; do echo --ckpt $F/asl_final_a1/all/seed$s/best.pt; done)
one b3_a2 --ckpt $F/asl_final_a2/all/seed0/best.pt
one b4_sb_ft --ckpt $F/asl_final_b4_sb_ft/all/seed0/best.pt
