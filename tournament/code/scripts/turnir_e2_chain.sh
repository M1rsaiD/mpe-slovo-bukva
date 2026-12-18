#!/usr/bin/env bash
# Турнир, Э2 — рычаги Sohn (поправка 4 к reports/TURNIR_prereg.md, П22: 22.1, 22.3–22.5, 22.8, 22.10 п. 3). Место Э2 (22.1) — (ii′)
# при «да» автора (E2_MODE=ii), без «да» — (а) (E2_MODE=a); режим — только явно. Скрипт цепочки турнира не меняется (урок 17).
# (ii′): ждёт runs/UzSohn_M13.done → turnir-e1 снят (иначе «!!!», выход) → правило остановки той же командой, что строка 51
#   turnir_e1_chain.sh (вывод — в runs/TURNIR/stoprule.log; сюда — только «ЗАКРЫТА» / «продолжается»); «ЗАКРЫТА» или «!!!» — выход
#   без Э2 → runs/TURNIR_E2_OK не дольше 12 ч после UzSohn_M13.done, иначе «!!!», выход (Э2 — после группы 2: к2 стартует юнит снова
#   после runs/TURNIR_E1_g2.done). При любом выходе turnir-e1 пересоздаётся и продолжает с места: turnir_up — в trap EXIT и в
#   ExecStopPost= юнита (SIGKILL цепочки); охрана is-active — от двойного подъёма; J = 1 + 1 — явно.
# (а): по runs/TURNIR_E1_g1.done ставит придержку runs/TURNIR_HOLD_E2 («PID boot_id юнит»; соблюдает turnir_train.run_job) →
#   UzSohn_M13.done → runs/TURNIR/stoprule.md новее него (считает turnir-e1, строка 51) не дольше 2 ч, иначе «!!!»; «ЗАКРЫТА» — выход
#   → TURNIR_E2_OK не дольше 12 ч, иначе (б): придержка снимается, хеш ждётся дальше, затем придержка снова. Снимает её
#   (переименованием в …snyat_<дата>) trap EXIT.
# Дальше общее: 10 мин свободной ГП (П11) → код (scripts/uzsohn_code.txt, цепочка, предрег.) закоммичен и = хешу маркера (1-я строка
# runs/TURNIR_E2_OK), текст цепочки = HEAD → CUDA → селфтест (ЦП) → проба памяти (22.10 п. 3) → контроль Sohn → 8 шагов 22.3 жадно
# (затравка 48, --val-only, 10 ячеек Slovo и Bukva по $J; упавший прогон — ещё раз по одному, снова — «!!!», стоп; решение —
# uzsohn_sel.py e2 → runs/UZSOHN/decide_e2_<шаг>.json) → runs/UzSohn_E2.done (принятые рычаги) → принято хоть что-то — UzSohn в Э1
# (22.8: теги uzsohn_e1_*, затравки 42–46, ячейки M13) → runs/UzSohn_E2_E1.done. Готовое пропускается. Вывод прогонов Э1 UzSohn
# (тест) — только в их журналы; журналы турнира и M13 цепочка не читает. Интерпретатор — PATH на каталог mise 3.14.7 (урок 30).
# Править этот файл — только при остановленном юните: тело — функция main, после ожидания текст сверяется с HEAD.
# (ii′), к2: (1) юнит Э2 (он ждёт); (2) затем снять turnir-e1 — только пока группа 1 готова, M13 нет и прогонов турнира нет;
# затем systemctl --user is-active turnir-e1 (ждём inactive) и строка в OBMEN:
#   cd ~/uzsign/osnovnaya_model && systemd-run --user --unit=turnir-e2 --collect -p WorkingDirectory=$PWD -p MemoryMax=40G \
#     -p MemorySwapMax=0 -p OOMPolicy=continue -p ExecStopPost='-/usr/bin/bash scripts/turnir_e2_chain.sh turnir_up' \
#     -E PATH="$PATH" -E HOME="$HOME" -E E2_MODE=ii bash -c "bash scripts/turnir_e2_chain.sh >> runs/turnir_e2_chain.log 2>&1"
#   cd ~/uzsign/osnovnaya_model && systemctl --user is-active --quiet turnir-e2 && [ -f runs/TURNIR_E1_g1.done ] && \
#     [ ! -f runs/UzSohn_M13.done ] && ! pgrep -f 'scripts/[t]urnir_train.py' > /dev/null && systemctl --user stop turnir-e1
# (а) — до runs/TURNIR_E1_g1.done, turnir-e1 не снимается:
#   cd ~/uzsign/osnovnaya_model && systemd-run --user --unit=turnir-e2 --collect -p WorkingDirectory=$PWD -p MemoryMax=40G \
#     -p MemorySwapMax=0 -p OOMPolicy=continue -E PATH="$PATH" -E HOME="$HOME" -E E2_MODE=a \
#     bash -c "bash scripts/turnir_e2_chain.sh >> runs/turnir_e2_chain.log 2>&1"
# OOMPolicy=continue: по умолчанию (stop) OOM-киллер в cgroup юнита (MemoryMax) останавливает весь юнит — проба памяти не дошла бы
# до «по 1 процессу» (22.10 п. 3), при (ii′) turnir-e1 ушёл бы в группу 3. systemd-oomd (app.slice) убивает юнит целиком и так:
# проба без итога ($PR без J) при повторе юнита — по 1 процессу.
# После перезагрузки (trap и ExecStopPost= не срабатывают; придержка (а) устаревает по boot_id) — проверка к2, затем юнит Э2 той же
# командой (готовое пропускается; при (ii′) turnir-e1 не поднимать) или подъём turnir-e1:
#   cd ~/uzsign/osnovnaya_model && bash scripts/turnir_e2_chain.sh turnir_up
# Сухая проба (22.1): имя и команда подъёма — TURNIR_E1_UNIT и TURNIR_E1_CMD (по умолчанию turnir-e1 и цепочка турнира ниже).
main() {   # всё тело — функция: bash разбирает файл целиком до запуска
set -u
cd "$(dirname "$0")/.."
export PATH=$HOME/.local/share/mise/installs/python/3.14.7/bin:$PATH   # урок 30: каталог 3.14.7, не ссылка 3.14
E1U=${TURNIR_E1_UNIT:-turnir-e1}
E1C=${TURNIR_E1_CMD:-bash scripts/turnir_e1_chain.sh >> runs/turnir_e1_chain.log 2>&1}
say() { echo "[$(date '+%F %T')] $*"; }
turnir_up() {   # 22.1 (ii′): пересоздание — временный юнит после stop выгружен (start его не найдёт); is-active — от двойного подъёма
  systemctl --user is-active --quiet "$E1U" || { systemd-run --user --unit="$E1U" --collect -p WorkingDirectory=$PWD -p MemoryMax=40G \
    -p MemorySwapMax=0 -E PATH="$PATH" -E HOME="$HOME" -E TURNIR_JOBS=1 -E TURNIR_JOBS_SMALL=1 bash -c "$E1C" \
    && say "юнит $E1U пересоздан (J = 1 + 1)" || say "!!! юнит $E1U не пересоздан — вручную: bash scripts/turnir_e2_chain.sh turnir_up"; }
}
[ "${1:-}" = turnir_up ] && { turnir_up 2>&1 | tee -a runs/turnir_e2_chain.log; exit 0; }   # ExecStopPost= юнита Э2 и вручную: только
                                                                                         # подъём, без main; строка — и в журнал Э2
H0=$(git hash-object scripts/turnir_e2_chain.sh)
export PYTHONPATH=src:../uzsign_e1/src   # как turnir_e1_chain.sh: правило остановки — той же командой и в том же окружении
keep() { [ -f "$1" ] && mv "$1" "$1.$(date +%Y%m%dT%H%M%S)"; return 0; }
gpu_busy() { nvidia-smi --query-compute-apps=process_name --format=csv,noheader 2>/dev/null | grep -q python; }
past() { [ "$(date +%s)" -ge $(($(stat -c %Y runs/UzSohn_M13.done) + $1)) ]; }   # прошло $1 с после UzSohn_M13.done
e1_on() { systemctl --user is-active --quiet "$E1U" || pgrep -f '(bash|python) scripts/[t]urnir_(e1_chain.sh|train.py)' > /dev/null; }
e1_off() { e1_on && { say "!!! юнит $E1U активен или идёт цепочка/прогон турнира (не снят) — Э2 не начинается: ГП и правило остановки — у турнира; выход"; exit 1; }; return 0; }
HOLD=runs/TURNIR_HOLD_E2
hold_on() { keep $HOLD; echo "$$ $(cat /proc/sys/kernel/random/boot_id) turnir-e2" > $HOLD && say "придержка поставлена ($HOLD)"; }
hold_off() { [ -f $HOLD ] && mv $HOLD $HOLD.snyat_$(date +%Y%m%dT%H%M%S) && say "придержка снята ($HOLD → …snyat_<дата>)"; return 0; }
case ${E2_MODE:-} in
  ii) MODE=ii; trap turnir_up EXIT ;;
  a) MODE=a; trap hold_off EXIT ;;
  *) say "!!! E2_MODE=${E2_MODE:-}: нужно ii ((ii′), «да» автора) или a ((а), без «да»; 22.1) — стоп"; exit 1 ;;
esac
trap "exit 143" TERM INT
SEED=48; SEEDS="42 43 44 45 46"; FOLDS5="fold1 fold2 fold3 fold4 fold5"   # отбор — 48 (22.5), UzSohn в Э1 — затравки M13 (22.8)
CELLS="slovo/fold1 slovo/fold2 slovo/fold3 slovo/fold4 slovo/fold5 bukva/fold1 bukva/fold2 bukva/fold3 bukva/fold4 bukva/fold5"
PR=runs/UZSOHN/e2_probe
CG=${E2_CGROUP:-/sys/fs/cgroup$(sed -n 's/^0:://p' /proc/self/cgroup)}   # cgroup юнита (MemoryMax=40G); E2_CGROUP — для теста
mkdir -p runs/UzSohn/logs runs/UZSOHN
say "=== Э2 турнира, режим ($([ $MODE = ii ] && echo "ii′" || echo а)): старт; блоб цепочки $H0 (Б10: = блобу в сверяемом коммите)"
python -c 'import numpy, torch, pytest' 2> /dev/null || { say "!!! $(command -v python) без numpy/torch/pytest (урок 30) — стоп"; exit 1; }
[ -f runs/UzSohn_E2.done ] && { [ ! -s runs/UzSohn_E2.done ] || [ -f runs/UzSohn_E2_E1.done ]; } \
  && { say "Э2 уже завершён (runs/UzSohn_E2.done; принято: [$(cat runs/UzSohn_E2.done)]) — выход"; exit 0; }

if [ $MODE = ii ]; then
  say "жду runs/UzSohn_M13.done"
  until [ -f runs/UzSohn_M13.done ]; do sleep 120; done
  e1_off
  CUDA_VISIBLE_DEVICES= nice python scripts/turnir_eval.py stoprule >> runs/TURNIR/stoprule.log 2>&1 \
    || { say "!!! правило остановки не посчитано (runs/TURNIR/stoprule.log) — Э2 не начинается; выход"; exit 1; }
else
  grep -q TURNIR_HOLD_E2 scripts/turnir_train.py || { say "!!! (а): придержки в turnir_train.run_job нет (22.10 п. 4) — стоп"; exit 1; }
  say "жду runs/TURNIR_E1_g1.done (затем придержка), runs/UzSohn_M13.done и runs/TURNIR/stoprule.md"
  until [ -f runs/TURNIR_E1_g1.done ]; do sleep 60; done
  hold_on
  until [ -f runs/UzSohn_M13.done ]; do sleep 120; done
  until [ runs/TURNIR/stoprule.md -nt runs/UzSohn_M13.done ]; do   # его считает turnir-e1 (строка 51) сразу после M13
    past 7200 && { say "!!! нет runs/TURNIR/stoprule.md через 2 ч после UzSohn_M13.done — Э2 не начинается; выход"; exit 1; }
    sleep 60
  done
fi
grep -q ЗАКРЫТА runs/TURNIR/stoprule.md && { say "правило остановки: ветка UzSohn ЗАКРЫТА — Э2 не начинается, UzSohn ≡ Sohn; выход"; exit 0; }
# Б10 (к1 0149, к3 0048): хеш Э2 сверен к1 и к3 до конца M13 (runs/TURNIR_E2_PREOK, 1-я строка — полный хеш; пишет к2) → перемотку
# master и runs/TURNIR_E2_OK делает цепочка — на ночном пути нет человека. Не master, правки в дереве, не fast-forward — обычный путь.
# Цепочка в коммите ≠ запущенной ($H0) — тоже обычный путь: после перемотки стоп «изменена после старта» увёл бы Э2 за группу 2 (к3 0049)
PH=$(head -1 runs/TURNIR_E2_PREOK 2> /dev/null | grep -oE '^[0-9a-f]{40}')
if [ -n "$PH" ] && [ ! -f runs/TURNIR_E2_OK ]; then
  if [ "$(git symbolic-ref -q --short HEAD)" = master ] && [ -z "$(git status --porcelain --untracked-files=no)" ] \
     && [ "$(git rev-parse -q --verify "$PH:scripts/turnir_e2_chain.sh")" = "$H0" ] \
     && git merge-base --is-ancestor HEAD "$PH" && git merge --ff-only -q "$PH" && [ "$(git rev-parse HEAD)" = "$PH" ]; then
    echo "$PH" > runs/TURNIR_E2_OK && say "master перемотан на сверенный заранее $PH (runs/TURNIR_E2_PREOK, Б10); runs/TURNIR_E2_OK записан цепочкой"
  else
    say "!!! перемотка на $PH (runs/TURNIR_E2_PREOK) не прошла: не master, правки в дереве, цепочка в коммите ≠ запущенной ($H0) или не fast-forward — обычный путь"
  fi
elif [ -f runs/TURNIR_E2_PREOK ] && [ ! -f runs/TURNIR_E2_OK ]; then   # Б10-д (к1 0150): иначе молча ждали бы 12 ч
  say "!!! runs/TURNIR_E2_PREOK: в 1-й строке нет полного хеша (40 hex) — перемотки нет, обычный путь"
fi
say "правило остановки: ветка UzSohn продолжается; жду runs/TURNIR_E2_OK (не дольше 12 ч после UzSohn_M13.done)"
until [ -f runs/TURNIR_E2_OK ] || past 43200; do sleep 60; done
if [ ! -f runs/TURNIR_E2_OK ]; then
  [ $MODE = ii ] && { say "!!! нет runs/TURNIR_E2_OK через 12 ч после UzSohn_M13.done — выход; группы 3 и 2 — турниру, Э2 — после группы 2 (юнит снова после runs/TURNIR_E1_g2.done)"; exit 1; }
  hold_off
  say "нет runs/TURNIR_E2_OK 12 ч — вариант (б): группа 3 идёт первой; жду хеш дальше, затем придержка снова"
  until [ -f runs/TURNIR_E2_OK ]; do sleep 60; done
  hold_on
fi
say "жду 10 мин подряд без python на ГП (П11: идущие прогоны турнира не обрываются)"
n=0
while true; do  # поправка к1 0151: раз в час — PID python на ГП (взаимная блокировка с held() видна в журнале в первый час)
  while gpu_busy; do sleep 60; n=$((n + 1)); [ $((n % 60)) -eq 0 ] && say "жду ГП: python на ГП — PID $(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep python | cut -d, -f1 | paste -sd' ')"; done
  ok=1; for i in $(seq 10); do sleep 60; gpu_busy && { ok=0; break; }; done
  [ $ok = 1 ] && break
done
# окружение прогонов — как у M13 и этапа UzSohn (m13_chain_v4.sh:25): № 3 (--ema) импортирует mpk.train, а он — uzsign_e1
export PYTHONPATH=src:../uzsign_e1/src:../uzsign_ai_v2/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# код — только закоммиченный и = хешу сверенного коммита (как uzsohn_stage2_chain.sh); v2: — код серии ALL-UZ, Э2 его не исполняет
CODE=$(sed 's/#.*//' scripts/uzsohn_code.txt 2> /dev/null | grep -v '^ *v2:' | xargs)
[ -n "$CODE" ] || { say "!!! нет списка кода (scripts/uzsohn_code.txt) — стоп"; exit 1; }
CODE="$CODE scripts/turnir_e2_chain.sh reports/TURNIR_prereg.md"   # + файлы Э2: цепочка и предрег. с поправкой 4
[ -z "$(git status --porcelain -- $CODE)" ] || { say "!!! незакоммиченный код или предрегистрация: $(git status --porcelain -- $CODE | tr '\n' ' ')— стоп"; exit 1; }
OKH=$(head -1 runs/TURNIR_E2_OK | grep -oE '^[0-9a-f]{40}')
[ -n "$OKH" ] || { say "!!! в 1-й строке runs/TURNIR_E2_OK нет полного хеша сверенного коммита — стоп"; exit 1; }
git diff --quiet "$OKH" HEAD -- $CODE || { say "!!! код ($CODE) ≠ сверенному хешу $OKH (или хеш неверен) — стоп"; exit 1; }
[ "$H0" = "$(git rev-parse HEAD:scripts/turnir_e2_chain.sh 2> /dev/null)" ] || { say "!!! scripts/turnir_e2_chain.sh изменена после старта юнита (исполняется копия со старта, $H0) — перезапустить юнит; стоп"; exit 1; }
say "код: HEAD $(git rev-parse HEAD) = хеш маркера $OKH по коду Э2"
python -c "import sys, torch; sys.exit(not torch.cuda.is_available())" || { say "!!! нет CUDA — прогоны молча пошли бы на ЦП; стоп"; exit 1; }
say "селфтест кода (ЦП)"
keep runs/UZSOHN/selftest_e2.log
{ CUDA_VISIBLE_DEVICES= python -m pytest -q -p no:cacheprovider tests/test_sohn.py tests/test_turnir_e2.py && python scripts/uzsohn_sel.py selftest; } \
  > runs/UZSOHN/selftest_e2.log 2>&1 || { say "!!! ОШИБКА селфтеста (runs/UZSOHN/selftest_e2.log)"; exit 1; }
[ $MODE = ii ] && e1_off

probe() {   # 22.10 п. 3 (урок 29): 2 процесса самого тяжёлого плеча на Slovo, затравка 99, выход вне runs/UzSohn, --val-only (тест не
            # считается), 17 эпох (AWP и LateDropout — с 15-й); OOM (в cgroup или ГП) или пик > 36 ГиБ → по 1 процессу; итог — $PR/J
  local f p r=0 oom pk g gpk=0
  local -a P=()
  [ -f $PR/J ] && return 0
  if [ -d $PR ]; then   # проба без итога — оборвалась (юнит убит: systemd-oomd, перезагрузка): не повторять — по 1 процессу
    echo 1 > $PR/J; say "!!! проба памяти оборвана ($PR без J) — по 1 процессу (часы 22.9 растут; пробу заново — каталог в сторону)"
    return 0
  fi
  [ -r $CG/memory.peak ] && [ -r $CG/memory.events ] || { say "!!! нет $CG/memory.peak или memory.events — пробы памяти нет; стоп"; exit 1; }
  mkdir -p $PR
  oom=$(awk '$1 == "oom_kill" {print $2}' $CG/memory.events)
  say "проба памяти: Slovo fold1 ∥ fold2, вход u01a,u04,u01b, № 2–4, 17 эпох"
  for f in fold1 fold2; do
    python scripts/m13_train.py --set slovo --fold $f --seed 99 --tag probe_e2 --out $PR/$f/seed99 --input u01a,u04,u01b --variant 9 --ema --balanced --val-only --stop-epoch 17 < /dev/null > $PR/$f.log 2>&1 &
    P+=($!)
  done
  while [ -n "$(jobs -rp)" ]; do   # ГП — опрос раз в 5 с, как проба этапа 1; ОЗУ — memory.peak cgroup
    g=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | head -1)
    [ "${g:-0}" -gt $gpk ] 2> /dev/null && gpk=$g
    sleep 5
  done
  for p in "${P[@]}"; do wait $p || r=1; done
  pk=$(cat $CG/memory.peak); oom=$(($(awk '$1 == "oom_kill" {print $2}' $CG/memory.events) - oom))
  grep -qi 'out of memory' $PR/fold1.log $PR/fold2.log && oom=$((oom + 1))   # нехватка памяти ГП (torch) — тоже OOM (22.10 п. 3)
  for f in fold1 fold2; do say "проба $f: $(tail -1 $PR/$f.log)"; done
  say "проба: пик cgroup $(awk -v b=$pk 'BEGIN {printf "%.1f", b / 2^30}') ГиБ из 40, OOM $oom, ГП до $gpk МиБ"
  if [ $oom -gt 0 ] || [ $pk -gt $((36 << 30)) ]; then echo 1 > $PR/J; say "проба: OOM или пик > 36 ГиБ → по 1 процессу (часы 22.9 растут)"
  elif [ $r -ne 0 ]; then f=$PR.upala_$(date +%Y%m%dT%H%M%S); mv $PR $f; say "!!! проба упала без OOM (см. $f/fold1.log, fold2.log) — стоп"; exit 1
  else echo 2 > $PR/J; fi
}
run() {   # рычаги тег набор фолд затравка [веса] → прогон m13_train (готовое — пропуск); 22.11: № 2 — --variant 9, № 3 — --ema, № 4 — --balanced
  local tag=$2 f=$4 s=$5 t inp="" log=runs/UzSohn/logs/${2}_${4}_seed$5.log
  local -a x=()
  [ -f runs/UzSohn/$tag/$f/seed$s/metrics.json ] && return 0
  for t in ${1//,/ }; do case $t in r2) x+=(--variant 9) ;; r3) x+=(--ema) ;; r4) x+=(--balanced) ;; *) inp=$inp,$t ;; esac; done
  case $tag in uzsohn_e2_*) x+=(--val-only) ;; esac   # 22.8: отбор — только валидация (m13_train проверяет тег и сам)
  [ -n "${6:-}" ] && x+=(--init "$6")
  keep $log
  if python scripts/m13_train.py --set $3 --fold $f --seed $s --tag $tag --input "${inp#,}" "${x[@]}" < /dev/null > $log 2>&1; then
    case $tag in uzsohn_e2_*) say "$tag $f: $(tail -1 $log)" ;; *) say "$tag $f seed$s: готово" ;; esac   # Э1 — тест: только в журнал прогона
  else say "!!! ОШИБКА $tag $f seed$s (см. $log)"; fi
}
batch() {   # рычаги; строки «тег набор фолд затравка [веса]» — по $J, разнесённый старт; не прошедшие — ещё раз по одному (одна попытка)
  local L tag set f s init
  L=$(cat)
  while read -r tag set f s init; do
    [ -f runs/UzSohn/$tag/$f/seed$s/metrics.json ] && continue
    while [ "$(jobs -rp | wc -l)" -ge "$J" ]; do wait -n; done
    run "$1" $tag $set $f $s $init &
    sleep 180
  done <<< "$L"
  wait
  while read -r tag set f s init; do run "$1" $tag $set $f $s $init; done <<< "$L"
}
need() {   # тег, сколько, затравки: готово ровно столько (считаются только свои затравки, как m13_chain_v4.sh)
  local s c=0
  for s in $3; do c=$((c + $(ls runs/UzSohn/$1/*/seed$s/metrics.json 2> /dev/null | wc -l))); done
  [ $c -eq $2 ] || { say "!!! $1: готово $c из $2 — стоп (повтор юнита продолжит)"; exit 1; }
}
suf() { if [ -z "$1" ]; then echo v0; else echo "in_${1//,/-}"; fi; }   # суффикс тега Э2 (22.8): v0 — контроль, in_<рычаги через ->
arm() {   # рычаги → 10 ячеек Э2 (22.4), затравка 48, --val-only
  local s
  s=$(suf "$1")
  say "--- uzsohn_e2_*_$s (рычаги: ${1:-Sohn}; параллельно $J)"
  batch "$1" <<< "$(for c in $CELLS; do echo uzsohn_e2_${c%/*}_$s ${c%/*} ${c#*/} $SEED; done)"
  need uzsohn_e2_slovo_$s 5 $SEED
  need uzsohn_e2_bukva_$s 5 $SEED
}

probe
J=$(cat $PR/J)
say "параллельность: $J"
arm ""
CUR=""
for st in U02-1:u02s U02-2:u02c U01a:u01a U04:u04 U01b:u01b r2:r2 r3:r3 r4:r4; do   # 22.3: жадно, каждый — поверх текущей
  name=${st%%:*}; cand=${CUR:+$CUR,}${st#*:}
  if [ -f runs/UZSOHN/decide_e2_$name.json ]; then   # решение шага не перезаписывается (22.10 п. 2) — повтор юнита берёт его
    python -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['accepted'] else 10)" runs/UZSOHN/decide_e2_$name.json; rc=$?
    say "$name: решение уже есть (runs/UZSOHN/decide_e2_$name.json)"
  else
    arm "$cand"
    R=$(python scripts/uzsohn_sel.py e2 $(suf "$CUR") $(suf "$cand") $name); rc=$?
    say "$name [$cand] поверх [${CUR:-Sohn}]: $R"
  fi
  if [ $rc -eq 0 ]; then CUR=$cand; say "$name ПРИНЯТ → текущая [$CUR]"
  elif [ $rc -eq 10 ]; then say "$name не принят"
  else say "!!! ОШИБКА отбора $name"; exit 1; fi
done
printf %s "$CUR" > runs/UzSohn_E2.done
say "=== Э2 завершён: принято [${CUR:-ничего — UzSohn ≡ Sohn (M13)}] (runs/UZSOHN/decide_e2_*.json)"
[ -n "$CUR" ] || exit 0
say "=== UzSohn в Э1 (22.8): Sohn + [$CUR], затравки $SEEDS, ячейки M13; параллельно $J"
LOSO=$(python -c "import json;print(' '.join(sorted(json.load(open('../uzsign_ai_v2/splits/uzsl_loso.json'))['folds'])))")
nl=$(echo $LOSO | wc -w)
batch "$CUR" <<< "$(for s in $SEEDS; do for f in $FOLDS5; do echo uzsohn_e1_bukva bukva $f $s; done; done)"
need uzsohn_e1_bukva 25 "$SEEDS"
batch "$CUR" <<< "$(for s in $SEEDS; do for f in $FOLDS5; do echo uzsohn_e1_slovo slovo $f $s; done; done)"
need uzsohn_e1_slovo 25 "$SEEDS"
batch "$CUR" <<< "$(for s in $SEEDS; do echo uzsohn_e1_sb sb all $s; done)"   # своё предобучение S+B (новый вход — свой stem)
need uzsohn_e1_sb 5 "$SEEDS"
batch "$CUR" <<< "$(for s in $SEEDS; do for f in $LOSO; do echo uzsohn_e1_uzsl_pre uzsl $f $s runs/UzSohn/uzsohn_e1_sb/all/seed$s/best.pt; done; done)"
need uzsohn_e1_uzsl_pre $((nl * 5)) "$SEEDS"
batch "$CUR" <<< "$(for s in $SEEDS; do for f in $LOSO; do echo uzsohn_e1_uzsl_scratch uzsl $f $s; done; done)"   # справочно
need uzsohn_e1_uzsl_scratch $((nl * 5)) "$SEEDS"
touch runs/UzSohn_E2_E1.done
say "=== UzSohn в Э1 готов (runs/UzSohn_E2_E1.done); тест — после заморозки (П23)"
}
main "$@"; exit
