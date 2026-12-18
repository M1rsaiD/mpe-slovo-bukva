"""Все прогоны плана МПК (SPEC_MPK §6) в порядке серий E1F → M1 → M2 → M6 → M4 → M3 → M5.

cd osnovnaya_model && python scripts/run_all.py --jobs 1 --jobs-small 3 [--only M1 M6] [--dry-run] [--runs DIR] [--smoke]
  Прогон = (конфиг configs/<серия>/*.yaml, затравка из plan.seeds, фолд из plan.folds) → <runs>/<серия>/<условие>/<фолд>/seed<k>.
  Внутри серии — две волны: сначала прогоны без finetune.init_from (предобучение), затем дообучения; дообучение без
  готовых весов предобучения не запускается (ошибка в журнале).
  Готовый прогон (metrics.json, при refit_trainval — и refit/metrics.json) пропускается; каталог без них — оборванный
  прогон: переименовывается в _oborvan_<время>_seed<k> и считается заново (остановка Ctrl+C / kill безопасна). Второй run_all на тот же <runs> не стартует (flock).
  Журнал всех прогонов, включая упавшие (§7): <runs>/journal.csv; вывод каждого прогона — <runs>/logs/.
  --smoke: по одному прогону на конфиг (первые затравка и фолд), --max-steps 20 (по умолчанию) — проверка всех конфигов.
"""
import argparse
import csv
import fcntl
import fnmatch
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "uzsign_e1" / "src")]
from uzsign_e1.train import load_config  # noqa: E402

SMALL = 2500  # шагов: Bukva (2154), пилот (120), E1.4 (661) — малые; Slovo (≥ 11 381) — большие
SERIES = ("E1F", "M1", "M2", "M6", "M4", "M3", "M5", "M7", "M8", "M9", "M9_7", "M11", "M11B", "M11G2", "M11G3", "M11P", "M12")  # M9 — §12; M9_7 — повтор пилота с прогревом EMA  # §6: M0 → … → M5 (E1-финиш — первым); M7 — §10; M8 — §11


def plan(runs: Path, series: tuple[str, ...], smoke: bool, match: list[str] | None = None) -> list[dict]:
    out = []
    for s in series:
        cfgs = sorted((ROOT / "configs" / s).glob("*.yaml"))
        if match:  # M7: блоки по порядку 10.8 — отбор конфигов по шаблону имени
            cfgs = [p for p in cfgs if any(fnmatch.fnmatch(p.stem, m) for m in match)]
        assert cfgs, f"нет конфигов configs/{s} (python scripts/make_configs.py)"
        for p in cfgs:
            c = load_config(p)
            assert c["experiment"] == s, (p, c["experiment"])
            seeds, folds = c["plan"]["seeds"], c["plan"]["folds"]
            multi = "sets" in c["data"]
            assert not multi or folds == ["all"], (p, folds)
            for seed in seeds[:1] if smoke else seeds:
                for fold in folds[:1] if smoke else folds:
                    init = c["finetune"]["init_from"]
                    out.append({"cfg": p.relative_to(ROOT), "series": s, "seed": seed, "fold": None if multi else fold,
                                "out": runs / s / c["condition"] / fold / f"seed{seed}",
                                "init": Path(init.format(seed=seed, runs=runs)) if init else None,
                                "refit": c["train"]["refit_trainval"], "steps": c["train"]["steps"]})
    assert len({r["out"] for r in out}) == len(out), "два прогона в один каталог"
    return out


def done(r: dict) -> bool:
    return (r["out"] / "metrics.json").is_file() and (not r["refit"] or (r["out"] / "refit/metrics.json").is_file())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, required=True, help="параллельных больших прогонов (> SMALL шагов); замер — README: 1")
    ap.add_argument("--jobs-small", type=int, required=True, help="параллельных малых прогонов (≤ SMALL шагов); замер: 3")
    ap.add_argument("--only", nargs="+", choices=SERIES, help="только эти серии (порядок — всегда как в SERIES)")
    ap.add_argument("--runs", default=str(ROOT / "runs"), help="корень прогонов (дымовые — во временный каталог)")
    ap.add_argument("--smoke", action="store_true", help="по одному прогону на конфиг, --max-steps (20)")
    ap.add_argument("--max-steps", type=int, help="обрыв каждого прогона после N шагов (только для проверки)")
    ap.add_argument("--match", nargs="+", help="только конфиги, чьё имя (без .yaml) подходит под шаблон fnmatch")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.smoke and a.max_steps is None:
        a.max_steps = 20
    runs = Path(a.runs).resolve()
    series = tuple(s for s in SERIES if not a.only or s in a.only)
    allr = plan(runs, series, a.smoke, a.match)
    todo = [r for r in allr if not done(r)]
    print(f"прогонов {len(allr)}, готово {len(allr) - len(todo)}, осталось {len(todo)}; "
          f"шагов осталось {sum(r['steps'] * (1 + r['refit']) for r in todo):,}", flush=True)
    if a.dry_run:
        for r in todo:
            print(f"  {r['cfg']} seed {r['seed']} fold {r['fold']} -> {r['out'].relative_to(runs)}")
        return
    (runs / "logs").mkdir(parents=True, exist_ok=True)
    lock = open(runs / ".run_all.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"другой run_all уже работает с {runs}")
    jpath = runs / "journal.csv"
    new = not jpath.exists()
    jlock = threading.Lock()
    journal = open(jpath, "a", newline="")
    jw = csv.writer(journal)
    if new:
        jw.writerow(["time", "config", "fold", "seed", "out", "status", "returncode", "seconds", "max_steps", "jobs"])
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT.parent / 'uzsign_e1' / 'src'}",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}

    def one(r: dict) -> bool:
        name = f"{r['cfg']} seed {r['seed']} fold {r['fold']}"
        if r["out"].exists():  # оборванный прогон: без metrics.json результата нет; не удаляется — переименовывается
            r["out"].rename(r["out"].with_name(f"_oborvan_{time.strftime('%Y%m%d-%H%M%S')}_{r['out'].name}"))
            status = "restarted"
        else:
            status = "new"
        t0 = time.perf_counter()
        jobs = a.jobs_small if r["steps"] <= SMALL else a.jobs
        if r["init"] is not None and not r["init"].is_file():
            rc, status = -1, "no_init"
        else:
            e = {**env, "OMP_NUM_THREADS": str(max(1, (os.cpu_count() or jobs) // jobs))}  # ядра ЦП поровну
            cmd = [sys.executable, "-m", "mpk.train", "--config", str(r["cfg"]), "--seed", str(r["seed"]), "--runs", str(runs),
                   *(["--fold", r["fold"]] if r["fold"] else []), *(["--max-steps", str(a.max_steps)] if a.max_steps else [])]
            log = runs / "logs" / f"{'_'.join(r['out'].relative_to(runs).parts)}.log"
            with open(log, "w") as f:
                rc = subprocess.run(cmd, cwd=ROOT, env=e, stdout=f, stderr=subprocess.STDOUT).returncode
            status = ("ok" if done(r) else "incomplete") if rc == 0 else f"failed({status})"
        sec = time.perf_counter() - t0
        with jlock:
            jw.writerow([time.strftime("%F %T"), r["cfg"], r["fold"], r["seed"], r["out"].relative_to(runs), status, rc,
                         round(sec, 1), a.max_steps, jobs])
            journal.flush()
        print(f"[{time.strftime('%T')}] {status:10s} {sec:6.0f} с  {name}", flush=True)
        return status == "ok"

    failed = 0
    for s in series:
        for wave in (0, 1):
            batch = [r for r in todo if r["series"] == s and (r["init"] is not None) == bool(wave)]
            if batch:
                for group, jobs in (([r for r in batch if r["steps"] > SMALL], a.jobs),
                                    ([r for r in batch if r["steps"] <= SMALL], a.jobs_small)):
                    with ThreadPoolExecutor(jobs) as ex:
                        failed += sum(not ok for ok in ex.map(one, group))
    print(f"готово; ошибок {failed} (журнал {jpath})")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
