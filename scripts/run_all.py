"""All runs of the MPE plan (SPEC_MPK §6) in series order E1F → M1 → M2 → M6 → M4 → M3 → M5.

python scripts/run_all.py --jobs 1 --jobs-small 3 [--only M1 M6] [--dry-run] [--runs DIR] [--smoke]
  Run = (config configs/<series>/*.yaml, seed from plan.seeds, fold from plan.folds) → <runs>/<series>/<condition>/<fold>/seed<k>.
  Within a series there are two waves: first runs without finetune.init_from (pretraining), then fine-tuning; fine-tuning
  without ready pretraining weights is not started (error in the journal).
  A finished run (metrics.json, and with refit_trainval also refit/metrics.json) is skipped; a directory without them is an
  interrupted run: it is deleted and recomputed (stopping with Ctrl+C / kill is safe). A second run_all on the same <runs> does not start (flock).
  Journal of all runs, including failed ones (§7): <runs>/journal.csv; output of each run — <runs>/logs/.
  --smoke: one run per config (first seed and fold), --max-steps 20 (default) — checks all configs.
"""
import argparse
import csv
import fcntl
import fnmatch
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from mpk.e1util import load_config  # noqa: E402

SMALL = 2500  # steps: Bukva (2154), E1.4 (661) are small; Slovo (≥ 11 381) is large
SERIES = ("E1F", "M1", "M2", "M6", "M4", "M3", "M5", "M7", "M8", "M9")  # M9 — §12 (here only M9.3)  # §6: M0 → … → M5 (E1-finish first); M7 — §10; M8 — §11


def plan(runs: Path, series: tuple[str, ...], smoke: bool, match: list[str] | None = None) -> list[dict]:
    out = []
    for s in series:
        cfgs = sorted((ROOT / "configs" / s).glob("*.yaml"))
        if match:  # M7: blocks in the order of 10.8 — config selection by name pattern
            cfgs = [p for p in cfgs if any(fnmatch.fnmatch(p.stem, m) for m in match)]
        assert cfgs, f"no configs in configs/{s} (python scripts/make_configs.py)"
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
    assert len({r["out"] for r in out}) == len(out), "two runs in one directory"
    return out


def done(r: dict) -> bool:
    return (r["out"] / "metrics.json").is_file() and (not r["refit"] or (r["out"] / "refit/metrics.json").is_file())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, required=True, help="parallel large runs (> SMALL steps); measured — README: 1")
    ap.add_argument("--jobs-small", type=int, required=True, help="parallel small runs (≤ SMALL steps); measured: 3")
    ap.add_argument("--only", nargs="+", choices=SERIES, help="only these series (order is always as in SERIES)")
    ap.add_argument("--runs", default=str(ROOT / "runs"), help="runs root (smoke runs go to a temporary directory)")
    ap.add_argument("--smoke", action="store_true", help="one run per config, --max-steps (20)")
    ap.add_argument("--max-steps", type=int, help="stop each run after N steps (for checking only)")
    ap.add_argument("--match", nargs="+", help="only configs whose name (without .yaml) matches the fnmatch pattern")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.smoke and a.max_steps is None:
        a.max_steps = 20
    runs = Path(a.runs).resolve()
    series = tuple(s for s in SERIES if not a.only or s in a.only)
    allr = plan(runs, series, a.smoke, a.match)
    todo = [r for r in allr if not done(r)]
    print(f"runs {len(allr)}, done {len(allr) - len(todo)}, remaining {len(todo)}; "
          f"steps remaining {sum(r['steps'] * (1 + r['refit']) for r in todo):,}", flush=True)
    if a.dry_run:
        for r in todo:
            print(f"  {r['cfg']} seed {r['seed']} fold {r['fold']} -> {r['out'].relative_to(runs)}")
        return
    (runs / "logs").mkdir(parents=True, exist_ok=True)
    lock = open(runs / ".run_all.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"another run_all is already working on {runs}")
    jpath = runs / "journal.csv"
    new = not jpath.exists()
    jlock = threading.Lock()
    journal = open(jpath, "a", newline="")
    jw = csv.writer(journal)
    if new:
        jw.writerow(["time", "config", "fold", "seed", "out", "status", "returncode", "seconds", "max_steps", "jobs"])
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}

    def one(r: dict) -> bool:
        name = f"{r['cfg']} seed {r['seed']} fold {r['fold']}"
        if r["out"].exists():  # interrupted run: no metrics.json means no result
            shutil.rmtree(r["out"])
            status = "restarted"
        else:
            status = "new"
        t0 = time.perf_counter()
        jobs = a.jobs_small if r["steps"] <= SMALL else a.jobs
        if r["init"] is not None and not r["init"].is_file():
            rc, status = -1, "no_init"
        else:
            e = {**env, "OMP_NUM_THREADS": str(max(1, (os.cpu_count() or jobs) // jobs))}  # CPU cores split evenly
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
        print(f"[{time.strftime('%T')}] {status:10s} {sec:6.0f} s  {name}", flush=True)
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
    print(f"done; errors {failed} (journal {jpath})")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
