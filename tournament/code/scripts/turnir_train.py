"""Турнир, этап Э1 — недостающие затравки (reports/TURNIR_prereg.md; ячейки и источники — scripts/turnir_eval.py).

cd osnovnaya_model
python scripts/turnir_train.py plan                # список заданий группы 1 (ничего не обучает)
python scripts/turnir_train.py run --jobs 2         # обучение группы 1; готовое (metrics.json) пропускается
Группы (--groups, порядок 1 → 3 → 2, письмо 0064): 1 — mpk.train (шаблон — config.yaml готового прогона той же ячейки и
  фолда с текущими данными или производный по DERIVE; Sohn — 5-я затравка 46 через scripts/m13_train.py); 2 — родные рецепты
  SL-GCN/ST-GCN их кодом (scripts/turnir_their.py; решение автора 0064 — на всех наборах); 3 — Sohn в общем рецепте: порт
  (ii′) scripts/turnir_sohn_shared.py (П28–П33 поправки 4) — тем же путём, что группа 1 (шаблон A1 той же ячейки и фолда,
  меняется только модель; подпроцесс). Перед КАЖДЫМ новым прогоном — scripts/weekend_gate.sh.
Выход: runs/TURNIR/train/<набор>/<модель>/<рецепт>/<условие>/<фолд>/seed<k>; предобучения S+B новых затравок —
  runs/TURNIR/train/pretrain/<модель>/all/seed<k>. Новые затравки — наименьшие свободные номера (A1: 3, 4; Sohn: 46).
Проверки до обучения: хеши кэша и разбиения в шаблоне = текущим файлам (те же данные и фолды); в обучение не попадает
  тест (проверка disjoint — в mpk.train.prepare_set; у Sohn — assert в m13_train.py). Общий код не меняется.
"""
import argparse
import copy
import glob
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import turnir_eval as te  # noqa: E402

ROOT, RUNS = te.ROOT, te.RUNS
TR = RUNS / "TURNIR/train"
SOHN_TAG = {"Slovo": "slovo", "Bukva": "bukva"}
SOHN_SEED = 46  # их 42–45 (M13) + 1
SMALL = 2500  # шагов: как run_all.SMALL
G3_TPL = "A1"  # группа 3 (П28): шаблон — ячейка A1 (родной рецепт = общий) того же набора, условия и фолда
SOHN_MODEL = {"arch": "sohn_shared", "dim": 192, "emb_dim": 256, "emb_scale": 16.0}  # Д-Т (П29); T — из шаблона (32)
PORT = "scripts/turnir_sohn_shared.py"


def pre_tpl(model: str) -> Path | None:
    """Шаблон предобучения S+B (затравка 0) для модели; None — нет (ST-GCN: производный от SL-GCN)."""
    p = {"A1": "M8/m83_pretrain_sb_a1", "A2": "M9/pretrain_slovo_bukva_a2", "MPK_large": "M8/m83_pretrain_sb_a1_big",
         "SL-GCN": "M11P/pretrain_sb_slgcn_orig", "ST-GCN": "M11P/pretrain_sb_slgcn_orig"}.get(model)
    return RUNS / p / "all/seed0/config.yaml" if p else None


def stgcn_block() -> dict:
    return yaml.safe_load((RUNS / "M11G3/g3_slovo_stgcn_orig_mpkrec/fold1/seed0/config.yaml").read_text())["model"]


def swap_model(cfg: dict, model: str) -> dict:
    """DERIVE: ячейка корпуса без прогонов = шаблон A1 (или SL-GCN) того же фолда и условия, меняется только модель
    (как M12_slgcn_loso: «меняется только модель»; SL-GCN keep_ramp — 40 % бюджета шагов, как у них 100 из 250 эпох)."""
    cfg = copy.deepcopy(cfg)
    m = cfg["model"]
    if model == "A2":
        m["graph"] = False
    elif model == "MPK_large":
        m.update(d_model=256, n_layers=6)
    elif model == "ST-GCN":
        cfg["model"] = stgcn_block()
    elif model == "SL-GCN":
        slg = yaml.safe_load(next(iter(sorted((te.UZ / "runs/M12_slgcn_loso").glob("*/seed0/config.yaml")))).read_text())["model"]
        cfg["model"] = {**slg, "keep_ramp_steps": round(0.4 * cfg["train"]["steps"])}
    elif model == "Sohn":  # группа 3 (П29): Sohn Д-Т — scripts/turnir_sohn_shared.py
        cfg["model"] = {**SOHN_MODEL, "T": m["T"]}
    return cfg


def with_defaults(cfg: dict) -> dict:
    """Старые конфиги — без ключей, добавленных позже (урок 13а): значения по умолчанию из configs/common.yaml
    (по правилу урока 12 они = прежнему поведению); ключи шаблона главнее."""
    def merge(a, b):
        return {**a, **{k: merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v for k, v in b.items()}}
    return merge(yaml.safe_load((ROOT / "configs/common.yaml").read_text()), cfg)


def fold_tpl(c: dict, fold: str) -> tuple[dict, str] | None:
    """Шаблон конфига для (ячейка, фолд): готовый прогон ячейки с теми же данными, что сейчас (иначе — следующий),
    или производный по DERIVE."""
    if c["model"] == "Sohn" and c["recipe"] == "shared":  # группа 3 (П28): всегда шаблон A1 той же ячейки и фолда
        bc = next(x for x in te.C if x["ds"] == c["ds"] and x["model"] == G3_TPL and x["cond"] == c["cond"] and x["recipe"] == "native")
        t = fold_tpl(bc, fold)
        return (swap_model(t[0], "Sohn"), f"DERIVE({G3_TPL}→Sohn) {t[1]}") if t else None
    for d in te.src_dirs(c):
        if (d / "config.yaml").is_file() and (d / "metrics.json").is_file():
            cfg = yaml.safe_load((d / "config.yaml").read_text())
            if cfg["data"].get("fold") == fold and te.data_ok(d):
                return with_defaults(cfg), str(d)
    for d in te.src_dirs(c):  # все прогоны ячейки на прежних данных: конфиг тот же, данные — текущие (пути кэша не менялись)
        if (d / "config.yaml").is_file() and (d / "metrics.json").is_file():
            cfg = yaml.safe_load((d / "config.yaml").read_text())
            if cfg["data"].get("fold") == fold:
                return with_defaults(cfg), "СТАРЫЕ_ДАННЫЕ " + str(d)
    if c["ds"] == te.LO and c["model"] in ("A2", "MPK_large", "ST-GCN", "SL-GCN"):
        base = "A1" if c["model"] in ("A2", "MPK_large") or c["cond"] == "scratch" else "SL-GCN"
        bc = next(x for x in te.C if x["ds"] == te.LO and x["model"] == base and x["cond"] == c["cond"]
                  and x["recipe"] == ("native" if base == "A1" else "shared"))
        t = fold_tpl(bc, fold)
        if t:
            return swap_model(t[0], c["model"]), f"DERIVE({base}→{c['model']}) {t[1]}"
    return None


def check_inputs(src: str) -> None:
    """Шаблон с теми же данными, что сейчас (иначе — assert до обучения)."""
    assert te.data_ok(Path(src.split()[-1])), f"данные ≠ шаблону: {src}"


def done_seeds(c: dict) -> set:
    nf = len(te.FOLDS[c["ds"]])
    by = {}
    for d in te.src_dirs(c):
        if d.name.startswith("fold") and (d / "predictions.csv").is_file():  # их код, M11 Г/Г3: один запуск = затравка 0
            by.setdefault("0", set()).add(d.name)
        elif (d / "metrics.json").is_file() and te.data_ok(d):  # затравки на иных данных не считаются (0063 п. 1)
            s = d.name.removeprefix("seed")
            by.setdefault(s, set()).add(d.parent.name)
    return {int(s) for s, f in by.items() if len(f) == nf and s.isdigit()}


def their_jobs(c: dict, cell_out: Path) -> list[dict]:
    """Группа 2: их код (scripts/turnir_their.py). Прежние прогоны M11 (каталоги fold<k>) — затравка 0."""
    arch = {"SL-GCN": "slgcn", "ST-GCN": "stgcn"}[c["model"]]
    ds = {"Slovo": "slovo", "Bukva": "bukva", "UzSL": "uzsl"}[c["ds"]]
    have = done_seeds(c)
    new = [s for s in range(100) if s not in have][:max(0, te.N_SEEDS - len(have))]
    base = [sys.executable, "scripts/turnir_their.py", "one", "--arch", arch]
    jobs, small = [], arch == "stgcn" and c["ds"] != "Slovo"
    for s in new:
        pre = TR / "pretrain" / f"{c['model']}_native" / "all" / f"seed{s}"
        if c["cond"] == "transfer":
            jobs.append(dict(cell=f"pretrain/{c['model']}_native", out=pre, small=False,
                             cmd=base + ["--ds", "sb", "--fold", "all", "--seed", str(s), "--out", str(pre)]))
        for f in te.FOLDS[c["ds"]]:
            o = cell_out / f / f"seed{s}"
            jobs.append(dict(cell=f"{c['ds']}/{c['model']}/native/{c['cond']}", out=o, small=small,
                             after=str(pre) if c["cond"] == "transfer" else None,
                             cmd=base + ["--ds", ds, "--fold", f, "--seed", str(s), "--out", str(o)]
                             + (["--init", str(pre)] if c["cond"] == "transfer" else [])))
    return jobs


def group_of(c: dict) -> int:
    """1 — mpk.train и Sohn M13; 2 — родные рецепты SL-GCN/ST-GCN их кодом; 3 — Sohn в общем рецепте (после порта)."""
    if c["model"] == "Sohn" and c["recipe"] == "shared":
        return 3
    if c["model"] in ("SL-GCN", "ST-GCN") and c["recipe"] == "native":
        return 2
    return 1 if c["kind"] in ("run", "m13") else 0


def plan(groups=(1,)) -> list[dict]:
    jobs = []
    order = [("UzSL", "transfer"), ("Slovo", "scratch"), ("Bukva", "scratch"), ("UzSL", "scratch")]
    cells = sorted(te.C, key=lambda c: (list(groups).index(group_of(c)) if group_of(c) in groups else 9, not c["main"],
                                        order.index((c["ds"], c["cond"]))))
    for c in cells:
        g = group_of(c)
        cell_out = TR / c["ds"] / c["model"] / c["recipe"] / c["cond"]
        if g not in groups:
            continue
        if g == 0:
            jobs.append(dict(cell=f"{c['ds']}/{c['model']}/{c['recipe']}/{c['cond']}", out=None, missing="нет источника"))
            continue
        if g == 2:
            jobs += their_jobs(c, cell_out)
            continue
        if c["model"] in te.SOHN_LIKE and g != 3:  # поправка 3: все 5 затравок 42–46 обучает сама M13 (m13_chain_v3.sh) — в группе 1 Sohn нет;
            continue                   # UzSohn в Э1 — цепочка Э2 (поправка 4, 22.8)
        if c["model"] == "Sohn" and g != 3:  # (прежний путь, не используется) 5-я затравка своим кодом M13 (интерфейс m13_train.py: --set --fold --seed --tag --init --out)
            pre = TR / "pretrain/Sohn/all" / f"seed{SOHN_SEED}"
            if c["cond"] == "transfer":
                jobs.append(dict(cell="Sohn/pretrain", out=pre, small=False, cmd=[
                    sys.executable, "scripts/m13_train.py", "--set", "sb", "--fold", "all", "--seed", str(SOHN_SEED), "--tag", "sb",
                    "--out", str(pre)]))
            for f in te.FOLDS[c["ds"]]:
                st, tag = (("uzsl", "uzsl_pre" if c["cond"] == "transfer" else "uzsl_scratch") if c["ds"] == te.LO
                           else (SOHN_TAG[c["ds"]].lower(), SOHN_TAG[c["ds"]]))
                o = cell_out / f / f"seed{SOHN_SEED}"
                jobs.append(dict(cell=f"{c['ds']}/Sohn/{c['cond']}", out=o, small=c["ds"] != "Slovo", after=str(pre) if c["cond"] == "transfer" else None,
                                 cmd=[sys.executable, "scripts/m13_train.py", "--set", st, "--fold", f, "--seed", str(SOHN_SEED),
                                      "--tag", tag, "--out", str(o)] + (["--init", str(pre / "best.pt")] if c["cond"] == "transfer" else [])))
            continue
        have = done_seeds(c)
        new = [s for s in range(100) if s not in have][:max(0, te.N_SEEDS - len(have))]
        if not new:
            continue
        pre_out = {}
        if c["cond"] == "transfer":
            pm = "Sohn_shared" if g == 3 else c["model"]  # группа 3: не pretrain/Sohn — занято прежней веткой (SOHN_SEED)
            pt = pre_tpl(G3_TPL if g == 3 else c["model"])
            for s in new:
                o = TR / "pretrain" / pm / "all" / f"seed{s}"
                pc = with_defaults(yaml.safe_load(pt.read_text()))
                if c["model"] in ("ST-GCN", "Sohn"):
                    pc = swap_model(pc, c["model"])
                pc["experiment"], pc["condition"] = "TURNIR", f"pretrain_sb_{pm}"
                jobs.append(dict(cell=f"pretrain/{pm}", out=o, small=False, cfg=pc, seed=s, src=str(pt.parent)))
                pre_out[s] = o
        for f in te.FOLDS[c["ds"]]:
            t = fold_tpl(c, f)
            if t is None:
                jobs.append(dict(cell=f"{c['ds']}/{c['model']}/{c['recipe']}/{c['cond']}", out=None, missing=f"нет шаблона ({f})"))
                continue
            cfg, src = t
            cfg = copy.deepcopy(cfg)
            cfg["experiment"], cfg["condition"] = "TURNIR", f"{c['ds']}_{c['model']}_{c['recipe']}_{c['cond']}"
            for s in new:
                cs = copy.deepcopy(cfg)
                if c["cond"] == "transfer":
                    cs["finetune"] = {**cs["finetune"], "init_from": str(pre_out[s] / "best.pt")}
                jobs.append(dict(cell=f"{c['ds']}/{c['model']}/{c['recipe']}/{c['cond']}", out=cell_out / f / f"seed{s}",
                                 small=cs["train"]["steps"] <= SMALL, cfg=cs, seed=s, src=src,
                                 after=str(pre_out[s]) if c["cond"] == "transfer" else None))
    return jobs


HOLD = RUNS / "TURNIR_HOLD_E2"  # придержка Э2, вариант (а) поправки 4 (22.1, 22.10 п. 4): ставит и снимает scripts/turnir_e2_chain.sh


def held() -> bool:
    """Придержка Э2 в силе: в файле «PID boot_id юнит» этой загрузки и юнит активен. Иначе она устарела (перезагрузка; SIGKILL
    цепочки — trap не сработал): строка в журнал, прогон идёт — как замок m13_train (PID и boot_id)."""
    try:
        _, boot, unit = HOLD.read_text().split()
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        boot = unit = ""
    if boot == Path("/proc/sys/kernel/random/boot_id").read_text().strip() and \
            subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit]).returncode == 0:
        return True
    print(f"!!! {HOLD.name}: придержка устарела (другая загрузка или юнит неактивен) — не соблюдается", flush=True)
    return False


def run_job(j: dict) -> str:
    out = Path(j["out"])
    if (out / "metrics.json").is_file():
        return f"есть {out.relative_to(RUNS)}"
    if j.get("after"):
        while not (Path(j["after"]) / "metrics.json").is_file():  # дообучение — только после своего предобучения
            if Path(j["after"] + ".failed").is_file():
                return f"!!! ОШИБКА {out.relative_to(RUNS)}: упало предобучение {j['after']}"
            time.sleep(30)
    while held():  # Э2 при (а): новый прогон ждёт придержку, идущие не обрываются (П11)
        time.sleep(60)
    subprocess.run(["bash", str(ROOT / "scripts/weekend_gate.sh")], check=True)  # перерыв Сб 00:00 – Пн 08:00 (0064)
    fm = Path(str(out) + ".failed")
    if fm.is_file():  # прежняя ошибка — в сторону (не удаляется), прогон пробуется заново
        fm.rename(Path(f"{fm}.{time.strftime('%Y%m%d_%H%M%S')}"))
    if out.exists():  # оборванный — в сторону, не удаляется
        out.rename(out.parent / f"_oborvan_{out.name}_{time.strftime('%Y%m%d_%H%M%S')}")
    out.parent.mkdir(parents=True, exist_ok=True)
    if "cmd" in j:
        cmd = j["cmd"]
    else:
        if not j["src"].startswith("СТАРЫЕ_ДАННЫЕ"):
            check_inputs(j["src"])
        cp = out.parent / f"seed{j['seed']}.yaml"
        cp.write_text(yaml.safe_dump(j["cfg"], allow_unicode=True, sort_keys=False))
        cmd = [sys.executable, "-m", "mpk.train", "--config", str(cp), "--seed", str(j["seed"]), "--out", str(out)]
        if j["cfg"]["model"].get("arch") == SOHN_MODEL["arch"]:  # группа 3 (П28): порт — свой скрипт, тоже подпроцессом (раннер без torch)
            cmd[1:3] = [PORT]
    env = {**__import__("os").environ, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT.parent / 'uzsign_e1/src'}"}
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    (out.parent / f"{out.name}.stderr").write_text(r.stderr[-20000:])
    ok = r.returncode == 0 and (out / "metrics.json").is_file()
    if not ok:
        Path(str(out) + ".failed").write_text(r.stderr[-2000:])
    with open(RUNS / "TURNIR/train_journal.csv", "a") as f:  # свой журнал (общий runs/journal.csv ведёт run_all)
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{j['cell']},{out.relative_to(RUNS)},{'ok' if ok else 'failed'},{r.returncode},{time.time() - t0:.1f}\n")
    return f"{'ok' if ok else '!!! ОШИБКА'} {out.relative_to(RUNS)} ({time.time() - t0:.0f} с)"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "run"])
    ap.add_argument("--jobs", type=int, default=2, help="больших прогонов параллельно")
    ap.add_argument("--jobs-small", type=int, default=3)
    ap.add_argument("--groups", type=int, nargs="+", default=[1], help="порядок групп: 1, затем 3, затем 2 (0064)")
    a = ap.parse_args()
    J = plan(tuple(a.groups))
    miss = [j for j in J if j.get("missing")]
    todo = [j for j in J if not j.get("missing") and not (Path(j["out"]) / "metrics.json").is_file()]
    if a.cmd == "plan":
        from collections import Counter
        for k, v in Counter(j["cell"] for j in todo).items():
            print(f"{v:4d}  {k}")
        for k, v in Counter(f"{j['cell']}: {j['missing'].split(' (')[0]}" for j in miss).items():
            print("не запускается:", k, f"({v})")
        print("заданий:", len(todo), "| без шаблона:", sum("нет шаблона" in j["missing"] for j in miss))
        sys.exit(0)
    (RUNS / "TURNIR").mkdir(parents=True, exist_ok=True)
    # предобучения — первыми (дообучения ждут их metrics.json); малые и большие — в своих пулах
    pre = [j for j in todo if "pretrain" in j["cell"]]
    rest = [j for j in todo if "pretrain" not in j["cell"]]
    # --jobs-small 0: малые — в общий пул, по одному с большими (повтор после OOM рядом с большим прогоном, 26.11)
    with ThreadPoolExecutor(a.jobs) as big, ThreadPoolExecutor(max(1, a.jobs_small)) as small:
        futs = [big.submit(run_job, j) for j in pre]
        futs += [(small if j["small"] and a.jobs_small else big).submit(run_job, j) for j in rest]
        bad = 0
        for f in futs:
            msg = f.result()
            bad += msg.startswith("!!!")
            print(time.strftime("[%H:%M:%S]"), msg, flush=True)
    nt = sum("нет шаблона" in j["missing"] for j in miss)
    print("без шаблона:", nt, "| не запускаются (группа 3 без порта и др.):", len(miss) - nt, "| ошибок:", bad)
    sys.exit(1 if bad or nt else 0)
