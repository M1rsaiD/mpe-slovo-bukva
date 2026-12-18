"""M12-2 (поправка 0052, копия m12_2_run.py — тот читает идущая цепочка m12-2): run_all.py без правки — серия M12_2 (configs/M12_2 → runs/M12_2/<условие>/<фолд>/seed<k>) и запуск прогонов через
scripts/m12_2n_train.py вместо `-m mpk.train` (регистрация гибрида). Аргументы — как у run_all.py (--only M12_2 обязателен).

cd osnovnaya_model && python scripts/m12_2_run.py --jobs 2 --jobs-small 2 --only M12_2 --match 'm12_2_bukva_*'
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_all  # noqa: E402

assert "--only" in sys.argv and sys.argv[sys.argv.index("--only") + 1] == "M12_2", "только --only M12_2"
run_all.SERIES = (*run_all.SERIES, "M12_2")
_run = subprocess.run


def run(cmd, *a, **k):
    if list(cmd[1:3]) == ["-m", "mpk.train"]:
        cmd = [cmd[0], str(run_all.ROOT / "scripts/m12_2n_train.py"), *cmd[3:]]
    return _run(cmd, *a, **k)


subprocess.run = run  # shortcut: подмена только в этом процессе (run_all вызывает subprocess.run лишь для прогонов)
run_all.main()
