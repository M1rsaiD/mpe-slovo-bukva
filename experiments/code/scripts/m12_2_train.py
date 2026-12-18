"""M12-2: точка входа обучения = mpk.train + регистрация гибрида (mpk.hybrid.register); общие файлы не меняются.
Аргументы — как у `python -m mpk.train`. Вызывает scripts/m12_2_run.py (обёртка run_all)."""
from mpk.hybrid import register
from mpk.train import main

register()
main()
