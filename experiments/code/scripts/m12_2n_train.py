"""M12-2 (поправка 0052): точка входа обучения = mpk.train + регистрация гибрида и узкого гибрида (mpk.hybrid_narrow)."""
from mpk.hybrid_narrow import register
from mpk.train import main

register()
main()
