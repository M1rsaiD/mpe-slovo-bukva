"""M11 Г: граф и загрузчик для кода SAM-SLR (SL-GCN, github.com/jackyjsy/CVPR21Chal-SLR @ de6c53a6) на 27 узлах МПК.

Код авторов не копируется: Graph — тот же интерфейс, что graph/sign_27.py (их graph.tools.get_spatial_graph), но рёбра —
граф МПК A1 (src/mpk/model.py: graph('a0', far=True), как у нашей SL-GCN в M8); Feeder — их feeders.feeder.Feeder без
изменений, кроме flip_index (их индекс отражения задан для раскладки COCO-WholeBody 27, у нас — раскладка узлов МПК).
Импортируется их main.py по строке конфига (`feeder: mpk27.Feeder`, `graph: mpk27.Graph`); каталог SL-GCN — в sys.path.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mpk.model import graph as mpk_graph  # noqa: E402
from graph import tools  # noqa: E402  (их graph/tools.py)
import feeders.feeder as _feeder  # noqa: E402  (их feeders/feeder.py)

G = mpk_graph("a0", True)
num_node = 27
self_link = [(i, i) for i in range(num_node)]
inward = [tuple(e) for e in G["base"] + G["far"]]  # (ближе к носу, дальше) — как inward_ori_index в sign_27.py
outward = [(j, i) for (i, j) in inward]
neighbor = inward + outward
# узлы МПК: 0 нос, 1–2 радужки (468 ↔ 473), 3–4 плечи, 5–6 локти, 7–16 левая кисть, 17–26 правая (те же номера точек)
FLIP = np.concatenate(([0, 2, 1, 4, 3, 6, 5], np.arange(17, 27), np.arange(7, 17)))
assert sorted(FLIP.tolist()) == list(range(27)) and (FLIP[FLIP] == np.arange(27)).all()
_feeder.flip_index = FLIP
Feeder = _feeder.Feeder


class Graph:
    def __init__(self, labeling_mode='spatial'):
        assert labeling_mode == 'spatial'
        self.A = tools.get_spatial_graph(num_node, self_link, inward, outward)
        self.num_node, self.self_link, self.inward, self.outward, self.neighbor = num_node, self_link, inward, outward, neighbor
