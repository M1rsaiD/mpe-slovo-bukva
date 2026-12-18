"""M11-Г3: окружение для оригинального кода ST-GCN (Yan et al., AAAI 2018; github.com/yysijie/st-gcn @ 221c0e15,
клон ~/uzsign/external/st-gcn, не копируется) на 27 узлах МПК. Импорт этого модуля:
1) кладёт их каталог и их torchlight в sys.path (у них — `python setup.py install`);
2) подменяет снаружи модули, которые их код импортирует, но на нашем пути не использует: h5py (только IO.save_h5) и
   torchvision (feeder.py: `from torchvision import datasets, transforms` — не используются); в окружении их нет;
3) добавляет раскладку графа 'mpk27' в их net.utils.graph.Graph.get_edge (остальные раскладки — их код без изменений):
   рёбра — граф МПК A1 с дальними рёбрами (src/mpk/model.py: graph('a0', far=True), как в Г/Г2 и у нашей ST-GCN M8),
   центр разбиения 'spatial' — нос (узел 0; у них для openpose — шея, которой среди 27 узлов МПК нет).
"""
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STGCN = Path.home() / "uzsign/external/st-gcn"
for d in (ROOT / "src", STGCN / "torchlight", STGCN):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
for name in ("h5py", "torchvision"):
    if name not in sys.modules:
        m = types.ModuleType(name)
        m.datasets = m.transforms = types.ModuleType(name + ".stub")
        sys.modules[name] = m

from mpk.model import graph as mpk_graph  # noqa: E402
import net.utils.graph as _g  # noqa: E402  (их код)

G = mpk_graph("a0", True)
NUM_NODE = 27
EDGES = [tuple(e) for e in G["base"] + G["far"]]
_orig_get_edge = _g.Graph.get_edge


def _get_edge(self, layout):
    if layout != "mpk27":
        return _orig_get_edge(self, layout)
    self.num_node = NUM_NODE
    self.edge = [(i, i) for i in range(NUM_NODE)] + EDGES
    self.center = 0


_g.Graph.get_edge = _get_edge
