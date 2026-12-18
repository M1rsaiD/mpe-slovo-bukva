# Data notices: Slovo and Bukva

The data files in `results/` and `splits/` are shared under CC BY-SA 4.0 (`data/LICENSE`). Some of them are derived
from two public datasets:

- **Slovo**: A. Kapitanov, K. Kvanchiani, A. Nagaev, E. Petrova, "Slovo: Russian Sign Language Dataset", ICVS 2023,
  arXiv:2305.14527; https://github.com/hukenovs/slovo. Licence: "Public license with attribution and conditions
  reserved", https://github.com/hukenovs/slovo/blob/master/license/en_us.pdf.
- **Bukva**: K. Kvanchiani, P. Surovtsev, A. Nagaev, E. Petrova, A. Kapitanov, "Bukva: Russian Sign Language Alphabet",
  2024, arXiv:2410.08675; https://github.com/ai-forever/bukva. Licence: the same "Public license with attribution and
  conditions reserved" (file `license/en_us.pdf` in the repository).

That licence is not a Creative Commons licence but a reworking of CC BY-SA 4.0. Its Section 3(b) requires adapted
material to be shared under a licence with the same elements or a BY-SA-compatible licence, so the derived files are
shared under CC BY-SA 4.0. The datasets are provided by their licensors as is, without warranties (Section 5 of their
licence), and their authors do not endorse this work.

## What is used and what was changed

Taken from the official `annotations.csv` of the datasets, unchanged:

- the recording identifiers `attachment_id`;
- the signer identifiers `user_id`;
- the class labels `text`; in `results/classes/slovo.json` and `bukva.json` they are sorted, and the position in the
  list is the class index.

Added by us:

- the grouping of recordings into folds and subsets;
- class indices;
- the outputs of our models on the test recordings: predicted classes, probabilities, correctness, run metrics and
  configurations.

No videos, frames or keypoints of Slovo or Bukva are included.

## Derived files

| files | derived from |
|---|---|
| `splits/slovo_*.json`; `splits/bukva_*.json`, `splits/do_dokachki/bukva_*.json`; `splits/sizes.json` | Slovo; Bukva; both (see `splits/NOTICE.md`) |
| `results/classes/slovo.json`, `results/classes/bukva.json` | Slovo, Bukva |
| `results/records.csv.gz` — rows with `space` = `slovo` or `bukva` | Slovo, Bukva |
| `results/tournament/preds/Slovo/`, `preds/Bukva/`, `vectors/summary/Slovo/`, `vectors/summary/Bukva/`; their rows in `manifest.csv` and `vectors/index.csv`; `signer_order` of Slovo and Bukva in `bootstrap.json` | Slovo, Bukva |
| `results/other_experiments/` — runs with `space` = `slovo` or `bukva` in `manifest.csv` (`predictions.csv.gz`, `metrics.json`, `labels.json`) | Slovo, Bukva |

The other data files describe our own data: the UzSL corpus, the UZSign.AI pilot and the external tests N01 and N02.
For N02 (the online dictionary imo-ishora.uz) only per-recording results under random record codes and the class names
are released, without media and without identifiers or links of its videos.
