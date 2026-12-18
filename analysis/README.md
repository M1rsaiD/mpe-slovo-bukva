# analysis/ — the numbers of the article from the released results

Two scripts recompute every number of the article from `results/` (see `results/README.md`).
Tested with Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18, matplotlib 3.11.

```
python3 -I analysis/analyze.py results out
python3 -I analysis/turnir.py  results/tournament results/tournament/stand out
```

| script | reads | writes | article |
|---|---|---|---|
| `analyze.py` | `results/records.csv.gz`, `results/classes/`, `results/other_experiments/` (manifest, predictions, `labels.json`, `metrics.json`, `label_review/`, `cost/`, `qc/`) | `out/numbers.json`, `out/tables/*.md`, `out/figures/` | Tables 1–8, Figs. 4–6, Supplementary Tables S1–S13 |
| `turnir.py` | `results/tournament/vectors/summary/`, `bootstrap.json`, `stand/turnir_summary.csv`, `stand/pairs.md` | `out/turnir.json` | Tables 9, 10, S14 and the tournament numbers of Sections 4.4, 6.8 |

## Conventions

- **Main numbers** are macro-averages over test signers (Slovo, Bukva: per-signer means over seeds; corpus: LOSO,
  ten signers; the fold `other` is excluded everywhere).
- **Intervals** come from a bootstrap over signers with the seeds and replicate counts given in the scripts.
  - `analyze.py`: 2,000 replicates; 10,000 for the corpus.
  - `turnir.py`: `bootstrap.json`; 20,000 replicates for the main pairs at the 99.875% level.
- **"Signers better / worse"** are exact counts: an exact tie is neither.
  - The frozen evaluation code counts some exact ties as losses (`TURNIR_posle_zamorozki.md`, section 2).
  - `turnir.py` gives the exact counts.
- **Self-check.** `turnir.py` asserts that its main pairs, the E3 comparison and the P30 row reproduce the stand's
  `pairs.md` digit for digit.
- **Port shift.** For every comparison of the port of Sohn's model with another model, `turnir.py` also gives the
  comparison with the port raised by its fidelity shortfall of 2.71 points (P18).

## Not reproducible from the release

- `numbers.json` → `m12_asl` → `M11-B asl-signs` (the asl-signs part of the hybrid comparison, Supplementary): the
  asl-signs runs are not released under the competition rules.
- Supplementary Table S13 (keypoint availability in the corpus) was computed on all 5,993 recordings; the 21 corpus
  recordings of signers S06 and S10 are not released (14 of them are in the evaluation set, where they form fold
  `other`; the other 7 are recordings of S06 outside it), so the recomputed table has 5,972 rows and its means differ in
  the fourth decimal (medians are the same).
- Validation predictions are not released. The tournament's mixed ensembles were chosen on them; their test results
  are in `results/tournament/vectors/`.
