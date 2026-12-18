# splits/ — licence and attribution

The JSON files in this folder are data, not code. They are licensed under the Creative Commons Attribution-ShareAlike
4.0 International licence (CC BY-SA 4.0; full text in `LICENSE` in this folder,
https://creativecommons.org/licenses/by-sa/4.0/legalcode), not under the MIT License of the repository code.
Copyright (c) 2026 the authors of this repository (see the repository `LICENSE`).

## Files derived from Slovo and Bukva

| files | derived from |
|---|---|
| `slovo_p5.json`, `slovo_official.json`, `slovo_official_noev.json`, `slovo_pretrain_all.json` | Slovo |
| `bukva_p5.json`, `bukva_p5_k1.json`, `bukva_p5_k3.json`, `bukva_p5_k4.json`, `bukva_p5_k10.json`, `bukva_official.json`, `bukva_pretrain_all.json`, `do_dokachki/bukva_low10.json`, `do_dokachki/bukva_low30.json` | Bukva |
| `sizes.json` | both (counts of recordings, signers and classes only) |

They contain the public identifiers of recordings (`attachment_id`) and signers (`user_id`) taken from the official
`annotations.csv` of the datasets, grouped by us into folds: the signer-disjoint five-fold protocol (SD-5), the
official splits, the pretraining and the few-shot subsets. No videos, frames, keypoints or annotation text other than
these identifiers are included. Changes made: selection and grouping of identifiers; nothing of the original material
was modified.

- **Slovo**: A. Kapitanov, K. Kvanchiani, A. Nagaev, E. Petrova, "Slovo: Russian Sign Language Dataset", ICVS 2023,
  arXiv:2305.14527; https://github.com/hukenovs/slovo. Licence: "Public license with attribution and conditions
  reserved", https://github.com/hukenovs/slovo/blob/master/license/en_us.pdf.
- **Bukva**: K. Kvanchiani, P. Surovtsev, A. Nagaev, E. Petrova, A. Kapitanov, "Bukva: Russian Sign Language Alphabet",
  2024, arXiv:2410.08675; https://github.com/ai-forever/bukva. Licence: the same "Public license with attribution and
  conditions reserved" (file `license/en_us.pdf` in the repository).

That licence is a reworking of CC BY-SA 4.0. Its Section 3(b) requires adapted material to be shared under a licence
with the same elements or a BY-SA-compatible licence; these files are therefore shared under CC BY-SA 4.0. The datasets
are provided by their licensors as is, without warranties (Section 5 of their licence), and their authors do not
endorse this work.

## UzSL corpus: `uzsl_loso.json`

Leave-one-signer-out folds of the UzSL corpus (our data, CC BY-SA 4.0): ten folds keyed by the signer codes S01–S05,
S07–S09, S11, S12, with 3,404 recordings given by the random codes of the released per-recording results. The fold
`other` (signers S06 and S10, 14 evaluation recordings) is not released, and its recordings are also removed from the train and
val lists of every fold; the field `note` in the file states this. Videos and keypoints of the corpus are not
released.
