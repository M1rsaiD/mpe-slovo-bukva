# experiments/ — configurations and code of the experiments outside the tournament

The configurations and the code of the article's experiments that are neither in the original release (`configs/`,
`scripts/` at the repository root: E1F, M1–M9) nor in the tournament record (`tournament/`): the released ST-GCN and
SL-GCN on Slovo and Bukva, the hybrid, the official Slovo split, the ASL experiment, the cost measurements, the
LOSO experiments on the UzSL corpus and the experiments on the pilot recordings.

## Rule: byte-for-byte copies, one mask

Every file is a byte-for-byte copy of `git show <commit>:<path>` in the development repositories: 157 files from the
development tree at commit d448446 (the same snapshot as `tournament/code/`; for every file the blob is also the one of
the last commit that changed it and of the current head), 2 files from the repository of the corpus experiments and
1 file of the E1 package (commit dd95df2, as `tournament/uzsign_e1/`). `BLOBS.tsv` (same columns as
`tournament/BLOBS.tsv`) gives for each file the source, the git blob id and the sha256. One file is masked:
`uzsign_e1/src/uzsign_e1/eval_mvit.py`, line 24 (home path → `~/`; the number of lines is unchanged; the original blob
and sha256 are in `BLOBS.tsv`). Comments and messages are in Russian and the paths are those of the lab PC, as in
`tournament/`. Check:

    tail -n +2 experiments/BLOBS.tsv | while IFS=$'\t' read -r p _ _ _ b s _; do
      [ "$(git hash-object "$p")" = "$b" ] && echo "$s  $p" | sha256sum -c --quiet || echo "MISMATCH $p"; done

## Layout

`code/` mirrors the development tree and adds no file that `tournament/code/` already has: copying `code/` over
`tournament/code/` gives the development tree at d448446 with the files these experiments use. The shared config
`configs/common.yaml`, the model configs `configs/models/slgcn_orig.yaml` and `stgcn_orig.yaml`, the model code
`src/mpk/` (including `asl_graph.py`, `hybrid.py`, `hybrid_narrow.py`, `baselines.py`) and the SL-GCN/ST-GCN adapters
`scripts/m11_samslr/`, `scripts/m11_stgcn/` are therefore only in `tournament/code/` (same blobs). Configs refer to their base by relative
path (`base: ../a0.yaml`, `base: ../models/slgcn_orig.yaml`) and to splits and caches relative to the tree root
(`splits/` of the repository root; the keypoint caches `cache/*.npz` are not released).

| article | files |
|---|---|
| Table 3: released ST-GCN and SL-GCN under the shared recipe; MPE-A1 under the SL-GCN recipe | `code/configs/M11G3/g3_slovo_stgcn_orig_mpkrec.yaml`, `code/configs/M11G2/g2_slovo_slgcn_orig_mpkrec.yaml`, `code/configs/M11G2/g2_slovo_a1_samslr.yaml`; Bukva: `code/configs/M12/m12_1_bukva_{stgcn,slgcn}_orig_A3.yaml`; runner `code/scripts/run_all.py` (the root `scripts/run_all.py` is the earlier version without these series). The authors' recipes run through `tournament/code/scripts/m11_samslr/` and `m11_stgcn/` |
| Section 6.2: our six-channel input in the released networks | `code/configs/M12/m12_1_*_B6.yaml` (against `*_A3` and the two Slovo configs above) |
| Section 6.2: hybrid (SL-GCN blocks + part tokens + Conformer) | `code/configs/M12_2/*.yaml` (13), `code/configs/models/slgcn_hybrid.yaml`, `slgcn_hybrid_narrow.yaml`; entry points `code/scripts/m12_2_train.py`, `m12_2n_train.py`; runners `m12_2_run.py`, `m12_2n_run.py` |
| Fig. 4, Section 6.1: cost | `code/scripts/m11_cost.py`, `m11_g2_cost.py`, `m11_g3_cost.py`, `onnx_runtime_cost.py`, `m12_2_cost.py`, `m12_2n_cost.py` (the root `scripts/m8_cost.py` and `tournament/code/scripts/{m13,turnir}_cost.py` measure the other models) |
| Table 4: official Slovo split | `code/configs/M11/slovo_official_a2.yaml`, `slovo_official_a1_big.yaml`; video models of the Slovo authors: `code/scripts/m11_slovo_video.py`, which takes their class list from `uzsign_e1/src/uzsign_e1/eval_mvit.py` (the earlier evaluation of their MViTv2-S model, E1.2) |
| Section 6.2: ASL dataset (Google ISLR); Section 6.7: TensorFlow Lite | `code/configs/M11B/*.yaml` (6); cache `code/scripts/build_asl_cache.py`; folds `code/scripts/m11b_prepare.py`; order of runs `m11b_chain.sh`; export and check `m11b_export.sh`, `m11b_export.py`, `m11b_tflite.py` |
| Table 5, Fig. 6: LOSO on the UzSL corpus (MPE-A1, from scratch, SL-GCN) | `uzsign_ai_v2/scripts/loso.py`, `loso_slgcn.py`; the configs they read: `code/configs/M8/m83_pilot_all_sb_ft_a1@test002.yaml` (fine-tuning recipe; the scripts replace its data, budget and fold), `code/configs/M7/pilot_all_scratch_a_ema@test002.yaml` (recipe from scratch), `code/configs/M11P/pilot_all_sb_ft_slgcn_orig@test002.yaml` (SL-GCN model); the pretraining configs whose checkpoints they load: `code/configs/M8/m83_pretrain_sb_a1.yaml` (MPE-A1 on Slovo + Bukva), `code/configs/M11P/pretrain_sb_slgcn_orig.yaml` (SL-GCN); budgets `code/reports/M7_budgets.json`; fold lists `splits/uzsl_loso.json` (signer codes and random record codes; the scripts themselves read the uncoded internal list) |
| Table 7, Fig. 7b, Table S8: pilot, budgets fixed in advance | `code/configs/M9_7/*.yaml` (54: MPE-A1 and MPE-A2, 27 conditions × 2 test participants), `code/configs/M11P/pilot_*.yaml` (18: SL-GCN, 9 conditions × 2); the pretraining whose checkpoints they load: `code/configs/M9/pretrain_slovo_a1.yaml`, `pretrain_bukva_a1.yaml`, `pretrain_slovo_bukva_a2.yaml`, `code/configs/M8/m83_pretrain_sb_a1.yaml`, `code/configs/M11P/pretrain_sb_slgcn_orig.yaml` |
| Fig. 8: validation on the training participants against the test participant | `code/configs/M6/pilot_*.yaml` (the 23 conditions of the first pilot experiments, MPE-A0) and their pretraining `code/configs/M6/pretrain_{slovo,bukva,slovo_bukva}.yaml` (the same values as the root `configs/M6/pretrain_*.yaml`, which have English comments); the results of these pilot runs are not in `results/` |

`code/configs/a0.yaml` is the MPE base config of the development tree (the root `configs/a0.yaml` has the same values
with English comments). On the lab PC `uzsign_ai_v2/` lies next to the development tree (`ROOT.parent / "osnovnaya_model"`
in `loso.py`), as `uzsign_e1/` does in `tournament/`. `uzsign_e1/` here adds `eval_mvit.py` to `tournament/uzsign_e1/`
(`m11_slovo_video.py` imports it from `ROOT.parent / "uzsign_e1" / "src"`; the package's `__init__.py` is in
`tournament/uzsign_e1/`, and the import also works without it), and `tournament/uzsign_ai_v2/src/uzv2/` completes
`uzsign_ai_v2/`: copying `experiments/` over `tournament/` gives the layout of the lab PC.

The pilot configs run with `code/scripts/run_all.py` (`--jobs 1 --jobs-small 3`, as in its header) and `--only M6`;
`--only M8 --match m83_pretrain_sb_a1`, then `--only M9 M9_7`; `--only M11P`. Within a series the runs without
`init_from` (the pretraining) go first, then the runs that load their checkpoints. Every released pilot
config matches the `config` field of the `metrics.json` of each of its runs (147 runs of M6, 9 of M9, 162 of M9_7,
57 of M11P; every key of the file except `base` and `data.fold`).

## Not included

- the fold lists of the ASL dataset (`splits/asl_signs_cv5.json`, `asl_signs_final.json`): not redistributed under
  the competition rules; `m11b_prepare.py` regenerates them from the competition files after `build_asl_cache.py`
  (`mpk.data.signer_folds`, seed 0) and stops if a stored list differs;
- the pilot fold lists `splits/pilot_loso.json`, `pilot_loso_k1.json`, `pilot_loso_k2.json` read by the pilot configs:
  their training parts contain recordings of participant 001, which are not released; the test participant of each
  released pilot recording is the column `fold` of `results/records.csv.gz` (`test002`, `test003`);
- `scripts/m11b_ref/`: three TensorFlow r2.9 source files (Apache-2.0) that `m11b_tflite.py` reads for the operator
  versions; they are in the TensorFlow repository at r2.9;
- the config generators (`scripts/make_configs.py`, `m12_2_configs.py`, `m12_2n_configs.py`): the generated configs are
  released;
- data: keypoint caches, run folders, weights, videos, the asl-signs data.

## Licences

Code and configs: MIT (repository `LICENSE`), except `code/configs/M11G2/g2_slovo_a1_samslr.yaml` (MPE-A1 with the
SL-GCN training recipe of SAM-SLR: CC BY-NC 4.0, academic research use only) and
`uzsign_e1/src/uzsign_e1/eval_mvit.py` (contains the class list of Slovo: CC BY-SA 4.0). Third-party code and its
notices: `THIRD_PARTY_NOTICES.md` at the repository root (sections 5–7).
