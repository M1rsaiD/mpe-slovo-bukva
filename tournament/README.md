# tournament/ — record of the pre-registered tournament

This folder is the record of what was registered and what ran: the frozen protocol, the code that produced the
tournament tables, and the decision files of the Sohn/UzSohn stages. The tables themselves are recomputed from the
released per-recording results by `analysis/turnir.py`.

| folder | contents |
|---|---|
| `protocol/` | frozen protocol `TURNIR_prereg.md` (in Russian; frozen at development commit 64983fb, 4 Dec 2026) and its post-freeze notes `TURNIR_posle_zamorozki.md` (last change 16 Dec 2026, commit 6c79179); freeze inventory `TURNIR_freeze_opis.md` (run folders and sha256 of the 1 654 prediction files the tables are computed from); pre-registration of the Sohn port `M13_sohn_prereg.md`, its fidelity check `m13_port_check.json` and reference curve `m13_sohn_ref_curve.json` (from the authors' notebook, MIT); pre-registration of UzSohn `UZSOHN_prereg.md` with amendments 1–2 and the reports of stages 1–2 |
| `code/` | the development tree at commit d448446 (5 Dec 2026; the `source` column of the official summary reads `@d448446`): evaluation stand `scripts/turnir_eval.py`, runners `turnir_{their,train,cost,sohn_shared}.py`, chains `turnir_e1_chain.sh`/`turnir_e2_chain.sh`, Sohn port `src/mpk/sohn.py` and `scripts/m13_*`, UzSohn selection `scripts/uzsohn_*`, SL-GCN/ST-GCN adapters `scripts/m11_samslr/`, `scripts/m11_stgcn/`, `src/mpk/`, `configs/common.yaml`, `configs/models/*_orig.yaml` |
| `uzsign_e1/` | five files of the earlier E1 package (commit dd95df2), imported by `src/mpk`; on the lab PC it lies next to the development tree (`../uzsign_e1/src`), so it is placed next to `code/` |
| `uzsign_ai_v2/` | `src/uzv2/cache.py` and the empty `src/uzv2/__init__.py` of the repository of the corpus experiments (commits 451f2d6 and 7e06038, the last ones that changed them), imported by `code/scripts/m13_build.py` (corpus branch, from `ROOT.parent / "uzsign_ai_v2/src"`) and `code/scripts/uzsohn_pose_check.py`; placed next to `code/` for the same reason. Not released: the package's other module `codes.py`, which reads the private table of names and codes `uzsign_ai_v2/data/signer_codes.local.json` (`m13_train.py` and `uzsohn_sel.py` read that table directly); of the modules that some scripts import from `uzsign_ai_v2/scripts/`, only `loso.py` is released (`experiments/uzsign_ai_v2/scripts/`), not `alluz.py`, `alluz_x10.py`, `uzsohn_stage1_cpu.py` |
| `decisions/` | the 8 E2 decisions `decide_e2_*.json` (none accepted; threshold 1.0082) and the 5 UzSohn stage decisions on ALL-UZ `decide_uzsohn_sel_alluz_in_*.json` (none accepted) |
| `tests_internal/` | development tests at d448446; they need the development history, `runs/` and the data, so they do not run here (`conftest.py` keeps pytest from collecting them) |
| `run_configs/` | configurations of the tournament runs and of the 45 Slovo + Bukva pre-trainings the transfer runs start from (built separately, not listed in `BLOBS.tsv`) |

## Rule: byte-for-byte, except masks

Every file is a byte-for-byte copy of `git show <commit>:<path>` in the development repository; the decision files are
copies of files of its untracked `runs/` folder (`source_commit` = `-` in `BLOBS.tsv`). Nothing is translated or
reformatted: comments and documents are in Russian, paths are those of the lab PC, and the code does not run outside it
(it needs the private keypoint caches, `runs/` and the development history; the stand commands `check`, `summary` and
`e3` stop at the freeze gate). Only the stand's self-test runs here (synthetic data; numpy, scipy):

    python tournament/code/scripts/turnir_eval.py --selftest

References such as «к1 0059» or «OBMEN» point to the internal correspondence of the authors with the methodological
consultants к1–к3 (see the AI-use declaration of the article); it is not released.

Exceptions: 12 files are masked. Only the listed tokens on the listed lines are replaced and the number of lines is
unchanged, so line references such as `8603d29:16` stay valid. Full hashes and line lists are in `BLOBS.tsv`.

| file | lines | replaced | original blob / sha256 |
|---|---|---|---|
| `protocol/TURNIR_prereg.md` | 1545 | home path → `~/` | 8603d29 / 90faef8e… |
| `protocol/TURNIR_freeze_opis.md` | 1 789 lines of sections 1 and 4 | internal corpus fold names → signer codes S01–S12 (`other` unchanged); all 1 654 npz sha256 unchanged | 2467abf / 654fa37a… |
| `protocol/M13_sohn_prereg.md` | 78 | five asl-signs participant ids → `<asl_pid>` | abeec28 / 961e2198… |
| `protocol/UZSOHN_prereg_popravka2.md` | 358, 361, 364 | home path → `~/` | 2104233 / 7ebb36ac… |
| `code/scripts/turnir_eval.py` | 44–45 | internal corpus fold names → signer codes, same order | 60191b6 / 74d0642d… |
| `code/scripts/m13_train.py` | 65 | five asl-signs participant ids → `<asl_pid>` | 5f83fec / 9a413917… |
| `decisions/decide_uzsohn_sel_alluz_in_*.json` (5) | 13–22 | keys of `per_vk` (fold names) → signer codes | see `BLOBS.tsv` |
| `uzsign_ai_v2/src/uzv2/cache.py` | 27 | folder names of three deferred external sources in `HELDOUT_DIRS`: two channel folders → channel codes `C15`, `C17`; the folder of N01 → `heldout_N01` | 53859d3 / 45699253… |

- `turnir_eval.py`: the values of `FOLDS["UzSL"]` are used only through `len()` (line 211); the signer of a corpus run
  comes from its config or run folder. The masked stand, run on the original inputs, printed `pairs.md` and `e3.md`
  byte-identical to the official tables.
- `m13_train.py:65` (`ASL_FOLD0`) is used only by the fold option `sohn0`; the reported E0 check used folds pf1–pf5
  (amendment 2; its result is `results/sohn_e0/m13_e0_check.json`). The asl-signs ids are not redistributed under the competition rules; the set is the lexicographically
  first five-signer set giving 23 866 validation records (lines 62–64) and is regenerated from the competition metadata.
- The source of the external test set N02 is named in the article, so lines naming it are not masked.
- `cache.py:27`: `assert_not_heldout` (lines 35–39) rejects the listed folders and, independently of the list, every
  folder whose name starts with `heldout_`. All three original names start with it, so the masked copy still rejects
  the original folders, and it rejects the three masked names as well (checked by importing the copy).

## How to verify

    python tournament/verify_blobs.py

checks every file listed in `BLOBS.tsv`: its git blob id (= `git hash-object`) and sha256; byte-for-byte copies must also
equal the source blob `orig_blob`; files not listed are reported. Blobs cited by the frozen protocol can therefore be
checked directly, e.g. `git hash-object tournament/code/scripts/turnir_e2_chain.sh` → 53a0988…; the same holds for
`turnir_e1_chain.sh` f514084, `m13_chain_v4.sh` 7dd40f7, `m13_tables.py` c642a39, `src/mpk/sohn.py` 7f1ac1f and
`src/mpk/data.py` bbaae45. Of the eight files of the group 3 code list, seven are byte-for-byte here; `m13_train.py`
(5f83fec) is masked. For masked files the original blob and sha256 are given, so the originals can be matched by
anyone who holds them.

## Licences

Code: MIT (repository `LICENSE`), except files derived from SL-GCN (SAM-SLR, CC BY-NC 4.0): `code/scripts/m11_samslr/`
(`train_joint_mpk.yaml`, `mpk27.py`), `code/src/mpk/hybrid.py` (`their_maps`, lines 92–99) and the SAM-SLR entries of
`run_configs/run_configs.jsonl` and `run_configs/pretrain_configs.jsonl`. Third-party notices
(Sohn notebook and tf-utils, MIT; ST-GCN, BSD-2; SL-GCN) — `THIRD_PARTY_NOTICES` at the repository root.

## Note on the label check

The frozen protocol and the stand print «корпус — предварительно до проверки меток» (corpus results preliminary until
the label check). The label check had been completed on 5 Nov 2026, before the freeze (`docs/CORPUS_CONSTRUCTION.md`,
section 9); the phrase was not updated in the frozen files, which are kept as they were.
