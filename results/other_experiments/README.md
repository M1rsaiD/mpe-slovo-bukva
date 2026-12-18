# results/other_experiments/ — predictions of the experiments outside the tournament

Per-recording test predictions of every experiment of the article outside the tournament: Slovo and Bukva, the
official Slovo split, the corpus (LOSO), the external tests N01 and N02, the pilot and the robustness runs. These are
the files the analysis script (`analysis/analyze.py`) reads to compute the numbers of the tables. Record codes and class
indices are the same as in `../records.csv.gz` and `../classes/` (see `../README.md`). The other files of the same
export that the script reads — the label check, the cost measurements and the keypoint statistics — are in
`label_review/`, `cost/` and `qc/`, the LOSO budgets in `budgets/` (last section).

Left out: the runs on asl-signs (series M11B), the corpus fold `other` (18 runs) and validation predictions.
Probabilities are not stored for these runs, except `p_pred` of the seven video models of M11.

## Files

- `manifest.csv` — one row per run (2 705 rows, 2 700 with files). Columns: `group`, `series`, `condition`, `dataset`
  (empty in some series), `protocol` (name of the split or protocol), `fold`, `seed`, `recipe`,
  `init`, `window_T`; `git_commit_model`, `git_commit_series`, `dirty` — commits of the private development
  repositories; `path` — folder of the run, relative to this folder; `n_test`, `top1`, `top5` — fractions;
  `note` — as in the source export, in Russian; `space` — record space and class dictionary of the run (added for this
  release; join `predictions.csv.gz` with `../records.csv.gz` on (`space`, `rec`)). Rows without `path` describe runs
  without test output.
- `<series>/<condition>/<fold>/seed<k>/predictions.csv.gz` — `rec`, `true`, `pred1`…`pred5` (class indices),
  `correct` (`pred1 == true`); M11 video models add `n_frames`, `p_pred`; EXT_N01 adds `in_head` (the true class is
  in the model's class list).
- `<series>/<condition>/<fold>/seed<k>/metrics.json` — metrics and the full configuration written by the training code.
- `labels.json` — the class list (head) of a model: one per condition, or one per run where the head depends on the
  fold (UZ_step1b A and B). Class names as in `../classes/<space>.json`.

Fold names: Slovo, Bukva — `fold1`…`fold5`, or `main` / `official` for runs on a single split (official Slovo split,
low-resource Bukva splits);
corpus — the test signer S01–S12; pilot — `test002` (= S11), `test003` (= S12); external tests — `all` (one model
trained on the whole corpus).

## Series and the tables of the article

Numbers are computed by `analysis/analyze.py` (section of its `numbers.json` in brackets); table numbers as in the
article.

| series | experiment | used for |
|---|---|---|
| M3, M7 (A1), M8, M11, M11G2, M11G3, M12 (M12-1), E1F, M1 (A0) | Slovo and Bukva, protocol P (5 folds) | Table 3 (`rsl`) |
| M9, M1, M7, M11 | official Slovo split, keypoint and video models | Table 4 (`official_slovo`) |
| UZ_step1, UZ_step1b, UZ_modelV, UZ_M12_slgcn | corpus, LOSO over 10 signers | Table 5 (`loso`) |
| EXT_N01, EXT_IMO (= N02) | external tests | Table 6 (`external`) |
| M9_7, M11P | pilot, LOSO over 2 participants | Table 7 (`pilot`) |
| M9_4 | robustness | Table 8 (`robustness`) |
| M6, M1 | few-shot Bukva | supplementary (`fewshot_bukva`) |
| M1; M12, M12_2, M11 | A0 baseline of the ablations; hybrid and released-code comparisons | `ablations_A0`; `m12_asl` (its asl-signs part used M11B, not released) |
| M4, M5 | M4: low-resource Bukva, Slovo input ablations; M5: Slovo model size and window | Table S1 (`ablations_A0`, with M1, M3, M7) |

The tournament (Tables 9, 10, S14) is in `../tournament/`.

## Label check, cost, keypoint statistics and budgets (Tables S7, S10–S13, Fig. 4)

Further files of the same export: those read by the sections `label_review`, `cost` and `qc` of `analysis/analyze.py`,
and the budget file. Each folder has a `BLOBS.tsv` (columns as in `tournament/BLOBS.tsv`) with the source, git blob id
and sha256 of every file. Sources: the development tree at d448446 (`osnovnaya_model`, as in `tournament/code/`) or the
export in the authors' internal exchange repository (not released).

| folder | contents | article (section of `numbers.json`) |
|---|---|---|
| `label_review/` | `label_review_pairs.csv` — the 300 reviewed evaluation recordings, 30 per LOSO signer: `rec` (code in `../records.csv.gz`, space `uzsl`), `signer`, `channel_code` (source code; `P` — pilot), `gloss` (the class of the recording), `verdict` (`same`, `different`, `unsure`), `has_reference_v1` (N02 = imo-ishora.uz has a reference video of the gloss; these 113 pairs give the accuracy), `has_reference_v1v2` (the same after a second matching against the dictionary, 114; not used), `answer_time_utc` | Table S7 (`label_review`) |
| `cost/` | `m8_cost.json` (keypoint models of Table 3), `m11_cost.json` (MPE-A1, MPE-A2, larger MPE, MViTv2-S), `m11_g2_cost.json`, `m11_g3_cost.json` (released SL-GCN and ST-GCN at 32 frames and at their authors' windows, MPE-A1 at 150 frames), `onnx_runtime.csv`, `onnx_sizes.csv`, `m11b_tflite.csv` (TensorFlow Lite exports of the asl-signs models of series M11B: size, latency and argmax agreement over 1 051 asl-signs recordings — aggregates only); the `*_force.json` files (`m11_g2`, `m11_g3` and the hybrid `m12_2`, `m12_2n`) were measured with `--force` on a busy machine: parameters and GFLOPs hold, the latencies are not used | Fig. 4 (GFLOPs axis), Tables S10–S12 (`cost`) |
| `qc/` | `uzsl_corpus_present.csv.gz` — one row per corpus recording: `rec`, `signer`, `in_step1_rule` (1 — in the evaluation set), `n_frames`, shares of frames with pose, left hand, right hand, face, any hand and both hands (MediaPipe presence flags); `*_qc_summary.json` — keypoint quality summaries of Slovo, Bukva, the pilot and N02 (hand detection rates, Section 3.5) | Table S13, Section 3.5 (`qc`) |
| `budgets/` | `M7_budgets.json` — training budgets in epochs from the Bukva k = 4 runs of series M7, read by `loso.py` to fix the LOSO budgets in advance; the same blob as `experiments/code/reports/M7_budgets.json` | Table 5; not read by `analyze.py` |

Changes against the export (all other files are byte-for-byte copies):

- `label_review/label_review_pairs.csv`: `record_id` replaced by `rec`.
- `qc/uzsl_corpus_present.csv.gz`: `record_id` replaced by `rec`; the 21 corpus recordings of S06 and S10 removed (14
  of them are in the evaluation set, where they form fold `other`, among them the 3 recordings of pilot participant
  001; the other 7 are recordings of S06 outside it). The 3 404 evaluation recordings carry their codes of
  `../records.csv.gz`; the other 2 568 rows (outside the evaluation set, in no other file) have an empty `rec`.
  Table S13 was computed over all 5 993 recordings; on the 5 972 released rows `analyze.py` gives the same table except
  the count, the median share of frames with the left hand (0.979 instead of 0.980) and the first quartile of the share
  with both hands (0.635 instead of 0.638).
- `qc/uzsign_pilot_qc_summary.json`: the per-participant list `signers` removed (with the overall values it would give
  those of participant 001); the overall section over all 322 pilot recordings is unchanged (hand detection rate 94.3 %).

Not released from the export: its internal documents on the corpus (`docs/CORPUS_CONSTRUCTION.md` describes the corpus
and gives the numbers of the label check in section 9), the label-normalisation table of N02 (replaced by the column
`n02_label_match` of `../records.csv.gz`) and the per-clip keypoint tables of Slovo, Bukva and the pilot (not read by
`analyze.py`).

Check (from the repository root):

    for f in results/other_experiments/*/BLOBS.tsv; do tail -n +2 "$f" | while IFS=$'\t' read -r p _ _ _ b s _; do
      [ "$(git hash-object "$p")" = "$b" ] && echo "$s  $p" | sha256sum -c --quiet || echo "MISMATCH $p"; done; done
