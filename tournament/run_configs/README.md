# Run configurations of the tournament

`run_configs.jsonl` has one JSON object per line, one line per tournament run with released per-recording predictions: 1 571 runs. These are all 1 661 tournament runs with predictions except the 90 runs of the fold `other` (signers S06 and S10), which is not released. The 4 runs rejected at export (rows of `manifest.csv` without predictions) have no line here.

## Fields

| field | meaning |
|---|---|
| `dataset`, `model`, `recipe`, `condition` | tournament cell, as in the tournament `manifest.csv` |
| `fold` | `fold1`–`fold5`: SD-5 fold of Slovo or Bukva; `S01`–`S12`: signer code of the test signer of the corpus (UzSL) LOSO fold |
| `seed` | seed index of the run, as in `manifest.csv`: 0–4, or 42–46 for the Sohn port with the authors' recipe |
| `config_from` | source of `config`, see below |
| `config` | training configuration of the run; all keys kept |
| `run_args` | only for `config_from = metrics.json:cfg`: launcher settings of the Sohn port that are not in `cfg` (mode, model selection, initialization, flags) |

`(dataset, model, recipe, condition, fold, seed)` is unique. The same key identifies the line of `manifest.csv` and the predictions file `preds/<dataset>/<model>/<recipe>/<condition>/<fold>/seed<seed>.csv.gz`.

`config_from`:
- `metrics.json:config` (1 121 runs): our training loop (`mpk.train`), and the Sohn port in the shared recipe (`model = Sohn`, `recipe = shared`, `turnir_sohn_shared.py`). This is the config saved by the run; for our training loop it equals the run's `config.yaml`.
- `metrics.json:cfg` (150 runs): the Sohn port with the authors' recipe (`model = Sohn`, `recipe = native`, `m13_train.py`). This is the recipe dictionary `cfg`.
- `train.yaml+test.yaml` (300 runs): the authors' code of SL-GCN (SAM-SLR) and ST-GCN (`recipe = native`). They were launched by `turnir_their.py`, except the single earlier runs on Slovo and Bukva (seed index 0), launched by the M11 scripts. These are the two YAML files of the run, under the keys `train_yaml` and `test_yaml`. Their YAML has no seed. Seed index k sets the authors' fixed seed + 1000·k in all random generators (SAM-SLR: 1, ST-GCN: 0). For k = 0 the generators are unchanged.

## What was removed

- Every string value that is a file or directory path is replaced by `"<path>"`: data caches, split files, initial weights, work directories. The split is given by `dataset` and `fold`. In `condition = transfer` the initial weights come from the pre-training on Slovo + Bukva described in the protocol.
- Internal names of the corpus folds (signers) are replaced by the signer codes `S01`–`S12`. They occur only in `data.fold` and in the SAM-SLR `Experiment_name`.
- Nothing else is changed: all keys, numbers, booleans and the remaining strings are as written by the run.

Not included: weights, data, logs and per-run metrics.

## License

The `train.yaml+test.yaml` entries reproduce configuration files of third-party code. For SL-GCN (SAM-SLR) they are licensed CC BY-NC 4.0, not MIT. For ST-GCN they are licensed BSD-2-Clause. See the third-party notices of the repository.

## Pre-training configurations

`pretrain_configs.jsonl` has one line per pre-training on Slovo + Bukva from which the corpus transfer runs start: 45 lines, five seeds for each of the nine transfer cells (A1, A2, MPK_large; SL-GCN, ST-GCN and Sohn in both recipes). Fields, sources of `config` and masking are those of `run_configs.jsonl`, with `dataset = Slovo+Bukva`, `condition = pretrain` and `fold = all`: the pre-training split `slovo_pretrain_all` + `bukva_pretrain_all` (protocol `TURNIR_prereg.md`, line 14), no UzSL data. Only paths were replaced; no signer names occur.

**Link.** A line of `run_configs.jsonl` with `dataset = UzSL` and `condition = transfer` starts from the line of `pretrain_configs.jsonl` with the same `model`, `recipe` and `seed`. All folds of one transfer seed start from the same pre-training (protocol, lines 14 and 180: the pre-training of seed k for the fine-tuning of seed k). In the transfer line the weights are the masked path in `config.finetune.init_from` (our training loop and Sohn in the shared recipe), `run_args.init.init_from` (Sohn port, authors' recipe) or `config.train_yaml.weights` (authors' code of SL-GCN and ST-GCN, new classifier: `ignore_weights`). No other line of `run_configs.jsonl` starts from saved weights. The one non-transfer line with `train_yaml.weights` (SL-GCN, authors' recipe, Slovo `fold1`, seed 0) resumed its own run after an interruption (`train_yaml.start_epoch` = 16; `code/scripts/m11_samslr/run.py`, lines 88–91). The loaded weights are the checkpoint each pre-training selected: `best.pt` (by `train.select` or `run_args.select`); for SL-GCN the epoch `test_yaml.start_epoch` (selected on the S+B validation); for ST-GCN the last epoch (`num_epoch` = 50).

**Origin.**

| lines | run by |
|---|---|
| A1, seeds 0–2 | earlier pre-training, series M8 (`config.experiment`), reused by the tournament |
| SL-GCN shared, seeds 0–2 | earlier pre-training, series M11P, reused |
| Sohn native, seeds 42–46 | the M13 series of the Sohn port, not the tournament runner (protocol line 209, П20); the M13 chain fine-tunes each corpus seed from the pre-training of that seed (`code/scripts/m13_chain_v4.sh`, line 84) |
| the other 34 | the tournament runner: our loop and the shared recipe (`config.experiment = TURNIR`) — `code/scripts/turnir_train.py`, lines 192–200, from the seed-0 configuration of an earlier pre-training of the same model (lines 41–45); ST-GCN and Sohn in the shared recipe use the SL-GCN or A1 template with the `model` block replaced (lines 197–198); authors' code — `turnir_their.py --ds sb --fold all` (`turnir_train.py`, lines 132–135) |

The 30 lines with `config_from = metrics.json:config` share one training configuration: they differ only in `model`, `seed`, the labels `experiment`/`condition`, `train.compile` (false for SL-GCN and ST-GCN) and in 15 keys added to the code later, which the three M8 lines lack (the runner fills them with the defaults of `code/configs/common.yaml`, `turnir_train.py`, lines 71–76). `config.plan` (seeds 0–2, fold `all` in all 30 lines) is the plan of the earlier series the templates come from, and `config.seeds` of the Sohn port lists the five M13 seeds; the seed of each run is `seed` (equal to `config.seed` or to the seed in the run's `metrics.json`; `mpk.train` takes it from `--seed`, `code/src/mpk/train.py`, line 495).

**Checked** on the unmasked run records (not released), for all transfer runs including the fold `other`: each run's initial weights lie in the pre-training of the line with the same `model`, `recipe` and `seed`, one pre-training per line; for our loop and the shared recipe the sha256 of that `best.pt` equals the sha256 recorded by the fine-tuning when it loaded it (328 runs); for SL-GCN and ST-GCN the loaded file is the one the pre-training selected (110 runs); every loaded file is older than the fine-tuning's `metrics.json` (493 runs); each line's `config` equals its source with only paths replaced.

The `train.yaml+test.yaml` lines are licensed as above: SL-GCN (SAM-SLR) CC BY-NC 4.0, ST-GCN BSD-2-Clause.
