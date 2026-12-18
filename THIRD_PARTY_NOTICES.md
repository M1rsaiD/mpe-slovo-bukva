# Third-party notices

The code of this repository is released under the MIT License (`LICENSE`); the data files derived from Slovo, Bukva and
the UzSL corpus are released under CC BY-SA 4.0 (see section 6). This file lists the third-party works that the code
ports, adapts or follows, with their licences. The third-party repositories themselves are not redistributed: the
wrappers load the released ST-GCN and SL-GCN code from clones of the authors' repositories, and the Sohn notebook is
read from a clone; the files of this repository that adapt parts of them are listed below. Paths are relative to the
repository root.

## 1. Sohn (2023): first-place solution of the Google Isolated Sign Language Recognition competition — MIT

- Source: https://github.com/hoyso48/Google---Isolated-Sign-Language-Recognition-1st-place-solution, commit
  1ed5528244812a6e3d8fe2ad6d8b629aa6546dcc (notebook `ISLR_1st_place_Hoyeol_Sohn.ipynb`).
- Used in: `tournament/code/src/mpk/sohn.py` (PyTorch port of the model, the preprocessing and the training recipe;
  the notebook cells are cited as [cN]), `tournament/code/scripts/m13_train.py` (training of the port),
  `tournament/code/scripts/m13_tf_check.py` (runs notebook cells from a local clone for the fidelity check; the notebook
  is not copied), `tournament/protocol/m13_sohn_ref_curve.json` (reference curve taken from the saved output of the
  notebook).

```
MIT License

Copyright (c) 2023 hoyso48

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 2. tf-utils (2022) — MIT

- Source: https://github.com/hoyso48/tf-utils, commit 85b8d5ff93996b1d6b14ab77e4dc60f960de103e.
- Used in: `tournament/code/src/mpk/sohn.py` — the OneCycleLR schedule and AWP (adversarial weight perturbation),
  ported to PyTorch.

```
MIT License

Copyright (c) 2022 hoyso48

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 3. TensorFlow Addons — behaviour reproduced, no code included

The Sohn recipe uses `tfa.optimizers.RectifiedAdam` wrapped in `tfa.optimizers.Lookahead` (TensorFlow Addons, Apache
License 2.0). `tournament/code/src/mpk/sohn.py` (class `RAdamLookahead`, from line 763) is our own PyTorch
implementation of their behaviour; no TensorFlow Addons code is included.

## 4. ST-GCN — BSD 2-Clause

- Source: https://github.com/yysijie/st-gcn, commit 221c0e152054b8da593774c0d483e59befdb9061 (S. Yan, Y. Xiong,
  D. Lin, "Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition", AAAI 2018).
- Not redistributed: `tournament/code/src/mpk/baselines.py` (`STGCNOrig`) and `tournament/code/scripts/m11_stgcn/`
  import it from a clone at run time.
- Files derived from it, to which the notice below applies (the files themselves are byte-for-byte copies of the
  development tree and carry no header):
  - `tournament/code/scripts/m11_stgcn/run.py` — `REC4GPU.train` (from line 46) follows `processor/recognition.py`
    (lines 78–108) of ST-GCN;
  - `tournament/code/scripts/m11_stgcn/train_kinetics_mpk.yaml` — adapted from
    `config/st_gcn/kinetics-skeleton/train.yaml` (changed only what depends on the data and hardware: data paths,
    number of classes, graph layout, device).

```
Copyright (c) 2018, Multimedia Laboratary, The Chinese University of Hong Kong
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## 5. SAM-SLR (SL-GCN) — CC BY-NC 4.0, academic research use only

- Source: https://github.com/jackyjsy/CVPR21Chal-SLR, commit de6c53a6fbbc08a5d9a728e33614a4541836714c (S. Jiang,
  B. Sun, L. Wang, Y. Bai, K. Li, Y. Fu, "Skeleton Aware Multi-modal Sign Language Recognition", CVPR Workshops 2021).
- Licence: the folder `SL-GCN/` is licensed under Creative Commons Attribution-NonCommercial 4.0 International
  (`SL-GCN/LICENSE`; https://creativecommons.org/licenses/by-nc/4.0/legalcode). The repository readme adds: "The code
  is released for academic research use only. Commercial use is prohibited. Published versions (changed or unchanged)
  must include a reference to the origin of the code."
- Their code is **not included**: `tournament/code/src/mpk/baselines.py` (`SLGCNOrig`) and
  `tournament/code/scripts/m11_samslr/run.py` load it from a clone at run time.
- Files derived from it — **not under MIT; licensed under CC BY-NC 4.0, for academic research use only**; origin:
  the repository and commit above; provided as is, without warranties (Section 5 of CC BY-NC 4.0):
  - `tournament/code/scripts/m11_samslr/train_joint_mpk.yaml` — adapted from
    `SL-GCN/config/sign/train/train_joint.yaml`; changed: experiment name, data paths, number of classes, feeder and
    graph (our 27-keypoint layout), device;
  - `tournament/code/scripts/m11_samslr/mpk27.py` — the `Graph` interface of `SL-GCN/graph/sign_27.py` with the edges
    of our graph, and their `Feeder` with our flip index;
  - `tournament/code/src/mpk/hybrid.py`, lines 92–99 (`their_maps`) — repeats the forward pass of their
    `model.decouple_gcn_attn.Model` up to the pooling over time and keypoints. The rest of the file is ours (MIT);
  - the SAM-SLR entries of `tournament/run_configs/run_configs.jsonl` and `tournament/run_configs/pretrain_configs.jsonl`
    (configurations of the runs and Slovo + Bukva pre-trainings trained with their code);
  - `tournament/code/configs/common.yaml`, lines 26 and 45–46 (`aug.samslr`, `train.samslr_opt`): their values reproduce
    the same recipe;
  - `experiments/code/configs/M11G2/g2_slovo_a1_samslr.yaml` — MPE-A1 trained with their training recipe of
    `SL-GCN/config/sign/train/train_joint.yaml`, selected by `optimizer: sgd_samslr` and `window: samslr` (SGD with
    Nesterov momentum, learning rate 0.1 with steps at epochs 150 and 200 after a 20-epoch warm-up, weight decay 1e-4,
    batch 64, 250 epochs, training window of 100 of 150 frames).

## 6. Slovo and Bukva — data, CC BY-SA 4.0

- Slovo: A. Kapitanov, K. Kvanchiani, A. Nagaev, E. Petrova, "Slovo: Russian Sign Language Dataset", ICVS 2023,
  arXiv:2305.14527; https://github.com/hukenovs/slovo.
- Bukva: K. Kvanchiani, P. Surovtsev, A. Nagaev, E. Petrova, A. Kapitanov, "Bukva: Russian Sign Language Alphabet",
  2024, arXiv:2410.08675; https://github.com/ai-forever/bukva.
- Both datasets are distributed under the "Public license with attribution and conditions reserved", a reworking of
  CC BY-SA 4.0 (file `license/en_us.pdf` in each repository). Their videos and annotations are not redistributed here.
  The files derived from them — fold lists in `splits/`, per-recording results and class lists — are released under
  CC BY-SA 4.0 with attribution; see `splits/NOTICE.md` and `data/NOTICE.md`.
- `experiments/uzsign_e1/src/uzsign_e1/eval_mvit.py` contains derived data of Slovo: the class list `CLASSES`
  (lines 33–155) holds the 1 001 entries of `constants.classes` of https://github.com/hukenovs/slovo (commit
  14289a822a51faaecf65b5f228264b05db3e380e), in the same order. The file is released under CC BY-SA 4.0 with this
  attribution, not under MIT; changed: the class list is written as a Python tuple (see also section 7).

## 7. Slovo demo code and MMAction2 — preprocessing followed

`experiments/code/scripts/m11_slovo_video.py` evaluates the video models of the Slovo authors with their
preprocessing: `letterbox` (lines 47–58) follows `Runner.resize` in `demo.py` of https://github.com/hukenovs/slovo
(commit 14289a822a51faaecf65b5f228264b05db3e380e; the repository is distributed under the licence named in section 6),
and `sample_frames` (lines 37–44) reproduces, for one test clip, the frame sampling of `SampleFrames` in MMAction2
(https://github.com/open-mmlab/mmaction2, Apache License 2.0).

`experiments/uzsign_e1/src/uzsign_e1/eval_mvit.py` (their MViTv2-S model on the local part of the official test set;
`m11_slovo_video.py` takes the class list from it) does the same: `letterbox` (lines 169–181) is a copy of
`Runner.resize` in `demo.py` at the same commit, and `sample_indices` (lines 159–166) reproduces `SampleFrames` of
MMAction2 in test mode (one clip, `repeat_last`). No other code of these repositories is included.

## 8. MediaPipe — canonical face model — Apache License 2.0

- `src/mpk/assets/canonical_face_model.obj` and its copy `tournament/code/src/mpk/assets/canonical_face_model.obj`
  (sha256 8bac80443397e113f41a…, checked in `src/mpk/data.py`) are the canonical face geometry of MediaPipe
  (https://github.com/google-ai-edge/mediapipe, `mediapipe/modules/face_geometry/data/canonical_face_model.obj`),
  Copyright The MediaPipe Authors, licensed under the Apache License 2.0; unchanged; used only to find the left–right
  pairs of face landmarks.
- `sample_frames` in `experiments/code/scripts/m11_slovo_video.py` (lines 37–44) and `sample_indices` in
  `experiments/uzsign_e1/src/uzsign_e1/eval_mvit.py` (lines 159–166) reproduce the frame sampling of `SampleFrames` in
  MMAction2 (section 7), also licensed under the Apache License 2.0.
- The text of the Apache License 2.0 is in `licenses/Apache-2.0.txt` (taken from the MediaPipe 1.1.1 distribution).

## Not redistributed

- the asl-signs data of the Google Isolated Sign Language Recognition competition and its fold lists (competition
  rules); `experiments/code/scripts/m11b_prepare.py` regenerates the folds from the competition files;
- three TensorFlow r2.9 source files (Apache-2.0) that `experiments/code/scripts/m11b_tflite.py` reads for operator
  versions;
- the video models of the Slovo authors (ONNX and TorchScript weights) evaluated by
  `experiments/code/scripts/m11_slovo_video.py` and `experiments/uzsign_e1/src/uzsign_e1/eval_mvit.py`.
