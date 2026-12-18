# Construction of the UzSL corpus

This document describes how the multi-signer Uzbek Sign Language (UzSL) corpus of the article (Section 3.3) was
built, with every threshold used. The code of the pipeline is not released, because it contains identifiers of the
source videos; this description replaces it. Channels are referred to by the codes C01–C11 and signers by the codes
S01–S12, as in the article. Videos, frames and keypoints of the corpus are not released.

## 1. Sources

**Lessons.** Openly posted UzSL video lessons of 11 channels (C01–C11): 162 lessons, 15.23 h. Only lessons presented by
adults were taken; lessons with children were excluded entirely. Ten channels yielded recordings (159 lessons,
15.12 h); C11 (3 lessons, 0.11 h) yielded none. Video titles were not used as labels. The videos were processed only
on a laboratory computer for internal research and are not redistributed; the use of the lesson videos and of the
dictionary videos (Section 10) for research, without redistribution, was confirmed by the legal office of Fergana State
University (opinion No. 32 of 5 November 2026).

**Signers of the lessons.** Each channel has one presenter, established from the channel metadata and the lessons,
not by face recognition. C05 and C08 are presented by the same person and form one signer, S07. The presenters of
different channels were not compared with each other. Every presenter has one studio and one camera, so a
leave-one-signer-out test measures a new person together with new recording conditions.

**Pilot.** The pilot set was recorded for this study with an in-house program at 1280 × 720 pixels and 30 frames per
second: 322 videos of 40 fingerspelling signs (29 letters of the Latin-script Uzbek alphabet, including the digraphs
CH, SH and NG and the letters Gʻ and Oʻ, and the numerals 0–10). The label of a pilot video is the sign the program
asked for; the pilot is not labelled automatically. Participants: 001 (S10; the second author, three test recordings
of one letter made while checking the program), 002 (S11; 143 videos of 29 letters) and 003 (S12; 176 videos of 24
letters and 11 numerals). All participants gave written informed consent to the recording, to the use of their data in
research and to the publication of images in scientific articles. The study protocol and the use of the pilot
recordings were approved retrospectively by the Ethics Committee of the Faculty of Physics and Mathematics of Fergana
State University (decision No. 12 of 9 November 2026).

## 2. Keypoints

- Extractor: MediaPipe Holistic Landmarker 1.1.1 (float16 model, sha256
  `e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8`, the same file for all datasets), video mode, all
  confidence thresholds 0.5; run offline, one process per lesson, on whole lessons before segmentation.
- AV1 videos were transcoded to H.264 (CRF 16) before extraction. There were no decoding errors.
- Stored per frame: the 85 keypoints used by the models (6 pose points: shoulders, elbows, hips; 2 × 21 hand points; 37
  face points including the two iris centres) as raw x, y, z, with NaN where a part was not found; presence flags of
  pose, left hand, right hand and face; the visibility of the six pose points; the timestamp.
- Mirroring: on 8 frames of each lesson, OCR was run on the frame as is and flipped horizontally; a lesson would have
  been treated as mirrored if the flipped frames gave at least 3 recognised words and more than twice as many as the
  original frames. No lesson met this rule, so no lesson was flipped. The pilot program mirrors the camera image, so
  the pilot frames are flipped back before extraction.

## 3. Segmentation

- **Words** ("hands raised"): a segment starts when a wrist rises above its resting level, defined as the 80th
  percentile of the minimum wrist height minus 0.4 shoulder widths, and ends when both hands return; pauses shorter than
  0.3 s are merged and segments shorter than 0.4 s are dropped.
- **Fingerspelling and numerals**: a segment is a hold of the dominant hand's shape (shape velocity below 2 hand sizes
  per second for at least 0.32 s) inside an active interval; adjacent holds of the same shape are merged.
- **Presenters who keep the hands raised** (fewer than 0.8 segments per on-screen caption): the segment is the
  longest stretch with a visible hand inside the interval of the caption.

The automatic segmentation produced 11,153 segments over all channels.

## 4. Labels from three cues

1. **On-screen text**: Tesseract OCR with the Uzbek model `uzb` (`uzb+uzb_cyrl` for lessons in Cyrillic script), one
   frame every 0.5 s. Removed: logos and permanent captions (words that occur in 3 or more lessons), the first 10 s of
   a lesson, lines of more than 3 words (subtitles) and lines repeated many times. The largest text of the frame is
   taken.
2. **Speech**: Whisper large-v3 (faster-whisper implementation, `language=uz`, word timestamps). An announcement
   window runs from the word "Keyingi" ("next") to the next "Keyingi"; the announced word must be repeated in the
   window, and the segment must lie within 2 s of its mention. Lists of 1–3 words between punctuation marks are also
   used.
3. **Lesson structure**: a word repeated twice in a row ("bir, bir") within 2 s; in fingerspelling lessons, the letter
   given by aligning the announcements with the alphabet.

## 5. Agreement check and screening

For every segment four independent anchors are computed:

| anchor | condition |
|---|---|
| hand physics | duration 0.4–4 s; hands visible in at least 60% of the frames; rest in at least 20% of the frames within 0.5 s around the segment |
| on-screen text | exactly one caption, overlapping at least 50% of the segment |
| speech | a word with similarity of at least 0.72 to the label (on the normalised key) within ±2.5 s |
| repetition | DTW distance of the hand trajectories to a segment with the same label at most the 25th percentile of the distances between segments with different labels in the same lesson |

- *reliable*: a label, hand physics within the limits and at least two anchors;
- *reject*: no label, shorter than 0.4 s, or not a sign;
- *suspicious*: all other segments.

All suspicious segments and a stratified sample of reliable ones were screened by a multimodal language model (Claude,
Anthropic; see the declaration of AI use in the article) on rendered skeletons, a timeline of the captions and the
speech, and a crop of the caption area of the frame; faces were never included in the crops. The model judged the
boundaries and the label, and unusable segments were excluded. The anchor thresholds were set without a separate
validation sample.

Result: 6,031 segments kept. Removed afterwards: 46 duplicates from re-uploaded videos (correlation of the wrist
trajectories of at least 0.9; all in C05) and 314 segments that contain two or three signs. This leaves 5,671 lesson
recordings; with the 322 pilot recordings the corpus has **5,993 recordings**.

## 6. Label normalisation

- lower case; the apostrophes ʻ ’ ‘ \` ʼ are replaced by `'`; punctuation removed;
- Uzbek Cyrillic is transliterated to Latin script (ў → o', ғ → g', қ → q, ҳ → h; е at the beginning of a word and
  after a vowel → ye);
- Russian captions and Russian words of the speech are translated to Uzbek Latin by a 953-entry dictionary made with a
  language model and not verified by a native speaker;
- spelling variants (keys with h/x, q/k and double letters; close keys with similarity of at least 0.92) are merged to
  the most frequent form;
- fingerspelling letters are kept per alphabet (`harf:а` in Cyrillic and `harf:a` in Latin are different classes);
  numerals are `raqam:<n>`.

On the lessons, 3,669 raw label strings became 2,453 normalised labels. Synonyms and identical letters of the Latin
and Cyrillic alphabets are not merged: a merge (2,381 → 2,214 classes) is deferred until a native speaker has checked
it.

## 7. Corpus and evaluation set

The corpus has 5,993 recordings of 2,381 classes from 12 signers (391 fingerspelling and numeral recordings, 5,602
word recordings). Of the classes, 874 have at least two signers and 405 at least three; a class has a median of 2
recordings (quartiles 1 and 3; range 1–15) and a median of 1 signer (maximum 7).

**Evaluation set.** A class enters the evaluation set if it has at least 3 recordings from at least 2 signers in the
whole corpus: 682 classes and 3,418 recordings (3,146 words, 272 letters and numerals). In the evaluation set a class
has a median of 4 recordings (quartiles 3 and 6; range 3–15) and a median of 3 signers (maximum 7); 405 classes have
three or more signers. Classes recorded by one signer — the pilot numerals, the letters H, I, Q, V and Y, and the
Cyrillic fingerspelling alphabet of C03 — are used for training only.

| signer | source | lessons | hours | segments kept | recordings | classes | fingersp. / words | evaluation recordings | evaluation classes | evaluation fingersp. / words |
|---|---|---|---|---|---|---|---|---|---|---|
| S01 | C01 | 45 | 3.33 | 850 | 824 | 701 | 0 / 824 | 382 | 302 | 0 / 382 |
| S02 | C02 | 17 | 4.40 | 1,901 | 1,831 | 835 | 3 / 1,828 | 1,095 | 446 | 3 / 1,092 |
| S03 | C03 | 23 | 2.69 | 1,082 | 1,005 | 598 | 52 / 953 | 590 | 318 | 20 / 570 |
| S04 | C04 | 14 | 0.43 | 220 | 199 | 156 | 0 / 199 | 125 | 96 | 0 / 125 |
| S05 | C06 | 15 | 0.84 | 365 | 362 | 344 | 1 / 361 | 183 | 169 | 1 / 182 |
| S06 | C07 | 1 | 0.19 | 19 | 18 | 14 | 0 / 18 | 11 | 8 | 0 / 11 |
| S07 | C05, C08 | 7 + 25 | 0.21 + 1.07 | 171 + 1,062 | 1,146 | 979 | 13 / 1,133 | 648 | 512 | 9 / 639 |
| S08 | C09 | 10 | 1.79 | 247 | 173 | 104 | 0 / 173 | 71 | 36 | 0 / 71 |
| S09 | C10 | 2 | 0.17 | 114 | 113 | 86 | 0 / 113 | 74 | 55 | 0 / 74 |
| — | C11 | 3 | 0.11 | 0 | 0 | — | — | 0 | — | — |
| S10 | pilot, participant 001 | — | — | — | 3 | 1 | 3 / 0 | 3 | 1 | 3 / 0 |
| S11 | pilot, participant 002 | — | — | — | 143 | 29 | 143 / 0 | 118 | 24 | 118 / 0 |
| S12 | pilot, participant 003 | — | — | — | 176 | 35 | 176 / 0 | 118 | 24 | 118 / 0 |
| total | 11 channels + pilot | 162 | 15.23 | 6,031 | 5,993 | 2,381 | 391 / 5,602 | 3,418 | 682 | 272 / 3,146 |

"Segments kept" counts the segments that passed the screening of Section 5, before the removal of duplicates and of
segments with two or three signs; the per-signer columns are those of Table 2 of the article.

## 8. Leave-one-signer-out folds

- Each signer with at least 20 evaluation recordings forms one test fold: ten folds, S01–S05, S07–S09, S11 and S12.
  The test part of a fold is all evaluation recordings of its signer; all other recordings are used for training.
  When training is restricted to the evaluation set the classification head has 682 classes; when all recordings are
  used it has 2,033–2,378 classes, depending on the fold.
- S06 (11 evaluation recordings) and S10 (3) form an extra fold `other`, which is not counted in any reported result.
- Every class of the evaluation set has at least two signers, so no test class is missing from the training data of
  its fold.
- There is no validation set: training budgets are fixed in advance and the weights of the last step are evaluated.
  The internal fold list has a formal one-recording validation part that training merges into the training data.
  Each condition is run with three seeds, 33 runs per model (11 folds × 3 seeds).
- Released: `splits/uzsl_loso.json` — the ten folds keyed by signer code, with the random record codes of the released
  per-recording results (3,404 test recordings). The fold `other` is not released, and its recordings are also removed
  from the training and validation parts of every fold, so the released validation parts are empty (see the `note`
  field of the file).

## 9. Label check against a video dictionary

The automatic labels were checked by the second author in a blind comparison with the reference videos of the online
UzSL video dictionary imo-ishora.uz (N02, Section 10). From 300 random evaluation recordings (30 per LOSO signer; the
seed, the matching rule and the counting rule were fixed before the check), a reference of the same label existed for
113. The reviewer saw the corpus segment next to the reference, but not the model predictions, and answered "same
sign", "different" or "unsure". The labels agreed for 111 of 113 pairs: 98.2% (95% CI [94.6; 100], bootstrap over
signers); 57 of 57 pilot pairs and 54 of 56 lesson pairs. The other 187 recordings had no reference and were judged
from the reviewer's own knowledge of UzSL (182 "same", 3 "different", 2 "unsure"); this count is given for information
only. Excluding the five recordings judged "different" changes the LOSO accuracies by at most 0.1 points, so all
results use all recordings.

## 10. External test sources (not part of the corpus)

Neither source took part in corpus construction, and the final models were trained before either was downloaded.
Both are used only as test sets.

- **N01** — an openly posted UzSL video dictionary with one adult presenter: 191 videos of 191 signs, labelled from the
  video titles (labels not verified). 93 of its videos belong to the 682 evaluation classes and 150 to the 2,381
  classes of the corpus.
- **N02** — the online UzSL video dictionary imo-ishora.uz: 1,556 reference videos of isolated signs by several adult
  presenters. Its labels were normalised as above and matched to the corpus classes; the column `n02_label_match` of
  `results/records.csv.gz` gives the outcome: `exact` (397 videos), `key` (7) and `close` (7, similarity of at least
  0.92), `new` (1,144, no corpus class) and `new(collision)` (1, the normalised form coincides with another dictionary
  entry, so it is not matched). The main sample uses only exact matches to classes of the model head: 199 videos of 181
  words for the 682 evaluation classes and 397 videos of 356 words for the 2,381 classes. Accuracy is averaged over
  words, so a word with several videos counts once.

Only per-recording results under random record codes and the class names are released for N01 and N02; no media,
keypoints, identifiers or links of their videos.

## 11. Keypoint availability

In the corpus at least one hand is detected in 97.2% of frames on average (median 100%), both hands in 74.1% and the
face in 99.8% (Table S13 of the Supplementary Material). On the pilot the hand detection rate (the share of frames with a detected
hand among frames in which the wrist is visible) is 94.3%. No recording of the lessons was rejected on these
statistics; selection happens in segmentation and in the agreement check.

## 12. Limitations

- A label is the agreement of caption, speech and lesson structure, not a recognised sign; its accuracy was measured
  on 113 recordings with a dictionary reference by a single reviewer (Section 9).
- The anchor thresholds were chosen without a separate validation sample.
- The Russian–Uzbek dictionary has not been verified by a native speaker, and synonyms are separate classes.
- Each lesson presenter has one studio and one camera; the presenters of different channels were not compared with
  each other.
