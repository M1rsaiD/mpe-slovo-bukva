"""MPE input cache built from E0 landmark files (SPEC_MPK §2, §5.0).

python -m mpk.data build --config configs/data.yaml      (from the repository root, PYTHONPATH=src)
python -m mpk.data splits --config configs/splits.yaml   (PYTHONPATH=src; splits §5.0–5.1)

Dataset cache `cache/<name>.npz` (no pickle), records back to back, frames of record i — [offsets[i], offsets[i+1]):
  xy       float16 [ΣT,85,2]  MediaPipe x, y (frame fractions; y NOT yet multiplied by H/W), gaps interpolated, absent — 0
  vis      float16 [ΣT,6]     pose_vis of the 6 pose points (0 where there is no pose)
  present  bool    [ΣT,4]     part found in frame: pose, left hand, right hand, face (= mask m; 0 on filled frames)
  offsets  int64   [n+1]
  lo, hi   int32   [n]        sign boundaries inside the stored segment (Bukva — with margins for boundary shifts)
  aspect   float32 [n]        H / W
  z        float16 [ΣT,85]    MediaPipe z of the same points, interpolated like xy (A-z)
  pose_extra float16 [ΣT,19,2] E1_EXTRA pose points (0–10, 15–22), like xy — for the E1 input (M2 bridge, 67 points)
  e1_center, e1_scale float32 [n,2], [n]  E1 normalization (e1util.normalize_clip): medians of shoulder
                      midpoint and width over sign frames [lo, hi) with pose, in isotropic coordinates (x, y·H/W)
  clips    JSON: sample_id, signer_id, gloss, split (official)
  info     JSON: per-stage counters (§5.0), sha256 of the E0 model, Bukva margins
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

# §2.1: MediaPipe face indices (Uthus et al., YouTube-ASL, arXiv:2306.15162, sec. 4.1, footnotes 5–6; check against the PDF is open)
POSE_MP = (11, 12, 13, 14, 23, 24)
FACE_MP = (0, 4, 13, 14, 17, 33, 37, 39, 46, 52, 55, 61, 64, 81, 82, 93, 133, 151, 152, 159, 172, 178, 181,
           263, 269, 276, 282, 285, 291, 294, 311, 323, 362, 386, 397, 468, 473)
# E0 xyz layout [T,553,3]: pose 0–32, left hand 33–53, right hand 54–74, face 75–552
MPK_POINTS = np.array([*POSE_MP, *range(33, 54), *range(54, 75), *(75 + i for i in FACE_MP)], np.int64)
PART_SLICES = (slice(0, 6), slice(6, 27), slice(27, 48), slice(48, 85))  # = present columns: pose, lh, rh, face
POINT_PART = np.repeat(np.arange(4), [6, 21, 21, 37])                     # present column of each of the 85 points
E0_PART_SLICES = (slice(0, 33), slice(33, 54), slice(54, 75), slice(75, 553))
E1_EXTRA = tuple(i for i in range(25) if i not in POSE_MP)               # 19 E1 pose points outside the 85 MPE points
E1_POSE = [POSE_MP.index(i) if i in POSE_MP else 85 + E1_EXTRA.index(i) for i in range(25)]  # E1 pose 0–24 in [85+19]
assert len(MPK_POINTS) == 85 and len(set(MPK_POINTS.tolist())) == 85
# A-dominant (§10.1 item 2, §10.9 item 22, variant a): partners of face points 37, 82, 178, 181 that are not among the 37 points;
# stored in the cache only for mirroring, the model input is 85 points
FACE_PARTNER = (267, 312, 402, 405)
FACE_OBJ = Path(__file__).parent / "assets/canonical_face_model.obj"
# source of the pairs: MediaPipe canonical face geometry (google-ai-edge/mediapipe, master,
# mediapipe/modules/face_geometry/data/canonical_face_model.obj, downloaded 24.10.2026, sha256 below); 468 vertices
FACE_OBJ_SHA256 = "8bac80443397e113f41a8b565ea72c59390bc031d9defab289dba7bc0c54e618"


def face_pairs() -> np.ndarray:
    """Symmetric partner of each of the 478 face mesh points: vertex j closest to (−x, y, z) of vertex i of the canonical
    model (its mirror symmetry is exact, mismatch 0); irises (468–477 are not in the model) — centres 468 ↔ 473 and
    contours 469–472 ↔ 474–477 in order."""
    import hashlib
    assert hashlib.sha256(FACE_OBJ.read_bytes()).hexdigest() == FACE_OBJ_SHA256, "different version of canonical_face_model.obj"
    v = np.array([[float(t) for t in ln.split()[1:4]] for ln in FACE_OBJ.read_text().splitlines() if ln.startswith("v ")])
    assert v.shape == (468, 3), v.shape
    d = np.linalg.norm(v[:, None] - (v * [-1, 1, 1])[None], axis=-1)
    p = d.argmin(1)
    assert d.min(1).max() < 1e-6 and (p[p] == np.arange(468)).all(), "face model is not symmetric"
    return np.concatenate([p, [473, 474, 475, 476, 477, 468, 469, 470, 471, 472]])


def mirror_points() -> np.ndarray:
    """Permutation of the 85 + 4 points under mirroring (pose, hands — sides swapped; face — symmetric pairs from face_pairs)."""
    fp, ext = face_pairs(), [*FACE_MP, *FACE_PARTNER]
    face = [48 + ext.index(fp[i]) if ext.index(fp[i]) < 37 else 85 + ext.index(fp[i]) - 37 for i in ext]
    perm = np.array([1, 0, 3, 2, 5, 4, *range(27, 48), *range(6, 27), *face])
    assert sorted(perm) == list(range(89)) and (perm[perm] == np.arange(89)).all()
    return perm


def interpolate(a: np.ndarray, present: np.ndarray) -> np.ndarray:
    """a [T,...] (NaN where present=False) → linear interpolation over found frames, at the edges — nearest
    found frame (np.interp holds the end values); part absent in all frames — zeros (§2.3)."""
    assert present.dtype == bool and present.shape == (len(a),), (present.shape, a.shape)
    if not present.any():
        return np.zeros(a.shape, np.float32)
    t = np.flatnonzero(present)
    flat = a.reshape(len(a), -1)
    assert np.isfinite(flat[t]).all(), "NaN in a found frame"
    out = np.stack([np.interp(np.arange(len(a)), t, flat[t, j]) for j in range(flat.shape[1])], 1)
    return out.reshape(a.shape).astype(np.float32)


def clip_arrays(xyz: np.ndarray, present: np.ndarray, pose_vis: np.ndarray) -> tuple[np.ndarray, ...]:
    """E0 of one record → (xy [T,85,2], vis [T,6], present [T,4]) per §2.2–2.3."""
    T = len(xyz)
    assert xyz.shape == (T, 553, 3) and present.shape == (T, 4) and pose_vis.shape == (T, 33), (xyz.shape,)
    for j, s in enumerate(E0_PART_SLICES):  # E0 contract: NaN exactly where the part is not found
        assert np.array_equal(np.isfinite(xyz[:, s]).all((1, 2)), present[:, j]), f"NaN ≠ present, part {j}"
    sel = xyz[:, MPK_POINTS, :2]
    xy = np.concatenate([interpolate(sel[:, s], present[:, j]) for j, s in enumerate(PART_SLICES)], 1)
    vis = np.where(present[:, :1], np.nan_to_num(pose_vis[:, list(POSE_MP)]), 0.0)
    return xy, vis.astype(np.float32), present.copy()


def _load(task: tuple[str, tuple[int, int] | None, int]):
    path, crop, margin = task
    with np.load(path, allow_pickle=False) as z:
        xyz, present, vis, meta = z["xyz"], z["present"], z["pose_vis"], json.loads(str(z["meta"]))
    pres0 = present
    xy, vis, present = clip_arrays(xyz, present, vis)  # interpolate over the whole video, then crop
    z = np.concatenate([interpolate(xyz[:, MPK_POINTS[s], 2], pres0[:, j]) for j, s in enumerate(PART_SLICES)], 1)
    extra = interpolate(xyz[:, list(E1_EXTRA), :2], pres0[:, 0])
    fpart = interpolate(xyz[:, [75 + i for i in FACE_PARTNER], :2], pres0[:, 3])
    lo, hi = 0, len(xy)
    if crop is not None:  # Bukva: sign [begin, end) + margin for boundary shifts (§4)
        b, e = crop
        assert 0 <= b < e <= len(xy), (path, crop, len(xy))
        a0, a1 = max(0, b - margin), min(len(xy), e + margin)
        xy, vis, present, z, extra, fpart, lo, hi = (xy[a0:a1], vis[a0:a1], present[a0:a1], z[a0:a1], extra[a0:a1],
                                                     fpart[a0:a1], b - a0, e - a0)
    aspect = int(meta["height"]) / int(meta["width"])
    # E1 normalization over sign frames with pose (as E1 normalize_clip on the cropped record); no pose — NaN, fails in build
    sh = xy[lo:hi, :2].astype(np.float64) * [1.0, aspect]
    sh = sh[present[lo:hi, 0]]
    ctr = np.median((sh[:, 0] + sh[:, 1]) / 2, 0) if len(sh) else np.full(2, np.nan)
    scale = np.median(np.linalg.norm(sh[:, 0] - sh[:, 1], axis=1)) if len(sh) else np.nan
    return (xy.astype(np.float16), vis.astype(np.float16), present, lo, hi, aspect, meta["model_sha256"],
            z.astype(np.float16), extra.astype(np.float16), ctr, scale, fpart.astype(np.float16))


def _csv(path: Path, delimiter: str = ",") -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def build(name: str, dc: dict, cfg: dict, out_dir: Path) -> dict:
    """Cache of one dataset; nothing is skipped silently — all mismatches go to info.counts and <name>.missing.csv."""
    e0 = Path(cfg["e0_runs"]) / dc["e0"]
    data_root = Path(json.loads((e0 / "run_extract.json").read_text())["config"]["data_root"])
    excl = set(dc["exclude_glosses"])
    manifest = [r for r in _csv(e0 / "manifest.csv") if r["dataset"] == dc["dataset"]]
    assert len(manifest) == len(_csv(e0 / "manifest.csv")), f"{name}: foreign records in the manifest"
    with open(e0 / "index.jsonl", encoding="utf-8") as f:
        index = {r["sample_id"]: r for r in map(json.loads, f)}
    assert {r["status"] for r in index.values()} <= {"ok", "skipped"}, {r["status"] for r in index.values()}
    kept = [r for r in manifest if r["gloss"] not in excl]
    on_disk = [r for r in kept if r["video_relpath"] and (data_root / r["video_relpath"]).is_file()]
    have = [r for r in on_disk if r["sample_id"] in index and (e0 / index[r["sample_id"]]["npz_relpath"]).is_file()]
    have_ids, disk_ids = {r["sample_id"] for r in have}, {r["sample_id"] for r in on_disk}
    no_e0 = [r for r in on_disk if r["sample_id"] not in have_ids]
    stale = [s for s in index if s not in disk_ids]  # .npz exists, video missing / excluded
    ann = None
    if dc["crop"]:
        ann = {r["attachment_id"]: r for r in _csv(Path(cfg["bukva_annotations"]), "\t")}
    tasks = [(str(e0 / index[r["sample_id"]]["npz_relpath"]),
              None if ann is None else (int(ann[r["sample_id"]]["begin"]), int(ann[r["sample_id"]]["end"])),
              cfg["bukva_margin"]) for r in have]
    with Pool() as pool:
        res = pool.map(_load, tasks, chunksize=16)
    shas = {r[6] for r in res}
    assert shas == {cfg["e0_model_sha256"]}, f"{name}: sha256 of the E0 model {shas}"
    xy, vis, pres, lo, hi, aspect, _, z, extra, e1c, e1s, fpart = zip(*res)
    e1c, e1s = np.array(e1c, np.float32), np.array(e1s, np.float32)
    bad = [c["sample_id"] for c, s in zip(have, e1s) if not s > 0]
    assert not bad, f"{name}: no pose (or shoulder width 0) in sign frames — E1 normalization undefined: {bad[:5]} of {len(bad)}"
    lengths = np.array([len(a) for a in xy])
    assert (lengths > 0).all(), "record without frames"
    clips = [{"sample_id": r["sample_id"], "signer_id": r["signer_id"], "gloss": r["gloss"], "split": r["split"]}
             for r in have]
    counts = {"manifest": len(manifest), "excluded_gloss": len(manifest) - len(kept), "manifest_kept": len(kept),
              # video was absent when the E0 manifest was made (empty path): a top-up needs a new E0 manifest
              "manifest_no_video_path": sum(not r["video_relpath"] for r in kept),
              "on_disk": len(on_disk), "e0_ok": len(have), "on_disk_without_e0": len(no_e0),
              "e0_without_video_or_excluded": len(stale), "cache": len(clips)}
    info = {"dataset": name, "counts": counts, "exclude_glosses": sorted(excl), "e0_model_sha256": cfg["e0_model_sha256"],
            "bukva_margin": cfg["bukva_margin"] if dc["crop"] else None, "n_frames": int(lengths.sum()),
            "n_signers": len({c["signer_id"] for c in clips}), "n_classes": len({c["gloss"] for c in clips})}
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"{name}.npz", xy=np.concatenate(xy), vis=np.concatenate(vis), present=np.concatenate(pres),
             offsets=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
             lo=np.array(lo, np.int32), hi=np.array(hi, np.int32), aspect=np.array(aspect, np.float32),
             z=np.concatenate(z), pose_extra=np.concatenate(extra), e1_center=e1c, e1_scale=e1s,
             face_partner=np.concatenate(fpart),
             clips=np.array(json.dumps(clips, ensure_ascii=False)), info=np.array(json.dumps(info, ensure_ascii=False)))
    with open(out_dir / f"{name}.missing.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "reason"])
        w.writerows([(r["sample_id"], "on_disk_without_e0") for r in no_e0] + [(s, "e0_without_video_or_excluded")
                                                                                for s in stale])
    print(f"[{name}] {counts}; frames {info['n_frames']}, signers {info['n_signers']}, classes {info['n_classes']}")
    return info


OPTIONAL = {"z", "pose_extra", "e1_center", "e1_scale", "face_partner"}


def load(path: str | Path) -> dict:
    """Dataset cache → dict of arrays + clips/info; shape consistency check."""
    with np.load(path, allow_pickle=False) as z:
        c = {k: z[k] for k in ("xy", "vis", "present", "offsets", "lo", "hi", "aspect")}
        c |= {k: z[k] for k in OPTIONAL if k in z}  # needed only by A-z and the E1 input (checked by augment.GpuSet)
        c["clips"], c["info"] = json.loads(str(z["clips"])), json.loads(str(z["info"]))
    n, F = len(c["clips"]), int(c["offsets"][-1])
    assert c["xy"].shape == (F, 85, 2) and c["vis"].shape == (F, 6) and c["present"].shape == (F, 4), c["xy"].shape
    assert c["offsets"].shape == (n + 1,) and c["lo"].shape == c["hi"].shape == c["aspect"].shape == (n,)
    L = np.diff(c["offsets"])
    assert ((0 <= c["lo"]) & (c["lo"] < c["hi"]) & (c["hi"] <= L)).all(), "sign boundaries outside the segment"
    assert np.isfinite(c["xy"]).all() and np.isfinite(c["aspect"]).all(), "NaN/inf in the cache"
    shapes = {"z": (F, 85), "pose_extra": (F, len(E1_EXTRA), 2), "e1_center": (n, 2), "e1_scale": (n,),
              "face_partner": (F, len(FACE_PARTNER), 2)}
    for k in OPTIONAL & c.keys():
        assert c[k].shape == shapes[k] and np.isfinite(c[k]).all(), (k, c[k].shape)
    return c


# ---------- splits (§5.0, §5.1); explicit seed, each fold has its own default_rng([seed, k]) ----------

def _parts(clips: list[dict], part_of) -> dict[str, list[str]]:
    """part_of(signer_id) → 'train' | 'val' | 'test' for every record."""
    fold = {"train": [], "val": [], "test": []}
    for c in clips:
        fold[part_of(c["signer_id"])].append(c["sample_id"])
    return fold


def _rest(clips: list[dict], min_clips_train: int | None) -> tuple[Counter, list[str], list[str]]:
    """(records per signer, "heavy" signers with ≥ min_clips_train records — always train, the rest)."""
    n = Counter(c["signer_id"] for c in clips)
    big = sorted(s for s, k in n.items() if min_clips_train is not None and k >= min_clips_train)
    return n, big, sorted(n.keys() - set(big))


def signer_folds(clips: list[dict], n_folds: int, min_clips_train: int | None, val_frac: float,
                 seed: int) -> tuple[dict, dict[str, int], list[str]]:
    """SD-5 protocol: "heavy" signers — always train; other signers — into n_folds groups stratified by the number of
    records (sorted descending, ties at random; each block of n_folds consecutive signers — a random permutation of
    groups). Fold k: test — group k, val — round(val_frac·N) signers of the other groups, train — the rest."""
    n, big, rest = _rest(clips, min_clips_train)
    rng = np.random.default_rng(seed)
    order = sorted(rng.permutation(rest).tolist(), key=lambda s: -n[s])  # sorted is stable: ties at random
    group = {}
    for i in range(0, len(order), n_folds):
        for g, s in zip(rng.permutation(n_folds).tolist(), order[i:i + n_folds]):
            group[s] = g
    folds = {}
    for k in range(n_folds):
        others = sorted(s for s in rest if group[s] != k)
        val = set(np.random.default_rng([seed, k]).permutation(others)[:round(val_frac * len(others))].tolist())
        folds[f"fold{k + 1}"] = _parts(clips, lambda s: "test" if group.get(s) == k else "val" if s in val
                                       else "train")
    return folds, group, big


def pretrain_split(clips: list[dict], min_clips_train: int | None, holdout_frac: float, seed: int) -> dict:
    """§5.0 item 2: all records in train except round(holdout_frac·N) signers (not "heavy") in val for checkpoint
    selection; test is empty — transfer quality is measured on the target dataset."""
    _, _, rest = _rest(clips, min_clips_train)
    val = set(np.random.default_rng(seed).permutation(rest)[:round(holdout_frac * len(rest))].tolist())
    return {"all": _parts(clips, lambda s: "val" if s in val else "train")}


def check_split(split: dict, clips: list[dict], disjoint: list[list[str]], allow_empty_test: bool) -> None:
    """§5.0–5.1: union of parts = whole cache, no repeats; parts in disjoint share no signers."""
    signer = {c["sample_id"]: c["signer_id"] for c in clips}
    assert len(signer) == len(clips), "repeated sample_id in the cache"
    for name, f in split["folds"].items():
        ids = f["train"] + f["val"] + f["test"]
        assert len(ids) == len(set(ids)), f"{split['name']}/{name}: repeated records"
        assert set(ids) == signer.keys(), f"{split['name']}/{name}: union {len(set(ids))} ≠ cache {len(signer)}"
        assert f["train"] and f["val"] and (f["test"] or allow_empty_test), f"{split['name']}/{name}: empty part"
        for a, b in disjoint:
            common = {signer[i] for i in f[a]} & {signer[i] for i in f[b]}
            assert not common, f"{split['name']}/{name}: shared signers {a}∩{b}: {len(common)}"


def describe(split: dict, clips: list[dict]) -> dict:
    """{fold: {part: [records, signers, classes, classes outside train]}} — for the report and the log."""
    clip = {c["sample_id"]: c for c in clips}
    out = {}
    for name, f in split["folds"].items():
        tg = {clip[i]["gloss"] for i in f["train"]}
        out[name] = {p: [len(f[p]), len({clip[i]["signer_id"] for i in f[p]}), len({clip[i]["gloss"] for i in f[p]}),
                         len({clip[i]["gloss"] for i in f[p]} - tg)] for p in ("train", "val", "test")}
        print(f"  {split['name']}/{name}: " + "; ".join(f"{p} {v[0]} rec., {v[1]} sig., {v[2]} cl."
                                                        + (f" (outside train {v[3]})" if p != "train" else "")
                                                        for p, v in out[name].items()))
    return out


def shot_subset(split: dict, clips: list[dict], k: int, seed: int) -> dict:
    """M6 ladder (§6): train of each fold keeps k records per class (fewer if not available), random with seed
    [seed, k, fold]; val and test unchanged. The subset is by design (as in E1.4), hence partial_split_ok."""
    gloss = {c["sample_id"]: c["gloss"] for c in clips}
    folds = {}
    for j, (name, f) in enumerate(sorted(split["folds"].items())):
        rng = np.random.default_rng([seed, k, j])
        by = {}
        for i in f["train"]:
            by.setdefault(gloss[i], []).append(i)
        train = sorted(i for g in sorted(by) for i in rng.permutation(by[g])[:k].tolist())
        assert set(train) <= set(f["train"]) and len({gloss[i] for i in train}) == len(by), (name, k)
        folds[name] = {"train": train, "val": f["val"], "test": f["test"]}
    return {**{x: v for x, v in split.items() if x != "folds"}, "name": f"{split['name']}_k{k}", "shots": k,
            "source": split["name"], "folds": folds}


def make_splits(cfg: dict) -> dict:
    """All splits of §5.0–5.1 from the caches → <out_dir>/<name>.json; old E1 splits → <out_dir>/do_dokachki/."""
    from types import SimpleNamespace

    from .e1util import split_official  # same rule as in E1

    out, seed = Path(cfg["out_dir"]), cfg["seed"]
    # splits/do_dokachki/ (E1.4 low-resource Bukva splits made before the dataset re-download) ship with the repository
    # and are not regenerated here
    clips = {n: json.loads(str(np.load(Path(cfg["cache_dir"]) / f"{n}.npz", allow_pickle=False)["clips"]))
             for n in ("slovo", "bukva")}
    fc, all3, sizes = cfg["folds"], [["train", "val"], ["train", "test"], ["val", "test"]], {}
    specs = []  # (name, dataset, folds, disjoint, empty test allowed, extra fields)
    for ds in ("slovo", "bukva"):
        mct = cfg[ds]["min_clips_train"]
        folds, group, big = signer_folds(clips[ds], fc["n"], mct, fc["val_frac"], seed)
        specs.append((f"{ds}_p5", ds, folds, all3, False,
                      {"always_train": big, "groups": group, "n_folds": fc["n"], "val_frac": fc["val_frac"]}))
        specs.append((f"{ds}_pretrain_all", ds, pretrain_split(clips[ds], mct, cfg["pretrain_holdout_frac"], seed),
                      [["train", "val"]], True, {"holdout_frac": cfg["pretrain_holdout_frac"]}))
    # official splits — only for comparison with the literature; in Slovo, train and test signers overlap
    for ds, disj in (("slovo", [["train", "val"]]), ("bukva", all3)):
        specs.append((f"{ds}_official", ds, split_official(SimpleNamespace(clips=clips[ds]), cfg["official_val_frac"],
                                                           seed), disj, False, {}))
    out.mkdir(parents=True, exist_ok=True)
    for name, ds, folds, disjoint, empty_test, extra in specs:
        split = {"name": name, "dataset": ds, "seed": seed, "disjoint": disjoint, **extra, "folds": folds}
        check_split(split, clips[ds], disjoint, empty_test)
        (out / f"{name}.json").write_text(json.dumps(split, ensure_ascii=False, indent=1), encoding="utf-8")
        sizes[name] = describe(split, clips[ds])
    for name, ks in cfg["shots"].items():  # M6 ladder of examples per class (train subsets)
        base = json.loads((out / f"{name}.json").read_text())
        ds = base["dataset"]
        for k in ks:
            split = shot_subset(base, clips[ds], k, seed)
            (out / f"{split['name']}.json").write_text(json.dumps(split, ensure_ascii=False, indent=1), encoding="utf-8")
            sizes[split["name"]] = describe(split, clips[ds])
    # M7 (§10.2 item 5), no_event lever of the E1 Transformer analysis: official Slovo without the no_event class in all parts
    off = json.loads((out / "slovo_official.json").read_text())
    gl = {c["sample_id"]: c["gloss"] for c in clips["slovo"]}
    noev = {**off, "name": "slovo_official_noev", "source": "slovo_official",
            "folds": {k: {r: [i for i in v if gl[i] != "no_event"] for r, v in f.items()} for k, f in off["folds"].items()}}
    (out / "slovo_official_noev.json").write_text(json.dumps(noev, ensure_ascii=False, indent=1), encoding="utf-8")
    sizes["slovo_official_noev"] = describe(noev, clips["slovo"])
    (out / "sizes.json").write_text(json.dumps(sizes, ensure_ascii=False, indent=1), encoding="utf-8")
    return sizes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "splits"])
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.cmd == "splits":
        make_splits(cfg)
    else:
        infos = {n: build(n, dc, cfg, Path(cfg["out_dir"])) for n, dc in cfg["datasets"].items()}
        Path(cfg["out_dir"], "counts.json").write_text(json.dumps(infos, ensure_ascii=False, indent=1))
