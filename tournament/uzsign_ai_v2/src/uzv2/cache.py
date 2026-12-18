"""Кэш УзЖЯ в формате МПК (mpk.data.load): пилот UZSign.AI (готовый кэш osnovnaya_model/cache/pilot.npz) +
YouTube-каналы (landmarks_mpk/ — 85 точек в порядке mpk.data.MPK_POINTS, сегменты [start_frame, end_frame)).

PYTHONPATH=../osnovnaya_model/src:../uzsign_e1/src:src python -m uzv2.cache [step2a]      (из uzsign_ai_v2)
Правило отбора — reports/V2_step1_report.md §1 (зафиксировано до обучения). Выход: cache/uzsl.npz, cache/uzsl_stats.json.
step2a (reports/V2_step2a_report.md §1): все записи, без порога — cache/uzsl_full.npz (gloss_norm) и cache/uzsl_full_merged.npz
(слияние по черновику data/merge_candidates_draft.json — не подтверждён носителем); поле клипа in_rule — класс записи проходит ≥ 3/≥ 2 в своём пространстве классов.
"""
from __future__ import annotations

import glob
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from mpk.data import PART_SLICES, interpolate, load

ROOT = Path(__file__).resolve().parents[2]
UZ = ROOT.parent
DATASETS = UZ / "datasets"
PILOT = UZ / "osnovnaya_model/cache/pilot.npz"
OUT = ROOT / "cache"
MERGE = ROOT / "data/merge_candidates_draft.json"  # черновик, не подтверждён носителем — не для обучения
MIN_RECORDS, MIN_SIGNERS = 3, 2  # §1 п. 2
# Отложенный внешний тест (data/HELDOUT_sources.md, решение автора 02.11.2026, уточнение 0027): в обучение НИ ОДНОЙ модели, включая демо
HELDOUT_DIRS = ("heldout_N01", "C15", "C17")  # N05, N07 — решение автора 06.11.2026
# Источники с нерешённой ролью — вне любых кэшей. imo_ishora_uz снят 05.11.2026: роль — пополнение корпуса только по
# reports/V2_step1c_prereg.md (окончательная, c775c5d; к1 0075); входит лишь через scripts/imo_ishora/build_step1c.py, не через youtube_records
PENDING_DIRS: tuple[str, ...] = ()
# Каналы корпуса с этим файлом-пометкой (возраст/число ведущих не подтверждены автором) в кэш не входят
AGE_FLAG = "AGE_UNCONFIRMED"


def assert_not_heldout(path) -> None:
    """Любой путь к данным для кэша обучения: каталоги heldout_* запрещены (не только перечисленные в HELDOUT_DIRS)."""
    parts = Path(path).parts
    assert not any(x in HELDOUT_DIRS or x.startswith("heldout_") for x in parts), f"отложенный источник в обучении: {path}"
    assert not any(x in PENDING_DIRS for x in parts), f"источник с нерешённой ролью в обучении: {path}"


def pilot_gloss(g: str) -> str:
    """Пилот (латинский дактиль и цифры) → пространство gloss_norm: буквы — harf:<латиница> (как harf:sh в YouTube),
    цифры — raqam:<d> (со словами-числами YouTube не сливаются: одинаковость жестов не проверена)."""
    return f"raqam:{g}" if g.isdigit() else f"harf:{g.lower()}"


def display(g: str) -> str:
    """Подпись для демо: узбекская латиница, oʻ/gʻ — U+02BB, прочий апостроф (tutuq belgisi) — U+02BC."""
    kind, _, v = g.partition(":")
    s = v.upper() if kind == "harf" else v if kind == "raqam" else g
    s = s.replace("O'", "Oʻ").replace("G'", "Gʻ").replace("o'", "oʻ").replace("g'", "gʻ")
    return s.replace("'", "ʼ")


def youtube_records() -> tuple[list[dict], Counter]:
    """Записи YouTube после исключений §1 п. 1 (без порога по классу) и счётчик исключённых по причинам."""
    out, drop = [], Counter()
    for f in sorted(glob.glob(str(DATASETS / "youtube_*/annotations_verified.json"))):
        ch = Path(f).parent
        assert_not_heldout(ch)
        if (ch / AGE_FLAG).exists():
            drop["age_unconfirmed"] += 1
            continue
        hold = ch / "labels/hold_review.txt"
        held = set(hold.read_text().split()) if hold.exists() else set()
        for r in json.loads(Path(f).read_text(encoding="utf-8")):
            why = ("duplicate" if r["duplicate_of"] is not None else "hold_review" if r["lesson"] in held
                   else "pretrain_only" if r.get("pretrain_only") else
                   "merged_phrase" if (r["visual"] or {}).get("boundary") == "merged" else None)
            if why:
                drop[why] += 1
                continue
            out.append({"sample_id": f"{ch.name}/{r['sample_id']}", "signer_id": r["participant_id"], "raw": r["gloss"],
                        "gloss": r["gloss_norm"], "path": str(ch / r["keypoints_path"]),
                        "a": int(r["start_frame"]), "b": int(r["end_frame"]), "fps": float(r["fps"])})
    return out, drop


def merge_map() -> tuple[dict, dict]:
    """data/merge_candidates_draft.json → (gloss_norm → объединённый класс, (канал, сырой gloss) → (было, стало) для исправлений подписи)."""
    m = json.loads(MERGE.read_text(encoding="utf-8"))
    flat = dict(m["letters"]["map"])
    for g in m["groups"]:
        for x in g["members"]:
            assert x not in flat, x
            flat[x] = g["to"]
    assert not set(flat.values()) & set(flat), "цепочка слияний"  # одно применение карты = окончательный класс
    return flat, {(r["channel"], r["gloss"]): (r["from"], r["to"]) for r in m["relabel_raw"]}


def apply_merge(recs: list[dict]) -> int:
    """На месте: исправления подписи (relabel_raw), затем слияние; gloss_orig — исходный gloss_norm. Возвращает число исправлений."""
    flat, rel = merge_map()
    n = 0
    for r in recs:
        r["gloss_orig"] = g = r["gloss"]
        fix = rel.get((r["sample_id"].split("/")[0], r.get("raw")))
        if fix:
            assert g == fix[0], (r["sample_id"], g, fix)
            g, n = fix[1], n + 1
        r["gloss"] = flat.get(g, g)
    return n


def select(recs: list[dict]) -> set[str]:
    """§1 п. 2: класс — gloss_norm с ≥ MIN_RECORDS записями от ≥ MIN_SIGNERS исполнителей (по всему корпусу)."""
    by = defaultdict(Counter)
    for r in recs:
        by[r["gloss"]][r["signer_id"]] += 1
    return {g for g, c in by.items() if sum(c.values()) >= MIN_RECORDS and len(c) >= MIN_SIGNERS}


def lesson_arrays(path: str, sha: str):
    """Урок целиком → xy [N,85,2], vis [N,6], present [N,4], aspect — как mpk.data._load (интерполяция по всему видео)."""
    assert_not_heldout(path)
    with np.load(path, allow_pickle=False) as z:
        xyz, pres, pv, asp = z["xyz85"], z["present"], z["pose_vis6"], float(z["aspect"])
        assert json.loads(str(z["meta"]))["model_sha256"] == sha, path  # та же модель Holistic, что Э0
    for j, s in enumerate(PART_SLICES):  # контракт Э0: NaN ровно там, где часть не найдена
        assert np.array_equal(np.isfinite(xyz[:, s]).all((1, 2)), pres[:, j]), (path, j)
    xy = np.concatenate([interpolate(xyz[:, s, :2], pres[:, j]) for j, s in enumerate(PART_SLICES)], 1)
    vis = np.where(pres[:, :1], np.nan_to_num(pv), 0.0)
    return xy, vis, pres, asp


def build(name: str = "uzsl", all_records: bool = False, merge: bool = False) -> dict:
    pc = load(PILOT)
    pilot = [{"sample_id": f"pilot/{c['sample_id']}", "signer_id": f"pilot_{c['signer_id']}",
              "gloss": pilot_gloss(c["gloss"])} for c in pc["clips"]]
    yt, drop = youtube_records()
    relabeled = apply_merge(pilot + yt) if merge else 0
    rule = select(pilot + yt)
    keep = {r["gloss"] for r in pilot + yt} if all_records else rule
    extra = lambda r: {"gloss_orig": r.get("gloss_orig", r["gloss"]), "in_rule": r["gloss"] in rule} if name != "uzsl" else {}
    xy, vis, pres, asp, clips, dur = [], [], [], [], [], []
    off = pc["offsets"]
    for i, c in enumerate(pilot):
        if c["gloss"] in keep:
            s = slice(off[i], off[i + 1])
            assert pc["lo"][i] == 0 and pc["hi"][i] == off[i + 1] - off[i]
            xy.append(pc["xy"][s]), vis.append(pc["vis"][s]), pres.append(pc["present"][s]), asp.append(pc["aspect"][i])
            clips.append({**c, "split": "", "source": "pilot", **extra(c)})
            dur.append((off[i + 1] - off[i]) / 30.0)  # пилот ≈ 30 к/с (fps-проверка невозможна, CLAUDE.md)
    by_path = defaultdict(list)
    for r in yt:
        if r["gloss"] in keep:
            by_path[r["path"]].append(r)
    for p in sorted(by_path):
        L = lesson_arrays(p, pc["info"]["e0_model_sha256"])
        for r in by_path[p]:
            assert 0 <= r["a"] < r["b"] <= len(L[0]), (r["sample_id"], r["a"], r["b"], len(L[0]))
            xy.append(L[0][r["a"]:r["b"]]), vis.append(L[1][r["a"]:r["b"]]), pres.append(L[2][r["a"]:r["b"]])
            asp.append(L[3])
            clips.append({"sample_id": r["sample_id"], "signer_id": r["signer_id"], "gloss": r["gloss"], "split": "",
                          "source": "youtube", **extra(r)})
            dur.append((r["b"] - r["a"]) / r["fps"])
    n = np.array([len(a) for a in xy])
    info = {"dataset": "uzsl", "e0_model_sha256": pc["info"]["e0_model_sha256"],  # YouTube — та же (assert в lesson_arrays)
            "counts": {"pilot": len(pilot), "youtube_after_exclusions": len(yt), "youtube_dropped": dict(drop),
                       "cache": len(clips)},
            "rule": {"min_records": MIN_RECORDS, "min_signers": MIN_SIGNERS}, "n_frames": int(n.sum()),
            **({"all_records": all_records, "merge": merge, "relabeled": relabeled, "n_classes_in_rule": len(rule)} if name != "uzsl" else {}),
            "n_signers": len({c["signer_id"] for c in clips}), "n_classes": len({c["gloss"] for c in clips}),
            "duration_s_median": float(np.median(dur))}
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / f"{name}.npz", xy=np.concatenate(xy).astype(np.float16), vis=np.concatenate(vis).astype(np.float16),
             present=np.concatenate(pres), offsets=np.concatenate([[0], np.cumsum(n)]).astype(np.int64),
             lo=np.zeros(len(n), np.int32), hi=n.astype(np.int32), aspect=np.array(asp, np.float32),
             clips=np.array(json.dumps(clips, ensure_ascii=False)), info=np.array(json.dumps(info, ensure_ascii=False)))
    load(OUT / f"{name}.npz")  # проверки формы mpk.data.load
    stats = {"info": info, "per_signer": dict(Counter(c["signer_id"] for c in clips)),
             "per_signer_classes": {s: len({c["gloss"] for c in clips if c["signer_id"] == s})
                                    for s in sorted({c["signer_id"] for c in clips})},
             "dactyl_digit_records": sum(c["gloss"].startswith(("harf:", "raqam:")) for c in clips)}
    (OUT / f"{name}_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    return stats


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["step2a"]:
        for nm, mg in (("uzsl_full", False), ("uzsl_full_merged", True)):
            print(nm, json.dumps(build(nm, all_records=True, merge=mg)["info"], ensure_ascii=False))
    else:
        print(json.dumps(build(), ensure_ascii=False, indent=1))
