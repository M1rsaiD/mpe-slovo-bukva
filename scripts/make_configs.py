"""Configs of the plan series (SPEC_MPK §6) → configs/<series>/<condition>.yaml; repeatable, files are overwritten.

python scripts/make_configs.py
Each file: `base:` (model: ../a0.yaml or ../models/*.yaml, both on top of ../common.yaml) + dataset/split + budget +
exactly one lever of the condition. plan.seeds / plan.folds are read by scripts/run_all.py (they also define the pairs for
inference rule §6). The step budget is the same for all compared conditions of a dataset (§4): ceil(100 · N_train / 128) —
the E1 rule, N_train — the largest train part over folds (splits/sizes.json); eval_every ≈ steps / 20.
"""
import json
import math
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SIZES = json.loads((ROOT / "splits/sizes.json").read_text())
ALL3 = [["train", "val"], ["train", "test"], ["val", "test"]]
FOLDS5 = [f"fold{k}" for k in range(1, 6)]
SEEDS3, SEED1 = [0, 1, 2], [0]


def n_train(split: str) -> int:
    return max(f["train"][0] for f in SIZES[split].values())


def budget(split: str, bs: int = 128) -> int:
    return math.ceil(100 * n_train(split) / bs)


def dset(name: str, split: str, inward: bool, disjoint=ALL3, partial=False, has_test=True) -> dict:
    d = {"dataset": name, "cache": f"cache/{name}.npz", "split": f"splits/{split}.json", "fold": None,
         "disjoint": disjoint, "partial_split_ok": partial}
    return d | ({} if has_test else {"has_test": False}), inward


SLOVO = dset("slovo", "slovo_p5", True)
BUKVA = dset("bukva", "bukva_p5", False)
STEPS = {"slovo": budget("slovo_p5"), "bukva": budget("bukva_p5")}
MODELS = ("e1_transformer", "e16_bilstm", "e16_transformer", "e16_mlp", "stgcn", "slgcn")  # E1-finish baselines
SHORT_EVAL = 10  # eval_every for runs of <= 200 steps
FREEZE_FRAC, UNFREEZE_FRAC = 0.2, 1 / 15  # §4 [start]: pilot 24 frozen steps ≈ 20 epochs (153 records / 128), then
                                          # one layer group every 8 steps; for Bukva — the same budget fractions
PRE = "{runs}/M6/%s/all/seed{seed}/best.pt"  # §5.1: pretraining of the same seed (run_all — wave 0 of series M6)
OUT = {}


def cfg(series: str, cond: str, base: str, data, steps: int, seeds, folds, note: str, **over) -> None:
    d, inward = data
    c = {"base": base, "experiment": series, "condition": cond, "plan": {"seeds": seeds, "folds": folds},
         "data": d, "aug": {"boundary_inward_only": inward},
         "train": {"steps": steps, "eval_every": max(1, round(steps / 20)) if steps > 200 else SHORT_EVAL}}
    for k, v in over.items():
        c[k] = {**c.get(k, {}), **v} if isinstance(v, dict) else v
    OUT[f"{series}/{cond}.yaml"] = (note, c)


def ft(init: str, steps: int, probe: bool) -> dict:
    """§4: linear probe — encoder frozen for the whole budget; full fine-tuning — frozen, then layer-wise unfreezing, backbone lr ×0.1."""
    fz = steps if probe else round(FREEZE_FRAC * steps)
    return {"init_from": PRE % init, "freeze_steps": fz, "unfreeze_every": 0 if probe else round(UNFREEZE_FRAC * steps),
            "backbone_lr_mult": 0.1}


E1REC = {"aug": {"window": "e1", "spatial": "e1"}, "dominant": {"mode": "detected"},
         "loss": {"lambda_emb": 0.0, "beta_part": 0.0}}  # SPEC_E1 v0.2 recipe (E1 had no auxiliary losses)


def m7() -> None:
    """Series M7 (SPEC_MPK §10, order 10.8)."""
    e1 = "../models/e1_transformer.yaml"
    # 10.2 item 5: E1 Transformer on the SPEC_E1 v0.2 recipe; analysis of the drop 61.9 → 55.6 — one lever at a time from the
    # shared recipe (= M1/slovo_official_e1_transformer); E1.2 and M1 have the same step count (11,381 = ceil(100 · 14,567 / 128)) — not a lever
    off = dset("slovo", "slovo_official", True, disjoint=[["train", "val"]])
    n_off = budget("slovo_official")
    cfg("M7", "slovo_official_e1tr_e1rec", e1, off, n_off, SEEDS3, ["main"], "E1 Transformer, SPEC_E1 v0.2 recipe", **E1REC)
    for lever, over in (("aug", {"aug": {"spatial": "e1"}}), ("window", {"aug": {"window": "e1"}}),
                        ("dominant", {"dominant": {"mode": "detected"}}), ("noaux", {"loss": E1REC["loss"]})):
        cfg("M7", f"slovo_official_e1tr_L_{lever}", e1, off, n_off, SEED1, ["main"], f"analysis: lever {lever}", **over)
    cfg("M7", "slovo_official_e1tr_L_noev", e1, dset("slovo", "slovo_official_noev", True, disjoint=[["train", "val"]],
        partial=True), n_off, SEED1, ["main"], "analysis: lever no_event (class removed from all parts)")
    cfg("M7", "slovo_e1tr_e1rec", e1, SLOVO, STEPS["slovo"], SEEDS3, FOLDS5, "E1 Transformer, SPEC_E1 v0.2 recipe", **E1REC)
    # 10.9 item 21: step k = 4 of the Bukva ladder — simulation of the pilot budget
    data = dset("bukva", "bukva_p5_k4", False, partial=True)
    for name, sc in (("scratch", None), ("slovo_probe", True), ("slovo_ft", False)):
        over = {} if sc is None else {"finetune": ft("pretrain_slovo", STEPS["bukva"], sc)}
        cfg("M7", f"bukva_k4_{name}", "../a0.yaml", data, STEPS["bukva"], SEEDS3, FOLDS5, "Bukva ladder k = 4", **over)
    # 10.4 item 9: A-EMA and A-motion — Slovo seeds 1, 2 (seed 0 — M3), Bukva 3 seeds
    for name, over in (("a_ema", {"train": {"ema": True}}), ("a_dvizh", {"model": {"streams": ["J", "B", "V"]}})):
        cfg("M7", f"slovo_{name}", "../a0.yaml", SLOVO, STEPS["slovo"], [1, 2], FOLDS5, "confirmation; seed 0 — M3", **over)
        cfg("M7", f"bukva_{name}", "../a0.yaml", BUKVA, STEPS["bukva"], SEEDS3, FOLDS5, "confirmation on Bukva", **over)
    # 10.4 item 11: ablations on Bukva, 1 seed × 5 folds; paired with M1/bukva_a0 seed 0
    for name, over in (("a_bez_grafa", {"model": {"graph": False}}), ("a_dalnie", {"model": {"far_edges": False}}),
                       ("a_bez_tokenov", {"model": {"part_tokens": False}}), ("a_ugly", {"model": {"hand_angles": True}}),
                       ("a_obshchie_kisti", {"model": {"shared_hands": True}}), ("a_maskbn", {"model": {"masked_bn": True}})):
        cfg("M7", f"bukva_{name}", "../a0.yaml", BUKVA, STEPS["bukva"], SEED1, FOLDS5, "ablation on Bukva", **over)
    # 10.1 item 2: A-dominant with swapping of symmetric face pairs (10.9 item 22)
    for ds, data in (("slovo", SLOVO), ("bukva", BUKVA)):
        cfg("M7", f"{ds}_a_dominant2", "../a0.yaml", data, STEPS[ds], SEED1, FOLDS5, "A-dominant, face pairs",
            dominant={"mode": "detected"})
    # 10.5 item 13 (v1.4): two large points of M5, Slovo 1 seed × 5 folds
    for name, over in (("d256_n6", {"d_model": 256, "n_layers": 6}), ("d384_n8", {"d_model": 384, "n_layers": 8})):
        cfg("M7", f"slovo_{name}", "../a0.yaml", SLOVO, STEPS["slovo"], SEED1, FOLDS5, "M5, large point", model=over)


SELECT = ROOT / "reports/M8_select.json"  # M8.1 recipe choice and M8.2 decision — scripts/m8_select.py, after the Slovo runs
M8_MODELS = ("stgcn", "slgcn", "e1_transformer")
_E1W = {"aug": {"window": "e1"}, "dominant": {"mode": "detected"}, "loss": E1REC["loss"]}
# SPEC_E1 v0.2 recipe: graph models take the MPE input — E1 spatial augmentations (E1 normalisation) do not apply to it
M8_RECIPES = {"stgcn": {"mpkrec": {}, "e1rec": _E1W}, "slgcn": {"mpkrec": {}, "e1rec": _E1W},
              "e1_transformer": {"mpkrec": {}, "e1rec": E1REC}}


def merge(*ds: dict) -> dict:
    """Merge of overrides per section (section → keys)."""
    out = {}
    for d in ds:
        for k, v in d.items():
            out[k] = {**out.get(k, {}), **v}
    return out


def m8() -> None:
    """Series M8 (SPEC_MPK §11.2)."""
    # 11.2 item 1: code version check — A0 on the current commit; paired with M1/slovo_a0 seed 0 (code 5b83100)
    cfg("M8", "slovo_a0_recheck", "../a0.yaml", SLOVO, STEPS["slovo"], SEED1, FOLDS5, "M8.0: A0 on the current commit")
    sel = json.loads(SELECT.read_text()) if SELECT.is_file() else {}
    ema = {"train": {"ema": True}}
    # 11.2 item 2 (M8.1): baselines with EMA on two recipes; Bukva — on the recipe best on Slovo VALIDATION (m8_select.py)
    for m in M8_MODELS:
        for rec, over in M8_RECIPES[m].items():
            cfg("M8", f"m81_slovo_{m}_{rec}", f"../models/{m}.yaml", SLOVO, STEPS["slovo"], SEEDS3, FOLDS5,
                f"M8.1: {m}, recipe {rec}, EMA", **merge(ema, over))
        if "recipe" in sel:
            rec = sel["recipe"][m]["best"]
            cfg("M8", f"m81_bukva_{m}_{rec}", f"../models/{m}.yaml", BUKVA, STEPS["bukva"], SEEDS3, FOLDS5,
                f"M8.1: {m}, recipe {rec} (best on Slovo validation), EMA", **merge(ema, M8_RECIPES[m][rec]))
    # 11.2 item 3 (M8.2): A1 with the E1 window; paired with A1 seed 0 (M3/slovo_a_ema, M7/bukva_a_ema); +2 seeds per m8_select.py
    seeds = [0, 1, 2] if sel.get("window", {}).get("confirm") else SEED1
    for ds, data in (("slovo", SLOVO), ("bukva", BUKVA)):
        cfg("M8", f"m82_{ds}_a1_okno_e1", "../a0.yaml", data, STEPS[ds], seeds, FOLDS5, "M8.2: A1 + E1 window",
            **merge(ema, {"aug": {"window": "e1"}}))
    # 11.2 item 4 (M8.3): A1-large (D 256, N 6), 3 × 5
    big = {"model": {"d_model": 256, "n_layers": 6}}
    for ds, data in (("slovo", SLOVO), ("bukva", BUKVA)):
        cfg("M8", f"m83_{ds}_a1_big", "../a0.yaml", data, STEPS[ds], SEEDS3, FOLDS5, "M8.3: A1-large", **merge(ema, big))
    # M8.5 (requested for article 1): graph ablations on A1, 3 × 5; paired with A1 (M3+M7/slovo_a_ema, M7/bukva_a_ema)
    for name, over in (("bez_grafa", {"model": {"graph": False}}), ("bez_tokenov", {"model": {"part_tokens": False}}),
                       ("dalnie", {"model": {"far_edges": False}})):
        for ds, data in (("slovo", SLOVO), ("bukva", BUKVA)):
            cfg("M8", f"m85_{ds}_a1_{name}", "../a0.yaml", data, STEPS[ds], SEEDS3, FOLDS5, "M8.5: ablation on A1",
                **merge(ema, over))


def m9() -> None:
    """Series M9: M9.3 — official Slovo split on A1 (the other M9 conditions are pilot transfer and are not published)."""
    ema = {"train": {"ema": True}}
    off = dset("slovo", "slovo_official", True, disjoint=[["train", "val"]])
    cfg("M9", "slovo_official_a1", "../a0.yaml", off, budget("slovo_official"), SEEDS3, ["main"],
        "M9.3: official Slovo split, A1", **ema)


def main() -> None:
    # --- E1-finish: baselines on the 5 folds of the SD-5 protocol, 3 seeds (§0, §5.1)
    for ds, data in (("slovo", SLOVO), ("bukva", BUKVA)):
        for m in MODELS:
            cfg("E1F", f"{ds}_{m}", f"../models/{m}.yaml", data, STEPS[ds], SEEDS3, FOLDS5, f"baseline {m}")
    # --- M1: MPE A0 on the same folds; official Slovo split — only for comparison with the literature
    for ds, data in (("slovo", SLOVO), ("bukva", BUKVA)):
        cfg("M1", f"{ds}_a0", "../a0.yaml", data, STEPS[ds], SEEDS3, FOLDS5, "MPE A0")
    off = dset("slovo", "slovo_official", True, disjoint=[["train", "val"]])
    for cond, base in (("slovo_official_a0", "../a0.yaml"), ("slovo_official_e1_transformer", "../models/e1_transformer.yaml")):
        cfg("M1", cond, base, off, budget("slovo_official"), SEEDS3, ["main"],
            "official Slovo split (train and test signers overlap): vs MViTv2 65.1 % and E1.2 61.9 %")
    # --- M2: 2×2 bridge on Slovo; cells (E1, E1) = E1F/slovo_e1_transformer, (MPE, MPE) = M1/slovo_a0
    cfg("M2", "slovo_e1tr_mpkin", "../models/e1tr_mpkin.yaml", SLOVO, STEPS["slovo"], SEEDS3, FOLDS5,
        "E1 Transformer on the MPE input (85 landmarks, N2)")
    cfg("M2", "slovo_mpk_e1in", "../models/mpk_e1in.yaml", SLOVO, STEPS["slovo"], SEEDS3, FOLDS5,
        "MPE on the E1 input (E1 values: 48 of 67 landmarks, no face; norm: none)")
    # --- M6: pretraining on ALL records of the source (§5.0 item 2), one per seed
    for cond, split, ds, inward in (("pretrain_slovo", "slovo_pretrain_all", "slovo", True),
                                    ("pretrain_bukva", "bukva_pretrain_all", "bukva", False)):
        cfg("M6", cond, "../a0.yaml", dset(ds, split, inward, disjoint=[["train", "val"]], has_test=False),
            budget(split), SEEDS3, ["all"], "pretraining on all records; 5 % of signers — checkpoint selection")
    sets = {ds: dset(ds, f"{ds}_pretrain_all", inward, disjoint=[["train", "val"]], has_test=False)[0]
            | {"fold": "all", "boundary_inward_only": inward} for ds, inward in (("slovo", True), ("bukva", False))}
    cfg("M6", "pretrain_slovo_bukva", "../a0.yaml", ({"sets": sets}, "per_set"),
        math.ceil(100 * sum(n_train(f"{d}_pretrain_all") for d in sets) / 128), SEEDS3, ["all"],
        "multilingual pretraining Slovo + Bukva (per-dataset heads, §3.7)")
    # Slovo → Bukva ladder simulation: 1, 3, 10, all records per class; "all/from scratch" = M1/bukva_a0
    for shots in ("k1", "k3", "k10", "all"):
        split = "bukva_p5" if shots == "all" else f"bukva_p5_k{shots[1:]}"
        data = dset("bukva", split, False, partial=shots != "all")
        for name, sc in (("scratch", None), ("slovo_probe", True), ("slovo_ft", False)):
            if shots == "all" and sc is None:
                continue
            over = {} if sc is None else {"finetune": ft("pretrain_slovo", STEPS["bukva"], sc)}
            cfg("M6", f"bukva_{shots}_{name}", "../a0.yaml", data, STEPS["bukva"], SEEDS3, FOLDS5,
                "ladder simulation: source Slovo, target Bukva", **over)
    # --- M4 (N2) and M3 (architecture): one lever vs A0, 1 seed × 5 Slovo folds; paired with M1/slovo_a0 seed 0
    m4 = {"a_telo": {"model": {"features": ["body", "mask"]}}, "a_kist": {"model": {"features": ["local", "mask"]}},
          "a_maska": {"model": {"features": ["body", "local"]}}, "a_z": {"model": {"use_z": True}},
          "a_nrm_kadr": {"model": {"norm": "frame"}}, "a_bez_nrm": {"model": {"norm": "none"}},
          "a_dominant": {"dominant": {"mode": "detected"}}, "a_lico": {"model": {"use_face": False}},
          "a_ugly": {"model": {"hand_angles": True}}}
    m3 = {"a_bez_grafa": {"model": {"graph": False}}, "a_uzly": {"model": {"hand_nodes": "alt"}},
          "a_dalnie": {"model": {"far_edges": False}}, "a_kosti": {"model": {"streams": ["J"]}},
          "a_dvizh": {"model": {"streams": ["J", "B", "V"]}}, "a_pozdnee": {"model": {"fusion": "late"}},
          "a_bez_tokenov": {"model": {"part_tokens": False}}, "a_transf": {"model": {"temporal": "transformer"}},
          "a_bez_conv": {"model": {"tconv": False}}, "a_pul": {"model": {"pool": "mean"}},
          "a_bez_augm": {"train": {"augment": False}}, "a_bez_vspom": {"loss": {"lambda_emb": 0.0, "beta_part": 0.0}},
          "a_obshchie_kisti": {"model": {"shared_hands": True}}, "a_maskbn": {"model": {"masked_bn": True}},
          "a_ema": {"train": {"ema": True}}}
    m5 = {"d128": {"model": {"d_model": 128}}, "d256": {"model": {"d_model": 256}},
          "n2": {"model": {"n_layers": 2}}, "n4": {"model": {"n_layers": 4}}, "t48": {"model": {"T": 48}}}
    for series, variants in (("M4", m4), ("M3", m3), ("M5", m5)):
        for name, over in variants.items():
            o = dict(over)
            if "train" in o:
                o["train"] = {**o["train"]}
            cfg(series, f"slovo_{name}", "../a0.yaml", SLOVO, STEPS["slovo"], SEED1, FOLDS5, "MPE variant, one lever vs A0", **o)
    # A-synth (§6): Bukva, small E1.4 "pre-top-up" subsets, equal budget of 661 steps (as E1.4); no aug / A0 / + synthetic
    for low in ("low10", "low30"):
        data = dset("bukva", f"do_dokachki/bukva_{low}", False, partial=True)
        for name, over in (("noaug", {"train": {"augment": False}}), ("aug", {}), ("synth", {"synth": {"enabled": True}})):
            cfg("M4", f"bukva_{low}_{name}", "../a0.yaml", data, 661, SEEDS3, ["main"],
                "A-synth on the E1.4 \"pre-top-up\" split (comparison with the E1.4 baseline)",
                **{**over, "train": {"compile": False, **over.get("train", {})}})

    m7()
    m8()
    m9()

    for series in ("E1F", "M1", "M2", "M6", "M4", "M3", "M5", "M7", "M8", "M9"):
        shutil.rmtree(ROOT / "configs" / series, ignore_errors=True)
    for rel, (note, c) in OUT.items():
        p = ROOT / "configs" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# {note}. Generated by scripts/make_configs.py — edit there.\n"
                     + yaml.safe_dump(c, allow_unicode=True, sort_keys=False, width=120))
    print(f"{len(OUT)} configs; budget: Slovo {STEPS['slovo']}, Bukva {STEPS['bukva']} steps")


if __name__ == "__main__":
    main()
