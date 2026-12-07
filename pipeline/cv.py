"""AbiOmics v1.2 — fold definitions for every split mode.

make_folds(cfg, labels) -> (folds, holdout)
  folds   : list of {"fold": k (1-based), "train": [...], "val": [...], "test": [...], "unused": [...]}
            (train keeps the order used for mini-batches)
  holdout : list of run IDs never used in any fold (holdout mode only; [] otherwise)

holdout     — v1.0 design, same random-call sequence as v1.0 (Python random seeded with random_seed):
              per-class random held-out test set; the rest (n per class) is permuted with
              numpy default_rng(seed) and split by StratifiedKFold; each fold's held-out part is
              halved into validation (early stopping) and internal test, exactly as in v1.0.
group_kfold — outer StratifiedGroupKFold by study (group column); validation studies are drawn
              from the training studies only; optional balanced subsampling per class.
loso        — leave-one-study-out; otherwise as group_kfold.
holdout_biosample — the holdout rule with whole BioSamples as the sampling unit
              (see _holdout_biosample_folds).
"""
from __future__ import annotations

import hashlib
import logging
import random

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold

logger = logging.getLogger(__name__)


def _stable_key(x) -> str:
    return hashlib.sha256(str(x).encode()).hexdigest()


def _n_test(sc: dict, label: str, control_label: str) -> int:
    over = sc.get("test_overrides") or {}
    if label in over:
        return int(over[label])
    return int(sc["n_control_testing"] if label == control_label else sc["n_samples_testing"])


def _holdout_folds(cfg: dict, labels: pd.DataFrame):
    dc, sc, seed = cfg["data"], cfg["split"], int(cfg["random_seed"])
    ctrl = dc.get("control_label", "control")
    order = [ctrl] + list(dc["stress_types"])
    pools = {lab: labels.loc[labels["label"] == lab, "sample_id"].tolist() for lab in order}
    short = []
    for lab in order:
        n_tr = int(sc["n_control_training"] if lab == ctrl else sc["n_samples_training"])
        n_te = _n_test(sc, lab, ctrl)
        if n_tr + n_te > len(pools[lab]):
            short.append(f"{lab}: {len(pools[lab])} runs < {n_tr} training + {n_te} test")
    if short:
        raise ValueError("Split asks for more runs than available — " + "; ".join(short)
                         + " (reduce n_*_training or set split.test_overrides)")
    rng = random.Random(seed)            # identical call sequence to v1.0 (global random seeded once)
    train_ids, train_lab, holdout = [], [], []
    for lab in order:
        n_tr = int(sc["n_control_training"] if lab == ctrl else sc["n_samples_training"])
        tr = rng.sample(pools[lab], n_tr)
        rem = sorted(set(pools[lab]) - set(tr), key=_stable_key)
        te = rng.sample(rem, _n_test(sc, lab, ctrl))
        train_ids += tr
        train_lab += [lab] * len(tr)
        holdout += te
    lab_int = labels.set_index("sample_id")["label_int"]
    y = lab_int.loc[train_ids].to_numpy()
    perm = np.random.default_rng(seed).permutation(len(train_ids))      # = utils.data.dataloader(random_state=1)
    ids_p = [train_ids[i] for i in perm]
    y_p = y[perm]
    skf = StratifiedKFold(n_splits=int(cfg["cv"]["n_folds"]), shuffle=True, random_state=seed)
    folds = []
    for k, (i_tr, i_vt) in enumerate(skf.split(np.zeros(len(ids_p)), y_p), start=1):
        half = int(len(i_vt) / 2)
        folds.append({"fold": k, "train": [ids_p[i] for i in i_tr],
                      "val": [ids_p[i] for i in i_vt[:half]],
                      "test": [ids_p[i] for i in i_vt[half:]], "unused": []})
    return folds, holdout


def _group_folds(cfg: dict, labels: pd.DataFrame, mode: str):
    dc, sc, seed = cfg["data"], cfg["split"], int(cfg["random_seed"])
    ctrl = dc.get("control_label", "control")
    if labels["group"].isna().any():
        raise ValueError(f"split mode '{mode}' needs a group (study) column for every run in the label file")
    ids = labels["sample_id"].to_numpy()
    y = labels["label_int"].to_numpy()
    g = labels["group"].to_numpy()
    if mode == "loso":
        outer = LeaveOneGroupOut().split(ids, y, g)
    else:
        outer = StratifiedGroupKFold(n_splits=int(sc["n_group_folds"]), shuffle=True,
                                     random_state=seed).split(ids, y, g)
    n_val_splits = max(2, int(round(1.0 / float(sc.get("val_fraction_groups", 0.2)))))
    folds = []
    for k, (i_tr, i_te) in enumerate(outer, start=1):
        tr_lab = labels.iloc[i_tr]
        inner = StratifiedGroupKFold(n_splits=n_val_splits, shuffle=True, random_state=seed + k)
        j_fit, j_val = next(inner.split(tr_lab["sample_id"], tr_lab["label_int"], tr_lab["group"]))
        fit = tr_lab.iloc[j_fit]
        val = tr_lab.iloc[j_val]
        absent = sorted(set(labels["label"]) - set(fit["label"]))
        if absent:
            raise ValueError(f"fold {k}: class(es) {absent} absent from the training studies")
        rng = random.Random(seed + k)
        keep, unused = [], []
        for lab in [ctrl] + list(dc["stress_types"]):
            pool = sorted(fit.loc[fit["label"] == lab, "sample_id"], key=_stable_key)
            n_max = int(sc["n_control_training"] if lab == ctrl else sc["n_samples_training"])
            if sc.get("balance_training", True) and len(pool) > n_max:
                chosen = rng.sample(pool, n_max)
            else:
                chosen = pool
            keep += chosen
            unused += sorted(set(pool) - set(chosen))
        order = np.random.default_rng(seed + k).permutation(len(keep))
        folds.append({"fold": k, "train": [keep[i] for i in order],
                      "val": val["sample_id"].tolist(),
                      "test": labels.iloc[i_te]["sample_id"].tolist(), "unused": unused})
    return folds, []


def _holdout_biosample_folds(cfg: dict, labels: pd.DataFrame):
    """holdout_biosample: the holdout rule with whole BioSamples as the sampling unit.
    Same class order and random.Random(seed) stream as 'holdout'. Per class: BioSamples (units, ordered by a stable
    hash) are permuted with the stream; units are added whole to the training draw until n_training runs, then
    single-class units of the rest are added whole to the held-out set until n_testing runs. A BioSample with runs in
    more than one class never enters the held-out set. CV: StratifiedGroupKFold by BioSample; each fold's evaluation
    part is split by BioSample into validation and internal test with StratifiedGroupKFold(2)."""
    dc, sc, seed = cfg["data"], cfg["split"], int(cfg["random_seed"])
    ctrl = dc.get("control_label", "control")
    order = [ctrl] + list(dc["stress_types"])
    bmap = pd.read_csv(sc["biosample_file"], dtype=str).set_index("Run")["BioSample"]
    lab = labels.copy()
    lab["bs"] = bmap.reindex(lab["sample_id"]).to_numpy()
    if lab["bs"].isna().any():
        raise ValueError(f"{int(lab['bs'].isna().sum())} run(s) without a BioSample in {sc['biosample_file']}")
    n_cls = lab.groupby("bs")["label"].nunique()
    multi = set(n_cls[n_cls > 1].index)
    rng = random.Random(seed)
    train_ids, holdout = [], []

    def fill(units, target):
        chosen, n = [], 0
        for u in units:
            if n == target:
                break
            if n + len(u[1]) <= target:
                chosen.append(u)
                n += len(u[1])
        if n != target:
            raise ValueError(f"could not fill {target} runs from whole BioSamples (got {n})")
        return chosen

    for labname in order:
        n_tr = int(sc["n_control_training"] if labname == ctrl else sc["n_samples_training"])
        n_te = _n_test(sc, labname, ctrl)
        sub = lab[lab["label"] == labname]
        units = sorted(((b, sorted(g["sample_id"], key=_stable_key)) for b, g in sub.groupby("bs")),
                       key=lambda u: _stable_key(u[0]))
        units = rng.sample(units, len(units))
        tr = fill(units, n_tr)
        tr_b = {u[0] for u in tr}
        rest = [u for u in units if u[0] not in tr_b and u[0] not in multi]
        rest = rng.sample(sorted(rest, key=lambda u: _stable_key(u[0])), len(rest))
        te = fill(rest, n_te)
        train_ids += [r for u in tr for r in u[1]]
        holdout += [r for u in te for r in u[1]]
    li = lab.set_index("sample_id")
    perm = np.random.default_rng(seed).permutation(len(train_ids))
    ids_p = [train_ids[i] for i in perm]
    y_p = li.loc[ids_p, "label_int"].to_numpy()
    g_p = li.loc[ids_p, "bs"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=int(cfg["cv"]["n_folds"]), shuffle=True, random_state=seed)
    folds = []
    for k, (i_tr, i_vt) in enumerate(sgkf.split(np.zeros(len(ids_p)), y_p, g_p), start=1):
        inner = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed + k)
        j_a, j_b = next(inner.split(np.zeros(len(i_vt)), y_p[i_vt], g_p[i_vt]))
        folds.append({"fold": k, "train": [ids_p[i] for i in i_tr],
                      "val": [ids_p[i_vt[j]] for j in j_b], "test": [ids_p[i_vt[j]] for j in j_a], "unused": []})
    bs_of = li["bs"].to_dict()
    ho_b = {bs_of[r] for r in holdout}
    assert not (ho_b & {bs_of[r] for r in train_ids}), "a BioSample is in both held-out and CV"
    for f in folds:
        sb = {k: {bs_of[r] for r in f[k]} for k in ("train", "val", "test")}
        assert not (sb["train"] & sb["val"] or sb["train"] & sb["test"] or sb["val"] & sb["test"]), \
            f"fold {f['fold']}: a BioSample spans training / validation / test"
    logger.info("holdout_biosample: %d BioSamples (%d multi-class, never held out); holdout %d runs / %d BioSamples",
                lab["bs"].nunique(), len(multi), len(holdout), len(ho_b))
    return folds, holdout


def make_folds(cfg: dict, labels: pd.DataFrame):
    mode = cfg["split"]["mode"]
    if mode == "holdout":
        folds, holdout = _holdout_folds(cfg, labels)
    elif mode == "holdout_biosample":
        folds, holdout = _holdout_biosample_folds(cfg, labels)
    elif mode in ("group_kfold", "loso"):
        folds, holdout = _group_folds(cfg, labels, mode)
    else:
        raise ValueError(f"unknown split.mode '{mode}' (holdout | holdout_biosample | group_kfold | loso)")
    for f in folds:
        s = {r: set(f[r]) for r in ("train", "val", "test")}
        assert not (s["train"] & s["val"] or s["train"] & s["test"] or s["val"] & s["test"]), f"fold {f['fold']} overlaps"
        assert not (set(holdout) & (s["train"] | s["val"] | s["test"])), f"fold {f['fold']} touches the holdout"
    logger.info("Split mode %s: %d fold(s); holdout %d run(s); fold sizes (train/val/test) %s", mode, len(folds),
                len(holdout), [(len(f["train"]), len(f["val"]), len(f["test"])) for f in folds][:10])
    return folds, holdout


def folds_table(folds: list, holdout: list, labels: pd.DataFrame) -> pd.DataFrame:
    lab = labels.set_index("sample_id")
    rows = []
    for f in folds:
        for role in ("train", "val", "test", "unused"):
            for r in f[role]:
                rows.append((r, f["fold"], role))
    rows += [(r, 0, "holdout") for r in holdout]
    df = pd.DataFrame(rows, columns=["run", "fold", "role"])
    df["label"] = lab.loc[df["run"], "label"].to_numpy()
    df["label_int"] = lab.loc[df["run"], "label_int"].to_numpy()
    df["group"] = lab.loc[df["run"], "group"].to_numpy()
    return df[["run", "label", "label_int", "group", "fold", "role"]]