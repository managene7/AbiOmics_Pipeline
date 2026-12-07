#!/usr/bin/env python3
"""Held-out ensemble statistics for an AbiOmics run in holdout or holdout_biosample mode.

Soft-vote ensemble: for every held-out run, the mean of the fold models' sigmoid outputs; the class with the
highest mean is the prediction. Reports accuracy, macro-F1 and per-class precision / recall / F1, a
class-stratified bootstrap 95% CI of macro-F1 (runs resampled with replacement within each true class) and a
label-permutation P (true labels permuted, predictions fixed; P = (n_null >= observed + 1) / (n_perm + 1)).
Random numbers come from one numpy default_rng(seed) stream: all bootstrap resamples first, then the permutations.

Usage (from the repository folder):
  python analysis/heldout_ensemble_stats.py --run results/article_run \
      --biosample-map data/20261031_run_biosample_map_v3.csv --out results/article_run_stats
"""
import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

K = list(range(5))
NAMES = ["Control", "Salt", "Cold", "Heat", "Drought"]


def mf1(y, p):
    """Macro-F1 over the five classes (fast, for resampling); 0 for a class absent from truth and prediction."""
    cm = np.zeros((5, 5))
    np.add.at(cm, (y, p), 1)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    den = 2 * tp + fp + fn
    return float(np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0).mean())


def as_json(o):
    return o.item() if hasattr(o, "item") else str(o)


def main():
    ap = argparse.ArgumentParser(description="AbiOmics held-out ensemble statistics")
    ap.add_argument("--run", required=True, help="output folder of run_AbiOmics.py")
    ap.add_argument("--out", required=True, help="folder for the statistics")
    ap.add_argument("--biosample-map", default=None, help="Run,BioSample CSV; checks that no BioSample is shared")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--n-perm", type=int, default=10000)
    a = ap.parse_args()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    pred = pd.read_csv(run / "predictions.csv")
    folds = pd.read_csv(run / "folds.csv")
    lab_map = folds.drop_duplicates("label_int").set_index("label_int")["label"].sort_index().to_dict()
    if [str(lab_map[i]).lower() for i in K] != [n.lower() for n in NAMES]:
        raise SystemExit(f"unexpected class order in folds.csv: {lab_map}")
    holdout = set(folds.loc[folds["role"] == "holdout", "run"])
    if not holdout:
        raise SystemExit("folds.csv has no held-out runs (run in holdout or holdout_biosample mode)")
    pool = folds.loc[folds["role"] != "holdout"]
    grp = folds.drop_duplicates("run").set_index("run")["group"]
    S = {"seed": a.seed, "n_boot": a.n_boot, "n_perm": a.n_perm, "n_holdout": len(holdout),
         "n_cv_pool_runs": int(pool["run"].nunique())}
    if a.biosample_map:
        bm = pd.read_csv(a.biosample_map).set_index("Run")["BioSample"]
        shared = set(bm.reindex(sorted(holdout))) & set(bm.reindex(sorted(set(pool["run"]))))
        S["biosamples_shared_heldout_cv"] = len(shared)
        if shared:
            raise SystemExit(f"{len(shared)} BioSample(s) shared between held-out and CV runs")

    cols = [f"prob_{i}" for i in K]
    rows = []
    for k in sorted(pred["fold"].unique()):
        for name, sub in (("internal CV test", pred[(pred["fold"] == k) & (pred["set"] == "test")]),
                          ("held-out", pred[(pred["fold"] == k) & (pred["set"] == "holdout")])):
            yk, pk = sub["true_label"].astype(int), sub["pred_label"].astype(int)
            rows.append({"set": name, "fold_model": int(k), "n_runs": len(sub), "accuracy": accuracy_score(yk, pk),
                         "macro_f1": f1_score(yk, pk, labels=K, average="macro", zero_division=0)})
    A = pd.DataFrame(rows)
    S["per_fold"] = A.groupby("set").agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
                                         accuracy_mean=("accuracy", "mean")).reset_index().to_dict(orient="records")

    ho = pred[pred["set"] == "holdout"]
    ens = ho.groupby("run")[cols].mean()
    ens["true_label"] = ho.groupby("run")["true_label"].first().astype(int)
    ens["n_models"] = ho.groupby("run").size()
    ens["pred_label"] = ens[cols].to_numpy().argmax(1)
    ens["group"] = grp.reindex(ens.index).to_numpy()
    y, p = ens["true_label"].to_numpy(), ens["pred_label"].to_numpy()
    acc = accuracy_score(y, p)
    macro = f1_score(y, p, labels=K, average="macro", zero_division=0)
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=K, zero_division=0)
    idx = [np.where(y == c)[0] for c in K]
    boot = np.array([mf1(y[ii], p[ii]) for ii in
                     (np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in idx]) for _ in range(a.n_boot))])
    ci = np.percentile(boot, [2.5, 97.5])
    null = np.array([mf1(rng.permutation(y), p) for _ in range(a.n_perm)])
    p_perm = (np.sum(null >= macro) + 1) / (a.n_perm + 1)
    nlo, nhi = np.percentile(null, [2.5, 97.5])
    S["ensemble"] = {"n_runs": int(len(y)), "n_correct": int((y == p).sum()), "accuracy": acc, "macro_f1": macro,
                     "ci95": ci.tolist(), "per_class_f1": dict(zip(NAMES, f1.tolist())),
                     "per_class_precision": dict(zip(NAMES, pr.tolist())),
                     "per_class_recall": dict(zip(NAMES, rc.tolist())), "support": dict(zip(NAMES, sup.tolist())),
                     "null_mean": float(null.mean()), "null_95": [float(nlo), float(nhi)],
                     "null_max": float(null.max()), "p_perm": float(p_perm)}
    S["misclassified"] = [{"run": r, "group": g["group"], "true": NAMES[int(g["true_label"])],
                           "predicted": NAMES[int(g["pred_label"])]} for r, g in ens[y != p].iterrows()]
    S["versions"] = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__}

    A.to_csv(out / "heldout_per_fold_metrics.csv", index=False)
    e = ens.reset_index().rename(columns={f"prob_{i}": f"mean_output_{NAMES[i]}" for i in K})
    e["true"] = [NAMES[i] for i in e["true_label"]]
    e["predicted"] = [NAMES[i] for i in e["pred_label"]]
    e.to_csv(out / "heldout_ensemble_per_run.csv", index=False)
    pd.DataFrame(confusion_matrix(y, p, labels=K), index=NAMES, columns=NAMES).rename_axis("true_class").to_csv(
        out / "heldout_ensemble_confusion.csv")
    (out / "heldout_ensemble_summary.json").write_text(json.dumps(S, indent=1, default=as_json))
    print(json.dumps(S["ensemble"], indent=1, default=as_json))


if __name__ == "__main__":
    main()
