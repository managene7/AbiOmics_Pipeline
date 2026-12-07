"""AbiOmics v1.2 — cross-validation runner, evaluation and exports.

For every fold: features (DE -> markers -> min-max scaling) are fitted on the fold's training part
(nested) or once on the whole training pool (non-nested, the v1.0 behaviour); the perceptron is trained
with early stopping on the fold's validation runs; the best checkpoint predicts the fold's test runs
(and the held-out test set in holdout mode). Outputs (all inside outdir):
  folds.csv, predictions.csv, performance_cv_internal_test.csv,
  performance_independent_test.csv (holdout), performance_pooled.csv + performance_per_study.csv (group modes),
  fold_<k>/marker_genes.txt (+ DE tables when nested), deseq_global/ (non-nested), models/model_fold<k>.pth,
  loss_graph/, confusion matrices.
"""
from __future__ import annotations

import copy
import logging
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix, f1_score

from pipeline.deseq import run_deseq, select_marker_genes
from utils.train import train_one_fold
from utils.utils import list_to_txt, min_max_norm_TPM

logger = logging.getLogger(__name__)


def _flat_report(rep: dict, class_names: list[str]) -> dict:
    row = {}
    for cls in class_names + ["macro avg", "weighted avg"]:
        if cls in rep:
            for m in ("precision", "recall", "f1-score", "support"):
                row[f"{cls}_{m}"] = rep[cls].get(m, np.nan)
    row["accuracy_report"] = rep.get("accuracy", np.nan)
    return row


def _metrics(y, pred, class_names):
    n = len(class_names)
    rep = classification_report(y, pred, labels=list(range(n)), target_names=class_names,
                                zero_division=0, output_dict=True)
    row = {"n": int(len(y)), "accuracy": float(np.mean(np.asarray(y) == np.asarray(pred))),
           "macro_f1_present_classes": float(f1_score(y, pred, average="macro", labels=sorted(set(y)), zero_division=0)),
           "classes_present": ";".join(class_names[i] for i in sorted(set(y)))}
    row.update(_flat_report(rep, class_names))
    return row


def _summarise(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    num = [c for c in df.select_dtypes("number").columns if c != "fold" and not c.endswith("_support")
           and c not in ("n", "best_epoch", "last_epoch")]
    mean = {"fold": "Mean", **{c: df[c].mean() for c in num}}
    std = {"fold": "Std.", **{c: df[c].std() for c in num}}
    return pd.concat([df, pd.DataFrame([mean, std])], ignore_index=True)


def _plot_cm(cm, class_names, title, out, dpi, normalise=False):
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names).plot(
        ax=ax, cmap=plt.cm.Blues, values_format=".1f" if normalise else ".0f", colorbar=False)
    ax.set_title(title, fontsize=8)
    fig.savefig(out, bbox_inches="tight", dpi=dpi)
    plt.close(fig)


def run_cv(cfg: dict, folds: list, holdout: list, labels: pd.DataFrame, tpm: pd.DataFrame,
           counts: pd.DataFrame, outdir: str) -> dict:
    tc, seed = cfg["training"], int(cfg["random_seed"])
    nested = bool(cfg["cv"]["nested"])
    class_names = list(cfg["label_dic"].values())
    n_cls = cfg["n_classes"]
    lab = labels.set_index("sample_id")
    dpi, fmt = cfg["output"]["plot_dpi"], cfg["output"]["plot_format"]
    for sub in ("models", "loss_graph"):
        os.makedirs(os.path.join(outdir, sub), exist_ok=True)

    if not nested:
        pool = sorted({r for f in folds for role in ("train", "val", "test") for r in f[role]})
        if cfg["split"]["mode"] != "holdout":
            logger.warning("Non-nested features in a group split mode: DE sees the test studies (leakage).")
        gdir = os.path.join(outdir, "deseq_global")
        logger.info("DE once on the training pool (%d runs, non-nested)", len(pool))
        up, down = run_deseq(cfg, counts, tpm, labels, pool, gdir)
        g_markers = select_marker_genes(cfg, up, down, tpm.index, seed=seed, out_dir=gdir)
        _, g_mm = min_max_norm_TPM(tpm.loc[g_markers, pool])
        list_to_txt(g_markers, os.path.join(gdir, "marker_genes.txt"))

    perf_rows, hold_rows, pred_rows, fold_info = [], [], [], []
    hold_cm = np.zeros((n_cls, n_cls))
    for f in folds:
        k = f["fold"]
        fdir = os.path.join(outdir, f"fold_{k}")
        os.makedirs(fdir, exist_ok=True)
        logger.info("Fold %d: train %d | val %d | test %d", k, len(f["train"]), len(f["val"]), len(f["test"]))
        if nested:
            up, down = run_deseq(cfg, counts, tpm, labels, f["train"], fdir)
            markers = select_marker_genes(cfg, up, down, tpm.index, seed=seed + k, out_dir=fdir)
            _, mm = min_max_norm_TPM(tpm.loc[markers, f["train"]])
        else:
            markers, mm = g_markers, copy.deepcopy(g_mm)
        list_to_txt(markers, os.path.join(fdir, "marker_genes.txt"))
        mm = dict(mm)
        mm["marker_list"] = list(markers)

        def X(ids):
            xn, _ = min_max_norm_TPM(tpm.loc[markers, list(ids)], mm)
            return torch.FloatTensor(xn.values.T)

        def Y(ids):
            return torch.LongTensor(lab.loc[list(ids), "label_int"].to_numpy())

        ck = os.path.join(outdir, "models", f"model_fold{k}.pth")
        res = train_one_fold(X(f["train"]), Y(f["train"]), X(f["val"]), Y(f["val"]), X(f["test"]), Y(f["test"]),
                             mm, ck, N_EPOCH=tc["n_epochs"], early_stop_patience=tc["early_stop_patience"],
                             min_epoch=tc["min_epoch"], learning_rate=tc["learning_rate"], batch_num=tc["batch_size"],
                             cuda_vis_dev=tc["cuda_device"], label_dim=n_cls, class_names=class_names,
                             loss_png=os.path.join(outdir, "loss_graph", f"loss_fold{k}.png"), desc=f"fold {k}")
        model = res["model"]
        y_te = lab.loc[f["test"], "label_int"].to_numpy()
        p_te = res["test_output"]
        row = {"fold": k, "best_epoch": res["best_epoch"], "early_stopped": res["early_stopped"],
               "last_epoch": res["last_epoch"], "val_loss_best": res["val_loss"], "test_loss_best": res["test_loss"]}
        row.update(_metrics(y_te, p_te.argmax(1), class_names))
        perf_rows.append(row)
        # v1.1: inputs follow the model's device (cuda:<cuda_device> or cpu); X() builds CPU tensors.
        dev = next(model.parameters()).device
        with torch.no_grad():
            p_va = model(X(f["val"]).to(dev)).cpu().numpy()
        for s, ids, probs in (("val", f["val"], p_va), ("test", f["test"], p_te)):
            for r, pr in zip(ids, probs):
                pred_rows.append({"fold": k, "run": r, "set": s, "group": lab.loc[r, "group"],
                                  "true_label": int(lab.loc[r, "label_int"]), "pred_label": int(np.argmax(pr)),
                                  **{f"prob_{i}": float(pr[i]) for i in range(n_cls)}})
        if holdout:
            with torch.no_grad():
                p_h = model(X(holdout).to(dev)).cpu().numpy()
            y_h = lab.loc[holdout, "label_int"].to_numpy()
            hold_rows.append({"fold": k, **_metrics(y_h, p_h.argmax(1), class_names)})
            hold_cm += confusion_matrix(y_h, p_h.argmax(1), labels=list(range(n_cls)))
            for r, pr in zip(holdout, p_h):
                pred_rows.append({"fold": k, "run": r, "set": "holdout", "group": lab.loc[r, "group"],
                                  "true_label": int(lab.loc[r, "label_int"]), "pred_label": int(np.argmax(pr)),
                                  **{f"prob_{i}": float(pr[i]) for i in range(n_cls)}})
        fold_info.append({"fold": k, "best_epoch": res["best_epoch"], "early_stopped": bool(res["early_stopped"]),
                          "last_epoch": res["last_epoch"], "n_markers": len(markers),
                          "markers": list(markers), "min_max": mm, "checkpoint": ck,
                          "train": list(f["train"]), "test": list(f["test"])})
        logger.info("Fold %d: best epoch %s (early stop %s); test macro-F1 (present classes) %.3f",
                    k, res["best_epoch"], res["early_stopped"], row["macro_f1_present_classes"])

    _summarise(perf_rows).to_csv(os.path.join(outdir, "performance_cv_internal_test.csv"), index=False)
    pred = pd.DataFrame(pred_rows)
    pred.to_csv(os.path.join(outdir, "predictions.csv"), index=False)
    if holdout:
        _summarise(hold_rows).to_csv(os.path.join(outdir, "performance_independent_test.csv"), index=False)
        _plot_cm(hold_cm / len(folds), class_names, "Held-out test, mean over CV models",
                 os.path.join(outdir, f"confusion_matrix_holdout_avg.{fmt}"), dpi, normalise=True)
    else:
        te = pred[pred.set == "test"]
        pooled = _metrics(te["true_label"].to_numpy(), te["pred_label"].to_numpy(), class_names)
        pd.DataFrame([{"scope": "pooled over held-out studies", **pooled}]).to_csv(
            os.path.join(outdir, "performance_pooled.csv"), index=False)
        rows = []
        for g, sub in te.groupby("group"):
            rows.append({"group": g, "fold": int(sub["fold"].iloc[0]),
                         **_metrics(sub["true_label"].to_numpy(), sub["pred_label"].to_numpy(), class_names)})
        pd.DataFrame(rows).to_csv(os.path.join(outdir, "performance_per_study.csv"), index=False)
        _plot_cm(confusion_matrix(te["true_label"], te["pred_label"], labels=list(range(n_cls))), class_names,
                 "Held-out studies, pooled", os.path.join(outdir, f"confusion_matrix_pooled.{fmt}"), dpi)
    return {"folds": fold_info, "perf": perf_rows, "holdout": hold_rows}