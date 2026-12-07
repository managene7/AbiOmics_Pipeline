"""AbiOmics v1.2 — SHAP (GradientExplainer) per CV fold.

v1.1: each fold keeps its own marker set (nested feature selection), so SHAP is computed per fold
with that fold's checkpoint, a background of n_background runs drawn (seeded) from the fold's training
part, and the explained set = held-out test (holdout mode) or the fold's test studies (group modes).
Per-fold rankings are combined into one table: mean |SHAP| over the folds in which a gene was a marker,
the number of such folds, and the number of folds in which the gene ranked in the class top_n (stability).
"""
from __future__ import annotations

import logging
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch

from utils.models import SingleLayerPerceptron
from utils.train import EarlyStopping
from utils.utils import min_max_norm_TPM

logger = logging.getLogger(__name__)


def normalise_shap(raw, n_features: int) -> list[np.ndarray]:
    if isinstance(raw, np.ndarray) and raw.ndim == 3:
        return [raw[:, :, c] for c in range(raw.shape[2])]
    out = []
    for arr in raw:
        arr = np.array(arr)
        if arr.ndim == 2 and arr.shape[0] == n_features and arr.shape[1] != n_features:
            arr = arr.T
        out.append(arr)
    return out


def run_shap(cfg: dict, cv_result: dict, tpm: pd.DataFrame, holdout: list, outdir: str) -> pd.DataFrame:
    sc, seed = cfg["shap"], int(cfg["random_seed"])
    class_names = list(cfg["label_dic"].values())
    n_cls, top_n = cfg["n_classes"], int(sc["top_n_genes"])
    rows = []
    for fi in cv_result["folds"]:
        k, markers, mm = fi["fold"], fi["markers"], fi["min_max"]
        # v1.1: the checkpoint is read straight onto shap.device (default "cpu"); no GPU is touched
        # when SHAP runs on the CPU, whatever training.cuda_device says.
        dev = torch.device(str(sc.get("device", "cpu")))
        state = torch.load(fi["checkpoint"], weights_only=True, map_location=dev)
        model = SingleLayerPerceptron(dim1=len(markers), label_dim=n_cls)
        mkeys = model.state_dict().keys()
        model.load_state_dict({kk: v for kk, v in state.items() if kk in mkeys})
        model = model.to(dev).eval()
        x_tr, _ = min_max_norm_TPM(tpm.loc[markers, fi["train"]], mm)
        explain_ids = list(holdout) if holdout else list(fi["test"])
        x_ex, _ = min_max_norm_TPM(tpm.loc[markers, explain_ids], mm)
        g = torch.Generator().manual_seed(seed + k)
        idx = torch.randperm(x_tr.shape[1], generator=g)[: int(sc["n_background"])]
        bg = torch.FloatTensor(x_tr.values.T)[idx].to(dev)
        vals = normalise_shap(shap.GradientExplainer(model, bg).shap_values(torch.FloatTensor(x_ex.values.T).to(dev)),
                              len(markers))
        fdir = os.path.join(outdir, f"fold_{k}")
        for c, cname in enumerate(class_names):
            mean_abs = np.abs(vals[c]).mean(axis=0)
            order = np.argsort(mean_abs)[::-1]
            rank = np.empty_like(order)
            rank[order] = np.arange(1, len(order) + 1)
            for gi, gene in enumerate(markers):
                rows.append({"fold": k, "class": cname, "gene": gene, "mean_abs_shap": float(mean_abs[gi]),
                             "rank": int(rank[gi])})
            pd.DataFrame(vals[c], index=explain_ids, columns=markers).to_csv(
                os.path.join(fdir, f"SHAP_values_{cname}.csv"))
        logger.info("SHAP fold %d: background %d, explained %d runs", k, len(bg), len(explain_ids))
    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(outdir, "SHAP_gene_ranking_per_fold.csv"), index=False)
    n_folds = per["fold"].nunique()
    comb = (per.assign(in_top=per["rank"] <= top_n)
               .groupby(["class", "gene"])
               .agg(mean_abs_shap=("mean_abs_shap", "mean"), n_folds_marker=("fold", "nunique"),
                    n_folds_top=("in_top", "sum"))
               .reset_index())
    comb["top_n"] = top_n
    comb["n_folds_total"] = n_folds
    comb["stability_top"] = comb["n_folds_top"] / n_folds
    comb = comb.sort_values(["class", "mean_abs_shap"], ascending=[True, False])
    comb.to_csv(os.path.join(outdir, "SHAP_gene_ranking_combined.csv"), index=False)
    fig, axes = plt.subplots(1, n_cls, figsize=(2.2 * n_cls, 3.6))
    for ax, cname in zip(axes, class_names):
        t = comb[comb["class"] == cname].head(top_n)[::-1]
        ax.barh(t["gene"], t["mean_abs_shap"], color="#0072B2")
        ax.set_title(cname, fontsize=8)
        ax.tick_params(labelsize=5)
        ax.set_xlabel("Mean |SHAP|", fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"SHAP_top_genes_combined.{cfg['output']['plot_format']}"),
                dpi=cfg["output"]["plot_dpi"], bbox_inches="tight")
    plt.close(fig)
    return comb