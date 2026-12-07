"""
run_AbiOmics.py — AbiOmics stress classifier, v1.2
===================================================
Stages
  1. Load + validate  — TPM and expected-count matrices, labels (optional BioProject column)
  2. Folds            — holdout | holdout_biosample | group_kfold | loso  (pipeline/cv.py)
  3-5. Per fold       — DE on counts -> stress-unique markers -> min-max scaling (inside the fold's
                        training part when cv.nested is true) -> perceptron with early stopping ->
                        best-checkpoint evaluation (fold test; held-out test in holdout mode)
  6. SHAP             — per fold, combined ranking with fold stability

Usage (from this folder)
  python run_AbiOmics.py --outdir results/run1
  python run_AbiOmics.py --config config/config.yaml --mode group_kfold --outdir results/gkf
  python run_AbiOmics.py --mode loso --outdir results/loso
  python run_AbiOmics.py --no-nested --outdir results/v10_like      # v1.0 feature fitting
  python run_AbiOmics.py --dry-run --outdir results/dry              # folds + first DE only
"""
from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import shutil
import sys

import yaml

from pipeline.common import VERSION, ensure_outdir, load_config, package_versions, set_seed, setup_logging
from pipeline.cv import folds_table, make_folds
from pipeline.data import load_labels, load_matrices
from pipeline.deseq import run_deseq, select_marker_genes
from pipeline.shap_analysis import run_shap
from pipeline.training import run_cv

logger = logging.getLogger("abiomics")


def parse_args():
    p = argparse.ArgumentParser(description="AbiOmics v1.2 stress classifier",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--config", default="config/config.yaml")
    p.add_argument("--outdir", default=None, help="output folder (default: output.export_path)")
    p.add_argument("--mode", choices=["holdout", "holdout_biosample", "group_kfold", "loso"], default=None, help="override split.mode")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--nested", dest="nested", action="store_true", default=None, help="DE/markers/scaling inside each fold")
    g.add_argument("--no-nested", dest="nested", action="store_false", help="fit features once on the training pool (v1.0)")
    p.add_argument("--dry-run", action="store_true", help="stop after the folds and the first DE + marker selection")
    p.add_argument("--max-folds", type=int, default=None, help="run only the first N folds (debugging)")
    p.add_argument("--skip-shap", action="store_true")
    p.add_argument("--log-file", default=None)
    p.add_argument("--cuda-device", type=int, default=None, help="override training.cuda_device (GPU index)")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    cfg = load_config(a.config)
    if a.mode:
        cfg["split"]["mode"] = a.mode
    if a.nested is not None:
        cfg["cv"]["nested"] = a.nested
    if a.cuda_device is not None:
        cfg["training"]["cuda_device"] = a.cuda_device
    outdir = a.outdir or cfg["output"]["export_path"]
    ensure_outdir(outdir)
    setup_logging(log_file=a.log_file or os.path.join(outdir, "run.log"))
    set_seed(int(cfg["random_seed"]))
    started = datetime.datetime.now().isoformat(timespec="seconds")
    info = {"version": VERSION, "started": started, "command": " ".join(sys.argv), "config": a.config,
            "mode": cfg["split"]["mode"], "nested": bool(cfg["cv"]["nested"]), "seed": int(cfg["random_seed"]),
            "n_deg_per_direction": int(cfg["deseq"]["n_deg_per_direction"]), "packages": package_versions(),
            "inputs": {k: cfg["data"][k] for k in ("tpm_file", "count_file", "id_file")}}
    with open(os.path.join(outdir, "config_used.yaml"), "w") as fh:
        yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_") and k not in ("label_dic", "n_classes")},
                       fh, sort_keys=False)
    logger.info("AbiOmics v%s | mode %s | nested %s | seed %s | outdir %s", VERSION, info["mode"], info["nested"],
                info["seed"], outdir)

    labels = load_labels(cfg)
    tpm, counts = load_matrices(cfg, labels)
    folds, holdout = make_folds(cfg, labels)
    if a.max_folds:
        folds = folds[: a.max_folds]
        info["max_folds"] = a.max_folds
    folds_table(folds, holdout, labels).to_csv(os.path.join(outdir, "folds.csv"), index=False)
    info["n_folds"] = len(folds)
    info["n_holdout"] = len(holdout)

    if a.dry_run:
        f = folds[0]
        ids = f["train"] if cfg["cv"]["nested"] else sorted({r for x in folds for k in ("train", "val", "test") for r in x[k]})
        d = os.path.join(outdir, "dry_run_deseq")
        up, down = run_deseq(cfg, counts, tpm, labels, ids, d)
        mk = select_marker_genes(cfg, up, down, tpm.index, seed=int(cfg["random_seed"]) + 1, out_dir=d)
        info.update({"dry_run": True, "dry_run_markers": len(mk)})
    else:
        res = run_cv(cfg, folds, holdout, labels, tpm, counts, outdir)
        info["folds"] = [{k: v for k, v in fi.items() if k in ("fold", "best_epoch", "early_stopped", "last_epoch", "n_markers")}
                         for fi in res["folds"]]
        if cfg["shap"].get("run", True) and not a.skip_shap:
            run_shap(cfg, res, tpm, holdout, outdir)
            info["shap"] = True
    info["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    with open(os.path.join(outdir, "run_info.json"), "w") as fh:
        json.dump(info, fh, indent=1, default=str)
    logger.info("Done. Outputs in %s", outdir)


if __name__ == "__main__":
    main()