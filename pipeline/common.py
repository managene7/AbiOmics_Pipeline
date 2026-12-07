"""AbiOmics v1.2 — config, seeds, logging, output folders, provenance."""
from __future__ import annotations

import ast
import importlib
import logging
import os
import platform
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

logger = logging.getLogger(__name__)
VERSION = "1.2"


def load_config(path: str | Path = "config/config.yaml") -> dict:
    with open(path, "r") as fh:
        cfg = yaml.safe_load(fh)
    st = cfg["data"]["stress_types"]
    if isinstance(st, str):
        cfg["data"]["stress_types"] = ast.literal_eval(st)
    ctrl = cfg["data"].get("control_label", "control")
    if ctrl in cfg["data"]["stress_types"]:
        raise ValueError("control_label must not be one of stress_types")
    mode = cfg.get("split", {}).get("mode", "holdout")
    if mode not in ("holdout", "holdout_biosample", "group_kfold", "loso"):
        raise ValueError(f"split.mode '{mode}' unknown (holdout | holdout_biosample | group_kfold | loso)")
    cfg["label_dic"] = {0: "Control"}
    for i, s in enumerate(cfg["data"]["stress_types"]):
        cfg["label_dic"][i + 1] = s
    cfg["n_classes"] = len(cfg["label_dic"])
    cfg["_config_path"] = str(path)
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    logger.info("Random seed set to %d", seed)


def setup_logging(level: int = logging.INFO, log_file: str | None = None) -> None:
    fmt = "%(asctime)s  %(levelname)-8s  %(name)s — %(message)s"
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        handlers.append(logging.FileHandler(log_file, mode="a", encoding="utf-8"))
    logging.basicConfig(level=level, format=fmt, datefmt="%Y-%m-%d %H:%M:%S", handlers=handlers, force=True)
    for noisy in ("matplotlib", "PIL", "numba"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def ensure_outdir(outdir: str) -> None:
    for d in (outdir, os.path.join(outdir, "models"), os.path.join(outdir, "loss_graph")):
        os.makedirs(d, exist_ok=True)


def package_versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for m in ("numpy", "pandas", "scipy", "sklearn", "torch", "pydeseq2", "shap", "matplotlib", "yaml"):
        try:
            out[m] = getattr(importlib.import_module(m), "__version__", "?")
        except Exception:
            out[m] = "missing"
    return out