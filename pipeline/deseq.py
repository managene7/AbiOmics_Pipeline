"""AbiOmics v1.2 — differential expression and marker selection on a given set of runs.

v1.1 changes: DESeq2 gets integer expected counts (count matrix), never TPM; TPM is used only for
the max-TPM filter. DE runs on exactly the run IDs passed in (a CV fold's training part in nested
mode), and writes which runs it used (deseq_samples.csv) and what it was fed (deseq_input_summary.json).
Marker selection (changed 2026-10-27): a stress's up/down candidates exclude every gene that is a DEG of
any other stress in EITHER direction (v1.0 compared within one direction only, which let one gene be
drawn twice); then a seeded random draw of n up + n down per stress, failing with a clear message when
too few unique DEGs exist."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random

import numpy as np
import pandas as pd

from utils.utils import do_DESeq_inference, get_df_meta, list_to_txt

logger = logging.getLogger(__name__)


def _stable_key(x) -> str:
    return hashlib.sha256(str(x).encode()).hexdigest()


def run_deseq(cfg: dict, counts: pd.DataFrame, tpm: pd.DataFrame, labels: pd.DataFrame,
              run_ids: list[str], out_dir: str) -> tuple[dict, dict]:
    dc, de = cfg["data"], cfg["deseq"]
    ctrl_label = dc.get("control_label", "control")
    os.makedirs(out_dir, exist_ok=True)
    lab = labels.set_index("sample_id").loc[list(run_ids), "label"]
    ctrl = [r for r in run_ids if lab[r] == ctrl_label]
    deg_up, deg_down, used, summary = {}, {}, [], {"source": "count_file", "count_file": dc["count_file"],
                                                   "tpm_filter_file": dc["tpm_file"], "per_stress": {}}
    all_int = True
    for stress in dc["stress_types"]:
        st = [r for r in run_ids if lab[r] == stress]
        if len(ctrl) < 2 or len(st) < 2:
            raise ValueError(f"DE {stress}: needs >= 2 control and >= 2 stress runs (got {len(ctrl)}, {len(st)})")
        merged = ctrl + st
        keep = tpm.index[tpm[merged].max(axis=1) >= dc["tpm_threshold"]]
        cmat = counts.loc[keep, merged].T
        all_int &= bool(np.issubdtype(cmat.to_numpy().dtype, np.integer))
        _, up, down, _ = do_DESeq_inference(
            cmat, get_df_meta(ctrl, st), log2fc=de["log2fc_threshold"], padj=de["padj_threshold"],
            n_cpus=int(de.get("n_cpus", 16)), out_csv=os.path.join(out_dir, f"{stress}_DEG.csv"),
            out_png=os.path.join(out_dir, f"{stress}_volcano.png"), title=stress)
        deg_up[stress], deg_down[stress] = up, down
        used += [(r, ctrl_label, "control", stress) for r in ctrl] + [(r, stress, "treated", stress) for r in st]
        summary["per_stress"][stress] = {"n_control": len(ctrl), "n_stress": len(st), "n_genes_tested": int(len(keep)),
                                         "n_up": len(up), "n_down": len(down)}
        logger.info("  DE %-8s: %d ctrl vs %d stress, %d genes tested -> %d up, %d down",
                    stress, len(ctrl), len(st), len(keep), len(up), len(down))
    summary["all_integer"] = bool(all_int)
    summary["dtype"] = str(counts.dtypes.iloc[0])
    pd.DataFrame(used, columns=["run", "label", "condition", "contrast"]).to_csv(
        os.path.join(out_dir, "deseq_samples.csv"), index=False)
    with open(os.path.join(out_dir, "deseq_input_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    return deg_up, deg_down


def select_marker_genes(cfg: dict, deg_up: dict, deg_down: dict, all_gene_ids, seed: int, out_dir: str) -> list[str]:
    stress_types = cfg["data"]["stress_types"]
    n = int(cfg["deseq"]["n_deg_per_direction"])
    rng = random.Random(seed)
    genes = set(all_gene_ids)
    up_u, down_u = {}, {}
    for s in stress_types:
        up = set(deg_up[s]) & genes
        down = set(deg_down[s]) & genes
        # v1.1 (2026-10-27 user decision): strict stress-specificity - a gene that is a DEG of any other
        # stress in EITHER direction is excluded (v1.0 compared within one direction only, which let one
        # gene be drawn twice, e.g. salt down + cold up; full attempt 11, group_kfold fold 2: 157 of 160 unique).
        for o in set(stress_types) - {s}:
            other = set(deg_up[o]) | set(deg_down[o])
            up -= other
            down -= other
        up_u[s] = sorted(up, key=_stable_key)
        down_u[s] = sorted(down, key=_stable_key)
        if len(up_u[s]) < n or len(down_u[s]) < n:
            raise ValueError(f"marker selection {s}: {len(up_u[s])} unique up / {len(down_u[s])} unique down DEGs "
                             f"< n_deg_per_direction = {n}")
    up_sub, down_sub = {}, {}
    for s in stress_types:                         # same draw order as v1.0: down first, then up
        down_sub[s] = rng.sample(down_u[s], k=n)
        up_sub[s] = rng.sample(up_u[s], k=n)
    markers = [g for s in stress_types for g in down_sub[s]] + [g for s in stress_types for g in up_sub[s]]
    os.makedirs(out_dir, exist_ok=True)
    for s in stress_types:
        list_to_txt(deg_up[s], os.path.join(out_dir, f"{s}_DEG_up.txt"))
        list_to_txt(deg_down[s], os.path.join(out_dir, f"{s}_DEG_down.txt"))
        list_to_txt(up_u[s], os.path.join(out_dir, f"{s}_DEG_up_unique.txt"))
        list_to_txt(down_u[s], os.path.join(out_dir, f"{s}_DEG_down_unique.txt"))
        list_to_txt(up_sub[s], os.path.join(out_dir, f"{s}_DEG_up_sub.txt"))
        list_to_txt(down_sub[s], os.path.join(out_dir, f"{s}_DEG_down_sub.txt"))
    pd.DataFrame([{"stress": s, "unique_up": len(up_u[s]), "unique_down": len(down_u[s])} for s in stress_types]
                 ).to_csv(os.path.join(out_dir, "unique_deg_counts.csv"), index=False)
    logger.info("  markers: %d (%d stresses x %d down + %d up)", len(markers), len(stress_types), n, n)
    return markers