"""AbiOmics v1.2 — data loading and validation.

v1.1 changes: reads the expected-count matrix next to the TPM matrix (DE uses counts),
accepts an optional third label column (study / BioProject) for the group split modes,
and validates matrices and labels before anything else runs."""
from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def label_to_int(cfg: dict) -> dict[str, int]:
    dc = cfg["data"]
    m = {dc.get("control_label", "control"): 0}
    for i, s in enumerate(dc["stress_types"]):
        m[s] = i + 1
    return m


def load_labels(cfg: dict) -> pd.DataFrame:
    """Label file without header: sample_ID, label[, group]. Returns sample_id, label, label_int, group."""
    dc = cfg["data"]
    path = os.path.join(dc["data_path"], dc["id_file"])
    raw = pd.read_csv(path, header=None, skipinitialspace=True, dtype=str)
    if raw.shape[1] not in (2, 3):
        raise ValueError(f"{path}: expected 2 or 3 columns (sample_ID, label[, group]), found {raw.shape[1]}")
    raw.columns = ["sample_id", "label", "group"][: raw.shape[1]]
    if "group" not in raw.columns:
        raw["group"] = np.nan
    for c in ("sample_id", "label", "group"):
        raw[c] = raw[c].str.strip() if raw[c].dtype == object else raw[c]
    known = label_to_int(cfg)
    unknown = sorted(set(raw["label"]) - set(known))
    if unknown:
        raise ValueError(f"Unknown label(s) in {path}: {unknown}; declared: {list(known)} (case-sensitive)")
    dup = raw[raw["sample_id"].duplicated(keep=False)]
    if not dup.empty:
        raise ValueError(f"{dup['sample_id'].nunique()} sample ID(s) appear more than once in {path}: "
                         f"{sorted(dup['sample_id'].unique())[:10]}")
    missing = [lab for lab in known if (raw["label"] == lab).sum() == 0]
    if missing:
        raise ValueError(f"No samples for label(s) {missing} in {path}")
    raw["label_int"] = raw["label"].map(known).astype(int)
    logger.info("Labels: %d runs from %s; per class %s; groups: %s", len(raw), dc["id_file"],
                raw["label"].value_counts().to_dict(),
                raw["group"].nunique() if raw["group"].notna().any() else "none")
    return raw[["sample_id", "label", "label_int", "group"]].reset_index(drop=True)


def _read_matrix(path: str, index_column: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if index_column not in df.columns:
        raise ValueError(f"{path}: index column '{index_column}' not found")
    df = df.set_index(index_column)
    if df.index.duplicated().any():
        raise ValueError(f"{path}: {int(df.index.duplicated().sum())} duplicated gene IDs")
    return df


def load_matrices(cfg: dict, labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """TPM and expected-count matrices restricted to (and ordered by) the labelled runs."""
    dc = cfg["data"]
    tpm = _read_matrix(os.path.join(dc["data_path"], dc["tpm_file"]), dc["index_column"])
    cnt = _read_matrix(os.path.join(dc["data_path"], dc["count_file"]), dc["index_column"])
    logger.info("TPM %s: %d genes x %d runs | counts %s: %d genes x %d runs",
                dc["tpm_file"], *tpm.shape, dc["count_file"], *cnt.shape)
    if list(tpm.index) != list(cnt.index):
        raise ValueError("TPM and count matrices have different gene rows")
    ids = labels["sample_id"].tolist()
    for name, m in (("TPM", tpm), ("count", cnt)):
        miss = sorted(set(ids) - set(m.columns))
        if miss:
            raise ValueError(f"{len(miss)} labelled run(s) missing from the {name} matrix: {miss[:10]}")
    tpm, cnt = tpm[ids], cnt[ids]
    vals = cnt.to_numpy()
    if not np.issubdtype(vals.dtype, np.number):
        raise ValueError("count matrix is not numeric")
    if (vals < 0).any() or np.isnan(vals).any():
        raise ValueError("count matrix holds negative or missing values")
    if not np.all(np.mod(vals, 1) == 0):
        raise ValueError("count matrix is not integer-valued — DESeq2 needs counts, not TPM")
    cnt = cnt.astype(np.int64)
    if (tpm.to_numpy() < 0).any():
        raise ValueError("TPM matrix holds negative values")
    zero = cnt.columns[cnt.sum(axis=0) == 0].tolist()
    if zero:
        raise ValueError(f"{len(zero)} run(s) have zero total count (failed quantification): {zero[:10]}")
    logger.info("Matrices validated: %d genes x %d labelled runs; counts integer", cnt.shape[0], cnt.shape[1])
    return tpm, cnt