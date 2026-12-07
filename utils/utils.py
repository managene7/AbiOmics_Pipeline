"""AbiOmics utilities.

v1.1 changes
- do_DESeq_inference: integer expected counts only (refuses non-integer input), formula design
  "~condition" (PyDESeq2 >= 0.5), n_cpus from config, optional result CSV / volcano PNG path,
  no interactive plt.show().
- lognorm: the requested base is used (v1.0 always returned the natural log).
- get_f1: precision = diag / column sum (predicted), recall = diag / row sum (true); v1.0 had them
  swapped. Classes absent from both truth and prediction are ignored, as in sklearn macro-F1.
"""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference
from pydeseq2.ds import DeseqStats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# get basic statistics
def get_statistics(array, title):
    print('===== ' + title + ' =====')
    print(f'min = {np.min(array.reshape(-1)):.2f}')
    print(f'max = {np.max(array.reshape(-1)):.2f}')
    print(f'mean = {np.mean(array.reshape(-1)):.2f}')
    print(f'std = {np.std(array.reshape(-1)):.2f}')
    print(f'Q1 (25%) = {np.quantile(array.reshape(-1), 0.25):.2f}')
    print(f'Q2 (median) = {np.quantile(array.reshape(-1), 0.5):.2f}')
    print(f'Q3 (75%) = {np.quantile(array.reshape(-1), 0.75):.2f}')
    print(f'99% = {np.quantile(array.reshape(-1), 0.99):.2f}')


def lognorm(array, base='2', normalized=False):
    """log(1 + x) in base '2' or 'e'; normalized=True scales columns to counts per million first."""
    array = np.asarray(array, dtype=float)
    scaled = 1e6 * array / np.sum(array, axis=0) if normalized else array
    if str(base) == '2':
        return np.log2(1 + scaled)
    if str(base) == 'e':
        return np.log(1 + scaled)
    raise ValueError(f"lognorm: base must be '2' or 'e', got {base!r}")


def get_cluster_n(data, k_range, random_seed=0):
    wcss, scores = {}, {}
    for k in k_range:
        model = KMeans(n_clusters=k, random_state=random_seed)
        model.fit(data)
        wcss[k] = model.inertia_
        scores[k] = silhouette_score(data, model.predict(data))
    return wcss, scores


def kmeans_result(data, names, n_clusters, random_seed=0):
    model = KMeans(n_clusters=n_clusters, random_state=random_seed)
    cluster_labels = model.fit_predict(data)
    mapped = {c: [] for c in range(n_clusters)}
    for name, lab in zip(names, cluster_labels):
        mapped[lab].append(name)
    for cluster, sample in mapped.items():
        print("Cluster: ", cluster, "\n", sample)
    return mapped


def make_csv_cluster(mapped_cluster_name, file_name):
    rows = [(c, s) for c, ss in mapped_cluster_name.items() for s in ss]
    pd.DataFrame(rows, columns=['cluster', 'sample']).to_csv('./Export/CSV/' + file_name)


def transpose_df(df_data):
    """genes x samples -> samples x genes (kept for v1.0 compatibility)."""
    return df_data.T.copy()


def get_df_meta(con_ids, sam_ids):
    meta = pd.DataFrame({"condition": ["control"] * len(con_ids) + ["treated"] * len(sam_ids)},
                        index=list(con_ids) + list(sam_ids))
    meta.index.name = "sample"
    return meta


def do_DESeq_inference(counts_samples_x_genes, df_meta, log2fc=1, padj=0.001, n_cpus=16,
                       out_csv=None, out_png=None, title=''):
    """PyDESeq2 Wald test treated vs control on integer counts (samples x genes).
    Returns (DEG, DEG_up, DEG_down, results_df)."""
    counts = counts_samples_x_genes
    vals = counts.to_numpy()
    if not np.issubdtype(vals.dtype, np.integer):
        if not np.all(np.mod(vals, 1) == 0):
            raise ValueError("do_DESeq_inference: non-integer input — pass expected counts, not TPM")
        counts = counts.astype(np.int64)
    if list(counts.index) != list(df_meta.index):
        raise ValueError("do_DESeq_inference: counts rows and metadata rows differ")
    inference = DefaultInference(n_cpus=n_cpus)
    dds = DeseqDataSet(counts=counts, metadata=df_meta, design="~condition",
                       refit_cooks=True, inference=inference, quiet=True)
    dds.deseq2()
    stat_res = DeseqStats(dds, contrast=["condition", "treated", "control"], inference=inference, quiet=True)
    stat_res.summary()
    res = stat_res.results_df
    down = res[(res['log2FoldChange'] <= -1 * log2fc) & (res['padj'] <= padj)]
    up = res[(res['log2FoldChange'] >= log2fc) & (res['padj'] <= padj)]
    if out_csv:
        res.to_csv(out_csv, index=True)
    if out_png:
        fig, ax = plt.subplots(figsize=(4, 3.5))
        y = -np.log10(res['padj'].clip(lower=1e-300))
        ax.scatter(res['log2FoldChange'], y, s=1, color="grey", label="Not significant")
        ax.scatter(down['log2FoldChange'], -np.log10(down['padj'].clip(lower=1e-300)), s=2, color="#0072B2", label="Down")
        ax.scatter(up['log2FoldChange'], -np.log10(up['padj'].clip(lower=1e-300)), s=2, color="#D55E00", label="Up")
        for v in (-log2fc, log2fc):
            ax.axvline(v, color="grey", linestyle="--", linewidth=0.6)
        ax.axhline(-math.log10(padj), color="grey", linestyle="--", linewidth=0.6)
        ax.set_xlabel("log2 fold change")
        ax.set_ylabel("-log10 adjusted P")
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=6)
        fig.savefig(out_png, dpi=300, bbox_inches="tight")
        plt.close(fig)
    DEG_up, DEG_down = list(up.index), list(down.index)
    return DEG_up + DEG_down, DEG_up, DEG_down, res


def update_cm(confusion, true_y, pred_y):
    rows = true_y.cpu().numpy()
    cols = pred_y.max(1)[1].detach().cpu().numpy()
    for row, col in zip(rows, cols):
        confusion[row, col] += 1
    return confusion


def get_f1(cm, epsilon=1e-12):
    """Macro-F1 from a confusion matrix (rows = true, columns = predicted)."""
    cm = np.asarray(cm, dtype=float)
    tp = cm.diagonal()
    pred_sum = cm.sum(axis=0)
    true_sum = cm.sum(axis=1)
    present = (pred_sum + true_sum) > 0
    precision = np.divide(tp, pred_sum, out=np.zeros_like(tp), where=pred_sum > 0)
    recall = np.divide(tp, true_sum, out=np.zeros_like(tp), where=true_sum > 0)
    f1 = np.divide(2 * precision * recall, precision + recall + epsilon,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    return float(f1[present].mean())


def list_to_txt(id_list, out_name):
    with open(out_name, 'w') as out_file:
        for i in id_list:
            out_file.write(str(i).strip() + "\n")


def min_max_norm_TPM(TPM_file, min_max_dic=None):
    """log2(TPM + 1), then per-gene min-max. Without min_max_dic the scaling is fitted on these
    samples; with it, the stored per-gene min / max are applied (no refit)."""
    TPM_df = TPM_file
    index_val, column_val = TPM_df.index, TPM_df.columns
    logged = np.log2(TPM_df.to_numpy(dtype=float) + 1)
    fit = not min_max_dic
    out_dic = {} if fit else min_max_dic
    norm_rows = []
    for posi, data in enumerate(logged):
        gene_ID = index_val[posi]
        if fit:
            max_val, min_val = float(np.max(data)), float(np.min(data))
            out_dic[gene_ID] = {'min': min_val, 'max': max_val}
        else:
            max_val = float(out_dic[gene_ID]['max'])
            min_val = float(out_dic[gene_ID]['min'])
        if max_val != 0 and max_val != min_val:
            norm_rows.append((data - min_val) / (max_val - min_val))
        else:
            norm_rows.append(data)
    return pd.DataFrame(norm_rows, index=index_val, columns=column_val), out_dic