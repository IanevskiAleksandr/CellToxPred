from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import mannwhitneyu, pearsonr, spearmanr
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    roc_curve,
)

import config
from .conformal import conformal_interval

RDLogger.DisableLog("rdApp.*")


def _canonicalize(smi: str) -> Optional[str]:
    try:
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToSmiles(m, canonical=True) if m else None
    except Exception:
        return None


def conformal_gate_mask(
    scores: np.ndarray,
    sigmas: np.ndarray,
    boundary: float = config.TOX_BOUNDARY,
    k_hi: float = config.MONDRIAN_K_HI,
    k_lo: float = config.MONDRIAN_K_LO,
) -> np.ndarray:
    ci_lo, ci_hi, _ = conformal_interval(scores, sigmas, k_hi=k_hi, k_lo=k_lo)
    return (ci_lo > boundary) | (ci_hi < boundary)


def evaluate_binary(
    y_true: np.ndarray,
    scores: np.ndarray,
    sigmas: Optional[np.ndarray] = None,
    boundary: float = config.TOX_BOUNDARY,
    k_hi: float = config.MONDRIAN_K_HI,
    k_lo: float = config.MONDRIAN_K_LO,
) -> Optional[dict[str, Any]]:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(s)
    if sigmas is not None:
        sig = np.asarray(sigmas, dtype=np.float64)
        valid = valid & np.isfinite(sig)
    else:
        sig = None
    y = y[valid]
    s = s[valid]
    if sig is not None:
        sig = sig[valid]
    if len(y) < 10 or y.sum() < 3 or (1 - y).sum() < 3:
        return None

    auroc_all = float(roc_auc_score(y, s))
    prauc_all = float(average_precision_score(y, s))
    fpr, tpr, _ = roc_curve(y, s)
    mwu = mannwhitneyu(s[y == 1], s[y == 0], alternative="two-sided")
    cliffs = float(2.0 * mwu.statistic / (y.sum() * (1 - y).sum()) - 1.0)

    out: dict[str, Any] = {
        "n": int(len(y)),
        "n_pos": int(y.sum()),
        "auroc_all": auroc_all,
        "prauc_all": prauc_all,
        "cliffs_delta": cliffs,
        "mwu_p": float(mwu.pvalue),
        "fpr": fpr,
        "tpr": tpr,
    }

    if sig is not None:
        mask = conformal_gate_mask(s, sig, boundary=boundary, k_hi=k_hi, k_lo=k_lo)
        out["retain"] = float(mask.mean())
        out["n_retained"] = int(mask.sum())
        out["n_pos_retained"] = int(y[mask].sum())
        if y[mask].sum() >= 3 and (1 - y[mask]).sum() >= 3:
            out["auroc_conformal"] = float(roc_auc_score(y[mask], s[mask]))
            out["prauc_conformal"] = float(average_precision_score(y[mask], s[mask]))
            fpr_c, tpr_c, _ = roc_curve(y[mask], s[mask])
            out["fpr_conformal"] = fpr_c
            out["tpr_conformal"] = tpr_c
        else:
            out["auroc_conformal"] = float("nan")
            out["prauc_conformal"] = float("nan")
            out["fpr_conformal"] = None
            out["tpr_conformal"] = None
    return out


def evaluate_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sigmas: Optional[np.ndarray] = None,
    boundary: float = config.TOX_BOUNDARY,
    k_hi: float = config.MONDRIAN_K_HI,
    k_lo: float = config.MONDRIAN_K_LO,
) -> Optional[dict[str, Any]]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    valid = np.isfinite(yt) & np.isfinite(yp)
    if sigmas is not None:
        sig = np.asarray(sigmas, dtype=np.float64)
        valid = valid & np.isfinite(sig)
    else:
        sig = None
    yt = yt[valid]
    yp = yp[valid]
    if sig is not None:
        sig = sig[valid]
    if len(yt) < 3:
        return None

    r_all = float(pearsonr(yt, yp).statistic) if np.std(yt) > 0 and np.std(yp) > 0 else float("nan")
    rho_all = float(spearmanr(yt, yp).statistic) if np.std(yt) > 0 and np.std(yp) > 0 else float("nan")
    out: dict[str, Any] = {
        "n": int(len(yt)),
        "pearson_r": r_all,
        "spearman_rho": rho_all,
        "r2": float(r2_score(yt, yp)),
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(np.sqrt(np.mean((yt - yp) ** 2))),
    }

    if sig is not None:
        mask = conformal_gate_mask(yp, sig, boundary=boundary, k_hi=k_hi, k_lo=k_lo)
        out["retain"] = float(mask.mean())
        out["n_retained"] = int(mask.sum())
        if mask.sum() >= 3:
            yt_m = yt[mask]
            yp_m = yp[mask]
            out["pearson_r_conformal"] = (
                float(pearsonr(yt_m, yp_m).statistic) if np.std(yt_m) > 0 and np.std(yp_m) > 0 else float("nan")
            )
            out["spearman_rho_conformal"] = (
                float(spearmanr(yt_m, yp_m).statistic) if np.std(yt_m) > 0 and np.std(yp_m) > 0 else float("nan")
            )
            out["r2_conformal"] = float(r2_score(yt_m, yp_m))
            out["mae_conformal"] = float(mean_absolute_error(yt_m, yp_m))
            out["rmse_conformal"] = float(np.sqrt(np.mean((yt_m - yp_m) ** 2)))
        else:
            out["pearson_r_conformal"] = float("nan")
            out["spearman_rho_conformal"] = float("nan")
            out["r2_conformal"] = float("nan")
            out["mae_conformal"] = float("nan")
            out["rmse_conformal"] = float("nan")
    return out


def evaluate_endpoint(
    predictions: pd.DataFrame,
    benchmark: pd.DataFrame,
    ep_name: str,
    sig_col: str,
    sigma_col: Optional[str] = None,
    tissue_label: str = "",
    boundary: float = config.TOX_BOUNDARY,
) -> Optional[dict[str, Any]]:
    bench = benchmark.copy()
    if "canon_smi" not in bench.columns:
        smi_col = "smiles" if "smiles" in bench.columns else "Drug"
        bench["canon_smi"] = bench[smi_col].map(_canonicalize)
    bench = bench.dropna(subset=["canon_smi", "Y"])
    if bench["Y"].dtype != int:
        bench["Y"] = (bench["Y"] > 0.5).astype(int)

    cols = ["canon_smi", sig_col] + ([sigma_col] if sigma_col and sigma_col in predictions.columns else [])
    merged = bench[["canon_smi", "Y"]].merge(predictions[cols], on="canon_smi", how="inner")
    if len(merged) < 10:
        return None
    sig_arr = merged[sigma_col].to_numpy(dtype=np.float64) if (sigma_col and sigma_col in merged.columns) else None
    res = evaluate_binary(merged["Y"].to_numpy(dtype=int), merged[sig_col].to_numpy(dtype=np.float64), sigmas=sig_arr, boundary=boundary)
    if res is None:
        return None
    res["endpoint"] = ep_name
    res["tissue"] = tissue_label or sig_col
    return res


def evaluate_all(
    predictions: pd.DataFrame,
    endpoints: list[tuple[str, str, Optional[str], pd.DataFrame, str]],
    boundary: float = config.TOX_BOUNDARY,
) -> list[dict[str, Any]]:
    rows = []
    for ep_name, sig_col, sigma_col, bench_df, tissue_label in endpoints:
        r = evaluate_endpoint(
            predictions,
            bench_df,
            ep_name,
            sig_col,
            sigma_col=sigma_col,
            tissue_label=tissue_label,
            boundary=boundary,
        )
        if r is not None:
            rows.append(r)
    return rows
