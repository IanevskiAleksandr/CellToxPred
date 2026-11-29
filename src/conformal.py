from __future__ import annotations

from typing import Any, Optional

import numpy as np

import config

MONDRIAN_ALPHA = config.MONDRIAN_ALPHA
MONDRIAN_K_HI = config.MONDRIAN_K_HI
MONDRIAN_K_LO = config.MONDRIAN_K_LO
UNCERTAINTY_METHOD = config.UNCERTAINTY_METHOD


def conformal_interval(
    dss: np.ndarray,
    sigma: np.ndarray,
    k_hi: float = MONDRIAN_K_HI,
    k_lo: float = MONDRIAN_K_LO,
    sd_floor: float = config.MIN_SD_FLOOR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = np.clip(np.asarray(dss, dtype=np.float64), 0.0, 50.0)
    sig = np.maximum(np.asarray(sigma, dtype=np.float64), sd_floor)
    lo = np.clip(s - k_hi * sig, 0.0, 50.0)
    hi = np.clip(s + k_lo * sig, 0.0, 50.0)
    return lo, hi, sig


def ci_call(ci_lo: float, ci_hi: float, boundary: float = config.TOX_BOUNDARY) -> str:
    if ci_lo > boundary:
        return "high"
    if ci_hi < boundary:
        return "low"
    return "uncertain"


def novelty_tier(max_tan: float) -> str:
    if max_tan >= 0.50:
        return "analog"
    if max_tan >= 0.30:
        return "moderate"
    return "distant"


def build_window_payload(
    dss_24: np.ndarray,
    sig_24: np.ndarray,
    lineages_24: list[str],
    window_label: str,
    formula_label: str,
) -> dict[str, Any]:
    lo_24, hi_24, sig_eff = conformal_interval(dss_24, sig_24)
    dss_map: dict[str, float] = {}
    lo_map: dict[str, float] = {}
    hi_map: dict[str, float] = {}
    sig_map: dict[str, float] = {}
    call_map: dict[str, str] = {}
    n_high = n_unc = n_low = 0
    for ti, lin in enumerate(lineages_24):
        c = ci_call(float(lo_24[ti]), float(hi_24[ti]))
        if c == "high":
            n_high += 1
        elif c == "low":
            n_low += 1
        else:
            n_unc += 1
        dss_map[lin] = round(float(dss_24[ti]), 4)
        lo_map[lin] = round(float(lo_24[ti]), 4)
        hi_map[lin] = round(float(hi_24[ti]), 4)
        sig_map[lin] = round(float(sig_eff[ti]), 4)
        call_map[lin] = c
    top_i = int(np.argmax(dss_24))
    med = float(np.median(dss_24))
    med_sig = float(np.median(sig_eff))
    med_lo = float(np.clip(med - MONDRIAN_K_HI * med_sig, 0.0, 50.0))
    med_hi = float(np.clip(med + MONDRIAN_K_LO * med_sig, 0.0, 50.0))
    return {
        "window": window_label,
        "formula": formula_label,
        "DSS": dss_map,
        "DSS_ci_lo": lo_map,
        "DSS_ci_hi": hi_map,
        "DSS_sigma": sig_map,
        "DSS_call": call_map,
        "DSS_max": round(float(dss_24[top_i]), 4),
        "DSS_median": round(med, 4),
        "DSS_mean": round(float(np.mean(dss_24)), 4),
        "median_sigma": round(med_sig, 4),
        "median_ci_lo": round(med_lo, 4),
        "median_ci_hi": round(med_hi, 4),
        "median_call": ci_call(med_lo, med_hi),
        "top_tissue": lineages_24[top_i],
        "n_high_conf_toxic": n_high,
        "n_uncertain": n_unc,
        "n_low_conf_safe": n_low,
    }


def classify_overall_risk(
    s10_24: np.ndarray,
    s100_24: np.ndarray,
    sigma10_24: np.ndarray,
    lineages_24: list[str],
    sigma100_24: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    sig10 = np.maximum(np.asarray(sigma10_24, dtype=np.float64), config.MIN_SD_FLOOR)
    sig100 = sig10 if sigma100_24 is None else np.maximum(np.asarray(sigma100_24, dtype=np.float64), config.MIN_SD_FLOOR)

    s10_lo = np.clip(s10_24 - MONDRIAN_K_HI * sig10, 0.0, 50.0)
    s100_lo = np.clip(s100_24 - MONDRIAN_K_HI * sig100, 0.0, 50.0)
    s100_hi = np.clip(s100_24 + MONDRIAN_K_LO * sig100, 0.0, 50.0)
    n_hi10 = int(np.sum(s10_lo > config.TOX_BOUNDARY))
    n_hi100 = int(np.sum(s100_lo > config.TOX_BOUNDARY))
    n_unc100 = int(np.sum((s100_lo <= config.TOX_BOUNDARY) & (s100_hi >= config.TOX_BOUNDARY)))

    med10 = float(np.median(s10_24))
    med100 = float(np.median(s100_24))
    med_sig10 = float(np.median(sig10))
    med_sig100 = float(np.median(sig100))
    med10_lo = float(np.clip(med10 - MONDRIAN_K_HI * med_sig10, 0.0, 50.0))
    med100_lo = float(np.clip(med100 - MONDRIAN_K_HI * med_sig100, 0.0, 50.0))

    heme_idx = [i for i, lin in enumerate(lineages_24) if lin in ("Lymphoid", "Myeloid")]
    solid_idx = [i for i in range(len(lineages_24)) if i not in heme_idx]
    heme10 = float(np.mean(s10_24[heme_idx])) if heme_idx else 0.0
    solid10 = float(np.median(s10_24[solid_idx])) if solid_idx else med10
    heme_enrich10 = heme10 - solid10
    heme100 = float(np.mean(s100_24[heme_idx])) if heme_idx else 0.0
    solid100 = float(np.median(s100_24[solid_idx])) if solid_idx else med100
    heme_enrich100 = heme100 - solid100

    top10 = lineages_24[int(np.argmax(s10_24))]
    top100 = lineages_24[int(np.argmax(s100_24))]

    if n_hi10 >= 6 or med10_lo > config.TOX_BOUNDARY:
        return {
            "risk_tier": "potent_clinical",
            "risk_badge": "Potent \u226410 \u00b5M",
            "risk_label": "Potent broad toxicity (\u226410 \u00b5M)",
            "risk_level": "critical",
            "risk_summary": (
                f"Broad high-confidence cytotoxicity already appears at clinical exposures (<=10 uM), "
                f"with {n_hi10}/24 lineages exceeding DSS_tox > 5.0 (median {med10:.2f}, peak {top10}) "
                f"and safety-margin median {med100:.2f} ({n_hi100}/24 high-confidence)."
            ),
            "heme_enrichment_10uM": round(heme_enrich10, 4),
        }
    is_heme_sel_10 = heme_enrich10 >= 4.0 and heme10 > config.TOX_BOUNDARY
    is_heme_sel_100 = (1 <= n_hi100 <= 3) and heme_enrich100 >= 4.0 and heme100 > config.TOX_BOUNDARY
    if (1 <= n_hi10 <= 5) or is_heme_sel_10 or is_heme_sel_100:
        if (is_heme_sel_10 or is_heme_sel_100) and n_hi100 <= 3:
            badge = "Hematologic-Selective"
            label = "Hematologic-selective cytotoxicity (solid tissues spared)"
            detail = (
                f"Hematologic-selective cytotoxicity across both exposure windows "
                f"(Lymphoid/Myeloid mean {heme10:.2f} vs. solid median {solid10:.2f} at <=10 uM, "
                f"and {heme100:.2f} vs. {solid100:.2f} at <=100 uM with {n_hi100}/24 lineages high-confidence "
                f"and solid tissues spared)."
            )
        elif is_heme_sel_10:
            badge = "Lineage-Selective \u226410 \u00b5M"
            label = "Lineage-selective clinical toxicity (\u226410 \u00b5M)"
            detail = (
                f"Hematologic-selective cytotoxicity at <=10 uM "
                f"(Lymphoid/Myeloid mean {heme10:.2f} vs. solid median {solid10:.2f}, +{heme_enrich10:.2f} DSS_tox), "
                f"while broader solid liability emerges at <=100 uM ({n_hi100}/24 lineages high-confidence)."
            )
        else:
            badge = "Lineage-Selective \u226410 \u00b5M"
            label = "Lineage-selective clinical toxicity (\u226410 \u00b5M)"
            detail = (
                f"Lineage-selective high-confidence cytotoxicity in {n_hi10}/24 lineages at <=10 uM "
                f"(peak {top10}, median {med10:.2f}), with safety-margin median {med100:.2f} ({n_hi100}/24 high-confidence)."
            )
        return {
            "risk_tier": "selective_clinical",
            "risk_badge": badge,
            "risk_label": label,
            "risk_level": "selective",
            "risk_summary": detail,
            "heme_enrichment_10uM": round(heme_enrich10, 4),
        }
    if med100_lo > config.TOX_BOUNDARY or n_hi100 >= 6:
        return {
            "risk_tier": "high_dose_liability",
            "risk_badge": "High-Dose 10\u2013100 \u00b5M",
            "risk_label": "High-dose / safety-margin liability (10\u2013100 \u00b5M)",
            "risk_level": "elevated",
            "risk_summary": (
                f"Limited broad cytotoxicity at <=10 uM (median {med10:.2f}, {n_hi10}/24 high-confidence), "
                f"with high-confidence cellular liability emerging at safety-margin exposures <=100 uM "
                f"(median {med100:.2f}, {n_hi100}/24 lineages high-confidence, peak {top100})."
            ),
            "heme_enrichment_10uM": round(heme_enrich10, 4),
        }
    if (n_hi100 < 6 and med100 >= config.TOX_BOUNDARY) or (n_hi100 == 0 and n_unc100 >= 12):
        focal_note = (
            f"{n_hi100}/24 focal high-confidence toxic, {n_unc100}/24 uncertain, peak {top100}"
            if n_hi100 > 0
            else f"{n_unc100}/24 uncertain lineages and 0/24 high-confidence toxic"
        )
        return {
            "risk_tier": "uncertain_liability",
            "risk_badge": "Uncertain \u2264100 \u00b5M",
            "risk_label": "Uncertain / borderline cellular liability (\u2264100 \u00b5M)",
            "risk_level": "uncertain",
            "risk_summary": (
                f"Predicted median DSS_tox ({med100:.2f}) has a conformal interval spanning the 5.0 threshold "
                f"({focal_note}), so experimental follow-up or exposure context is recommended."
            ),
            "heme_enrichment_10uM": round(heme_enrich10, 4),
        }
    if n_hi100 > 0:
        low_detail = (
            f"No broad high-confidence toxicity through <=100 uM "
            f"(clinical median {med10:.2f}, safety-margin median {med100:.2f}, "
            f"{n_hi100}/24 focal lineages high-confidence, peak {top100})."
        )
    else:
        low_detail = (
            f"Low predicted cellular cytotoxicity across both clinical (<=10 uM, median {med10:.2f}) "
            f"and safety-margin (<=100 uM, median {med100:.2f}) windows with 0/24 lineages flagged."
        )
    return {
        "risk_tier": "low_liability",
        "risk_badge": "Low Liability \u2264100 \u00b5M",
        "risk_label": "Low predicted cellular liability (\u2264100 \u00b5M)",
        "risk_level": "low",
        "risk_summary": low_detail,
        "heme_enrichment_10uM": round(heme_enrich10, 4),
    }
