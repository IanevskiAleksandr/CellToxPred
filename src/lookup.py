from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

import config
from .conformal import (
    UNCERTAINTY_METHOD,
    build_window_payload,
    classify_overall_risk,
    novelty_tier,
)
from .featurizer import CellToxPredFeaturizer
from .inference import IG_METHOD_NAME, CellToxPredRunner

SMILES_ONLY_NOTE = (
    "Predicted from chemical structure alone (no measured transcriptomic or "
    "target-essentiality profile was matched for this compound). Broad cellular "
    "toxicity risk remains informative, though fine tissue-to-tissue selectivity "
    "and targeted solid-tissue sparing are strongest when measured biological "
    "profiles are available."
)


def _check_bio_modalities(featurizer: Any, std: dict[str, Any]) -> tuple[dict[str, bool], Optional[str]]:
    iks = [k for k in (std.get("par_ik14"), std.get("lfc_ik14"), std.get("raw_ik14")) if k]
    has_omics = any(k in featurizer.om_ik2i for k in iks)
    has_lincs = any(k in featurizer.lb_ik2i for k in iks)
    has_target = any(k in featurizer.tm_ik2i for k in iks)
    smiles_only = not (has_omics or has_lincs or has_target)
    bio_modalities = {
        "has_omics": bool(has_omics),
        "has_lincs": bool(has_lincs),
        "has_target": bool(has_target),
        "smiles_only": bool(smiles_only),
    }
    return bio_modalities, (SMILES_ONLY_NOTE if smiles_only else None)


def _normalize_scale(scale: str | None) -> str:
    s = str(scale or "100uM").strip().lower()
    if s in ("10um", "10", "clinical", "standard"):
        return "10uM"
    return "100uM"


class CellToxPredPredictor:
    def __init__(
        self,
        data_dir: str | Path | None = None,
        device: str | torch.device = "cpu",
        ig_steps: int = config.IG_STEPS,
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else config.DATA_DIR
        self.device = torch.device(device)
        if self.device.type == "cpu":
            try:
                torch.set_num_threads(2)
            except Exception:
                pass
        self.ig_steps = int(ig_steps)

        pw_csv = config.PATHWAYS_CSV if config.PATHWAYS_CSV.exists() else (self.data_dir.parent / "pathways" / "pathways.csv")
        fam_csv = config.FAMILIES_CSV if config.FAMILIES_CSV.exists() else (self.data_dir.parent / "pathways" / "pathway_families.csv")

        self.featurizer = CellToxPredFeaturizer(self.data_dir, device=self.device)
        self.runner = CellToxPredRunner(
            self.data_dir,
            device=self.device,
            pathways_csv=pw_csv,
            families_csv=fam_csv,
        )
        self.lineages_24 = list(getattr(self.runner, "lineages_24", config.LINEAGES_24))
        self.bundle_sha256 = self._load_or_compute_bundle_sha256()

        self._load_pathways(pw_csv, fam_csv)
        self._load_lookup_table()
        self._load_offline_names()

    def _load_or_compute_bundle_sha256(self) -> str:
        meta_path = self.data_dir / "metadata.json"
        self.metadata: dict[str, Any] = {}
        if meta_path.exists():
            try:
                self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
                sha = str(self.metadata.get("bundle_sha256") or "").strip()
                if sha:
                    return sha
            except Exception:
                self.metadata = {}
        h = hashlib.sha256()
        for rel in ("celltoxpred_twotower_m8.pt", "lookup_table.parquet"):
            fp = self.data_dir / rel
            if fp.exists():
                h.update(rel.encode("utf-8"))
                h.update(str(fp.stat().st_size).encode("utf-8"))
        return h.hexdigest()

    def _load_pathways(self, pw_path: Path, fam_path: Path) -> None:
        df_pw = pd.read_csv(pw_path)
        df_fam = pd.read_csv(fam_path)

        pw_to_fam36: dict[str, str] = {}
        self._fam36_members: list[tuple[str, list[str]]] = []
        for _, row in df_fam.iterrows():
            flab = str(row["family_label"]).strip()
            members = [p.strip() for p in str(row["pathways"]).split(";") if p.strip()]
            self._fam36_members.append((flab, members))
            for m in members:
                pw_to_fam36[m] = flab

        self._pw_info: dict[str, dict[str, str]] = {}
        for _, row in df_pw.iterrows():
            pname = str(row["pathway_name"]).strip()
            self._pw_info[pname] = {
                "pathway_id": str(row["pathway_id"]).strip(),
                "pathway_name": pname,
                "display_name": str(row["display_name"]).strip(),
                "family": pw_to_fam36.get(pname, str(row["biological_family"]).strip()),
            }
        self._ig_pw_order = list(self.runner.pathways_70)

    def _load_lookup_table(self) -> None:
        self._lookup_by_smi: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._lookup_by_ik14: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        p_lu = self.data_dir / "lookup_table.parquet"
        if not p_lu.exists():
            return
        df = pd.read_parquet(p_lu)
        cols_set = set(df.columns)
        dss10_cols = [f"dss10__{lin}" for lin in self.lineages_24]
        dss100_cols = [f"dss100__{lin}" for lin in self.lineages_24]
        sig10_cols = [f"sigma10__{lin}" for lin in self.lineages_24]
        sig100_cols = [f"sigma100__{lin}" for lin in self.lineages_24]
        sig_cols = [f"sigma__{lin}" for lin in self.lineages_24]

        D10 = df[dss10_cols].to_numpy(dtype=np.float32)
        D100 = df[dss100_cols].to_numpy(dtype=np.float32)
        if all(c in cols_set for c in sig10_cols + sig100_cols):
            SIG10 = df[sig10_cols].to_numpy(dtype=np.float32)
            SIG100 = df[sig100_cols].to_numpy(dtype=np.float32)
        else:
            SIG10 = df[sig_cols].to_numpy(dtype=np.float32)
            SIG100 = SIG10

        smis = df["canon_smiles"].astype(str).tolist()
        iks = df["ik14"].astype(str).tolist() if "ik14" in df.columns else [""] * len(smis)
        for i, (cs, ik) in enumerate(zip(smis, iks)):
            entry = (D10[i], D100[i], SIG10[i], SIG100[i])
            if cs and cs not in self._lookup_by_smi:
                self._lookup_by_smi[cs] = entry
            if ik and ik not in self._lookup_by_ik14:
                self._lookup_by_ik14[ik] = entry

    def _load_offline_names(self) -> None:
        self.offline_name_map: dict[str, str] = {}
        self._smi_to_name: dict[str, str] = {}
        p_nm = self.data_dir / "drug_name_smiles.parquet"
        if not p_nm.exists():
            return
        df = pd.read_parquet(p_nm)
        for nm, nl, smi in zip(df["name"], df["name_lower"], df["smiles"]):
            nm_s = str(nm).strip()
            nl_s = str(nl).strip()
            smi_s = str(smi).strip()
            if not smi_s:
                continue
            if nl_s and nl_s not in self.offline_name_map:
                self.offline_name_map[nl_s] = smi_s
            nrm = "".join(c for c in nl_s if c.isalnum())
            if nrm and nrm not in self.offline_name_map:
                self.offline_name_map[nrm] = smi_s
            if smi_s not in self._smi_to_name and nm_s:
                self._smi_to_name[smi_s] = nm_s
        for alias_l, target_l in (
            ("paracetamol", "acetaminophen"),
            ("adrenaline", "epinephrine"),
            ("lignocaine", "lidocaine"),
            ("frusemide", "furosemide"),
            ("salbutamol", "albuterol"),
        ):
            if alias_l not in self.offline_name_map and target_l in self.offline_name_map:
                self.offline_name_map[alias_l] = self.offline_name_map[target_l]
        if "diclofenac" not in self.offline_name_map:
            self.offline_name_map["diclofenac"] = "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl"

    @staticmethod
    def _slice_feat(f: dict[str, Any], idx: int) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in f.items():
            if isinstance(v, np.ndarray):
                out[k] = v[idx : idx + 1]
            elif isinstance(v, list):
                out[k] = [v[idx]]
            else:
                out[k] = v
        return out

    def _format_ig(self, ig_70: np.ndarray, top_k: int = 10) -> dict[str, Any]:
        ig_map = {pname: float(ig_70[i]) for i, pname in enumerate(self._ig_pw_order)}
        tot_pw = max(float(np.sum(np.abs(ig_70))), 1e-9)
        pathways = []
        for pname, sc in ig_map.items():
            info = self._pw_info.get(pname, {"pathway_id": pname, "display_name": pname, "family": "Other"})
            pathways.append({
                "pathway_id": info["pathway_id"],
                "pathway": pname,
                "display_name": info["display_name"],
                "family": info["family"],
                "ig_score": round(sc, 5),
                "abs_share_pct": round(100.0 * abs(sc) / tot_pw, 2),
            })
        pathways.sort(key=lambda d: abs(d["ig_score"]), reverse=True)

        fam_raw = []
        for flab, members in self._fam36_members:
            scores = [(m, ig_map.get(m, 0.0)) for m in members]
            f_sum = float(sum(v for _, v in scores))
            top_m = max(scores, key=lambda x: abs(x[1]))[0] if scores else flab
            top_disp = self._pw_info.get(top_m, {}).get("display_name", top_m)
            fam_raw.append((flab, f_sum, top_disp, len(members)))
        tot_fam = max(float(sum(abs(x[1]) for x in fam_raw)), 1e-9)
        families = [
            {
                "family": flab,
                "ig_score": round(f_sum, 5),
                "abs_share_pct": round(100.0 * abs(f_sum) / tot_fam, 2),
                "top_pathway": top_disp,
                "n_pathways": n_mem,
            }
            for flab, f_sum, top_disp, n_mem in fam_raw
        ]
        families.sort(key=lambda d: abs(d["ig_score"]), reverse=True)
        return {
            "dominant_family": families[0]["family"] if families else None,
            "top1_pathway": pathways[0]["display_name"],
            "top1_ig": pathways[0]["ig_score"],
            "top2_pathway": pathways[1]["display_name"],
            "top2_ig": pathways[1]["ig_score"],
            "top3_pathway": pathways[2]["display_name"],
            "top3_ig": pathways[2]["ig_score"],
            "top_families": families[:top_k],
            "top_pathways": pathways[:top_k],
        }

    def predict_batch(
        self,
        queries: list[dict[str, Any]],
        use_cache: bool = True,
        scale: str = "100uM",
        tissue: str | None = None,
        compute_ig: bool = True,
    ) -> list[dict[str, Any]]:
        if not queries:
            return []
        norm_scale = _normalize_scale(scale)

        tissue_idx: int | None = None
        per_tissue_ig = False
        if tissue:
            if tissue.strip().lower() == "all":
                per_tissue_ig = True
            else:
                for i, lin in enumerate(self.lineages_24):
                    if lin.lower() == tissue.strip().lower():
                        tissue_idx = i
                        break
                if tissue_idx is None:
                    raise ValueError(f"Unknown --tissue '{tissue}'. Choose 'all' or one of: {self.lineages_24}")

        parsed = []
        valid_smis: list[str] = []
        valid_pos: list[int] = []
        for idx, q in enumerate(queries):
            smi = q.get("smiles")
            nm = q.get("name")
            if not isinstance(smi, str) or not smi.strip():
                parsed.append((idx, smi, nm, None, "missing or invalid SMILES"))
                continue
            try:
                std = self.featurizer.standardize_smiles(smi.strip())
                parsed.append((idx, smi.strip(), nm, std, None))
                valid_smis.append(smi.strip())
                valid_pos.append(idx)
            except Exception as exc:
                parsed.append((idx, smi, nm, None, str(exc)))

        results: list[dict[str, Any]] = [{} for _ in range(len(queries))]
        if not valid_smis:
            for idx, smi, nm, _, err in parsed:
                results[idx] = {"name": nm or smi, "smiles": smi, "error": err}
            return results

        feat_all = self.featurizer.featurize_batch(valid_smis)

        cached_map: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        live_idx: list[int] = []
        for loc_i, orig_i in enumerate(valid_pos):
            std = parsed[orig_i][3]
            entry = None
            if use_cache:
                entry = self._lookup_by_smi.get(std["canon_iso"]) or self._lookup_by_ik14.get(std["lfc_ik14"])
            if entry is not None:
                cached_map[loc_i] = entry
            else:
                live_idx.append(loc_i)

        live_dss10: dict[int, np.ndarray] = {}
        live_dss100: dict[int, np.ndarray] = {}
        live_sigma10: dict[int, np.ndarray] = {}
        live_sigma100: dict[int, np.ndarray] = {}
        if live_idx:
            feat_live = {}
            for k, v in feat_all.items():
                if isinstance(v, np.ndarray):
                    feat_live[k] = v[live_idx]
                elif isinstance(v, list):
                    feat_live[k] = [v[j] for j in live_idx]
                else:
                    feat_live[k] = v
            s10_b, s100_b, sig10_b, sig100_b = self.runner.predict_from_features(feat_live)
            for bi, loc_i in enumerate(live_idx):
                live_dss10[loc_i] = s10_b[bi]
                live_dss100[loc_i] = s100_b[bi]
                live_sigma10[loc_i] = sig10_b[bi]
                live_sigma100[loc_i] = sig100_b[bi]

        for loc_i, orig_i in enumerate(valid_pos):
            _, raw_smi, nm_in, std, _ = parsed[orig_i]
            cs = std["canon_iso"]
            try:
                inchikey = str(Chem.MolToInchiKey(std["mol"]))
            except Exception:
                inchikey = std["lfc_ik14"]

            if loc_i in cached_map:
                dss10_24, dss100_24, sig10_24, sig100_24 = cached_map[loc_i]
                source = "atlas"
            else:
                dss10_24 = live_dss10[loc_i]
                dss100_24 = live_dss100[loc_i]
                sig10_24 = live_sigma10[loc_i]
                sig100_24 = live_sigma100[loc_i]
                source = "live_inference"

            s10_24 = np.clip(np.asarray(dss10_24, dtype=np.float64), 0.0, 50.0)
            s100_24 = np.clip(np.asarray(dss100_24, dtype=np.float64), 0.0, 50.0)
            s10_sig = np.maximum(np.asarray(sig10_24, dtype=np.float64), config.MIN_SD_FLOOR)
            s100_sig = np.maximum(np.asarray(sig100_24, dtype=np.float64), config.MIN_SD_FLOOR)

            win_10 = build_window_payload(
                s10_24, s10_sig, self.lineages_24, "<=10 uM", "CellToxPred (<=10 uM)"
            )
            win_100 = build_window_payload(
                s100_24, s100_sig, self.lineages_24, "<=100 uM", "CellToxPred (<=100 uM)"
            )
            primary = win_10 if norm_scale == "10uM" else win_100
            risk = classify_overall_risk(s10_24, s100_24, s10_sig, self.lineages_24, sigma100_24=s100_sig)

            dss_map = primary["DSS"]
            lo_map = primary["DSS_ci_lo"]
            hi_map = primary["DSS_ci_hi"]
            sig_map = primary["DSS_sigma"]
            call_map = primary["DSS_call"]

            max_tan = float(feat_all["max_tan_train"][loc_i])
            resolved_name = (
                (str(nm_in).strip() if nm_in else "")
                or self._smi_to_name.get(raw_smi)
                or self._smi_to_name.get(cs)
                or cs
            )

            bio_modalities, input_mode_note = _check_bio_modalities(self.featurizer, std)
            rec: dict[str, Any] = {
                "name": resolved_name,
                "smiles": raw_smi,
                "canon_smi": cs,
                "inchikey": inchikey,
                "source": source,
                "model_version": config.MODEL_VERSION,
                "uncertainty_method": UNCERTAINTY_METHOD,
                "bundle_sha256": self.bundle_sha256,
                "bio_modalities": bio_modalities,
                "input_mode_note": input_mode_note,
                "scale": norm_scale,
                "top1_tani": round(max_tan, 4),
                "novelty_tier": novelty_tier(max_tan),
                "nearest_train_name": str(feat_all["nearest_train_name"][loc_i]),
                "risk": risk,
                "risk_tier": risk["risk_tier"],
                "risk_badge": risk["risk_badge"],
                "risk_summary": risk["risk_summary"],
                "DSS": dss_map,
                "DSS_ci_lo": lo_map,
                "DSS_ci_hi": hi_map,
                "DSS_sigma": sig_map,
                "DSS_call": call_map,
                "DSS_max": primary["DSS_max"],
                "DSS_median": primary["DSS_median"],
                "DSS_mean": primary["DSS_mean"],
                "median_sigma": primary["median_sigma"],
                "median_ci_lo": primary["median_ci_lo"],
                "median_ci_hi": primary["median_ci_hi"],
                "top_tissue": primary["top_tissue"],
                "n_high_conf_toxic": primary["n_high_conf_toxic"],
                "n_uncertain": primary["n_uncertain"],
                "n_low_conf_safe": primary["n_low_conf_safe"],
                "clinical_10uM": win_10,
                "safety_margin_100uM": win_100,
                "ig_method": IG_METHOD_NAME,
            }

            if compute_ig:
                f1 = self._slice_feat(feat_all, loc_i)
                ig_out = self.runner.explain_from_features(
                    f1, tissue_idx=tissue_idx, window=norm_scale, n_steps=min(self.ig_steps, 20)
                )
                ig_main = ig_out["ig_70"][0]
                rec.update(self._format_ig(ig_main))
                rec["ig_metadata"] = {
                    "completeness_error": ig_out["completeness_error"],
                    "pathway_directional_shift": ig_out["pathway_directional_shift"],
                    "cross_seed_r": ig_out["cross_seed_r"],
                    "n_seeds": ig_out["n_seeds"],
                    "n_steps": ig_out["n_steps"],
                    "window": ig_out["window"],
                    "method": ig_out["method"],
                }
                if per_tissue_ig and "ig_24x70" in ig_out:
                    per_tis = []
                    for ti, lin in enumerate(self.lineages_24):
                        fm = self._format_ig(ig_out["ig_24x70"][0, ti], top_k=5)
                        per_tis.append({
                            "tissue": lin,
                            "DSS": dss_map[lin],
                            "ci_lo": lo_map[lin],
                            "ci_hi": hi_map[lin],
                            "call": call_map[lin],
                            "dominant_family": fm["dominant_family"],
                            "top1_pathway": fm["top1_pathway"],
                            "top1_ig": fm["top1_ig"],
                            "top2_pathway": fm["top2_pathway"],
                            "top2_ig": fm["top2_ig"],
                            "top3_pathway": fm["top3_pathway"],
                            "top3_ig": fm["top3_ig"],
                        })
                    rec["per_tissue"] = per_tis

            results[orig_i] = rec

        for idx, smi, nm, std, err in parsed:
            if std is None:
                results[idx] = {"name": nm or smi, "smiles": smi, "error": err}
        return results
