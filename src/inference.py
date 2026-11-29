from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

import config
from .model import CellToxPredTwoTowerNN, build_model

MODEL_VERSION = config.MODEL_VERSION
IG_METHOD_NAME = "Native 70-Pathway Conditional IG (CellToxPred Pathway-Bottleneck Dual-Encoder NN, 8 seeds)"
MIN_SD_FLOOR = config.MIN_SD_FLOOR
LINEAGES_24: list[str] = list(config.LINEAGES_24)
_SOLID_IDX_22: list[int] = [j for j in range(24) if j not in (13, 14)]


def compute_ess_expr_features(tm_dep24: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(tm_dep24, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    ess = np.maximum(x[:, :, 0:4], 0.0)
    expr = np.maximum(x[:, :, 6:14], 0.0)
    ess_max = ess.max(axis=-1)
    ess_mean = ess.mean(axis=-1)
    expr_max = expr.max(axis=-1)
    expr_mean = expr.mean(axis=-1)
    prod_max = np.sqrt(ess_max * expr_max + 1e-8) - 1e-4
    prod_mean = np.sqrt(ess_mean * expr_mean + 1e-8) - 1e-4
    prod_max_c = prod_max - np.median(prod_max[:, _SOLID_IDX_22], axis=1, keepdims=True)
    prod_mean_c = prod_mean - np.median(prod_mean[:, _SOLID_IDX_22], axis=1, keepdims=True)
    ess_c = ess_max - np.median(ess_max[:, _SOLID_IDX_22], axis=1, keepdims=True)
    return np.stack([ess_max, ess_c, prod_max, prod_max_c, prod_mean, prod_mean_c], axis=-1).astype(np.float32)


def featurizer_to_pack(feat: dict[str, Any]) -> dict[str, np.ndarray]:
    if "lin50" in feat and "av" in feat and "fp_ap" in feat and "dx" in feat:
        return {
            "chem891": np.clip(np.nan_to_num(np.asarray(feat["chem891"], dtype=np.float32)), -12.0, 12.0),
            "fp_ecfp4": np.asarray(feat["fp_ecfp4"], dtype=np.uint8),
            "fp_fcfp4": np.asarray(feat["fp_fcfp4"], dtype=np.uint8),
            "fp_ap": np.asarray(feat["fp_ap"], dtype=np.uint8),
            "fp_maccs": np.asarray(feat["fp_maccs"], dtype=np.uint8),
            "dx": np.nan_to_num(np.asarray(feat["dx"], dtype=np.float32)),
            "bx": np.nan_to_num(np.asarray(feat["bx"], dtype=np.float32)),
            "om": np.nan_to_num(np.asarray(feat["om"], dtype=np.float32)),
            "lb": np.nan_to_num(np.asarray(feat["lb"], dtype=np.float32)),
            "tm": np.nan_to_num(np.asarray(feat["tm"], dtype=np.float32)),
            "lin50": np.nan_to_num(np.asarray(feat["lin50"], dtype=np.float32)),
            "av": np.asarray(feat["av"], dtype=np.float32),
        }

    om_h = np.asarray(feat["om_has"], dtype=np.float32)
    lb_h = np.asarray(feat["lb_has"], dtype=np.float32)
    tm_h = np.asarray(feat["tm_has"], dtype=np.float32)
    tm_dep24 = np.nan_to_num(np.asarray(feat["tm_dep24"], dtype=np.float32)) * tm_h[:, None, None]
    ess6 = compute_ess_expr_features(tm_dep24)
    lin50 = np.nan_to_num(
        np.concatenate(
            [
                np.nan_to_num(np.asarray(feat["om_lin24"], dtype=np.float32)) * om_h[:, None, None],
                np.nan_to_num(np.asarray(feat["lb_dep24"], dtype=np.float32)) * lb_h[:, None, None],
                tm_dep24,
                ess6,
            ],
            axis=2,
        ).astype(np.float32)
    )
    return {
        "chem891": np.clip(np.nan_to_num(np.asarray(feat["chem891"], dtype=np.float32)), -12.0, 12.0),
        "fp_ecfp4": np.asarray(feat["fp_ecfp4"], dtype=np.uint8),
        "fp_fcfp4": np.asarray(feat["fp_fcfp4"], dtype=np.uint8),
        "fp_ap": np.asarray(feat["fp_atompair"], dtype=np.uint8),
        "fp_maccs": np.asarray(feat["fp_maccs"], dtype=np.uint8),
        "dx": np.nan_to_num(np.asarray(feat["dx"], dtype=np.float32)),
        "bx": np.nan_to_num(np.asarray(feat["bx"], dtype=np.float32)),
        "om": np.nan_to_num(np.asarray(feat["om_pca96"], dtype=np.float32)) * om_h[:, None],
        "lb": np.nan_to_num(np.asarray(feat["lb_pca96"], dtype=np.float32)) * lb_h[:, None],
        "tm": np.nan_to_num(np.asarray(feat["tm_pca64"], dtype=np.float32)) * tm_h[:, None],
        "lin50": lin50,
        "av": np.stack([om_h, lb_h, tm_h], axis=1).astype(np.float32),
    }


def fuse_deep_ensemble(
    preds_list: list[np.ndarray],
    sigs_list: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    arr_p = np.stack(preds_list, axis=0).astype(np.float64)
    arr_s = np.stack(sigs_list, axis=0).astype(np.float64)
    mean_p = np.clip(arr_p.mean(axis=0), 0.0, 50.0)
    var_epi = np.var(arr_p, axis=0, ddof=1) if len(preds_list) >= 2 else np.zeros_like(mean_p)
    var_ale = np.mean(arr_s ** 2, axis=0)
    sd_tot = np.maximum(np.sqrt(var_epi + var_ale), MIN_SD_FLOOR)
    return mean_p.astype(np.float32), sd_tot.astype(np.float32)


def _normalize_window(window: str | None) -> str:
    s = str(window or "100uM").strip().lower()
    if s in ("10", "10um", "<=10 um", "<=10um", "clinical"):
        return "10"
    return "100"


class CellToxPredRunner:
    model_version: str = MODEL_VERSION

    def __init__(
        self,
        data_dir: str | Path,
        device: str | torch.device = "cpu",
        ckpt_name: str = "celltoxpred_twotower_m8.pt",
        pathways_csv: Optional[Path] = None,
        families_csv: Optional[Path] = None,
    ) -> None:
        base = Path(data_dir)
        self.device = torch.device(device)
        if base.is_file():
            ckpt_path = base
            self.data_dir = base.parent
        else:
            self.data_dir = base
            ckpt_path = base / ckpt_name
            if not ckpt_path.exists():
                ckpt_path = base / "models" / ckpt_name
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing unified PyTorch Two-Tower checkpoint: {ckpt_path}")

        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.cfg: dict[str, Any] = dict(ck.get("cfg") or {})
        self.checkpoint_version: str = str(ck.get("version", "CellToxPred_TwoTower_PathwayBottleneck_M8"))
        self.lineages_24: list[str] = list(ck.get("lineages_24") or LINEAGES_24)
        self.pathways_70: list[str] = [str(x) for x in ck["pathways_70"]]
        self.pw_d_idx: list[list[int]] = [[int(i) for i in lst] for lst in ck["pw_d_idx"]]
        self.pw_t_idx: list[list[int]] = [[int(i) for i in lst] for lst in ck["pw_t_idx"]]
        self.all_d_pw: list[int] = sorted({i for lst in self.pw_d_idx for i in lst})
        self.all_t_pw: list[int] = sorted({i for lst in self.pw_t_idx for i in lst})

        tx_cancer = ck["tx_cancer"].detach().float().clone()
        tx_healthy = ck["tx_healthy"].detach().float().clone()
        self.tx_cancer = tx_cancer.to(self.device)
        self.tx_healthy = tx_healthy.to(self.device)

        self.models: list[CellToxPredTwoTowerNN] = []
        for sd in ck["state_dicts"]:
            mod = build_model(tx_cancer, tx_healthy, lin_inv_sd=None, pw_stats=None, cfg=self.cfg)
            mod.load_state_dict(sd, strict=True)
            mod.to(self.device).eval()
            for p in mod.parameters():
                p.requires_grad_(False)
            self.models.append(mod)
        self.n_seeds: int = len(self.models)

        self._pw_info: dict[str, dict[str, str]] = {}
        self._fam36_members: list[tuple[str, list[str]]] = []
        self._load_pathway_tables(pathways_csv, families_csv)

    def _load_pathway_tables(
        self,
        pathways_csv: Optional[Path],
        families_csv: Optional[Path],
    ) -> None:
        pw_candidates = [p for p in (
            pathways_csv,
            config.PATHWAYS_CSV,
            self.data_dir.parent / "pathways" / "pathways.csv",
        ) if p is not None and p.exists()]
        fam_candidates = [p for p in (
            families_csv,
            config.FAMILIES_CSV,
            self.data_dir.parent / "pathways" / "pathway_families.csv",
        ) if p is not None and p.exists()]

        pw_to_fam36: dict[str, str] = {}
        if fam_candidates:
            with fam_candidates[0].open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    flab = str(row.get("family_label", "")).strip()
                    members = [p.strip() for p in str(row.get("pathways", "")).split(";") if p.strip()]
                    if flab:
                        self._fam36_members.append((flab, members))
                        for m in members:
                            pw_to_fam36[m] = flab

        if pw_candidates:
            with pw_candidates[0].open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    pname = str(row.get("pathway_name", "")).strip()
                    if not pname:
                        continue
                    self._pw_info[pname] = {
                        "pathway_id": str(row.get("pathway_id", pname)).strip(),
                        "pathway_name": pname,
                        "display_name": str(row.get("display_name", pname)).strip(),
                        "family": pw_to_fam36.get(pname, str(row.get("biological_family", "Other")).strip()),
                    }

    def _pack_slice_to_tensors(
        self,
        pack: dict[str, np.ndarray],
        start: int,
        end: int,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        return {
            "chem891": torch.from_numpy(np.ascontiguousarray(pack["chem891"][start:end], dtype=np.float32)).to(device),
            "fp_ecfp4": torch.from_numpy(np.ascontiguousarray(pack["fp_ecfp4"][start:end], dtype=np.uint8)).to(device),
            "fp_fcfp4": torch.from_numpy(np.ascontiguousarray(pack["fp_fcfp4"][start:end], dtype=np.uint8)).to(device),
            "fp_ap": torch.from_numpy(np.ascontiguousarray(pack["fp_ap"][start:end], dtype=np.uint8)).to(device),
            "fp_maccs": torch.from_numpy(np.ascontiguousarray(pack["fp_maccs"][start:end], dtype=np.uint8)).to(device),
            "dx": torch.from_numpy(np.ascontiguousarray(pack["dx"][start:end], dtype=np.float32)).to(device),
            "bx": torch.from_numpy(np.ascontiguousarray(pack["bx"][start:end], dtype=np.float32)).to(device),
            "om": torch.from_numpy(np.ascontiguousarray(pack["om"][start:end], dtype=np.float32)).to(device),
            "lb": torch.from_numpy(np.ascontiguousarray(pack["lb"][start:end], dtype=np.float32)).to(device),
            "tm": torch.from_numpy(np.ascontiguousarray(pack["tm"][start:end], dtype=np.float32)).to(device),
            "lin50": torch.from_numpy(np.ascontiguousarray(pack["lin50"][start:end], dtype=np.float32)).to(device),
            "av": torch.from_numpy(np.ascontiguousarray(pack["av"][start:end], dtype=np.float32)).to(device),
        }

    @torch.no_grad()
    def predict_from_features(
        self,
        feat_dict: dict[str, Any],
        batch_size: int = 512,
        force_drop_bio: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pack = featurizer_to_pack(feat_dict)
        n = int(pack["chem891"].shape[0])
        if n == 0:
            z = np.zeros((0, 24), dtype=np.float32)
            return z, z.copy(), z.copy(), z.copy()

        p10_seeds = [np.empty((n, 24), dtype=np.float32) for _ in range(self.n_seeds)]
        p100_seeds = [np.empty((n, 24), dtype=np.float32) for _ in range(self.n_seeds)]
        s10_seeds = [np.empty((n, 24), dtype=np.float32) for _ in range(self.n_seeds)]
        s100_seeds = [np.empty((n, 24), dtype=np.float32) for _ in range(self.n_seeds)]

        bs = max(1, int(batch_size))
        for st in range(0, n, bs):
            ed = min(st + bs, n)
            batch_t = self._pack_slice_to_tensors(pack, st, ed, self.device)
            for mi, mod in enumerate(self.models):
                out = mod(batch_t, force_drop_bio=force_drop_bio)
                p10_seeds[mi][st:ed] = out["y_10"].float().cpu().numpy()
                p100_seeds[mi][st:ed] = out["y_100"].float().cpu().numpy()
                s10_seeds[mi][st:ed] = out["sig_10"].float().cpu().numpy()
                s100_seeds[mi][st:ed] = out["sig_100"].float().cpu().numpy()

        s10_24, sigma_10_24 = fuse_deep_ensemble(p10_seeds, s10_seeds)
        s100_24, sigma_100_24 = fuse_deep_ensemble(p100_seeds, s100_seeds)
        return s10_24, s100_24, sigma_10_24, sigma_100_24

    def predict(
        self,
        feat_dict: dict[str, Any],
        batch_size: int = 512,
        force_drop_bio: bool = False,
    ) -> dict[str, np.ndarray]:
        s10, s100, sig10, sig100 = self.predict_from_features(
            feat_dict, batch_size=batch_size, force_drop_bio=force_drop_bio
        )
        return {
            "dss_10": s10,
            "dss_100": s100,
            "sigma_10": sig10,
            "sigma_100": sig100,
            "sigma": sig100,
        }

    def _format_ig_summary(
        self, ig_70_vec: np.ndarray, top_k: int = 10
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        ig_map = {pname: float(ig_70_vec[i]) for i, pname in enumerate(self.pathways_70)}
        tot_abs_pw = max(float(np.sum(np.abs(ig_70_vec))), 1e-9)

        all_pw: list[dict[str, Any]] = []
        for pname, score in ig_map.items():
            info = self._pw_info.get(
                pname,
                {"pathway_id": pname, "pathway_name": pname, "display_name": pname, "family": "Other"},
            )
            all_pw.append(
                {
                    "pathway_id": info["pathway_id"],
                    "pathway_name": pname,
                    "display_name": info["display_name"],
                    "family": info["family"],
                    "ig_score": round(score, 5),
                    "abs_share_pct": round(100.0 * abs(score) / tot_abs_pw, 3),
                }
            )
        all_pw.sort(key=lambda d: abs(d["ig_score"]), reverse=True)
        top_pos = sorted([d for d in all_pw if d["ig_score"] > 0.0], key=lambda d: d["ig_score"], reverse=True)[:top_k]
        top_neg = sorted([d for d in all_pw if d["ig_score"] < 0.0], key=lambda d: d["ig_score"])[:top_k]

        fam_raw: list[tuple[str, float, str, int]] = []
        for flab, members in self._fam36_members:
            scores = [(m, ig_map.get(m, 0.0)) for m in members]
            f_sum = float(sum(v for _, v in scores))
            top_m = max(scores, key=lambda x: abs(x[1]))[0] if scores else flab
            top_disp = self._pw_info.get(top_m, {}).get("display_name", top_m)
            fam_raw.append((flab, f_sum, top_disp, len(members)))
        tot_abs_fam = max(float(sum(abs(x[1]) for x in fam_raw)), 1e-9)
        all_fam = [
            {
                "family": flab,
                "ig_score": round(f_sum, 5),
                "abs_share_pct": round(100.0 * abs(f_sum) / tot_abs_fam, 3),
                "top_pathway": top_disp,
                "n_pathways": n_mem,
            }
            for flab, f_sum, top_disp, n_mem in fam_raw
        ]
        all_fam.sort(key=lambda d: abs(d["ig_score"]), reverse=True)
        return top_pos, top_neg, all_pw, all_fam

    def explain_from_features(
        self,
        feat_dict: dict[str, Any],
        tissue_idx: Optional[int] = None,
        window: str = "100uM",
        n_steps: int = 20,
    ) -> dict[str, Any]:
        pack = featurizer_to_pack(feat_dict)
        n_drugs = int(pack["chem891"].shape[0])
        win_key = _normalize_window(window)
        steps = max(int(n_steps), 8)
        dev = self.device

        tx_full = self.tx_cancer
        tx_base = tx_full.clone()
        tx_base[:, self.all_t_pw] = 0.0
        tx_diff = tx_full - tx_base
        alphas = (torch.arange(steps, dtype=torch.float32, device=dev) + 0.5) / float(steps)

        ig_24x70_all = np.zeros((n_drugs, 24, 70), dtype=np.float32)
        ig_70_all = np.zeros((n_drugs, 70), dtype=np.float32)
        comp_errs_all = np.zeros((n_drugs,), dtype=np.float32)
        shifts_all = np.zeros((n_drugs,), dtype=np.float32)
        cross_r_all = np.zeros((n_drugs,), dtype=np.float32)

        for i in range(n_drugs):
            b1 = self._pack_slice_to_tensors(pack, i, i + 1, dev)
            d_full = b1["dx"].expand(24, -1).contiguous()
            d_base = d_full.clone()
            d_base[:, self.all_d_pw] = 0.0
            d_diff = d_full - d_base

            seed_a24_list: list[np.ndarray] = []
            seed_a70_list: list[np.ndarray] = []
            seed_errs: list[float] = []
            seed_shifts: list[float] = []

            for mod in self.models:
                with torch.no_grad():
                    ctx1 = mod.encode_static_context(b1)

                gd_sum = torch.zeros_like(d_full)
                gt_sum = torch.zeros_like(tx_full)
                for al in alphas:
                    di = (d_base + al * d_diff).detach().requires_grad_(True)
                    ti = (tx_base + al * tx_diff).detach().requires_grad_(True)
                    out_24 = mod.forward_ig_with_static_ctx(di, ti, ctx1, window=win_key)
                    target = out_24[int(tissue_idx)] if tissue_idx is not None else out_24.sum()
                    gd, gt = torch.autograd.grad(target, (di, ti), allow_unused=True)
                    if gd is not None:
                        gd_sum += gd.detach()
                    if gt is not None:
                        gt_sum += gt.detach()

                ig_d = ((gd_sum / float(steps)) * d_diff).detach().cpu().numpy()
                ig_t = ((gt_sum / float(steps)) * tx_diff).detach().cpu().numpy()

                if tissue_idx is not None:
                    ti_int = int(tissue_idx)
                    a70 = np.array(
                        [
                            float(ig_d[ti_int, self.pw_d_idx[p]].sum() + ig_t[ti_int, self.pw_t_idx[p]].sum())
                            for p in range(70)
                        ],
                        dtype=np.float64,
                    )
                    seed_a70_list.append(a70)
                    with torch.no_grad():
                        yf = float(mod.forward_ig_with_static_ctx(d_full, tx_full, ctx1, window=win_key)[ti_int].item())
                        yb = float(mod.forward_ig_with_static_ctx(d_base, tx_base, ctx1, window=win_key)[ti_int].item())
                    seed_errs.append(abs(float(a70.sum()) - (yf - yb)))
                    seed_shifts.append(yf - yb)
                else:
                    a24 = np.zeros((24, 70), dtype=np.float64)
                    for p in range(70):
                        a24[:, p] = ig_d[:, self.pw_d_idx[p]].sum(axis=1) + ig_t[:, self.pw_t_idx[p]].sum(axis=1)
                    a70 = a24.mean(axis=0)
                    seed_a24_list.append(a24)
                    seed_a70_list.append(a70)
                    with torch.no_grad():
                        yf_24 = mod.forward_ig_with_static_ctx(d_full, tx_full, ctx1, window=win_key).cpu().numpy()
                        yb_24 = mod.forward_ig_with_static_ctx(d_base, tx_base, ctx1, window=win_key).cpu().numpy()
                    yf = float(yf_24.mean())
                    yb = float(yb_24.mean())
                    seed_errs.append(abs(float(a70.sum()) - (yf - yb)))
                    seed_shifts.append(yf - yb)

            arr_a70 = np.stack(seed_a70_list, axis=0)
            ig_70_all[i] = arr_a70.mean(axis=0).astype(np.float32)
            if tissue_idx is None and seed_a24_list:
                ig_24x70_all[i] = np.mean(np.stack(seed_a24_list, axis=0), axis=0).astype(np.float32)

            comp_errs_all[i] = float(np.max(seed_errs)) if seed_errs else 0.0
            shifts_all[i] = float(np.mean(seed_shifts)) if seed_shifts else 0.0

            rs: list[float] = []
            for a_i in range(self.n_seeds):
                sa = float(np.std(arr_a70[a_i]))
                if sa <= 1e-8:
                    continue
                for b_i in range(a_i + 1, self.n_seeds):
                    sb = float(np.std(arr_a70[b_i]))
                    if sb <= 1e-8:
                        continue
                    r = float(np.corrcoef(arr_a70[a_i], arr_a70[b_i])[0, 1])
                    if np.isfinite(r):
                        rs.append(r)
            cross_r_all[i] = float(np.mean(rs)) if rs else 0.0

        top_pos, top_neg, all_pw, all_fam = (
            self._format_ig_summary(ig_70_all[0]) if n_drugs > 0 else ([], [], [], [])
        )
        res: dict[str, Any] = {
            "ig_70": ig_70_all,
            "completeness_err_max": comp_errs_all,
            "pathways_70": self.pathways_70,
            "top_positive": top_pos,
            "top_negative": top_neg,
            "all_70_pathways": all_pw,
            "all_36_families": all_fam,
            "completeness_error": round(float(comp_errs_all[0]), 6) if n_drugs > 0 else 0.0,
            "pathway_directional_shift": round(float(shifts_all[0]), 5) if n_drugs > 0 else 0.0,
            "cross_seed_r": round(float(cross_r_all[0]), 4) if n_drugs > 0 else 0.0,
            "n_seeds": self.n_seeds,
            "n_steps": steps,
            "window": "<=10 uM" if win_key == "10" else "<=100 uM",
            "method": IG_METHOD_NAME,
        }
        if tissue_idx is None:
            res["ig_24x70"] = ig_24x70_all
        return res
