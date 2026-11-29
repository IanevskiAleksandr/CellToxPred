from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import (
    AllChem,
    Crippen,
    Descriptors,
    FilterCatalog,
    Fragments,
    Lipinski,
    MACCSkeys,
    MolSurf,
    rdFingerprintGenerator,
    rdMolDescriptors,
)
from rdkit.Chem.MolStandardize import rdMolStandardize

from .dmpnn import LincsImputer, collate_graphs, smiles_to_graph

RDLogger.DisableLog("rdApp.*")

POPCNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

COORDINATION_METAL_Z: frozenset[int] = frozenset({
    31, 33, 44, 45, 46, 51, 76, 77, 78, 79, 83,
})

MEDCHEM_NAMES = [
    "basic_aliphatic_amine_cnt", "protonated_basic_amine_cnt", "total_basic_N_cnt", "has_basic_N",
    "carboxylic_acid_cnt", "sulfonic_acid_cnt", "tetrazole_cnt", "phosphoric_acid_cnt",
    "acidic_group_cnt", "has_acidic", "is_zwitterion_proxy",
    "LogP", "LogP_sq", "TPSA", "LogP_over_TPSA_p10", "CAD_score",
    "Pfizer_3_75_margin", "GSK_4_400_margin", "Fsp3",
    "NumAromaticRings", "NumAliphaticRings", "NumFusedAromaticRings", "HeavyAtomCount",
    "Halogen_F_cnt", "Halogen_Cl_cnt", "Halogen_Br_cnt", "Halogen_I_cnt", "Halogen_total_cnt",
    "HeteroatomRatio",
    "Alert_PAINS_cnt", "Alert_BRENK_cnt", "Alert_NIH_cnt", "Alert_ZINC_cnt", "Alert_Total_cnt",
]

LINCS_DESCRIPTORS = [
    ("MW", Descriptors.ExactMolWt), ("logP", Crippen.MolLogP), ("MR", Crippen.MolMR),
    ("TPSA", Descriptors.TPSA), ("HBD", Lipinski.NumHDonors), ("HBA", Lipinski.NumHAcceptors),
    ("RotatableBonds", Lipinski.NumRotatableBonds), ("FractionCSP3", Descriptors.FractionCSP3),
    ("AromaticRings", Lipinski.NumAromaticRings), ("AliphaticRings", Lipinski.NumAliphaticRings),
    ("NumRings", lambda m: rdMolDescriptors.CalcNumRings(m)),
    ("HeavyAtoms", Lipinski.HeavyAtomCount),
    ("Heteroatoms", lambda m: rdMolDescriptors.CalcNumHeteroatoms(m)),
    ("AromaticAtoms", lambda m: sum(a.GetIsAromatic() for a in m.GetAtoms())),
    ("FormalCharge", lambda m: Chem.GetFormalCharge(m)),
    ("NumStereoAtoms", lambda m: rdMolDescriptors.CalcNumAtomStereoCenters(m)),
    ("NumNHOH", Lipinski.NHOHCount), ("NumNO", Lipinski.NOCount),
    ("NumSatHetCycles", Lipinski.NumSaturatedHeterocycles),
    ("NumSatCarbocyc", Lipinski.NumSaturatedCarbocycles),
    ("NumAroHeterocyc", Lipinski.NumAromaticHeterocycles),
    ("BertzCT", Descriptors.BertzCT), ("Chi0", Descriptors.Chi0n),
    ("BalabanJ", Descriptors.BalabanJ),
    ("Kappa1", Descriptors.Kappa1), ("Kappa2", Descriptors.Kappa2), ("Kappa3", Descriptors.Kappa3),
    (
        "Lipinski_violations",
        lambda m: int(Descriptors.MolWt(m) > 500)
        + int(Crippen.MolLogP(m) > 5)
        + int(Lipinski.NumHDonors(m) > 5)
        + int(Lipinski.NumHAcceptors(m) > 10),
    ),
    ("n_NO2", Fragments.fr_nitro), ("n_NO", Fragments.fr_nitro_arom),
    ("n_amide", Fragments.fr_amide), ("n_ester", Fragments.fr_ester),
    ("n_amine_pri", Fragments.fr_NH2), ("n_amine_sec", Fragments.fr_NH1),
    ("n_amine_ter", Fragments.fr_NH0), ("n_aniline", Fragments.fr_aniline),
    ("n_phenol", Fragments.fr_phenol), ("n_sulfonamide", Fragments.fr_sulfonamd),
    ("n_alkyl_halide", Fragments.fr_alkyl_halide),
    ("n_aryl_halide", Fragments.fr_halogen),
    ("n_thiol", Fragments.fr_SH), ("n_aldehyde", Fragments.fr_aldehyde),
    ("n_ketone", Fragments.fr_ketone), ("n_imine", Fragments.fr_Imine),
    ("n_isocyanate", Fragments.fr_isocyan), ("n_isothiocyanate", Fragments.fr_isothiocyan),
    ("n_oxazole", Fragments.fr_oxazole), ("n_furan", Fragments.fr_furan),
    ("n_pyridine", Fragments.fr_pyridine), ("n_morpholine", Fragments.fr_morpholine),
    ("n_piperidine", Fragments.fr_piperdine), ("n_piperazine", Fragments.fr_piperzine),
    ("n_thiazole", Fragments.fr_thiazole),
    ("n_unbrch_alkane", Fragments.fr_unbrch_alkane), ("n_quat_N", Fragments.fr_quatN),
]

ALERT_SMARTS = [
    ("basic_amine", "[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N=*);!$(Nc);!$(N[N,O])]"),
    ("quat_amm", "[NX4+;!$([N+](=O)[O-])]"),
    ("carboxylic_acid", "[CX3](=O)[OX2H1,OX1-]"),
    ("sulfonamide", "[SX4](=O)(=O)[NX3]"),
    ("phenol_catechol", "[OX2H][cX3]:[c]"),
    ("aniline", "[NX3;H2,H1][cX3]"),
    ("nitro_arom", "[$([NX3](=O)=O),$([NX3+](=O)[O-])][c]"),
    ("quinone_like", "[#6]1([#6]=[#6][#6](=[O,N])[#6]=[#6]1)=[O,N]"),
    ("hydrazine", "[NX3][NX3]"),
    ("thiophene", "s1cccc1"),
    ("furan", "o1cccc1"),
    ("epoxide_aziridine", "[O,N]1CC1"),
    ("michael_acceptor", "[CX3]=[CX3][CX3]=[O,N,S]"),
    ("alkyl_halide", "[CX4][F,Cl,Br,I]"),
    ("aryl_halide", "[c][F,Cl,Br,I]"),
    ("polyhalo_c", "[CX4]([F,Cl,Br,I])([F,Cl,Br,I])"),
    ("thioamide_thiourea", "[CX3](=S)[NX3]"),
    ("methylenedioxy", "c1cc2OCOc2cc1"),
    ("terminal_alkyne", "[CX2]#[CX2H1]"),
    ("beta_lactam", "O=C1CCN1"),
    ("acyl_halide_anhydride", "[CX3](=O)[F,Cl,Br,I,OX2C(=O)]"),
    ("polyol_sugar", "[OX2H][CX4][CX4]([OX2H])[CX4]([OX2H])"),
]


def _num_fused_aromatic_rings(m) -> int:
    ri = m.GetRingInfo()
    bond_rings = ri.BondRings()
    if not bond_rings:
        return 0
    arom_rings = [
        set(br) for br in bond_rings
        if all(m.GetBondWithIdx(b).GetIsAromatic() for b in br)
    ]
    n_ar = len(arom_rings)
    if n_ar < 2:
        return 0
    fused = 0
    for i in range(n_ar):
        ri_set = arom_rings[i]
        for j in range(n_ar):
            if i != j and not ri_set.isdisjoint(arom_rings[j]):
                fused += 1
                break
    return fused


def tanimoto_packed_matrix(a_p: np.ndarray, b_p: np.ndarray) -> np.ndarray:
    a_bits = POPCNT_LUT[a_p].sum(axis=1, dtype=np.float32)[:, None]
    b_bits = POPCNT_LUT[b_p].sum(axis=1, dtype=np.float32)[None, :]
    if len(a_p) <= 32:
        inter = POPCNT_LUT[a_p[:, None, :] & b_p[None, :, :]].sum(axis=2, dtype=np.float32)
    else:
        af = np.unpackbits(a_p, axis=1).astype(np.float32)
        bf = np.unpackbits(b_p, axis=1).astype(np.float32)
        inter = af @ bf.T
    denom = np.maximum(a_bits + b_bits - inter, np.float32(1.0))
    return inter / denom


def rbf_cosine_kernel(a_z: np.ndarray, b_z: np.ndarray) -> np.ndarray:
    a_f = np.ascontiguousarray(a_z, dtype=np.float32)
    b_f = np.ascontiguousarray(b_z, dtype=np.float32)
    a_n2 = (a_f * a_f).sum(axis=1, keepdims=True)
    b_n2 = (b_f * b_f).sum(axis=1)[None, :]
    dim = float(b_f.shape[1])
    d2 = np.maximum(a_n2 + b_n2 - np.float32(2.0) * (a_f @ b_f.T), np.float32(0.0))
    k_rbf = np.exp(-d2 / np.float32(1.5 * dim))
    a_unit = a_f / np.maximum(np.sqrt(a_n2), np.float32(1e-6))
    b_unit = b_f / np.maximum(np.sqrt(b_n2.T), np.float32(1e-6))
    k_cos = np.float32(0.5) * (np.float32(1.0) + np.clip(a_unit @ b_unit.T, np.float32(-1.0), np.float32(1.0)))
    return np.float32(0.60) * k_rbf + np.float32(0.40) * k_cos


def build_combined_kernel(
    e2048_a: np.ndarray, f256_a: np.ndarray, phys_a: np.ndarray, dx_a: np.ndarray,
    e2048_b: np.ndarray, f256_b: np.ndarray, phys_b: np.ndarray, dx_b: np.ndarray,
) -> np.ndarray:
    k1 = tanimoto_packed_matrix(e2048_a, e2048_b)
    k2 = tanimoto_packed_matrix(f256_a, f256_b)
    k3 = rbf_cosine_kernel(phys_a, phys_b)
    k4 = rbf_cosine_kernel(dx_a[:, :424], dx_b[:, :424])
    return (0.42 * k1 + 0.18 * k2 + 0.18 * k3 + 0.22 * k4).astype(np.float32)


class CellToxPredFeaturizer:
    def __init__(self, data_dir: Path, device: torch.device | None = None) -> None:
        base = Path(data_dir)
        self.bundle_dir = (base / "inference_bundle") if (base / "inference_bundle").exists() else base
        self.device = device or torch.device("cpu")

        self._lfc = rdMolStandardize.LargestFragmentChooser()
        self._uncharger = rdMolStandardize.Uncharger()
        self._desc_map = dict(Descriptors._descList)

        self._gen_e4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        self._gen_e6 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
        self._gen_f4 = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=2048,
            atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
        )
        self._gen_ap = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)
        self._gen_tt = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048)
        self._gen_rdk = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048)

        def _make_cat(enum_val):
            p = FilterCatalog.FilterCatalogParams()
            p.AddCatalog(enum_val)
            return FilterCatalog.FilterCatalog(p)

        self._fc_pains = _make_cat(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
        self._fc_brenk = _make_cat(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
        self._fc_nih = _make_cat(FilterCatalog.FilterCatalogParams.FilterCatalogs.NIH)
        self._fc_zinc = _make_cat(FilterCatalog.FilterCatalogParams.FilterCatalogs.ZINC)

        self._p_basic_n = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N=*)]")
        self._p_basic_np = Chem.MolFromSmarts("[NX4+;H3,H2,H1;!$([N+]-[O-])]")
        self._p_carboxyl = Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]")
        self._p_sulfonic = Chem.MolFromSmarts("[SX4](=O)(=O)[OX2H1,OX1-]")
        self._p_tetrazole_h = Chem.MolFromSmarts("c1nnn[nH]1")
        self._p_tetrazole_a = Chem.MolFromSmarts("c1nnn[n-]1")
        self._p_phosphoric = Chem.MolFromSmarts("[PX4](=O)([OX2H1,OX1-])[OX2H1,OX1-,OX2]")
        self._alert_smarts = [(nm, Chem.MolFromSmarts(sma)) for nm, sma in ALERT_SMARTS]

        z_scl = np.load(self.bundle_dir / "feature_scalers.npz", allow_pickle=False)
        self.desc_names = [str(x) for x in z_scl["desc_names"]]
        self._desc_fns = [self._desc_map.get(nm) for nm in self.desc_names]
        self.desc_med = z_scl["desc_med_imp"].astype(np.float64)
        self.desc_qlo = z_scl["desc_q_lo"].astype(np.float64)
        self.desc_qhi = z_scl["desc_q_hi"].astype(np.float64)
        self.desc_ctr = z_scl["desc_center"].astype(np.float64)
        self.desc_scl = z_scl["desc_scale"].astype(np.float64)
        self.med_med = z_scl["med_med_imp"].astype(np.float64)
        self.med_qlo = z_scl["med_q_lo"].astype(np.float64)
        self.med_qhi = z_scl["med_q_hi"].astype(np.float64)
        self.med_ctr = z_scl["med_center"].astype(np.float64)
        self.med_scl = z_scl["med_scale"].astype(np.float64)
        self.svd_ecfp4_T = z_scl["svd_ecfp4_components"].astype(np.float32).T
        self.svd_fcfp4_T = z_scl["svd_fcfp4_components"].astype(np.float32).T
        self.svd_ap_T = z_scl["svd_atompair_components"].astype(np.float32).T
        self.svd_rdk_T = z_scl["svd_rdkpath_components"].astype(np.float32).T
        self.svd_cnt_T = z_scl["svd_ecfp4_cnt_components"].astype(np.float32).T
        z_scl.close()

        dmpnn_dir = self.bundle_dir / "dmpnn"
        self.dmpnn = LincsImputer().to(self.device)
        sd = torch.load(dmpnn_dir / "lincs_imputer_full.pt", map_location=self.device, weights_only=False)
        self.dmpnn.load_state_dict(sd)
        self.dmpnn.eval()
        self.dmpnn_desc_mu = np.load(dmpnn_dir / "desc_mu.npy").astype(np.float32)
        self.dmpnn_desc_sd = np.load(dmpnn_dir / "desc_sd.npy").astype(np.float32)
        self.dmpnn_y_mu = np.load(dmpnn_dir / "y_mu.npy").astype(np.float32)
        self.dmpnn_y_sd = np.load(dmpnn_dir / "y_sd.npy").astype(np.float32)
        self.rdkit_mu = np.load(dmpnn_dir / "rdkit_mu.npy").astype(np.float32)
        self.rdkit_sd = np.load(dmpnn_dir / "rdkit_sd.npy").astype(np.float32)

        z_pw = np.load(dmpnn_dir / "pathway_scalers.npz", allow_pickle=True)
        self.drug_mu = z_pw["drug_mu"].astype(np.float32)
        self.drug_sd = z_pw["drug_sd"].astype(np.float32)
        self.chem_mu = z_pw["chem_mu"].astype(np.float32)
        self.chem_sd = z_pw["chem_sd"].astype(np.float32)
        self.pca_mean = z_pw["pca_mean"].astype(np.float32)
        self.pca_comp_T = z_pw["pca_components"].astype(np.float32).T
        self.pathway_defaults = z_pw["defaults_424"].astype(np.float32)
        self.imp_to_canon_src = z_pw["imp_to_canon_src"].astype(np.int32)
        self.imp_to_canon_dst = z_pw["imp_to_canon_dst"].astype(np.int32)
        self.g_dim = int(z_pw["g_dim"])
        pwy_meta = json.loads(str(z_pw["pwy_ix_json"]))
        self.pwy_up_col = pwy_meta["up_col"]
        self.pwy_dn_col = pwy_meta["dn_col"]
        self.pwy_ab_col = pwy_meta["ab_col"]
        self.pwy_gene_ix = pwy_meta["gene_ix"]
        z_pw.close()

        z_krr = np.load(self.bundle_dir / "perturbation_imputers.npz", allow_pickle=False)
        self.phys_mu = z_krr["phys_mu"].astype(np.float32)
        self.phys_sd = z_krr["phys_sd"].astype(np.float32)
        self.pert_ecfp = z_krr["pert_ecfp2048"]
        self.pert_raw424 = z_krr["pert_raw424"].astype(np.float32)
        self.krr_ev = {
            "e2048": z_krr["ev_e2048"], "f256": z_krr["ev_f256"],
            "pz": z_krr["ev_pz"].astype(np.float32), "dx": z_krr["ev_dx424"].astype(np.float32),
            "W": z_krr["ev_W"].astype(np.float32), "mu": z_krr["ev_mu"].astype(np.float32),
        }
        self.krr_fc = {
            "e2048": z_krr["fc_e2048"], "f256": z_krr["fc_f256"],
            "pz": z_krr["fc_pz"].astype(np.float32), "dx": z_krr["fc_dx424"].astype(np.float32),
            "W70": z_krr["fc_W70"].astype(np.float32), "mu70": z_krr["fc_mu70"].astype(np.float32),
        }
        z_krr.close()

        z_pub = np.load(self.bundle_dir / "bioomics_public_x.npz", allow_pickle=False)
        self.om_ik2i = {str(k): i for i, k in enumerate(z_pub["om_ik14"])}
        self.om_pca96 = z_pub["om_pca96"]
        self.om_lin24 = z_pub["om_lin24"]
        self.lb_ik2i = {str(k): i for i, k in enumerate(z_pub["lb_ik14"])}
        self.lb_pca96 = z_pub["lb_pca96"]
        self.lb_dep24 = z_pub["lb_dep24"]
        self.tm_ik2i = {str(k): i for i, k in enumerate(z_pub["tm_ik14"])}
        self.tm_pca64 = z_pub["tm_pca64"]
        self.tm_dep24 = z_pub["tm_dep24"]
        z_pub.close()

        z_nov = np.load(self.bundle_dir / "tanimoto_novelty_ref.npz", allow_pickle=False)
        self.nov_train_fp = z_nov["u1_deploy_ecfp4_packed"]
        self.nov_all_fp = z_nov["u1_all_ecfp4_packed"]
        self.nov_train_names = (
            [str(x) for x in z_nov["u1_deploy_names"]]
            if "u1_deploy_names" in z_nov
            else [f"TrainDrug_{i}" for i in range(len(self.nov_train_fp))]
        )
        self.nov_all_names = (
            [str(x) for x in z_nov["u1_all_names"]]
            if "u1_all_names" in z_nov
            else [f"TrainDrug_{i}" for i in range(len(self.nov_all_fp))]
        )
        z_nov.close()

    @staticmethod
    def _normalize_pt_ammine_dative(mol: Any) -> Any:
        dative_pairs: list[tuple[int, int]] = []
        for b in mol.GetBonds():
            if b.GetBondType() != Chem.BondType.DATIVE:
                continue
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if a1.GetAtomicNum() == 7 and a2.GetAtomicNum() == 78:
                n_atom = a1
            elif a2.GetAtomicNum() == 7 and a1.GetAtomicNum() == 78:
                n_atom = a2
            else:
                continue
            if n_atom.GetFormalCharge() == 0 and n_atom.GetDegree() == 1 and n_atom.GetTotalNumHs() == 3:
                dative_pairs.append((a1.GetIdx(), a2.GetIdx()))
        if not dative_pairs:
            return mol
        try:
            rw = Chem.RWMol(mol)
            for i, j in dative_pairs:
                rw.RemoveBond(i, j)
            m_norm = rw.GetMol()
            Chem.SanitizeMol(m_norm)
            return m_norm
        except Exception:
            return mol

    def standardize_smiles(self, raw_smiles: str) -> dict[str, Any]:
        ss = str(raw_smiles or "").strip()
        if not ss:
            raise ValueError("Empty SMILES string.")
        m_raw = Chem.MolFromSmiles(ss)
        if m_raw is None:
            raise ValueError(f"Invalid SMILES string: {ss!r}")
        has_coord_metal = any(a.GetAtomicNum() in COORDINATION_METAL_Z for a in m_raw.GetAtoms())
        if has_coord_metal:
            m_raw = self._normalize_pt_ammine_dative(m_raw)
        try:
            raw_ik14 = Chem.MolToInchiKey(m_raw)[:14]
        except Exception:
            raw_ik14 = ""
        m = m_raw
        if "." in ss and not has_coord_metal:
            try:
                m_lfc = self._lfc.choose(m_raw)
                if m_lfc is not None:
                    m = m_lfc
            except Exception:
                pass
        canon_iso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
        canon_noiso = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        try:
            lfc_ik14 = Chem.MolToInchiKey(m)[:14] if ("." in ss and not has_coord_metal) else raw_ik14
        except Exception:
            lfc_ik14 = raw_ik14
        par_ik14 = lfc_ik14
        if ("+" in canon_iso or "-" in canon_iso) and not has_coord_metal:
            try:
                mu = self._uncharger.uncharge(m)
                if mu is not None:
                    par_ik14 = Chem.MolToInchiKey(mu)[:14]
            except Exception:
                pass
        formula = rdMolDescriptors.CalcMolFormula(m)
        mw = float(Descriptors.MolWt(m))
        logp = float(Crippen.MolLogP(m))
        tpsa = float(rdMolDescriptors.CalcTPSA(m))
        return {
            "raw_smiles": ss,
            "mol": m,
            "mol_raw": m_raw,
            "canon_iso": canon_iso,
            "canon_noiso": canon_noiso,
            "raw_ik14": raw_ik14,
            "lfc_ik14": lfc_ik14,
            "par_ik14": par_ik14,
            "formula": formula,
            "mw": round(mw, 2),
            "logp": round(logp, 2),
            "tpsa": round(tpsa, 1),
        }

    def _apply_robust_scaler(
        self, raw: np.ndarray, med: np.ndarray, qlo: np.ndarray, qhi: np.ndarray, ctr: np.ndarray, scl: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        X = raw.astype(np.float64, copy=True)
        bad = ~np.isfinite(X)
        if bad.any():
            r, c = np.where(bad)
            X[r, c] = med[c]
        X_imp = np.clip(X, -1e30, 1e30).astype(np.float32)
        X_clip = np.clip(X, qlo[None, :], qhi[None, :])
        X_asinh = np.arcsinh(X_clip)
        X_scaled = ((X_asinh - ctr[None, :]) / scl[None, :]).astype(np.float32)
        return X_scaled, X_imp

    def featurize_batch(self, smiles_list: list[str], use_bioomics_lookup: bool = True) -> dict[str, Any]:
        n = len(smiles_list)
        if n == 0:
            raise ValueError("Empty SMILES list.")

        std_list = [self.standardize_smiles(s) for s in smiles_list]
        mols = [d["mol"] for d in std_list]
        canon_smis = [d["canon_iso"] for d in std_list]

        n_desc = len(self._desc_fns)
        n_med = len(MEDCHEM_NAMES)
        desc_raw = np.full((n, n_desc), np.nan, dtype=np.float64)
        med_raw = np.full((n, n_med), np.nan, dtype=np.float64)

        fp_ecfp4 = np.zeros((n, 256), dtype=np.uint8)
        fp_ecfp6 = np.zeros((n, 256), dtype=np.uint8)
        fp_fcfp4 = np.zeros((n, 256), dtype=np.uint8)
        fp_maccs = np.zeros((n, 21), dtype=np.uint8)
        fp_atompair = np.zeros((n, 256), dtype=np.uint8)
        fp_torsion = np.zeros((n, 256), dtype=np.uint8)
        fp_rdkpath = np.zeros((n, 256), dtype=np.uint8)
        fp_ecfp4_cnt = np.zeros((n, 2048), dtype=np.uint8)

        e2048_raw = np.zeros((n, 2048), dtype=np.uint8)
        e1024_raw = np.zeros((n, 1024), dtype=np.uint8)
        f256_raw = np.zeros((n, 256), dtype=np.uint8)
        phys_raw = np.zeros((n, 48), dtype=np.float32)
        desc_lincs = np.zeros((n, 55), dtype=np.float32)

        maccs_buf = np.zeros((167,), dtype=np.uint8)

        for i, m in enumerate(mols):
            for j, fn in enumerate(self._desc_fns):
                if fn is None:
                    continue
                try:
                    v = float(fn(m))
                    if np.isfinite(v):
                        desc_raw[i, j] = v
                except Exception:
                    pass

            try:
                bn = float(len(m.GetSubstructMatches(self._p_basic_n)))
                bnp = float(len(m.GetSubstructMatches(self._p_basic_np)))
                tot_bn = bn + bnp
                has_bn = 1.0 if tot_bn > 0.0 else 0.0
                c_carb = float(len(m.GetSubstructMatches(self._p_carboxyl)))
                c_sulf = float(len(m.GetSubstructMatches(self._p_sulfonic)))
                c_tet = float(
                    len(m.GetSubstructMatches(self._p_tetrazole_h))
                    + len(m.GetSubstructMatches(self._p_tetrazole_a))
                )
                c_phos = float(len(m.GetSubstructMatches(self._p_phosphoric)))
                tot_ac = c_carb + c_sulf + c_tet + c_phos
                has_ac = 1.0 if tot_ac > 0.0 else 0.0
                is_zwit = 1.0 if (has_bn > 0.0 and has_ac > 0.0) else 0.0

                logp = float(Crippen.MolLogP(m))
                tpsa = float(rdMolDescriptors.CalcTPSA(m))
                molwt = float(Descriptors.MolWt(m))
                fsp3 = float(rdMolDescriptors.CalcFractionCSP3(m))
                n_arom = float(rdMolDescriptors.CalcNumAromaticRings(m))
                n_aliph = float(rdMolDescriptors.CalcNumAliphaticRings(m))
                n_fused = float(_num_fused_aromatic_rings(m))
                heavy = float(m.GetNumHeavyAtoms())
                n_f = n_cl = n_br = n_i = 0
                for atom in m.GetAtoms():
                    z = atom.GetAtomicNum()
                    if z == 9:
                        n_f += 1
                    elif z == 17:
                        n_cl += 1
                    elif z == 35:
                        n_br += 1
                    elif z == 53:
                        n_i += 1
                n_hal = float(n_f + n_cl + n_br + n_i)
                het_ratio = float(rdMolDescriptors.CalcNumHeteroatoms(m)) / max(heavy, 1.0)
                a_pains = float(len(self._fc_pains.GetMatches(m)))
                a_brenk = float(len(self._fc_brenk.GetMatches(m)))
                a_nih = float(len(self._fc_nih.GetMatches(m)))
                a_zinc = float(len(self._fc_zinc.GetMatches(m)))
                med_raw[i] = [
                    bn, bnp, tot_bn, has_bn,
                    c_carb, c_sulf, c_tet, c_phos, tot_ac, has_ac, is_zwit,
                    logp, logp * logp, tpsa, logp / (tpsa + 10.0),
                    has_bn * max(0.0, logp - 1.5),
                    (logp - 3.0) + (75.0 - tpsa) / 35.0,
                    (logp - 4.0) + (molwt - 400.0) / 100.0,
                    fsp3, n_arom, n_aliph, n_fused, heavy,
                    float(n_f), float(n_cl), float(n_br), float(n_i), n_hal, het_ratio,
                    a_pains, a_brenk, a_nih, a_zinc, a_pains + a_brenk + a_nih + a_zinc,
                ]
            except Exception:
                pass

            e4_cnt = self._gen_e4.GetCountFingerprintAsNumPy(m)
            fp_ecfp4_cnt[i] = np.minimum(e4_cnt, 255).astype(np.uint8)
            fp_ecfp4[i] = np.packbits((e4_cnt > 0).astype(np.uint8))
            fp_ecfp6[i] = np.packbits(self._gen_e6.GetFingerprintAsNumPy(m).astype(np.uint8))
            fp_fcfp4[i] = np.packbits(self._gen_f4.GetFingerprintAsNumPy(m).astype(np.uint8))
            maccs_buf.fill(0)
            DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(m), maccs_buf)
            fp_maccs[i] = np.packbits(maccs_buf)
            fp_atompair[i] = np.packbits(self._gen_ap.GetFingerprintAsNumPy(m).astype(np.uint8))
            fp_torsion[i] = np.packbits(self._gen_tt.GetFingerprintAsNumPy(m).astype(np.uint8))
            fp_rdkpath[i] = np.packbits(self._gen_rdk.GetFingerprintAsNumPy(m).astype(np.uint8))

            bv2048 = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
            DataStructs.ConvertToNumpyArray(bv2048, e2048_raw[i])
            bv1024 = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
            DataStructs.ConvertToNumpyArray(bv1024, e1024_raw[i])
            bvf256 = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=256, useFeatures=True)
            DataStructs.ConvertToNumpyArray(bvf256, f256_raw[i])

            mw = Descriptors.MolWt(m)
            logp = Crippen.MolLogP(m)
            mr = Crippen.MolMR(m)
            tpsa = MolSurf.TPSA(m)
            hbd = Lipinski.NumHDonors(m)
            hba = Lipinski.NumHAcceptors(m)
            rotb = Lipinski.NumRotatableBonds(m)
            fsp3 = rdMolDescriptors.CalcFractionCSP3(m)
            rings = rdMolDescriptors.CalcNumRings(m)
            arom_rings = rdMolDescriptors.CalcNumAromaticRings(m)
            aliph_rings = rdMolDescriptors.CalcNumAliphaticRings(m)
            hetero_rings = rdMolDescriptors.CalcNumHeterocycles(m)
            spiro = rdMolDescriptors.CalcNumSpiroAtoms(m)
            bridge = rdMolDescriptors.CalcNumBridgeheadAtoms(m)
            heavy = m.GetNumHeavyAtoms()
            hetero = Lipinski.NumHeteroatoms(m)
            fcharge = Chem.GetFormalCharge(m)
            labute = MolSurf.LabuteASA(m)
            qed_like = np.exp(-((mw - 350.0) / 250.0) ** 2 - ((logp - 2.5) / 3.0) ** 2)
            n_hal = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() in (9, 17, 35, 53))
            n_s = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 16)
            n_p = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 15)
            alert_counts = [len(m.GetSubstructMatches(pat)) if pat is not None else 0 for _, pat in self._alert_smarts]
            basic_n, acid_n = alert_counts[0], alert_counts[2]
            phys_raw[i, :26] = np.asarray([
                np.log1p(max(0.0, mw)), logp, mr / 100.0, tpsa / 100.0,
                float(hbd), float(hba), float(rotb), float(fsp3),
                float(rings), float(arom_rings), float(aliph_rings),
                float(hetero_rings), float(spiro + bridge),
                np.log1p(max(0, heavy)), float(hetero) / max(1.0, float(heavy)),
                float(fcharge), labute / 150.0, float(qed_like),
                float(n_hal), float(n_s), float(n_p),
                max(0.0, logp - 2.0) * (1.0 if basic_n > 0 else 0.0),
                max(0.0, logp - 3.0),
                max(0.0, tpsa - 120.0) / 50.0 + max(0.0, -logp) / 2.0,
                logp - 0.025 * tpsa,
                1.0 if (acid_n > 0 and logp < 2.5) else 0.0,
            ], dtype=np.float32)
            phys_raw[i, 26:] = np.log1p(np.asarray(alert_counts, dtype=np.float32))

            for j, (_, fn) in enumerate(LINCS_DESCRIPTORS):
                try:
                    desc_lincs[i, j] = float(fn(m))
                except Exception:
                    desc_lincs[i, j] = 0.0

        desc_scaled, _ = self._apply_robust_scaler(
            desc_raw, self.desc_med, self.desc_qlo, self.desc_qhi, self.desc_ctr, self.desc_scl
        )
        medchem_scaled, medchem_raw = self._apply_robust_scaler(
            med_raw, self.med_med, self.med_qlo, self.med_qhi, self.med_ctr, self.med_scl
        )

        svd_512 = np.hstack([
            np.unpackbits(fp_ecfp4, axis=1).astype(np.float32) @ self.svd_ecfp4_T,
            np.unpackbits(fp_fcfp4, axis=1).astype(np.float32) @ self.svd_fcfp4_T,
            np.unpackbits(fp_atompair, axis=1).astype(np.float32) @ self.svd_ap_T,
            np.unpackbits(fp_rdkpath, axis=1).astype(np.float32) @ self.svd_rdk_T,
        ]).astype(np.float32)
        svd_cnt_128 = (np.log1p(fp_ecfp4_cnt.astype(np.float32)) @ self.svd_cnt_T).astype(np.float32)
        chem891 = np.hstack([desc_scaled, medchem_scaled, svd_512, svd_cnt_128]).astype(np.float32)
        fp6 = np.stack([fp_ecfp4, fp_ecfp6, fp_fcfp4, fp_atompair, fp_rdkpath, fp_torsion], axis=1).astype(np.uint8)

        phys_raw = np.nan_to_num(phys_raw, nan=0.0, posinf=10.0, neginf=-10.0)
        phys_z = np.clip((phys_raw - self.phys_mu) / self.phys_sd, -6.0, 6.0).astype(np.float32)
        e2048_p = np.packbits(e2048_raw, axis=1)
        f256_p = np.packbits(f256_raw, axis=1)

        graphs = []
        for i, smi_c in enumerate(canon_smis):
            g = smiles_to_graph(smi_c)
            if g is not None:
                graphs.append((i, g))
        ranks = np.full((n, self.g_dim), 0.5, dtype=np.float32)
        if graphs:
            idx_ok = [x[0] for x in graphs]
            batch = collate_graphs([x[1] for x in graphs])
            dz = np.clip(
                np.nan_to_num((desc_lincs[idx_ok] - self.dmpnn_desc_mu) / (self.dmpnn_desc_sd + 1e-6)),
                -5.0, 5.0,
            ).astype(np.float32)
            batch["desc"] = torch.from_numpy(dz)
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(self.device)
            with torch.no_grad():
                sig_z = self.dmpnn(batch).cpu().numpy()
            sig = sig_z * self.dmpnn_y_sd + self.dmpnn_y_mu
            for loc_i, orig_i in enumerate(idx_ok):
                r_full = pd.Series(sig[loc_i]).rank(pct=True).to_numpy(dtype=np.float32)
                ranks[orig_i, self.imp_to_canon_dst] = r_full[self.imp_to_canon_src]

        praw = np.broadcast_to(self.pathway_defaults, (n, 424)).copy()
        for up_c, dn_c, ab_c, ix in zip(self.pwy_up_col, self.pwy_dn_col, self.pwy_ab_col, self.pwy_gene_ix):
            if ix:
                r = ranks[:, ix]
                praw[:, up_c] = r.mean(axis=1)
                praw[:, dn_c] = (1.0 - r).mean(axis=1)
                praw[:, ab_c] = np.abs(r - 0.5).mean(axis=1) * 2.0
        pathz = np.clip((praw - self.drug_mu) / (self.drug_sd + 1e-6), -5.0, 5.0)

        tani_pert = tanimoto_packed_matrix(e2048_p, self.pert_ecfp)
        k_nn = 10
        topk = np.argpartition(-tani_pert, k_nn, axis=1)[:, :k_nn]
        nr = np.zeros((n, 424), dtype=np.float32)
        top1_sim = np.zeros(n, dtype=np.float32)
        for r_i in range(n):
            rs = tani_pert[r_i, topk[r_i]]
            ord_s = np.argsort(-rs)
            ni = topk[r_i][ord_s]
            ns_sim = rs[ord_s]
            top1_sim[r_i] = ns_sim[0]
            w = ns_sim + 0.01
            w = w / w.sum()
            nr[r_i] = (self.pert_raw424[ni] * w[:, None]).sum(axis=0)
        nz = np.clip((nr - self.drug_mu) / (self.drug_sd + 1e-6), -5.0, 5.0)
        w_nn = (1.0 / (1.0 + np.exp(-10.0 * (top1_sim - 0.30)))).astype(np.float32)[:, None]
        blended_424 = ((1.0 - w_nn) * pathz + w_nn * nz).astype(np.float32)

        desc_z_lincs = (desc_lincs - self.rdkit_mu) / (self.rdkit_sd + 1e-6)
        pc_in = np.clip(np.nan_to_num(np.concatenate([e2048_raw.astype(np.float32), desc_z_lincs], axis=1)), -5.0, 5.0)
        pc = ((pc_in - self.pca_mean[None, :]) @ self.pca_comp_T).astype(np.float32)
        chem_64 = np.clip((pc - self.chem_mu) / (self.chem_sd + 1e-6), -5.0, 5.0)

        dx_pathway = np.concatenate([blended_424, chem_64], axis=1).astype(np.float32)

        K_fc = build_combined_kernel(
            e2048_p, f256_p, phys_z, dx_pathway,
            self.krr_fc["e2048"], self.krr_fc["f256"], self.krr_fc["pz"], self.krr_fc["dx"],
        )
        pred_fc70 = np.clip(K_fc @ self.krr_fc["W70"] + self.krr_fc["mu70"], -5.0, 5.0)

        K_ev = build_combined_kernel(
            e2048_p, f256_p, phys_z, dx_pathway,
            self.krr_ev["e2048"], self.krr_ev["f256"], self.krr_ev["pz"], self.krr_ev["dx"],
        )
        pred_ev186 = np.clip(K_ev @ self.krr_ev["W"] + self.krr_ev["mu"], -5.0, 5.0)
        bio_x = np.concatenate([pred_ev186, pred_fc70], axis=1).astype(np.float32)

        om_has_meas = np.zeros(n, dtype=bool)
        om_pca96 = np.zeros((n, 96), dtype=np.float32)
        om_lin24 = np.zeros((n, 24, 16), dtype=np.float32)
        lb_has_meas = np.zeros(n, dtype=bool)
        lb_pca96 = np.zeros((n, 96), dtype=np.float32)
        lb_dep24 = np.zeros((n, 24, 14), dtype=np.float32)
        tm_has_meas = np.zeros(n, dtype=bool)
        tm_pca64 = np.zeros((n, 64), dtype=np.float32)
        tm_dep24 = np.zeros((n, 24, 14), dtype=np.float32)

        if use_bioomics_lookup:
            for i, d in enumerate(std_list):
                iks = [k for k in (d["par_ik14"], d["lfc_ik14"], d["raw_ik14"]) if k]
                for k in iks:
                    if k in self.om_ik2i:
                        idx = self.om_ik2i[k]
                        om_has_meas[i] = True
                        om_pca96[i] = self.om_pca96[idx].astype(np.float32)
                        om_lin24[i] = self.om_lin24[idx].astype(np.float32)
                        break
                for k in iks:
                    if k in self.lb_ik2i:
                        idx = self.lb_ik2i[k]
                        lb_has_meas[i] = True
                        lb_pca96[i] = self.lb_pca96[idx].astype(np.float32)
                        lb_dep24[i] = self.lb_dep24[idx].astype(np.float32)
                        break
                for k in iks:
                    if k in self.tm_ik2i:
                        idx = self.tm_ik2i[k]
                        tm_has_meas[i] = True
                        tm_pca64[i] = self.tm_pca64[idx].astype(np.float32)
                        tm_dep24[i] = self.tm_dep24[idx].astype(np.float32)
                        break

        tan_train = tanimoto_packed_matrix(fp_ecfp4, self.nov_train_fp)
        tan_all = tanimoto_packed_matrix(fp_ecfp4, self.nov_all_fp)
        dep_argmax = tan_train.argmax(axis=1)
        max_tan_train = tan_train[np.arange(n), dep_argmax].astype(np.float32)
        nearest_train_name = [self.nov_train_names[int(j)] for j in dep_argmax]
        max_tan_all = tan_all.max(axis=1).astype(np.float32)
        k10 = min(10, tan_train.shape[1])
        top10_tan = np.partition(tan_train, -k10, axis=1)[:, -k10:].mean(axis=1).astype(np.float32)

        return {
            "meta": std_list,
            "desc_scaled": desc_scaled,
            "medchem_scaled": medchem_scaled,
            "medchem_raw": medchem_raw,
            "svd_512": svd_512,
            "svd_ecfp4_cnt_128": svd_cnt_128,
            "chem891": chem891,
            "fp6": fp6,
            "fp_ecfp4": fp_ecfp4,
            "fp_ecfp6": fp_ecfp6,
            "fp_fcfp4": fp_fcfp4,
            "fp_maccs": fp_maccs,
            "fp_atompair": fp_atompair,
            "fp_torsion": fp_torsion,
            "fp_rdkpath": fp_rdkpath,
            "ecfp1024": e1024_raw,
            "fcfp256": f256_raw,
            "ecfp2048_packed": e2048_p,
            "fcfp256_packed": f256_p,
            "phys_z": phys_z,
            "dx": dx_pathway,
            "bx": bio_x,
            "dmpnn_pathz": pathz.astype(np.float32),
            "chem_64": chem_64,
            "om_has": om_has_meas,
            "om_pca96": om_pca96,
            "om_lin24": om_lin24,
            "lb_has": lb_has_meas,
            "lb_pca96": lb_pca96,
            "lb_dep24": lb_dep24,
            "tm_has": tm_has_meas,
            "tm_pca64": tm_pca64,
            "tm_dep24": tm_dep24,
            "max_tan_train": max_tan_train,
            "max_tan_all": max_tan_all,
            "mean_top10_tan": top10_tan,
            "nearest_train_name": nearest_train_name,
        }
