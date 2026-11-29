from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent

_env_data = os.environ.get("CELLTOXPRED_DATA", "").strip()
DATA_DIR = Path(_env_data) if _env_data else (ROOT / "data")
BUNDLE_DIR = (DATA_DIR / "inference_bundle") if (DATA_DIR / "inference_bundle").exists() else DATA_DIR
MODEL_CKPT = DATA_DIR / "celltoxpred_twotower_m8.pt"
LOOKUP_PARQUET = DATA_DIR / "lookup_table.parquet"
DRUG_NAMES_PARQUET = DATA_DIR / "drug_name_smiles.parquet"
METADATA_JSON = DATA_DIR / "metadata.json"

PATHWAYS_CSV = ROOT / "pathways" / "pathways.csv"
FAMILIES_CSV = ROOT / "pathways" / "pathway_families.csv"
JACCARD_CSV = ROOT / "pathways" / "pathway_jaccard.csv"

MODEL_VERSION = "CellToxPred two-tower network (8 seeds)"

LINEAGES_24 = [
    "Biliary Tract",
    "Bladder/Urinary Tract",
    "Bone",
    "Bowel",
    "Breast",
    "CNS/Brain",
    "Cervix",
    "Esophagus/Stomach",
    "Fibroblast",
    "Head and Neck",
    "Kidney",
    "Liver",
    "Lung",
    "Lymphoid",
    "Myeloid",
    "Ovary/Fallopian Tube",
    "Pancreas",
    "Peripheral Nervous System",
    "Pleura",
    "Prostate",
    "Skin",
    "Soft Tissue",
    "Thyroid",
    "Uterus",
]

N_SEEDS = 8
MONDRIAN_ALPHA = 0.05
MONDRIAN_K_HI = 1.322372
MONDRIAN_K_LO = 2.434459
MONDRIAN_N_CAL_DRUGS = 755
UNCERTAINTY_METHOD = "Out-of-fold Mondrian conformal prediction (\u03b1 = 0.05)"
MIN_SD_FLOOR = 0.25
TOX_BOUNDARY = 5.0
IG_STEPS = 20
