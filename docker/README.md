# CellToxPred - Docker

A single-command container for inference: drug names *or* SMILES go in, per-tissue DSStox
(<=10 uM and <=100 uM), Mondrian conformal confidence calls, and pathway attributions come out.

## What it does (in order)

1. **Resolve input** - accept SMILES directly, or resolve drug names via the offline name index
   (`data/drug_name_smiles.parquet`) with PubChem fallback cached in `/cache`.
2. **Atlas lookup first** - if the canonical SMILES is in the 56,212-compound prediction atlas
   (`data/lookup_table.parquet`), return precomputed DSStox and uncertainty values.
3. **NN inference fallback** - if not in the atlas (or with `--no-cache`), featurize the SMILES
   (RDKit descriptors, fingerprints, D-MPNN and perturbation imputers) and run the eight-seed
   two-tower ensemble (`data/celltoxpred_twotower_m8.pt`).
4. **Conformal confidence calls** - assign each tissue `high`, `low`, or `uncertain` using
   out-of-fold Mondrian conformal intervals (`alpha = 0.05`) around `DSStox = 5.0` for both the
   clinical (`<=10 uM`) and safety-margin (`<=100 uM`) exposure windows.
5. **Pathway attribution** - compute Conditional Integrated Gradients across the 70 pathways
   directly through the network and summarize them into 36 low-overlap pathway families.

## CPU vs GPU

| | CPU image | GPU image |
|---|---|---|
| Build | `docker build -t celltoxpred:cpu -f docker/Dockerfile .` | `docker build --build-arg BASE=pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime -t celltoxpred:gpu -f docker/Dockerfile .` |
| Run | `docker run ... celltoxpred:cpu` | `docker run --gpus all ... celltoxpred:gpu` |
| When to use | Laptops, small lists, one-off queries | Batch jobs >1,000 drugs, library screens |

The Python code auto-detects CUDA - same image works on a GPU host if you pass `--gpus all`.

## Usage

```bash
# 1) Build (CPU)
docker build -t celltoxpred:cpu -f docker/Dockerfile .

# 2) Quick check - drug names
docker run --rm \
  -v $(pwd)/cache:/cache \
  celltoxpred:cpu --names quetiapine aripiprazole sertraline

# 3) SMILES list
docker run --rm \
  celltoxpred:cpu --smiles \
    "OCCOCCN1CCN(C2=Nc3ccccc3Sc3ccccc32)CC1" \
    "CN1CCN(CC1)CCCCSC2=NSN=C2OC"

# 4) Batch file (CSV with columns 'smiles' and/or 'name')
docker run --rm \
  -v $(pwd)/cache:/cache \
  -v $(pwd)/io:/io \
  celltoxpred:cpu --file /io/inputs.csv --csv-out /io/predictions.csv

# 5) Clinical exposure window (<=10 uM) and per-tissue attribution
docker run --rm \
  -v $(pwd)/cache:/cache \
  celltoxpred:cpu --names quetiapine --scale 10uM --tissue all
```

Model weights and atlas tables are bundled into `/app/data` at build time and can also be
overridden at runtime with `-v $(pwd)/data:/app/data:ro`.

## CLI options

| Flag | Description |
|---|---|
| `--names ...` | Compound names (offline index + PubChem fallback) |
| `--smiles ...` | SMILES strings |
| `--file CSV` | Input CSV containing a `smiles` and/or `name` column |
| `--out JSON` | Write JSON list to file (default stdout) |
| `--csv-out CSV` | Write flat per-drug CSV table |
| `--scale {100uM,10uM}` | Primary exposure window (`100uM` default or `10uM`; JSON includes both) |
| `--tissue NAME` | Tissue lineage for pathway attribution (`all` for all 24 tissues; default pan-tissue mean) |
| `--no-cache` | Skip `lookup_table.parquet` and run live network inference |
| `--no-ig` | Skip pathway attribution for faster large batch runs |
| `--batch N` | Inference batch size (default 128) |
| `--max-drugs N` | Optional cap on queries per run (`0` = unlimited) |

## Output schema

JSON (default) or CSV (with `--csv-out`):

| field | type | notes |
|---|---|---|
| `name`, `smiles`, `canon_smi`, `inchikey` | str | original input, canonical SMILES and InChIKey |
| `source` | `"atlas"` \| `"live_inference"` | where the DSStox row came from |
| `top1_tani`, `novelty_tier`, `nearest_train_name` | float / str | nearest training drug Tanimoto similarity |
| `risk_tier`, `risk_badge`, `risk_summary` | str | dual-window overall risk classification |
| `DSS`, `DSS_ci_lo`, `DSS_ci_hi`, `DSS_sigma`, `DSS_call` | object (24 tissues) | per-tissue DSStox, conformal bounds, uncertainty and confidence call |
| `DSS_max`, `DSS_median`, `DSS_mean`, `top_tissue` | float / str | summary statistics across 24 tissues |
| `clinical_10uM`, `safety_margin_100uM` | object | full 24-tissue outputs for both exposure windows |
| `dominant_family`, `top1_pathway`..`top3_pathway`, `top1_ig`..`top3_ig` | str / float | top pathway family and top pathway attributions |
| `ig_metadata` | object | attribution summary statistics |
