# CellToxPred

CellToxPred is a two-tower (drug and tissue) neural network that predicts a toxicity-oriented
drug sensitivity score (DSStox) for each drug and tissue pair across clinical (<=10 uM) and
safety-margin (<=100 uM) exposure windows. The drug side combines chemical structure, ChEMBL
target annotations, and measured or imputed perturbation profiles. The tissue side uses DepMap
expression and CRISPR essentiality profiles together with healthy Human Protein Atlas expression
profiles. A 70-pathway bottleneck links the two towers, so each prediction can be traced back to
pathway-level drug and tissue interactions via Conditional Integrated Gradients. A D-MPNN and
perturbation imputer lets the model score compounds given only a SMILES string, with Mondrian
conformal prediction intervals (alpha = 0.05) quantifying per-tissue uncertainty.

This repository contains the trained production model used by the website, a Docker image for
inference, the precomputed prediction atlas, and the evaluation code.

Web interface and atlas: https://celltoxpred.org
The released atlas covers 56,212 compounds across 24 tissues.

![CellToxPred overview](figures/figure1_ab.png)

## Validation

* Public benchmarks: mean AUROC 0.88 across three HepG2 liver cellular endpoints (ToxCast/Tox21), AUROC 0.79 on ClinTox CT_TOX, and mean AUROC 0.83 across five external benchmarks at high confidence (alpha = 0.05; 0.75 overall).
* Anti-infective panel: predicted versus measured host-cell cytotoxicity across all 99 compounds correlated at r = 0.80 to 0.88 across six tissue systems (pooled R² = 0.78 at high confidence).
* Psychotropic and human-organoid validation: quetiapine and sertraline were flagged as high-liability with lipid/sterol pathway attribution, recovered in cardiac-organoid multi-omics.

## Run with Docker

Input is drug names or SMILES. Output is per-tissue DSStox across both exposure windows,
conformal confidence tiers, and the dominant pathway family with its top pathways.

```bash
# build (CPU)
docker build -t celltoxpred:cpu -f docker/Dockerfile .

# predict by drug name
docker run --rm -v $(pwd)/cache:/cache \
    celltoxpred:cpu --names quetiapine sertraline aripiprazole

# predict by SMILES
docker run --rm \
    celltoxpred:cpu --smiles "OCCOCCN1CCN(C2=Nc3ccccc3Sc3ccccc32)CC1"

# batch CSV (columns: name and/or smiles)
docker run --rm -v $(pwd)/cache:/cache -v $(pwd)/io:/io \
    celltoxpred:cpu --file /io/inputs.csv --csv-out /io/predictions.csv
```

The GPU image, the full output schema, and the atlas-versus-network inference logic are
documented in docker/README.md.

## Run locally

```bash
pip install -r requirements.txt
python docker/predict_cli.py --names quetiapine
```

Requires Python 3.10 or newer. The model auto-detects CUDA and falls back to CPU.

## How it works

For a query compound, CellToxPred first checks the atlas (data/lookup_table.parquet, 56,212
compounds). If the compound is present, it returns the precomputed DSStox scores and uncertainty
estimates across both exposure windows. Otherwise it featurizes the SMILES and runs the
eight-seed two-tower neural network (data/celltoxpred_twotower_m8.pt). Per-tissue confidence tiers
(high, low, or uncertain) are assigned using out-of-fold Mondrian conformal intervals
(alpha = 0.05) around DSStox = 5.0, matching the production deployment. Pathway attribution is
derived directly from the network via Conditional Integrated Gradients across the 70 pathways and
summarized into 36 low-overlap pathway families.

## Repository layout

```
config.py                 paths and model constants
requirements.txt          Python deps
src/                      model, featurization, conformal and inference library
  model.py                two-tower pathway-bottleneck network
  inference.py            ensemble scoring and Conditional IG attribution
  conformal.py            Mondrian conformal intervals and confidence tiers
  featurizer.py, dmpnn.py SMILES-only chemistry and perturbation imputers
  lookup.py, evaluate.py  atlas lookup, batch prediction and evaluation metrics
docker/
  Dockerfile              CPU image (GPU via build-arg)
  predict_cli.py          the CLI served by the website
  README.md               full Docker usage and output schema
pathways/                 70-pathway dictionary, 36 families and Jaccard matrix
figures/                  model overview schematic (Figure 1a-b)
data/                     trained weights, atlas and feature tables (see below)
```

## Data files (in data/)

| file | content |
|------|---------|
| celltoxpred_twotower_m8.pt | eight-seed two-tower ensemble weights |
| lookup_table.parquet | 56,212 compound by 24 tissue DSStox atlas |
| drug_name_smiles.parquet | offline compound name to SMILES index |
| inference_bundle/ | scalers, perturbation imputers, D-MPNN weights and reference tables |
| metadata.json | pathway, tissue, lineage and model metadata |

All files are under 100 MB, so the repository clones and runs without Git LFS.

## Related data

Raw and processed RNA-seq for the cardiac and retinal organoid arms are deposited in GEO under
accession GSE334500 (https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE334500). Metabolomics
tables, dose-response measurements, model predictions, public-benchmark tables and the
tissue-specificity residual analyses are provided as Supplementary Data with the paper.

## Citation

To be updated upon publication.

Correspondence: aleksandr.ianevski@ntnu.no, magnar.bjoras@ntnu.no, denis.kainov@ntnu.no

## License

MIT License. See the LICENSE file.
