#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import urllib.parse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

_env_root = os.environ.get("CELLTOXPRED_ROOT", "").strip()
if _env_root:
    ROOT = Path(_env_root)
else:
    _here = Path(__file__).resolve().parent
    ROOT = _here.parent if (_here.parent / "config.py").exists() else (_here if (_here / "config.py").exists() else Path("/app"))
sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
import config
from src.lookup import CellToxPredPredictor


def stamp(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def _norm_name(name: str) -> str:
    return "".join(c for c in name.strip().lower() if c.isalnum())


def resolve_name_to_smiles(name: str, offline_map: dict[str, str], cache_path: Path | None) -> str | None:
    key = name.strip().lower()
    nkey = _norm_name(name)

    cache: dict[str, str | None] = {}
    if cache_path and cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
    if key in cache and cache[key]:
        return cache[key]

    smi = offline_map.get(key) or offline_map.get(nkey)
    if smi:
        cache[key] = smi
        if cache_path:
            try:
                cache_path.write_text(json.dumps(cache), encoding="utf-8")
            except Exception:
                pass
        return smi

    try:
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{urllib.parse.quote(name)}/property/SMILES/JSON"
        headers = {"User-Agent": "CellToxPred/2.0", "Accept": "application/json"}
        data = None
        try:
            import requests

            r = requests.get(url, timeout=15, headers=headers)
            if r.ok:
                data = r.json()
        except ImportError:
            import urllib.request

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
        if data:
            props = data.get("PropertyTable", {}).get("Properties", [])
            if props:
                smi = props[0].get("SMILES") or props[0].get("CanonicalSMILES") or props[0].get("ConnectivitySMILES")
    except Exception as exc:
        stamp(f"PubChem resolution failed for '{name}': {exc}")

    cache[key] = smi
    if cache_path:
        try:
            cache_path.write_text(json.dumps(cache), encoding="utf-8")
        except Exception:
            pass
    return smi


def _get_cache_path() -> Path:
    env_c = os.environ.get("CELLTOXPRED_CACHE", "").strip()
    candidates = ([env_c] if env_c else []) + ["/cache", str(Path(tempfile.gettempdir()) / "celltoxpred_cache")]
    for cand in candidates:
        try:
            p = Path(cand)
            p.mkdir(parents=True, exist_ok=True)
            return p / "name2smiles.json"
        except Exception:
            continue
    return Path(tempfile.gettempdir()) / "name2smiles.json"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CellToxPred: 24-tissue cellular cytotoxicity and pathway attribution CLI")
    ap.add_argument("--smiles", nargs="*", default=[], help="One or more SMILES strings")
    ap.add_argument("--names", nargs="*", default=[], help="One or more compound names (offline index + PubChem fallback)")
    ap.add_argument("--file", help="CSV file with column 'smiles' and/or 'name'")
    ap.add_argument("--out", help="JSON output file path (default: stdout)")
    ap.add_argument("--csv-out", help="CSV output file path")
    ap.add_argument(
        "--tissue",
        default=None,
        help="Optional tissue lineage for Conditional IG ('all' for all 24 tissues, or a single lineage name; default: pan-tissue mean)",
    )
    ap.add_argument(
        "--scale",
        choices=("100uM", "10uM"),
        default="100uM",
        help="Primary raw physical exposure window: '100uM' (default, safety-margin <=100 uM) or '10uM' (clinical <=10 uM). Both windows and Drug-Level OOF Mondrian conformal intervals (alpha=0.05, k_hi=1.322372, k_lo=2.434459, M=8 Two-Tower NN seeds) are always returned in JSON.",
    )
    ap.add_argument("--no-cache", action="store_true", help="Bypass precomputed lookup_table.parquet and run live inference")
    ap.add_argument("--no-ig", action="store_true", help="Skip 70-pathway Conditional Integrated Gradients for faster batch runs")
    ap.add_argument("--batch", type=int, default=128, help="Batch size for inference (default: 128)")
    ap.add_argument("--max-drugs", type=int, default=0, help="Optional cap on inputs per call (0 = unlimited)")
    args = ap.parse_args(argv)

    queries: list[dict[str, str | None]] = []
    for s in args.smiles:
        queries.append({"smiles": s, "name": None})
    for n in args.names:
        queries.append({"smiles": None, "name": n})
    if args.file:
        df_in = pd.read_csv(args.file)
        col_map = {c.strip().lower(): c for c in df_in.columns}
        s_col = col_map.get("smiles") or col_map.get("canonical_smiles") or col_map.get("canon_smi")
        n_col = col_map.get("name") or col_map.get("drug_name")
        if not s_col and not n_col:
            raise SystemExit("Input CSV must contain a 'smiles' or 'name' column.")
        for _, row in df_in.iterrows():
            sv = str(row[s_col]).strip() if (s_col and pd.notna(row[s_col])) else None
            nv = str(row[n_col]).strip() if (n_col and pd.notna(row[n_col])) else None
            if sv or nv:
                queries.append({"smiles": sv or None, "name": nv or None})

    if not queries:
        ap.print_help(sys.stderr)
        return 1

    if args.max_drugs and len(queries) > args.max_drugs:
        stamp(f"WARNING: truncating {len(queries)} inputs to --max-drugs {args.max_drugs}")
        queries = queries[: args.max_drugs]

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    stamp(f"loading CellToxPred artifacts ({len(queries)} queries, device={dev})...")
    predictor = CellToxPredPredictor(data_dir=config.DATA_DIR, device=dev)
    stamp(f"loaded in {time.perf_counter() - t0:.2f}s (atlas={len(predictor._lookup_by_smi):,}, names={len(predictor.offline_name_map):,})")

    cache_path = _get_cache_path()
    resolved: list[dict[str, str | None]] = []
    for q in queries:
        smi = q["smiles"]
        nm = q["name"]
        if not smi and nm:
            smi = resolve_name_to_smiles(nm, predictor.offline_name_map, cache_path)
        resolved.append({"name": nm, "smiles": smi})

    out_rows: list[dict] = []
    bs = max(1, int(args.batch))
    for st in range(0, len(resolved), bs):
        out_rows.extend(
            predictor.predict_batch(
                resolved[st : st + bs],
                use_cache=not args.no_cache,
                scale=args.scale,
                tissue=args.tissue,
                compute_ig=not args.no_ig,
            )
        )

    payload = json.dumps(out_rows, indent=2)
    if args.out:
        Path(args.out).write_text(payload + "\n", encoding="utf-8")
        stamp(f"wrote {args.out}")
    else:
        print(payload)

    if args.csv_out:
        flat = []
        for r in out_rows:
            if "error" in r:
                flat.append({"name": r.get("name"), "smiles": r.get("smiles"), "error": r["error"]})
                continue
            if "per_tissue" in r:
                for t in r["per_tissue"]:
                    flat.append({
                        "name": r["name"], "smiles": r["smiles"], "source": r["source"],
                        "top1_tani": r["top1_tani"], "novelty_tier": r["novelty_tier"],
                        "tissue": t["tissue"], "DSS_tissue": t["DSS"],
                        "ci_lo": t["ci_lo"], "ci_hi": t["ci_hi"], "call": t["call"],
                        "dominant_family": t["dominant_family"],
                        "top1_pathway": t["top1_pathway"], "top1_ig": t["top1_ig"],
                        "top2_pathway": t["top2_pathway"], "top2_ig": t["top2_ig"],
                        "top3_pathway": t["top3_pathway"], "top3_ig": t["top3_ig"],
                    })
            else:
                c10 = r.get("clinical_10uM") or {}
                c100 = r.get("safety_margin_100uM") or {}
                row = {
                    "name": r["name"], "smiles": r["smiles"], "canon_smi": r["canon_smi"],
                    "inchikey": r["inchikey"], "source": r["source"], "scale": r.get("scale", "100uM"),
                    "risk_badge": r.get("risk_badge", ""), "risk_tier": r.get("risk_tier", ""),
                    "top1_tani": r["top1_tani"], "novelty_tier": r["novelty_tier"],
                    "clinical_10uM_median": c10.get("DSS_median"), "clinical_10uM_n_high": c10.get("n_high_conf_toxic"),
                    "safety_margin_100uM_median": c100.get("DSS_median"), "safety_margin_100uM_n_high": c100.get("n_high_conf_toxic"),
                    "DSS_mean": r["DSS_mean"], "DSS_median": r["DSS_median"], "DSS_max": r["DSS_max"],
                    "top_tissue": r["top_tissue"],
                    "n_high_conf_toxic": r["n_high_conf_toxic"],
                    "n_uncertain": r["n_uncertain"],
                    "n_low_conf_safe": r["n_low_conf_safe"],
                    "dominant_family": r.get("dominant_family"),
                    "top1_pathway": r.get("top1_pathway"), "top1_ig": r.get("top1_ig"),
                    "top2_pathway": r.get("top2_pathway"), "top2_ig": r.get("top2_ig"),
                    "top3_pathway": r.get("top3_pathway"), "top3_ig": r.get("top3_ig"),
                }
                for lin in predictor.lineages_24:
                    row[f"DSS_{lin}"] = r["DSS"][lin]
                    row[f"CI_lo_{lin}"] = r["DSS_ci_lo"][lin]
                    row[f"CI_hi_{lin}"] = r["DSS_ci_hi"][lin]
                    row[f"Call_{lin}"] = r["DSS_call"][lin]
                flat.append(row)
        pd.DataFrame(flat).to_csv(args.csv_out, index=False)
        stamp(f"wrote {args.csv_out} ({len(flat)} rows)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
