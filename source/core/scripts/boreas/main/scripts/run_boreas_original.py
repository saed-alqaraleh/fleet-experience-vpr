"""Boreas: four condition queries (night, rain, snow, seasonal).
Setup "single": each query against the sunny reference only.
Setup "multi":  each query against the other four sequences (leave-one-out).
Settings are frozen from the synthetic tuning; nothing is tuned on Boreas.
Usage: python scripts/run_boreas.py <data_dir> <desc> <setup> [methods]"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mfvl import baselines, confidence, evaluate  # noqa: E402
from mfvl.maxflow_linker import coarse_to_fine_centres, cosine_cost, link_windowed  # noqa: E402

SEQ = {"reference": "boreas-2021-04-08-12-44", "night": "boreas-2021-09-14-20-00",
       "rain": "boreas-2021-04-29-15-55", "snow": "boreas-2021-01-26-11-22",
       "seasonal": "boreas-2021-10-15-12-35"}
QUERIES = ["night", "rain", "snow", "seasonal"]
K_MAX, ETA, A, LAM = 30, 0.1, 1.0, 0.5
TOLS = (10.0, 25.0)


def load(data, name, desc):
    rows = list(csv.DictReader(open(data / f"{SEQ[name]}_poses.csv")))
    pos = np.array([[float(r["latitude"]), float(r["longitude"])] for r in rows])
    X = np.load(data / f"{SEQ[name]}_{desc}.npy").astype(np.float32)
    assert len(X) == len(pos)
    return X, pos


def recall_at(pr, p):
    ok = pr["precision"] >= p
    return float(pr["recall"][ok].max()) if ok.any() else 0.0


def score(bref, bframe, s, lam, tP, rP):
    err = evaluate.match_errors(bref, bframe, tP, rP)
    row = {"median_err_m": float(np.median(err))}
    for tol in TOLS:
        pos = evaluate.has_true_match(tP, rP, tol)
        pr = (confidence.pr_from_segmentation(s, err, tol, pos, lam) if lam
              else evaluate.pr_curve(s, err, tol, pos))
        t = int(tol)
        row[f"acc@{t}m"] = float((err[pos] <= tol).mean())
        row[f"PR-AUC@{t}m"] = pr["auc"]
        row[f"R@95P@{t}m"] = recall_at(pr, 0.95)
        row[f"R@99P@{t}m"] = recall_at(pr, 0.99)
    return row


def run(data, desc, setup, methods):
    D = {k: load(data, k, desc) for k in SEQ}
    out = {}
    for q in QUERIES:
        refs = ["reference"] if setup == "single" else [k for k in SEQ if k != q]
        tD, tP = D[q]
        rP = [D[r][1] for r in refs]
        cms = [cosine_cost(tD, D[r][0]) for r in refs]
        res, t0 = {}, time.time()
        if "sf" in methods:
            res["single-frame"] = score(*baselines.single_frame(cms), 0, tP, rP)
        if "ss" in methods:
            ss = dict(seq_len=10, v_min=0.5, v_max=2.0, n_v=20, contrast=False)
            res["SeqSLAM"] = score(*baselines.seqslam_multi(cms, **ss), 0, tP, rP)
        if "mf" in methods:
            rold = link_windowed(cms, K_MAX, eta=ETA)   # centres from single-frame matches
            res["max-flow eta=0.1, single-frame centring"] = score(
                rold.best_ref, rold.best_frame, rold.best_cost, 0, tP, rP)
            cen = [coarse_to_fine_centres(cm) for cm in cms]
            r01 = link_windowed(cms, K_MAX, eta=0.01, centres=cen)
            res["max-flow eta=0.01 (2018)"] = score(r01.best_ref, r01.best_frame, r01.best_cost, 0, tP, rP)
            r = link_windowed(cms, K_MAX, eta=ETA, centres=cen)
            res["max-flow eta=0.1"] = score(r.best_ref, r.best_frame, r.best_cost, 0, tP, rP)
            s = confidence.confidence_score(r, rP, a=A if len(refs) > 1 else 0.0, metric="gps")
            if len(refs) > 1:
                res["+ B: ref. disagreement"] = score(r.best_ref, r.best_frame, s, 0, tP, rP)
            res["+ A: no-match segm." if len(refs) == 1 else "+ B + A"] = score(
                r.best_ref, r.best_frame, s, LAM, tP, rP)
        out[q] = res
        print(f"{desc} {setup} {q}: {time.time() - t0:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    data, desc, setup = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    methods = sys.argv[4].split(",") if len(sys.argv) > 4 else ["sf", "ss", "mf"]
    res = run(data, desc, setup, methods)
    outdir = ROOT / "results" / "boreas"
    outdir.mkdir(parents=True, exist_ok=True)
    f = outdir / f"{desc}_{setup}_{'-'.join(methods)}.json"
    f.write_text(json.dumps(res, indent=2))
    print(f"saved {f}")
