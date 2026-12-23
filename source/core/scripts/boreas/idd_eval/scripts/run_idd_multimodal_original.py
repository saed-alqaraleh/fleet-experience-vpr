"""IDD Multimodal pilot: each drive in turn is the query, the other two are
references. Inputs: dN_poses.csv and dN_<desc>.npy from the collaborator.
Usage: python scripts/run_idd_multimodal.py <data_dir>"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mfvl import baselines, confidence, evaluate  # noqa: E402
from mfvl.maxflow_linker import cosine_cost, link_windowed  # noqa: E402

DRIVES = ["d0", "d1", "d2"]
K_MAX = 30          # ±30 frames at 5 fps ≈ ±33 m at 20 km/h
TOLS = (10.0, 25.0)
A, LAM = 1.0, 0.5   # extension weights, frozen from the synthetic tuning route


def load(data, d, desc):
    rows = list(csv.DictReader(open(data / f"{d}_poses.csv")))
    pos = np.array([[float(r["latitude"]), float(r["longitude"])] for r in rows])
    X = np.load(data / f"{d}_{desc}.npy").astype(np.float32)
    assert len(X) == len(pos)
    return X, pos


def recall_at(pr, p):
    ok = pr["precision"] >= p
    return float(pr["recall"][ok].max()) if ok.any() else 0.0


def score_all(methods, tP, rP, ref_frames):
    out = {}
    for name, (bref, bframe, score, lam) in methods.items():
        err = evaluate.match_errors(bref, bframe, tP, rP)
        row = {"median_err_m": float(np.median(err))}
        for tol in TOLS:
            pos = evaluate.has_true_match(tP, rP, tol)
            if lam:
                pr = confidence.pr_from_segmentation(score, err, tol, pos, lam)
            else:
                pr = evaluate.pr_curve(score, err, tol, pos)
            t = int(tol)
            row[f"acc@{t}m"] = float((err[pos] <= tol).mean())
            row[f"PR-AUC@{t}m"] = pr["auc"]
            row[f"R@95P@{t}m"] = recall_at(pr, 0.95)
            row[f"R@99P@{t}m"] = recall_at(pr, 0.99)
        out[name] = row
    return out


def run(data, desc):
    D = {d: load(data, d, desc) for d in DRIVES}
    results = {}
    for q in DRIVES:
        refs = [d for d in DRIVES if d != q]
        tD, tP = D[q]
        rP = [D[r][1] for r in refs]
        cms = [cosine_cost(tD, D[r][0]) for r in refs]
        m = {}
        sf1 = baselines.single_frame(cms[:1]); m["single-frame, 1 ref"] = (*sf1, 0)
        sf2 = baselines.single_frame(cms); m["single-frame, 2 refs"] = (*sf2, 0)
        ss = dict(seq_len=10, v_min=0.5, v_max=2.0, n_v=20, contrast=False)
        m["SeqSLAM, 2 refs"] = (*baselines.seqslam_multi(cms, **ss), 0)
        for eta in (0.01, 0.1):
            r1 = link_windowed(cms[:1], K_MAX, eta=eta)
            m[f"max-flow eta={eta}, 1 ref"] = (r1.best_ref, r1.best_frame, r1.best_cost, 0)
            r2 = link_windowed(cms, K_MAX, eta=eta)
            m[f"max-flow eta={eta}, 2 refs"] = (r2.best_ref, r2.best_frame, r2.best_cost, 0)
        s = confidence.confidence_score(r2, rP, a=A, metric="gps")
        m["+ B: ref. disagreement"] = (r2.best_ref, r2.best_frame, s, 0)
        m["+ B + A: no-match segm."] = (r2.best_ref, r2.best_frame, s, LAM)
        results[q] = score_all(m, tP, rP, None)
    return results


if __name__ == "__main__":
    data = Path(sys.argv[1])
    allres = {}
    for desc in ("hog", "resnet101"):
        res = run(data, desc)
        allres[desc] = res
        names = list(res["d0"])
        keys = list(res["d0"][names[0]])
        print(f"\n=== {desc}: mean over 3 query drives ===")
        print(f"{'method':28s} " + " ".join(f"{k:>12s}" for k in keys))
        for n in names:
            v = [np.mean([res[q][n][k] for q in DRIVES]) for k in keys]
            print(f"{n:28s} " + " ".join(f"{x:12.3f}" for x in v))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "idd_multimodal.json").write_text(json.dumps(allres, indent=2))
