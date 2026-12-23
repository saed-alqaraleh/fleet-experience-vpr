"""Bonn-style offline baseline, single reference, numpy version of the
collaborator's P1.2 dynamic program (same graph): real node (j, m) costs
c(j, m) inside the route-prior band (|m - diag(j)| <= 300), transitions
m -> m..m+F, every node may enter the hidden state (cost h), hidden may reach
any next real node. Solved exactly (Viterbi). h = inf disables hidden states.
Usage: python scripts/bonn_single.py <orig_data_dir> <p11_data_dir>"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mfvl import evaluate  # noqa: E402
from mfvl.maxflow_linker import cosine_cost  # noqa: E402

BAND = 300
SEQ = {"reference": "boreas-2021-04-08-12-44", "night": "boreas-2021-09-14-20-00",
       "rain": "boreas-2021-04-29-15-55", "snow": "boreas-2021-01-26-11-22",
       "seasonal": "boreas-2021-10-15-12-35"}
TUNE = "boreas-2021-06-17-17-52"
QUERIES = ["night", "rain", "snow", "seasonal"]
DESCS = ["mixvpr", "resnet101", "hog"]


def load(folder, name, desc):
    rows = list(csv.DictReader(open(folder / f"{name}_poses.csv")))
    pos = np.array([[float(r["latitude"]), float(r["longitude"])] for r in rows])
    return np.load(folder / f"{name}_{desc}.npy").astype(np.float32), pos


def banded_cost(q, r):
    C = np.clip(cosine_cost(q, r), 0, 1)
    J, R = C.shape
    diag = np.rint(np.arange(J) * (R - 1) / max(J - 1, 1))
    C[np.abs(np.arange(R)[None, :] - diag[:, None]) > BAND] = np.inf
    return C


def viterbi(C, F, h):
    J, R = C.shape
    prev = C[0].astype(np.float64)
    prev_h = h
    back = np.zeros((J, R), np.int16)        # offset d (pred = m - d); -1 = from hidden
    back_h = np.zeros(J, np.int64)           # pred of hidden: real index, or -1 = hidden
    for j in range(1, J):
        # sliding min over prev[m-F .. m]
        stack = np.full((F + 1, R), np.inf)
        for d in range(F + 1):
            stack[d, d:] = prev[:R - d] if d else prev
        d_best = stack.argmin(0)
        best = stack[d_best, np.arange(R)]
        from_h = prev_h < best
        cur = C[j] + np.where(from_h, prev_h, best)
        back[j] = np.where(from_h, -1, d_best)
        m_star = int(np.argmin(prev))
        if prev[m_star] <= prev_h:
            cur_h, back_h[j] = h + prev[m_star], m_star
        else:
            cur_h, back_h[j] = h + prev_h, -1
        prev, prev_h = cur, cur_h
    path = np.full(J, -1, np.int64)
    state = -1 if prev_h < prev.min() else int(np.argmin(prev))
    for j in range(J - 1, -1, -1):
        path[j] = state
        if j == 0:
            break
        if state == -1:
            state = int(back_h[j])
        else:
            d = int(back[j, state])
            state = -1 if d == -1 else state - d
    return path


def accuracy(path, tP, rP):
    ok = path >= 0
    err = np.full(len(path), np.inf)
    d = evaluate.haversine(tP[ok, 0], tP[ok, 1], rP[path[ok], 0], rP[path[ok], 1])
    err[ok] = d
    pos = evaluate.has_true_match(tP, [rP], 25.0)
    return float((err[pos] <= 25).mean()), float((~ok).mean())


if __name__ == "__main__":
    orig, p11 = Path(sys.argv[1]), Path(sys.argv[2])
    FS, HS = (2, 3, 5, 8), (0.7, 0.8, 0.9, 1.0, np.inf)
    out = {"tuning": [], "eval": {}}
    data = {}
    for desc in DESCS:
        rX, rP = load(orig, SEQ["reference"], desc)
        tX, tP = load(p11, TUNE, desc)
        C = banded_cost(tX, rX)
        for F in FS:
            for h in HS:
                a, hid = accuracy(viterbi(C, F, h), tP, rP)
                out["tuning"].append(dict(desc=desc, F=F, h=str(h), acc25=a, hidden=hid))
        print("tuned", desc, flush=True)
    grid = {}
    for row in out["tuning"]:
        grid.setdefault((row["F"], row["h"]), []).append(row["acc25"])
    (F, h), accs = max(grid.items(), key=lambda kv: (np.mean(kv[1]), -kv[0][0]))
    out["chosen"] = dict(F=F, h=h, macro_acc25=float(np.mean(accs)))
    print("chosen", out["chosen"], flush=True)
    hv = float(h)
    for desc in DESCS:
        rX, rP = load(orig, SEQ["reference"], desc)
        out["eval"][desc] = {}
        for q in QUERIES:
            tX, tP = load(orig, SEQ[q], desc)
            C = banded_cost(tX, rX)
            res = {}
            for tag, (FF, hh) in {"chosen": (F, hv), "P1.2 setting F=5,h=0.7": (5, 0.7),
                                  "no hidden, F chosen": (F, np.inf)}.items():
                a, hid = accuracy(viterbi(C, FF, hh), tP, rP)
                res[tag] = dict(acc25=a, hidden=hid)
            out["eval"][desc][q] = res
            print(desc, q, {k: round(v["acc25"], 4) for k, v in res.items()}, flush=True)
    (ROOT / "results" / "boreas").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "boreas" / "bonn_single_extended.json").write_text(json.dumps(out, indent=2))
