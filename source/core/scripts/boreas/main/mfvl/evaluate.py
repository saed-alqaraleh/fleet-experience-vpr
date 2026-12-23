"""Evaluation against GPS (or frame-index) ground truth."""
from __future__ import annotations

import numpy as np

EARTH_R = 6_371_000.0


def haversine(lat1, lon1, lat2, lon2):
    """Distance in metres; inputs in degrees, broadcastable."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))


def match_errors(best_ref, best_frame, test_pos, ref_pos, metric="gps"):
    """Localisation error per test frame.
    test_pos : (J, 2) lat/lon, or (J,) positions along the route for metric="index"
    ref_pos  : list of per-reference arrays in the same format."""
    J = len(best_frame)
    err = np.full(J, np.inf)
    for j in range(J):
        f = best_frame[j]
        if f < 0:
            continue
        rp = ref_pos[best_ref[j]][f]
        if metric == "gps":
            err[j] = haversine(test_pos[j][0], test_pos[j][1], rp[0], rp[1])
        else:
            err[j] = abs(float(test_pos[j]) - float(rp))
    return err


def has_true_match(test_pos, ref_pos, tol, metric="gps"):
    """Whether each test frame has any reference frame within `tol`
    (frames with no true match are true negatives when rejected)."""
    out = np.zeros(len(test_pos), dtype=bool)
    for rp in ref_pos:
        if metric == "gps":
            d = haversine(test_pos[:, :1], test_pos[:, 1:2], rp[None, :, 0], rp[None, :, 1])
        else:
            d = np.abs(np.asarray(test_pos, float)[:, None] - np.asarray(rp, float)[None, :])
        out |= d.min(axis=1) <= tol
    return out


def pr_curve(score, err, tol, positives, n_thresh=200):
    """Precision-recall by sweeping an accept threshold on `score` (lower =
    more confident), as in the paper (Eq. 8).
    TP: accepted and err <= tol. FP: accepted and wrong.
    FN: frames with a true match that are rejected or wrong.
    Returns dict with precision, recall, thresholds, AUC, and recall at
    100% precision."""
    score = np.asarray(score, float)
    correct = np.asarray(err) <= tol
    finite = np.isfinite(score)
    ts = np.quantile(score[finite], np.linspace(0, 1, n_thresh))
    P, Rc = [], []
    n_pos = max(1, int(positives.sum()))
    for t in ts:
        acc = finite & (score <= t)
        tp = int((acc & correct).sum())
        fp = int((acc & ~correct).sum())
        P.append(tp / (tp + fp) if tp + fp else 1.0)
        Rc.append(tp / n_pos)
    P, Rc = np.array(P), np.array(Rc)
    order = np.argsort(Rc)
    auc = float(np.trapezoid(P[order], Rc[order]))
    r100 = float(Rc[P >= 0.999].max()) if (P >= 0.999).any() else 0.0
    return {"precision": P, "recall": Rc, "thresholds": ts, "auc": auc, "recall_at_100p": r100}


def summary(err, tols=(7, 10, 15, 25)):
    """Accuracy at several tolerances, ignoring confidence (all frames accepted)."""
    fin = np.isfinite(err)
    out = {f"acc@{t}": float((err <= t).mean()) for t in tols}
    out["median_err"] = float(np.median(err[fin])) if fin.any() else float("inf")
    return out
