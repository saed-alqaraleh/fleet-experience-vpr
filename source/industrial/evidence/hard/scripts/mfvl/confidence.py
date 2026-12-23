"""Extensions to the 2018 formulation.

Extension B (confidence): a score per test frame built from the cut, with
lower = more confident:
    score = match cost
            - b * cut margin              (how much cheaper the match is than
                                           the best rival shift in its column)
            + a * reference disagreement  (spread of the matched positions
                                           across references; the reference
                                           maps are geotagged, so this needs no
                                           test-time GPS)

Extension A (no-match segmentation): a second, binary min-cut over the test
sequence. Each frame takes "match" or "no match"; the unary cost of "match"
is its confidence score, of "no match" a constant tau, and a Potts penalty
lam is paid whenever neighbouring frames switch. This rejects whole detours
or unseen stretches instead of thresholding frames one by one. On a chain
the binary min-cut is solved exactly by dynamic programming.
"""
from __future__ import annotations

import numpy as np

from .evaluate import haversine


def reference_spread(ref_frame, ref_pos, metric="gps"):
    """Median distance from each reference's matched position to the
    medoid of all matched positions, per test frame (metres).
    ref_frame: (N, J) from LinkResult; ref_pos: list of per-reference
    position arrays ((n, 2) lat/lon, or (n,) metres for metric='index').
    Frames with fewer than 2 valid matches get spread 0."""
    N, J = ref_frame.shape
    out = np.zeros(J)
    if N < 2:
        return out
    for j in range(J):
        pts = [ref_pos[i][ref_frame[i, j]] for i in range(N) if ref_frame[i, j] >= 0]
        if len(pts) < 2:
            continue
        P = np.asarray(pts, float)
        if metric == "gps":
            D = haversine(P[:, None, 0], P[:, None, 1], P[None, :, 0], P[None, :, 1])
        else:
            D = np.abs(P[:, None] - P[None, :])
        med = np.argmin(D.sum(axis=1))
        out[j] = np.median(D[med])
    return out


def confidence_score(res, ref_pos=None, a=0.0, b=0.0, spread_scale=25.0, metric="gps"):
    """Combined score (lower = more confident). spread_scale (metres) maps the
    reference disagreement to cost units: a spread of spread_scale adds a."""
    jidx = np.arange(res.best_frame.size)
    score = res.best_cost.astype(float).copy()
    if b and res.ref_margin is not None:
        score -= b * res.ref_margin[res.best_ref, jidx]
    if a and ref_pos is not None:
        score += a * np.minimum(reference_spread(res.ref_frame, ref_pos, metric) / spread_scale, 2.0)
    return score


def segment_no_match(score, tau, lam):
    """Binary labelling of the chain: True = match, False = no match.
    Minimises sum_j [match_j * score_j + (1 - match_j) * tau]
              + lam * #switches, exactly (Viterbi on two states)."""
    J = len(score)
    unary = np.stack([np.full(J, float(tau)), np.asarray(score, float)])  # 0 = none, 1 = match
    cost = unary[:, 0].copy()
    back = np.zeros((2, J), dtype=np.int8)
    for j in range(1, J):
        stay = cost
        swap = cost[::-1] + lam
        back[:, j] = np.where(stay <= swap, [0, 1], [1, 0])
        cost = np.minimum(stay, swap) + unary[:, j]
    lab = np.zeros(J, dtype=np.int8)
    lab[-1] = int(np.argmin(cost))
    for j in range(J - 1, 0, -1):
        lab[j - 1] = back[lab[j], j]
    return lab.astype(bool)


def pr_from_segmentation(score, err, tol, positives, lam, n_thresh=100):
    """Precision-recall by sweeping tau in segment_no_match."""
    score = np.asarray(score, float)
    correct = np.asarray(err) <= tol
    ts = np.quantile(score[np.isfinite(score)], np.linspace(0, 1, n_thresh))
    n_pos = max(1, int(positives.sum()))
    P, R = [], []
    for t in ts:
        acc = segment_no_match(score, t, lam)
        tp = int((acc & correct).sum())
        fp = int((acc & ~correct).sum())
        P.append(tp / (tp + fp) if tp + fp else 1.0)
        R.append(tp / n_pos)
    P, R = np.array(P), np.array(R)
    o = np.argsort(R)
    return {"precision": P, "recall": R, "auc": float(np.trapezoid(P[o], R[o])),
            "recall_at_100p": float(R[P >= 0.999].max()) if (P >= 0.999).any() else 0.0}


def anchor_witness_score(anchor_cost, anchor_pos, witness_pos, a=1.0, d0=25.0, metric="gps"):
    """Trust score for the anchor-plus-witness policy (lower = more confident).
    The match comes from one anchor reference; witnesses only vote on where
    the query frame is.
    anchor_cost : (J,) cost of the anchor match (clipped to [0, 1] here)
    anchor_pos  : (J, 2) lat/lon of the anchor's matched frame per query frame
                  ((J,) metres along the route for metric='index')
    witness_pos : list of arrays like anchor_pos, one per witness reference
    score_j = cost_j + a * min(spread_j / d0, 2), spread = median distance of
    the anchor and witness positions to their medoid."""
    pts = np.stack([np.asarray(anchor_pos, float)] + [np.asarray(w, float) for w in witness_pos], axis=1)
    J = pts.shape[0]
    spread = np.zeros(J)
    for j in range(J):
        P = pts[j]
        if metric == "gps":
            D = haversine(P[:, None, 0], P[:, None, 1], P[None, :, 0], P[None, :, 1])
        else:
            D = np.abs(P[:, None] - P[None, :])
        spread[j] = np.median(D[np.argmin(D.sum(axis=1))])
    return np.clip(np.asarray(anchor_cost, float), 0, 1) + a * np.minimum(spread / d0, 2.0)
