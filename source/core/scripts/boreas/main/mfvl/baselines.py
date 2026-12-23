"""Baselines that use the same cost matrices as the max-flow linker."""
from __future__ import annotations

import numpy as np


def single_frame(cost_mats):
    """Best match per test frame by cost alone, across all references.
    Returns (best_ref, best_frame, best_cost), each (J,)."""
    stack = [(cm.min(axis=1), cm.argmin(axis=1)) for cm in cost_mats]
    costs = np.stack([s[0] for s in stack])
    frames = np.stack([s[1] for s in stack])
    best_ref = costs.argmin(axis=0)
    j = np.arange(costs.shape[1])
    return best_ref, frames[best_ref, j], costs[best_ref, j]


def seqslam(cost_mat, seq_len=10, v_min=0.8, v_max=1.25, n_v=10, norm_win=10,
            contrast=True):
    """Simplified SeqSLAM (Milford & Wyeth 2012) on one reference:
    local contrast enhancement of the difference matrix (window 2*norm_win+1
    along the reference axis), then straight-line search over velocities in a
    window of `seq_len` test frames ending at j. Pass raw (unclipped) costs.
    Returns (best_frame, score) with lower score = better.
    Tune seq_len / velocity range / norm_win / contrast on held-out data:
    defaults from the original paper assume low-res images and similar speeds."""
    D = cost_mat.astype(np.float64)
    J, R = D.shape
    if not contrast:
        norm_win = 0
    # contrast enhancement along the reference axis
    pad = np.pad(D, ((0, 0), (norm_win, norm_win)), mode="edge")
    csum = np.cumsum(pad, axis=1)
    csum2 = np.cumsum(pad**2, axis=1)
    w = 2 * norm_win + 1
    s1 = csum[:, w - 1:] - np.concatenate([np.zeros((J, 1)), csum[:, :-w]], axis=1)
    s2 = csum2[:, w - 1:] - np.concatenate([np.zeros((J, 1)), csum2[:, :-w]], axis=1)
    mu = s1 / w
    sd = np.sqrt(np.maximum(s2 / w - mu**2, 1e-12))
    E = (D - mu) / sd if contrast else D
    vels = np.linspace(v_min, v_max, n_v)
    best_frame = np.zeros(J, dtype=np.int64)
    best_score = np.full(J, np.inf)
    offs = np.arange(-(seq_len - 1), 1)          # test frames j-seq_len+1 .. j
    for j in range(J):
        jj = j + offs
        ok = jj >= 0
        jj = jj[ok]
        scores = np.full(R, np.inf)
        for v in vels:
            rr = np.rint(np.arange(R)[:, None] + v * offs[ok][None, :]).astype(np.int64)
            valid = (rr >= 0) & (rr < R)
            vals = np.where(valid, E[jj[None, :], np.clip(rr, 0, R - 1)], np.nan)
            sc = np.nanmean(vals, axis=1)
            scores = np.fmin(scores, sc)
        k = int(np.nanargmin(scores))
        best_frame[j], best_score[j] = k, scores[k]
    return best_frame, best_score


def seqslam_multi(cost_mats, **kw):
    """SeqSLAM on each reference, keep the best-scoring reference per frame."""
    outs = [seqslam(cm, **kw) for cm in cost_mats]
    frames = np.stack([o[0] for o in outs])
    scores = np.stack([o[1] for o in outs])
    best_ref = scores.argmin(axis=0)
    j = np.arange(scores.shape[1])
    return best_ref, frames[best_ref, j], scores[best_ref, j]
