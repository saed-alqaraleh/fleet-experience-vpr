"""Max-flow linking of a test sequence to one or more reference sequences.

Reimplementation of A. H. Abdul Hafez, N. Agarwal, C. V. Jawahar,
"Connecting Visual Experiences using Max-flow Network with Application to
Visual Localization" (arXiv:1808.00208).

Graph (paper Sec. III):
  vertex (i, j, k): test frame j matched to frame centre_i(j) + (k - k_max)
                    of reference sequence i,  k in [0, 2*k_max]
  shift edge      (i,j,k) -> (i,j,k+1), capacity (cost(u)+cost(v))/2   (Eq. 4)
  occlusion edge  (i,j,k) <-> (i,j+1,k), capacity eta * c_sh            (Eq. 5)
  occlusion edge  (i,j,k) <-> (i+1,j,k), capacity eta_ref * c_sh        (Eq. 2)
  source -> (i,j,0), (i,j,2k_max) -> sink, infinite                     (Eq. 3)
  cost(u) = 1 - cos(desc_test[j], desc_ref_i[r])                         (Eq. 1)

Choices for points the paper leaves open (see README):
  * reverse shift edges are infinite (Ishikawa construction) so every
    (i, j) column is cut exactly once; `reverse="sym"` gives the
    symmetric Roy-Cox variant instead.
  * reference frames outside the sequence get cost 1 (the maximum).
  * the occlusion capacity uses the mean of the two shift capacities it
    sits between (one per endpoint column).
  * any max-flow solver yields the same minimum cut; scipy's Dinic is used.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import breadth_first_order, maximum_flow


def cosine_cost(test_desc: np.ndarray, ref_desc: np.ndarray) -> np.ndarray:
    """Full cost matrix 1 - cos, shape (len(test), len(ref)), values in [0, 2]."""
    a = test_desc / (np.linalg.norm(test_desc, axis=1, keepdims=True) + 1e-12)
    b = ref_desc / (np.linalg.norm(ref_desc, axis=1, keepdims=True) + 1e-12)
    return 1.0 - a @ b.T


@dataclass
class LinkResult:
    """Output of `link`. Arrays are indexed by test frame j."""
    ref_frame: np.ndarray        # (N, J) matched frame in each reference (-1 = out of range)
    ref_cost: np.ndarray         # (N, J) cost of that match
    best_ref: np.ndarray         # (J,)  reference with the lowest-cost match
    best_frame: np.ndarray       # (J,)  frame in best_ref
    best_cost: np.ndarray        # (J,)  cost of the global match (threshold this, Eq. 8)
    flow_value: float = 0.0
    info: dict = field(default_factory=dict)
    ref_margin: np.ndarray | None = None   # (N, J) cut margin: best rival cost minus match cost


def _column_costs(cost_mats, centres, k_max):
    """Cost of every vertex: array (N, J, K) plus the reference frame index of each."""
    n_ref = len(cost_mats)
    n_test = cost_mats[0].shape[0]
    shifts = np.arange(-k_max, k_max + 1)
    vcost = np.ones((n_ref, n_test, shifts.size))
    vframe = np.full((n_ref, n_test, shifts.size), -1, dtype=np.int64)
    for i, cm in enumerate(cost_mats):
        r = centres[i][:, None] + shifts[None, :]
        valid = (r >= 0) & (r < cm.shape[1])
        rows = np.broadcast_to(np.arange(n_test)[:, None], r.shape)
        vcost[i][valid] = np.clip(cm[rows[valid], r[valid]], 0.0, 1.0)
        vframe[i][valid] = r[valid]
    return vcost, vframe


def link(cost_mats, k_max: int, centres=None, eta: float = 0.01,
         eta_ref: float | None = None, reverse: str = "inf",
         scale: float = 1e4, margin_excl: int = 3) -> LinkResult:
    """Align a test sequence to N reference sequences with one min-cut.

    cost_mats : list of N arrays, each (J, len(ref_i)) of costs in [0, 1]
                (use `cosine_cost`; values above 1 are clipped).
    k_max     : half-width of the shift range.
    centres   : list of N int arrays (J,), the reference frame each test frame
                is centred on. Default: frame j (sequences start together,
                as in the paper). For long runs use `coarse_centres`.
    eta       : occlusion weight along the test sequence (paper: 0.01).
    eta_ref   : occlusion weight between references (default = eta). The
                paper links references in a fixed order without aligning them,
                so this edge only helps when references are roughly in step.
    reverse   : "inf" (one cut per column) or "sym" (symmetric shift edges).
    """
    n_ref = len(cost_mats)
    n_test = cost_mats[0].shape[0]
    if centres is None:
        centres = [np.arange(n_test) for _ in range(n_ref)]
    centres = [np.asarray(c, dtype=np.int64) for c in centres]
    eta_ref = eta if eta_ref is None else eta_ref
    K = 2 * k_max + 1

    vcost, vframe = _column_costs(cost_mats, centres, k_max)
    vid = np.arange(n_ref * n_test * K).reshape(n_ref, n_test, K)
    S, T = vid.size, vid.size + 1
    n_nodes = vid.size + 2

    # shift capacities, one per (i, j, k) for k < K-1
    csh = 0.5 * (vcost[:, :, :-1] + vcost[:, :, 1:])
    csh_int = np.maximum(1, np.rint(csh * scale)).astype(np.int64)
    # "infinite" must exceed any finite cut: bound it by the sum of all finite capacities
    big = int(csh_int.sum() * (2 + 4 * max(eta, eta_ref)) + 10)
    if big >= 2**31:
        raise ValueError("graph too large for int32 capacities; lower `scale` or use windows")

    rows, cols, caps = [], [], []

    def add(u, v, c):
        rows.append(np.ravel(u)); cols.append(np.ravel(v))
        caps.append(np.broadcast_to(np.asarray(c, dtype=np.int64), np.shape(u)).ravel())

    # source / sink
    add(np.full(n_ref * n_test, S), vid[:, :, 0], big)
    add(vid[:, :, -1], np.full(n_ref * n_test, T), big)
    # shift edges
    add(vid[:, :, :-1], vid[:, :, 1:], csh_int)
    if reverse == "inf":
        add(vid[:, :, 1:], vid[:, :, :-1], big)
    elif reverse == "sym":
        add(vid[:, :, 1:], vid[:, :, :-1], csh_int)
    else:
        raise ValueError("reverse must be 'inf' or 'sym'")

    # vertex-level shift capacity for occlusion edges: mean of the shift
    # capacities entering and leaving the vertex
    vsh = np.empty_like(vcost)
    vsh[:, :, 0] = csh[:, :, 0]
    vsh[:, :, -1] = csh[:, :, -1]
    vsh[:, :, 1:-1] = 0.5 * (csh[:, :, :-1] + csh[:, :, 1:])

    if n_test > 1 and eta > 0:
        c = np.maximum(1, np.rint(eta * 0.5 * (vsh[:, :-1] + vsh[:, 1:]) * scale)).astype(np.int64)
        add(vid[:, :-1], vid[:, 1:], c)
        add(vid[:, 1:], vid[:, :-1], c)
    if n_ref > 1 and eta_ref > 0:
        c = np.maximum(1, np.rint(eta_ref * 0.5 * (vsh[:-1] + vsh[1:]) * scale)).astype(np.int64)
        add(vid[:-1], vid[1:], c)
        add(vid[1:], vid[:-1], c)

    r = np.concatenate(rows); c_ = np.concatenate(cols); w = np.concatenate(caps)
    cap = sp.coo_array((w, (r, c_)), shape=(n_nodes, n_nodes)).tocsr()
    cap.sum_duplicates()
    if cap.data.max() >= 2**31:
        raise ValueError("capacity overflow; lower `scale`")
    cap = sp.csr_array((cap.data.astype(np.int32), cap.indices, cap.indptr), shape=cap.shape)

    res = maximum_flow(cap, S, T, method="dinic")
    flow = res.flow
    # residual graph: r(u,v) = c(u,v) - f(u,v)  (scipy's flow is antisymmetric)
    resid = (cap.astype(np.int64) - flow.astype(np.int64)).tocsr()
    resid.data[resid.data < 0] = 0
    resid.eliminate_zeros()
    reach = breadth_first_order(resid, S, directed=True, return_predecessors=False)
    src_side = np.zeros(n_nodes, dtype=bool)
    src_side[reach] = True

    side = src_side[vid]                          # (N, J, K), True = source side
    # cut position: last source-side vertex of the leading run in each column
    first_sink = np.argmin(side, axis=2)          # k of the first sink-side vertex
    k_cut = np.clip(first_sink - 1, 0, K - 2)     # shift edge (k_cut, k_cut+1) is cut
    ii, jj = np.meshgrid(np.arange(n_ref), np.arange(n_test), indexing="ij")
    c_lo = vcost[ii, jj, k_cut]
    c_hi = vcost[ii, jj, k_cut + 1]
    k_match = np.where(c_lo <= c_hi, k_cut, k_cut + 1)   # paper: lowest-cost endpoint
    ref_cost = vcost[ii, jj, k_match]
    # margin: cheapest vertex in the same column at least `margin_excl` shifts away
    far = np.abs(np.arange(K)[None, None, :] - k_match[:, :, None]) > margin_excl
    rival = np.where(far, vcost, np.inf).min(axis=2)
    ref_margin = np.where(np.isfinite(rival), rival - ref_cost, 0.0)
    ref_frame = vframe[ii, jj, k_match]

    best_ref = np.argmin(ref_cost, axis=0)
    jidx = np.arange(n_test)
    return LinkResult(ref_frame=ref_frame, ref_cost=ref_cost, best_ref=best_ref,
                      best_frame=ref_frame[best_ref, jidx],
                      best_cost=ref_cost[best_ref, jidx],
                      flow_value=res.flow_value / scale, ref_margin=ref_margin,
                      info={"n_nodes": n_nodes, "n_edges": int(cap.nnz), "k_max": k_max})


def coarse_centres(cost_mat: np.ndarray, window: int = 51) -> np.ndarray:
    """Per-test-frame centre for one reference: rolling median of the offset
    between each test frame and its best single-frame match. Use it when the
    sequences do not start together or drift apart (long drives)."""
    n = cost_mat.shape[0]
    off = np.argmin(cost_mat, axis=1) - np.arange(n)
    half = window // 2
    pad = np.pad(off, half, mode="edge")
    med = np.array([np.median(pad[j:j + window]) for j in range(n)])
    return np.clip(np.rint(med).astype(np.int64) + np.arange(n), 0, cost_mat.shape[1] - 1)


def link_windowed(cost_mats, k_max: int, window: int = 300, overlap: int = 50,
                  centres=None, **kw) -> LinkResult:
    """Run `link` over overlapping windows of the test sequence and stitch the
    results (each frame takes the window where it is furthest from an edge).
    Keeps graph size at N * window * (2k_max+1) vertices."""
    n_ref = len(cost_mats)
    n_test = cost_mats[0].shape[0]
    if centres is None:
        centres = [coarse_centres(cm) for cm in cost_mats]
    out_frame = np.full((n_ref, n_test), -1, dtype=np.int64)
    out_cost = np.ones((n_ref, n_test))
    out_margin = np.zeros((n_ref, n_test))
    best_dist = np.full(n_test, -1)
    step = max(1, window - overlap)
    starts = list(range(0, max(1, n_test - overlap), step))
    for s in starts:
        e = min(n_test, s + window)
        res = link([cm[s:e] for cm in cost_mats], k_max,
                   centres=[c[s:e] for c in centres], **kw)
        j = np.arange(s, e)
        # distance to the nearest *interior* window edge (sequence ends don't count)
        left = (j - s) if s > 0 else np.full(j.size, n_test)
        right = (e - 1 - j) if e < n_test else np.full(j.size, n_test)
        d = np.minimum(left, right)
        upd = d > best_dist[j]
        out_frame[:, j[upd]] = res.ref_frame[:, upd]
        out_cost[:, j[upd]] = res.ref_cost[:, upd]
        out_margin[:, j[upd]] = res.ref_margin[:, upd]
        best_dist[j[upd]] = d[upd]
        if e == n_test:
            break
    best_ref = np.argmin(out_cost, axis=0)
    jidx = np.arange(n_test)
    return LinkResult(out_frame, out_cost, best_ref, out_frame[best_ref, jidx],
                      out_cost[best_ref, jidx], info={"windows": len(starts)},
                      ref_margin=out_margin)


def coarse_to_fine_centres(cost_mat: np.ndarray, factor: int = 5, k_coarse: int = 60,
                           eta: float = 0.1, smooth: int = 11) -> np.ndarray:
    """Per-test-frame centre from a coarse max-flow pass instead of
    single-frame best matches. Both sequences are subsampled by `factor`;
    the coarse pass is centred on the proportional diagonal (both drives
    cover the same route start to end) with a wide band of ±k_coarse coarse
    frames (±factor*k_coarse full-rate frames). Its matches are mapped back
    to full rate, interpolated, and median-smoothed."""
    J, R = cost_mat.shape
    sub = cost_mat[::factor, ::factor]
    Jc, Rc = sub.shape
    diag = np.clip(np.rint(np.arange(Jc) * (Rc - 1) / max(1, Jc - 1)).astype(np.int64), 0, Rc - 1)
    res = link_windowed([sub], k_coarse, centres=[diag], eta=eta,
                        window=min(Jc, 300), overlap=min(Jc - 1, 50))
    fr = res.best_frame.astype(float)
    ok = fr >= 0
    fr = np.interp(np.arange(Jc), np.flatnonzero(ok), fr[ok]) if ok.any() else diag.astype(float)
    full = np.interp(np.arange(J), np.arange(Jc) * factor, fr * factor)
    half = smooth // 2
    pad = np.pad(full, half, mode="edge")
    med = np.array([np.median(pad[j:j + smooth]) for j in range(J)])
    return np.clip(np.rint(med).astype(np.int64), 0, R - 1)
