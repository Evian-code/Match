"""E019 Keener-style binary ranking, unchanged from E017/E018 (epsilon=0.01).

This is NOT the unmodified Keener (1993) scoring system.  All missing pairs
have zero BEFORE the explicit positive irreducibility smoothing; smoothing
is common to every method. No hidden rank, historical rank or latent strength
is used by the estimator.
"""
from __future__ import annotations
import numpy as np

KEENER_EPS = 0.01
TIE_TOL = 1e-10


def keener(adj: np.ndarray, wins: np.ndarray, eps: float = KEENER_EPS) -> np.ndarray:
    """Return batched right Perron ratings: (datasets, 32 players).

    A_ij = 1{played(i,j)}*(wins_ij + 1)/(3*max(degree_i,1)) + eps/n
    On observed pairs, wins_ij=1 for player i beating player j, 0 otherwise.
    """
    adj = np.asarray(adj, dtype=float)
    wins = np.asarray(wins, dtype=float)
    n = adj.shape[0]
    if adj.shape != (n,n) or wins.ndim != 3 or wins.shape[1:] != (n,n):
        raise ValueError('Invalid adjacency/win matrix dimensions')
    deg = adj.sum(axis=1)
    # RES may have isolated players at early budgets. Their observed-edge
    # contribution must be zero, not undefined (0/0). Regularization eps/n
    # keeps the nonnegative matrix strictly positive for *every* schedule.
    denominator = np.maximum(deg, 1.0)
    a = adj[None,:,:] * (wins + 1.0) / (3.0 * denominator[None,:,None]) + eps / n
    vals, vecs = np.linalg.eig(a)
    idx = np.argmax(vals.real, axis=1)
    selected = np.take_along_axis(vecs, idx[:,None,None], axis=2)[:,:,0]
    if np.max(np.abs(selected.imag)) > 1e-7:
        raise AssertionError('Unexpected complex Perron eigenvector')
    selected = selected.real
    for d in range(len(selected)):
        if selected[d].sum() < 0:
            selected[d] *= -1
    if np.any(selected < -1e-9) or np.any(~np.isfinite(selected)):
        raise AssertionError('Invalid Perron rating')
    return selected / selected.sum(axis=1, keepdims=True)


def midranks(scores: np.ndarray, tol: float = TIE_TOL) -> np.ndarray:
    scores = np.asarray(scores, float)
    out = np.empty_like(scores)
    for k,s in enumerate(scores):
        order = np.argsort(-s, kind='stable')
        left = 0
        while left < len(s):
            right = left + 1
            while right < len(s) and abs(s[order[right]]-s[order[left]])<=tol:
                right += 1
            out[k,order[left:right]] = (left + right + 1)/2
            left = right
    return out


def spearman_from_scores(scores: np.ndarray, reference_ranks: np.ndarray) -> np.ndarray:
    p = midranks(scores)
    t = np.asarray(reference_ranks, dtype=float)
    x = t - t.mean(axis=1,keepdims=True)
    y = p - p.mean(axis=1,keepdims=True)
    den = np.sqrt((x*x).sum(axis=1)*(y*y).sum(axis=1))
    result = np.divide((x*y).sum(axis=1), den, out=np.full(len(t), np.nan), where=den>1e-12)
    if not np.isfinite(result).all():
        raise ValueError('Undefined Spearman at a checkpoint; do not silently substitute zero')
    return result
