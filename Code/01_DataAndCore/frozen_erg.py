"""E026 ERG-Frozen: per-round, fixed marginal Kirchhoff-index gains.

Adapted from E025 ERG_FROZEN, using the E020 exact single-edge marginal.
Scores are recomputed between rounds, NOT between tentative edges within
one round; matching maximizes the SUM of frozen single-edge reductions,
NOT the true combined Kirchhoff reduction of the entire matching.
"""
from __future__ import annotations
import numpy as np
import networkx as nx
from scheduling import canonical_pair, validate_schedule

def laplacian_pinv(adj):
    lap=np.diag(adj.sum(axis=1))-adj
    eig,v=np.linalg.eigh(lap)
    if eig[1]<=1e-10:raise ValueError('ERG-Frozen requires connected graph after warm-up')
    return (v[:,1:]/eig[None,1:]) @ v[:,1:].T

def kirchhoff_marginals(pinv):
    n=len(pinv)
    d=np.diag(pinv)
    r=d[:,None]+d[None,:]-2*pinv
    p2=pinv@pinv
    q=np.diag(p2)
    numerator=q[:,None]+q[None,:]-2*p2
    gain=n*np.maximum(numerator,0)/(1+np.maximum(r,0))
    np.fill_diagonal(gain,0)
    return gain

def res_schedule(n,seed):
    """Document-faithful RES: uniform no-replacement sampling, NO round matching."""
    rng=np.random.default_rng(np.random.SeedSequence([seed,4]))
    pairs=[(i,j) for i in range(n) for j in range(i+1,n)]
    permutation=rng.permutation(len(pairs))
    rounds=tuple((pairs[int(ix)],) for ix in permutation)
    validate_schedule(rounds,n,require_complete=True)
    return rounds
