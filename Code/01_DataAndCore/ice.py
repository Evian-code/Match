"""Outcome-blind Ice round, reproducing E031's fixed round-start damping.
No result, reference rank, dataset, or player attributes enter this module.
"""
import numpy as np
import networkx as nx


def is_cycle(a):
    return bool(np.all(a.sum(1) == 2) and nx.is_connected(nx.from_numpy_array(a)))


def perfect_matching(a, scores, remaining=None):
    u = list(range(len(a)) if remaining is None else remaining)
    g = nx.Graph()
    g.add_nodes_from(u)
    g.add_weighted_edges_from((i, j, float(scores[i, j]))
                              for k, i in enumerate(u) for j in u[k+1:] if not a[i, j])
    m = tuple(sorted((min(i, j), max(i, j)) for i, j in nx.max_weight_matching(g, maxcardinality=True)))
    if 2 * len(m) != len(u):
        raise RuntimeError('No legal perfect matching; cannot relax round constraints')
    return m


def comb_scores(a, delta, q=2, erg=False):
    lam, u = np.linalg.eigh(np.diag(a.sum(1)) - a)
    if lam[1] <= 1e-10:
        raise ValueError('Ice requires connected comparison graph')
    x = u[:, 1:]; z = lam[1:] + delta
    def distance(k):
        d = np.diag(k)
        return np.maximum(d[:, None] + d[None, :] - 2*k, 0)
    num = distance((x*z**(-q)) @ x.T)
    return num/(1+distance((x/z) @ x.T)) if erg else num


def ice_round(a, alpha=.01, q=2, erg=False):
    """Lock one edge from a feasible MWPM, then recalculate, without outcomes.

    Damping is fixed at the start of the round, as in the E031 implementation.
    ERG-Ice uses its exact unregularized single-edge decrement (up to constant N).
    """
    a = a.copy(); remaining = list(range(len(a))); out = []
    delta = 0.0 if erg else alpha * a.sum(1).mean()
    while remaining:
        s = comb_scores(a, delta, q, erg)
        m = perfect_matching(a, s, remaining)
        i, j = max(m, key=lambda e: (s[e], -e[0], -e[1]))
        out.append((i, j)); a[i,j] = a[j,i] = 1
        remaining.remove(i); remaining.remove(j)
    return tuple(out)
