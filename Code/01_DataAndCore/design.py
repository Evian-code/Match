"""Outcome-blind schedules with a certified complete-round suffix if needed.
The original score functions, warmup, and Ice rule are unchanged.
"""
import numpy as np
import networkx as nx
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from scheduling import rr_schedule, canonical_pair, validate_schedule, _spectral_scores
from frozen_erg import laplacian_pinv, kirchhoff_marginals, res_schedule
from soft_matching import soft_weights, improve, adj_of
from ice import is_cycle, ice_round

N=32; TOTAL=496; ALL_PAIRS=TOTAL
METHODS=['RR','RES','ERG','AG']


def flat(rounds):
    return np.array([e for rd in rounds for e in rd],dtype=np.int16).reshape(-1,2)


def decode(x):
    return tuple(tuple((int(i),int(j)) for _,i,j in x[x[:,0]==r]) for r in np.unique(x[:,0]))


def scores(a, method, q, alpha):
    if method in ('ERG','ERG_ICE'):return kirchhoff_marginals(laplacian_pinv(a))
    if method=='AG_ORIGINAL':return _spectral_scores(a)
    return soft_weights(a,alpha,q)


def propose(a,method,q,alpha):
    s=scores(a,method,q,alpha)
    g=nx.Graph();g.add_nodes_from(range(N));g.add_weighted_edges_from((i,j,float(s[i,j])) for i in range(N) for j in range(i+1,N) if not a[i,j])
    rd=tuple(sorted(canonical_pair(i,j) for i,j in nx.max_weight_matching(g,maxcardinality=True)))
    if len(rd)!=N//2:return None
    if method in ('AG','ERG_ICE') and is_cycle(a):rd=ice_round(a,alpha,q,erg=method=='ERG_ICE')
    if method=='AG_PLUS':rd=improve(a,rd,alpha,q)[0]
    return rd


def add(a,rd):
    for i,j in rd:a[i,j]=a[j,i]=1


def check_factor(a, rounds):
    """Independent certificate: all residual edges once, exactly one per vertex/round."""
    rem={(i,j) for i in range(N) for j in range(i+1,N) if not a[i,j]}
    if len(rounds)*N//2!=len(rem):return False
    try:validate_schedule(tuple(rounds),N)
    except ValueError:return False
    return all(len(r)==N//2 for r in rounds) and set(map(tuple,flat(rounds)))==rem


def factor(a):
    """Find a witness 1-factorization, or return None (not a proof of infeasibility).
    First try a deterministic unweighted greedy decomposition. On failure solve
    binary edge-colouring feasibility. The node cap is a solver resource limit,
    not a scheduling parameter; failure triggers rollback, never relaxation.
    """
    rem=nx.Graph();rem.add_nodes_from(range(N));rem.add_edges_from((i,j) for i in range(N) for j in range(i+1,N) if not a[i,j]);d=N-1-int(a.sum(1)[0])
    if d==0:return ()
    h=rem.copy();out=[]
    for _ in range(d):
        m=tuple(sorted(canonical_pair(i,j) for i,j in nx.max_weight_matching(h,maxcardinality=True)))
        if len(m)!=N//2:break
        out.append(m);h.remove_edges_from(m)
    if len(out)==d:
        assert check_factor(a,out);return tuple(out)
    edges=sorted(rem.edges());m=len(edges);rows=[];cols=[]
    for k,(i,j) in enumerate(edges):
        for r in range(d):
            c=k*d+r;rows.extend((k,m+r*N+i,m+r*N+j));cols.extend((c,c,c))
    C=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(m+d*N,m*d)).tocsc()
    lo=np.zeros(m*d);hi=np.ones(m*d)
    # Round labels are interchangeable: fix the order of edges incident to node 0.
    for r,k in enumerate(k for k,e in enumerate(edges) if e[0]==0):
        hi[k*d:(k+1)*d]=0;lo[k*d+r]=hi[k*d+r]=1
    sol=milp(np.zeros(m*d),integrality=np.ones(m*d),bounds=Bounds(lo,hi),constraints=LinearConstraint(C,1,1),options={'node_limit':1000})
    if sol.x is None:return None
    witness=tuple(tuple(edges[k] for k in range(m) if sol.x[k*d+r]>.5) for r in range(d))
    return witness if check_factor(a,witness) else None


def complete(warm,method,q=2,alpha=.01,rr=None):
    """Run unchanged greedy rounds; only repair suffix if full plan fails.
    Start with at least the two RR rounds. A known RR factorization is the
    final guaranteed fallback. No outcomes enter this routine.
    Returns full schedule and number of rolled-back originally planned rounds.
    """
    if rr is None:raise ValueError('RR completion witness required')
    out=list(warm);a=adj_of(out)
    while len(out)<N-1:
        rd=propose(a,method,q,alpha)
        if rd is None:break
        out.append(rd);add(a,rd)
    if len(out)==N-1:return tuple(out),0,0
    failed_at=len(out)+1;planned=len(out)
    # A failed perfect matching cannot have a factorization. Roll back, retaining
    # the longest prefix for which our certificate finder succeeds.
    while len(out)>2:
        out.pop();a=adj_of(out)
        witness=factor(a)
        if witness is not None:break
    else:
        a=adj_of(out);witness=rr[2:]
        if tuple(out)!=tuple(rr[:2]):raise AssertionError('warmup differs from RR witness')
    assert check_factor(a,witness)
    rollback=planned-len(out)
    # Reorder the certified remainder by the same frozen scores, without altering
    # the witness edges. This preserves the full factorization, even for an
    # uncolourable proposal. No optimization claims over all feasible suffixes.
    witness=list(witness)
    while witness:
        s=scores(a,method,q,alpha)
        k=max(range(len(witness)),key=lambda k:(sum(s[i,j] for i,j in witness[k]),-k))
        rd=witness.pop(k);out.append(rd);add(a,rd)
    return tuple(out),rollback,failed_at


def schedules(seed,cache,variants=None):
    rr=rr_schedule(N,int(np.random.SeedSequence([seed,1]).generate_state(1)[0]));warm=rr[:2]
    specs=variants if variants is not None else [(m,2,.01) for m in METHODS]
    result={};repairs={}
    for m,q,alpha in specs:
        rollback=failed_at=0
        if m=='RR':r=rr
        elif m=='RES':r=res_schedule(N,seed)
        else:
            base='AG' if m.startswith('q') else m
            cached_base={'AG_FROZEN':'AG','ERG_ICE':'ERG'}.get(base,base)
            key=f'A_{cached_base}_{seed}'
            use=key in cache and not m.startswith('q') and base not in ('AG','ERG_ICE')
            # Preserve only the previously evaluated ten strict rounds, not the
            # archived late partial batches. Every suffix is planned anew.
            prefix=decode(cache[key])[:10] if use else warm
            assert tuple(prefix[:2])==warm and all(len(rd)==16 for rd in prefix)
            r,rollback,failed_at=complete(prefix,base,q,alpha,rr)
        validate_schedule(r,N,require_complete=True)
        if m!='RES':assert len(r)==31 and all(len(rd)==16 for rd in r)
        result[m]=flat(r);repairs[m]=(rollback,failed_at)
        assert len(result[m])==TOTAL and len(set(map(tuple,result[m])))==TOTAL
        if m in ('RR','RES') and f'A_{m}_{seed}' in cache:
            assert np.array_equal(result[m][:160],flat(decode(cache[f'A_{m}_{seed}']))[:160])
    return result,repairs
