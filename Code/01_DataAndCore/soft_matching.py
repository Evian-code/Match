"""Fixed soft spectral kernel and exact first-improvement 2-opt matching."""
import numpy as np, networkx as nx
from scheduling import canonical_pair,validate_schedule
N=32
def adj_of(rounds):
    a=np.zeros((N,N));
    for rd in rounds:
        for i,j in rd:a[i,j]=a[j,i]=1
    return a

def soft_weights(a,alpha,q):
    d=a.sum(1);L=np.eye(N)-a/np.sqrt(d[:,None]*d[None,:]);lam,u=np.linalg.eigh(L);assert lam[1]>1e-10
    P=(u[:,1:]*(lam[1:]+alpha)**(-q))@u[:,1:].T;di=np.diag(P)
    return np.maximum(di[:,None]+di[None,:]-2*P,0)

def target(L,d,alpha,q):
    eig=np.linalg.eigvalsh(L/d);return np.sum((eig[...,1:]+alpha)**(-(q-1)),axis=-1)

def lap_after(a,match):
    v=a.copy()
    for i,j in match:v[i,j]=v[j,i]=1
    return np.diag(v.sum(1))-v

def improve(a,match,alpha,q):
    # All candidate perfect matchings have the same degree d, so normalization is exact.
    d=a.sum(1)+1;assert np.all(d==d[0]);d=d[0]
    match=tuple(sorted(match));L=lap_after(a,match);before=float(target(L,d,alpha,q));current=before;accepted=0;evaluated=0
    while True:
        moves=[];matrices=[];found=False
        for k in range(len(match)):
            i,j=match[k]
            for l in range(k+1,len(match)):
                u,v=match[l]
                for p,r in ((canonical_pair(i,u),canonical_pair(j,v)),(canonical_pair(i,v),canonical_pair(j,u))):
                    if a[p] or a[r]:continue
                    X=L.copy()
                    for x,y in (match[k],match[l]):X[x,y]+=1;X[y,x]+=1
                    for x,y in (p,r):X[x,y]-=1;X[y,x]-=1
                    moves.append((k,l,p,r));matrices.append(X)
                    # Batched numerical evaluation, then lexicographic first improving move.
                    if len(moves)>=32:
                        vals=target(np.stack(matrices),d,alpha,q);evaluated+=len(vals);indices=np.flatnonzero(vals<current-1e-12)
                        if len(indices):
                            z=indices[0];k0,l0,p0,r0=moves[z];L=matrices[z];current=float(vals[z]);match=tuple(sorted([e for t,e in enumerate(match) if t not in (k0,l0)]+[p0,r0]));accepted+=1;found=True;break
                        moves=[];matrices=[]
                if found:break
            if found:break
        if found:continue
        if moves:
            vals=target(np.stack(matrices),d,alpha,q);evaluated+=len(vals);indices=np.flatnonzero(vals<current-1e-12)
            if len(indices):
                z=indices[0];k0,l0,p0,r0=moves[z];L=matrices[z];current=float(vals[z]);match=tuple(sorted([e for t,e in enumerate(match) if t not in (k0,l0)]+[p0,r0]));accepted+=1;continue
        break
    assert np.allclose(L,lap_after(a,match)) and current<=before+1e-12
    return match,before,current,accepted,evaluated

