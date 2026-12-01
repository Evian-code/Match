"""Deterministic worlds, strict full schedules, compact resumable metrics."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json,hashlib,platform,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd,scipy,networkx as nx,yaml
from scipy import stats
from design import N,TOTAL,METHODS,schedules
from diagnostics import probability_cases
from matrices import DATASETS,load_matrix
from rankers import rho
from keener import keener,midranks
ROOT=Path(__file__).resolve().parents[2]
DIRS={1:'02_MainMatrix',2:'03_Ablation',3:'04_DataRobustness'}
VARIANTS=[('AG_ORIGINAL',2,.01),('AG_FROZEN',2,.01),('ERG_ICE',2,.01),('q1_a0.01',1,.01),('AG',2,.01),('q4_a0.01',4,.01),('q8_a0.01',8,.01),('q2_a0.001',2,.001),('q2_a0.1',2,.1),('AG_PLUS',2,.01)]
METH={1:METHODS,2:[v[0] for v in VARIANTS],3:METHODS}
BUDGETS=np.arange(16,TOTAL+1); TOP_METRICS=['lambda2','lambda3','lambda4','trace_pinv','four_cycles','components']
CACHE=None;PROBS=None;KEYS=None;EXP=None;OUT=None

def keys_for(exp):
    return [(d,'neutral') for d in DATASETS] if exp!=3 else [(d,p) for d in DATASETS if load_matrix(ROOT/'Data',d,'neutral').missing_pairs for p in ('neutral','bt_fill')]

def init(exp,out):
    global CACHE,PROBS,KEYS,EXP,OUT
    EXP=exp;OUT=Path(out);cases,_=probability_cases()
    with np.load(ROOT/'Data/historical_schedule_prefixes.npz',allow_pickle=False) as z:CACHE={k:z[k] for k in z.files}
    KEYS=keys_for(exp);PROBS=np.stack([cases[k] for k in KEYS])

def potential(seed):
    ref=np.random.default_rng(np.random.SeedSequence([seed,2])).permutation(N)+1;i,j=np.triu_indices(N,1);pot=np.zeros((len(KEYS),N,N));
    for k,(ds,policy) in enumerate(KEYS):
        u=np.random.default_rng(np.random.SeedSequence([seed,3,DATASETS.index(ds)+1])).random(len(i));p=PROBS[k,ref[i]-1,ref[j]-1];w=u<p;pot[k,i,j]=w;pot[k,j,i]=~w
    return ref,pot

def task(seed):
    # Scheduling completes BEFORE potential outcomes or reference ranks are generated.
    sched,repairs=schedules(seed,CACHE,VARIANTS if EXP==2 else None)
    ref,pot=potential(seed);methods=METH[EXP]
    values=np.empty((len(methods),len(KEYS),len(BUDGETS)));topo=np.empty((len(methods),len(BUDGETS),len(TOP_METRICS)));repair=np.array([repairs[m] for m in methods],dtype=np.int16)
    final=None;full=np.ones((N,N))-np.eye(N)
    for mi,m in enumerate(methods):
        a=np.zeros((N,N));w=np.zeros_like(pot);edges=sched[m]
        for end,(i,j) in enumerate(edges,1):
            a[i,j]=a[j,i]=1;w[:,i,j]=pot[:,i,j];w[:,j,i]=pot[:,j,i]
            if end<16:continue
            ti=end-16;s=keener(a,w);values[mi,:,ti]=rho(s,ref)
            eig=np.linalg.eigvalsh(np.diag(a.sum(1))-a);connected=eig[1]>1e-10
            # Four-cycles: each cycle has two opposite-vertex pairs.
            cn=(a@a)[np.triu_indices(N,1)];c4=np.sum(cn*(cn-1))/4
            topo[mi,ti]=[*eig[1:4],np.sum(1/eig[1:]) if connected else np.nan,c4,np.count_nonzero(eig<1e-10)]
        assert np.array_equal(a,full) and np.array_equal(w,pot)
        ranks=midranks(s)
        if final is None:final=ranks.copy()
        else:assert np.array_equal(ranks,final),'Final rankings differ'
    path=OUT/'checkpoint'/f'{seed}.npz';tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,values=values,topo=topo,repair=repair)
    os.replace(tmp,path);return seed

def dump(path,obj):path.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def run_exp(exp,run_id,n,workers,seed_start=789):
    out=ROOT/'Result'/DIRS[exp]/run_id;out.mkdir(parents=True,exist_ok=True);(out/'checkpoint').mkdir(exist_ok=True)
    # Analysis code deliberately excluded from execution hash: plots can change without reruns.
    core=[p for p in (ROOT/'Code/01_DataAndCore').glob('*.py') if p.name!='paper.py']
    cfg={'experiment':exp,'seed_start':seed_start,'n_seeds':n,'methods':METH[exp],'dataset_policy':[list(k) for k in keys_for(exp)],'q':2,'alpha':.01,'variants':[list(v) for v in VARIANTS] if exp==2 else None,'budgets':[16,496,1],'strict_rounds':31,'ranking_epsilon':.01,'suffix_policy':'unchanged proposals then certified rollback; same for every optimized method','dependencies':{'numpy':np.__version__,'scipy':scipy.__version__,'networkx':nx.__version__,'pandas':pd.__version__},'hashes':{str(p.relative_to(ROOT)):digest(p) for p in sorted([*core,*(ROOT/'Data').rglob('*.csv'),ROOT/'Data/historical_schedule_prefixes.npz'])}}
    cf=out/'config.yaml';seeds=list(range(seed_start,seed_start+n))
    if cf.exists():
        if yaml.safe_load(cf.read_text())!=cfg:raise ValueError(f'Config/code changed: use a new run-id ({out})')
    else:cf.write_text(yaml.safe_dump(cfg))
    shape=(len(METH[exp]),len(keys_for(exp)),len(BUDGETS));tshape=(len(METH[exp]),len(BUDGETS),len(TOP_METRICS))
    def valid(z,batched=False):
        prefix=(n,) if batched else ()
        assert z['values'].shape==prefix+shape and z['topo'].shape==prefix+tshape and z['repair'].shape==prefix+(len(METH[exp]),2)
        if batched:assert np.array_equal(z['seeds'],seeds) and np.array_equal(z['budgets'],BUDGETS)
    def finish():
        with np.load(out/'raw.npz',allow_pickle=False) as z:
            valid(z,True);v=z['values'];r=z['repair']
            dump(out/'metrics.json',{'seeds':n,'undefined_spearman':int(np.isnan(v).sum()),'finite_spearman':int(np.isfinite(v).sum()),'shape':list(v.shape),'raw_axes':['seed','method','dataset_policy','budget'],'dataset_policy':keys_for(exp),'budgets':[16,496,1],'topology_metrics':TOP_METRICS,'repair_axes':['rolled_back_rounds','failed_round'],'repairs_by_method':{m:int((r[:,i,1]>0).sum()) for i,m in enumerate(METH[exp])},'earliest_changed_round':{m:int(np.min(r[:,i,1][r[:,i,1]>0]-r[:,i,0][r[:,i,1]>0])) if np.any(r[:,i,1]>0) else None for i,m in enumerate(METH[exp])},'final_rank_equality_checked_per_seed':True})
        for p in (out/'checkpoint').glob('*.npz'):p.unlink()
        if not any((out/'checkpoint').iterdir()):(out/'checkpoint').rmdir()
        dump(out/'metadata.json',{'status':'completed','completed_seeds':n,'python':platform.python_version()})
    if (out/'raw.npz').exists():finish();return out
    done=[]
    for s in seeds:
        p=out/'checkpoint'/f'{s}.npz'
        if p.exists():
            try:
                with np.load(p,allow_pickle=False) as z:valid(z)
                done.append(s)
            except Exception:p.rename(p.with_suffix('.invalid'))
    def log(msg):
        print(msg,flush=True)
        with (out/'run.log').open('a') as f:f.write(msg+'\n')
    meta={'status':'running','completed_seeds':len(done),'python':platform.python_version()};dump(out/'metadata.json',meta)
    try:
        with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(exp,out)) as pool:
            for s in pool.map(task,[s for s in seeds if s not in done]):
                done.append(s)
                if len(done)%25==0 or len(done)==n:log(f'Exp {exp}: {len(done)}/{n}');meta['completed_seeds']=len(done);dump(out/'metadata.json',meta)
        # Avoid holding open hundreds of checkpoint file handles.
        arrays={k:[] for k in ('values','topo','repair')}
        for s in seeds:
            with np.load(out/'checkpoint'/f'{s}.npz',allow_pickle=False) as z:
                for k in arrays:arrays[k].append(z[k])
        tmp=out/'raw.tmp'
        with tmp.open('wb') as f:np.savez_compressed(f,seeds=seeds,budgets=BUDGETS,**{k:np.stack(a) for k,a in arrays.items()})
        os.replace(tmp,out/'raw.npz');finish();log(f'Exp {exp}: COMPLETE')
    except BaseException as e:
        meta.update(status='failed',completed_seeds=len(done),error=repr(e));log(traceback.format_exc());dump(out/'metadata.json',meta);raise
    return out

def stat(x):
    x=np.asarray(x);x=x[np.isfinite(x)];n=len(x);mean=x.mean() if n else np.nan;se=x.std(ddof=1)/np.sqrt(n) if n>1 else np.nan;ci=stats.t.ppf(.975,n-1)*se if n>1 else np.nan;p=2*stats.t.sf(abs(mean/se),n-1) if se>0 else (1. if se==0 and mean==0 else 0. if se==0 else np.nan);return mean,se,mean-ci,mean+ci,p,n

def holm(df,group):
    df=df.copy();df['p_holm']=np.nan
    for _,g in df.groupby(group,dropna=False):
        good=g.dropna(subset=['p']).sort_values('p');df.loc[good.index,'p_holm']=np.minimum(1,np.maximum.accumulate(good.p.to_numpy()*np.arange(len(good),0,-1)))
    return df

def static_diagnostics(out):
    import itertools
    cases,_=probability_cases();rows=[]
    for ds in DATASETS:
        m=load_matrix(ROOT/'Data',ds,'neutral');p=m.probability;tri=[(i,j,k) for i,j,k in itertools.combinations(range(N),3) if m.observed[i,j] and m.observed[j,k] and m.observed[k,i]];z=np.array([[p[i,j]-.5,p[j,k]-.5,p[k,i]-.5] for i,j,k in tri]);valid=z[(z!=0).all(1)];cyc=((valid>0).all(1)|(valid<0).all(1)).sum();adj=np.ones((N,N))-np.eye(N);obs=np.triu(m.observed,1);row={'dataset':ds,'historical_games':int(np.triu(m.counts+m.counts.T,1).sum()),'observed_pairs':int(obs.sum()),'coverage':obs.sum()/496,'cyclic_fraction':cyc/len(valid),'strict_triangles':len(valid),'decisiveness_observed':np.mean((p[obs]-.5)**2),'expected_rank_consistency_neutral':rho(keener(adj,p[None]),np.arange(1,N+1))[0],'expected_rank_consistency_bt_fill':np.nan}
        if (ds,'bt_fill') in cases:row['expected_rank_consistency_bt_fill']=rho(keener(adj,cases[ds,'bt_fill'][None]),np.arange(1,N+1))[0]
        rows.append(row)
    return pd.DataFrame(rows)

