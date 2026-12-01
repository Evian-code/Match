import sys,argparse,json,hashlib,platform
from pathlib import Path
import numpy as np,pandas as pd, scipy,yaml
from scipy.optimize import minimize
from scipy.special import expit
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'Code/01_DataAndCore'))
from matrices import DATASETS,load_matrix
from keener import keener,spearman_from_scores

def probability_cases():
    cases={}; models={}
    for ds in DATASETS:
        m=load_matrix(ROOT/'Data',ds,'neutral');cases[ds,'neutral']=m.probability.copy()
        if not m.missing_pairs:continue
        i,j=np.triu_indices(32,1);a=m.counts[i,j];t=a+m.counts[j,i]
        def fg(x):
            z=x[i]-x[j];e=t*expit(z)-a
            return np.sum(t*np.logaddexp(0,z)-a*z)+.005*(x@x), .01*x+np.bincount(i,weights=e,minlength=32)-np.bincount(j,weights=e,minlength=32)
        opt=minimize(fg,np.zeros(32),jac=True,method='L-BFGS-B',options={'ftol':1e-14,'gtol':1e-7,'maxiter':3000})
        if not opt.success:raise RuntimeError(opt.message)
        p=expit(opt.x[:,None]-opt.x[None,:]);fill=m.probability.copy();fill[~m.observed]=p[~m.observed];np.fill_diagonal(fill,.5)
        cases[ds,'bt_fill']=fill;models[ds]=(opt.x,p,float(np.max(abs(opt.jac))),m)
    return cases,models

