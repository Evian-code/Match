import numpy as np
from keener import midranks

def rho(scores,ref):
    p=midranks(scores);x=ref-ref.mean();y=p-p.mean(1,keepdims=True);den=np.sqrt((x*x).sum()*(y*y).sum(1));return np.divide(y@x,den,out=np.full(len(p),np.nan),where=den>1e-12)
