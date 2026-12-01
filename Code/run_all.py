#!/usr/bin/env python3
"""Run experiments, or recompute paper assets for an arbitrary interval."""
import os,sys,argparse
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
sys.path.insert(0,str(Path(__file__).resolve().parent/'01_DataAndCore'))
from pipeline import run_exp,DIRS
from paper import build

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--main-seeds',type=int,default=1000);p.add_argument('--extra-seeds',type=int,default=200);p.add_argument('--seed-start',type=int,default=789);p.add_argument('--experiment',choices=['all','1','2','3','paper'],default='all');p.add_argument('--start',type=int,default=16);p.add_argument('--end',type=int,default=496);p.add_argument('--grid',choices=['round','game'],default='round');a=p.parse_args()
    if a.workers<1 or a.main_seeds<1 or a.extra_seeds<1:p.error('positive seeds and workers required')
    if '/' in a.run_id or '\\' in a.run_id or a.run_id in ('.','..'):p.error('run-id must be a directory name')
    if not 16<=a.start<a.end<=496:p.error('Require 16 <= start < end <= 496')
    if a.experiment!='paper':
        for e in (DIRS if a.experiment=='all' else [int(a.experiment)]):run_exp(e,a.run_id,a.main_seeds if e==1 else a.extra_seeds,a.workers,a.seed_start)
    if a.experiment=='all':
        build(a.run_id,16,496)
        if (a.start,a.end)!=(16,496) or a.grid!='round':build(a.run_id,a.start,a.end,a.grid)
    if a.experiment=='paper':build(a.run_id,a.start,a.end,a.grid)
if __name__=='__main__':main()
