"""Export the current manuscript's assets from stored per-seed metrics."""
import json
import numpy as np,pandas as pd,yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib import font_manager
from pipeline import ROOT,DIRS,METHODS,METH,TOP_METRICS,stat,holm,static_diagnostics,keys_for
from matrices import DATASETS

COL={'RR':'#8d8d8d','RES':'#497eb5','ERG':'#d18538','AG':'#237f64'}
LABEL={'AG_ORIGINAL':'Hard spectral AG','AG_FROZEN':'Frozen AG','ERG_ICE':'ERG + Ice','AG_PLUS':'AG + 2-Opt','AG':'AG','q1_a0.01':'q=1, α=0.01','q4_a0.01':'q=4, α=0.01','q8_a0.01':'q=8, α=0.01','q2_a0.001':'q=2, α=0.001','q2_a0.1':'q=2, α=0.1'}
SC=['mean','se','ci_low','ci_high','p','n']


def interval(v,budgets,start,end,grid="round"):
    if not (16<=start<end<=496):raise ValueError('Require integer 16 <= start < end <= 496')
    mask=(budgets>=start)&(budgets<=end);b=budgets[mask]
    if not np.array_equal(b,np.arange(start,end+1)):raise ValueError('Missing budget checkpoints')
    if grid=="round":mask &= ((budgets%16==0)|(budgets==start)|(budgets==end))
    elif grid!="game":raise ValueError("Unknown analysis grid")
    return np.trapezoid(v[...,mask],x=budgets[mask],axis=-1)/(end-start)


def load_run(run_id,exp):
    p=ROOT/'Result'/DIRS[exp]/run_id
    if json.loads((p/'metadata.json').read_text())['status']!='completed':raise RuntimeError(f'Incomplete: {p}')
    cfg=yaml.safe_load((p/'config.yaml').read_text())
    with np.load(p/'raw.npz',allow_pickle=False) as z:data={k:z[k] for k in z.files}
    if cfg['methods']!=METH[exp] or cfg['dataset_policy']!=[list(k) for k in keys_for(exp)]:raise ValueError('Unexpected method or dataset order')
    assert np.array_equal(data['budgets'],np.arange(16,497))
    return data


def summary(v,keys,methods,seeds,start,end):
    # Complete-case paired macro statistics: missing rank correlations are never zero-filled.
    rows=[];pairs=[];subsets={'all':np.ones(len(seeds),bool),'exploration':seeds<989,'confirmation':seeds>=989}
    for subset,sel in subsets.items():
        if not sel.any():continue
        for policy in dict.fromkeys(p for _,p in keys):
            ids=[i for i,(_,p) in enumerate(keys) if p==policy]
            for dataset,di in [(keys[i][0],[i]) for i in ids]+[('Macro',ids)]:
                x=v[sel][:,:,di].mean(-1)
                for mi,m in enumerate(methods):rows.append([subset,start,end,policy,dataset,m,*stat(x[:,mi])])
                if 'AG' not in methods:continue
                for mi,m in enumerate(methods):
                    if m=='AG':continue
                    ag=x[:,methods.index('AG')];base=x[:,mi];ok=np.isfinite(ag)&np.isfinite(base);d=ag[ok]-base[ok];ma=ag[ok].mean() if ok.any() else np.nan;mb=base[ok].mean() if ok.any() else np.nan
                    pairs.append([subset,start,end,policy,dataset,m,ma,mb,100*(ma-mb)/mb if mb!=0 else np.nan,*stat(d)])
    result=pd.DataFrame(rows,columns=['subset','start','end','policy','dataset','method']+SC)
    pair=pd.DataFrame(pairs,columns=['subset','start','end','policy','dataset','baseline','ag_mean','baseline_mean','relative_gain_pct']+SC)
    return result,holm(pair,['subset','policy','dataset'])



def add_round_inset(ax, round_x, means_by_method, colors, title=None, inset_rect=(.48,.11,.45,.38), source_end=10):
    early=round_x<=source_end
    if np.count_nonzero(early)<2:
        return
    vals=np.asarray(means_by_method)[:,early]
    finite=vals[np.isfinite(vals)]
    if finite.size==0:
        return
    lo=float(finite.min()); hi=float(finite.max())
    pad=max((hi-lo)*.07,.005); yl,yh=lo-pad,hi+pad
    left,right=float(round_x[0]),float(round_x[early][-1])
    bx,by,bw,bh=inset_rect
    # Keep the entire inset (including its labels) below every main curve.
    # Check the linearly drawn segments, not just the points inside the inset.
    xmin,xmax=ax.get_xlim(); ymin,ymax=ax.get_ylim()
    xl=xmin+max(0,bx-.065)*(xmax-xmin)
    xr=xmin+min(1,bx+bw+.025)*(xmax-xmin)
    probe=np.r_[xl,round_x[(round_x>=xl)&(round_x<=xr)],xr]
    local=[]
    for y in means_by_method:
        y=np.asarray(y); ok=np.isfinite(y)
        if ok.any():local.extend(np.interp(probe,round_x[ok],y[ok]))
    if local:
        floor=float(np.min(local)); target=by+bh+.065
        if floor<ymin+target*(ymax-ymin):
            # Only when the existing blank area is insufficient, reserve
            # a little more room below the curves; do not change any data.
            ax.set_ylim(min(ymin,(floor-target*ymax)/(1-target)),ymax)
    ins=ax.inset_axes([bx,by,bw,bh],zorder=5)
    ins.set_facecolor('#eeeeee')
    for y,m in zip(means_by_method,METHODS):
        ins.plot(round_x[early],np.asarray(y)[early],color=colors[m],lw=1.0,marker='o',ms=1.8)
    ins.set(xlim=(left,right),ylim=(yl,yh),xticks=sorted(set([left,*[r for r in (2,4,6,8) if left<r<right],right])),xlabel='')
    if title:
        ins.set_title(title)
    ins.xaxis.label.set_size(6)
    ins.tick_params(labelsize=5.5,length=2)
    ins.grid(color='white',lw=.55); ins.set_axisbelow(True)
    for spine in ins.spines.values():
        spine.set_visible(True); spine.set_color('#777777'); spine.set_linewidth(.6)
    # 先绘制灰色放大区域
    ax.add_patch(
        Rectangle(
            (left, yl),
            right - left,
            yh - yl,
            facecolor='#d4d4d4',
            edgecolor='#888888',
            alpha=.22,
            lw=.6,
            zorder=.9
        )
    )

    # 固定坐标轴范围，防止后续自动缩放
    ax.set_xlim(ax.get_xlim())
    ax.set_ylim(ax.get_ylim())

    # 重新计算矩形右下角和右上角的坐标
    to_axes = lambda pt: ax.transAxes.inverted().transform(
        ax.transData.transform(pt)
    )

    lower = to_axes((right, yl))
    upper = to_axes((right, yh))

    # 绘制灰色连接区域
    ax.add_patch(
        Polygon(
            [lower, upper, (bx, by + bh), (bx, by)],
            closed=True,
            transform=ax.transAxes,
            facecolor='#b7b7b7',
            edgecolor='none',
            alpha=.18,
            zorder=.8
        )
    )

    # 绘制上下两条连接线
    for src, target in [
        (lower, (bx, by)),
        (upper, (bx, by + bh))
    ]:
        ax.plot(
            [src[0], target[0]],
            [src[1], target[1]],
            transform=ax.transAxes,
            color='#9a9a9a',
            lw=.55,
            zorder=1.1
        )

def configure_fonts(family='Times New Roman'):
    """Do not silently substitute a different font in publication figures."""
    for style,weight in [('normal','normal'),('italic','normal'),
                         ('normal','bold'),('italic','bold')]:
        prop=font_manager.FontProperties(family=[family],style=style,weight=weight)
        try:
            path=font_manager.findfont(prop,fallback_to_default=False)
        except ValueError as exc:
            raise RuntimeError(f'{family} is required for paper plots. Install the font '
                               'and restart Python (refresh the Matplotlib font cache if needed).') from exc
        if font_manager.FontProperties(fname=path).get_name().casefold()!=family.casefold():
            raise RuntimeError(f'Unexpected font substitution: {path}')
    plt.rcParams.update({
        'font.size':9, 'font.family':family, 'font.serif':[family],
        'mathtext.fontset':'custom', 'mathtext.rm':family,
        'mathtext.it':family+':italic', 'mathtext.bf':family+':bold',
        'mathtext.bfit':family+':bold:italic', 'mathtext.sf':family,
        'mathtext.tt':family, 'mathtext.cal':family+':italic',
        'mathtext.fallback':None,
        'axes.spines.top':False, 'axes.spines.right':False,
        'axes.grid':False, 'pdf.fonttype':42, 'ps.fonttype':42,
        'svg.fonttype':'none', 'figure.dpi':140,
    })


def full_round_tables(data):
    """All 31 round checkpoints, independent of an optional analysis interval."""
    budgets=data['budgets'];values=data['values'];topo=data['topo']
    keep=np.flatnonzero(budgets%16==0)
    if not np.array_equal(budgets[keep],16*np.arange(1,32)):
        raise ValueError('Full topology plot requires all 31 round checkpoints')
    curve=[];tops=[]
    for j,m in enumerate(METHODS):
        for k in keep:
            g=int(budgets[k])
            curve.append([m,'Macro',g,*stat(values[:,j,:,k].mean(-1))])
            for l,key in enumerate(TOP_METRICS):
                tops.append([m,g,key,*stat(topo[:,j,k,l])])
    return (pd.DataFrame(curve,columns=['method','dataset','budget']+SC),
            pd.DataFrame(tops,columns=['method','budget','metric']+SC))


def plot_topological_analysis(top,curves):
    """Main-text topology: full-round curves in (a,b,d), round-3 bars in (c)."""
    rounds=np.arange(1,32)
    top=top.loc[top.budget.isin(16*rounds)]
    macro=curves.loc[(curves.dataset=='Macro')&curves.budget.isin(16*rounds)]
    def series(m,key):
        a=top.loc[(top.method==m)&(top.metric==key)].sort_values('budget')
        if not np.array_equal(a.budget.to_numpy(),16*rounds):
            raise ValueError(f'Missing full-round topology values: {m}/{key}')
        return a
    def recovery(m):
        a=macro.loc[macro.method==m].sort_values('budget')
        if not np.array_equal(a.budget.to_numpy(),16*rounds):
            raise ValueError(f'Missing full-round macro recovery: {m}')
        return a['mean'].to_numpy()
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    specs=[('lambda2','(a) Algebraic connectivity',r'$\lambda_2(L)$'),
           ('trace_pinv','(b) Pseudoinverse trace',r'$\mathrm{Tr}(L^\dagger)$')]
    for ax,(key,title,ylabel) in zip(axes.ravel(),specs):
        for m in METHODS:
            a=series(m,key)
            # Disconnected graphs retain NaN for the trace, not a fabricated zero.
            ax.plot(rounds,a['mean'],label=m,color=COL[m],lw=1.6,marker='o',ms=2.2)
        ax.set(title=title,ylabel=ylabel)
    ax=axes[0,1]
    res=series('RES','trace_pinv');row=res.loc[res.budget==48].iloc[0]
    total=int(series('RES','lambda2').loc[lambda d:d.budget==48,'n'].iloc[0])
    if np.isfinite(row['mean']):
        ax.annotate(f'RES: {int(row.n)}/{total} connected\nat round 3',
                    xy=(3,row['mean']),xytext=(.30,.70),textcoords='axes fraction',
                    color=COL['RES'],fontsize=8,
                    arrowprops={'arrowstyle':'-','color':COL['RES'],'lw':.8})
    # Keep the early structural contrast visible: four-cycles at round 3.
    ax=axes[1,0]
    counts=[float(series(m,'four_cycles').loc[lambda d:d.budget==48,'mean'].iloc[0])
            for m in METHODS]
    bars=ax.bar(METHODS,counts,color=[COL[m] for m in METHODS],width=.62)
    ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
    ax.set(title='(c) Four-cycles after round 3',ylabel='Number of four-cycles',
           xlabel='',ylim=(0,max(counts)*1.16 if max(counts)>0 else 1))
    ax=axes[1,1];ag=recovery('AG')
    for m in METHODS[:-1]:
        ax.plot(rounds,ag-recovery(m),color=COL[m],label=f'AG − {m}',lw=1.6,marker='o',ms=2.2)
    ax.axhline(0,color='#888888',ls='--',lw=.65)
    ax.set(title='(d) Ranking recovery gain',ylabel=r'$\Delta$ Spearman correlation')
    ax.legend(loc='upper right',frameon=False,fontsize=8)
    for ax in (axes[0,0],axes[0,1],axes[1,1]):
        ax.set(xlim=(1,31),xticks=[1,5,10,15,20,25,31],
               xlabel='Rounds' if ax.get_subplotspec().is_last_row() else '')
    for ax in axes.ravel():
        ax.grid(False,which='both',axis='both')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.005),ncol=4,frameon=False,fontsize=10)
    fig.tight_layout(rect=[0,.05,1,1])
    return fig


def build(run_id,start=16,end=496,grid="round"):
    if not 16<=start<end<=496:raise ValueError('Require 16 <= start < end <= 496')
    configure_fonts()
    ds={e:load_run(run_id,e) for e in DIRS};dest=ROOT/'PaperAssets'/run_id/(f'games_{start}_{end}' if grid=='round' else f'games_{start}_{end}_per_game');fdir=dest/'Figures';tdir=dest/'Tables';sdir=dest/'SourceData'
    for directory in (fdir,tdir,sdir):directory.mkdir(parents=True,exist_ok=True)
    def save(fig,n):fig.tight_layout();fig.savefig(fdir/(n+'.pdf'),bbox_inches='tight');plt.close(fig)
    def table(df,n):
        df=df.copy()
        for c in ('method','baseline'):
            if c in df:df[c]=df[c].map(lambda x:LABEL.get(x,x))
        df.to_csv(tdir/(n+'.csv'),index=False);df.to_latex(tdir/(n+'.tex'),index=False,float_format='%.6f',escape=True)
    def budget_ausc_table(values,budgets):
        """Write the fixed 10/20/31-round cumulative-AUSC paper table."""
        rounds=(10,20,31)
        by_horizon=[]
        for r in rounds:
            budget=16*r
            keep=(budgets%16==0)&(budgets<=budget)
            xx=np.r_[0,budgets[keep]]
            yy=np.concatenate(
                [np.zeros_like(values[..., :1]),values[..., keep]],axis=-1
            )
            # Per seed, method and dataset; rho_0=0 by definition.
            ausc=np.trapezoid(yy,x=xx,axis=-1)/budget
            dataset_means=np.nanmean(ausc,axis=0).T  # dataset x method
            macro_means=np.nanmean(ausc.mean(axis=2),axis=0)[None,:]
            by_horizon.append(np.vstack([dataset_means,macro_means]))

        row_names=[*DATASETS,'Average']
        columns=pd.MultiIndex.from_tuples(
            [('Dataset','')]+[(f'{r} Rounds',m) for r in rounds for m in METHODS]
        )
        wide=pd.DataFrame(
            [[name,*[by_horizon[h][i,j]
                      for h in range(len(rounds)) for j in range(len(METHODS))]]
             for i,name in enumerate(row_names)],
            columns=columns
        )
        wide.to_csv(tdir/'Table_DatasetAUSC_Budgets.csv',index=False,float_format='%.4f')

        def styled(group,j):
            value=f'{group[j]:.4f}'
            if np.isfinite(group[j]) and group[j]==np.nanmax(group):return rf'\underline{{{value}}}'
            return value
        body=[]
        for i,name in enumerate(row_names):
            label=rf'\textbf{{{name}}}' if name=='Average' else name
            cells=[]
            for h in range(len(rounds)):
                cells.extend(styled(by_horizon[h][i],j) for j in range(len(METHODS)))
            body.append(label+' & '+' & '.join(cells)+r' \\')
        tex='\n'.join([
            r'\begin{table}[t]',
            r'\centering',
            r'\fontfamily{ptm}\selectfont',
            r'\caption{Ranking recovery performance (AUSC) under different tournament budgets.}',
            r'\label{tab:dataset-ausc-budgets}',
            r'\begin{tabular}{l*{12}{r}}',
            r'\toprule',
            r'Dataset & \multicolumn{4}{c}{10 Rounds} & \multicolumn{4}{c}{20 Rounds} & \multicolumn{4}{c}{31 Rounds} \\',
            r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}',
            r' & RR & RES & ERG & AG & RR & RES & ERG & AG & RR & RES & ERG & AG \\',
            r'\midrule',
            *body,
            r'\bottomrule',
            r'\end{tabular}',
            r'\end{table}',
            ''
        ])
        (tdir/'Table_DatasetAUSC_Budgets.tex').write_text(tex,encoding='utf8')
    def interval_ticks(lo,hi):
        # Always include the actual endpoints, even for an arbitrary integer interval.
        step=max(16,int(np.ceil((hi-lo)/6/16))*16)
        ticks=[lo]+[v for v in range(step,497,step) if lo<v<hi]+[hi]
        if len(ticks)>2 and ticks[1]-lo<step*.30:ticks.pop(1)
        if len(ticks)>2 and hi-ticks[-2]<step*.30:ticks.pop(-2)
        return ticks
    def axis(ax):
        ticks=interval_ticks(start,end)
        ax.set(xlim=(start,end),xticks=ticks,xlabel='Games played')
    def axis_rounds(ax):
        ticks=interval_ticks(start,end)
        ax.set(
            xlim=(start/16, end/16),
            xticks=[t/16 for t in ticks],
            xlabel='Rounds' if ax.get_subplotspec().is_last_row() else ''
        )
    def round_ticklabels(vals):
        labs=[]
        for v in vals:
            r=v/16
            labs.append(f'{int(round(r))}' if abs(r-round(r))<1e-9 else f'{r:.1f}')
        return labs
    data=ds[1];b=data['budgets'];mask=(b>=start)&(b<=end);mask &= ((b%16==0)|(b==start)|(b==end)) if grid=="round" else np.ones(len(b),bool);x=b[mask];main=data['values'];selected=main[...,mask]
    main_a=interval(main,b,start,end,grid);main_s,main_p=summary(main_a,keys_for(1),METHODS,data['seeds'],start,end)
    ab=ds[2];ab_a=interval(ab['values'],b,start,end,grid);ab_s,ab_p=summary(ab_a,keys_for(2),METH[2],ab['seeds'],start,end)
    rob=ds[3];rob_a=interval(rob['values'],b,start,end,grid);rob_s,rob_p=summary(rob_a,keys_for(3),METHODS,rob['seeds'],start,end)
    diag=static_diagnostics(None);table(diag,'Table1_DataDiagnostics')
    # The manuscript reports cumulative AUSC, macro/confirmation comparisons,
    # and per-dataset paired comparisons; no duplicate standalone AUSC tables.
    budget_ausc_table(main,b)
    gain=main_p.query("subset=='all' and dataset=='Macro'");table(gain,'Table2_Gains')
    table(main_p.query("subset=='all' and dataset!='Macro'"),'TableS2_PairedComparisons')
    table(main_p.query("subset=='confirmation' and dataset=='Macro'"),'TableS3_HeldOutSeeds')
    abmac=ab_s.query("subset=='all' and dataset=='Macro'").copy()
    abp=ab_p.query("subset=='all' and dataset=='Macro'")[['baseline','p_holm']]
    table(abmac.merge(abp,left_on='method',right_on='baseline',how='left').drop(columns='baseline'),'Table3_Ablation')
    # Core ablation table: ERG on the identical seeds, not the 1000-seed mean.
    main_idx={int(seed):i for i,seed in enumerate(data['seeds'])}
    common_ab=[(main_idx[int(seed)],i) for i,seed in enumerate(ab['seeds']) if int(seed) in main_idx]
    if not common_ab:raise ValueError('No common seeds for core ablation')
    main_ab_idx,ab_idx=map(list,zip(*common_ab))
    erg_mean=stat(main_a[main_ab_idx,METHODS.index('ERG'),:].mean(-1))[0]
    ab_means={m:stat(ab_a[ab_idx,j,:].mean(-1))[0] for j,m in enumerate(METH[2])}
    core_specs=[('AG_ORIGINAL','Fiedler subspace','Frozen'),
                ('AG_FROZEN','Soft spectral','Frozen'),
                ('ERG','Kirchhoff reduction','Frozen'),
                ('ERG_ICE','Kirchhoff reduction','Rolling'),
                ('AG','Soft spectral','Rolling')]
    core=pd.DataFrame([(m,score,matching,erg_mean if m=='ERG' else ab_means[m])
                       for m,score,matching in core_specs],
                      columns=['method','Edge scoring','Matching','AUSC'])
    table(core,'Table3_CoreAblation')
    # Nine-dataset robustness on the same overlapping seeds. Replace only incomplete matrices.
    ids={int(s):i for i,s in enumerate(data['seeds'])};common=[(ids[int(s)],i) for i,s in enumerate(rob['seeds']) if int(s) in ids]
    if not common:raise ValueError('No common seeds for robustness')
    mi,ri=map(list,zip(*common));original=main[mi];filled=original.copy();keys=keys_for(3)
    for k,(d,p) in enumerate(keys):
        di=DATASETS.index(d)
        if p=='neutral':np.testing.assert_allclose(original[:,:,di],rob['values'][ri,:,k],rtol=0,atol=1e-10,equal_nan=True)
        else:filled[:,:,di]=rob['values'][ri,:,k]
    av=interval(original,b,start,end,grid).mean(-1);fv=interval(filled,b,start,end,grid).mean(-1);rows=[]
    for j,m in enumerate(METHODS):
        if m=='AG':continue
        da=av[:,3]-av[:,j];df=fv[:,3]-fv[:,j]
        for policy,z in [('neutral',da),('bt_fill',df),('change',df-da)]:rows.append([start,end,m,policy,*stat(z)])
    robust=pd.DataFrame(rows,columns=['start','end','baseline','policy']+SC);table(robust,'Table4_DataRobustness')
    # Pointwise summaries with per-budget sample counts, macro over complete datasets.
    curve=[];tops=[]
    for j,m in enumerate(METHODS):
        for k,g in enumerate(x):
            for d,vals in [(d,selected[:,j,i,k]) for i,d in enumerate(DATASETS)]+[('Macro',selected[:,j,:,k].mean(-1))]:curve.append([m,d,g,*stat(vals)])
            for l,key in enumerate(TOP_METRICS):tops.append([m,g,key,*stat(data['topo'][:,j,mask,l][:,k])])
    curves=pd.DataFrame(curve,columns=['method','dataset','budget']+SC);top=pd.DataFrame(tops,columns=['method','budget','metric']+SC)
    # Keep the numerical plot inputs as CSV, not unused manuscript TeX tables.
    full_curves,full_top=full_round_tables(data)
    curves.to_csv(sdir/'TableS8_RecoveryCurves.csv',index=False)
    top.to_csv(sdir/'TableS9_Topology.csv',index=False)
    full_curves.to_csv(sdir/'FullRound_MacroRecovery.csv',index=False)
    full_top.to_csv(sdir/'FullRound_Topology.csv',index=False)
    abtop=[]
    for j,m in enumerate(METH[2]):
        for k,g in enumerate(x):
            for l,key in enumerate(TOP_METRICS):abtop.append([LABEL.get(m,m),g,key,*stat(ab['topo'][:,j,mask,l][:,k])])
    pd.DataFrame(abtop,columns=['method','budget','metric']+SC).to_csv(sdir/'TableS9_AblationTopology.csv',index=False)
    repair=[]
    for e,z in ds.items():
        for j,m in enumerate(METH[e]):
            for i,seed in enumerate(z['seeds']):
                rolled,failed=map(int,z['repair'][i,j]);repair.append([e,seed,LABEL.get(m,m),rolled,failed,failed-rolled if failed else None])
    audit=pd.DataFrame(repair,columns=['experiment','seed','method','rolled_back_rounds','failed_round','first_changed_round'])
    audit.to_csv(sdir/'TableS10_ScheduleAudit.csv',index=False)
    rows=[]
    for m in METHODS:
        a=audit.loc[(audit.experiment==1)&(audit.method==m)]
        rows.append([m,int((a.failed_round>0).sum()),len(a),a.first_changed_round.min(),a.rolled_back_rounds.mean()])
    table(pd.DataFrame(rows,columns=['method','Repairs','Seeds','First changed round','Mean rollback']),'TableS10_ScheduleAudit')
    def recovery(ax,d,use_rounds=False):
        for m in METHODS:
            a=curves[(curves.dataset==d)&(curves.method==m)]
            xx=a.budget/16 if use_rounds else a.budget
            ax.plot(xx,a['mean'],color=COL[m],label=m,lw=1.6)
        if use_rounds:
            axis_rounds(ax)
            ax.set_xticklabels(round_ticklabels(interval_ticks(start,end)))
        else:
            axis(ax)
        ax.set_ylabel('Spearman correlation')
    fig,axes=plt.subplots(3,3,figsize=(11,9));
    for ax,d in zip(axes.ravel(),DATASETS):
        recovery(ax,d,use_rounds=True);ax.set_title(d)
        means=[]
        for m in METHODS:
            a=curves[(curves.dataset==d)&(curves.method==m)].sort_values('budget')
            means.append(a['mean'].to_numpy())
        round_x=np.sort(curves[curves.dataset==d].budget.unique())/16
        add_round_inset(ax, round_x, means, COL, inset_rect=(.46,.12,.46,.37), source_end=10)
    handles, labels = axes[0,0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc='lower center',
        bbox_to_anchor=(0.5, 0.01),
        fontsize=12,
        ncol=4,
        frameon=False
    )

    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(
        fdir/'Figure3_DatasetRecovery_RoundsInset.pdf',
        bbox_inches='tight'
    )
    plt.close(fig)
    fig=plot_topological_analysis(full_top,full_curves)
    fig.savefig(fdir/'Figure_TopologicalAnalysis.pdf',bbox_inches='tight');plt.close(fig)
    # Keep the appendix figure, which is still cited by the manuscript.
    fig,axes=plt.subplots(2,3,figsize=(11,6))
    for ax,key in zip(axes.ravel(),TOP_METRICS):
        for m in METHODS:
            a=top[(top.metric==key)&(top.method==m)].sort_values('budget')
            ax.plot(a.budget,a['mean'],label=m,color=COL[m])
        axis(ax)
        ax.set_ylabel({'lambda2':r'$\lambda_2$','lambda3':r'$\lambda_3$','lambda4':r'$\lambda_4$','trace_pinv':'Trace of inverse Laplacian (connected only)','four_cycles':'Four-cycles','components':'Connected components'}[key])
    axes[0,0].legend(fontsize=7);save(fig,'Figure6_Topology')
    # Clean only files generated by older versions in this exact output folder.
    # Never touch raw results, user-added files or other run/interval folders.
    for name in ('Figure1_Design','Figure2_Recovery','Figure2_RecoveryInset',
                 'Figure3_DatasetRecovery','Figure3_DatasetRecovery_Rounds',
                 'Figure4_Performance','Figure5_Ablation','Figure7_DataRobustness'):
        (fdir/(name+'.pdf')).unlink(missing_ok=True)
    for name in ('Table2_MainResults','TableS1_AllResults','TableS1_DatasetAUSC',
                 'TableS4_AblationDatasets','TableS5_AblationPaired','TableS6_MissingFill',
                 'TableS7_MissingFillPaired','TableS8_RecoveryCurves','TableS9_Topology',
                 'TableS9_AblationTopology'):
        for ext in ('.csv','.tex'):(tdir/(name+ext)).unlink(missing_ok=True)
    (dest/'analysis.json').write_text(json.dumps({'start':start,'end':end,'integration':'normalized trapezoid on 16-game checkpoints plus exact endpoints' if grid=='round' else 'normalized trapezoid, every integer checkpoint','grid':grid,'p_values':'two-sided paired t-test; Holm within subset, policy and dataset across baselines, separately per requested interval; not corrected across subsequently inspected intervals','missing':'no zero imputation; complete-case per statistic; counts in tables','partial_rounds':'deterministic stored edge order, not actual match chronology','topology_trace':'undefined for disconnected graphs, mean only connected seeds','main_topology_figure':'all 31 complete-round checkpoints, independent of analysis interval','core_ablation_common_seeds':len(common_ab),'plot_font':'Times New Roman'},indent=2),encoding='utf8')
    print(f'Paper assets: {dest}',flush=True)
