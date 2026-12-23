#!/usr/bin/env python3
"""Verify released numerical evidence without imagery, descriptors or weights."""
from pathlib import Path
import hashlib, json, csv, itertools, math
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
CORE=ROOT/'results/core'; VER=ROOT/'results/verification'
IND=ROOT/'evidence/industrial'; SEL=ROOT/'evidence/selection'
checks=0
def eq(a,b,atol=1e-9):
    global checks
    np.testing.assert_allclose(a,b,rtol=0,atol=atol,equal_nan=True)
    checks+=1
def read(p):return pd.read_csv(p)
def integrity():
    global checks
    for line in (ROOT/'SHA256SUMS.txt').read_text().splitlines():
        h,name=line.split('  ',1); p=ROOT/name
        assert p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==h,name
        checks+=1
    for row in csv.DictReader((ROOT/'docs/SOURCE_PROVENANCE.csv').open()):
        p=ROOT/row['repository_path'];assert p.stat().st_size==int(row['bytes'])
        assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
        checks+=1
def segment(score,tau,lam=.5):
    """Exact binary-chain minimizer; ties stay, final tie rejects."""
    s=np.asarray(score,dtype=float); n=len(s); assert n>0
    back=np.zeros((n,2),np.int8); x,y=tau,float(s[0])
    for j in range(1,n):
        bx=0 if x<=y+lam else 1; by=1 if y<=x+lam else 0
        back[j]=bx,by
        x,y=min(x,y+lam)+tau,min(y,x+lam)+float(s[j])
    labels=np.zeros(n,np.int8);labels[-1]=int(y<x)
    for j in range(n-1,0,-1):labels[j-1]=back[j,labels[j]]
    return labels.astype(bool)
def r99(score,correct,eligible):
    best=0.
    for tau in np.quantile(score,np.linspace(0,1,100)):
        acc=segment(score,tau); tp=int((acc&correct).sum()); n=int(acc.sum())
        if n and tp/n>=.99:best=max(best,tp/int(eligible.sum()))
    return best
def hav(a,b):
    a=np.radians(a);b=np.radians(b);delta=b-a
    v=np.sin(delta[:,0]/2)**2+np.cos(a[:,0])*np.cos(b[:,0])*np.sin(delta[:,1]/2)**2
    return 2*6371000*np.arcsin(np.sqrt(np.clip(v,0,1)))
def b1_replay(b1,frames):
    e=ROOT/'evidence/core/supporting/B1_recovery_evidence'
    pool=read(ROOT/'source/core/scripts/boreas/selection/pool_source.csv')
    qs=dict(zip(['night','rain','snow','seasonal'],pool.sequence.iloc[1:5]))
    rank=read(ROOT/'evidence/core/supporting/original/boreas/selection/ranking.csv')
    poses={p.name.removesuffix('_positions.csv'):read(p)[['latitude','longitude']].to_numpy() for p in e.glob('*_positions.csv')}
    for row in read(e/'ranked_witnesses_and_single_trust.csv').itertuples():
        q=qs[row.query]; ref=[row.anchor,row.witness1,row.witness2]
        rr=rank[(rank.descriptor==row.descriptor)&(rank['query']==row.query)&(rank.sequence!=row.anchor)].sort_values(['median_best_cost','sequence'])
        assert rr.sequence.iloc[:2].tolist()==ref[1:]
        costs=[];matches=[]
        for sid in ref:
            with np.load(e/row.descriptor/row.query/(sid+'_rank.npz'),allow_pickle=False) as z:
                costs.append(z['cost']);matches.append(poses[sid][z['frame']])
        err=hav(poses[q],matches[0]); saved=frames[(frames.descriptor==row.descriptor)&(frames['query']==row.query)]['error_m_min-cut ours']
        eq(err,saved,1e-8)
        spread=np.minimum.reduce([hav(matches[0],matches[1]),hav(matches[0],matches[2]),hav(matches[1],matches[2])])
        score=np.clip(costs[0],0,1)+np.minimum(spread/25,2)
        correct=err<=25; eligible=np.ones(len(err),bool)
        expected=b1[(b1.descriptor==row.descriptor)&(b1['query']==row.query)].iloc[0]
        eq(r99(costs[0],correct,eligible),expected.trust_single)
        eq(r99(score,correct,eligible),expected.trust_witness)
        eq(correct.mean(),expected.acc25)
def verify():
    integrity()
    main=read(CORE/'A_main.csv'); frames=read(CORE/'A_perframe_april.csv')
    assert len(main)==336 and len(frames)==72924
    for (d,q),f in frames.groupby(['descriptor','query']):
        assert f.frame_index.tolist()==list(range(len(f)))
        for col in f.filter(like='error_m_'):
            m=col.removeprefix('error_m_')
            row=main[(main.descriptor==d)&(main["query"]==q)&(main.reference=='boreas-2021-04-08-12-44')&(main.method==m)]
            assert len(row)==1;eq((f[col]<=25).mean(),row.acc25.iloc[0])
    b1=read(CORE/'B1_trust.csv'); b1_replay(b1,frames); eq(b1.groupby('descriptor').trust_witness.mean().loc[['hog','resnet101']],[.557450,.400319],5e-7)
    b2=read(CORE/'B2_detours.csv'); b2s=read(CORE/'B2_detours_summary.csv')
    for (d,m),g in b2.groupby(['descriptor','method']):
        row=b2s[(b2s.descriptor==d)&(b2s.method==m)].iloc[0]
        assert len(g)==row.n_cases==36
        for k in ['auroc','matched_r80_rejection','matched_r80_precision','acc25_on_route']:eq(g[k].mean(),row[k])
        eq(g.matched_r80_rejection.count(),row.n_r80_rejection)
    d2=read(SEL/'D2_selection_reconciled.csv')
    ref=read(SEL/'evidence/Task2/D2_reconciled_means.csv')
    for row in ref.itertuples():
        g=d2[(d2.descriptor==row.descriptor)&(d2.rule==row.rule)]
        assert len(g)==6
        eq(g.acc25.mean(),row.acc25);eq(g.trust.mean(),row.trust)
    replay=read(CORE/'D3_replay_per_drive.csv'); summaries=read(CORE/'D3_replay_summary.csv')
    for row in replay.itertuples():
        assert all(v<row.query for v in json.loads(row.kb_before)),row.query
    primary=summaries[summaries.cohort=='primary_4_12']
    for row in primary.itertuples():
        g=replay[(replay.protocol==row.protocol)&(replay.descriptor==row.descriptor)&(replay.policy==row.policy)&(replay.rule==row.rule)&(replay.drive_index>=4)]
        assert len(g)==9==row.n
        eq(g.acc25.mean(),row.mean_acc25);eq(g.trust.mean(),row.trust);eq(g.wall_s.sum(),row.total_wall_s)
    control=read(VER/'P36_control_per_drive.csv'); boot=read(VER/'P36_bootstrap.csv')
    result={}
    for d,g in control.groupby('descriptor'):
        assert len(g)==9
        recent=replay[(replay.descriptor==d)&(replay.policy=='M1-C2-R-age')&(replay.rule=='L4')&(replay.drive_index>=4)].sort_values('drive_index')
        all_=replay[(replay.descriptor==d)&(replay.policy=='M1')&(replay.rule=='L4')&(replay.drive_index>=4)].sort_values('drive_index')
        g=g.sort_values('drive_index')
        eq(g.acc25,recent.acc25);eq(g.acc25,all_.acc25);eq(g.recall_anchor_plus_1_recent,recent.trust);eq(g.recall_retain_all,all_.trust)
        delta=(g.recall_anchor_plus_1_recent-g.recall_anchor_only).mean()
        row=boot[(boot.comparison=='C2')&(boot.descriptor==d)&(boot.unit=='pooled')].iloc[0]
        eq(delta,row.estimate)
        result[d]={'anchor_only':float(g.recall_anchor_only.mean()),'one_recent':float(g.recall_anchor_plus_1_recent.mean()),'gain_pp':float(100*delta),'ci_pp':[100*row.lo95,100*row.hi95],'matching_seconds_all':float(all_.wall_s.sum()),'matching_seconds_recent':float(recent.wall_s.sum()),'time_reduction_percent':float(100*(1-recent.wall_s.sum()/all_.wall_s.sum()))}
    scores=read(VER/'P36_scores.csv'); sm=read(VER/'P36_scores_summary.csv')
    for row in sm.itertuples():
        g=scores[(scores.rset==row.rset)&(scores.descriptor==row.descriptor)&(scores.policy==row.policy)&(scores.score==row.score)]
        assert len(g)==row.n
        for k in ['recall99','precision','auroc','det_rejection80']:eq(g[k].mean(),getattr(row,k))
    transfers=read(VER/'P36_transfer.csv'); tm=read(VER/'P36_transfer_summary.csv')
    for row in tm.itertuples():
        g=transfers[(transfers.task==row.task)&(transfers.rset==row.rset)&(transfers.descriptor==row.descriptor)&(transfers.policy==row.policy)&(transfers.rule==row.rule)&(transfers.score==row.score)]
        assert len(g)==row.drives
        eq(g.recall.mean(),row.mean_recall);eq(g.precision.mean(),row.mean_precision);eq((g.accepted==0).sum(),row.no_accept)
    hard=read(IND/'hard_trust_combined.csv')
    for row in hard.itertuples():
        folder=IND/('matches/17-01' if row.query.endswith('17-01') else 'accepted_17-18/matches')
        with np.load(folder/(row.descriptor+'_trust.npz'),allow_pickle=False) as z:
            correct=z['error_m']<=25;eligible=z['covered25']; assert eligible.all()
            eq(correct.mean(),row.acc25)
            eq(r99(z['anchor_cost'],correct,eligible),row.trust_single)
            eq(r99(z['witness_score'],correct,eligible),row.trust_witness)
    hardmain=read(IND/'hard_main_combined.csv')
    for row in hardmain.itertuples():
        folder=IND/('matches/17-01' if row.query.endswith('17-01') else 'accepted_17-18/matches')
        with np.load(folder/(row.descriptor+'_'+row.method.replace(' ','_')+'.npz'),allow_pickle=False) as z:
            eq((z['error_m'][z['covered25']]<=25).mean(),row.acc25)
    idd=read(CORE/'C_idd.csv')
    assert len(idd)==84
    g=idd[(idd.descriptor=='resnet101')&(idd.n_refs==2)]
    eq(g[g.method=='min-cut ours'].trust10.mean(),.7029,5e-5)
    eq(g[g.method=='min-cut + disagreement'].trust10.mean(),.9853,5e-5)
    print(json.dumps({'status':'PASS','checks':checks,'headline_replay':result},indent=2))
if __name__=='__main__':verify()
