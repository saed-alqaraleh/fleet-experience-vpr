from pathlib import Path
import sys, json, hashlib, zipfile
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from numba import njit
ROOT=Path(__file__).resolve().parents[1]
SUP=ROOT/'supporting'
sys.path.insert(0,str(ROOT/'scripts/boreas/detours'))
from mfvl import confidence as cf, evaluate as ev
# Exact compiled equivalent of the recovered selection code; same tie policy.
@njit
def segment(s,tau,lam):
 J=len(s);back=np.zeros((2,J),np.int8);c0=tau;c1=s[0]
 for j in range(1,J):
  a=c0;b=c1
  if a<=b+lam:back[0,j]=0;c0=a+tau
  else:back[0,j]=1;c0=b+lam+tau
  if b<=a+lam:back[1,j]=1;c1=b+s[j]
  else:back[1,j]=0;c1=a+lam+s[j]
 lab=np.zeros(J,np.int8);lab[-1]=0 if c0<=c1 else 1
 for j in range(J-1,0,-1):lab[j-1]=back[lab[j],j]
 return lab.astype(np.bool_)
rng=np.random.default_rng(1)
for n in [20,100]:
 for s in [rng.random(n),rng.integers(0,5,n).astype(float)]:
  for t in np.quantile(s,np.linspace(0,1,10)):assert np.array_equal(segment(s,t,.5),cf.segment_no_match(s,t,.5))
cf.segment_no_match=segment
E=SUP/'B1_recovery_evidence'; pool=pd.read_csv(ROOT/'scripts/boreas/selection/pool_source.csv'); qs=dict(zip(['night','rain','snow','seasonal'],pool.sequence.iloc[1:5])); anchor=pool.sequence.iloc[0]
P={s:pd.read_csv(E/f'{s}_positions.csv')[['latitude','longitude']].to_numpy() for s in pool.sequence}
rank=pd.read_csv(SUP/'original/boreas/selection/ranking.csv')
per=pd.read_csv(ROOT/'A_perframe_april.csv'); a=pd.read_csv(ROOT/'A_main.csv'); rows=[];audit=[]
def sphere(p):
 lat,lon=np.radians(p).T;return np.column_stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
def trust(s,err,pos):
 pr=cf.pr_from_segmentation(s,err,25,pos,.5); ok=pr['precision']>=.99
 return float(pr['recall'][ok].max()) if ok.any() else 0.
for r in pd.read_csv(E/'ranked_witnesses_and_single_trust.csv').itertuples(index=False):
 q=qs[r.query]; rr=rank[(rank.descriptor==r.descriptor)&(rank['query']==r.query)]; assert set(rr.sequence)==set(pool.sequence)-{q}; rr=rr[rr.sequence!=anchor].sort_values(['median_best_cost','sequence']); assert rr.sequence.iloc[:2].tolist()==[r.witness1,r.witness2]
 z=[]
 for sid in [anchor,r.witness1,r.witness2]:
  f=E/r.descriptor/r.query/(sid+'_rank.npz'); data=np.load(f,allow_pickle=False); ix=data['frame'];cost=data['cost']; assert ix.shape==cost.shape==(len(P[q]),) and np.all((ix>=0)&(ix<len(P[sid]))) and np.isfinite(cost).all(); med=rank[(rank.descriptor==r.descriptor)&(rank['query']==r.query)&(rank.sequence==sid)].median_best_cost.iloc[0];assert abs(np.median(cost)-med)<1e-12;z.append((ix,cost))
 af,s=z[0]; qp=P[q];ap=P[anchor];matched=ap[af];err=ev.haversine(qp[:,0],qp[:,1],matched[:,0],matched[:,1]); near=ap[cKDTree(sphere(ap)).query(sphere(qp))[1]];pos=ev.haversine(qp[:,0],qp[:,1],near[:,0],near[:,1])<=25;assert pos.all()
 saved=per[(per.descriptor==r.descriptor)&(per['query']==r.query)].sort_values('frame_index')['error_m_min-cut ours'].to_numpy();assert np.allclose(saved,err,rtol=0,atol=1e-8), (r.descriptor,r.query,np.max(abs(saved-err)))
 single=trust(s,err,pos);assert abs(single-r.trust_single)<1e-12,(single,r.trust_single);score=cf.anchor_witness_score(s,matched,[P[sid][v[0]] for sid,v in zip([r.witness1,r.witness2],z[1:])],a=1,d0=25);w=trust(score,err,pos);acc=(err<=25).mean();assert abs(acc-r.acc25)<1e-12
 rows.append(dict(descriptor=r.descriptor,query=r.query,acc25=acc,trust_single=single,trust_witness=w));audit.append(dict(descriptor=r.descriptor,query=r.query,anchor=anchor,witness1=r.witness1,witness2=r.witness2,trust_single=single,trust_witness=w,threshold_grid=100,max_error_delta_m=float(np.max(abs(saved-err)))))
pd.DataFrame(rows).to_csv(ROOT/'B1_trust.csv',index=False);pd.DataFrame(audit).to_csv(SUP/'B1_witness_audit.csv',index=False)
# Original scenario folder identity is query/length_position; manifest does not have a case_id.
m=pd.read_csv(SUP/'detour_manifest_original.csv'); keys=['query','length','position','seed'];assert len(m)==36 and not m.duplicated(keys).any() and not m.duplicated(keys[:3]).any();m['case_id']=m['query']+'/'+m.length.astype(str)+'_'+m.position.astype(str); m.to_csv(SUP/'B2_case_id_mapping.csv',index=False)
x=pd.read_csv(SUP/'B2_detours_recovered_case_keys.csv').drop(columns=['case_key']);x=x.merge(m[keys+['case_id']],on=keys,how='left',validate='many_to_one');assert len(x)==1440 and x.case_id.notna().all() and not x.duplicated(['descriptor','method','case_id','rule']).any(); assert (x.groupby(['descriptor','method','rule']).size()==36).all()
cols=['descriptor','method','case_id','auroc','matched_r80_rejection','matched_r80_precision','acc25_on_route'];x[cols+['rule']+[c for c in x.columns if c not in cols+['rule']]].to_csv(SUP/'B2_detours_all_rules.csv',index=False)
# Main B2 table uses segmentation, as specified by trust settings; frame-only companion retained.
y=x[x.rule=='segmentation'].drop(columns=['auroc']).merge(x[x.rule=='frame'][['descriptor','method','case_id','auroc']],on=['descriptor','method','case_id'],validate='one_to_one');assert y.auroc.notna().all();y[cols].to_csv(ROOT/'B2_detours.csv',index=False)
summary=y.groupby(['descriptor','method'],sort=True).agg(n_cases=('case_id','size'),auroc=('auroc','mean'),matched_r80_rejection=('matched_r80_rejection','mean'),matched_r80_precision=('matched_r80_precision','mean'),acc25_on_route=('acc25_on_route','mean'),n_r80_rejection=('matched_r80_rejection','count'),n_r80_precision=('matched_r80_precision','count')).reset_index();summary.to_csv(ROOT/'B2_detours_summary.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False));print('B1 and B2 recovered',len(rows),len(y),len(x))
