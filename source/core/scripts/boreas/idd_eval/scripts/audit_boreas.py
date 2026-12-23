"""Independent geographic metric replay and aggregation for P2.4 Part A."""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
from common import ROOT,SEQ,QUERIES,DESCS,sha,path,atomic
from mfvl import evaluate

def gps(a,b):
 # Independent great-circle formula on coordinate pairs, using atan2.
 x=np.radians(a);y=np.radians(b);dp=y[...,0]-x[...,0];dl=y[...,1]-x[...,1]
 h=np.sin(dp/2)**2+np.cos(x[...,0])*np.cos(y[...,0])*np.sin(dl/2)**2
 h=np.clip(h,0,1);return 2*6371000*np.arctan2(np.sqrt(h),np.sqrt(1-h))
def nn_brute(q,refs):
 r=np.concatenate(refs);return np.concatenate([gps(q[i:i+128,None,:],r[None,:,:]).min(axis=1) for i in range(0,len(q),128)])
def readpose(data,s):
 return np.array([[float(r['latitude']),float(r['longitude'])] for r in csv.DictReader((data/f'{s}_poses.csv').open())])
def csvwrite(p,rows):
 p.parent.mkdir(exist_ok=True,parents=True)
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main(data,out,allow_partial=False):
 for n,h in json.loads((ROOT/'boreas_input_manifest.json').read_text()).items():assert sha(path(data,n))==h,n
 for n,h in json.loads((ROOT/'source_manifest.json').read_text()).items():assert sha(ROOT/n)==h,n
 P={k:readpose(data,s) for k,s in SEQ.items()};rows=[];coverage={};errmax=0.;metricmax=0.;scales={};groups=0
 for d in DESCS:
  rfile=out/f'partial_refs_{d}.json';z=json.loads(rfile.read_text()) if rfile.exists() else {}
  for q in QUERIES:
   folder=out/'records'/d/q/'partial_multi';jf=folder/'complete.json'
   if not jf.exists():assert allow_partial;continue
   rec=json.loads(jf.read_text());assert z[q]==rec;refs=[r for r in SEQ if r!=q];rp=[];qp=P[q]
   for i,(r,(a,b),s) in enumerate(zip(refs,[(0,.5),(.17,.67),(.33,.83),(.5,1)],rec['reference_slices'])):
    lo,hi=int(round(a*len(P[r]))),int(round(b*len(P[r])));assert s['reference']==r and s['sequence']==SEQ[r] and s['start']==lo and s['stop_exclusive']==hi and s['retained_frames']==hi-lo;rp.append(P[r][lo:hi])
   if q not in coverage:coverage[q]=nn_brute(qp,rp)
   nn=coverage[q];groups+=1;scales[d+'/'+q]=rec['scale'];assert rec['centering']=='retrieval-centred';assert len(rec['rows'])==5
   assert [r['eta_ref'] for r in rec['rows']]==[None,None,0.,.1,1.];assert all(r['scale']==rec['scale'] for r in rec['rows'][2:])
   with np.load(folder/'frames.npz',allow_pickle=False) as t:
    assert np.array_equal(t['query_pos'],qp);assert np.allclose(t['nearest_m'],nn,rtol=0,atol=1e-6)
    for k,r in enumerate(rec['rows']):
     br=t[f'{k}_ref'];bf=t[f'{k}_frame'];score=t[f'{k}_score'];old=t[f'{k}_error'];e=np.full(len(qp),np.inf)
     for i,p in enumerate(rp):
      ix=(br==i)&(bf>=0);assert np.all(bf[ix]<len(p));e[ix]=gps(qp[ix],p[bf[ix]])
     assert np.array_equal(np.isfinite(e),np.isfinite(old));fin=np.isfinite(e);errmax=max(errmax,float(np.max(np.abs(e[fin]-old[fin]))) if fin.any() else 0.)
     assert np.allclose(e,old,rtol=0,atol=1e-6)
     for tol in (10,25):
      pos=nn<=tol;pr=evaluate.pr_curve(score,e,tol,pos);vals={f'positive@{tol}m':int(pos.sum()),f'coverage@{tol}m':float(pos.mean()),f'acc@{tol}m':float((e[pos]<=tol).mean()) if pos.any() else None,f'acc_all@{tol}m':float((e<=tol).mean()),f'PR-AUC@{tol}m':pr['auc']}
      for p in (.95,.99):
       good=pr['precision']>=p;vals[f'R@{int(p*100)}P@{tol}m']=float(pr['recall'][good].max()) if good.any() else 0.
      for name,v in vals.items():
       if v is None:assert r[name] is None
       else:metricmax=max(metricmax,abs(v-r[name]));assert abs(v-r[name])<1e-12,(d,q,k,name,v,r[name])
     med=float(np.median(e));assert (r['median_err_m'] is None and not np.isfinite(med)) or abs(med-r['median_err_m'])<1e-6
     rows.append(r)
   print('Audited',d,q,flush=True)
 assert groups==12 or allow_partial
 if rows:csvwrite(out/'metrics.csv',rows)
 summaries=[]
 for d in DESCS:
  for m in dict.fromkeys(r['method'] for r in rows):
   rr=[r for r in rows if r['descriptor']==d and r['method']==m]
   if not rr:continue
   summaries.append({'descriptor':d,'method':m,'queries':len(rr),'mean_acc25':float(np.mean([r['acc@25m'] for r in rr])),'mean_R99P25':float(np.mean([r['R@99P@25m'] for r in rr]))})
 if summaries:csvwrite(out/'summary.csv',summaries)
 a={'groups':groups,'expected_groups':12,'metric_records':len(rows),'expected_records':60,'input_hashes_verified':20,'source_hashes_verified':len(json.loads((ROOT/'source_manifest.json').read_text())),'max_error_replay_difference_m':errmax,'max_metric_replay_difference':metricmax,'coverage':{q:{'frames':len(x),'within25':int((x<=25).sum()),'coverage25':float((x<=25).mean()),'max_nearest_m':float(x.max())} for q,x in coverage.items()},'fine_scales':scales,'complete':groups==12}
 atomic(out/'audit.json',a);print(json.dumps(a,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--out',type=Path,default=ROOT/'results/boreas');p.add_argument('--allow-partial',action='store_true');a=p.parse_args();main(a.data,a.out,a.allow_partial)
