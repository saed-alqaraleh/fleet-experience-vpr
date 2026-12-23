import csv,json,hashlib,time,sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from numba import set_num_threads
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mfvl import maxflow_linker as mf,baselines,evaluate,confidence
from run_selection import seq_fast,avail,atomic,npz,segment_pr
from run_boreas_original import SEQ,QUERIES,recall_at
DESCS=('mixvpr','resnet101','hog');ETAREF=(0.,.1,1.)
def retrieval_centres(cost_mat,factor=5,k_coarse=60,eta=.1,smooth=11):
 # Identical to the supplied function except the initial centre array (also used for fallback).
 J,R=cost_mat.shape;sub=cost_mat[::factor,::factor];Jc,Rc=sub.shape
 diag=mf.coarse_centres(sub,window=51)
 res=mf.link_windowed([sub],k_coarse,centres=[diag],eta=eta,window=min(Jc,300),overlap=min(Jc-1,50))
 fr=res.best_frame.astype(float);ok=fr>=0
 fr=np.interp(np.arange(Jc),np.flatnonzero(ok),fr[ok]) if ok.any() else diag.astype(float)
 full=np.interp(np.arange(J),np.arange(Jc)*factor,fr*factor);half=smooth//2;pad=np.pad(full,half,mode='edge')
 med=np.array([np.median(pad[j:j+smooth]) for j in range(J)])
 return np.clip(np.rint(med).astype(np.int64),0,R-1)

def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def path(data,name):
 p=data/name;return p if p.exists() else data/(name+'.bin')
def load(data,sid,d):
 x=np.load(path(data,f'{sid}_{d}.npy'),allow_pickle=False);rows=list(csv.DictReader((data/f'{sid}_poses.csv').open()));pos=np.array([[float(r['latitude']),float(r['longitude'])] for r in rows]);assert x.shape==(len(pos),{'hog':1024,'resnet101':2048,'mixvpr':4096,'megaloc':8448}[d]);assert np.isfinite(x).all() and np.isfinite(pos).all() and np.all(np.any(x!=0,axis=1));return x.astype(np.float32),pos
def multi_seq(cms):
 outs=[seq_fast(c) for c in cms];f=np.stack([o[0] for o in outs]);s=np.stack([o[1] for o in outs]);b=s.argmin(axis=0);j=np.arange(len(b));return b,f[b,j],s[b,j]
def stats(res,q,rp,nn,seg=False):
 br,bf,s=res;err=evaluate.match_errors(br,bf,q,rp);med=np.median(err);out={'median_err_m':float(med) if np.isfinite(med) else None,'query_frames':len(q)}
 for tol in (10,25):
  p=nn<=tol;pr=segment_pr(s,err,tol,p) if seg else evaluate.pr_curve(s,err,tol,p)
  out.update({f'positive@{tol}m':int(p.sum()),f'coverage@{tol}m':float(p.mean()),f'acc@{tol}m':float((err[p]<=tol).mean()) if p.any() else None,f'acc_all@{tol}m':float((err<=tol).mean()),f'PR-AUC@{tol}m':pr['auc'],f'R@95P@{tol}m':recall_at(pr,.95),f'R@99P@{tol}m':recall_at(pr,.99)})
 return out,err
def cut(D,P,refs,ranges):
 dd=[];pp=[];bounds=[]
 for r,(a,b) in zip(refs,ranges):
  n=len(P[r]);lo=int(round(a*n));hi=int(round(b*n));dd.append(D[r][lo:hi]);pp.append(P[r][lo:hi]);bounds.append({'reference':r,'start':lo,'stop_exclusive':hi,'full_frames':n,'retained_frames':hi-lo})
 return dd,pp,bounds
def flow_sweep(cms,centres,specs,legacy_centres=None):
 for scale in (1e4,1e3):
  out=[]
  try:
   for eta,er in specs:out.append(mf.link_windowed(cms,30,centres=legacy_centres if eta==.01 and legacy_centres is not None else centres,eta=eta,eta_ref=er,reverse='inf',scale=scale))
   return out,scale
  except ValueError as e:
   if scale==1e3 or not any(v in str(e) for v in ('int32','capacity overflow','lower `scale`')):raise
   print('Capacity overflow: repeating paired fine sweep at scale=1000',flush=True)
def run_case(out,desc,qname,setup,q,rD,rp,bounds,partial,prior=False,extensions=False):
 folder=out/'records'/desc/qname/setup;dest=folder/'complete.json'
 if dest.exists():assert (folder/'frames.npz').is_file();return json.loads(dest.read_text())
 t=time.perf_counter();cms=[mf.cosine_cost(q[0],r) for r in rD];nn=np.min(np.stack([avail(q[1],r) for r in rp]),axis=0);rows=[];tr={'query_pos':q[1],'nearest_m':nn}
 def add(name,res,scale=None,eta=None,er=None,seg=False):
  m,e=stats(res,q[1],rp,nn,seg);row={'descriptor':desc,'query':qname,'setup':setup,'method':name,'eta':eta,'eta_ref':er,'scale':scale,**m};key=str(len(rows));rows.append(row);tr.update({key+'_ref':res[0],key+'_frame':res[1],key+'_score':res[2],key+'_error':e});print(desc,qname,setup,name,round(m['acc@25m'] or 0,5),round(m['R@99P@25m'],5),flush=True)
 add('single-frame',baselines.single_frame(cms));add('SeqSLAM',multi_seq(cms))
 if prior:
  cp=[]
  for c in cms:
   cc=c.copy();J,R=c.shape;diag=np.rint(np.arange(J)*(R-1)/max(1,J-1)).astype(int);cc[np.abs(np.arange(R)[None,:]-diag[:,None])>300]=3.;cp.append(cc)
  add('single-frame + prior',baselines.single_frame(cp));add('SeqSLAM + prior',multi_seq(cp));del cp
 centres=[(retrieval_centres(c,factor=3,k_coarse=100) if partial else mf.coarse_to_fine_centres(c,factor=3,k_coarse=100)) for c in cms]
 legacy_centres=[mf.coarse_to_fine_centres(c,factor=5) for c in cms] if not partial else centres
 specs=[(.1,v) for v in ETAREF]
 if not partial:
  specs=[(.01,v) for v in ETAREF]+specs
  if len(cms)>1:specs.insert(0,(.01,.01))
 rr,scale=flow_sweep(cms,centres,specs,legacy_centres)
 if len(cms)==1:
  for eta in set(e for e,_ in specs):
   same=[r for (e,_),r in zip(specs,rr) if e==eta];assert all(np.array_equal(same[0].best_frame,r.best_frame) and np.array_equal(same[0].best_cost,r.best_cost) for r in same)
 for (eta,er),r in zip(specs,rr):
  name=f'max-flow eta={eta:g}, eta_ref={er:g}';res=(r.best_ref,r.best_frame,r.best_cost);add(name,res,scale,eta,er)
  if extensions and eta==.1:
   s=confidence.confidence_score(r,rp,a=1. if len(rp)>1 else 0.,metric='gps');res=(r.best_ref,r.best_frame,s)
   if len(rp)>1:add(name+' / confidence',res,scale,eta,er)
   add(name+' / segmentation',res,scale,eta,er,True)
 obj={'reference_slices':bounds,'centering':'retrieval-centred' if partial else 'coarse-to-fine proportional','rows':rows,'elapsed_s':time.perf_counter()-t,'scale':scale}
 npz(folder/'frames.npz',**tr);atomic(dest,obj);return obj
def tests():
 rng=np.random.default_rng(24)
 for J,R in [(1,1),(5,9),(20,33),(31,65),(28,103)]:
  for discrete in (False,True):
   c=rng.integers(0,20,(J,R)).astype(np.float32)/20 if discrete else rng.random((J,R),dtype=np.float32);x=baselines.seqslam(c,seq_len=10,v_min=.5,v_max=2.,n_v=20,contrast=False);y=seq_fast(c);assert np.array_equal(x[0],y[0]) and np.allclose(x[1],y[1],rtol=0,atol=1e-13)
 for _ in range(5):
  cms=[rng.random((20,25),dtype=np.float32) for i in range(2)];cen=[retrieval_centres(c) for c in cms];r=mf.link_windowed(cms,30,eta=.1,eta_ref=0,centres=cen);ind=[mf.link_windowed([c],30,eta=.1,eta_ref=0,centres=[z]) for c,z in zip(cms,cen)];assert np.array_equal(r.ref_frame,np.stack([i.best_frame for i in ind]))
 print('10 SeqSLAM parity and 5 eta_ref=0 independence tests passed',flush=True)
