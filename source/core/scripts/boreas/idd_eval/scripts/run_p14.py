"""P1.4: frozen MFVL partial routes and night diagnostics. No images fetched."""
import os,sys,csv,json,hashlib,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
from numba import set_num_threads
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from p13_helpers import load,seqslam_fast,warmup,pos_masks,QUERIES,DESCS,REFS
from mfvl import maxflow_linker as mf,baselines,evaluate
REF=REFS[0]; FRACTIONS=(.3,.5,.7); SEEDS=range(5)
METHODS=['single-frame','SeqSLAM','max-flow','max-flow, retrieval-centred']
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atomic(p,obj):
 p.parent.mkdir(exist_ok=True,parents=True); t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False));os.replace(t,p)
def csvwrite(p,rows):
 p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix(p.suffix+'.tmp')
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 os.replace(tmp,p)
def verify(data):
 for manifest,base in [('input_manifest.json',data),('source_manifest.json',ROOT)]:
  for n,h in json.loads((ROOT/manifest).read_text()).items():
   p=base/n
   if not p.exists() and n.endswith('.npy'):p=p.with_suffix('.npy.bin')
   assert sha(p)==h,(p,'hash mismatch')
 print('20 input and 5 MFVL source hashes verified',flush=True)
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
def flow(cm,variant=False):
 c=(retrieval_centres if variant else mf.coarse_to_fine_centres)(cm)
 r=mf.link_windowed([cm],30,centres=[c],eta=.1,reverse='inf')
 return r.best_ref,r.best_frame,r.best_cost

def pieces(n):
 for f in FRACTIONS:
  k=int(round(f*n))
  for seed in SEEDS:
   a=int(np.random.default_rng(seed).integers(0,n-k+1));yield f,seed,a,a+k

def finite(v):return float(v) if np.isfinite(v) else None

def score25(res,qp,rp,pos):
 err=evaluate.match_errors(res[0],res[1],qp,[rp]);pr=evaluate.pr_curve(res[2],err,25,pos)
 return {'acc@25m':float((err[pos]<=25).mean()),'R@99P@25m':float(pr['recall'][pr['precision']>=.99].max()) if (pr['precision']>=.99).any() else 0.,'positive25':int(pos.sum()),'frames':len(qp),'rejected':int((res[1]<0).sum())},err

def partial_job(args):
 data,out,desc,q,threads=args;data=Path(data);out=Path(out);set_num_threads(threads)
 with threadpool_limits(limits=threads):
  X,rp,_=load(data,REF,desc);Q,qp,_=load(data,QUERIES[q],desc)
  cm=mf.cosine_cost(Q,X);positive=pos_masks(qp,rp)[25];sf=baselines.single_frame([cm]);ss=seqslam_fast(cm)
  for f,seed,a,b in pieces(len(Q)):
   p=out/'pieces'/desc/q/f'{f:.1f}_{seed}.json'
   if p.exists():continue
   C=cm[a:b];l=min(9,b-a);boundary=seqslam_fast(C[:l]);sr=tuple(np.concatenate([u,v[a+l:b]]) for u,v in zip(boundary,ss))
   # SeqSLAM uses only current and previous nine rows; fresh boundary, no outside-piece history.
   results=[tuple(v[a:b] for v in sf),sr,flow(C),flow(C,True)];rec=[]
   for method,r in zip(METHODS,results):
    row,err=score25(r,qp[a:b],rp,positive[a:b]);rec.append({'descriptor':desc,'query':q,'fraction':f,'seed':seed,'start':a,'stop_exclusive':b,'method':method,**row})
   atomic(p,rec);print(desc,q,f,seed,'done',flush=True)

def night(data,out,desc):
 X,rp,ru=load(data,REF,desc);Q,qp,utm=load(data,QUERIES['night'],desc)
 with (data/f"{QUERIES['night']}_poses.csv").open() as f: rows=list(csv.DictReader(f))
 t=np.array([int(r['timestamp']) for r in rows]);secs=(t-t[0])/1e6;speed=np.array([float(r['speed_mps']) for r in rows]);delta=np.diff(utm,axis=0);dist=np.r_[0,np.cumsum(np.linalg.norm(delta,axis=1))]
 # Course over ground from successive UTM positions; no orientation fields in delivered poses.
 heading=np.r_[np.nan,np.arctan2(delta[:,0],delta[:,1])]; unwrapped=np.unwrap(heading[1:]);past=np.interp(secs-2,secs[1:],unwrapped);change=np.r_[np.nan,np.abs(np.angle(np.exp(1j*(unwrapped-past[1:]))))*180/np.pi];change[secs-2<secs[1]]=np.nan
 cm=mf.cosine_cost(Q,X);r=flow(cm);point,err=score25(r,qp,rp,pos_masks(qp,rp)[25]);best=cm.argmin(axis=1);bestcost=cm[np.arange(len(cm)),best];second=np.empty(len(cm));rival=np.empty(len(cm),int)
 for i,m in enumerate(best):
  d=evaluate.haversine(rp[m,0],rp[m,1],rp[:,0],rp[:,1]);eligible=d>=25;assert eligible.any();rival[i]=np.argmin(np.where(eligible,cm[i],np.inf));second[i]=cm[i,rival[i]]
 margin=second-bestcost;failure=err>25;rr=[]
 for j in range(len(t)):
  rr.append(dict(descriptor=desc,frame=j,timestamp_us=int(t[j]),along_route_m=float(dist[j]),speed_mps=float(speed[j]),heading_change_2s_deg=finite(change[j]),matched_reference_frame=int(r[1][j]),error_m=finite(err[j]),rejected=bool(r[1][j]<0),failure=bool(failure[j]),chosen_match_cost=float(r[2][j]),single_frame_best_index=int(best[j]),single_frame_best_cost=float(bestcost[j]),single_frame_rival_index=int(rival[j]),single_frame_rival_cost=float(second[j]),single_frame_cost_margin=float(margin[j])))
 csvwrite(out/f'night_{desc}_frames.csv',rr)
 starts=np.flatnonzero(failure & ~np.r_[False,failure[:-1]]);ends=np.flatnonzero(failure & ~np.r_[failure[1:],False]);runs=[]
 for a,b in zip(starts,ends):
  sl=slice(a,b+1);runs.append(dict(descriptor=desc,start_frame=int(a),end_frame=int(b),frames=int(b-a+1),start_route_m=float(dist[a]),end_route_m=float(dist[b]),length_m=float(dist[b]-dist[a]),duration_s=float(secs[b]-secs[a]),median_error_m=finite(np.median(err[sl])),max_error_m=finite(np.max(err[sl])),rejected=int((r[1][sl]<0).sum())))
 csvwrite(out/f'night_{desc}_runs.csv',runs)
 def stat(a,mask):return {'median':finite(np.nanmedian(a[mask])),'mean':finite(np.nanmean(a[mask]))}
 summary={'descriptor':desc,**point,'failure_frames':int(failure.sum()),'failure_runs':len(runs),'route_length_m':float(dist[-1]),'longest_run':max(runs,key=lambda x:x['frames']),'comparisons':{k:{'failure':stat(v,failure),'success':stat(v,~failure)} for k,v in [('speed_mps',speed),('heading_change_2s_deg',change),('chosen_match_cost',r[2]),('single_frame_cost_margin',margin)]}}
 atomic(out/f'night_{desc}_summary.json',summary);return summary

def main():
 a=argparse.ArgumentParser();a.add_argument('data',type=Path);a.add_argument('--out',type=Path,default=ROOT/'results/boreas');a.add_argument('--workers',type=int,default=2);a.add_argument('--threads',type=int,default=1);a.add_argument('--part',choices=['all','night','partial'],default='all');args=a.parse_args();args.out.mkdir(parents=True,exist_ok=True);verify(args.data)
 set_num_threads(args.threads)
 with threadpool_limits(limits=args.threads):
  warmup()
  if args.part in ('all','night'):
   for desc in ('resnet101','hog'):print(json.dumps(night(args.data,args.out,desc)),flush=True)
 if args.part in ('all','partial'):
  import multiprocessing as mp
  jobs=[(str(args.data),str(args.out),d,q,args.threads) for d in DESCS for q in QUERIES]
  with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:list(pool.map(partial_job,jobs))
 from summarize_p14 import summarize
 summarize(args.out)
if __name__=='__main__':main()
