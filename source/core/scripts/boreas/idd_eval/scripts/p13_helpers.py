"""P1.3 frozen MFVL. Run: python scripts/run_boreas.py DATA DESC single --reference SID."""
import argparse,csv,json,os,sys,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from numba import njit,prange,set_num_threads
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mfvl import baselines,evaluate
from mfvl.maxflow_linker import cosine_cost,coarse_to_fine_centres,link_windowed
from run_boreas_original import score as original_score, recall_at
REFS=['boreas-2021-04-08-12-44','boreas-2021-06-17-17-52','boreas-2021-09-02-11-42']
QUERIES={'night':'boreas-2021-09-14-20-00','rain':'boreas-2021-04-29-15-55','snow':'boreas-2021-01-26-11-22','seasonal':'boreas-2021-10-15-12-35'}
DESCS=['mixvpr','resnet101','hog']; METHODS=['single-frame','SeqSLAM','single-frame + prior','SeqSLAM + prior','max-flow eta=0.01','max-flow eta=0.1']; SEED=20261127
SS=dict(seq_len=10,v_min=.5,v_max=2.,n_v=20,contrast=False)
CPUSET=sorted(os.sched_getaffinity(0)); ALL=len(CPUSET)
OUT=Path(os.environ.get('P13_OUT', str(ROOT/'results/boreas')))
def atomic(p,obj):
 p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False));os.replace(t,p)
def load(data,sid,desc):
 p=data/f'{sid}_{desc}.npy';p=p if p.exists() else p.with_suffix('.npy.bin')
 X=np.load(p,allow_pickle=False).astype(np.float32)
 with (data/f'{sid}_poses.csv').open() as f: rows=list(csv.DictReader(f))
 pos=np.array([[float(r['latitude']),float(r['longitude'])] for r in rows]);utm=np.array([[float(r['easting']),float(r['northing'])] for r in rows]);assert len(X)==len(pos) and np.isfinite(X).all();return X,pos,utm

def prior(cm):
 J,R=cm.shape; centre=np.rint(np.arange(J)*(R-1)/max(1,J-1)).astype(int)
 for j,m in enumerate(centre):
  cm[j,:max(0,m-300)]=3.;cm[j,min(R,m+301):]=3.
 return cm

@njit(parallel=True,cache=True)
def _seq(D,rr):
 J,R=D.shape; frames=np.zeros(J,np.int64); scores=np.empty(J,np.float64)
 for j in prange(J):
  best=np.inf; bestm=0; first=max(0,9-j)
  local=np.full(R,np.inf); sums=np.empty(R,np.float64); counts=np.empty(R,np.int64)
  for v in range(rr.shape[0]):
   sums[:]=0.;counts[:]=0
   for k in range(first,10):
    for m in range(R):
     r=rr[v,k,m]
     if r>=0 and r<R:
      sums[m]+=D[j+k-9,r];counts[m]+=1
   for m in range(R):
    if counts[m] and sums[m]/counts[m]<local[m]:local[m]=sums[m]/counts[m]
  for m in range(R):
   if local[m]<best:best=local[m];bestm=m
  frames[j]=bestm;scores[j]=best
 return frames,scores

def seqslam_fast(cm):
 rr=np.rint(np.arange(cm.shape[1])[None,None,:]+np.linspace(.5,2.,20)[:,None,None]*np.arange(-9,1)[None,:,None]).astype(np.int64)
 f,s=_seq(cm,rr);return np.zeros(len(f),dtype=np.int64),f,s

def warmup():
 x=np.random.default_rng(1).random((14,31),dtype=np.float32);a=baselines.seqslam_multi([x],**SS);b=seqslam_fast(x)
 assert np.array_equal(a[1],b[1]) and np.allclose(a[2],b[2],atol=1e-14,rtol=0)

def match(q,refs,method):
 cms=[cosine_cost(q,r) for r in refs]
 if method.endswith('+ prior'):cms=[prior(c) for c in cms]
 if method.startswith('single-frame'):return baselines.single_frame(cms),cms[0]
 if method.startswith('SeqSLAM'):return seqslam_fast(cms[0]),None
 eta=.01 if method.endswith('0.01') else .1
 cen=[coarse_to_fine_centres(c,factor=5) for c in cms]
 r=link_windowed(cms,30,eta=eta,centres=cen,reverse='inf');return (r.best_ref,r.best_frame,r.best_cost),None

def timed(q,refs,method,cores):
 os.sched_setaffinity(0,CPUSET[:cores]);set_num_threads(cores)
 try:
  with threadpool_limits(limits=cores):
   start=time.perf_counter();res,cm=match(q,refs,method);sec=time.perf_counter()-start
 finally:os.sched_setaffinity(0,CPUSET)
 return res,cm,sec

def sphere(p):
 lat,lon=np.radians(p).T;return np.column_stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
def pos_masks(qp,rp):
 nearest=cKDTree(sphere(rp)).query(sphere(qp))[1];d=evaluate.haversine(qp[:,0],qp[:,1],rp[nearest,0],rp[nearest,1]);return {10:d<=10,25:d<=25}
def metrics(res,qp,rp,pos):
 err=evaluate.match_errors(*res[:2],qp,[rp]); row={'median_err_m':float(np.median(err))}
 for tol in (10,25):
  pr=evaluate.pr_curve(res[2],err,tol,pos[tol]);row.update({f'acc@{tol}m':float((err[pos[tol]]<=tol).mean()),f'PR-AUC@{tol}m':pr['auc'],f'R@95P@{tol}m':recall_at(pr,.95),f'R@99P@{tol}m':recall_at(pr,.99)})
 return row,err

def recall5(cm,qp,rp,pos):
 top=np.empty((len(qp),5),int)
 for j,row in enumerate(cm):
  ii=np.argpartition(row,4)[:5];threshold=row[ii].max();lower=np.flatnonzero(row<threshold);equal=np.flatnonzero(row==threshold);top[j]=np.r_[lower,equal[:5-len(lower)]]
 d=evaluate.haversine(qp[:,0,None],qp[:,1,None],rp[top,0],rp[top,1]);return float((d[pos]<=25).any(axis=1).mean())

def segment_ids(utm):return np.floor(np.r_[0,np.cumsum(np.linalg.norm(np.diff(utm,axis=0),axis=1))]/500).astype(int)
@njit(cache=True)
def _boot(s,correct,positive,seg,draws):
 n=len(s);B=draws.shape[0];out=np.zeros((B,2)); cum=np.empty(n,np.int64);tp=np.empty(n,np.int64)
 for b in range(B):
  total=0;good=0;denom=0;ac=0
  for i in range(n):
   w=draws[b,seg[i]];total+=w;good+=w*correct[i];denom+=w*positive[i];ac+=w*(correct[i] and positive[i]);cum[i]=total;tp[i]=good
  if denom==0:out[b,:]=np.nan;continue
  out[b,0]=ac/denom;maxr=0.
  for k in range(200):
   rank=(total-1)*(k/199.);lo=int(np.floor(rank));hi=int(np.ceil(rank));a=np.searchsorted(cum,lo+1);z=np.searchsorted(cum,hi+1);frac=rank-lo
   threshold=s[a]+(s[z]-s[a])*frac if frac<.5 else s[z]-(s[z]-s[a])*(1-frac)
   j=np.searchsorted(s,threshold,side='right')-1
   if j>=0 and cum[j]>0 and tp[j]/cum[j]>=.99:maxr=max(maxr,tp[j]/denom)
  out[b,1]=maxr
 return out

def bootstrap(s,err,pos,utm):
 assert np.isfinite(s).all(); seg=segment_ids(utm);_,seg=np.unique(seg,return_inverse=True);n=seg.max()+1
 draws=np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=1000);o=np.argsort(s,kind='stable');b=_boot(np.asarray(s,dtype=float)[o],(err<=25)[o],pos[o],seg[o],draws)
 lo,hi=np.nanpercentile(b,[2.5,97.5],axis=0);return {'segments':int(n),'route_length_m':float(np.linalg.norm(np.diff(utm,axis=0),axis=1).sum()),'replicates':1000,'acc25_lo':lo[0],'acc25_hi':hi[0],'r99p25_lo':lo[1],'r99p25_hi':hi[1]}

def run(data,desc,ref,queries=QUERIES,methods=METHODS,core_modes=None):
 core_modes=core_modes or [1,ALL]; X,rp,_=load(data,ref,desc);stem=f'{ref}_{desc}_single';folder=OUT/'records'/stem;folder.mkdir(parents=True,exist_ok=True);out={}
 for q in queries:
  Q,qp,utm=load(data,QUERIES[q],desc);pos=pos_masks(qp,rp);out[q]={}
  for method in methods:
   slug=METHODS.index(method);p=folder/f'{q}_{slug}.json'
   framefile=folder/f'{q}_{slug}.npz';record=json.loads(p.read_text()) if p.exists() else None
   if record is not None:
    assert framefile.is_file(), 'Missing per-frame checkpoint';times=record['runtime'];done=[int(c) for c in times if c.isdigit()]
    if all(c in done for c in core_modes):out[q][method]=record['metrics'];continue
    with np.load(framefile,allow_pickle=False) as z:oldframe=z['best_frame'].copy()
    canonical=record.get('metrics_cores',1 if '1' in times else done[0]);res=None;cm=None
   else:times={};done=[];oldframe=None;canonical=None;res=None;cm=None
   for cores in core_modes:
    if cores in done:continue
    r,c,t=timed(Q,[X],method,cores);times[str(cores)]=t
    if oldframe is not None:times['frame_agreement']=float(np.mean(oldframe==r[1]))
    if canonical is None or cores==1:
     res=r;cm=c;canonical=cores;oldframe=r[1]
    else:del r,c
   if res is not None:
    row,err=metrics(res,qp,rp,pos);row['Recall@1@25m']=row['acc@25m'];row['Recall@5@25m']=recall5(cm,qp,rp,pos[25]) if cm is not None else None;del cm
    ci=bootstrap(res[2],err,pos[25],utm);tmp=framefile.with_suffix('.npz.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,best_ref=res[0],best_frame=res[1],cost=res[2],err=err,positive25=pos[25],segment=segment_ids(utm))
    os.replace(tmp,framefile)
   else:row=record['metrics'];ci=record['ci']
   atomic(p,{'reference':ref,'descriptor':desc,'query':q,'method':method,'metrics':row,'ci':ci,'runtime':times,'metrics_cores':canonical});out[q][method]=row
   print(ref,desc,q,method,round(row['acc@25m'],4),times,flush=True)
  atomic(OUT/f'{stem}.json',out)
 return out

def main():
 a=argparse.ArgumentParser();a.add_argument('data',type=Path);a.add_argument('desc',choices=DESCS+['all']);a.add_argument('setup',choices=['single']);a.add_argument('--reference',default=REFS[0],choices=REFS+['all']);a.add_argument('--queries',nargs='+',choices=list(QUERIES),default=list(QUERIES));a.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS);a.add_argument('--cores',choices=['both','one','all'],default='both');args=a.parse_args();warmup()
 for ref in REFS if args.reference=='all' else [args.reference]:
  for desc in DESCS if args.desc=='all' else [args.desc]:run(args.data,desc,ref,args.queries,args.methods,{'both':[1,ALL],'one':[1],'all':[ALL]}[args.cores])
if __name__=='__main__':main()
