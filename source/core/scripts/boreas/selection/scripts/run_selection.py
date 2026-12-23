"""P2.2, frozen MFVL. Run: python scripts/run_selection.py DATA --cores 4"""
import argparse,csv,gc,hashlib,json,os,platform,sys,time,types
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from numba import njit,prange,set_num_threads
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mfvl import baselines,confidence,evaluate,maxflow_linker as mf
from run_boreas_original import recall_at
DESCS=['megaloc','mixvpr','resnet101','hog']; DIMS={'mixvpr':4096,'resnet101':2048,'hog':1024,'megaloc':8448}
POOL=list(csv.DictReader((ROOT/'pool_source.csv').open())); IDS=[r['sequence'] for r in POOL]; REF=IDS[0]
QUERIES=dict(zip(['night','rain','snow','seasonal','new_night_proxy','new_snow'],[IDS[i] for i in (1,2,3,4,7,9)]))
def label(tags):
 t=set(x.strip() for x in tags.split(','))
 for tag,cls in [('Night','night'),('Dusk','dusk'),('Snow','snow'),('Snowing','snow'),('Rain','rain'),('Sun','day-clear')]:
  if tag in t:return cls
 if t & {'Clouds','Overcast'}:return 'day-overcast'
 raise ValueError(tags)
LABELS={r['sequence']:label(r['tags']) for r in POOL}
STRATEGIES=['S1 All','S2 Good-condition','S3 Condition-matched','S4 top-1','S4 top-2','S4 top-3','S4 top-5','S5 Single fixed reference']
METHODS=STRATEGIES+[f'{s} / {m}' for s in STRATEGIES[:2] for m in ('single-frame','SeqSLAM')]
SS=dict(seq_len=10,v_min=.5,v_max=2.,n_v=20,contrast=False)
# Overflow-only repair. A cut at one common shift crosses only forward shift edges.
# Its capacity + 1 is a valid infinity bound, so finite capacities/objective are unchanged.
SRC=(ROOT/'mfvl/maxflow_linker.py').read_text()
OLD='    if big >= 2**31:\n        raise ValueError("graph too large for int32 capacities; lower `scale` or use windows")'
NEW='    if big >= 2**31:\n        big = int(csh_int.sum(axis=(0, 1)).min()) + 1\n        if big >= 2**31:\n            raise ValueError("known feasible cut exceeds int32 capacity")\n        _overflow_events.append(big)'
assert SRC.count(OLD)==1
def safe_module(name,replacement):
 mod=types.ModuleType(name);sys.modules[name]=mod;mod.__dict__['_overflow_events']=[]
 exec(compile(SRC.replace(OLD,replacement),name,'exec'),mod.__dict__);return mod
SAFE=safe_module('mfvl._p22_safe_linker',NEW)
def atomic(p,obj):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False));os.replace(t,p)
def npz(p,**kw):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.npz.tmp')
 with t.open('wb') as f:np.savez_compressed(f,**kw)
 os.replace(t,p)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(data):
 for f,h in json.loads((ROOT/'input_manifest.json').read_text()).items():assert sha(data/f)==h,f
 for f,h in json.loads((ROOT/'source_manifest.json').read_text()).items():assert sha(ROOT/f)==h,f
 print('48 immutable pool input hashes and 8 source hashes verified',flush=True)
def read_poses(data):
 pos={}
 for r in POOL:
  sid=r['sequence'];rows=list(csv.DictReader((data/f'{sid}_poses.csv').open()));assert len(rows)==int(r['retained_frames'])
  pos[sid]=np.array([[float(x['latitude']),float(x['longitude'])] for x in rows]);assert np.isfinite(pos[sid]).all()
 return pos
def load(data,desc,pos):
 D={}
 for sid in IDS:
  x=np.load(data/f'{sid}_{desc}.npy',allow_pickle=False);assert x.shape==(len(pos[sid]),DIMS[desc]) and x.dtype==np.float16
  D[sid]=x.astype(np.float32);assert np.isfinite(D[sid]).all()
 return D
@njit(parallel=True,cache=True)
def _seq(D,rr):
 J,R=D.shape;frames=np.zeros(J,np.int64);scores=np.empty(J,np.float64)
 for j in prange(J):
  best=np.inf;bestm=0;first=max(0,9-j);local=np.full(R,np.inf);sums=np.empty(R,np.float64);counts=np.empty(R,np.int64)
  for v in range(rr.shape[0]):
   sums[:]=0.;counts[:]=0
   for k in range(first,10):
    for m in range(R):
     r=rr[v,k,m]
     if r>=0 and r<R:sums[m]+=D[j+k-9,r];counts[m]+=1
   for m in range(R):
    if counts[m] and sums[m]/counts[m]<local[m]:local[m]=sums[m]/counts[m]
  for m in range(R):
   if local[m]<best:best=local[m];bestm=m
  frames[j]=bestm;scores[j]=best
 return frames,scores
def seq_fast(cm):
 rr=np.rint(np.arange(cm.shape[1])[None,None,:]+np.linspace(.5,2.,20)[:,None,None]*np.arange(-9,1)[None,:,None]).astype(np.int64)
 return _seq(cm,rr)
@njit(cache=True)
def _segment(score,tau,lam):
 J=len(score);back=np.zeros((2,J),np.int8);c0=tau;c1=score[0]
 for j in range(1,J):
  a=c0;b=c1
  if a<=b+lam:back[0,j]=0;c0=a+tau
  else:back[0,j]=1;c0=b+lam+tau
  if b<=a+lam:back[1,j]=1;c1=b+score[j]
  else:back[1,j]=0;c1=a+lam+score[j]
 lab=np.zeros(J,np.int8);lab[-1]=0 if c0<=c1 else 1
 for j in range(J-1,0,-1):lab[j-1]=back[lab[j],j]
 return lab.astype(np.bool_)
def segment_fast(score,tau,lam):return _segment(np.asarray(score,dtype=np.float64),float(tau),float(lam))
ORIG_SEG=confidence.segment_no_match
def segment_pr(s,err,tol,p):
 confidence.segment_no_match=segment_fast
 try:return confidence.pr_from_segmentation(s,err,tol,p,lam=.5)
 finally:confidence.segment_no_match=ORIG_SEG
def sphere(p):
 lat,lon=np.radians(p).T;return np.column_stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
def avail(q,p):
 i=cKDTree(sphere(p)).query(sphere(q))[1];return evaluate.haversine(q[:,0],q[:,1],p[i,0],p[i,1])
def stats(bref,bframe,s,qpos,rpos,near):
 err=evaluate.match_errors(bref,bframe,qpos,rpos);row={'median_err_m':float(np.median(err)) if np.isfinite(np.median(err)) else None}
 for tol in (10,25):
  pos=near<=tol;pr=evaluate.pr_curve(s,err,tol,pos)
  row.update({f'acc@{tol}m':float((err[pos]<=tol).mean()) if pos.any() else None,f'positive@{tol}m':int(pos.sum()),f'PR-AUC@{tol}m':pr['auc'],f'R@95P@{tol}m':recall_at(pr,.95),f'R@99P@{tol}m':recall_at(pr,.99)})
  if tol==25:
   sg=segment_pr(s,err,25,pos);row.update({'seg_R@95P@25m':recall_at(sg,.95),'seg_R@99P@25m':recall_at(sg,.99),'seg_PR-AUC@25m':sg['auc']})
 return row,err
def selections(q,rank):
 cand=[i for i in IDS if i!=q];good=[i for i in cand if LABELS[i] in ('day-clear','day-overcast')];match=[i for i in cand if LABELS[i]==LABELS[q]]
 if len(match)<2:match=list(dict.fromkeys(match+[i for i in rank if LABELS[i]=='day-clear'][:2]))
 sel=[cand,good,match]+[rank[:k] for k in (1,2,3,5)]+[[REF]]
 return {s:[i for i in IDS if i in a] for s,a in zip(STRATEGIES,sel)}
def tests():
 rng=np.random.default_rng(227)
 for J,R in [(1,1),(3,8),(12,14),(29,97),(17,707)]:
  for disc in (True,False):
   c=rng.integers(0,20,(J,R)).astype(np.float32)/20 if disc else rng.random((J,R),dtype=np.float32)
   a=baselines.seqslam(c,**SS);b=seq_fast(c);assert np.array_equal(a[0],b[0]) and np.allclose(a[1],b[1],rtol=0,atol=1e-13)
 for size in (1,2,30,127):
  for discrete in (True,False):
   s=rng.integers(0,5,size).astype(float)/4 if discrete else rng.random(size)
   for tau in np.quantile(s,np.linspace(0,1,11)):assert np.array_equal(ORIG_SEG(s,tau,.5),segment_fast(s,tau,.5))
 testmod=safe_module('mfvl._p22_test_bound',NEW.replace('if big >= 2**31:', 'if True:',1))
 for _ in range(12):
  cms=[rng.random((13,27),dtype=np.float32) for i in range(3)];cen=[np.arange(13)]*3
  a=mf.link(cms,4,centres=cen,eta=.1);b=testmod.link(cms,4,centres=cen,eta=.1);assert np.array_equal(a.ref_frame,b.ref_frame) and a.flow_value==b.flow_value
 cms=[np.full((300,361),.9,np.float32) for _ in range(11)];cen=[np.arange(300)+30]*11
 try:mf.link(cms,30,centres=cen,eta=.1);raise AssertionError('overflow not triggered')
 except ValueError as e:assert 'int32' in str(e)
 b=SAFE.link(cms,30,centres=cen,eta=.1);assert b.ref_frame.shape==(11,300) and np.isfinite(b.best_cost).all() and len(SAFE._overflow_events)>=1
 SAFE._overflow_events.clear()
 print('Tests: 10 SeqSLAM, 88 segmentation, 12 graph parity and 11-reference overflow guard passed',flush=True)
def run_query(out,desc,qn,D,P):
 q=QUERIES[qn];cand=[i for i in IDS if i!=q];folder=out/'records'/desc/qn;folder.mkdir(parents=True,exist_ok=True)
 if (folder/'complete.json').exists():return
 cms={};cen={};rank_rows={};single={};ss={};sf={};near={}
 for sid in cand:
  t=time.perf_counter();cm=mf.cosine_cost(D[q],D[sid]);tc=time.perf_counter()-t;cms[sid]=cm
  t=time.perf_counter();c=mf.coarse_to_fine_centres(cm,factor=3,k_coarse=100);cc=time.perf_counter()-t;cen[sid]=c
  p=folder/(sid+'_rank.npz');j=folder/(sid+'_rank.json')
  if j.exists() and p.exists():
   rank_rows[sid]=json.loads(j.read_text())
   with np.load(p) as z:single[sid]=(z['frame'],z['cost'])
  else:
   t=time.perf_counter();r=mf.link_windowed([cm],30,eta=.1,centres=[c],reverse='inf');tf=time.perf_counter()-t
   single[sid]=(r.best_frame,r.best_cost);rank_rows[sid]={'sequence':sid,'median_best_cost':float(np.median(r.best_cost)),'cost_s':tc,'coarse_s':cc,'fine_s':tf,'total_s':tc+cc+tf};npz(p,frame=r.best_frame,cost=r.best_cost);atomic(j,rank_rows[sid])
  near[sid]=avail(P[q],P[sid]);print(desc,qn,'rank',sid,round(rank_rows[sid]['median_best_cost'],6),flush=True)
 t=time.perf_counter();rank=sorted(cand,key=lambda i:(rank_rows[i]['median_best_cost'],i));sort_s=time.perf_counter()-t
 sel=selections(q,rank);atomic(folder/'ranking.json',{'query':q,'ranked_candidates':[rank_rows[i] for i in rank],'ranking_s':sum(r['total_s'] for r in rank_rows.values())+sort_s,'sorting_s':sort_s,'selected':sel,'class':LABELS[q]})
 cache={}
 for s,refs in sel.items():
  idx=METHODS.index(s);js=folder/f'{idx:02}.json';pz=folder/f'{idx:02}.npz'
  if js.exists() and pz.exists():continue
  rp=[P[i] for i in refs];nn=np.min(np.stack([near[i] for i in refs]),axis=0);t=time.perf_counter();start_over=len(SAFE._overflow_events);a=1. if len(refs)>1 else 0.;key=tuple(refs)
  if len(refs)==1:
   f,c=single[refs[0]];r=mf.LinkResult(f[None,:],c[None,:],np.zeros(len(f),np.int64),f,c);reused='single-candidate ranking'
  elif key in cache:r=cache[key];reused='identical ordered reference set'
  else:r=SAFE.link_windowed([cms[i] for i in refs],30,eta=.1,centres=[cen[i] for i in refs],reverse='inf');cache[key]=r;reused=None
  match_s=time.perf_counter()-t;score=confidence.confidence_score(r,rp,a=a,metric='gps');row,err=stats(r.best_ref,r.best_frame,score,P[q],rp,nn)
  npz(pz,best_ref=r.best_ref,best_frame=r.best_frame,best_cost=r.best_cost,ref_frame=r.ref_frame,ref_cost=r.ref_cost,confidence=score,error_m=err,nearest_m=nn)
  atomic(js,{'descriptor':desc,'query':qn,'query_id':q,'strategy':s,'method':'max-flow','references':refs,'a':a,'metrics':row,'fine_match_s_excluding_cached_cost_and_coarse':match_s,'reused':reused,'overflow_windows':len(SAFE._overflow_events)-start_over});print(desc,qn,s,row['acc@25m'],flush=True)
 for sid in cand:
  cm=cms[sid];sf[sid]=(cm.argmin(axis=1),cm.min(axis=1));p=folder/(sid+'_seqslam.npz')
  if p.exists():
   with np.load(p) as z:ss[sid]=(z['frame'],z['cost'])
  else:ss[sid]=seq_fast(cm);npz(p,frame=ss[sid][0],cost=ss[sid][1]);print(desc,qn,'SeqSLAM pair',sid,flush=True)
 for s in STRATEGIES[:2]:
  refs=sel[s];rp=[P[i] for i in refs];nn=np.min(np.stack([near[i] for i in refs]),axis=0)
  for name,vals in [('single-frame',sf),('SeqSLAM',ss)]:
   method=f'{s} / {name}';idx=METHODS.index(method);js=folder/f'{idx:02}.json';pz=folder/f'{idx:02}.npz'
   if js.exists() and pz.exists():continue
   frames=np.stack([vals[i][0] for i in refs]);scores=np.stack([vals[i][1] for i in refs]);b=scores.argmin(axis=0);j=np.arange(len(b));f=frames[b,j];c=scores[b,j];row,err=stats(b,f,c,P[q],rp,nn);npz(pz,best_ref=b,best_frame=f,best_cost=c,confidence=c,error_m=err,nearest_m=nn)
   atomic(js,{'descriptor':desc,'query':qn,'query_id':q,'strategy':method,'method':name,'references':refs,'a':None,'metrics':row});print(desc,qn,method,row['acc@25m'],flush=True)
 atomic(folder/'complete.json',{'records':12,'rankings':11});del cms,cen,cache;gc.collect()
def summarize(out):
 rows=[];rankings=[]
 for d in DESCS:
  data={}
  for q in QUERIES:
   fol=out/'records'/d/q;data[q]={}
   for i,m in enumerate(METHODS):
    p=fol/f'{i:02}.json'
    if p.exists():
     r=json.loads(p.read_text());data[q][m]=r;rows.append(r)
   if (fol/'ranking.json').exists():
    r=json.loads((fol/'ranking.json').read_text());data[q]['ranking']=r
    for j,c in enumerate(r['ranked_candidates']):rankings.append(dict(descriptor=d,query=q,rank=j+1,ranking_s=r['ranking_s'],**c))
  atomic(out/f'selection_{d}.json',data)
 def csvwrite(p,rr):
  if not rr:return
  fields=list(dict.fromkeys(k for r in rr for k in r));w=csv.DictWriter(p.open('w',newline=''),fieldnames=fields);w.writeheader();w.writerows(rr)
 csvwrite(out/'metrics.csv',[{**{k:v for k,v in r.items() if k!='metrics'},'references':';'.join(r['references']),**r['metrics']} for r in rows]);csvwrite(out/'ranking.csv',rankings)
 tables=[]
 for d in DESCS:
  for metric in ('acc@10m','acc@25m','R@95P@25m','R@99P@25m','seg_R@95P@25m','seg_R@99P@25m','median_err_m'):
   for m in METHODS:
    vals={r['query']:r['metrics'][metric] for r in rows if r['descriptor']==d and r['strategy']==m};v=[vals.get(q) for q in QUERIES];tables.append(dict(descriptor=d,metric=metric,strategy=m,**dict(zip(QUERIES,v)),mean=float(np.mean(v)) if all(x is not None for x in v) else None,completed=sum(q in vals for q in QUERIES)))
 csvwrite(out/'summary.csv',tables)
 atomic(out/'completion.json',{'evaluations':len(rows),'expected_evaluations':288,'rankings':len(rankings),'expected_rankings':264,'completed_query_descriptor_blocks':sum((out/'records'/d/q/'complete.json').exists() for d in DESCS for q in QUERIES),'expected_blocks':24})
 return rows,tables
def main():
 ap=argparse.ArgumentParser();ap.add_argument('data',type=Path);ap.add_argument('--out',type=Path,default=ROOT/'results/boreas');ap.add_argument('--desc',choices=DESCS+['all'],default='all');ap.add_argument('--cores',type=int,default=4);ap.add_argument('--queries',nargs='+',choices=list(QUERIES),default=list(QUERIES));ap.add_argument('--tests-only',action='store_true');ap.add_argument('--summarize-only',action='store_true');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 if args.summarize_only:summarize(args.out);return
 set_num_threads(args.cores)
 with threadpool_limits(limits=args.cores):
  tests();verify(args.data)
  if args.tests_only:return
  env={'cpu':next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),platform.processor()),'cores':args.cores,'numpy':np.__version__,'python':platform.python_version(),'scipy':__import__('scipy').__version__,'numba':__import__('numba').__version__,'cpu_quota':Path('/sys/fs/cgroup/cpu.max').read_text().strip() if Path('/sys/fs/cgroup/cpu.max').exists() else None}
  ep=args.out/'environment.json'
  if ep.exists():assert json.loads(ep.read_text())==env,'runtime environment changed; use a new output folder'
  else:atomic(ep,env)
  pos=read_poses(args.data);atomic(args.out/'pool_labels.json',{'labels':LABELS,'queries':QUERIES,'pool_order':IDS,'proxy_note':'April evening and November low-sun are not night/dusk verified. Tag-based labels used.'})
  for d in (DESCS if args.desc=='all' else [args.desc]):
   D=load(args.data,d,pos)
   for q in args.queries:run_query(args.out,d,q,D,pos);summarize(args.out)
   del D;gc.collect()
 summarize(args.out)
if __name__=='__main__':main()
