"""Fresh four-descriptor P3.2 run, historical rows used only for spot checks."""
import run_boreas as b
from bonn_single import viterbi
import numpy as np, csv, json, zipfile, time, sys, hashlib, platform, os
from pathlib import Path
from threadpoolctl import threadpool_limits
from numba import set_num_threads
from mfvl import baselines
from mfvl.maxflow_linker import cosine_cost,coarse_to_fine_centres,link_windowed
D=Path(sys.argv[1]);O=Path(sys.argv[2]);Z=Path(sys.argv[3]);O.mkdir(exist_ok=True,parents=True)
root=Path(__file__).resolve().parents[1]
for manifest in ('input_manifest.json','megaloc_input_manifest.json'):
 for name,h in json.loads((root/manifest).read_text()).items():
  with (D/name).open('rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==h,name
info=dict(cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'unknown'),threads=int(os.environ["P32_CORES"]),python=platform.python_version(),numpy=np.__version__,scipy=__import__('scipy').__version__,numba=__import__('numba').__version__)
stamp=O/'environment.json';assert not stamp.exists() or json.loads(stamp.read_text())==info,'Environment changed: do not mix measured times';b.atomic(stamp,info)
M=b.METHODS[:4]+['forward-only path search','max-flow eta=0.01','min-cut ours'];DS=['megaloc','mixvpr','resnet101','hog']
with zipfile.ZipFile(Z) as z:
 old={(r['reference'],r['descriptor'],r['query'],r['method']):r for r in csv.DictReader(z.read('results/boreas/metrics.csv').decode().splitlines())}
 oldci={(r['reference'],r['descriptor'],r['query'],r['method']):r for r in csv.DictReader(z.read('results/boreas/confidence_intervals.csv').decode().splitlines())}
def write(p,rs):
 if not rs:return
 keys=list(dict.fromkeys(k for r in rs for k in r));tmp=p.with_suffix('.tmp');f=tmp.open('w',newline='');w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rs);f.close();tmp.replace(p)
def paired_ci(e1,e2,pos,utm):
 seg=b.segment_ids(utm);_,seg=np.unique(seg,return_inverse=True);n=seg.max()+1;draw=np.random.default_rng(20261129).multinomial(n,np.full(n,1/n),size=5000);out={}
 for tol in [10,25]:
  p=pos[tol];num=np.bincount(seg,weights=((e1<=tol).astype(int)-(e2<=tol).astype(int))*p,minlength=n);den=np.bincount(seg,weights=p,minlength=n);vals=(draw@num)/(draw@den);out.update({f'delta_acc{tol}':float(num.sum()/den.sum()),f'delta_acc{tol}_lo':float(np.percentile(vals,2.5)),f'delta_acc{tol}_hi':float(np.percentile(vals,97.5))})
 return dict(out,segments=int(n),replicates=5000,seed=20261129)
def collect():
 groups=[json.loads(p.read_text()) for p in sorted((O/'groups').glob('*.json'))];
 for name,k in [('metrics','rows'),('confidence_intervals','cis'),('paired_bootstrap','paired'),('spot_checks','checks')]:write(O/(name+'.csv'),[r for g in groups for r in g[k]])
 print('CHECKPOINT',len(groups),sum(len(g['rows']) for g in groups),flush=True)
set_num_threads(int(os.environ["P32_CORES"]))
with threadpool_limits(limits=int(os.environ["P32_CORES"])):
 b.warmup()
 for q,sid in b.QUERIES.items():
  if len(sys.argv)>4 and q not in sys.argv[4:]:continue
  for ref in b.REFS:
   if __import__('os').environ.get('REF') and ref!=__import__('os').environ['REF']:continue
   for desc in DS:
    if __import__('os').environ.get('DESC') and desc!=__import__('os').environ['DESC']:continue
    X,rp,_=b.load(D,ref,desc)
    gp=O/'groups'/f'{ref}_{desc}_{q}.json'
    if gp.exists():continue
    rows=[];cis=[];paired=[];checks=[]
    Q,qp,utm=b.load(D,sid,desc);pos=b.pos_masks(qp,rp);t=time.perf_counter();cm=cosine_cost(Q,X);cossec=time.perf_counter()-t;reserr={}
    for m in M:
     base=dict(reference=ref,descriptor=desc,query=q,method=m)
     k=(ref,desc,q,m);rec=O/'records'/f'{ref}_{desc}_{q}_{M.index(m)}.npz';rec.parent.mkdir(exist_ok=True)
     t=time.perf_counter()
     if m=='single-frame':res=baselines.single_frame([cm])
     elif m=='SeqSLAM':res=b.seqslam_fast(cm)
     elif m=='single-frame + prior':res=baselines.single_frame([b.prior(cm.copy())])
     elif m=='SeqSLAM + prior':res=b.seqslam_fast(b.prior(cm.copy()))
     elif m=='forward-only path search':
      C=b.prior(np.clip(cm,0,1));C[C==3]=np.inf;f=viterbi(C,2,np.inf);assert (f>=0).all();res=(np.zeros(len(f),int),f,C[np.arange(len(f)),f]);del C
     else:
      legacy=m=='max-flow eta=0.01';cen=coarse_to_fine_centres(cm,factor=5) if legacy else coarse_to_fine_centres(cm,factor=3,k_coarse=100);r=link_windowed([cm],30,eta=.01 if legacy else .1,centres=[cen],reverse='inf');res=r.best_ref,r.best_frame,r.best_cost
     sec=time.perf_counter()-t;met,e=b.metrics(res,qp,rp,pos);reserr[m]=e
     if k in old:
      o=old[k];checks.append(dict(base,**{x+'_delta':met[x]-float(o[x]) for x in ['acc@10m','acc@25m','R@99P@25m']}))
     met['Recall@1@25m']=met['acc@25m'];met['Recall@5@25m']=b.recall5(cm if m=='single-frame' else b.prior(cm.copy()),qp,rp,pos[25]) if m.startswith('single-frame') else None
     rows.append(dict(base,**met,origin='P3.2 fresh consistent run',match_seconds_excluding_cosine=sec,cosine_seconds=cossec))
     if ref==b.REFS[0]:cis.append(dict(base,acc25=met['acc@25m'],r99p25=met['R@99P@25m'],**b.bootstrap(res[2],e,pos[25],utm),origin='P3.2 fresh consistent run'))
     np.savez_compressed(rec,best_ref=res[0],best_frame=res[1],cost=res[2],err=e,positive10=pos[10],positive25=pos[25],segment=b.segment_ids(utm))
     print(desc,ref,q,m,met['acc@25m'],flush=True)
    if ref==b.REFS[0]:paired.append(dict(reference=ref,descriptor=desc,query=q,**paired_ci(reserr['min-cut ours'],reserr['forward-only path search'],pos,utm)))
    b.atomic(gp,dict(rows=rows,cis=cis,paired=paired,checks=checks));collect();del Q,cm
collect()
