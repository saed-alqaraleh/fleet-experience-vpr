"""Independent trace replay, full metrics and JSON export for P3.2 main comparison."""
import run_boreas as b
from pathlib import Path
import numpy as np, csv, json, zipfile, sys, hashlib, platform
from mfvl import evaluate
from mfvl.maxflow_linker import cosine_cost
from threadpoolctl import threadpool_limits
from numba import set_num_threads
D,O,Z=map(Path,sys.argv[1:4]);M=b.METHODS[:4]+['forward-only path search','max-flow eta=0.01','min-cut ours'];DS=['mixvpr','resnet101','hog','megaloc']
def read(p):return list(csv.DictReader(p.open()))
def write(p,rr):
 keys=list(dict.fromkeys(k for r in rr for k in r));f=p.open('w',newline='');w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rr);f.close()
def key(r):return tuple(r[k] for k in ['reference','descriptor','query','method'])
rows=read(O/'metrics.csv');assert len(rows)==336 and len(set(map(key,rows)))==336
newci={key(r):r for r in read(O/'confidence_intervals.csv')};assert len(newci)==112
with zipfile.ZipFile(Z) as z:
 old={key(r):r for r in csv.DictReader(z.read('results/boreas/metrics.csv').decode().splitlines())};oldci={key(r):r for r in csv.DictReader(z.read('results/boreas/confidence_intervals.csv').decode().splitlines())}
 for l in z.read('SHA256SUMS.txt').decode().splitlines():
  h,n=l.split('  ',1);assert hashlib.sha256(z.read(n)).hexdigest()==h,n
 data={};full=[];maxerr=0.;maxmetric=0.;counts={'new_trace_replays':0,'historical_trace_replays':0,'bootstrap_replays':0,'paired_bootstrap_replays':0,'historical_unchanged_rows':0,'historical_single_frame_recomputed':0}
 for ref in b.REFS:
  for desc in DS:
   X,rp,_=b.load(D,ref,desc);o={}
   for q,sid in b.QUERIES.items():
    Q,qp,utm=b.load(D,sid,desc);pos=b.pos_masks(qp,rp);pred={};o[q]={};cm=None
    for i,m in enumerate(M):
     k=(ref,desc,q,m);r=next(x for x in rows if key(x)==k);record=O/'records'/f'{ref}_{desc}_{q}_{i}.npz'
     if k in old:
      j=b.METHODS.index(m);fn=f'results/boreas/records/{ref}_{desc}_single/{q}_{j}.npz'
      import io
      raw=np.load(io.BytesIO(z.read(fn)),allow_pickle=False);counts['historical_trace_replays']+=1
     else:raw=np.load(record,allow_pickle=False);counts['new_trace_replays']+=1
     with raw as a:
      f=a['best_frame'];s=a['cost'];e=a['err'];assert (f>=0).all() and (f<len(rp)).all();ee=evaluate.haversine(qp[:,0],qp[:,1],rp[f,0],rp[f,1]);err=float(np.max(np.abs(ee-e)));maxerr=max(maxerr,err);assert err<1e-8;assert np.array_equal(a['positive25'],pos[25]);assert np.array_equal(a['segment'],b.segment_ids(utm));pred[m]=ee
      met={'median_err_m':float(np.median(ee))}
      for tol in (10,25):
       pr=evaluate.pr_curve(s,ee,tol,pos[tol]);met.update({f'acc@{tol}m':float((ee[pos[tol]]<=tol).mean()),f'PR-AUC@{tol}m':pr['auc'],f'R@95P@{tol}m':b.recall_at(pr,.95),f'R@99P@{tol}m':b.recall_at(pr,.99)})
      met['Recall@1@25m']=met['acc@25m'];met['Recall@5@25m']=None
      for name in ('acc@10m','acc@25m','R@99P@25m'):
       d=abs(met[name]-float(r[name]));maxmetric=max(maxmetric,d);assert d<1e-12,(k,name,d)
      if k in old:
       oldr=old[k];counts['historical_unchanged_rows']+=1
       for name in met:
        if met[name] is not None:assert abs(met[name]-float(oldr[name]))<1e-10,(k,name)
       met={n:(float(oldr[n]) if oldr[n] else None) for n in met}
       if m=='single-frame':
        with np.load(record) as a2:assert np.array_equal(a2['best_frame'],f);counts['historical_single_frame_recomputed']+=1
      elif m.startswith('single-frame'):
       if cm is None:cm=cosine_cost(Q,X)
       met['Recall@5@25m']=b.recall5(cm if m=='single-frame' else b.prior(cm.copy()),qp,rp,pos[25])
      if ref==b.REFS[0]:
       ci=b.bootstrap(s,ee,pos[25],utm);stored=newci[k]
       for name,v in ci.items():assert abs(float(stored[name])-v)<1e-9,(k,name,stored[name],v)
       counts['bootstrap_replays']+=1
      result={**{x:r[x] for x in ['reference','descriptor','query','method']},**met,'origin':r['origin']};full.append(result);o[q][m]=met
    if ref==b.REFS[0]:
     pair=next(x for x in read(O/'paired_bootstrap.csv') if (x['descriptor'],x['query'])==(desc,q));seg=b.segment_ids(utm);_,seg=np.unique(seg,return_inverse=True);n=seg.max()+1;draw=np.random.default_rng(20261129).multinomial(n,np.full(n,1/n),size=5000)
     for tol in (10,25):
      p=pos[tol];d=((pred['min-cut ours']<=tol).astype(int)-(pred['forward-only path search']<=tol).astype(int));per=np.array([np.sum(d[p&(seg==i)]) for i in range(n)]);den=np.array([np.sum(p&(seg==i)) for i in range(n)]);vals=(draw@per)/(draw@den);lo,hi=np.percentile(vals,[2.5,97.5]);assert np.allclose([np.sum(d[p])/p.sum(),lo,hi],[float(pair[f'delta_acc{tol}']),float(pair[f'delta_acc{tol}_lo']),float(pair[f'delta_acc{tol}_hi'])],atol=1e-12,rtol=0)
     counts['paired_bootstrap_replays']+=1
    del Q,cm
   b.atomic(O/f'{ref}_{desc}_single.json',o)
   print('AUDITED',ref,desc,flush=True)
 write(O/'metrics_full.csv',full)
 summary=[]
 for ref in ['all']+b.REFS:
  for desc in DS:
   for m in M:
    v=[r for r in full if r['descriptor']==desc and r['method']==m and (r['reference']==ref or ref=='all')];summary.append(dict(reference=ref,descriptor=desc,method=m,n=len(v),**{k:float(np.mean([r[k] for r in v])) for k in ['acc@10m','acc@25m','R@99P@25m']}))
 write(O/'summary.csv',summary);audit=dict(complete=True,rows=len(full),**counts,max_geographic_error_delta_m=maxerr,max_selected_metric_delta=maxmetric,python=sys.version,numpy=np.__version__,scipy=__import__('scipy').__version__,cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'unknown'),threads=4);b.atomic(O/'audit.json',audit);print(audit,flush=True)
