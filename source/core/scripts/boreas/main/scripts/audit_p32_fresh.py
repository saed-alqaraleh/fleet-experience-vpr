import os
"""Audit fresh, completed main-comparison groups; never import old results."""
import run_boreas as b
from pathlib import Path
import csv,json,sys,platform,numpy as np,hashlib
from threadpoolctl import threadpool_limits
D,O=map(Path,sys.argv[1:3]);M=b.METHODS[:4]+['forward-only path search','max-flow eta=0.01','min-cut ours'];ds=['hog','resnet101','mixvpr','megaloc']; rows=list(csv.DictReader((O/'metrics.csv').open()));assert len(rows)==len({(r['reference'],r['descriptor'],r['query'],r['method']) for r in rows});groups={};maxerr=0;maxmet=0
for r in rows:groups.setdefault((r['reference'],r['descriptor'],r['query']),[]).append(r)
with threadpool_limits(limits=int(os.environ["P32_CORES"])):
 for (ref,desc,q),rs in groups.items():
  assert len(rs)==7 and {r['method'] for r in rs}==set(M);_,rp,_=b.load(D,ref,desc);_,qp,utm=b.load(D,b.QUERIES[q],desc);pos=b.pos_masks(qp,rp);out={}
  for r in rs:
   m=r['method'];f=O/'records'/f'{ref}_{desc}_{q}_{M.index(m)}.npz'
   with np.load(f,allow_pickle=False) as z:
    assert (z['best_ref']==0).all() and (z['best_frame']>=0).all() and (z['best_frame']<len(rp)).all();assert np.array_equal(z['positive10'],pos[10]) and np.array_equal(z['positive25'],pos[25]) and np.array_equal(z['segment'],b.segment_ids(utm));e=b.evaluate.haversine(qp[:,0],qp[:,1],rp[z['best_frame'],0],rp[z['best_frame'],1]);maxerr=max(maxerr,float(np.max(abs(e-z['err']))));assert maxerr<1e-8;met,_=b.metrics((z['best_ref'],z['best_frame'],z['cost']),qp,rp,pos)
    for k,v in met.items():maxmet=max(maxmet,abs(float(r[k])-v));assert abs(float(r[k])-v)<1e-12
   out[m]={k:float(v) if v else None for k,v in r.items() if k not in ('descriptor','reference','query','method','origin')}
  dest=O/f'{ref}_{desc}_single.json';o=json.loads(dest.read_text()) if dest.exists() else {};o[q]=out;b.atomic(dest,o)
old=list(csv.DictReader((O/'spot_checks.csv').open()));summary=[]
for q in list(b.QUERIES)+['all']:
 for d in ds:
  for m in M:
   v=[r for r in rows if r['descriptor']==d and r['method']==m and (q=='all' or r['query']==q)];expected=12 if q=='all' else 3
   summary.append(dict(query=q,descriptor=d,method=m,completed=len(v),expected=expected,**{k:float(np.mean([float(r[k]) for r in v])) if len(v)==expected else None for k in ('acc@10m','acc@25m','R@99P@25m')}))
with (O/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,list(summary[0]));w.writeheader();w.writerows(summary)
audit=dict(complete=len(rows)==336,completed_rows=len(rows),expected_rows=336,completed_groups=len(groups),expected_groups=48,geographic_and_metric_replays=len(rows),max_error_delta_m=maxerr,max_metric_delta=maxmet,historical_spot_checks=len(old),max_historical_metric_delta=max([abs(float(r[k])) for r in old for k in r if k.endswith('_delta')],default=0),cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'unknown'),threads=int(os.environ["P32_CORES"]),python=platform.python_version(),numpy=np.__version__,scipy=__import__('scipy').__version__);b.atomic(O/'audit.json',audit);print(audit)
