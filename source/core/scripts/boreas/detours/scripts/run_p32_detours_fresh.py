"""Four-descriptor rerun of unmodified P2.3 v2 group functions."""
import run_detours_v2 as d
import argparse, numpy as np, json, csv, os
from pathlib import Path
from threadpoolctl import threadpool_limits
from numba import set_num_threads
from hashlib import sha256
p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path);p.add_argument('--descriptors',nargs='+',default=['megaloc','mixvpr','resnet101','hog']);p.add_argument('--queries',nargs='+',default=['night','rain','snow','seasonal']);p.add_argument('--length',type=int);p.add_argument('--position',type=int);p.add_argument('--cores',type=int,default=4);a=p.parse_args()
d.verify(a.data);d.DESCS=['megaloc','mixvpr','resnet101','hog'];d.DIMS['megaloc']=8448
for n,h in json.loads((d.ROOT/'megaloc_input_manifest.json').read_text()).items():assert d.sha(a.data/n)==h,n
P=d.load_poses(a.data);a.out.mkdir(parents=True,exist_ok=True);set_num_threads(a.cores)
with threadpool_limits(limits=a.cores):
 for desc in a.descriptors:
  D={s:np.load(a.data/f'{s}_{desc}.npy',allow_pickle=False).astype(np.float32) for s in d.IDS+[d.DET]};assert all(D[s].shape==(len(P[s]),d.DIMS[desc]) and np.isfinite(D[s]).all() for s in D)
  for m in d.MAN:
   if m['query'] not in a.queries or (a.length and m['length']!=a.length) or (a.position and m['position']!=a.position):continue
   d.run(a.out,desc,m,D,P)
  del D
# The original summary expects 3 descriptors; call with full=False and fix count only after audited records.
d.summarize(a.out,P,False)
f=a.out/'audit.json'; audit=json.loads(f.read_text());audit['complete']=audit['groups']==144 and audit['method_records']==720 and audit['rule_records']==1440;d.atomic(f,audit)
for desc in d.DESCS:
 f=a.out/f'detours_v2_{desc}.json';v=json.loads(f.read_text());v['complete']=audit['complete'];d.atomic(f,v)
r=a.out/'report.md';text=r.read_text().replace('/108 groups','/144 groups').replace('/540 method traces','/720 method traces').replace('/1080 method-rule rows','/1440 method-rule rows').replace('3 descriptors','4 descriptors');text=text.replace('P2.3 v2 — PARTIAL','P3.2 detours — COMPLETE' if audit['complete'] else 'P3.2 detours — PARTIAL');r.write_text(text)
