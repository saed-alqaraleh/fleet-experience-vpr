"""Audit saved point metrics, CIs and per-frame records; optional complete-run gate."""
import argparse,json,csv,math
from pathlib import Path
import numpy as np
from run_boreas import OUT,REFS,DESCS,QUERIES,METHODS,ALL,load,pos_masks,metrics,bootstrap,atomic,segment_ids

def main():
 p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--require-complete',action='store_true');a=p.parse_args();records=list((OUT/'records').glob('*/*.json'));keys=set();checked=0;timed=0
 poses={}
 for r in records:
  rec=json.loads(r.read_text());ref,d,q,m=[rec[k] for k in ['reference','descriptor','query','method']];key=(ref,d,q,m);assert key not in keys;keys.add(key)
  assert ref in REFS and d in DESCS and q in QUERIES and m in METHODS
  for sid in (ref,QUERIES[q]):
   if sid not in poses:
    with (a.data/f'{sid}_poses.csv').open() as f:rows=list(csv.DictReader(f))
    poses[sid]=(np.array([[float(x['latitude']),float(x['longitude'])] for x in rows]),np.array([[float(x['easting']),float(x['northing'])] for x in rows]))
  rp=poses[ref][0];qp,utm=poses[QUERIES[q]];pos=pos_masks(qp,rp)
  with np.load(r.with_suffix('.npz'),allow_pickle=False) as z:
   assert all(z[k].shape==(len(qp),) for k in ['best_ref','best_frame','cost','err','positive25','segment']);assert np.all(z['best_ref']==0);assert np.all((z['best_frame']>=-1)&(z['best_frame']<len(rp)));assert np.isfinite(z['cost']).all();assert np.array_equal(z['positive25'],pos[25]);assert np.array_equal(z['segment'],segment_ids(utm))
   row,err=metrics((z['best_ref'],z['best_frame'],z['cost']),qp,rp,pos);assert np.allclose(err,z['err'],atol=1e-10,rtol=0)
   for k,v in row.items():assert math.isclose(v,rec['metrics'][k],abs_tol=1e-12,rel_tol=1e-12),(key,k)
   assert rec['metrics']['Recall@1@25m']==rec['metrics']['acc@25m'];r5=rec['metrics']['Recall@5@25m'];assert ((r5 is not None and rec['metrics']['Recall@1@25m']-1e-12<=r5<=1) if m.startswith('single-frame') else r5 is None)
   ci=bootstrap(z['cost'],err,pos[25],utm)
   for k,v in ci.items():assert math.isclose(v,rec['ci'][k],abs_tol=1e-12,rel_tol=1e-12),(key,k)
  for c,t in rec['runtime'].items():
   if c.isdigit():assert t>0;timed+=1
  checked+=1
 scaling=[json.loads(p.read_text()) for p in (OUT/'scaling').glob('*.json')];scales=set()
 for r in scaling:
  k=(r['descriptor'],r['query_frames'],r['references'],r['cores']);assert k not in scales;scales.add(k);assert r['wall_s']>0 and r['peak_rss_mib']>0 and r['query_frames'] in (500,1000,2000,4000) and r['references'] in (1,2,4)
 expected={(r,d,q,m) for r in REFS for d in DESCS for q in QUERIES for m in METHODS};expected_sc={('mixvpr',n,r,c) for n in (500,1000,2000,4000) for r in (1,2,4) for c in (1,ALL)}
 complete=keys==expected and timed==432 and expected_sc<=scales
 atomic(OUT/'audit.json',{'records_verified':checked,'timed_runs':timed,'scaling_records_verified':len(scaling),'complete':complete,'notes':'Scores and CIs recomputed from saved paths; Recall@5 range/order checked; input hashes validated separately.'});print('Audited',checked,'method records,',timed,'timings,',len(scaling),'scaling records; complete=',complete,flush=True)
 if a.require_complete:assert complete,'Missing required results; do not deliver as final.'
if __name__=='__main__':main()
