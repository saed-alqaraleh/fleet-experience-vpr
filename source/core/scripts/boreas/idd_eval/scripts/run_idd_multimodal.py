"""P2.4 IDD rerun; takes the existing nine descriptor/pose files, no images.
Run: python scripts/run_idd_multimodal.py DATA --cores 4
"""
import argparse
from common import *
DRIVES=['d0','d1','d2'];EXPECTED={'d0':1047,'d1':1012,'d2':1052}

def run(data,out,cores,fixture=False):
 names=[f'{d}_poses.csv' for d in DRIVES]+[f'{d}_{x}.npy' for d in DRIVES for x in ('hog','resnet101','mixvpr','megaloc')]
 missing=[n for n in names if not path(data,n).is_file()]
 if missing:raise FileNotFoundError('Missing original IDD inputs: '+', '.join(missing))
 hashes={n:sha(path(data,n)) for n in names};out.mkdir(parents=True,exist_ok=True)
 manifest=out/'idd_input_manifest.json';
 if manifest.exists():assert json.loads(manifest.read_text())==hashes,'Input hash mismatch: refusing to mix checkpoints'
 atomic(manifest,hashes);set_num_threads(cores)
 allres={}
 with threadpool_limits(limits=cores):
  tests()
  for desc in ('hog','resnet101','mixvpr','megaloc'):
   D={};P={}
   for d in DRIVES:
    D[d],P[d]=load(data,d,desc)
    if not fixture:assert len(P[d])==EXPECTED[d],(d,len(P[d]),'does not match prior delivery row count')
   results={};allres[desc]=results
   for q in DRIVES:
    refs=[r for r in DRIVES if r!=q];results[q]={}
    for ids in [refs,[refs[0]],[refs[1]]]:
     setup='full_multi' if len(ids)==2 else 'full_'+ids[0];rd,rp,bounds=cut(D,P,ids,[(0,1)]*len(ids));results[q][setup]=run_case(out/'idd_records',desc,q,setup,(D[q],P[q]),rd,rp,bounds,False,prior=True,extensions=True)
    rd,rp,bounds=cut(D,P,refs,[(0,.6),(.4,1)]);results[q]['partial_multi']=run_case(out/'idd_records',desc,q,'partial_multi',(D[q],P[q]),rd,rp,bounds,True)
    atomic(out/'idd_multimodal_v2.json',allres)
 rows=[row for d in allres.values() for q in d.values() for case in q.values() for row in case['rows']]
 assert len([case for d in allres.values() for q in d.values() for case in q.values()])==48
 with (out/'idd_multimodal_v2_metrics.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 groups={}
 for row in rows:
  setup=row['setup'] if row['setup'] in ('full_multi','partial_multi') else 'full_single'
  groups.setdefault((row['descriptor'],setup,row['method']),[]).append(row)
 summary=[]
 for (desc,setup,method),rs in groups.items():
  z={'descriptor':desc,'setup':setup,'method':method,'cases':len(rs)}
  for k in ('coverage@10m','acc@10m','acc_all@10m','R@99P@10m','coverage@25m','acc@25m','acc_all@25m','R@99P@25m'):
   vals=[r[k] for r in rs if r[k] is not None];z['mean_'+k]=float(np.mean(vals)) if vals else None
  summary.append(z)
 with (out/'idd_multimodal_v2_summary.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 print('IDD result JSON:',out/'idd_multimodal_v2.json',flush=True)
 return allres

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('data',type=Path);p.add_argument('--out',type=Path,default=ROOT/'results');p.add_argument('--cores',type=int,default=4);a=p.parse_args();run(a.data,a.out,a.cores)
