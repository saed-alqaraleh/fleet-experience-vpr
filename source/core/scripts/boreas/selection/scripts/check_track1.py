"""Optional comparison with the independently audited P1.3 archive (S5 only)."""
import argparse,io,json,zipfile
from pathlib import Path
import numpy as np
from run_selection import ROOT,DESCS,REF,atomic

def check(p13,out):
 rows=[]
 with zipfile.ZipFile(p13) as z:
  for desc in DESCS:
   for q in ('night','rain','snow','seasonal'):
    f=out/'records'/desc/q/'07.npz'
    if not f.exists():continue
    p=f'results/boreas/records/{REF}_{desc}_single/{q}_5.npz'
    with np.load(f,allow_pickle=False) as x,np.load(io.BytesIO(z.read(p)),allow_pickle=False) as y:
     rows.append({'descriptor':desc,'query':q,'frame_agreement':float(np.mean(x['best_frame']==y['best_frame'])),'max_abs_cost_difference':float(np.max(np.abs(x['best_cost']-y['cost']))),'same_errors':bool(np.array_equal(x['error_m'],y['err']))})
 atomic(out/'track1_parity.json',{'records':rows,'count':len(rows),'note':'Cross-host diagnostic only; no query tuning. Float32 cost differences may occur across BLAS implementations.'});print('P1.3 comparison:',rows,flush=True)
 return rows
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('p13',type=Path);a.add_argument('--out',type=Path,default=ROOT/'results/boreas');args=a.parse_args();check(args.p13,args.out)
