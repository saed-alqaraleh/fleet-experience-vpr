"""Fresh-process max-flow scaling, no descriptor extraction/loading in timed interval."""
import argparse, json, os, resource, subprocess, sys, time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from run_boreas import REFS, QUERIES, CPUSET, ALL, OUT, load, match, atomic

def rss():
 with open('/proc/self/status') as f:
  return next(int(line.split()[1]) for line in f if line.startswith('VmRSS:'))/1024

def worker(data,desc,n,nref,cores):
 os.sched_setaffinity(0,CPUSET[:cores]); q,_,_=load(data,QUERIES['snow'],desc); q=q[:n].copy()
 # Nested map sets, same four eligible non-snow original sequences as Track 1 multi.
 ids=[REFS[0],QUERIES['night'],QUERIES['rain'],QUERIES['seasonal']][:nref]
 refs=[load(data,r,desc)[0] for r in ids]
 assert len(q)==n
 with threadpool_limits(limits=cores):
  base=rss(); start=time.perf_counter(); res,_=match(q,refs,'max-flow eta=0.1'); sec=time.perf_counter()-start
 peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
 assert len(res[0])==n and np.isfinite(res[2]).all()
 return {'descriptor':desc,'query':'snow','query_frames':n,'references':nref,'reference_sequences':ids,'reference_frames':[len(r) for r in refs],'cores':cores,'mode':'one' if cores==1 else 'all','eta':0.1,'K':30,'coarse_factor':5,'reverse':'inf','wall_s':sec,'baseline_rss_mib':base,'peak_rss_mib':peak,'peak_minus_baseline_mib':max(0,peak-base),'status':'complete'}

def main():
 p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--desc',default='mixvpr',choices=['mixvpr','resnet101','hog','all']);p.add_argument('--worker',nargs=3,type=int);p.add_argument('--cores',choices=['both','one','all'],default='both');a=p.parse_args()
 if a.worker: print(json.dumps(worker(a.data,a.desc,*a.worker)),flush=True);return
 out=OUT/'scaling';out.mkdir(parents=True,exist_ok=True)
 for desc in ['mixvpr','resnet101','hog'] if a.desc=='all' else [a.desc]:
  for n in (500,1000,2000,4000):
   for nr in (1,2,4):
    for cores in {'both':[1,ALL],'one':[1],'all':[ALL]}[a.cores]:
     f=out/f'{desc}_{n}_{nr}_{cores}.json'
     if f.exists():continue
     cmd=[sys.executable,__file__,str(a.data),'--desc',desc,'--worker',str(n),str(nr),str(cores)]
     r=subprocess.run(cmd,capture_output=True,text=True)
     if r.returncode: raise RuntimeError(r.stderr+'\n'+r.stdout)
     rec=json.loads(r.stdout.strip().splitlines()[-1]);atomic(f,rec);print(rec,flush=True)
if __name__=='__main__':main()
