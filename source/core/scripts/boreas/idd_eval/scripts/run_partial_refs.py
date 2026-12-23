import argparse,json
from common import *
def main():
 p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--out',type=Path,default=ROOT/'results/boreas');p.add_argument('--cores',type=int,default=4);p.add_argument('--descriptor',choices=DESCS);a=p.parse_args();set_num_threads(a.cores)
 for n,h in json.loads((ROOT/'boreas_input_manifest.json').read_text()).items():assert sha(path(a.data,n))==h,n
 for n,h in json.loads((ROOT/'source_manifest.json').read_text()).items():assert sha(ROOT/n)==h,n
 print('20 original Boreas input hashes and source hashes verified',flush=True)
 with threadpool_limits(limits=a.cores):
  tests()
  for d in ([a.descriptor] if a.descriptor else DESCS):
   D={};P={}
   for k,s in SEQ.items():D[k],P[k]=load(a.data,s,d)
   result={}
   for q in QUERIES:
    refs=[r for r in SEQ if r!=q];rd,rp,bounds=cut(D,P,refs,[(0,.5),(.17,.67),(.33,.83),(.5,1)])
    for b in bounds:b['sequence']=SEQ[b['reference']]
    result[q]=run_case(a.out,d,q,'partial_multi',(D[q],P[q]),rd,rp,bounds,True)
    atomic(a.out/f'partial_refs_{d}.json',result)
if __name__=='__main__':main()
