"""Numerical equivalence tests, before full evaluation (no query tuning)."""
import numpy as np
from run_boreas import baselines,evaluate,seqslam_fast,prior,SS,_boot,recall_at,pos_masks,metrics,original_score,load,REFS,QUERIES,cosine_cost,segment_ids
from pathlib import Path
from threadpoolctl import threadpool_limits
from numba import set_num_threads
import sys
rng=np.random.default_rng(8)
set_num_threads(1)
for n,r in [(1,1),(3,8),(12,14),(29,97),(17,707)]:
 for discrete in (True,False):
  c=rng.integers(0,20,(n,r)).astype(np.float32)/20 if discrete else rng.random((n,r),dtype=np.float32)
  for cm in (c,prior(c.copy())):
   a=baselines.seqslam_multi([cm],**SS);b=seqslam_fast(cm);assert np.array_equal(a[1],b[1]),(n,r,discrete);assert np.allclose(a[2],b[2],atol=1e-13,rtol=0)
print('SeqSLAM: 20 exact frame-parity tests passed')
# Bootstrap with tied scores, unequal blocks, and absent segments in resamples.
for i in range(4):
 n=271;s=rng.integers(0,23,n).astype(float) if i%2 else rng.random(n);seg=np.repeat(np.arange(6),[19,30,45,65,70,42]);p=rng.random(n)>.15;c=(rng.random(n)>.08)&p
 draws=rng.multinomial(6,[1/6]*6,size=25);o=np.argsort(s,kind='stable');b=_boot(s[o],c[o],p[o],seg[o],draws)
 for j,w in enumerate(draws):
  ix=np.repeat(np.arange(n),w[seg]);pr=evaluate.pr_curve(s[ix],np.where(c[ix],0.,100.),25,p[ix]);expect=[c[ix][p[ix]].mean(),recall_at(pr,.99)];assert np.allclose(b[j],expect,atol=1e-12), (i,j,b[j],expect)
print('Bootstrap: 100 resamples agree with original PR function')
if len(sys.argv)>1:
 data=Path(sys.argv[1]);X,rp,_=load(data,REFS[0],'mixvpr');Q,qp,utm=load(data,REFS[1],'mixvpr');Q=Q[:31];qp=qp[:31];X=X[:128];rp=rp[:128]
 with threadpool_limits(limits=1):cm=cosine_cost(Q,X)
 for z in (cm,prior(cm.copy())):
  a=baselines.seqslam_multi([z],**SS);b=seqslam_fast(z);assert np.array_equal(a[1],b[1]);assert np.allclose(a[2],b[2],atol=1e-13,rtol=0)
 a=baselines.single_frame([cm]);p=pos_masks(qp,rp)
 for tol in (10,25):assert np.array_equal(p[tol],evaluate.has_true_match(qp,[rp],tol))
 print('Sunny reference data: cost/SeqSLAM and spherical availability parity passed')
