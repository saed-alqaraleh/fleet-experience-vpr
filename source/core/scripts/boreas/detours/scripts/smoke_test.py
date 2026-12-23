"""Small synthetic tests, not dataset results."""
import sys,tempfile
from pathlib import Path
import numpy as np
from run_detours_v2 import IDS,DET,A,Q,run,metrics,cf,ev
from run_selection import seq_fast,SS
from mfvl import baselines
rng=np.random.default_rng(42)
for n in (12,30):
 c=rng.random((n,33),dtype=np.float32);f,s=seq_fast(c);f0,s0=baselines.seqslam(c,**SS);assert np.array_equal(f,f0) and np.allclose(s,s0,rtol=0,atol=1e-12)
s=np.array([.1,.2,.3,.9,.95]);e=np.array([1.,1.,100.,np.nan,np.nan]);d=np.array([0,0,0,1,1],bool);assert ev.detour_auroc(s,d)==1.;rr,lab,_=metrics(s,e,d);assert rr['frame']['requested_r80']['target_reached']==False and rr['frame']['matched_r80']['attainable']==False;assert rr['segmentation']['requested_r50']['detour_rejected']==0.;assert rr['frame']['matched_r50']['detour_rejected']==1.
D={x:rng.normal(size=(40,16)).astype(np.float32) for x in IDS+[DET]};P={x:np.column_stack([43.7+np.arange(40)*1e-5,np.full(40,-79.4)]) for x in D};m=dict(query='night',length=6,position=50,seed=0,detour_start=3,detour_stop_exclusive=9,insertion_index=20,original_frames=40,total_frames=46)
with tempfile.TemporaryDirectory() as p:run(Path(p),'hog',m,D,P);assert len(list(Path(p).rglob('complete.json')))==1;assert len(list(Path(p).rglob('A1_maxflow.npz')))==1
print('Synthetic end-to-end, score convention and SeqSLAM parity tests passed.',flush=True)
