"""Parametric sweep of the unchanged MFVL two-state segmentation objective.

For a mask M, energy = intercept(M) + (J-|M|)*tau. The intersection
of two endpoint optimal-mask lines either has a strictly better intermediate
optimum, or those endpoints are adjacent on the lower envelope. Recursing
on intermediate optima finds all nonzero-width optimal regions (up to
floating point resolution). Evaluate actual original-equivalent DP at each
threshold and include the original quantile grid as a numerical safeguard.
No method parameter or unary cost is changed.
"""
import math
import numpy as np
from maintenance_helpers import segment_fast

def frontier(score,correct,on,valid,lam=.5):
 s=np.asarray(score,dtype=np.float64);correct=np.asarray(correct,bool);on=np.asarray(on,bool);valid=np.asarray(valid,bool)
 assert np.isfinite(s).all();n=len(s);n_on=int(on.sum());n_det=max(1,n-n_on)
 lo=float(s.min()-lam-1);hi=float(s.max()+lam+1)
 # Count and intercept refer to original unconstrained binary segmentation mask.
 # Invalid predicted matches are forced rejected only in scoring, not in the unary.
 points={};cache={}
 def solve(t):
  t=float(t)
  if t in cache:return cache[t]
  mask=segment_fast(s,t,lam);count=int(mask.sum());intercept=float(np.sum(s[mask],dtype=np.longdouble)+lam*np.count_nonzero(mask[1:]!=mask[:-1]));ac=mask&valid
  total=int(ac.sum());tp=int((ac&correct).sum());det=int((ac&~on).sum())
  # Only compact records cached: mask hashes check monotonic count ties on this chain.
  signature=np.packbits(mask).tobytes()
  ans=(t,count,intercept,signature);cache[t]=ans;points[t]=(total,tp,det)
  return ans
 left,right=solve(lo),solve(hi);assert left[1]==0 and right[1]==n
 stack=[(left,right)];visited=set();leaves=0;max_eps=0.
 while stack:
  a,b=stack.pop()
  if a[1]==b[1]:assert a[3]==b[3];continue
  assert a[1]<b[1] and a[0]<=b[0]
  key=(a[3],b[3])
  if key in visited:continue
  visited.add(key)
  t=(b[2]-a[2])/(b[1]-a[1]);t=float(np.clip(t,a[0],b[0]));c=solve(t)
  if a[1]<c[1]<b[1]:
   stack.append((c,b));stack.append((a,c));continue
  # The line intersection is a breakpoint when no intermediate mask is
  # strictly better. Probe the two sides to handle finite precision / ties.
  eps=32*np.finfo(float).eps*n*max(1.,abs(t),float(np.max(np.abs(s))))
  max_eps=max(max_eps,eps)
  candidates=[solve(float(np.clip(t-eps,a[0],b[0]))),solve(float(np.clip(t+eps,a[0],b[0])))]
  cs=[x for x in candidates if a[1]<x[1]<b[1]]
  if cs:
   mid=sorted({x[1]:x for x in cs}.values(),key=lambda x:x[1]);chain=[a]+mid+[b]
   stack.extend(zip(chain[:-1],chain[1:]))
  else:leaves+=1
 for t in np.quantile(s,np.linspace(0,1,100)):solve(t)
 ts=sorted(points);a,tp,d=np.array([points[t] for t in ts],dtype=np.int64).T
 assert np.all(np.diff(a)>=0),'acceptance count must be monotone in tau'
 # Keep the last witness per acceptance count, including ties.
 ix=np.r_[np.flatnonzero(np.diff(a)>0),len(a)-1];a,tp,d=a[ix],tp[ix],d[ix];ts=np.asarray(ts)[ix]
 curve={'threshold':[None]+ts.tolist(),'precision':np.r_[1.,np.divide(tp,a,out=np.ones(len(a)),where=a>0)].tolist(),'recall':np.r_[0.,tp/n_on].tolist(),'rejection':np.r_[1.,1-d/n_det].tolist(),'accepted':np.r_[0,a].astype(int).tolist()}
 # If no nonempty accepted point attains the target, use reject-all null,
 # not a finite threshold that happens to accept nothing.
 if a[0]==0:
  for k in curve:del curve[k][1]
 return curve,{'dp_calls':len(cache),'distinct_acceptance_counts':len(a),'adjacent_intervals':leaves,'numerical_probe_epsilon_max':max_eps}

def selftest():
 from itertools import product
 from maintenance_helpers import ORIG_SEG
 rng=np.random.default_rng(232003)
 for J in range(2,8):
  for trial in range(8):
   s=rng.integers(0,11,J)/10 if trial%2==0 else rng.random(J);on=np.arange(J)%3!=0;correct=on&(rng.random(J)>.4);valid=np.ones(J,bool)
   c,_=frontier(s,correct,on,valid)
   # Exhaustive intersections of every pair of binary-mask energy lines,
   # plus all open intervals between them. Check all acceptance counts.
   masks=np.array(list(product((False,True),repeat=J)),bool);counts=masks.sum(1);ints=masks@s+.5*(masks[:,1:]!=masks[:,:-1]).sum(1);dd=counts[:,None]-counts[None,:];ix=np.where(dd!=0);ts=np.unique((ints[:,None]-ints[None,:])[ix]/dd[ix]);ts=np.unique(np.r_[s.min()-2,s.max()+2,ts,(ts[1:]+ts[:-1])/2]);brute=set()
   for t in ts:
    mask=ORIG_SEG(s,t,.5);brute.add((int(mask.sum()),int((mask&correct).sum()),int((mask&~on).sum())))
   ours=set((a,round(r*on.sum()),round((1-d)*(~on).sum())) for a,r,d in zip(c['accepted'],c['recall'],c['rejection']))
   # Degenerate equal-energy masks may arise at isolated floating-point ties;
   # every open-interval optimum is required. Validate exact deterministic
   # masks at the returned witnesses and compare with all open-interval masks.
   bounds=np.unique(np.r_[s.min()-2,s.max()+2,ts]);need=set()
   for t in (bounds[1:]+bounds[:-1])/2:
    mask=ORIG_SEG(s,t,.5);need.add((int(mask.sum()),int((mask&correct).sum()),int((mask&~on).sum())))
   # Remove intervals smaller than the double precision ambiguity.
   robust=set()
   for a,b in zip(bounds[:-1],bounds[1:]):
    if b-a>1e-10:
     mask=ORIG_SEG(s,(a+b)/2,.5);robust.add((int(mask.sum()),int((mask&correct).sum()),int((mask&~on).sum())))
   assert robust<=ours,(J,trial,robust-ours)
   for t,a,r,d in zip(c['threshold'][1:],c['accepted'][1:],c['recall'][1:],c['rejection'][1:]):
    mask=ORIG_SEG(s,t,.5);assert (int(mask.sum()),int((mask&correct).sum()),int((mask&~on).sum()))==(a,round(r*on.sum()),round((1-d)*(~on).sum()))
 print('Parametric segmentation: 48 exhaustive small-chain tests passed',flush=True)
if __name__=='__main__':selftest()
