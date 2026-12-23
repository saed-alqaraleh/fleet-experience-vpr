import numpy as np
from numba import njit,prange
from scipy.spatial import cKDTree
from mfvl import confidence,evaluate
@njit(parallel=True,cache=True)
def _seq(D,rr):
 J,R=D.shape;frames=np.zeros(J,np.int64);scores=np.empty(J,np.float64)
 for j in prange(J):
  best=np.inf;bestm=0;first=max(0,9-j);local=np.full(R,np.inf);sums=np.empty(R,np.float64);counts=np.empty(R,np.int64)
  for v in range(rr.shape[0]):
   sums[:]=0.;counts[:]=0
   for k in range(first,10):
    for m in range(R):
     r=rr[v,k,m]
     if r>=0 and r<R:sums[m]+=D[j+k-9,r];counts[m]+=1
   for m in range(R):
    if counts[m] and sums[m]/counts[m]<local[m]:local[m]=sums[m]/counts[m]
  for m in range(R):
   if local[m]<best:best=local[m];bestm=m
  frames[j]=bestm;scores[j]=best
 return frames,scores
def seq_fast(cm):
 rr=np.rint(np.arange(cm.shape[1])[None,None,:]+np.linspace(.5,2.,20)[:,None,None]*np.arange(-9,1)[None,:,None]).astype(np.int64)
 return _seq(cm,rr)
@njit(cache=True)
def _segment(score,tau,lam):
 J=len(score);back=np.zeros((2,J),np.int8);c0=tau;c1=score[0]
 for j in range(1,J):
  a=c0;b=c1
  if a<=b+lam:back[0,j]=0;c0=a+tau
  else:back[0,j]=1;c0=b+lam+tau
  if b<=a+lam:back[1,j]=1;c1=b+score[j]
  else:back[1,j]=0;c1=a+lam+score[j]
 lab=np.zeros(J,np.int8);lab[-1]=0 if c0<=c1 else 1
 for j in range(J-1,0,-1):lab[j-1]=back[lab[j],j]
 return lab.astype(np.bool_)
def segment_fast(score,tau,lam):return _segment(np.asarray(score,dtype=np.float64),float(tau),float(lam))
ORIG_SEG=confidence.segment_no_match
def segment_pr(s,err,tol,p):
 confidence.segment_no_match=segment_fast
 try:return confidence.pr_from_segmentation(s,err,tol,p,lam=.5)
 finally:confidence.segment_no_match=ORIG_SEG
def sphere(p):
 lat,lon=np.radians(p).T;return np.column_stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
def avail(q,p):
 i=cKDTree(sphere(p)).query(sphere(q))[1];return evaluate.haversine(q[:,0],q[:,1],p[i,0],p[i,1])
