import hashlib,json,os,csv
from pathlib import Path
import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from mfvl import confidence,evaluate
ORIG_SEG=confidence.segment_no_match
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
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atomic(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False));os.replace(t,p)
def npz(p,**kw):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.npz.tmp')
 with t.open('wb') as f:np.savez_compressed(f,**kw)
 os.replace(t,p)
def write_csv(p,rows):
 if not rows:return
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.csv.tmp')
 with t.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
 os.replace(t,p)
def sphere(p):
 lat,lon=np.radians(p).T;return np.column_stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
def near(q,p):
 i=cKDTree(sphere(p)).query(sphere(q))[1];return evaluate.haversine(q[:,0],q[:,1],p[i,0],p[i,1])
def label(tags):
 t=set(x.strip() for x in tags.split(','))
 for tag,cls in [('Night','night'),('Dusk','dusk'),('Snow','snow'),('Snowing','snow'),('Rain','rain'),('Sun','day-clear')]:
  if tag in t:return cls
 if t & {'Clouds','Overcast'}:return 'day-overcast'
 raise ValueError(tags)
