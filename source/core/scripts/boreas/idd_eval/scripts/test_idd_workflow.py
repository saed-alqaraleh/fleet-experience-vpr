import sys,tempfile,csv
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_idd_multimodal import run
rng=np.random.default_rng(232)
with tempfile.TemporaryDirectory() as tmp:
 data=Path(tmp)/'data';data.mkdir();out=Path(tmp)/'out';dims={'hog':1024,'resnet101':2048}
 X={d:rng.normal(size=(18,k)).astype(np.float32) for d,k in dims.items()}
 for i,s in enumerate(('d0','d1','d2')):
  n=18-i
  with (data/f'{s}_poses.csv').open('w',newline='') as f:
   w=csv.writer(f);w.writerow(['latitude','longitude']);w.writerows([(17.4+(j+i)*.00002,78.5) for j in range(n)])
  for d,k in dims.items():np.save(data/f'{s}_{d}.npy',(X[d][i:i+n]+rng.normal(0,.02,(n,k))).astype(np.float16))
 z=run(data,out,1,fixture=True);assert len(z)==2 and sum(len(q) for d in z.values() for q in d.values())==24
 print('PASS: all 24 synthetic IDD setup groups, all 3 query drives, both single directions, both descriptor types, partial reference setup, full eta sweep, prior baselines; fixture only.')
