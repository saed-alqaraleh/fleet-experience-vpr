"""P3.3 conditional full evaluation: one weak Industrial query, original P3.2b methods."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='2'
import sys, io, json, hashlib, zipfile, time, platform, traceback, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from PIL import Image
from extract_megaloc import sha, atomic_json
ROOT=Path('/content/drive/MyDrive/Boreas_AutoRun')
PRE=ROOT/'P3_3_approved_preflight_v2'; SCREEN=ROOT/'P3_3_approved_screen'; OUT=ROOT/'P3_3_industrial_hard';OUT.mkdir(parents=True,exist_ok=True)
FINAL=ROOT/'P3_2b_FINAL_DELIVERY'/'P3_2b_FINAL_results_and_code.zip'
Q='boreas-2024-12-23-17-18';A='boreas-2024-12-05-14-12';W=['boreas-2024-12-23-'+t for t in ['16-27','16-44','17-01']];SEQ=[A]+W+[Q]
PCA_HASH='558f7f58a781b7c9fe2cb699fcc0936809a10f7db9d737f57c830a7ed177e64f'
MANIFEST_HASH='9626e3fb84f99ee13ed87da16797eb42426b3edfdc81be8130e9798417526348'
N=16721; BYTES=55688108351; CHUNK=128; BATCH=8
DIMS={'hog':1024,'mixvpr':4096,'megaloc':8448}
WORK=Path(__file__).resolve().parent

def hb(b):return hashlib.sha256(b).hexdigest()
def valid(a,n,d):
 assert a.shape==(n,d) and a.dtype==np.float16 and np.isfinite(a).all() and np.all(np.linalg.norm(a.astype(np.float32),axis=1)>0),(a.shape,a.dtype,n,d)
def csvwrite(df,p):
 t=p.with_suffix('.tmp');df.to_csv(t,index=False);os.replace(t,p)
def savez(p,**kw):
 t=p.with_suffix('.tmp');
 with t.open('wb') as f:np.savez_compressed(f,**kw)
 os.replace(t,p)
def same_json(p,obj):
 if p.exists():assert json.loads(p.read_text())==obj, f'Provenance changed: {p}. Preserve checkpoints; use matching environment.'
 else:atomic_json(p,obj)
def load_inputs():
 print('Validating approved screening manifest and saved descriptors',flush=True)
 assert sha(SCREEN/'extraction_progress.json')=='dc0a2f53a8610c657501e71d8f9c708c0a6b623373bfd13e7e6e16c0adb06a40', 'Screen evidence changed'
 assert sha(SCREEN/'screen_status.json')=='c13b57274f85feddd4638db1bbffc2518f0f5cf2797cc443eb1c56639ad5a57e', 'Screen evidence changed'
 assert sha(SCREEN/'screen.csv')=='cbfddc50bd14d9f355da219a9c066fbb1a7a4996a27d06df847b8b3710b0e6d6', 'Screen evidence changed'
 ready=json.loads((PRE/'READY.json').read_text());status=json.loads((SCREEN/'screen_status.json').read_text());assert status['status']=='PASS' and status['weak_queries']==[Q] and status['threshold']==.9 and not status['full_methods_run']
 assert ready['manifest_sha256']==MANIFEST_HASH==sha(PRE/'selected_objects.csv')
 assert status['model']['git_commit']=='5fe0dd697c4a70ba3e23607f6716ab3c606b16db' and status['model']['weights_sha256']=='d4f9f2bcb60018f91eb6a8e061ed054fd55654e10c2569cf13841ea986ffb4f8'
 screen=pd.read_csv(SCREEN/'screen.csv');assert len(screen)==7 and screen.loc[screen.megaloc_single_acc25<.9,'query'].tolist()==[Q]
 m=pd.read_csv(PRE/'selected_objects.csv');m=m[m.sequence.isin(SEQ)].copy();assert len(m)==N and int(m.bytes.sum())==BYTES and m.s3_key.is_unique
 meta={v['sequence']:v for v in json.loads((SCREEN/'extraction_progress.json').read_text())}; poses={};arrs={}
 for s in SEQ:
  p=PRE/(s+'_poses.csv');assert sha(p)==meta[s]['pose_sha256'];df=pd.read_csv(p);sub=m[m.sequence==s].reset_index(drop=True);assert len(df)==len(sub)==meta[s]['n'];assert df.image_name.tolist()==sub.image_name.tolist() and df.frame_index.tolist()==sub.frame_index.tolist()==list(range(len(df)));assert df.timestamp.tolist()==sub.timestamp.tolist() and (sub.s3_key==s+'/camera/'+sub.image_name).all()
  f=SCREEN/(s+'_megaloc.npy');assert sha(f)==meta[s]['sha256'],f;valid(np.load(f,mmap_mode='r',allow_pickle=False),len(df),8448);poses[s]=df[['latitude','longitude']].to_numpy();arrs[s]=f;print('MEGALOC verified',s,len(df),flush=True)
  assert np.isfinite(poses[s]).all()
 csvwrite(m,OUT/'selected_industrial_objects.csv')
 return m,poses,arrs,meta

def recover_pca():
 candidates=[ROOT/'boreas_hog_pca.npz',ROOT/'hog_pca.npz',ROOT/'results_georeferenced'/'boreas_hog_pca.npz']
 # Reuse exact recorded successful CPU benchmark location, if available.
 with zipfile.ZipFile(FINAL) as z:
  for n in z.namelist():
   if n.endswith('/PCA_provenance.json'):
    p=json.loads(z.read(n));assert p['sha256']==PCA_HASH;src=p['source'];print('Recorded PCA location:',src,flush=True)
    if '::' in src:
     path,name=src.split('::',1)
     if Path(path).is_file():
      with zipfile.ZipFile(path) as f:
       raw=f.read(name)
      if hb(raw)==PCA_HASH:return raw,src
    else:candidates.insert(0,Path(src))
 for p in dict.fromkeys(candidates):
  if p.is_file() and sha(p)==PCA_HASH:return p.read_bytes(),str(p)
 for p in [ROOT/'Boreas_final.zip',ROOT/'Boreas_final_2.zip']:
  if p.is_file():
   with zipfile.ZipFile(p) as z:
    for n in z.namelist():
     if Path(n).name in ['hog_pca.npz','boreas_hog_pca.npz']:
      b=z.read(n)
      if hb(b)==PCA_HASH:return b,str(p)+'::'+n
 raise FileNotFoundError('Original PCA not found at verified locations; no refit permitted.')

def extract(m,poses):
 import torch, torchvision, cv2, boto3, skimage
 from skimage.feature import hog
 from botocore import UNSIGNED
 from botocore.config import Config
 from extract_mixvpr import setup, COMMIT, WEIGHTS_SHA
 assert torch.cuda.is_available(),'Select GPU runtime; no fallback.'
 torch.set_num_threads(2);cv2.setNumThreads(1);torch.set_float32_matmul_precision('highest')
 raw,source=recover_pca();assert hb(raw)==PCA_HASH
 with np.load(io.BytesIO(raw),allow_pickle=False) as z: mean=z['mean'].astype(np.float32); components=z['components'].astype(np.float32)
 assert mean.shape==(18972,) and components.shape==(1024,18972)
 pca_meta=dict(sha256=PCA_HASH,source=source,projection='centered float32, no whitening or post-PCA normalization',resize=[960,540],crop=500)
 atomic_json(OUT/'PCA_provenance.json',pca_meta)
 cache=OUT/'model_cache';cache.mkdir(exist_ok=True)
 print('Loading pinned MixVPR; no camera downloads before validation',flush=True)
 infer,tf,model=setup(WORK/'mixvpr',cache/'mixvpr_4096.ckpt','cuda')
 assert model['git_commit']==COMMIT and model['weights_sha256']==WEIGHTS_SHA
 env=dict(model=model,torchvision=str(torchvision.__version__),gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,numpy=np.__version__,opencv=cv2.__version__,skimage=skimage.__version__,python=platform.python_version(),pca_sha256=PCA_HASH,manifest_sha256=MANIFEST_HASH,crop_bottom_rows=500,chunk=CHUNK,batch=BATCH,storage='float16',tf32=False,threads=2)
 same_json(OUT/'extraction_provenance.json',env)
 s3=boto3.client('s3',config=Config(signature_version=UNSIGNED,max_pool_connections=8,connect_timeout=20,read_timeout=90,retries={'max_attempts':4,'mode':'standard'}))
 def fetch(row):
  obj=s3.get_object(Bucket='boreas',Key=row.s3_key,IfMatch=row.etag);body=obj['Body']
  try:raw=body.read()
  finally:body.close()
  assert len(raw)==int(row.bytes) and obj['ETag']==row.etag,row.s3_key
  # Reproduce original descriptor-specific decoding and resize paths from the P3.2b benchmark.
  im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR);assert im is not None and im.shape[:2]==(2048,2448),row.s3_key
  g=cv2.cvtColor(cv2.resize(im[:1548],(960,540),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
  h=hog(g,orientations=9,pixels_per_cell=(30,30),cells_per_block=(2,2),feature_vector=True).astype(np.float32)
  assert h.shape==(18972,)
  with Image.open(io.BytesIO(raw)) as pic:
   pic=pic.convert('RGB');assert pic.size==(2448,2048);x=tf(pic.crop((0,0,2448,1548)))
  return h,x
 reports=[]
 for s in SEQ:
  sub=m[m.sequence==s].reset_index(drop=True);n=len(sub);folder=OUT/'checkpoints'/s;folder.mkdir(parents=True,exist_ok=True)
  same_json(folder/'signature.json',dict(env=env,pose_sha256=sha(PRE/(s+'_poses.csv')),n=n))
  records=[]
  with ThreadPoolExecutor(max_workers=8) as ex,threadpool_limits(limits=2):
   for i in range(0,n,CHUNK):
    j=min(i+CHUNK,n);cp=folder/f'{i:06d}.npz';cj=cp.with_suffix('.json');bc=int(sub.iloc[i:j].bytes.sum())
    if cp.exists() and cj.exists():
     r=json.loads(cj.read_text());assert r['start']==i and r['stop']==j and r['bytes']==bc and r['sha256']==sha(cp)
     with np.load(cp,allow_pickle=False) as v:
      for d in ['hog','mixvpr']:valid(v[d],j-i,DIMS[d])
    else:
     hv=[];mv=[];t=time.perf_counter()
     for k in range(i,j,BATCH):
      frames=list(ex.map(fetch,sub.iloc[k:min(k+BATCH,j)].itertuples(index=False)))
      h=np.stack([v[0] for v in frames]);hv.append(((h-mean)@components.T).astype(np.float16));mv.append(infer(torch.stack([v[1] for v in frames])).astype(np.float16))
      if k==i or (k-i)%32==0:print(s,'batch',min(k+BATCH,j),'/',n,flush=True)
     h=np.concatenate(hv);v=np.concatenate(mv);valid(h,j-i,1024);valid(v,j-i,4096);savez(cp,hog=h,mixvpr=v);r=dict(start=i,stop=j,bytes=bc,sha256=sha(cp),seconds=time.perf_counter()-t);atomic_json(cj,r)
    records.append(r);print('CHECKPOINT VERIFIED',s,j,'/',n,flush=True)
  result=dict(sequence=s,n=n,bytes=sum(r['bytes'] for r in records),pose_sha256=sha(PRE/(s+'_poses.csv')),chunks=records,descriptors={})
  for d in ['hog','mixvpr']:
   dst=OUT/(s+'_'+d+'.npy');tmp=dst.with_suffix('.tmp');mm=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float16,shape=(n,DIMS[d]))
   for r in records:
    with np.load(folder/f"{r['start']:06d}.npz",allow_pickle=False) as v:mm[r['start']:r['stop']]=v[d]
   mm.flush();valid(mm,n,DIMS[d]);del mm;os.replace(tmp,dst);result['descriptors'][d]=sha(dst)
  reports.append(result);atomic_json(OUT/'extraction_progress.json',reports)
 assert sum(x['bytes'] for x in reports)==BYTES
 atomic_json(OUT/'extraction_complete.json',dict(status='PASS',selected_bytes=BYTES,rows=N,descriptors=['hog','mixvpr'],sequences=reports))
 print('EXTRACTION COMPLETE',flush=True)

def match(m,poses,mega,oldmeta):
 from mfvl import baselines, confidence as cf, evaluate as ev
 from mfvl.maxflow_linker import cosine_cost,coarse_to_fine_centres,link_windowed
 from bonn_single import viterbi
 from numba import njit
 complete=json.loads((OUT/'extraction_complete.json').read_text());assert complete['status']=='PASS' and complete['selected_bytes']==BYTES and complete['rows']==N
 meta={x['sequence']:x for x in complete['sequences']};assert set(meta)==set(SEQ)
 # Only accelerate the exact original chain DP, with equality checked against the original.
 @njit
 def seg(s,tau,lam):
  J=len(s);back=np.zeros((2,J),np.int8);c0=tau;c1=s[0]
  for j in range(1,J):
   a=c0;b=c1
   if a<=b+lam:back[0,j]=0;c0=a+tau
   else:back[0,j]=1;c0=b+lam+tau
   if b<=a+lam:back[1,j]=1;c1=b+s[j]
   else:back[1,j]=0;c1=a+lam+s[j]
  lab=np.zeros(J,np.int8);lab[-1]=0 if c0<=c1 else 1
  for j in range(J-1,0,-1):lab[j-1]=back[lab[j],j]
  return lab.astype(np.bool_)
 rng=np.random.default_rng(33)
 for s in [rng.random(120),rng.integers(0,4,120).astype(float)]:
  for tau in np.quantile(s,np.linspace(0,1,11)):assert np.array_equal(seg(s,tau,.5),cf.segment_no_match(s,tau,.5))
 original_seg=cf.segment_no_match;cf.segment_no_match=seg
 def hav(a,b):return ev.haversine(a[:,0],a[:,1],b[:,0],b[:,1])
 def sphere(x):
  a,b=np.radians(x).T;return np.column_stack([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)])
 def prior(c):
  c=c.copy();j,r=c.shape;center=np.rint(np.arange(j)*(r-1)/max(1,j-1)).astype(int)
  for i,x in enumerate(center):c[i,:max(0,x-300)]=3.;c[i,min(r,x+301):]=3.
  return c
 qp=poses[Q];ap=poses[A];nearest=hav(qp,ap[cKDTree(sphere(ap)).query(sphere(qp))[1]]);p10=nearest<=10;p25=nearest<=25;assert p25.all()
 def trust(c,e):
  r=cf.pr_from_segmentation(c,e,25,p25,.5,n_thresh=100);good=r['precision']>=.99;return float(r['recall'][good].max()) if good.any() else 0.
 def cut(c):
  cen=coarse_to_fine_centres(c,factor=3,k_coarse=100);r=link_windowed([c],30,window=300,overlap=50,eta=.1,centres=[cen],reverse='inf');return r.best_frame,r.best_cost
 rows=[];tr=[];rankrows=[];records=OUT/'matches';records.mkdir(exist_ok=True)
 for d in ['megaloc','mixvpr','hog']:
  arrays={}
  for s in SEQ:
   f=mega[s] if d=='megaloc' else OUT/(s+'_'+d+'.npy');expected=oldmeta[s]['sha256'] if d=='megaloc' else meta[s]['descriptors'][d];assert sha(f)==expected;v=np.load(f,allow_pickle=False);valid(v,len(poses[s]),DIMS[d]);arrays[s]=v.astype(np.float32)
  sig=dict(descriptor=d,manifest=MANIFEST_HASH,arrays={s:oldmeta[s]['sha256'] if d=='megaloc' else meta[s]['descriptors'][d] for s in SEQ},algorithm='P3.2b fixed protocol v1',source_hashes={str(p.relative_to(WORK)):sha(p) for p in sorted((WORK/'mfvl').glob('*.py'))},bonn_sha256=sha(WORK/'bonn_single.py'))
  same_json(records/(d+'_signature.json'),sig)
  with threadpool_limits(limits=2):
   cm=cosine_cost(arrays[Q],arrays[A]);r0=baselines.single_frame([cm]);sf=r0[1];c0=r0[2];r1=baselines.single_frame([prior(cm)]);sfprior=r1[1];c1=r1[2];C=prior(np.clip(cm,0,1));C[C==3]=np.inf;path=viterbi(C,2,np.inf);assert (path>=0).all() and np.isfinite(C[np.arange(len(path)),path]).all();pc=C[np.arange(len(path)),path];del C
   af,ac=cut(cm);del cm
   for name,f,c in [('single-frame',sf,c0),('single-frame + prior',sfprior,c1),('forward-only path search',path,pc),('min-cut ours',af,ac)]:
    assert np.all((f>=0)&(f<len(ap))) and np.isfinite(c).all();err=hav(qp,ap[f]);row=dict(descriptor=d,query=Q,method=name,acc10=float((err[p10]<=10).mean()),acc25=float((err[p25]<=25).mean()));rows.append(row);savez(records/(d+'_'+name.replace(' ','_')+'.npz'),frame=f,cost=c,error_m=err,covered10=p10,covered25=p25);print('METHOD',row,flush=True)
    if d=='megaloc' and name=='single-frame':assert int((err<=25).sum())==3350,'MegaLoc screening reproduction failed'
   cand=[]
   for w in W:
    cm=cosine_cost(arrays[Q],arrays[w]);wf,wc=cut(cm);del cm;assert np.all((wf>=0)&(wf<len(poses[w]))) and np.isfinite(wc).all();median=float(np.median(wc));cand.append((median,w,wf,wc));savez(records/(d+'_'+w+'_rank.npz'),frame=wf,cost=wc);print('WITNESS CANDIDATE',d,w,median,flush=True)
   cand.sort(key=lambda x:(x[0],x[1]));ws=cand[:2]
   for i,(median,w,wf,wc) in enumerate(cand):rankrows.append(dict(descriptor=d,query=Q,rank=i+1,witness=w,median_best_cost=median,selected=i<2))
   e=hav(qp,ap[af]);score=cf.anchor_witness_score(ac,ap[af],[poses[w][f] for _,w,f,_ in ws],a=1,d0=25);single=trust(ac,e);witness=trust(score,e);tr.append(dict(descriptor=d,query=Q,acc25=float((e[p25]<=25).mean()),trust_single=single,trust_witness=witness));savez(records/(d+'_trust.npz'),anchor_frame=af,anchor_cost=ac,witness_score=score,error_m=e,covered25=p25);print('TRUST',tr[-1],flush=True)
  del arrays
  csvwrite(pd.DataFrame(rows),OUT/'hard_main.csv');csvwrite(pd.DataFrame(tr),OUT/'hard_trust.csv');csvwrite(pd.DataFrame(rankrows),OUT/'hard_witness_ranking.csv')
 assert len(rows)==12 and len(tr)==3 and len(rankrows)==9
 atomic_json(OUT/'hard_status.json',dict(status='PASS',query=Q,reference=A,witness_pool=W,coverage10=float(p10.mean()),coverage25=float(p25.mean()),main_rows=12,trust_rows=3,threshold=.9,weak_queries=[Q],methods=['single-frame','single-frame + prior','forward-only path search','min-cut ours'],prior_band=300,F=2,h='inf',eta=.1,K=30,factor=3,k_coarse=100,window=300,overlap=50,lam=.5,a=1,spread_scale_m=25,precision_threshold=.99,selected_unique_bytes=BYTES,previous_screen_bytes=85844209469,raw_images_saved=False))
 print('FULL METHODS COMPLETE',flush=True)

def bundle():
 status=json.loads((OUT/'hard_status.json').read_text());assert status['status']=='PASS'
 sc=pd.read_csv(SCREEN/'screen.csv');hm=pd.read_csv(OUT/'hard_main.csv');ht=pd.read_csv(OUT/'hard_trust.csv');assert len(hm)==12 and len(ht)==3
 report='# P3.3 Step 1.3 — Industrial hard-query evaluation\n\nOnly '+Q+' met the frozen covered-frame Acc25 < 0.90 trigger (3350/3864; coverage25=1). Anchor: '+A+'. Three candidate witnesses ranked per descriptor by median independent min-cut cost, two selected; anchor predictions unchanged. No other queries received full-method evaluation. No parameter tuning.\n\nHOG and MixVPR extracted together from 16,721 previously approved Industrial images, 55,688,108,351 unique object bytes for this pass; MegaLoc arrays reused. Original PCA and MixVPR model pins verified. Cumulative selected-object payload across the two passes (including repeated Industrial objects) is 141,532,317,820 bytes, excluding retries; no raw images exported.\n\n## Screening\n```\n'+sc.to_string(index=False)+'\n```\n\n## Full methods\n```\n'+hm.to_string(index=False)+'\n```\n\n## Trust\n```\n'+ht.to_string(index=False)+'\n```\n\nSettings and coverage: see hard_status.json. The proportional diagonal and forward-only path search are unchanged, including on the loop route. Trust uses the original 100-threshold segmentation sweep, lambda 0.5 and precision >=0.99.\n'
 (OUT/'report.md').write_text(report)
 target=OUT/'P3_3_hard_return.zip';checks={}
 with zipfile.ZipFile(target.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
  def add(p,n):
   raw=p.read_bytes();z.writestr(n,raw);checks[n]=hb(raw)
  for n in ['hard_main.csv','hard_trust.csv','hard_witness_ranking.csv','hard_status.json','extraction_provenance.json','PCA_provenance.json','extraction_complete.json','selected_industrial_objects.csv','report.md']:add(OUT/n,n)
  for p in sorted((OUT/'matches').glob('*')):add(p,'matches/'+p.name)
  for s in SEQ:add(PRE/(s+'_poses.csv'),'poses/'+s+'_poses.csv')
  for n in ['screen.csv','screen_audit.csv','screen_status.json']:add(SCREEN/n,'screening/'+n)
  for p in [Path(__file__),WORK/'extract_megaloc.py',WORK/'extract_mixvpr.py',WORK/'bonn_single.py']+list((WORK/'mfvl').glob('*.py')):add(p,'scripts/'+str(p.relative_to(WORK)))
  z.writestr('SHA256SUMS.txt',''.join(h+'  '+n+'\n' for n,h in checks.items()))
 with zipfile.ZipFile(target.with_suffix('.tmp')) as z:
  assert z.testzip() is None
  assert all(hb(z.read(n))==h for n,h in checks.items())
 os.replace(target.with_suffix('.tmp'),target);print('RETURN:',target,'bytes',target.stat().st_size,flush=True)

if __name__=='__main__':
 try:
  m,p,mega,oldmeta=load_inputs()
  if not (OUT/'extraction_complete.json').exists():extract(m,p)
  else:print('Reusing completed HOG/MixVPR extraction; hashes verified during matching',flush=True)
  match(m,p,mega,oldmeta);bundle()
 except Exception:
  traceback.print_exc();raise
