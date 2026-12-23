"""P3.3 approved batch: manifest-pinned MegaLoc-only screening, no full methods."""
from pathlib import Path
import io, json, hashlib, zipfile, os, time, sys, re
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import torch
from PIL import Image
import boto3
from botocore import UNSIGNED
from botocore.config import Config
from extract_megaloc import model_setup, check_array, atomic_json, sha
from threadpoolctl import threadpool_limits
from scipy.spatial import cKDTree
ROOT=Path('/content/drive/MyDrive/Boreas_AutoRun')
PRE=ROOT/'P3_3_approved_preflight_v2'
OUT=ROOT/'P3_3_approved_screen';OUT.mkdir(parents=True,exist_ok=True)
OLD=ROOT/'P3_2_megaloc/Boreas/P3_2_boreas_descriptors.zip'
A='boreas-2021-04-08-12-44';N='boreas-2021-09-14-20-00';I='boreas-2024-12-05-14-12'
BATCH=8;CHUNK=128;DIM=8448;TOTAL=85844209469
Q=['boreas-2024-12-23-'+x for x in ['16-27','16-44','17-01','17-18']]+['boreas-2024-12-03-12-54','boreas-2025-02-15-17-19',N]
NEW=[I]+Q[:-1]
EXPECTED=dict(zip(NEW,[2687,3227,3328,3615,3864,4168,5112]))
PAIRS=pd.read_csv(Path(__file__).with_name('approved_batch.csv'))
def hbytes(b):return hashlib.sha256(b).hexdigest()
def member(z,n):
 ns=[x for x in z.namelist() if x==n or x.endswith('/'+n)];assert len(ns)==1,(n,ns);return z.read(ns[0])
def hav(a,b):
 a,b=np.radians(a),np.radians(b); d=a-b
 return 2*6371000*np.arcsin(np.sqrt(np.clip(np.sin(d[:,0]/2)**2+np.cos(a[:,0])*np.cos(b[:,0])*np.sin(d[:,1]/2)**2,0,1)))
def sphere(a):
 p,l=np.radians(a).T;return np.column_stack([np.cos(p)*np.cos(l),np.cos(p)*np.sin(l),np.sin(p)])
def atomic_csv(df,p):
 t=p.with_suffix('.tmp');df.to_csv(t,index=False);os.replace(t,p)
def main():
 assert torch.cuda.is_available(),'Select a GPU runtime; no CPU fallback'
 ready=json.loads((PRE/'READY.json').read_text());status=json.loads((PRE/'status.json').read_text())
 assert status['preflight']=='PASS' and ready['selected_camera_bytes']==TOTAL and ready['all_controls_reproduced']
 assert sha(PRE/'selected_objects.csv')==ready['manifest_sha256'] and sha(PRE/'pose_overlap.csv')==ready['overlap_sha256']
 m=pd.read_csv(PRE/'selected_objects.csv',dtype={'image_name':str,'s3_key':str,'etag':str});overlap=pd.read_csv(PRE/'pose_overlap.csv')
 assert len(m)==26001 and int(m.bytes.sum())==TOTAL and not m.s3_key.duplicated().any() and set(m.sequence)==set(NEW)
 assert list(PAIRS['query'])==Q and list(PAIRS.reference)==[I]*4+[A]*3
 poses={}; pin=None; report=None; oldmeta={}
 with zipfile.ZipFile(OLD) as z:
  report=json.loads(member(z,'extraction_report.json'));pin=report['model'];oldmeta={x['sequence']:x for x in report['sequences']}
  assert pin['git_commit']=='5fe0dd697c4a70ba3e23607f6716ab3c606b16db' and pin['weights_sha256']=='d4f9f2bcb60018f91eb6a8e061ed054fd55654e10c2569cf13841ea986ffb4f8'
  for sid in [A,N]:
   raw=member(z,sid+'_poses.csv');assert hbytes(raw)==oldmeta[sid]['pose_sha256'];poses[sid]=pd.read_csv(io.BytesIO(raw));p=OUT/(sid+'_megaloc.npy')
   if not p.is_file() or sha(p)!=oldmeta[sid]['sha256']:
    raw=member(z,sid+'_megaloc.npy');assert hbytes(raw)==oldmeta[sid]['sha256'];t=p.with_suffix('.tmp');t.write_bytes(raw);os.replace(t,p)
   check_array(np.load(p,allow_pickle=False,mmap_mode='r'),len(poses[sid]))
 for sid in NEW:
  p=PRE/(sid+'_poses.csv');poses[sid]=pd.read_csv(p);sub=m[m.sequence==sid].reset_index(drop=True);assert len(sub)==len(poses[sid])==EXPECTED[sid]
  assert sub.frame_index.tolist()==list(range(len(sub))) and poses[sid].frame_index.tolist()==sub.frame_index.tolist() and poses[sid].image_name.tolist()==sub.image_name.tolist() and poses[sid].timestamp.tolist()==sub.timestamp.tolist()
  assert (sub.s3_key==sid+'/camera/'+sub.image_name).all() and (sub.bytes>0).all() and sub.etag.notna().all()
  assert sub.image_name.str.fullmatch(r'\d+\.png').all()
 for sid,p in poses.items():
  assert np.isfinite(p[['latitude','longitude']].to_numpy()).all()
 for pair in PAIRS.itertuples(index=False):
  q=poses[pair.query][['latitude','longitude']].to_numpy();r=poses[pair.reference][['latitude','longitude']].to_numpy();covered=hav(q,r[cKDTree(sphere(r)).query(sphere(q))[1]])<=25
  o=overlap[overlap['query']==pair.query];assert len(o)==1 and o.iloc[0].reference==pair.reference and int(o.iloc[0].covered25)==int(covered.sum()) and len(q)==int(o.iloc[0].n_frames)
 def evaluate(pair):
  q=poses[pair.query][['latitude','longitude']].to_numpy();r=poses[pair.reference][['latitude','longitude']].to_numpy()
  a=np.load(OUT/(pair.query+'_megaloc.npy'),allow_pickle=False).astype(np.float32);b=np.load(OUT/(pair.reference+'_megaloc.npy'),allow_pickle=False).astype(np.float32)
  assert len(a)==len(q) and len(b)==len(r)
  # Exact P3.2b cosine-cost formula, CPU float32; full row-wise argmin.
  with threadpool_limits(limits=2):
   a/=np.linalg.norm(a,axis=1,keepdims=True)+1e-12;b/=np.linalg.norm(b,axis=1,keepdims=True)+1e-12
   ix=np.concatenate([(1.0-a[i:i+128]@b.T).argmin(axis=1) for i in range(0,len(a),128)])
  nearest=hav(q,r[cKDTree(sphere(r)).query(sphere(q))[1]]);covered=nearest<=25;err=hav(q,r[ix]);correct=(err<=25)&covered
  assert covered.sum()>0
  row=dict(query=pair.query,reference=pair.reference,route=pair.route,condition=pair.condition,n_frames=len(q),coverage25=float(covered.mean()),megaloc_single_acc25=float(correct.sum()/covered.sum()))
  audit=dict(**row,covered25=int(covered.sum()),correct25=int(correct.sum()),weak=bool(row['megaloc_single_acc25']<.90))
  atomic_csv(pd.DataFrame(dict(frame_index=np.arange(len(q)),reference_frame_index=ix,nearest_reference_m=nearest,error_m=err,covered25=covered,correct25=correct)),OUT/(pair.query+'_single_frame.csv'))
  return row,audit
 control,ca=evaluate(list(PAIRS.itertuples(index=False))[-1]);assert ca['correct25']==3813 and ca['covered25']==4224,ca
 print('CONTROL PASS',control,flush=True)
 # Pin original model and verify forward pass BEFORE downloading any images.
 torch.set_float32_matmul_precision('highest')
 infer,transform,meta=model_setup(OUT,'cuda',BATCH,requested=pin)
 s3=boto3.client('s3',config=Config(signature_version=UNSIGNED,max_pool_connections=8,connect_timeout=20,read_timeout=120,retries={'max_attempts':4,'mode':'standard'}))
 def fetch(row):
  obj=s3.get_object(Bucket='boreas',Key=row.s3_key,IfMatch=row.etag)
  body=obj['Body']
  try: raw=body.read()
  finally: body.close()
  assert len(raw)==int(row.bytes) and obj['ETag']==row.etag,row.s3_key
  with Image.open(io.BytesIO(raw)) as im:
   im=im.convert('RGB');w,h=im.size;assert (w,h)==(2448,2048),(row.s3_key,w,h)
   return transform(im.crop((0,0,w,h-500)))
 extraction=[];total=0
 for sid in NEW:
  sub=m[m.sequence==sid].reset_index(drop=True);n=len(sub);dst=OUT/(sid+'_megaloc.npy');folder=OUT/'checkpoints'/sid;folder.mkdir(parents=True,exist_ok=True)
  sig=dict(model=meta,manifest_sha256=ready['manifest_sha256'],pose_sha256=sha(PRE/(sid+'_poses.csv')),crop=500,chunk=CHUNK,n=n)
  sp=folder/'signature.json'
  if sp.exists():assert json.loads(sp.read_text())==sig,'Checkpoint provenance changed; do not mix runs'
  else:atomic_json(sp,sig)
  chunks=[]
  with ThreadPoolExecutor(max_workers=8) as ex:
   for i in range(0,n,CHUNK):
    j=min(i+CHUNK,n);cp=folder/f'{i:06d}.npy';cj=cp.with_suffix('.json');bcount=int(sub.iloc[i:j].bytes.sum())
    if cp.exists() and cj.exists():
     c=json.loads(cj.read_text());assert c['start']==i and c['stop']==j and c['selected_bytes']==bcount and c['sha256']==sha(cp);check_array(np.load(cp,allow_pickle=False),j-i)
    else:
     t=time.perf_counter();vs=[]
     for k in range(i,j,BATCH):
      x=torch.stack(list(ex.map(fetch,sub.iloc[k:min(k+BATCH,j)].itertuples(index=False))))
      vs.append(infer(x))
     v=np.concatenate(vs);check_array(v,j-i);tmp=cp.with_suffix('.tmp')
     with tmp.open('wb') as f:np.save(f,v,allow_pickle=False)
     os.replace(tmp,cp);c=dict(start=i,stop=j,selected_bytes=bcount,sha256=sha(cp),wall_s=time.perf_counter()-t);atomic_json(cj,c)
    chunks.append(c);print(sid,j,'/',n,'checkpoint verified',flush=True)
  tmp=dst.with_suffix('.tmp');mm=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float16,shape=(n,DIM))
  for c in chunks:mm[c['start']:c['stop']]=np.load(folder/f"{c['start']:06d}.npy",allow_pickle=False)
  mm.flush();check_array(mm,n);del mm;os.replace(tmp,dst);count=sum(c['selected_bytes'] for c in chunks);total+=count
  extraction.append(dict(sequence=sid,n=n,selected_bytes=count,sha256=sha(dst),pose_sha256=sig['pose_sha256'],chunks=chunks));atomic_json(OUT/'extraction_progress.json',extraction)
 assert total==TOTAL
 results=[];audits=[]
 for pair in PAIRS.itertuples(index=False):
  row,audit=evaluate(pair);results.append(row);audits.append(audit);print('SCREEN',row,flush=True)
 atomic_csv(pd.DataFrame(results),OUT/'screen.csv');atomic_csv(pd.DataFrame(audits),OUT/'screen_audit.csv');weak=[x['query'] for x in audits if x['weak']]
 atomic_json(OUT/'screen_status.json',dict(status='PASS',queries=len(results),weak_queries=weak,threshold=.90,unique_selected_camera_bytes=total,raw_images_saved=False,full_methods_run=False,model=meta,control=ca))
 report_lines=['# P3.3 Step 1.2 — approved batch','',f'Unique selected camera object bytes: {total}. Actual network transfer can include retries. No raw images retained. Original model commit and weight checksum verified. CPU float32 cosine cost; accuracy conditional on coverage at 25 m. Existing April and night descriptors reused.','',pd.DataFrame(results).to_string(index=False),'','Queries below 0.90: '+(', '.join(weak) if weak else 'None; stop after screening.'),'','No full methods or additional descriptor extraction performed.']
 (OUT/'report.md').write_text('\n'.join(report_lines)+'\n')
 p=OUT/'P3_3_screen_return.zip'
 with zipfile.ZipFile(p.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
  for name in ['screen.csv','screen_audit.csv','screen_status.json','model_provenance.json','extraction_progress.json','report.md']+[q+'_single_frame.csv' for q in Q]:z.write(OUT/name,name)
  for name in ['READY.json','pose_overlap.csv','selected_byte_totals.csv','selected_objects.csv']+[s+'_poses.csv' for s in NEW]:z.write(PRE/name,'preflight/'+name)
  for name in ['P3_3_screen.py','extract_megaloc.py','approved_batch.csv']:z.write(Path(__file__).with_name(name),'scripts/'+name)
 os.replace(p.with_suffix('.tmp'),p);print('RETURN:',p,flush=True)
if __name__=='__main__':main()
