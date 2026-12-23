"""P3.2 Step 1 only. No training, remote inference, image output, or model fallback."""
from pathlib import Path
import argparse, csv, hashlib, io, json, os, platform, subprocess, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent
DIM=8448; CHUNK=128

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def atomic_json(p,o):
    t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(o,indent=2,sort_keys=True)); os.replace(t,p)
def rows(p):
    with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def check_array(a,n):
    assert a.shape==(n,DIM) and a.dtype==np.float16
    for s in range(0,n,256):
        b=a[s:s+256].astype(np.float32)
        assert np.isfinite(b).all() and np.max(np.abs(np.linalg.norm(b,axis=1)-1))<0.001

def model_setup(out,device,batch,requested=None,raw_float32=False):
    import torch, torchvision
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA GPU not available. Stop; select L4. No fallback.')
    repo=out/'official_source'; pin=out/'model_provenance.json'
    previous=json.loads(pin.read_text()) if pin.exists() else None
    if not repo.exists(): subprocess.run(['git','clone','https://github.com/gmberton/MegaLoc.git',str(repo)],check=True)
    pinned=previous or requested
    if pinned: subprocess.run(['git','-C',str(repo),'checkout','--detach',pinned['git_commit']],check=True)
    commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    if subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--untracked-files=no'],text=True).strip():raise RuntimeError('Official source has local modifications')
    # Same class and default safetensors as the authors' hubconf.py. Resolve and pin revision on first run.
    kw={'revision':pinned['weights_revision']} if pinned else {}
    weight=Path(hf_hub_download(repo_id='gberton/MegaLoc',filename='model.safetensors',**kw))
    revision=weight.parent.name
    meta={'git_commit':commit,'weights_repo':'gberton/MegaLoc','weights_revision':revision,'weights_sha256':sha(weight),'model_source_sha256':sha(repo/'megaloc_model.py'),'hubconf_sha256':sha(repo/'hubconf.py'),'torch':str(torch.__version__),'torchvision':str(torchvision.__version__),'cuda':torch.version.cuda,'device':device,'gpu':torch.cuda.get_device_name(0) if device=='cuda' else 'none (CPU)','python':platform.python_version(),'batch':batch,'precision':'float32 inference; float16 stored','dimension':DIM,'resolution':[322,322],'preprocessing':'RGB; crop; ToTensor; ImageNet Normalize; antialiased Resize(322,322); L2 normalize'}
    if requested:
        for key in ['git_commit','weights_revision','weights_sha256','model_source_sha256','hubconf_sha256']:
            if meta[key]!=requested[key]:raise RuntimeError('Official release differs from Boreas model pin: '+key)
    if previous and meta!=previous:raise RuntimeError('Model or runtime provenance changed; do not mix checkpoints. Compare model_provenance.json.')
    sys.path.insert(0,str(repo)); from megaloc_model import MegaLoc
    m=MegaLoc(); m.load_state_dict(load_file(str(weight)),strict=True); m.eval().to(device)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    def sync():
        if device=='cuda':torch.cuda.synchronize()
    def infer(x):
        with torch.inference_mode():
            y=torch.nn.functional.normalize(m(x.to(device)),p=2,dim=1)
            sync(); a=y.cpu().numpy()
        if raw_float32:return a
        a=a.astype(np.float16);check_array(a,len(x));return a
    # No image access before official model/weight and forward-pass check succeeds.
    check_array(infer(torch.zeros((batch,3,322,322),dtype=torch.float32)).astype(np.float16),batch); atomic_json(pin,meta)
    print('MEGALOC PREFLIGHT PASSED',json.dumps(meta),flush=True)
    from torchvision import transforms as T
    transform=T.Compose([T.ToTensor(),T.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225]),T.Resize([322,322],antialias=True)])
    return infer,transform,meta

def get_idd_paths(primary,seq,pose):
    base=primary/seq; source=[]
    for split in ['train','val']:source.extend(rows(base/(split+'.csv')))
    source.sort(key=lambda r:int(r['image_idx']))
    assert len({int(r['image_idx']) for r in source})==len(source)
    source=source[::3];assert len(source)==len(pose)
    paths=[]
    for i,(s,p) in enumerate(zip(source,pose)):
        assert int(p['frame_index'])==i and int(s['image_idx'])==int(p['image_idx']) and s['timestamp'].strip()==p['timestamp']
        assert abs(float(s['latitude'])-float(p['latitude']))<1e-9 and abs(float(s['longitude'])-float(p['longitude']))<1e-9
        f=base/'leftCamImgs'/f"{int(p['image_idx']):07d}.jpg";assert f.is_file(),str(f); paths.append(f)
    return paths

def sanity(out,manifest):
    ref='boreas-2021-04-08-12-44'; r=np.load(out/(ref+'_megaloc.npy')).astype(np.float32);r/=np.linalg.norm(r,axis=1,keepdims=True)+1e-12
    def pos(seq):return np.array([[float(x['latitude']),float(x['longitude'])] for x in rows(manifest/(seq+'_poses.csv'))])
    rp=pos(ref); result={}
    for seq in ['boreas-2021-09-14-20-00','boreas-2021-10-15-12-35']:
        q=np.load(out/(seq+'_megaloc.npy')).astype(np.float32);q/=np.linalg.norm(q,axis=1,keepdims=True)+1e-12
        best=np.concatenate([np.argmax(q[i:i+128]@r.T,axis=1) for i in range(0,len(q),128)])
        a=np.radians(pos(seq));b=np.radians(rp[best]);d=np.sin((a[:,0]-b[:,0])/2)**2+np.cos(a[:,0])*np.cos(b[:,0])*np.sin((a[:,1]-b[:,1])/2)**2
        err=2*6371000*np.arcsin(np.sqrt(np.clip(d,0,1)));result[seq]={'n':len(q),'correct25':int((err<=25).sum()),'recall_at_1_25m':float((err<=25).mean())}
    print('SANITY CHECK',json.dumps(result),flush=True);atomic_json(out/'sanity.json',result);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['boreas','idd'],required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',choices=['cuda','cpu'],required=True);p.add_argument('--batch',type=int,default=8);p.add_argument('--primary',type=Path);p.add_argument('--idd-crop-rows',type=int,choices=[0,500]);p.add_argument('--preflight-only',action='store_true');p.add_argument('--model-pin',type=Path);a=p.parse_args()
    if a.dataset=='idd' and (a.primary is None or a.idd_crop_rows is None or a.model_pin is None):p.error('IDD requires --primary, explicitly approved --idd-crop-rows 0 or 500, and --model-pin from Boreas')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);man=ROOT/'manifests';spec=json.loads((man/'manifest.json').read_text()); entries=spec[a.dataset];crop=500 if a.dataset=='boreas' else a.idd_crop_rows
    for seq,meta in entries.items():assert sha(man/(seq+'_poses.csv'))==meta['pose_sha256']
    infer,transform,provenance=model_setup(out,a.device,a.batch,json.loads(a.model_pin.read_text()) if a.model_pin else None)
    if a.preflight_only:return
    import torch
    if a.dataset=='boreas':
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config
        s3=boto3.client('s3',config=Config(signature_version=UNSIGNED,max_pool_connections=16,retries={'max_attempts':8,'mode':'standard'},connect_timeout=20,read_timeout=120))
    results=[]
    for seq,meta in entries.items():
        pose=rows(man/(seq+'_poses.csv')); n=meta['n']; assert len(pose)==n
        if a.dataset=='boreas':
            paths=[seq+'/camera/'+r['image_name'] for r in pose]
            assert all(int(r['frame_index'])==i and r['image_name']==r['timestamp']+'.png' for i,r in enumerate(pose))
        else:paths=get_idd_paths(a.primary,seq,pose)
        conf={'model':provenance,'pose_sha256':meta['pose_sha256'],'crop_bottom_rows':crop,'n':n,'dataset':a.dataset,'chunk':CHUNK}; folder=out/'checkpoints'/seq;folder.mkdir(parents=True,exist_ok=True);sig=folder/'signature.json'
        if sig.exists():assert json.loads(sig.read_text())==conf,'checkpoint settings changed'
        else:atomic_json(sig,conf)
        def load_one(f):
            if a.dataset=='boreas':
                obj=s3.get_object(Bucket='boreas',Key=f); body=obj['Body']
                try: raw=body.read()
                finally:body.close()
                inp=io.BytesIO(raw)
            else:inp=f
            with Image.open(inp) as im:
                im=im.convert('RGB');w,h=im.size
                if a.dataset=='boreas':assert (w,h)==(2448,2048),(f,w,h)
                assert h>crop,(f,h,crop)
                im=im.crop((0,0,w,h-crop));return transform(im),(w,h)
        chunkmeta=[]
        with ThreadPoolExecutor(max_workers=8 if a.dataset=='boreas' else 2) as pool:
            for i in range(0,n,CHUNK):
                j=min(i+CHUNK,n); cp=folder/f'{i:06d}.npy'; cj=cp.with_suffix('.json')
                if cp.exists() and cj.exists():
                    c=json.loads(cj.read_text());assert c['start']==i and c['stop']==j and sha(cp)==c['sha256'];check_array(np.load(cp,allow_pickle=False),j-i);chunkmeta.append(c);continue
                t=time.perf_counter(); infer_s=0.; vectors=[]; sizes=set()
                for k in range(i,j,a.batch):
                    # executor.map preserves the exact source order; any missing image aborts instead of substituting.
                    xs=list(pool.map(load_one,paths[k:min(k+a.batch,j)]));sizes.update(s for _,s in xs)
                    x=torch.stack([v for v,_ in xs]);ti=time.perf_counter();vectors.append(infer(x));infer_s+=time.perf_counter()-ti
                arr=np.concatenate(vectors);check_array(arr,j-i);tmp=cp.with_suffix('.tmp')
                with tmp.open('wb') as f:np.save(f,arr,allow_pickle=False)
                os.replace(tmp,cp);c={'start':i,'stop':j,'sha256':sha(cp),'wall_seconds':time.perf_counter()-t,'inference_seconds':infer_s,'source_sizes':sorted(map(list,sizes))};atomic_json(cj,c);chunkmeta.append(c);print(seq,j,'/',n,flush=True)
        dst=out/(seq+'_megaloc.npy');tmp=dst.with_suffix('.tmp'); mm=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float16,shape=(n,DIM))
        for c in chunkmeta:mm[c['start']:c['stop']]=np.load(folder/f"{c['start']:06d}.npy",allow_pickle=False)
        mm.flush();check_array(mm,n);del mm;os.replace(tmp,dst)
        results.append({'sequence':seq,'n':n,'shape':[n,DIM],'dtype':'float16','sha256':sha(dst),'pose_sha256':meta['pose_sha256'],'crop_bottom_rows':crop,'source_sizes':sorted({tuple(s) for c in chunkmeta for s in c['source_sizes']}),'wall_seconds':sum(c['wall_seconds'] for c in chunkmeta),'inference_seconds':sum(c['inference_seconds'] for c in chunkmeta)})
        atomic_json(out/'extraction_progress.json',results)
    s=sanity(out,man) if a.dataset=='boreas' else None
    report={'dataset':a.dataset,'model':provenance,'sequences':results,'sanity':s,'detour_manifest_sha256':spec['detour_manifest_sha256'] if a.dataset=='boreas' else None,'total_frames':sum(r['n'] for r in results),'images_exported':False}
    for r in results:r['wall_ms_per_frame']=1000*r['wall_seconds']/r['n'];r['inference_ms_per_frame']=1000*r['inference_seconds']/r['n']
    atomic_json(out/'extraction_report.json',report)
    (out/'SHA256SUMS.txt').write_text(''.join(f"{r['sha256']}  {r['sequence']}_megaloc.npy\n" for r in results))
    lines=['# P3.2 Step 1 — MegaLoc extraction','',f"Dataset: {a.dataset}. Official git commit: {provenance['git_commit']}. Weights SHA-256: {provenance['weights_sha256']}. Device: {provenance['gpu']}. Crop: {crop} rows. Input: 322×322. Dimension: 8448. Float32 inference, L2-normalized, float16 output.",'','| Sequence | Rows | ms/frame end-to-end | ms/frame inference |','|---|---:|---:|---:|']
    for r in results:lines.append(f"| {r['sequence']} | {r['n']} | {r['wall_ms_per_frame']:.2f} | {r['inference_ms_per_frame']:.2f} |")
    lines+=['','Sanity checks: '+json.dumps(s),'','No training or raw image exports. Times are sums of completed batch wall times, excluding model loading and final assembly.'];(out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # A descriptor-only archive. Do not include the checkpoint directory or official weights.
    bundle=out/f'P3_2_{a.dataset}_descriptors.zip';tmp=bundle.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for r in results:
            for f in [out/(r['sequence']+'_megaloc.npy'),man/(r['sequence']+'_poses.csv')]:z.write(f,f.name)
        for name in ['model_provenance.json','extraction_report.json','SHA256SUMS.txt','report.md'] :z.write(out/name,name)
        if s is not None:z.write(out/'sanity.json','sanity.json');z.write(man/'detour_manifest.csv','detour_manifest.csv')
        z.write(Path(__file__),Path(__file__).name)
    os.replace(tmp,bundle);print('COMPLETE',bundle,flush=True)
if __name__=='__main__':main()
