"""IDD hybrid: GPU extraction or separate CPU-only benchmark; frozen models and input rows."""
import argparse, os, sys, subprocess, json, time, csv, zipfile, platform, io, hashlib, shutil
from pathlib import Path
from extract_megaloc import sha, atomic_json, rows, get_idd_paths
ROOT=Path(__file__).resolve().parent
DIMS={'megaloc':8448,'mixvpr':4096,'hog':1024,'resnet101':2048}
DRIVES=('d0','d1','d2')

def cpu_name():
    if os.name=='nt':
        try:return subprocess.check_output(['powershell','-NoProfile','-Command','(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)'],text=True).strip()
        except Exception:pass
    if Path('/proc/cpuinfo').exists():return next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),platform.processor())
    return platform.processor() or platform.machine()

def save_np(p,x):
    t=p.with_suffix('.tmp');
    with t.open('wb') as f:np.save(f,x,allow_pickle=False)
    os.replace(t,p)

def check(x,n,dim,unit=False):
    assert x.shape==(n,dim) and x.dtype==np.float16 and np.isfinite(x).all(),(x.shape,x.dtype,n,dim)
    norms=np.linalg.norm(x.astype(np.float32),axis=1);assert np.all(norms>0)
    if unit:assert np.max(np.abs(norms-1))<.001

def prepare_original(archive,data,spec):
    with zipfile.ZipFile(archive) as z:
        for d in DRIVES:
            for suffix,field in [('poses.csv','pose_sha256'),('hog.npy','hog_sha256'),('resnet101.npy','resnet101_sha256')]:
                name=f'{d}_{suffix}';p=data/name;expected=spec[d][field]
                if not p.exists():
                    b=z.read(name);assert hashlib.sha256(b).hexdigest()==expected,name;p.write_bytes(b)
                assert sha(p)==expected,name
        raw=z.read('hog_pca.npz');assert hashlib.sha256(raw).hexdigest()==PCA_SHA,'Wrong original PCA'
        p=data/'hog_pca.npz'
        if not p.exists():p.write_bytes(raw)
        assert sha(p)==PCA_SHA

PCA_SHA='c45ee5edb3f73d4e3177557bff065f244253522ebbf2ea15c767eaf99b16e856'

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--primary',type=Path,required=True);p.add_argument('--original-idd',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,default=0);p.add_argument('--batch',type=int,default=4);p.add_argument('--weights',type=Path);p.add_argument('--mode',choices=['gpu','benchmark'],required=True);p.add_argument('--model-cache',type=Path,required=True);a=p.parse_args();device='cuda' if a.mode=='gpu' else 'cpu'
    import psutil
    threads=a.threads or min(8,psutil.cpu_count(logical=False) or os.cpu_count() or 1)
    if threads<1 or threads>(os.cpu_count() or 1) or not 1<=a.batch<=16 or 40%a.batch: p.error('threads must fit host; batch must divide 40 (1,2,4,5,8,10) and be <=16')
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]=str(threads)
    global np
    import numpy as np
    import torch,torchvision,cv2,skimage,scipy,numba
    from PIL import Image
    from threadpoolctl import threadpool_limits
    from extract_megaloc import model_setup
    from extract_mixvpr import setup as mix_setup
    assert device!='cuda' or torch.cuda.is_available(), 'Select a GPU runtime; no CPU fallback for full extraction'
    assert device!='cpu' or not torch.cuda.is_available(), 'Benchmark must be launched with CUDA_VISIBLE_DEVICES empty'
    torch.set_num_threads(threads);torch.set_num_interop_threads(1);cv2.setNumThreads(threads);torch.set_float32_matmul_precision('highest')
    out=a.out.resolve();assert not out.is_relative_to(ROOT),'Use an output folder outside the code directory';out.mkdir(parents=True,exist_ok=True);data=out/'data';data.mkdir(exist_ok=True);cache=a.model_cache.resolve();cache.mkdir(parents=True,exist_ok=True)
    spec=json.loads((ROOT/'manifests/manifest.json').read_text())['idd'];prepare_original(a.original_idd,data,spec)
    paths={d:get_idd_paths(a.primary,d,rows(data/f'{d}_poses.csv')) for d in DRIVES}
    env=dict(cpu=cpu_name(),threads=threads,batch=a.batch,python=platform.python_version(),torch=str(torch.__version__),torchvision=str(torchvision.__version__),numpy=np.__version__,opencv=cv2.__version__,skimage=skimage.__version__,scipy=scipy.__version__,numba=numba.__version__,device=device,gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,cuda=torch.version.cuda,precision='float32; float16 storage',crop_rows=0,logical_cores=os.cpu_count(),physical_cores=psutil.cpu_count(logical=False),source_code={p.name:sha(p) for p in ROOT.glob('*.py')})
    ep=out/'environment.json';assert not ep.exists() or json.loads(ep.read_text())==env,'Environment/config changed: use same settings or a fresh output folder';atomic_json(ep,env);print('PREFLIGHT',json.dumps(env),flush=True)
    # Exact file identity for resume. Stat checks avoid rereading all multi-megabyte JPEGs.
    source={d:[dict(image=p.name,size=p.stat().st_size,sha256=sha(p)) for p in paths[d]] for d in DRIVES}
    sp=out/'image_identity.json';assert not sp.exists() or json.loads(sp.read_text())==source,'Original image list/stat changed';atomic_json(sp,source)
    def pilpre(ps,tf):
        xs=[]
        for f in ps:
            with Image.open(f) as im:xs.append(tf(im.convert('RGB')))
        return torch.stack(xs)
    def run_model(name,pre,enc,meta,full):
        dim=DIMS[name];bench=[];reports=[];base=out/'checkpoints'/name;base.mkdir(parents=True,exist_ok=True)
        cfg=dict(env=env,model=meta,poses={d:spec[d]['pose_sha256'] for d in DRIVES},benchmark_frames=200,block_size=40,full=full)
        cp=base/'config.json';assert not cp.exists() or json.loads(cp.read_text())==cfg,'Model/config mismatch';atomic_json(cp,cfg)
        # One warmup at the actual batch size; excluded from all timing.
        enc(pre(paths['d0'][:a.batch]))
        for d in (DRIVES if full else ('d0',)):
            ps=paths[d] if full else paths[d][:200];n=len(ps);blocks=[]
            for i in range(0,n,40):
                j=min(n,i+40);f=base/f'{d}_{i:05d}.npy';q=f.with_suffix('.json')
                if f.exists() and q.exists():
                    c=json.loads(q.read_text());assert c['sha256']==sha(f) and c['start']==i and c['stop']==j;check(np.load(f,allow_pickle=False),j-i,dim,name in ('megaloc','mixvpr'))
                else:
                    vectors=[];wall=inf=0.
                    for k in range(i,j,a.batch):
                        t=time.perf_counter();x=pre(ps[k:min(k+a.batch,j)]);ti=time.perf_counter();y=enc(x);it=time.perf_counter()-ti;arr=np.asarray(y,dtype=np.float16);wall+=time.perf_counter()-t;inf+=it
                        check(arr,min(a.batch,j-k),dim,name in ('megaloc','mixvpr'));vectors.append(arr)
                    arr=np.concatenate(vectors);save_np(f,arr);c=dict(start=i,stop=j,sha256=sha(f),wall_seconds=wall,inference_seconds=inf);atomic_json(q,c)
                blocks.append((f,c));print(name,d,j,'/',n,'end-to-end ms/frame',round(c['wall_seconds']*1000/(j-i),2),flush=True)
                if d=='d0' and j<=200:bench.append(c)
            if full:
                dest=data/f'{d}_{name}.npy';arr=np.concatenate([np.load(f,allow_pickle=False) for f,c in blocks]);check(arr,n,dim,True);save_np(dest,arr)
                reports.append(dict(sequence=d,n=n,shape=list(arr.shape),dtype='float16',sha256=sha(dest),pose_sha256=spec[d]['pose_sha256'],crop_rows=0,wall_seconds=sum(c['wall_seconds'] for _,c in blocks),inference_seconds=sum(c['inference_seconds'] for _,c in blocks),wall_ms_per_frame=1000*sum(c['wall_seconds'] for _,c in blocks)/n,inference_ms_per_frame=1000*sum(c['inference_seconds'] for _,c in blocks)/n))
        assert sum(c['stop']-c['start'] for c in bench)==200; b={k:sum(c[k] for c in bench) for k in ('wall_seconds','inference_seconds')};record=dict(descriptor=name,n=200,sequence='d0',crop_rows=0,dimension=dim,cpu=env['cpu'],threads=threads,batch=a.batch,device=device,end_to_end_ms_per_frame=b['wall_seconds']*5,inference_ms_per_frame=b['inference_seconds']*5,**meta)
        atomic_json(out/f'{name}_report.json',dict(model=meta,sequences=reports,benchmark=record,images_exported=False));return record
    def already(name,full):
        f=out/f'{name}_report.json'
        if not f.exists():return None
        r=json.loads(f.read_text());assert r['benchmark']['threads']==threads and r['benchmark']['batch']==a.batch
        if full:
            assert len(r['sequences'])==3
            for v in r['sequences']:
                d=v['sequence'];dest=data/f'{d}_{name}.npy';assert sha(dest)==v['sha256'] and v['pose_sha256']==spec[d]['pose_sha256'];check(np.load(dest,allow_pickle=False),spec[d]['n'],DIMS[name],True)
        print('Verified completed model:',name,flush=True);return r['benchmark']
    results=[]
    with threadpool_limits(limits=threads):
        # Prioritize the official MegaLoc. No substitutions if loading/inference fails.
        for name in ('megaloc','mixvpr'):
            full=a.mode=='gpu';r=already(name,full)
            if r is None:
                w=cache/name;w.mkdir(exist_ok=True)
                if name=='megaloc':enc,tf,meta=model_setup(w,device,a.batch,json.loads((ROOT/'model_provenance.json').read_text()),raw_float32=True)
                else:enc,tf,meta=mix_setup(w,a.weights or w/'mixvpr_4096.ckpt',device,validate_each=False)
                # Preserve official transforms and float32 computations; no quantized or approximate inference.
                r=run_model(name,lambda ps:pilpre(ps,tf),enc,{'git_commit':meta['git_commit'],'weights_sha256':meta['weights_sha256'],'input_resolution':'322x322' if name=='megaloc' else '320x320','official_provenance':meta},full);del enc,tf
                import gc;gc.collect()
            results.append(r)
        if a.mode=='gpu':
            print('GPU EXTRACTION COMPLETE',flush=True)
            return
        for name in ('hog','resnet101'):
            r=already(name,False)
            if r is not None:results.append(r);continue
            def readcv(f,size):
                im=cv2.imread(str(f),cv2.IMREAD_COLOR);assert im is not None,str(f);return cv2.resize(im,size,interpolation=cv2.INTER_AREA)
            if name=='hog':
                from skimage.feature import hog
                with np.load(data/'hog_pca.npz',allow_pickle=False) as z:mean=z['mean'].astype(np.float32);components=z['components'].astype(np.float32)
                assert mean.shape==(18972,) and components.shape==(1024,18972)
                def pre(ps):return [cv2.cvtColor(readcv(f,(960,540)),cv2.COLOR_BGR2GRAY) for f in ps]
                def enc(xs):
                    raw=np.asarray([hog(g,orientations=9,pixels_per_cell=(30,30),cells_per_block=(2,2),feature_vector=True) for g in xs],dtype=np.float32);return (raw-mean)@components.T
                meta=dict(input_resolution='960x540',pca_sha256=PCA_SHA,weights='none; frozen original d0 PCA')
            else:
                from torchvision.models import ResNet101_Weights
                w=ResNet101_Weights.IMAGENET1K_V2;net=torchvision.models.resnet101(weights=w);net.fc=torch.nn.Identity();net.eval().cpu();mean=torch.tensor([.485,.456,.406]).view(1,3,1,1);std=torch.tensor([.229,.224,.225]).view(1,3,1,1)
                def pre(ps):return torch.from_numpy(np.stack([readcv(f,(640,360))[:,:,::-1] for f in ps]).copy()).permute(0,3,1,2).float()/255
                @torch.inference_mode()
                def enc(x):return net((x-mean)/std).cpu().numpy()
                meta=dict(input_resolution='640x360',weights=str(w),weights_url=w.url)
            r=run_model(name,pre,enc,meta,False);results.append(r)
    # All timings: local JPEG decode, official preprocessing, encoder and float16 conversion;
    # excludes model load, warmup, integrity checks and output writes. HOG encoder includes PCA.
    atomic_json(out/'cpu_descriptor_cost.json',dict(records=results,environment=env,frame_indices=list(range(200)),pose_sha256=spec['d0']['pose_sha256'],timing='Same first 200 d0 rows; serial batch preparation then CPU forward; inference includes feature calculation/PCA or neural forward (and CPU output materialization); end-to-end includes decode and preprocessing. No disk writes/downloads/model load/warmup. All four descriptors are measured in dedicated CPU-only passes on the same 200 rows.',images_exported=False))
    keys=['descriptor','sequence','n','dimension','cpu','threads','batch','device','crop_rows','input_resolution','end_to_end_ms_per_frame','inference_ms_per_frame'];
    with (out/'cpu_descriptor_cost.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,keys,extrasaction='ignore');w.writeheader();w.writerows(results)
    lines=['# P3.2 IDD — four descriptors and CPU benchmark','',f"CPU: {env['cpu']}; threads: {threads}; batch: {a.batch}. All 3,111 original IDD frames, zero crop. Original HOG and ResNet101 arrays preserved. This report contains CPU timings only.",'','| Descriptor | Dimension | CPU end-to-end ms/frame | CPU inference ms/frame |','|---|---:|---:|---:|']
    lines.extend(f"| {r['descriptor']} | {r['dimension']} | {r['end_to_end_ms_per_frame']:.3f} | {r['inference_ms_per_frame']:.3f} |" for r in results);lines+=['','Timing scope: same first 200 retained d0 images; warmup excluded; no raw image export.'];(out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('CPU BENCHMARK COMPLETE',out/'cpu_descriptor_cost.csv',flush=True)
if __name__=='__main__':main()
