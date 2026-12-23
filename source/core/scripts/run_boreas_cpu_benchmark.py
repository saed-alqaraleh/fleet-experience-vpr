
RUN_BOREAS_CPU_BENCHMARK=True
def cpu_benchmark():
    import time, platform, importlib.util, subprocess, gc
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
    import torch, torchvision, cv2
    from PIL import Image
    from skimage.feature import hog
    from threadpoolctl import threadpool_limits
    assert not torch.cuda.is_available(),'Use a CPU runtime'
    torch.set_num_threads(2)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass
    cv2.setNumThreads(2)
    torch.set_float32_matmul_precision('highest')
    for package,mod in [('boto3','boto3'),('gdown','gdown'),('huggingface_hub','huggingface_hub'),('safetensors','safetensors')]:
        if importlib.util.find_spec(mod) is None:subprocess.check_call([sys.executable,'-m','pip','-q','install',package])
    from extract_megaloc import model_setup
    from extract_mixvpr import setup as mix_setup
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    expected_pca=EXPECTED_PCA
    with np.load(io.BytesIO(pca),allow_pickle=False) as v:
        mean=v['mean'].astype(np.float32);components=v['components'].astype(np.float32)
    assert mean.shape==(18972,) and components.shape==(1024,18972)
    pose=POSES[REF].iloc[:200].copy();assert list(pose.frame_index)==list(range(200))
    names=list(pose.image_name.astype(str))
    assert len(set(names))==200 and all(re.fullmatch(r'\d+\.png',n) for n in names)
    # Reuse any existing full-resolution April cache; otherwise fetch only the same 200 original PNGs.
    image_dir=Path('/content/P3_2b_april_200');image_dir.mkdir(exist_ok=True)
    caches=[ROOT/'P3_1_camera_frames'/'raw_cache'/REF,ROOT/REF/'camera',Path('/content')/REF/'camera']
    raw_root=ROOT/'P3_1_camera_frames'/'raw_cache'
    if raw_root.is_dir():
        caches.extend(p for p in raw_root.glob('**/'+REF) if p.is_dir())
    cached={}
    wanted=set(names)
    for folder in caches:
        if folder.is_dir():
            for p in folder.rglob('*.png'):
                if p.name in wanted and p.name not in cached:
                    try:
                        with Image.open(p) as im:
                            if im.size==(2448,2048):cached[p.name]=p
                    except OSError:pass
    print('Existing full-resolution April images located:',len(cached),flush=True)
    s3=boto3.client('s3',config=Config(signature_version=UNSIGNED,retries={'max_attempts':8,'mode':'standard'},connect_timeout=20,read_timeout=120))
    from concurrent.futures import ThreadPoolExecutor
    def fetch(n):
        p=image_dir/n
        if not p.exists():
            tmp=p.with_suffix('.part')
            if n in cached:shutil.copyfile(cached[n],tmp)
            else:s3.download_file('boreas',REF+'/camera/'+n,str(tmp))
            with Image.open(tmp) as im:assert im.size==(2448,2048),n;im.verify()
            os.replace(tmp,p)
        with Image.open(p) as im:assert im.size==(2448,2048),n
        return p
    with ThreadPoolExecutor(max_workers=8) as ex:paths=list(ex.map(fetch,names))
    frame_ids=[dict(frame_index=i,image_name=p.name,sha256=sha_file(p)) for i,p in enumerate(paths)]
    cpu=next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),platform.processor())
    env={'cpu_model':cpu,'threads':2,'batch':4,'device':'cpu','torch':str(torch.__version__),'torchvision':str(torchvision.__version__),'opencv':cv2.__version__,'numpy':np.__version__,'sequence':REF,'crop_bottom_rows':500,'pca_sha256':expected_pca,'pca_source':pca_source,'frame_ids':frame_ids,'visible_cpu_cores':len(os.sched_getaffinity(0)),'cpu_quota':Path('/sys/fs/cgroup/cpu.max').read_text().strip() if Path('/sys/fs/cgroup/cpu.max').exists() else None}
    cache=Path('/content/P3_2b_benchmark_models');cache.mkdir(exist_ok=True)
    with zipfile.ZipFile(MEGA) as v:pin=json.loads(read_member(v,'model_provenance.json'))
    def pilpre(ps,tf):
        ret=[]
        for p in ps:
            with Image.open(p) as im:
                im=im.convert('RGB');ret.append(tf(im.crop((0,0,2448,1548))))
        return torch.stack(ret)
    def readcv(p,size):
        im=cv2.imread(str(p),cv2.IMREAD_COLOR);assert im is not None and im.shape[:2]==(2048,2448)
        return cv2.resize(im[:1548],size,interpolation=cv2.INTER_AREA)
    results=[]
    def run(name,dim,pre,enc,meta):
        enc(pre(paths[:4]));wall=inf=0.;batch_times=[]
        for i in range(0,200,4):
            t=time.perf_counter();x=pre(paths[i:i+4]);ti=time.perf_counter();y=enc(x);ie=time.perf_counter()-ti;y=np.asarray(y,dtype=np.float16);we=time.perf_counter()-t
            assert y.shape==(4,dim) and np.isfinite(y).all()
            wall+=we;inf+=ie;batch_times.append({'first_frame':i,'wall_seconds':we,'inference_seconds':ie})
        row={'descriptor':name,'cpu_model':cpu,'threads':2,'end_to_end_ms_per_frame':wall*5,'inference_ms_per_frame':inf*5}
        results.append(row);save_json('E_'+name+'_benchmark.json',dict(row=row,metadata=meta,environment=env,batches=batch_times))
        print(row,flush=True)
    with threadpool_limits(limits=2):
        run('hog',1024,lambda ps:[cv2.cvtColor(readcv(p,(960,540)),cv2.COLOR_BGR2GRAY) for p in ps],
            lambda xs:(np.asarray([hog(g,orientations=9,pixels_per_cell=(30,30),cells_per_block=(2,2),feature_vector=True) for g in xs],dtype=np.float32)-mean)@components.T,
            {'pca_sha256':expected_pca,'resize':[960,540]})
        from torchvision.models import ResNet101_Weights
        w=ResNet101_Weights.IMAGENET1K_V2;net=torchvision.models.resnet101(weights=w);net.fc=torch.nn.Identity();net.eval().cpu()
        mu=torch.tensor([.485,.456,.406]).view(1,3,1,1);std=torch.tensor([.229,.224,.225]).view(1,3,1,1)
        @torch.inference_mode()
        def enc(x):return net((x-mu)/std).cpu().numpy()
        run('resnet101',2048,lambda ps:torch.from_numpy(np.stack([readcv(p,(640,360))[:,:,::-1] for p in ps]).copy()).permute(0,3,1,2).float()/255,enc,{'weights':str(w),'resize':[640,360]})
        del net,enc;gc.collect()
        wdir=cache/'mixvpr';wdir.mkdir(exist_ok=True)
        enc,tf,meta=mix_setup(wdir,wdir/'mixvpr_4096.ckpt','cpu',validate_each=False)
        run('mixvpr',4096,lambda ps:pilpre(ps,tf),enc,meta);del enc,tf;gc.collect()
        wdir=cache/'megaloc';wdir.mkdir(exist_ok=True)
        enc,tf,meta=model_setup(wdir,'cpu',4,pin,raw_float32=True)
        run('megaloc',8448,lambda ps:pilpre(ps,tf),enc,meta);del enc,tf;gc.collect()
    pd.DataFrame(results).to_csv(BENCH/'E_cpu_timing.csv',index=False)
    save_json('E_cpu_timing_provenance.json',env)
    return '4 descriptors, same April rows 0–199, CPU-only, batch 4, 2 threads; downloads/warmup/model loading excluded'
print(cpu_benchmark(),flush=True)
