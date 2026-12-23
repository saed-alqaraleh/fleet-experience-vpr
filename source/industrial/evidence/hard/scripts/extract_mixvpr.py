"""Official frozen MixVPR, exact original IDD rows, zero crop, CPU-only default."""
from extract_megaloc import get_idd_paths, rows, sha, atomic_json
from pathlib import Path
import argparse, importlib.util, json, os, subprocess, time, platform, zipfile
import numpy as np
from PIL import Image
COMMIT='4043915cef24818003ece1a8112bc8a24e69abe0'; WEIGHTS_SHA='97528606773e9920e93ca4d211daeabf1c7312480f38b45379ee5551a1b4dd24'
ROOT=Path(__file__).resolve().parent

def setup(work,checkpoint,device='cpu',validate_each=True):
    import torch,gdown
    from torchvision.transforms import Compose, Resize, ToTensor, Normalize, InterpolationMode
    repo=work/'MixVPR';work.mkdir(parents=True,exist_ok=True)
    if not repo.exists():
        subprocess.run(['git','init',str(repo)],check=True)
        subprocess.run(['git','-C',str(repo),'fetch','--depth','1','https://github.com/amaralibey/MixVPR.git',COMMIT],check=True)
        subprocess.run(['git','-C',str(repo),'checkout','--detach','FETCH_HEAD'],check=True)
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==COMMIT
    assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--untracked-files=no'],text=True).strip()
    if not checkpoint.exists():
        tmp=checkpoint.with_suffix('.part');gdown.download(id='1vuz3PvnR7vxnDDLQrdHJaOA04SQrtk5L',output=str(tmp),quiet=False);assert sha(tmp)==WEIGHTS_SHA;os.replace(tmp,checkpoint)
    assert sha(checkpoint)==WEIGHTS_SHA,'MixVPR weight hash mismatch'
    def module(name,path):
        spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
    backbone=module('mix_backbone',repo/'models/backbones/resnet.py');agg=module('mix_agg',repo/'models/aggregators/mixvpr.py')
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__();self.backbone=backbone.ResNet('resnet50',pretrained=False,layers_to_crop=[4]);self.aggregator=agg.MixVPR(in_channels=1024,in_h=20,in_w=20,out_channels=1024,mix_depth=4,mlp_ratio=1,out_rows=4)
        def forward(self,x):return self.aggregator(self.backbone(x))
    m=Net();state=torch.load(checkpoint,map_location='cpu',weights_only=True);m.load_state_dict(state.get('state_dict',state),strict=True);m.requires_grad_(False).eval().to(device)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    tf=Compose([Resize((320,320),interpolation=InterpolationMode.BICUBIC),ToTensor(),Normalize([.485,.456,.406],[.229,.224,.225])])
    @torch.inference_mode()
    def infer(x):
        y=m(x.to(device));
        if device=='cuda':torch.cuda.synchronize()
        y=y.cpu().numpy()
        if validate_each:assert y.shape==(len(x),4096) and np.isfinite(y).all()
        return y
    z=infer(torch.zeros((1,3,320,320)));assert z.shape==(1,4096) and np.isfinite(z).all()
    return infer,tf,dict(git_commit=COMMIT,weights_sha256=WEIGHTS_SHA,dimension=4096,input_resolution=[320,320],preprocessing='RGB; bicubic resize; ToTensor; ImageNet Normalize; official output',device=device,torch=str(torch.__version__),python=platform.python_version())

def main():
    import torch
    p=argparse.ArgumentParser();p.add_argument('--primary',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--batch',type=int,default=8);p.add_argument('--threads',type=int,default=4);p.add_argument('--weights',type=Path);a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);infer,tf,meta=setup(out,a.weights or out/'mixvpr_4096.ckpt',a.device);meta.update(batch=a.batch,threads=a.threads,crop_bottom_rows=0,gpu=torch.cuda.get_device_name(0) if a.device=='cuda' else None)
    pin=out/'mixvpr_provenance.json';assert not pin.exists() or json.loads(pin.read_text())==meta;atomic_json(pin,meta)
    spec=json.loads((ROOT/'manifests/manifest.json').read_text())['idd'];report=[]
    for sid,m in spec.items():
        pp=ROOT/'manifests'/f'{sid}_poses.csv';assert sha(pp)==m['pose_sha256'];pose=rows(pp);paths=get_idd_paths(a.primary,sid,pose);assert len(paths)==m['n'];folder=out/'mix_checkpoints'/sid;folder.mkdir(parents=True,exist_ok=True);cfg=folder/'config.json';conf=dict(model=meta,pose_sha256=sha(pp),n=len(paths));assert not cfg.exists() or json.loads(cfg.read_text())==conf;atomic_json(cfg,conf)
        chunks=[];wall=inf=0
        for i in range(0,len(paths),a.batch):
            f=folder/f'{i:06d}.npz';n=min(a.batch,len(paths)-i)
            if not f.exists():
                t=time.perf_counter();ims=[]
                for path in paths[i:i+n]:
                    with Image.open(path) as im:ims.append(tf(im.convert('RGB')))
                x=torch.stack(ims);t1=time.perf_counter();y=infer(x).astype(np.float16);it=time.perf_counter()-t1;wt=time.perf_counter()-t
                with f.with_suffix('.tmp').open('wb') as fp:np.savez(fp,y=y,wall=wt,inf=it)
                os.replace(f.with_suffix('.tmp'),f)
            with np.load(f,allow_pickle=False) as z:
                y=z['y'];assert y.shape==(n,4096) and y.dtype==np.float16 and np.isfinite(y).all() and np.all(np.linalg.norm(y.astype(np.float32),axis=1)>0);chunks.append(y);wall+=float(z['wall']);inf+=float(z['inf'])
            if i%128==0:print(sid,i+n,'/',len(paths),flush=True)
        target=out/f'{sid}_mixvpr.npy';np.save(target,np.concatenate(chunks));report.append(dict(sequence=sid,n=len(paths),shape=[len(paths),4096],dtype='float16',sha256=sha(target),pose_sha256=sha(pp),wall_ms_per_frame=wall*1000/len(paths),inference_ms_per_frame=inf*1000/len(paths)))
    atomic_json(out/'mixvpr_extraction_report.json',dict(model=meta,sequences=report,images_exported=False));print('MixVPR extraction complete',flush=True)
if __name__=='__main__':main()
