"""Verify completion and package only numerical results, scripts, and descriptors."""
from pathlib import Path
import argparse, json, zipfile, hashlib, os,csv
import numpy as np
from extract_megaloc import sha, atomic_json
ROOT=Path(__file__).resolve().parent

def main(out):
    gpu=out/'gpu';cpu=out/'cpu_benchmark';match=out/'matching';data=gpu/'data'
    audit=json.loads((match/'audit.json').read_text());assert audit['complete'] and audit['groups']==48 and audit['rows']==696 and audit['geographic_and_metric_replays']==696
    bench=json.loads((cpu/'cpu_descriptor_cost.json').read_text());assert len(bench['records'])==4 and {r['descriptor'] for r in bench['records']}=={'hog','resnet101','mixvpr','megaloc'}
    assert all(r['device']=='cpu' and r['n']==200 and r['crop_rows']==0 and 0<r['inference_ms_per_frame']<=r['end_to_end_ms_per_frame'] for r in bench['records'])
    assert len({(r['cpu'],r['threads'],r['batch']) for r in bench['records']})==1
    spec=json.loads((ROOT/'manifests/manifest.json').read_text())['idd'];desc=[];e=[]
    for name,dim in [('megaloc',8448),('mixvpr',4096)]:
        rep=json.loads((gpu/f'{name}_report.json').read_text());assert rep['benchmark']['device']=='cuda' and len(rep['sequences'])==3
        for r in rep['sequences']:
            d=r['sequence'];f=data/f'{d}_{name}.npy';a=np.load(f,allow_pickle=False);assert sha(f)==r['sha256']==audit['inputs'][f.name] and a.shape==(spec[d]['n'],dim) and a.dtype==np.float16 and np.isfinite(a).all() and np.max(np.abs(np.linalg.norm(a.astype(np.float32),axis=1)-1))<.001 and r['crop_rows']==0
            desc.append((f,f.name));e.append((name,r))
    desc += [(data/f'{d}_poses.csv',f'{d}_poses.csv') for d in spec]
    files=[]
    for sub in (gpu,cpu):
        files.extend((p,str(p.relative_to(out))) for p in sub.glob('*') if p.is_file() and p.suffix in ('.json','.csv','.md') and p.name!='image_identity.json')
    files.extend((p,str(p.relative_to(out))) for p in match.rglob('*') if p.is_file())
    files.extend((p,'scripts/'+str(p.relative_to(ROOT))) for p in ROOT.rglob('*') if p.is_file() and p.suffix in ('.py','.md','.json','.csv','.txt') and '__pycache__' not in p.parts)
    def bundle(dest,entries):
        tmp=dest.with_suffix('.tmp');lines=[]
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for f,n in entries:z.write(f,n);lines.append(sha(f)+'  '+n)
            z.writestr('SHA256SUMS.txt','\n'.join(lines)+'\n')
        with zipfile.ZipFile(tmp) as z:
            assert z.testzip() is None
            for line in lines:
                h,n=line.split('  ',1);assert hashlib.sha256(z.read(n)).hexdigest()==h
        os.replace(tmp,dest)
    lines=['# P3.2 — IDD final four-descriptor evaluation','','All 3,111 exact original frames; zero crop. GPU float32 extraction for the two new descriptors, float16 storage. CPU-only matching and CPU-only benchmark. No raw images are included in deliverables.','','## GPU extraction','', '| Descriptor | Drive | Frames | Dimension | End-to-end ms/frame | Inference ms/frame |','|---|---|---:|---:|---:|---:|']
    for name,r in e:lines.append(f"| {name} | {r['sequence']} | {r['n']} | {r['shape'][1]} | {r['wall_ms_per_frame']:.3f} | {r['inference_ms_per_frame']:.3f} |")
    lines+=['','## CPU-only descriptor benchmark','',f"CPU: {bench['records'][0]['cpu']}; threads {bench['records'][0]['threads']}; batch {bench['records'][0]['batch']}. Same first 200 retained d0 images for every descriptor.",'','| Descriptor | Dimension | End-to-end ms/frame | Inference ms/frame |','|---|---:|---:|---:|']
    for r in bench['records']:lines.append(f"| {r['descriptor']} | {r['dimension']} | {r['end_to_end_ms_per_frame']:.3f} | {r['inference_ms_per_frame']:.3f} |")
    lines+=['','## Matching results','',(match/'report.md').read_text()]
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');files.append((out/'report.md','report.md'))
    bundle(out/'P3_2_IDD_results_and_code.zip',files);bundle(out/'P3_2_IDD_new_descriptors.zip',desc+[(gpu/f'{n}_report.json',f'{n}_report.json') for n in ('megaloc','mixvpr')]);atomic_json(out/'COMPLETE.json',dict(complete=True,groups=48,records=696,cpu_benchmark_frames=200,archives={n:sha(out/n) for n in ('P3_2_IDD_results_and_code.zip','P3_2_IDD_new_descriptors.zip')}));print('COMPLETE',out,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();main(a.out)
