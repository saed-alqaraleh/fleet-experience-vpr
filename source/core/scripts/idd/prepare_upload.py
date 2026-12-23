"""Build private Colab input archive; exact original JPEG bytes, no resampling."""
import argparse, json, os, zipfile
from pathlib import Path
from extract_megaloc import get_idd_paths, rows, sha
from run_hybrid import PCA_SHA
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--primary',type=Path,required=True);p.add_argument('--original-idd',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    spec=json.loads((ROOT/'manifests/manifest.json').read_text())['idd']
    paths={}
    with zipfile.ZipFile(a.original_idd) as z:
        import hashlib
        for d,m in spec.items():
            for suffix in ('poses.csv','hog.npy','resnet101.npy'):
                key={'poses.csv':'pose_sha256','hog.npy':'hog_sha256','resnet101.npy':'resnet101_sha256'}[suffix];assert hashlib.sha256(z.read(f'{d}_{suffix}')).hexdigest()==m[key]
            pose=ROOT/'manifests'/f'{d}_poses.csv';assert sha(pose)==m['pose_sha256'];paths[d]=get_idd_paths(a.primary,d,rows(pose))
        assert hashlib.sha256(z.read('hog_pca.npz')).hexdigest()==PCA_SHA
    a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix('.tmp');manifest={}
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        def put(f,n):
            z.write(f,n);manifest[n]=sha(f)
        put(a.original_idd,'original_idd.zip')
        for d,ps in paths.items():
            for split in ('train','val'):put(a.primary/d/(split+'.csv'),f'Primary/{d}/{split}.csv')
            for f in ps:put(f,f'Primary/{d}/leftCamImgs/{f.name}')
            print(d,len(ps),'exact JPEGs packed',flush=True)
        assert sum(len(x) for x in paths.values())==3111
        z.writestr('input_manifest.json',json.dumps(manifest,sort_keys=True,indent=2))
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    os.replace(tmp,a.out);print('READY',a.out,'bytes',a.out.stat().st_size,'SHA256',sha(a.out),flush=True)
if __name__=='__main__':main()
