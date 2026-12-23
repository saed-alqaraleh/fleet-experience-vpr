"""Extract only explicitly expected input files; verify every byte before inference."""
from pathlib import Path,PurePosixPath
import argparse,json,zipfile,shutil,hashlib,os
from extract_megaloc import sha,rows,get_idd_paths
ROOT=Path(__file__).resolve().parent

def stage(archive,dest):
    dest.mkdir(parents=True,exist_ok=True)
    expected={'original_idd.zip'}
    for d in ('d0','d1','d2'):
        expected.update({f'Primary/{d}/{split}.csv' for split in ('train','val')})
        expected.update(f"Primary/{d}/leftCamImgs/{int(r['image_idx']):07d}.jpg" for r in rows(ROOT/'manifests'/f'{d}_poses.csv'))
    with zipfile.ZipFile(archive) as z:
        m=json.loads(z.read('input_manifest.json'));assert set(m)==expected
        assert len(z.namelist())==len(expected)+1 and set(z.namelist())==expected|{'input_manifest.json'}
        for name,h in m.items():
            f=dest.joinpath(*PurePosixPath(name).parts);f.parent.mkdir(parents=True,exist_ok=True)
            if f.is_file() and sha(f)==h:continue
            tmp=f.with_suffix(f.suffix+'.tmp')
            with z.open(name) as src,tmp.open('wb') as out:shutil.copyfileobj(src,out)
            assert sha(tmp)==h,name;os.replace(tmp,f)
        (dest/'input_manifest.json').write_text(json.dumps(m,sort_keys=True,indent=2))
    for d in ('d0','d1','d2'):get_idd_paths(dest/'Primary',d,rows(ROOT/'manifests'/f'{d}_poses.csv'))
    print('Verified exact 3111 images, source CSVs and original archive',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('dest',type=Path);a=p.parse_args();stage(a.archive,a.dest)
