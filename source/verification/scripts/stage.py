"""Link pre-existing files on a locally mounted project directory. No API or network calls."""
from pathlib import Path
import sys,hashlib,zipfile
root=Path(sys.argv[1]).resolve()
def link(src,dst):
    f=Path(dst)
    assert src.is_file(),src
    if not f.exists():
        f.parent.mkdir(parents=True,exist_ok=True)
        f.symlink_to(src)
for line in (Path(__file__).parent/'inputs.sha256').read_text().splitlines():
    h,name=line.split('  ',1);base=root/'P3_2_consistent_fresh_cpu_fixed_t2'
    if name=='data.zip':src=root/'P3_2b_FINAL_DELIVERY/P3_2b_A_D_results.zip'
    elif name.startswith('pairs/'):src=base/'storage/results/boreas'/name
    elif name.startswith('det_'):
        _,d,q,l,p,i=name[:-4].split('_')
        src=base/'detours/records'/d/q/(l+'_'+p)/['B_anchor_witness.npz','A1_maxflow.npz'][int(i)]
    elif name.startswith('boreas-'):src=root/'P3_3_approved_preflight_v2'/name
    elif name in ['snow.csv','segments.csv']:src=root/'P3_3_Industrial_supplement'/('bootstrap_segments.csv' if name.startswith('segments') else 'hard_trust_combined.csv')
    else:src=root/('P3_3_Industrial_supplement' if name.startswith('01') else 'P3_3_industrial_hard')/'matches'/name[3:]
    link(src,name)
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
with zipfile.ZipFile('data.zip') as z:
    for f in z.namelist():assert Path('dat').resolve() in (Path('dat')/f).resolve().parents
    z.extractall('dat')
