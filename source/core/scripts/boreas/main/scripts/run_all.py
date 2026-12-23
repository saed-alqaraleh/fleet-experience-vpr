"""Full frozen P1.3 CPU run and ZIP. Safe restart on same benchmark specification."""
import argparse,hashlib,json,os,platform,sys,subprocess,zipfile,shutil
from pathlib import Path
from importlib.metadata import version
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 cpus=sorted(os.sched_getaffinity(0));assert len(cpus)>1,'At least two visible CPUs required for the one/all-core benchmark.'
 quota=Path('/sys/fs/cgroup/cpu.max');quota=quota.read_text().strip() if quota.exists() else 'not exposed'
 model=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'unknown')
 files=[*sorted((ROOT/'scripts').glob('*.py')),*sorted((ROOT/'mfvl').glob('*.py')),ROOT/'input_manifest.json',ROOT/'source_manifest.json']
 sig={'cpu':model,'logical_cpus':len(cpus),'cpu_quota':quota,'python':platform.python_version(),'versions':{x:version(x) for x in ['numpy','scipy','numba','threadpoolctl']},'source_hashes':{str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
 tag=hashlib.sha256(json.dumps(sig,sort_keys=True).encode()).hexdigest()[:12];dest=a.output/f'run_{tag}';dest.mkdir(parents=True,exist_ok=True);meta=dest/'environment.json'
 if meta.exists():assert json.loads(meta.read_text())==sig,'Benchmark environment changed.'
 else:meta.write_text(json.dumps(sig,indent=2))
 # All benchmark output remains in this machine/software-specific directory.
 env=os.environ.copy();env.update(P13_OUT=str(dest/'results/boreas'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS=str(len(cpus)),NUMBA_NUM_THREADS=str(len(cpus)),MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
 print('Output:',dest,'CPU:',model,'visible cores:',len(cpus),'quota:',quota,flush=True)
 def run(name,*args):subprocess.run([sys.executable,'-u',str(ROOT/'scripts'/name),*map(str,args)],env=env,check=True)
 run('verify_inputs.py',a.data);run('test_p13.py',a.data)
 try:
  # Run all-core first to preserve complete scientific metrics if later interrupted.
  run('run_boreas.py',a.data,'all','single','--reference','all','--cores','all')
  run('run_boreas.py',a.data,'all','single','--reference','all','--cores','one')
  run('benchmark_scaling.py',a.data,'--desc','mixvpr','--cores','both')
 finally:run('summarize.py')
 run('audit_p13.py',a.data,'--require-complete')
 for sub in ('scripts','mfvl'):
  for f in (ROOT/sub).glob('*.py'):
   (dest/sub).mkdir(exist_ok=True);shutil.copyfile(f,dest/sub/f.name)
 for n in ('input_manifest.json','source_manifest.json','README.md','requirements.txt'):shutil.copyfile(ROOT/n,dest/n)
 checksum=dest/'SHA256SUMS.txt';checksum.write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(dest))+'\n' for f in sorted(dest.rglob('*')) if f.is_file() and f!=checksum and not f.name.endswith(('.tmp','.part')) and '__pycache__' not in f.parts))
 archive=a.output/f'Boreas_P1_3_final_{tag}.zip';tmp=archive.with_suffix('.zip.part')
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
  for f in sorted(dest.rglob('*')):
   if f.is_file() and not f.name.endswith(('.tmp','.part')) and '__pycache__' not in f.parts:z.write(f,f.relative_to(dest))
 with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
 os.replace(tmp,archive);print('SUCCESS:',archive,flush=True)
if __name__=='__main__':main()
