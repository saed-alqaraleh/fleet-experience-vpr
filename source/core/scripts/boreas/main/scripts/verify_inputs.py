import argparse,hashlib,json,os,platform,sys
from pathlib import Path
from importlib.metadata import version
ROOT=Path(__file__).resolve().parents[1]
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('data',type=Path);a=p.parse_args()
 m=json.loads((ROOT/'input_manifest.json').read_text());assert len(m)==28
 for name,expected in m.items():
  f=a.data/name;f=f if f.exists() else f.with_suffix('.npy.bin');assert digest(f)==expected,name
 for name,expected in json.loads((ROOT/'source_manifest.json').read_text()).items():assert digest(ROOT/name)==expected,name
 print('Verified all 28 immutable input hashes and original MFVL source hashes.',flush=True)
if __name__=='__main__':main()
