"""Fresh chronological pair matching for four descriptors; replay the prescribed capped policies from these new pairs only."""
import argparse,json,platform,sys
from pathlib import Path
import run_maintenance as m
from threadpoolctl import threadpool_limits
from numba import set_num_threads
m.DESCS[:]=['megaloc','mixvpr','resnet101','hog'];m.DIMS['megaloc']=8448
import run_capped as c
import audit_and_present_capped as audit
p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path);p.add_argument('--cores',type=int,default=4);a=p.parse_args();P=m.verify(a.data);o=a.out/'results/boreas';o.mkdir(parents=True,exist_ok=True);co=a.out/'capped';co.mkdir(exist_ok=True);set_num_threads(a.cores)
with threadpool_limits(limits=a.cores):
 for d in m.DESCS:m.run_desc(a.data,o,d,P)
 rows,checks=m.audit(o,P);checks.update(complete=len(rows)==880,expected_rows=880);assert checks['complete'];m.summary(o,rows,checks,P)
 for d in m.DESCS:c.run(d,a.out,P,co)
 rows,checks=audit.audit(a.out,P,co,m.DESCS);assert checks['complete'];audit.present(a.out,rows,co);m.atomic(co/'independent_audit.json',checks)
