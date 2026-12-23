"""P2.5b: change only admission cap and retirement; reuse frozen chronological pair predictions."""
from run_maintenance import *
from itertools import product
import shutil
VARIANTS={f'{m}-C{c}-{ret}':(m,c,ret) for m,c,ret in product(['M1','M3'],[2,3],['R-use','R-age'])}
COHORTS=['primary_4_12','night','snow','rain','night_primary','snow_primary','rain_primary','all_evaluated']

def extract_verified(zpath, dest):
 with zipfile.ZipFile(zpath) as z:
  assert z.testzip() is None
  items=[s.split('  ',1) for s in z.read('SHA256SUMS.txt').decode().splitlines() if s]
  assert len(items)==len(z.namelist())-1
  for h,n in items:assert hashlib.sha256(z.read(n)).hexdigest()==h,(zpath,n)
  z.extractall(dest)
 return len(items)

def prepare(base,work):
 old=work/'original';old.mkdir(parents=True,exist_ok=True)
 count=extract_verified(base/'Boreas_P2_5_final.zip',old)
 for d in DESCS:count+=extract_verified(base/f'Boreas_P2_5_final_traces_{d}.zip',old)
 assert all(sha(ROOT/n)==h for n,h in json.loads((ROOT/'source_manifest.json').read_text()).items())
 data=work/'data';data.mkdir(exist_ok=True)
 manifest=json.loads((ROOT/'input_manifest.json').read_text())
 with zipfile.ZipFile(base/'Boreas_P1_1_final.zip') as p1,zipfile.ZipFile(base/'Boreas_P2_1_final.zip') as p2:
  for n,h in manifest.items():
   if (base/n).exists():b=(base/n).read_bytes()
   elif (base/(n+'.bin')).exists():b=(base/(n+'.bin')).read_bytes()
   elif n in p1.namelist():b=p1.read(n)
   else:b=p2.read(n)
   assert hashlib.sha256(b).hexdigest()==h,n
   if n.endswith('_poses.csv'):(data/n).write_bytes(b)
 P={s:np.array([[float(r['latitude']),float(r['longitude'])] for r in csv.DictReader((data/f'{s}_poses.csv').open())]) for s in IDS}
 print('Verified',count,'original archive SHA entries, 48 inputs, 15 original source entries',flush=True)
 return old,P,count

def capped_storage(policy,rule,kb,q,rank,usage_history,novelty,history):
 m,cap,ret=VARIANTS[policy];add=m=='M1' or LABEL[q] not in {LABEL[r] for r in kb};counts={r:sum(u.get(r,0) for u in usage_history[-3:]) for r in kb};new=kb.copy();retired=None
 protected=next((r for r in sorted(kb) if LABEL[r]=='day-clear'),None) if rule=='L4' else None
 eligible=[r for r in kb if r!=protected]
 if add:
  if len(new)==cap:
   assert eligible
   retired=min(eligible,key=lambda r:(counts[r],r)) if ret=='R-use' else min(eligible);new.remove(retired)
  new.append(q)
 # preserve descriptive novelty fields from P2.5, not used for admission
 _,v=storage(m,kb,q,novelty,history,usage_history)
 return new,dict(v,retired=retired,store=add,usage_last3=counts,protected_anchor=protected,retirement_candidates=eligible if add and len(kb)==cap else [],cap=cap,admission=m,retirement_rule=ret)

def run(desc,old,P,out):
 op=old/'results/boreas';states={(m,l):([IDS[0]],[],[]) for m in VARIANTS for l in RULES};allrows=[];checks=Counter()
 for idx,q in enumerate(IDS[1:],2):
  pairs={r:pair_match(op,desc,q,r,None,P) for r in IDS[:idx-1]};checks['pairs']+=len(pairs);nearby={r:near(P[q],P[r]) for r in pairs};memo={};folder=out/'records'/desc/q;folder.mkdir(parents=True,exist_ok=True)
  oldrows=json.loads((op/'records'/desc/q/'complete.json').read_text());oldmap={(tuple(r['kb_before']),r['rule']):r for r in oldrows}
  block=[]
  for (policy,rule),(kb,hist,uh) in states.items():
   t=time.perf_counter();rank=sorted(kb,key=lambda r:(pairs[r][2]['median_best_cost'],r));rank_s=time.perf_counter()-t;key=(tuple(kb),rule);nov=pairs[rank[0]][2]['median_best_cost'];trace=folder/f'{policy}_{rule}.npz'
   if key not in memo:
    t=time.perf_counter();chosen,f,s,used,anchor,w,usage=localize(kb,rank,rule,pairs,P);fusion_s=time.perf_counter()-t
    t=time.perf_counter();refs=sorted(set(chosen));br=np.array([refs.index(r) for r in chosen]);e=ev.match_errors(br,f,P[q],[P[r] for r in refs]);nn=np.min(np.stack([nearby[r] for r in used]),axis=0);nnkb=np.min(np.stack([nearby[r] for r in kb]),axis=0)
    if key in oldmap:
     o=oldmap[key]
     with np.load(op/'records'/desc/q/f'{o["policy"]}_{rule}.npz',allow_pickle=False) as z:
      assert np.array_equal(z['matched_reference'],chosen) and np.array_equal(z['matched_frame'],f) and np.array_equal(z['score'],s) and np.allclose(z['error_m'],e,atol=1e-9,rtol=0)
      masks={k:z[k] for k in ['frame_R95','frame_R99','seg_R95','seg_R99']}
     metrics={k:v for k,v in o.items() if k in ['acc10','acc25'] or k.startswith(('frame_R','seg_R'))};diag=o['segmentation_diagnostics'];fusion_s=o['fusion_s'];checks['original_state_reuses']+=1
    else:
     metrics,masks,diag=score_metrics(s,e);checks['new_state_evaluations']+=1
    eval_s=time.perf_counter()-t;memo[key]=(chosen,f,s,used,anchor,w,usage,fusion_s,e,metrics,masks,diag,eval_s,nn,nnkb)
   chosen,f,s,used,anchor,w,usage,fusion_s,e,metrics,masks,diag,eval_s,nn,nnkb=memo[key]
   npz(trace,matched_reference=chosen,matched_frame=f,score=s,error_m=e,**masks)
   pair_s=sum(pairs[r][2]['wall_s'] for r in kb);row=dict(descriptor=desc,policy=policy,rule=rule,drive_index=idx,query=q,date=META[q]['date'],condition=LABEL[q],source_condition=META[q]['condition'],kb_size=len(kb),kb_before=kb.copy(),rank=rank,rank_medians=[pairs[r][2]['median_best_cost'] for r in rank],used=used,anchor=anchor,witnesses=w,usage=usage,novelty=nov,**metrics,coverage10=float((nn<=10).mean()),coverage25=float((nn<=25).mean()),kb_coverage25=float((nnkb<=25).mean()),pair_s=pair_s,ranking_s=rank_s,fusion_s=fusion_s,wall_s=pair_s+rank_s+fusion_s,evaluation_s=eval_s,segmentation_diagnostics=diag,trace_sha256=sha(trace))
   uh.append(usage);new,dec=capped_storage(policy,rule,kb,q,rank,uh,nov,hist);hist.append(nov);states[policy,rule]=(new,hist,uh);row.update(dec,kb_after=new,kb_size_after=len(new),stored_frames_after=sum(len(P[r]) for r in new),stored_descriptor_bytes_after=sum(len(P[r])*DIMS[desc]*2 for r in new));block.append(row)
  atomic(folder/'complete.json',block);allrows+=block;print(desc,idx,len(allrows),'rows',flush=True)
 atomic(out/f'maintenance_capped_{desc}.json',dict(status='complete',drive_order=IDS,records=allrows));atomic(out/f'run_checks_{desc}.json',dict(checks));return allrows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--base',type=Path,required=True);ap.add_argument('--work',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--descs',nargs='+',default=DESCS);ap.add_argument('--prepare-only',action='store_true');ap.add_argument('--reuse-prepared',action='store_true');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 if args.reuse_prepared:
  old=args.work/'original';P={s:np.array([[float(r['latitude']),float(r['longitude'])] for r in csv.DictReader((args.work/'data'/f'{s}_poses.csv').open())]) for s in IDS}
 else:
  old,P,count=prepare(args.base,args.work);atomic(args.out/'input_audit.json',dict(original_archive_checksums=count,input_hashes=48,source_hashes=len(json.loads((ROOT/'source_manifest.json').read_text()))))
 if not args.prepare_only:
  with threadpool_limits(limits=4):
   for d in args.descs:run(d,old,P,args.out)
if __name__=='__main__':main()
