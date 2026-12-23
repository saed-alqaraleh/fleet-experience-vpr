"""P2.5: causal chronological experience maintenance using immutable MFVL."""
import argparse,csv,json,os,platform,sys,time,zipfile,hashlib
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from threadpoolctl import threadpool_limits
from mfvl import maxflow_linker as mf,confidence as cf,evaluate as ev
from maintenance_helpers import sha,atomic,npz,write_csv,near,label,segment_fast
from segment_frontier import frontier,selftest
POOL=sorted(list(csv.DictReader((ROOT/'pool_source.csv').open())),key=lambda r:r['sequence']);IDS=[r['sequence'] for r in POOL];LABEL={r['sequence']:label(r['tags']) for r in POOL};META={r['sequence']:r for r in POOL};DESCS=['mixvpr','resnet101','hog'];DIMS=dict(zip(DESCS,[4096,2048,1024]));POLICIES=['M0','M1','M2','M3','M4'];RULES=['L1','L2','L3','L4']
assert len(IDS)==12 and len(set(IDS))==12

def verify(data):
 manifest=json.loads((ROOT/'input_manifest.json').read_text());assert len(manifest)==48
 for n,h in manifest.items():assert sha(data/n)==h,n
 with zipfile.ZipFile(ROOT/'mfvl_updated.zip') as z:
  assert z.testzip() is None
  for p in (ROOT/'mfvl').glob('*.py'):assert z.read('mfvl/mfvl/'+p.name)==p.read_bytes(),p
 for n,h in json.loads((ROOT/'source_manifest.json').read_text()).items():assert sha(ROOT/n)==h,n
 P={s:np.array([[float(r['latitude']),float(r['longitude'])] for r in csv.DictReader((data/f'{s}_poses.csv').open())]) for s in IDS};assert all(len(P[s])==int(META[s]['retained_frames']) and np.isfinite(P[s]).all() for s in IDS)
 print('48 input hashes and exact updated MFVL source verified',flush=True);return P

def pair_match(out,desc,q,r,D,P):
 p=out/'pairs'/desc/q/(r+'.npz');meta=p.with_suffix('.json')
 if meta.exists() and p.exists():
  m=json.loads(meta.read_text());assert m['sha256']==sha(p) and m['query']==q and m['reference']==r
 else:
  assert D is not None,'Missing pair for audit'
  t=time.perf_counter();cm=mf.cosine_cost(D[q],D[r]);tc=time.perf_counter()-t
  t=time.perf_counter();cen=mf.coarse_to_fine_centres(cm,factor=3,k_coarse=100);cc=time.perf_counter()-t
  t=time.perf_counter();res=mf.link_windowed([cm],30,eta=.1,centres=[cen]);ts=time.perf_counter()-t
  f=res.best_frame;s=res.best_cost;assert f.shape==s.shape==(len(P[q]),) and ((f>=0)&(f<len(P[r]))).all() and np.isfinite(s).all()
  npz(p,frame=f,cost=s);m=dict(descriptor=desc,query=q,reference=r,median_best_cost=float(np.median(s)),cosine_s=tc,centre_s=cc,solve_s=ts,wall_s=tc+cc+ts,sha256=sha(p));atomic(meta,m);print(desc,q,'against',r,f'{m["wall_s"]:.2f}s',flush=True)
 with np.load(p,allow_pickle=False) as z:f=z['frame'];s=z['cost']
 assert f.shape==s.shape==(len(P[q]),) and ((f>=0)&(f<len(P[r]))).all() and np.isfinite(s).all() and m['median_best_cost']==float(np.median(s));return f,s,m

def localize(kb,rank,rule,pairs,P):
 if rule in ('L1','L2'):
  used=sorted(kb if rule=='L1' else rank[:2]);F=np.stack([pairs[r][0] for r in used]);C=np.stack([pairs[r][1] for r in used]);j=np.arange(F.shape[1]);b=C.argmin(0);f=F[b,j];cost=C[b,j];res=mf.LinkResult(F,C,b,f,cost);score=cf.confidence_score(res,[P[r] for r in used],a=1. if len(used)>1 else 0.);chosen=np.asarray(used)[b];anchor=None;w=[];usage=dict(Counter(chosen.tolist()))
 else:
  anchor=rank[0] if rule=='L3' else next((r for r in sorted(kb) if LABEL[r]=='day-clear'),rank[0]);w=[r for r in rank if r!=anchor][:2];used=[anchor]+w;f,cost,_=pairs[anchor];chosen=np.full(len(f),anchor);score=cf.anchor_witness_score(cost,P[anchor][f],[P[r][pairs[r][0]] for r in w],a=1.,d0=25.) if w else cost.astype(float).copy();usage={anchor:1}
 return chosen,f,score,used,anchor,w,usage

def score_metrics(s,e):
 s=np.asarray(s,float);good=e<=25;n=len(e);assert np.isfinite(s).all() and np.isfinite(e).all();o=np.argsort(s,kind='stable');ix=np.r_[np.flatnonzero(np.diff(s[o])>0),n-1];a=ix+1;tp=np.cumsum(good[o])[ix];prec=tp/a;rec=tp/n
 c,diag=frontier(s,good,np.ones(n,bool),np.ones(n,bool),.5)
 row={'acc10':float((e<=10).mean()),'acc25':float(good.mean())};masks={}
 for rule in ('frame','seg'):
  for pp in (95,99):
   if rule=='frame':
    candidates=np.flatnonzero(prec>=pp/100);i=max(candidates,key=lambda k:(rec[k],a[k])) if len(candidates) else None;t=float(s[o[ix[i]]]) if i is not None and tp[i]>0 else None
   else:
    candidates=[i for i,p in enumerate(c['precision']) if p>=pp/100];i=max(candidates,key=lambda k:(c['recall'][k],c['accepted'][k]));t=c['threshold'][i] if c['recall'][i]>0 else None
   mask=np.zeros(n,bool) if t is None else (s<=t if rule=='frame' else cf.segment_no_match(s,t,.5));r=float((mask&good).sum()/n);p=float((mask&good).sum()/mask.sum()) if mask.any() else 1.
   assert p>=pp/100 and (t is None or abs(r-(rec[i] if rule=='frame' else c['recall'][i]))<1e-12)
   key=f'{rule}_R{pp}';row[key]=r;row[key+'_tau']=t;row[key+'_precision']=p;row[key+'_accepted']=int(mask.sum());masks[key]=mask
 return row,masks,diag

def storage(policy,kb,q,novelty,history,usage_history):
 if not history:threshold=novelty
 elif len(history)==1:threshold=history[0]
 else:threshold=float(np.percentile(history,75))
 novel=bool(novelty>threshold);add=policy=='M1' or (policy in ('M2','M4') and novel) or (policy=='M3' and LABEL[q] not in {LABEL[r] for r in kb});retired=None;counts={r:sum(u.get(r,0) for u in usage_history[-3:]) for r in kb};new=kb.copy()
 if add:
  if policy=='M4' and len(new)>=4:retired=min(new,key=lambda r:(counts[r],r));new.remove(retired)
  new.append(q)
 return new,dict(store=bool(add),retired=retired,novelty_threshold=threshold,novel=novel,usage_last3=counts)

def run_desc(data,out,desc,P,max_query=12):
 D={s:np.load(data/f'{s}_{desc}.npy',allow_pickle=False) for s in IDS};assert all(x.shape==(len(P[s]),DIMS[desc]) and x.dtype==np.float16 and np.isfinite(x).all() for s,x in D.items());D={s:x.astype(np.float32) for s,x in D.items()}
 state={(m,l):([IDS[0]],[],[]) for m in POLICIES for l in RULES}
 for idx,q in enumerate(IDS[1:max_query],2):
  group=out/'records'/desc/q;done=group/'complete.json';group.mkdir(parents=True,exist_ok=True)
  pairs={r:pair_match(out,desc,q,r,D,P) for r in IDS[:idx-1]};nearby={r:near(P[q],P[r]) for r in pairs};memo={};rows=[]
  if done.exists():
   saved=json.loads(done.read_text());assert len(saved)==20;saved={(x['policy'],x['rule']):x for x in saved}
  else:saved=None
  for policy in POLICIES:
   for rule in RULES:
    kb,history,uh=state[policy,rule];assert all(r<q for r in kb)
    t=time.perf_counter();rank=sorted(kb,key=lambda r:(pairs[r][2]['median_best_cost'],r));rank_s=time.perf_counter()-t;novelty=pairs[rank[0]][2]['median_best_cost'];key=(tuple(kb),rule);trace=group/f'{policy}_{rule}.npz'
    if saved is not None:
     row=saved[policy,rule];assert row['kb_before']==kb and row['rank']==rank and row['trace_sha256']==sha(trace);usage=row['usage'];assert row['novelty']==novelty
    else:
     if key not in memo:
      t=time.perf_counter();chosen,f,s,used,anchor,w,usage=localize(kb,rank,rule,pairs,P);fusion_s=time.perf_counter()-t
      t=time.perf_counter();e=np.empty(len(f))
      for r in set(chosen):
       a=chosen==r;e[a]=ev.haversine(P[q][a,0],P[q][a,1],P[r][f[a],0],P[r][f[a],1])
      metrics,masks,diag=score_metrics(s,e);eval_s=time.perf_counter()-t;nn=np.min(np.stack([nearby[r] for r in used]),axis=0);nnkb=np.min(np.stack([nearby[r] for r in kb]),axis=0);memo[key]=(chosen,f,s,used,anchor,w,usage,fusion_s,e,metrics,masks,diag,eval_s,nn,nnkb)
     chosen,f,s,used,anchor,w,usage,fusion_s,e,metrics,masks,diag,eval_s,nn,nnkb=memo[key]
     npz(trace,matched_reference=chosen,matched_frame=f,score=s,error_m=e,**masks)
     pair_s=sum(pairs[r][2]['wall_s'] for r in kb);row=dict(descriptor=desc,policy=policy,rule=rule,drive_index=idx,query=q,date=META[q]['date'],condition=LABEL[q],source_condition=META[q]['condition'],kb_size=len(kb),kb_before=kb.copy(),rank=rank,rank_medians=[pairs[r][2]['median_best_cost'] for r in rank],used=used,anchor=anchor,witnesses=w,usage=usage,novelty=novelty,**metrics,coverage10=float((nn<=10).mean()),coverage25=float((nn<=25).mean()),kb_coverage25=float((nnkb<=25).mean()),pair_s=pair_s,ranking_s=rank_s,fusion_s=fusion_s,wall_s=pair_s+rank_s+fusion_s,evaluation_s=eval_s,segmentation_diagnostics=diag,trace_sha256=sha(trace))
    uh.append(usage);new,decision=storage(policy,kb,q,novelty,history,uh);history.append(novelty);state[policy,rule]=(new,history,uh)
    expected=dict(**decision,kb_after=new,kb_size_after=len(new),stored_frames_after=sum(len(P[r]) for r in new),stored_descriptor_bytes_after=sum(len(P[r])*DIMS[desc]*2 for r in new))
    if saved is not None:assert all(row[k]==v for k,v in expected.items()),(policy,rule,q)
    else:row.update(expected)
    rows.append(row)
  if not saved:atomic(done,rows)
  print(desc,idx,q,'20 policy/rule rows complete',flush=True)

def audit(out,P):
 rows=[];checks=Counter()
 for desc in DESCS:
  states={(m,l):([IDS[0]],[],[]) for m in POLICIES for l in RULES}
  for idx,q in enumerate(IDS[1:],2):
   folder=out/'records'/desc/q;done=folder/'complete.json'
   if not done.exists():break
   block=json.loads(done.read_text());assert len(block)==20 and {(r['policy'],r['rule']) for r in block}==set(states);pairs={r:pair_match(out,desc,q,r,None,P) for r in IDS[:idx-1]};checks['pairs']+=len(pairs)
   memo={};nearby={r:near(P[q],P[r]) for r in pairs}
   for row in block:
    pol,rule=row['policy'],row['rule'];kb,hist,uh=states[pol,rule];assert row['kb_before']==kb and row['kb_size']==len(kb) and all(r<q for r in kb);rank=sorted(kb,key=lambda r:(float(np.median(pairs[r][1])),r));assert rank==row['rank'] and row['rank_medians']==[pairs[r][2]['median_best_cost'] for r in rank];checks['causal_ranking']+=1
    key=(tuple(kb),rule)
    if key not in memo:
     chosen,f,s,used,anchor,w,usage=localize(kb,rank,rule,pairs,P);refs=sorted(set(chosen));br=np.array([refs.index(r) for r in chosen]);e=ev.match_errors(br,f,P[q],[P[r] for r in refs]);good=e<=25;n=len(e);o=np.argsort(s,kind='stable');i=np.r_[np.flatnonzero(np.diff(s[o])>0),n-1];tp=np.cumsum(good[o])[i];pr=tp/(i+1);masks={};metrics={}
     for tag in ('frame','seg'):
      for pp in (95,99):
       k=f'{tag}_R{pp}';tau=row[k+'_tau'];mask=np.zeros(n,bool) if tau is None else (s<=tau if tag=='frame' else cf.segment_no_match(s,tau,.5));r=float((mask&good).sum()/n);p=float((mask&good).sum()/mask.sum()) if mask.any() else 1.;assert p>=pp/100;metrics[k]=(tau,r,p,int(mask.sum()));masks[k]=mask
       if tag=='frame':assert r==float(max(tp[pr>=pp/100],default=0)/n)
     memo[key]=(chosen,f,s,used,anchor,w,usage,e,metrics,masks)
    chosen,f,s,used,anchor,w,usage,e,metrics,masks=memo[key];assert used==row['used'] and anchor==row['anchor'] and w==row['witnesses'] and usage==row['usage'];trace=folder/f'{pol}_{rule}.npz';assert sha(trace)==row['trace_sha256']
    with np.load(trace,allow_pickle=False) as z:
     assert np.array_equal(z['matched_reference'],chosen) and np.array_equal(z['matched_frame'],f) and np.array_equal(z['score'],s);assert np.allclose(e,z['error_m'],atol=1e-9,rtol=0);assert row['acc10']==float((e<=10).mean()) and row['acc25']==float((e<=25).mean());checks['geographic_score_replay']+=1
     for k,(tau,r,p,a) in metrics.items():
      assert row[k+'_tau']==tau and row[k]==r and row[k+'_precision']==p and row[k+'_accepted']==a and np.array_equal(z[k],masks[k]);checks['threshold_replay']+=1
      if k.startswith('frame'):checks['frame_optimum']+=1
    nn=np.min(np.stack([nearby[r] for r in used]),axis=0);nnkb=np.min(np.stack([nearby[r] for r in kb]),axis=0);assert row['coverage10']==float((nn<=10).mean()) and row['coverage25']==float((nn<=25).mean()) and row['kb_coverage25']==float((nnkb<=25).mean())
    nov=float(np.median(pairs[rank[0]][1]));assert nov==row['novelty'];uh.append(usage);new,decision=storage(pol,kb,q,nov,hist,uh);assert all(row[k]==v for k,v in decision.items()) and row['kb_after']==new and (pol!='M4' or len(new)<=4);hist.append(nov);states[pol,rule]=(new,hist,uh);checks['storage_transition']+=1
    assert abs(row['pair_s']-sum(pairs[r][2]['wall_s'] for r in kb))<1e-9 and abs(row['wall_s']-row['pair_s']-row['ranking_s']-row['fusion_s'])<1e-9
    rows.append(row)
  print('AUDIT',desc,sum(r['descriptor']==desc for r in rows),flush=True)
 return rows,dict(checks,complete=len(rows)==660,rows=len(rows),expected_rows=660)

def summary(out,rows,checks,P):
 def flat(r):return {k:json.dumps(v,separators=(',',':')) if isinstance(v,(list,dict)) else v for k,v in r.items() if k!='segmentation_diagnostics'}
 write_csv(out/'per_drive.csv',[flat(r) for r in rows]);write_csv(out/'drive_order.csv',[dict(index=i,sequence=s,date=META[s]['date'],condition=LABEL[s],source_condition=META[s]['condition'],frames=len(P[s]),role='initial' if i==1 else 'warmup' if i<=3 else 'evaluation') for i,s in enumerate(IDS,1)])
 sums=[]
 for desc in DESCS:
  dr=[r for r in rows if r['descriptor']==desc];atomic(out/f'maintenance_{desc}.json',dict(status='complete' if len(dr)==220 else 'partial',drive_order=IDS,records=dr));write_csv(out/f'per_drive_{desc}.csv',[flat(r) for r in dr])
  for m in POLICIES:
   for l in RULES:
    a=[r for r in dr if r['policy']==m and r['rule']==l]
    if not a:continue
    for cohort in ('primary_4_12','night','snow','rain','night_primary','snow_primary','rain_primary','all_evaluated'):
     b=[r for r in a if (cohort=='primary_4_12' and r['drive_index']>=4) or cohort=='all_evaluated' or (r['condition']==cohort) or (cohort.endswith('_primary') and r['condition']==cohort.removesuffix('_primary') and r['drive_index']>=4)];n=len(b);exp=9 if cohort=='primary_4_12' else 11 if cohort=='all_evaluated' else sum(LABEL[s]==cohort.removesuffix('_primary') for s in IDS[(3 if cohort.endswith('_primary') else 1):]);r=dict(descriptor=desc,policy=m,rule=l,cohort=cohort,n=n,expected_n=exp,complete=n==exp)
     for k in ['acc10','acc25','frame_R95','frame_R99','seg_R95','seg_R99','kb_size','coverage25']:r['mean_'+k]=float(np.mean([x[k] for x in b])) if n else None
     r.update(final_kb_size=a[-1]['kb_size_after'],final_kb_members=';'.join(a[-1]['kb_after']),final_stored_frames=a[-1]['stored_frames_after'],final_descriptor_bytes=a[-1]['stored_descriptor_bytes_after'],total_wall_s=sum(x['wall_s'] for x in b) if n else None,all_evaluated_wall_s=sum(x['wall_s'] for x in a),last_evaluated_drive=a[-1]['drive_index']);sums.append(r)
 write_csv(out/'summary.csv',sums);atomic(out/'audit.json',checks)
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 from matplotlib.lines import Line2D
 for desc in DESCS:
  z=[r for r in sums if r['descriptor']==desc and r['cohort']=='primary_4_12' and r['n']==9]
  if len(z)!=20:continue
  fig,ax=plt.subplots(figsize=(9,6));markers=['o','s','^','D'];colors=plt.rcParams['axes.prop_cycle'].by_key()['color']
  for mi,m in enumerate(POLICIES):
   for li,l in enumerate(RULES):
    r=next(v for v in z if v['policy']==m and v['rule']==l);ax.scatter(100*r['mean_acc25'],100*r['mean_seg_R99'],marker=markers[li],color=colors[mi],s=65,alpha=.85);ax.annotate(f'{m}/{l}',(100*r['mean_acc25'],100*r['mean_seg_R99']),xytext=(5,4+li*3),textcoords='offset points',fontsize=7)
  ax.legend(handles=[Line2D([0],[0],marker='o',color=colors[i],linestyle='',label=m) for i,m in enumerate(POLICIES)]+[Line2D([0],[0],marker=markers[i],color='gray',linestyle='',label=l) for i,l in enumerate(RULES)],ncol=3,fontsize=9,loc='best');ax.set(xlabel='Mean accuracy @25 m (%)',ylabel='Mean recall at 99% precision after segmentation (%)',title=f'{desc}: chronological KB maintenance (drives 4–12)');ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/f'maintenance_{desc}.png',dpi=220);plt.close(fig)
 lines=[f'# P2.5 — Knowledge base maintenance: {"COMPLETE" if checks["complete"] else "PARTIAL"}',f'{len(rows)}/660 policy/rule/drive records; {checks.get("pairs",0)}/198 chronological pair records.','', (ROOT/'README.md').read_text(),'','## Drive order','|Index|Date|Condition|Source label|Frames|','|---:|---|---|---|---:|']
 for i,s in enumerate(IDS,1):lines.append(f'|{i}|{META[s]["date"]}|{LABEL[s]}|{META[s]["condition"]}|{len(P[s])}|')
 lines+=['','## Primary results (drives 4–12)','Percentages; only complete primary cohorts shown.','|Descriptor|Policy|Rule|Acc25|Seg R99|Final KB|Total time (s)|','|---|---|---|---:|---:|---:|---:|']
 for r in sums:
  if r['cohort']=='primary_4_12' and r['n']==9:lines.append(f'|{r["descriptor"]}|{r["policy"]}|{r["rule"]}|{100*r["mean_acc25"]:.2f}|{100*r["mean_seg_R99"]:.2f}|{r["final_kb_size"]}|{r["total_wall_s"]:.2f}|')
 lines+=['','## Independent saved-record audit','```json',json.dumps(checks,indent=2),'```'];(out/'report.md').write_text('\n'.join(lines)+'\n')
 return sums

def package(out,dest,complete):
 dest.mkdir(parents=True,exist_ok=True)
 def archive(name,files):
  p=dest/name;t=p.with_suffix('.tmp');lines=[]
  with zipfile.ZipFile(t,'w',zipfile.ZIP_DEFLATED) as z:
   for f,n in files:z.write(f,n);lines.append(sha(f)+'  '+n)
   z.writestr('SHA256SUMS.txt','\n'.join(lines)+'\n')
  with zipfile.ZipFile(t) as z:
   assert z.testzip() is None
   for x in lines:h,n=x.split('  ',1);assert hashlib.sha256(z.read(n)).hexdigest()==h
  os.replace(t,p);print('Archive verified',p,p.stat().st_size,flush=True)
 fs=[(p,str(p.relative_to(ROOT))) for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and 'results' not in p.parts and p.suffix in ('.py','.csv','.json','.txt','.md','.zip')];fs += [(p,'results/boreas/'+p.name) for p in out.iterdir() if p.is_file()];fs.append((out/'report.md','report.md'));tag='final' if complete else 'partial';archive(f'Boreas_P2_5_{tag}.zip',fs)
 for d in DESCS:
  files=[(p,'results/boreas/'+str(p.relative_to(out))) for k in ('records','pairs') for p in (out/k/d).rglob('*') if p.is_file() and p.suffix in ('.npz','.json')]
  if files:archive(f'Boreas_P2_5_{tag}_traces_{d}.zip',files)

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('data',type=Path);a.add_argument('--out',required=True,type=Path);a.add_argument('--cores',type=int,default=4);a.add_argument('--descs',nargs='+',choices=DESCS,default=DESCS);a.add_argument('--max-query',type=int,default=12);a.add_argument('--audit-only',action='store_true');a.add_argument('--package',type=Path);args=a.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True);P=verify(args.data);sig=sha(ROOT/'source_manifest.json');stamp=out/'run_signature.json';assert not stamp.exists() or json.loads(stamp.read_text())['source_manifest_sha256']==sig;atomic(stamp,{'source_manifest_sha256':sig});env=out/'environment.json';info=dict(python=sys.version,numpy=np.__version__,platform=platform.platform(),cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'unknown'),threads=args.cores);assert not env.exists() or json.loads(env.read_text())==info,'Timing environment differs; use a fresh output folder';atomic(env,info)
 if not args.audit_only:
  with threadpool_limits(limits=args.cores):
   for desc in args.descs:run_desc(args.data,out,desc,P,args.max_query)
 rows,checks=audit(out,P);summary(out,rows,checks,P);print('AUDIT',checks,flush=True)
 if args.package:package(out,args.package,checks['complete'])
