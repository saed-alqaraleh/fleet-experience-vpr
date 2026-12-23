"""P2.3 v2: frozen experiment using supplied MFVL source."""
import argparse,csv,json,os,sys,zipfile,hashlib,time
from pathlib import Path
import numpy as np
from numba import set_num_threads
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mfvl import maxflow_linker as mf,confidence as cf,evaluate as ev,baselines
from bonn_single import banded_cost,viterbi
from run_selection import seq_fast,segment_fast,atomic,npz,sha,avail
from segment_frontier import frontier,selftest
IDS=[r['sequence'] for r in csv.DictReader((ROOT/'pool_source.csv').open())]; A=IDS[0];Q=dict(zip(['night','rain','snow','seasonal'],IDS[1:5]));DET='boreas-2025-08-13-09-21';DESCS=['mixvpr','resnet101','hog'];DIMS=dict(zip(DESCS,[4096,2048,1024]));METHODS=['A1_maxflow','A2_bonn_forward','A3_seqslam_prior','A4_single_prior','B_anchor_witness']
MAN=[{k:(v if k=='query' else int(v)) for k,v in r.items()} for r in csv.DictReader((ROOT/'detour_manifest.csv').open())]
def verify(data):
 for n,h in json.loads((ROOT/'input_manifest.json').read_text()).items():assert sha(data/n)==h,n
 for n,h in json.loads((ROOT/'source_manifest.json').read_text()).items():assert sha(ROOT/n)==h,n
 assert len(MAN)==36 and len({(m['query'],m['length'],m['position']) for m in MAN})==36
 print('52 input and all source hashes verified',flush=True)
def load_poses(data):
 P={s:np.array([[float(r['latitude']),float(r['longitude'])] for r in csv.DictReader((data/f'{s}_poses.csv').open())]) for s in IDS+[DET]}
 assert all(np.isfinite(p).all() for p in P.values())
 for m in MAN:
  n=len(P[Q[m['query']]]); assert n==m['original_frames'] and n+m['length']==m['total_frames'];assert m['insertion_index']==round(n*m['position']/100);assert m['detour_stop_exclusive']==m['detour_start']+m['length'];assert np.random.default_rng(m['seed']).integers(0,len(P[DET])-m['length']+1)==m['detour_start']
 for q in Q.values():assert np.all(avail(P[q],P[A])<=25)
 return P
def query_pos(m,P):
 p=P[Q[m['query']]];i=m['insertion_index'];n=m['length'];d=np.zeros(len(p)+n,bool);d[i:i+n]=True;return np.concatenate([p[:i],np.full((n,2),np.nan),p[i:]]),d
def measure(mask,good,d,t):
 a=int(mask.sum());tp=int((mask&good).sum());return dict(threshold=None if t is None else float(t),recall=tp/int((~d).sum()),precision=tp/a if a else None,detour_rejected=float((~mask[d]).mean()),accepted=a)
def metrics(s,e,d):
 s=np.asarray(s,float);assert np.isfinite(s).all();good=(~d)&(e<=25);on=~d
 order=np.argsort(s,kind='stable');ix=np.r_[np.flatnonzero(np.diff(s[order])>0),len(s)-1];a=ix+1;tp=np.cumsum(good[order])[ix];ad=np.cumsum(d[order])[ix]
 fc={'threshold':[None]+s[order][ix].tolist(),'accepted':[0]+a.tolist(),'recall':[0.]+(tp/on.sum()).tolist(),'precision':[1.]+(tp/a).tolist(),'rejection':[1.]+(1-ad/d.sum()).tolist()}
 sc,diag=frontier(s,good,on,np.ones(len(s),bool),.5)
 def pick(c,rule,r,loose=False):
  ids=[i for i,v in enumerate(c['recall']) if v>=r and c['accepted'][i]>0]
  if not ids:return dict(threshold=None,recall=None,precision=None,detour_rejected=None,accepted=None,attainable=False),np.zeros(len(s),bool)
  k=ids[-1] if loose else ids[0];t=c['threshold'][k];mask=s<=t if rule=='frame' else cf.segment_no_match(s,t,.5);op=measure(mask,good,d,t);assert abs(op['recall']-c['recall'][k])<1e-12 and abs(op['precision']-c['precision'][k])<1e-12 and abs(op['detour_rejected']-c['rejection'][k])<1e-12;op['attainable']=True;return op,mask
 out={};labels={}
 for rule,c in [('frame',fc),('segmentation',sc)]:
  row={}
  for pp in (95,99):
   k=max((i for i,p in enumerate(c['precision']) if p>=pp/100),key=lambda i:(c['recall'][i],c['accepted'][i]));row[f'R{pp}']=c['recall'][k];row[f'R{pp}_tau']=c['threshold'][k]
  for r in (.5,.8):
   tag=str(int(r*100));op,mask=pick(c,rule,r);row['matched_r'+tag]=op
   if rule=='frame':
    raw=ev.detour_rejection_at_recall(s,e,d,25,r);raw['attainable']=bool(good.sum()/on.sum()>=r);raw['target_reached']=bool(raw['recall']>=r);row['requested_r'+tag]=raw
   else:
    raw,lab=pick(c,rule,r,True);raw['target_reached']=raw['attainable'];row['requested_r'+tag]=raw
    if r==.8:labels['segmentation_label_r80']=lab;labels['segmentation_label_matched_r80']=mask
  out[rule]=row
 return out,labels,diag
def run(out,desc,m,D,P):
 folder=out/'records'/desc/m['query']/f"{m['length']}_{m['position']}";done=folder/'complete.json';folder.mkdir(parents=True,exist_ok=True)
 if done.exists():return
 q=Q[m['query']];i=m['insertion_index'];b=m['detour_start'];z=m['detour_stop_exclusive'];x=np.concatenate([D[q][:i],D[DET][b:z],D[q][i:]]);test,d=query_pos(m,P);j=np.arange(len(x));pred={};rank=[];t0=time.perf_counter()
 for sid in [A]+[s for s in IDS if s not in (A,q)]:
  cache=folder/'ranking_checkpoints'/f'{sid}.npz'
  if cache.exists():
   with np.load(cache,allow_pickle=False) as c:f=c['frame'];s=c['cost']
   if sid==A:anchor_cm=mf.cosine_cost(x,D[sid])
  else:
   cm=mf.cosine_cost(x,D[sid]);cen=mf.coarse_to_fine_centres(cm,factor=3,k_coarse=100);res=mf.link_windowed([cm],30,eta=.1,centres=[cen]);f=res.best_frame.copy();s=res.best_cost.copy();npz(cache,frame=f,cost=s)
   if sid==A:anchor_cm=cm
   print(desc,m['query'],m['length'],m['position'],'ranked',sid,flush=True)
  assert f.shape==s.shape==(len(x),) and np.all((f>=0)&(f<len(P[sid]))) and np.isfinite(s).all();pred[sid]=(f,s)
  if sid!=A:rank.append((float(np.median(s)),sid))
 rank.sort();w=[v[1] for v in rank[:2]];secs=time.perf_counter()-t0
 f,s=pred[A];methods={METHODS[0]:(f,s)};bc=banded_cost(x,D[A]);dp=viterbi(bc,F=2,h=np.inf);assert np.all(dp>=0) and np.isfinite(bc[j,dp]).all();methods[METHODS[1]]=(dp,bc[j,dp]);del bc
 prior=anchor_cm.copy();di=np.rint(j*(prior.shape[1]-1)/max(len(j)-1,1));prior[np.abs(np.arange(prior.shape[1])[None,:]-di[:,None])>300]=3.;sf=prior.argmin(1);ss,sc=seq_fast(prior);methods[METHODS[2]]=(ss,sc);methods[METHODS[3]]=(sf,prior[j,sf]);del prior,anchor_cm
 methods[METHODS[4]]=(f,cf.anchor_witness_score(s,P[A][f],[P[sid][pred[sid][0]] for sid in w],a=1.,d0=25.))
 rows=[]
 for method,(f,s) in methods.items():
  e=ev.match_errors(np.zeros(len(f),int),f,test,[P[A]]);assert np.isnan(e[d]).all() and np.isfinite(e[~d]).all();acc=e<=25;rules,labels,diag=metrics(s,e,d);rows.append(dict(descriptor=desc,**m,method=method,AUROC=ev.detour_auroc(s,d),acc25=float(acc[~d].mean()),acc25_pre=float(acc[:i].mean()),acc25_post=float(acc[i+m['length']:].mean()),rules=rules,segmentation_diagnostics=diag));kw=dict(matched_frame=f,matched_reference=np.full(len(f),A),score=s,error_m=e,is_detour=d,**labels)
  if method==METHODS[4]:kw.update(witness_sequences=np.array(w),witness_frames=np.stack([pred[sid][0] for sid in w]),witness_costs=np.stack([pred[sid][1] for sid in w]))
  npz(folder/(method+'.npz'),**kw)
 names=[v[1] for v in rank];npz(folder/'candidate_ranking.npz',sequences=np.array(names),frames=np.stack([pred[sid][0] for sid in names]),costs=np.stack([pred[sid][1] for sid in names]));atomic(done,dict(rows=rows,rank=[dict(sequence=sid,median_best_cost=c) for c,sid in rank],witnesses=w,ranking_seconds=secs));print(desc,m['query'],m['length'],m['position'],'complete',flush=True)
def summarize(out,P,full):
 rows=[];groups=[]
 for desc in DESCS:
  for m in MAN:
   folder=out/'records'/desc/m['query']/f"{m['length']}_{m['position']}";p=folder/'complete.json'
   if not p.exists():continue
   a=json.loads(p.read_text());test,d=query_pos(m,P)
   with np.load(folder/'candidate_ranking.npz',allow_pickle=False) as v:
    names=v['sequences'].tolist();frames=v['frames'];costs=v['costs'];med=np.median(costs,axis=1);assert set(names)==set(IDS)-{A,Q[m['query']]} and names==[x['sequence'] for x in a['rank']] and np.array_equal(med,[x['median_best_cost'] for x in a['rank']]);assert list(zip(med,names))==sorted(zip(med,names)) and names[:2]==a['witnesses']
   for rec in a['rows']:
    method=rec['method'];i=m['insertion_index'];n=m['length']
    with np.load(folder/(method+'.npz'),allow_pickle=False) as v:
     f=v['matched_frame'];s=v['score'];e=v['error_m'];assert np.array_equal(v['is_detour'],d) and np.all(v['matched_reference']==A);assert np.allclose(e,ev.match_errors(np.zeros(len(f),int),f,test,[P[A]]),equal_nan=True,atol=1e-9,rtol=0);assert rec['AUROC']==ev.detour_auroc(s,d) and rec['acc25']==float((e[~d]<=25).mean()) and rec['acc25_pre']==float((e[:i]<=25).mean()) and rec['acc25_post']==float((e[i+n:]<=25).mean())
     for rule,rr in rec['rules'].items():
      for tag in ('requested','matched'):
       for k in ('50','80'):
        op=rr[tag+'_r'+k];t=op['threshold'];mask=np.zeros(len(f),bool) if t is None else (s<=t if rule=='frame' else cf.segment_no_match(s,t,.5))
        if t is not None:
         calc=measure(mask,(~d)&(e<=25),d,t)
         for key in ('recall','precision','detour_rejected'):assert abs(calc[key]-op[key])<1e-12
        if rule=='segmentation' and k=='80':assert np.array_equal(mask,v['segmentation_label_r80' if tag=='requested' else 'segmentation_label_matched_r80'])
      for pp in (95,99):
       t=rr[f'R{pp}_tau'];mask=np.zeros(len(f),bool) if t is None else (s<=t if rule=='frame' else cf.segment_no_match(s,t,.5));calc=measure(mask,(~d)&(e<=25),d,t);assert abs(calc['recall']-rr[f'R{pp}'])<1e-12 and (calc['precision'] is None or calc['precision']>=pp/100)
     if method==METHODS[0]:af=f.copy();ac=s.copy()
     if method==METHODS[4]:assert np.array_equal(af,f) and np.array_equal(v['witness_frames'],frames[:2]) and np.array_equal(s,cf.anchor_witness_score(ac,P[A][f],[P[sid][ff] for sid,ff in zip(names[:2],frames[:2])],a=1.,d0=25.))
    rows.append(rec)
   assert [r['method'] for r in a['rows']]==METHODS;groups.append(dict(descriptor=desc,**m,rank=a['rank'],witnesses=a['witnesses'],ranking_seconds=a['ranking_seconds']))
 complete=len(groups)==108 and len(rows)==540;assert not full or complete
 for desc in DESCS:atomic(out/f'detours_v2_{desc}.json',dict(complete=complete,groups=[g for g in groups if g['descriptor']==desc],records=[r for r in rows if r['descriptor']==desc]))
 flat=[]
 for r in rows:
  for rule,rr in r['rules'].items():
   f={k:r[k] for k in ['descriptor','query','length','position','seed','method','acc25','acc25_pre','acc25_post']};f.update(rule=rule,AUROC=r['AUROC'] if rule=='frame' else None,R95=rr['R95'],R99=rr['R99'])
   for tag in ('requested','matched'):
    for k in ('50','80'):
     for x in ('recall','precision','detour_rejected','attainable','target_reached'):f[f'{tag}_r{k}_{x}']=rr[tag+'_r'+k].get(x)
   flat.append(f)
 def write(p,rs):
  if rs:
   with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
 write(out/'metrics.csv',flat);summary=[];keys=['descriptor','method','rule'];measures=[k for k in flat[0] if k not in keys+['query','length','position','seed']] if flat else []
 for desc in DESCS:
  for method in METHODS:
   for rule in ('frame','segmentation'):
    for length in (150,300,600,'all'):
     sub=[x for x in flat if x['descriptor']==desc and x['method']==method and x['rule']==rule and (length=='all' or x['length']==length)]
     if not sub:continue
     r=dict(descriptor=desc,method=method,rule=rule,length=length,n=len(sub),expected_n=36 if length=='all' else 12)
     for k in measures:
      v=[float(x[k]) for x in sub if x[k] is not None];r[k]=float(np.mean(v)) if v else None;r[k+'_n']=len(v)
     summary.append(r)
 write(out/'summary.csv',summary);atomic(out/'audit.json',dict(complete=complete,groups=len(groups),method_records=len(rows),rule_records=len(flat),hashes_verified=True,threshold_witnesses_replayed=True));lines=[f'# P2.3 v2 — {"COMPLETE" if complete else "PARTIAL"}',f'{len(groups)}/108 groups; {len(rows)}/540 method traces; {len(flat)}/1080 method-rule rows.','', (ROOT/'README.md').read_text(),'','## Mean results (all lengths; percentages except AUROC)','| Descriptor | Method | Rule | n | Acc25 | AUROC | R99 | Matched R80 rejection | Matched R80 precision |','|---|---|---|---:|---:|---:|---:|---:|---:|']
 fmt=lambda x:'NA' if x is None else f'{x*100:.2f}'
 for r in summary:
  if r['length']=='all':lines.append(f"| {r['descriptor']} | {r['method']} | {r['rule']} | {r['n']} | {fmt(r['acc25'])} | {r['AUROC'] if r['AUROC'] is not None else 'NA'} | {fmt(r['R99'])} | {fmt(r['matched_r80_detour_rejected'])} | {fmt(r['matched_r80_precision'])} |")
 (out/'report.md').write_text('\n'.join(lines)+'\n');print('AUDIT',len(groups),len(rows),len(flat),complete,flush=True)
def package(out,dest):
 assert json.loads((out/'audit.json').read_text())['complete'];dest.mkdir(parents=True,exist_ok=True)
 def archive(name,files):
  p=dest/name;t=p.with_suffix('.tmp');lines=[]
  with zipfile.ZipFile(t,'w',zipfile.ZIP_DEFLATED) as z:
   for f,n in files:z.write(f,n);lines.append(sha(f)+'  '+n)
   z.writestr('SHA256SUMS.txt','\n'.join(lines)+'\n')
  with zipfile.ZipFile(t) as z:
   assert z.testzip() is None
   for l in lines:h,n=l.split('  ',1);assert hashlib.sha256(z.read(n)).hexdigest()==h
  os.replace(t,p);print('Verified archive:',p,p.stat().st_size,flush=True)
 fs=[(p,str(p.relative_to(ROOT))) for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.csv','.json','.txt','.md','.zip')];fs +=[(p,'results/boreas/'+p.name) for p in out.iterdir() if p.is_file()];fs.append((out/'report.md','report.md'));archive('Boreas_P2_3_v2_final.zip',fs)
 for desc in DESCS:archive(f'Boreas_P2_3_v2_traces_{desc}.zip',[(p,'results/boreas/'+str(p.relative_to(out))) for p in (out/'records'/desc).rglob('*') if p.is_file() and 'ranking_checkpoints' not in p.parts])
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('data',type=Path);a.add_argument('--out',type=Path,required=True);a.add_argument('--cores',type=int,default=2);a.add_argument('--pilot',action='store_true');a.add_argument('--package',type=Path);a.add_argument('--audit-only',action='store_true');args=a.parse_args();args.out.mkdir(parents=True,exist_ok=True);verify(args.data);signature=sha(ROOT/'source_manifest.json'); stamp=args.out/'run_signature.json';assert not stamp.exists() or json.loads(stamp.read_text())['source_manifest_sha256']==signature,'Resume source mismatch';atomic(stamp,{'source_manifest_sha256':signature});P=load_poses(args.data);set_num_threads(args.cores)
 if not args.audit_only:
  with threadpool_limits(limits=args.cores):
   for desc in (['hog'] if args.pilot else DESCS):
    D={s:np.load(args.data/f'{s}_{desc}.npy',allow_pickle=False).astype(np.float32) for s in IDS+[DET]};assert all(D[s].shape==(len(P[s]),DIMS[desc]) and np.isfinite(D[s]).all() for s in D)
    for m in MAN:
     if args.pilot and (m['query'],m['length'],m['position'])!=('night',300,50):continue
     run(args.out,desc,m,D,P)
    del D
 summarize(args.out,P,not args.pilot)
 if args.package:package(args.out,args.package)
