"""Audit saved P2.2 records, report all requested metrics and package outputs."""
import argparse,csv,hashlib,json,math,os,sys,zipfile
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from numba import set_num_threads
from run_selection import (ROOT,IDS,DESCS,QUERIES,LABELS,METHODS,STRATEGIES,REF,verify,read_poses,avail,stats,selections,atomic,sha,summarize,confidence,evaluate,mf,segment_pr,ORIG_SEG,recall_at)

def audit(data,out,full_required=False):
 verify(data);P=read_poses(data);rows,tables=summarize(out);checked=0;rank_count=0;block_count=0;literal_seg=0;overflow=0;max_delta=0.;old={}
 for d in DESCS:
  for qn,q in QUERIES.items():
   folder=out/'records'/d/qn;rf=folder/'ranking.json'
   if not rf.exists():continue
   block_count+=1;r=json.loads(rf.read_text());cand=[i for i in IDS if i!=q];rr=r['ranked_candidates'];rank=[a['sequence'] for a in rr];assert len(rank)==11 and set(rank)==set(cand)
   vals={}
   for a in rr:
    sid=a['sequence'];z=np.load(folder/(sid+'_rank.npz'),allow_pickle=False);f=z['frame'];c=z['cost'];assert f.shape==c.shape==(len(P[q]),);assert np.all((f>=-1)&(f<len(P[sid]))) and np.isfinite(c).all();assert float(np.median(c))==a['median_best_cost'];assert abs(a['total_s']-sum(a[k] for k in ('cost_s','coarse_s','fine_s')))<1e-9;vals[sid]=a['median_best_cost'];rank_count+=1;z.close()
   assert rank==sorted(cand,key=lambda i:(vals[i],i));assert r['selected']==selections(q,rank);assert abs(r['ranking_s']-sum(a['total_s'] for a in rr)-r['sorting_s'])<1e-8
   near={i:avail(P[q],P[i]) for i in cand};tested_seg=False
   # Verify spherical nearest neighbour matches literal haversine availability on a deterministic sample.
   subset=np.arange(0,len(P[q]),max(1,len(P[q])//32))[:32]
   for tol in (10,25):assert np.array_equal(np.min(np.stack([near[i][subset] for i in cand]),axis=0)<=tol,evaluate.has_true_match(P[q][subset],[P[i] for i in cand],tol))
   for i,m in enumerate(METHODS):
    p=folder/f'{i:02}.json';zfile=folder/f'{i:02}.npz'
    if not p.exists():continue
    z=np.load(zfile,allow_pickle=False);a=json.loads(p.read_text());refs=r['selected'][m if m in STRATEGIES else m.split(' / ')[0]];assert a['references']==refs and q not in refs
    b=z['best_ref'];f=z['best_frame'];c=z['best_cost'];s=z['confidence'];nn=np.min(np.stack([near[x] for x in refs]),axis=0);assert np.array_equal(nn,z['nearest_m']);assert np.all((b>=0)&(b<len(refs)));assert np.isfinite(s).all() and np.isfinite(c).all()
    for ri,sid in enumerate(refs):assert np.all((f[b==ri]>=-1)&(f[b==ri]<len(P[sid])))
    if m in STRATEGIES:
     rf0=z['ref_frame'];rc=z['ref_cost'];assert rf0.shape==rc.shape==(len(refs),len(P[q]));assert np.array_equal(b,rc.argmin(axis=0));j=np.arange(len(b));assert np.array_equal(f,rf0[b,j]) and np.array_equal(c,rc[b,j]);assert a['a']==(1. if len(refs)>1 else 0.)
     for ri,sid in enumerate(refs):assert np.all((rf0[ri]>=-1)&(rf0[ri]<len(P[sid])))
     s2=confidence.confidence_score(mf.LinkResult(rf0,rc,b,f,c),[P[x] for x in refs],a=a['a'],metric='gps');assert np.array_equal(s,s2);overflow+=a['overflow_windows']
    else:
     assert np.array_equal(s,c);assert a['a'] is None
     if m.endswith('SeqSLAM'):
      st=[];fr=[]
      for sid in refs:
       with np.load(folder/(sid+'_seqslam.npz')) as zz:st.append(zz['cost']);fr.append(zz['frame'])
      st=np.stack(st);fr=np.stack(fr);j=np.arange(len(b));assert np.array_equal(b,st.argmin(axis=0)) and np.array_equal(c,st[b,j]) and np.array_equal(f,fr[b,j])
    metrics,err=stats(b,f,s,P[q],[P[x] for x in refs],nn);assert np.array_equal(err,z['error_m']);assert metrics.keys()==a['metrics'].keys()
    for k,v in metrics.items():
     v0=a['metrics'][k]
     if v is None:assert v0 is None
     else:assert math.isclose(v,v0,abs_tol=1e-12,rel_tol=1e-12),(d,qn,m,k,v,v0);max_delta=max(max_delta,abs(v-v0))
    # Literal source segmentation on one actual full trace per block.
    if not tested_seg:
     pr=confidence.pr_from_segmentation(s,err,25,nn<=25,lam=.5);fast=segment_pr(s,err,25,nn<=25)
     for k in ('precision','recall'):assert np.array_equal(pr[k],fast[k])
     tested_seg=True;literal_seg+=1
    checked+=1;z.close()
 status={'evaluations_replayed':checked,'candidate_medians_rechecked':rank_count,'ranking_blocks_rechecked':block_count,'literal_segmentation_full_traces':literal_seg,'overflow_windows':overflow,'max_metric_difference':max_delta,'expected_evaluations':216,'expected_rankings':198,'complete':checked==216 and rank_count==198}
 if full_required:assert status['complete'],status
 atomic(out/'audit.json',status);print('Independent record audit:',status,flush=True);return status,rows,tables

def report(out,status,rows,tables,path):
 complete=status['complete'];lines=['# Boreas P2.2 — Experience selection','',f'**Status: {"COMPLETE" if complete else "PARTIAL — do not treat as final"}.** {status["evaluations_replayed"]}/216 final evaluations; {status["candidate_medians_rechecked"]}/198 ranking candidates in fully ranked blocks.','', '## Protocol','', 'Pool: 12 Glen Shields drives, leave-query-out; farm detour excluded. Queries are night, rain, snow, seasonal, the April evening proxy and the additional snow traversal. Tags determine classes (explicit night/dusk/precipitation takes precedence; Sun → day-clear; Clouds/Overcast without Sun → day-overcast). The April evening/construction and November low-sun drives are not verified night/dusk. Therefore S3 is an oracle for these operational tag-derived classes, not for measured illumination. There is no explicit dusk-tagged public-pose traversal.','', '| Sequence | Class |','|---|---|']
 lines += [f'| {sid} | {LABELS[sid]} |' for sid in IDS]
 lines += ['', 'S1: all 11 candidates. S2: day-clear and day-overcast. S3: same class plus the two lowest-median-best-cost day-clear candidates if fewer than two same-class candidates (deduplicated). S4: top 1/2/3/5 by median max-flow best_cost from an independent single-reference solve; ties by sequence ID. S5: April 8 only. Reference order in every final graph follows the delivered pool order, not rank order: inter-reference adjacency is order-dependent in MFVL. All ranking is descriptor-specific; query descriptors are used only for prescribed inference, not tuning.','', 'Frozen: eta=0.1, eta_ref=eta, K=30, factor=5, k_coarse=60, smooth=11, 300-frame windows / 50 overlap, infinite reverse edges, scale=1e4. Confidence is original confidence_score(a=1 for >1 reference, a=0 otherwise, b=0, spread_scale=25 m, metric=gps). Frame thresholds use original evaluate.pr_curve (200 quantiles). Segmentation uses original confidence.pr_from_segmentation (100 quantiles, lambda=.5). Accuracy uses supplied scorer denominator (query frames with a true match within tolerance); median error uses all frames, null denotes infinite median. Baselines use raw cost confidence and identical SeqSLAM settings (seq_len=10, v_min=.5, v_max=2, n_v=20, contrast=False). Segmentation also reported for baselines as a supplementary diagnostic. All summaries equal-weight six query traversals; no mean is shown if any constituent result is missing.','', '### Numerical safeguards','', 'The original int32 infinity bound can overflow for 11-reference graphs. When it would overflow, the implementation uses 1 + the minimum capacity of a uniform-shift cut (one shift edge per column, no occlusion edges crossing). This is a valid upper bound on the optimum plus 1, so no min-cut crosses an infinite edge. Finite costs, scale, graph topology, windowing, eta and search bands remain unchanged. Original source is included verbatim; overflow-only repair is in the wrapper. Tests compare both bounds on 12 graphs and exercise an actual 11-reference overflow. SeqSLAM and binary segmentation DP are compiled equivalents tested against supplied functions, including ties. Cost matrices and coarse centres reused only for identical query/reference pairs; singleton ranking matches reused exactly.','', 'Ranking time is sum of measured cosine cost, coarse-centre and fine-link wall time over all 11 candidates plus sorting time; excludes descriptor loading, geographic scoring and output I/O. It includes the selection overhead, not the final joint match. Rankings and selected sets are recorded per descriptor/query.','']
 env=out/'environment.json'
 if env.exists():lines += ['CPU/software: `'+json.dumps(json.loads(env.read_text()))+'`.','']
 lines += ['## Cross-query summary', '', '| Descriptor | Best mean accuracy@25m (max-flow strategies) | Best mean frame R@99P@25m | Best mean segmented R@99P@25m | Mean candidate ranking time (s) |', '|---|---|---|---|---:|']
 for d in DESCS:
  winners=[]
  for m in ('acc@25m','R@99P@25m','seg_R@99P@25m'):
   rr=[x for x in tables if x['descriptor']==d and x['metric']==m and x['strategy'] in STRATEGIES and x['mean'] is not None]
   winners.append((max(rr,key=lambda x:x['mean']) if len(rr)==len(STRATEGIES) else None))
  times=[]
  for q in QUERIES:
   p=out/'records'/d/q/'ranking.json'
   if p.is_file():times.append(json.loads(p.read_text())['ranking_s'])
  values=[f"{x['strategy']} ({100*x['mean']:.2f}%)" if x else 'Pending' for x in winners]
  lines.append('| '+d+' | '+' | '.join(values)+' | '+(f'{np.mean(times):.3f}' if len(times)==6 else 'Pending')+' |')
 lines += ['', 'Best values are descriptive comparisons over prespecified strategies, not a tuning or post-hoc deployment selection. Accuracy and high-precision recall can favor different reference sets. Cross-reference disagreement affects confidence, while the joint min-cut may also alter predictions themselves.','']
 for d in DESCS:
  lines += [f'## {d}', '']
  for metric in ('acc@10m','acc@25m','R@95P@25m','R@99P@25m','seg_R@95P@25m','seg_R@99P@25m','median_err_m'):
   lines += [f'### {metric}'+(' (m)' if metric=='median_err_m' else ' (%)'),'','| Strategy | '+' | '.join(QUERIES)+' | Mean |','|---|'+'---:|'*(len(QUERIES)+1)]
   def fmt(x):return '—' if x is None else f'{x*(1 if metric=="median_err_m" else 100):.3f}'
   for r in tables:
    if r['descriptor']==d and r['metric']==metric:lines.append('| '+r['strategy']+' | '+' | '.join(fmt(r[q]) for q in QUERIES)+' | '+fmt(r['mean'])+' |')
   lines.append('')
  lines += ['### S4 rankings and time','','| Query | Top 5 (rank order) | Ranking seconds |','|---|---|---:|']
  for q in QUERIES:
   p=out/'records'/d/q/'ranking.json'
   if p.exists():
    r=json.loads(p.read_text());lines.append(f'| {q} | '+', '.join(x['sequence'].removeprefix('boreas-') for x in r['ranked_candidates'][:5])+f' | {r["ranking_s"]:.3f} |')
   else:lines.append(f'| {q} | — | — |')
  lines.append('')
 parity=out/'track1_parity.json'
 if parity.is_file():
  par=json.loads(parity.read_text());lines += ['## P1.3 fixed-reference parity','', '| Descriptor | Query | Frame agreement | Maximum cost difference | Same errors |','|---|---|---:|---:|---|']
  for x in par['records']:lines.append(f'| {x["descriptor"]} | {x["query"]} | {x["frame_agreement"]:.8f} | {x["max_abs_cost_difference"]:.8g} | {x["same_errors"]} |')
  lines.append('')
 lines += ['## Audit','',f'`{json.dumps(status)}`','', 'All data preparation files are read-only. No camera images are used or included. The only interpretation decisions are tag-derived proxy labels, cost-based S3 fallback, fixed map order and the mathematically equivalent overflow guard. Missing measurements are not zero.','']
 path.write_text('\n'.join(lines))

def package(out,reportpath,dest):
 # Store source, manifests, report and actual results only. No descriptors/raw imagery.
 files={}
 for sub in ('mfvl','scripts'):
  for p in (ROOT/sub).rglob('*.py'):files[str(p.relative_to(ROOT))]=p
 for name in ('input_manifest.json','source_manifest.json','pool_source.csv','README.md','requirements.txt'):
  p=ROOT/name
  if p.exists():files[name]=p
 files['report.md']=reportpath
 for p in out.rglob('*'):
  if p.is_file() and p.suffix in ('.csv','.json','.npz'):files['results/boreas/'+str(p.relative_to(out))]=p
 hashes=''.join(f'{sha(p)}  {name}\n' for name,p in sorted(files.items()))
 tmp=dest.with_suffix('.zip.part');dest.parent.mkdir(parents=True,exist_ok=True)
 with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
  for name,p in sorted(files.items()):z.write(p,name)
  z.writestr('SHA256SUMS.txt',hashes)
 with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
 os.replace(tmp,dest);print('Archive:',dest,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('data',type=Path);a.add_argument('--out',type=Path,default=ROOT/'results/boreas');a.add_argument('--archive',type=Path,required=True);a.add_argument('--report',type=Path,default=ROOT/'report.md');a.add_argument('--require-complete',action='store_true');args=a.parse_args();set_num_threads(1)
 with threadpool_limits(limits=1):
  status,rows,tables=audit(args.data,args.out,args.require_complete);report(args.out,status,rows,tables,args.report);package(args.out,args.report,args.archive)
