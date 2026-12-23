"""Collect real completed records; incomplete groups never treated as complete."""
import csv,json,math,platform,sys,os
from pathlib import Path
import numpy as np
from run_boreas import REFS,QUERIES,DESCS,METHODS,OUT,ALL,atomic

def writecsv(name,rows,fields=None):
 fields=fields or list(dict.fromkeys(k for r in rows for k in r))
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def pct(x):return '—' if x is None else f'{100*x:.2f}%'

def main():
 records=[json.loads(p.read_text()) for p in sorted((OUT/'records').glob('*/*.json'))]; rows=[];cis=[];tim=[];lookup={}
 for r in records:
  base={k:r[k] for k in ['reference','descriptor','query','method']};m=r['metrics'];lookup[tuple(base.values())]=m;rows.append(base|m);cis.append(base|{'acc25':m['acc@25m'],'r99p25':m['R@99P@25m']}|r['ci'])
  for c,t in r['runtime'].items():
   if c.isdigit():tim.append(base|{'cores':int(c),'mode':'one' if c=='1' else 'all','wall_s':t,'frame_agreement':r['runtime'].get('frame_agreement')})
 for ref in REFS:
  for d in DESCS:
   res={q:{m:lookup[ref,d,q,m] for m in METHODS if (ref,d,q,m) in lookup} for q in QUERIES};res={q:v for q,v in res.items() if v}
   if res:atomic(OUT/f'{ref}_{d}_single.json',res)
 scaling=[json.loads(p.read_text()) for p in sorted((OUT/'scaling').glob('*.json'))];scale_rows=[r|{'reference_sequences':';'.join(r['reference_sequences']),'reference_frames':';'.join(map(str,r['reference_frames']))} for r in scaling]
 stats=[]
 for d in DESCS:
  for q in list(QUERIES)+['equal-query mean']:
   for m in METHODS:
    groups=[]
    for ref in REFS:
     selected=[lookup.get((ref,d,k,m)) for k in (QUERIES if q=='equal-query mean' else [q])]
     if all(x is not None for x in selected):groups.append([np.mean([v[k] for v in selected]) for k in ['acc@25m','R@99P@25m','Recall@1@25m']] + [np.mean([v['Recall@5@25m'] for v in selected]) if m.startswith('single-frame') else np.nan])
    rr={'descriptor':d,'query':q,'method':m,'references_complete':len(groups)}
    if len(groups)==3:
     for i,key in enumerate(['acc25','r99p25','recall1','recall5']):
      if np.isfinite(np.asarray(groups)[:,i]).all():rr[key+'_mean']=float(np.mean(np.asarray(groups)[:,i]));rr[key+'_sd']=float(np.std(np.asarray(groups)[:,i],ddof=1))
    stats.append(rr)
 writecsv('metrics.csv',rows,['reference','descriptor','query','method']+list(records[0]['metrics']) if records else ['reference','descriptor','query','method']);writecsv('confidence_intervals.csv',cis,['reference','descriptor','query','method','acc25','r99p25','segments','route_length_m','replicates','acc25_lo','acc25_hi','r99p25_lo','r99p25_hi']);writecsv('runtime.csv',tim,['reference','descriptor','query','method','cores','mode','wall_s','frame_agreement']);writecsv('scaling.csv',scale_rows,list(scale_rows[0]) if scale_rows else ['descriptor','query','query_frames','references','cores','mode','wall_s','peak_rss_mib']);writecsv('reference_variance.csv',stats)
 missing=[{'reference':r,'descriptor':d,'query':q,'method':m} for r in REFS for d in DESCS for q in QUERIES for m in METHODS if (r,d,q,m) not in lookup];atomic(OUT/'completion.json',{'main_completed':len(records),'main_expected':216,'missing':missing,'timings_completed':len(tim),'timings_expected':432,'scaling_completed':len(scaling),'scaling_expected_mixvpr':24})
 cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'unknown');quota=Path('/sys/fs/cgroup/cpu.max');quota=quota.read_text().strip() if quota.exists() else 'not exposed'
 complete=len(records)==216 and len(tim)==432 and len(scaling)>=24
 lines=['# P1.3 — Reference sensitivity, Recall@N and runtime','',f'Status: {"COMPLETE" if complete else "PARTIAL — unfinished experiments must be resumed before scientific delivery"}.',f'Completed main method/query/reference runs: {len(records)}/216; timed executions: {len(tim)}/432; scaling cases: {len(scaling)} (24 MixVPR cases planned).','', '## Protocol','- Three sunny reference traversals: '+', '.join(REFS)+'. Four original condition queries; single-reference setup only.','- Original cosine cost and max-flow implementation (SciPy Dinic); eta=0.01 and 0.1; K=30; coarse factor 5, coarse eta=0.1, original window/overlap, infinite reverse edges. No query tuning.','- SeqSLAM settings: 10 frames, 20 velocities from 0.5 to 2.0, no contrast. Compiled equivalent implementation, JIT warmup excluded; original implementation retained for comparison.','- Priors: replace costs outside proportional diagonal ±300 with 3.0 before matching.','- Point metrics use the original haversine and 200 quantile PR sweep; nearest reference availability obtained with exact spherical chord nearest-neighbour search.','- Recall@1 equals acc@25m for all sequence methods; Recall@5 is not defined for them. Single-frame top-five ties broken by reference index.','- 500 m consecutive blocks from cumulative planar UTM distance over retained poses, including final short block; 1,000 paired segment-resampling draws with replacement, seed 20261127; percentile 95% intervals; recompute 200 score quantiles in each resample. Reference variability uses sample SD (ddof=1) across 3 references; condition means equally weighted.','', '## Hardware and timing',f'- CPU: {cpu}; available logical CPUs: {ALL}; cgroup CPU quota: {quota}.', '- One/all CPU modes; threadpool limits and CPU affinity; timings include cost computation, prior, and matching (including max-flow coarse centring), exclude loading, scoring, bootstrap, and descriptor extraction. One wall-clock measurement per case; no repeated-run uncertainty claimed.','- Scaling: MixVPR selected as fixed descriptor; first 500/1000/2000/4000 snow frames, nested full original maps [April], [April, night], [April, night, rain, seasonal]; eta=0.1. Fresh subprocess per case; peak process RSS includes loaded inputs and Python imports, baseline RSS and peak-minus-baseline also recorded.','', '## Across-reference summaries (equal-condition averages)','| Descriptor | Method | Complete references | Mean acc@25m ± SD (pp) | Mean R@99P ± SD (pp) | Mean Recall@5 |','|---|---|---:|---|---|---|']
 for r in stats:
  if r['query']!='equal-query mean':continue
  acc=f"{100*r['acc25_mean']:.2f} ± {100*r['acc25_sd']:.2f}" if 'acc25_mean' in r else '—';rec=f"{100*r['r99p25_mean']:.2f} ± {100*r['r99p25_sd']:.2f}" if 'r99p25_mean' in r else '—';lines.append(f"| {r['descriptor']} | {r['method']} | {r['references_complete']} | {acc} | {rec} | {pct(r.get('recall5_mean'))} |")
 lines+=['','## Completed per-reference accuracy@25m','| Reference | Descriptor | Query | Method | Accuracy | R@99P | Recall@5 |','|---|---|---|---|---:|---:|---:|']
 for r in rows:lines.append(f"| {r['reference'][7:17]} | {r['descriptor']} | {r['query']} | {r['method']} | {pct(r['acc@25m'])} | {pct(r['R@99P@25m'])} | {pct(r['Recall@5@25m'])} |")
 lines+=['','## Mean runtime by reference, descriptor and method','Complete four-query groups only; wall times are arithmetic means in seconds.','| Reference | Descriptor | Method | One core | All visible cores |','|---|---|---|---:|---:|']
 for ref in REFS:
  for d in DESCS:
   for m in METHODS:
    a=[r['wall_s'] for r in tim if (r['reference'],r['descriptor'],r['method'],r['mode'])==(ref,d,m,'one')];b=[r['wall_s'] for r in tim if (r['reference'],r['descriptor'],r['method'],r['mode'])==(ref,d,m,'all')]
    if len(a)==4 and len(b)==4:lines.append(f'| {ref[7:17]} | {d} | {m} | {np.mean(a):.3f} | {np.mean(b):.3f} |')
 lines+=['','## Scaling results','| Frames | References | Cores | Seconds | Peak RSS (MiB) |','|---:|---:|---:|---:|---:|']
 for r in scaling:lines.append(f"| {r['query_frames']} | {r['references']} | {r['cores']} | {r['wall_s']:.3f} | {r['peak_rss_mib']:.1f} |")
 lines+=['','## Files','- Nine result JSONs when complete; per-method records, metrics.csv, confidence_intervals.csv, reference_variance.csv, runtime.csv, scaling.csv and completion.json.','- Unfinished cells remain missing, not zero. No aggregate SD is reported before all three references are complete.','- Runtime measures this implementation and host only, not universal method speed.']
 (OUT.parents[1]/'report.md').write_text('\n'.join(lines)+'\n');print('completed:',len(records),'/216; timing',len(tim),'/432; scaling',len(scaling),flush=True)
if __name__=='__main__':main()
