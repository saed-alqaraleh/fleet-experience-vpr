"""Check summaries and package complete results, without altering original comparison rows."""
from run_capped import *
from itertools import product

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--dest',type=Path,required=True);args=ap.parse_args();out=args.out;dest=args.dest;dest.mkdir(parents=True,exist_ok=True)
 a=json.loads((out/'independent_audit.json').read_text());assert a['complete'] and a['storage_transition']==1056
 rows=[x for d in DESCS for x in json.loads((out/f'maintenance_capped_{d}.json').read_text())['records']];sums=list(csv.DictReader((out/'summary.csv').open()));orig=list(csv.DictReader((out/'P2_5_original_summary.csv').open()));idx={(r['descriptor'],r['policy'],r['rule'],r['cohort']):r for r in orig};err=0.;pres=0;checked=0
 for r in sums:
  key=(r['descriptor'],r['policy'],r['rule'],r['cohort']);c=key[-1]
  if r['policy'] in ('M1','M3'):
   assert all(r[k]==v for k,v in idx[key].items());pres+=1;continue
  aa=[x for x in rows if (x['descriptor'],x['policy'],x['rule'])==key[:3]];b=[x for x in aa if (c=='primary_4_12' and x['drive_index']>=4) or c=='all_evaluated' or c==x['condition'] or (c.endswith('_primary') and x['drive_index']>=4 and x['condition']==c[:-8])];assert len(b)==int(r['n']);assert r['final_kb_members']==';'.join(aa[-1]['kb_after']);assert int(r['retirements'])==sum(x['retired'] is not None for x in aa) and int(r['cohort_retirements'])==sum(x['retired'] is not None for x in b)
  for k in ['acc10','acc25','frame_R95','frame_R99','seg_R95','seg_R99','kb_size','coverage25']:
   if b:err=max(err,abs(float(r['mean_'+k])-sum(x[k] for x in b)/len(b)))
   else:assert r['mean_'+k]==''
  if b:assert abs(float(r['total_wall_s'])-sum(x['wall_s'] for x in b))<1e-10
  checked+=1
 assert pres==192 and checked==768 and err<1e-12
 a.update(original_summary_rows_exact=pres,new_summary_rows_replayed=checked,max_aggregate_metric_delta=err);atomic(out/'independent_audit.json',a)
 primary=[r for r in sums if r['cohort']=='primary_4_12'];assert len(primary)==120
 def find(d,m,l,c='primary_4_12'):return next(r for r in sums if (r['descriptor'],r['policy'],r['rule'],r['cohort'])==(d,m,l,c))
 def pct(r,k):return f'{100*float(r[k]):.2f}' if r[k]!='' else 'NA'
 def table_row(r):return f'|{r["descriptor"]}|{r["policy"]}|{r["rule"]}|{pct(r,"mean_acc25")}|{pct(r,"mean_seg_R99")}|{r["final_kb_size"]}|{r["retirements"]}|{float(r["total_wall_s"]):.3f}|'
 text=['# P2.5b — Capped knowledge base (testing retirement)', '', '## Protocol', '', 'A stored drive receives accurate offline geotags (its ground-truth poses). Every query is localized only against previously recorded and currently stored drives. The original P2.5 pool, chronological order, labels, descriptors, MFVL source, matching parameters (eta=0.1, K=30, factor=3, k_coarse=100), localization rules, scoring and lambda=0.5 are unchanged. Query ground truth is evaluation-only. No tuning or new graph solves: all 198 frozen chronological pair predictions and their measured matching times are reused, so this is an exact replay of the pairwise matching stage and a new simulation of policy-specific admission, retirement, fusion and evaluation. Input checks verify all 48 original descriptor/pose hashes and all original source hashes.', '', 'M1-cap admits every query after evaluation. M3-cap admits if its oracle condition label is absent from the **current** KB, not from the entire history. When full, R-use removes the least-used eligible existing drive over the current and preceding two localization runs (selected-frame counts for L1/L2, one anchor selection per run for L3/L4; witnesses not counted); ties oldest. R-age removes oldest eligible drive. L4 protects the earliest currently stored day-clear drive once available; before a clear drive is stored, its best-ranked fallback is not a permanent anchor and retirement is unrestricted. Each descriptor/policy/rule has an independent state. All new variants have at least one actual retirement. The final drive is admitted/retired after evaluation if the policy requires it. Counts are reported both over all 11 queries and over each cohort. Initial drive is not evaluated.', '', 'The primary cohort is drives 4–12; snow is a warm-up-only observation, while night and rain each have one query. No synthetic replacement observations are introduced. Condition coverage uses oracle labels. The evening and low-sun proxies retain the original day-overcast and day-clear labels. Unconditional accuracy is not guaranteed by retirement. Comparisons across policies are descriptive for these drives, not selection/tuning or deployment-calibrated threshold claims.', '', 'Time is P2.5 component accounting: original per-pair cosine/centring/solve measurements charged for every stored drive, plus ranking and fusion/scoring. Identical original rule/KB states retain original fusion time; new states measure fusion/scoring on the same CPU model, with four-thread limits. Ranking is remeasured; minor session-level timing variability is possible. Evaluation, offline geotags, checkpoint I/O, and storage operations are excluded. M1/M3 original rows are preserved exactly, apart from appended bookkeeping columns. No retirement compute overhead is added to localization time.', '', '## Drive order', '|Index|Sequence|Condition|Role|','|---:|---|---|---|']
 for i,q in enumerate(IDS,1):text.append(f'|{i}|{q}|{LABEL[q]}|'+('initial' if i==1 else 'warm-up' if i<4 else 'primary')+'|')
 text+=['','## Primary results','All percentages are equal-drive means. Seg R99 = recall at 99% precision after segmentation. Time covers drives 4–12; retirements cover drives 2–12. Full KB members and primary-only retirement counts are in the CSV.','', '|Descriptor|Policy|Rule|Acc25 (%)|Seg R99 (%)|Final KB|Retirements|Time (s)|','|---|---|---|---:|---:|---:|---:|---:|']
 for d in DESCS:
  for m in ['M1','M3']+list(VARIANTS):
   text.append(table_row(find(d,m,'L1')))
 text+=['','## Retirement effects','Paired usage-minus-age differences, matched by descriptor, admission, capacity and localization rule (12 drives, same nine-query primary evaluation). Positive values favor usage-based retirement.','', '|Descriptor|Admission|Cap|Rule|Delta Acc25 (pp)|Delta seg R99 (pp)|','|---|---|---:|---|---:|---:|']
 contrasts=[]
 for d,m,c,l in product(DESCS,['M1','M3'],[2,3],RULES):
  u=find(d,f'{m}-C{c}-R-use',l);v=find(d,f'{m}-C{c}-R-age',l);da=100*(float(u['mean_acc25'])-float(v['mean_acc25']));dr=100*(float(u['mean_seg_R99'])-float(v['mean_seg_R99']));contrasts.append(dict(descriptor=d,admission=m,cap=c,rule=l,delta_acc25_pp=da,delta_seg_R99_pp=dr))
 write_csv(out/'retirement_contrasts.csv',contrasts)
 for d in DESCS:
  b=[r for r in contrasts if r['descriptor']==d];fmt=lambda k:'/'.join(str(sum((r[k]>1e-10 if i==0 else abs(r[k])<=1e-10 if i==1 else r[k]<-1e-10) for r in b)) for i in range(3));text.append(f'|{d}|{fmt("delta_acc25_pp")}|{fmt("delta_seg_R99_pp")}|')
 text+=['','Usage-based retirement is not uniformly superior. On MixVPR, usage-based retirement is never worse in this sweep; for ResNet101 and HOG, age-based retirement often improves accuracy. The highest observed R99 for each descriptor is achieved at cap 2, but the small chronological sample does not establish a universal deployment optimum.']
 text+=['','## Condition-specific results','The full condition-specific table contains all policies/rules, all three conditions and primary-only views. Snow-primary has n=0 and blank metrics. Below: L1, all evaluable queries of each condition, accuracy / segmented R99 (%).','', '|Descriptor|Policy|Night|Snow (warm-up)|Rain|','|---|---|---:|---:|---:|']
 for d,m in product(DESCS,['M1','M3','M1-C2-R-age','M3-C2-R-use']):
  text.append(f'|{d}|{m}|'+ '|'.join(pct(find(d,m,'L1',c),'mean_acc25')+' / '+pct(find(d,m,'L1',c),'mean_seg_R99') for c in ['night','snow','rain'])+'|')
 text+=['','## Saved-record audit','The independent audit recomputed rankings, geographic errors, confidence scores, all stored threshold masks and metrics, frame threshold optima, and every causal KB transition. Literal segmentation was checked at each distinct non-null reported state/precision witness. The audit is not a second execution of the graph solver or an independent exhaustive segmentation-frontier search.','```json',json.dumps(a,indent=2),'```','', 'The figures show all 20 P2.5 points and 32 new capped points at exact coordinates, without jitter. Coincident points are enumerated in figure_points.csv. The main ZIP includes code, per-drive CSVs, JSONs, summaries, figures and audit. Per-frame records are optional supplementary descriptor-specific archives; the original frozen pair records remain in the prior P2.5 trace archives.']
 (out/'report.md').write_text('\n'.join(text)+'\n');(ROOT/'report.md').write_bytes((out/'report.md').read_bytes())
 def package(name,files):
  target=dest/name;lines=[]
  with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
   for p,n in files:z.write(p,n);lines.append(f'{sha(p)}  {n}')
   z.writestr('SHA256SUMS.txt','\n'.join(lines)+'\n')
  with zipfile.ZipFile(target) as z:
   assert z.testzip() is None and len(z.namelist())==len(lines)+1
   for l in lines:h,n=l.split('  ',1);assert hashlib.sha256(z.read(n)).hexdigest()==h
  print(name,target.stat().st_size,len(lines),'checksums',flush=True)
 files=[(p,str(p.relative_to(ROOT))) for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and 'records' not in p.parts and p.suffix in ('.py','.csv','.json','.txt','.md','.zip','.png','.log')];package('Boreas_P2_5b_final.zip',files)
 for d in DESCS:package(f'Boreas_P2_5b_traces_{d}.zip',[(p,'results/boreas/'+str(p.relative_to(out))) for p in (out/'records'/d).rglob('*') if p.is_file()])
if __name__=='__main__':main()
