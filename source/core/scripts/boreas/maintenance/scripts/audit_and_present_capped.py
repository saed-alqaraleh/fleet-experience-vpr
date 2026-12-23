"""Independent policy/metric replay, combined original comparisons and figures."""
from run_capped import *
from collections import defaultdict
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def flat(r):return {k:json.dumps(v,separators=(',',':')) if isinstance(v,(list,dict)) else v for k,v in r.items() if k!='segmentation_diagnostics'}

def audit(old,P,out,descs=DESCS):
 op=old/'results/boreas';counts=Counter();allrows=[];delta=0.;seen=set()
 for d in descs:
  doc=json.loads((out/f'maintenance_capped_{d}.json').read_text());assert doc['drive_order']==IDS;rows=doc['records'];assert len(rows)==352
  for q in IDS[1:]:
   idx=IDS.index(q)+1; block=[r for r in rows if r['query']==q];assert len(block)==32
   pairs={r:pair_match(op,d,q,r,None,P) for r in IDS[:idx-1]};counts['chronological_pairs']+=len(pairs)
   memo={};
   for x in block:
    m,l=x['policy'],x['rule'];kb=x['kb_before'];rank=sorted(kb,key=lambda r:(float(np.median(pairs[r][1])),r));assert rank==x['rank'] and x['rank_medians']==[pairs[r][2]['median_best_cost'] for r in rank] and all(r<q for r in kb)
    trace=out/'records'/d/q/f'{m}_{l}.npz';assert sha(trace)==x['trace_sha256'];key=(tuple(kb),l)
    if key not in memo:memo[key]=localize(kb,rank,l,pairs,P)
    chosen,f,s,used,anchor,w,usage=memo[key];assert used==x['used'] and anchor==x['anchor'] and w==x['witnesses'] and usage==x['usage']
    # independently recompute per-reference geographic errors and all accepted counts
    e=np.empty(len(f));
    for r in set(chosen):
     mask=chosen==r;e[mask]=ev.haversine(P[q][mask,0],P[q][mask,1],P[r][f[mask],0],P[r][f[mask],1])
    good=e<=25;n=len(e);o=np.argsort(s,kind='stable');ends=np.r_[np.flatnonzero(np.diff(s[o])>0),n-1];tp=np.cumsum(good[o])[ends];pr=tp/(ends+1)
    with np.load(trace,allow_pickle=False) as z:
     assert np.array_equal(chosen,z['matched_reference']) and np.array_equal(f,z['matched_frame']) and np.array_equal(s,z['score']);assert np.allclose(e,z['error_m'],atol=1e-9,rtol=0);delta=max(delta,float(np.max(np.abs(e-z['error_m']))));assert x['acc10']==float((e<=10).mean()) and x['acc25']==float(good.mean());counts['geographic_score_replay']+=1
     for tag,pp in product(['frame','seg'],[95,99]):
      k=f'{tag}_R{pp}';tau=x[k+'_tau'];mask=np.zeros(n,bool) if tau is None else (s<=tau if tag=='frame' else segment_fast(s,tau,.5));assert np.array_equal(mask,z[k]);accepted=int(mask.sum());correct=int((mask&good).sum());assert x[k]==correct/n and x[k+'_accepted']==accepted and x[k+'_precision']==(correct/accepted if accepted else 1.) and x[k+'_precision']>=pp/100;counts['threshold_replay']+=1
      if tag=='frame':assert correct==max(tp[pr>=pp/100],default=0);counts['frame_optimum']+=1
      elif tau is not None:
       key=(d,q,tuple(kb),l,pp)
       if key not in seen:assert np.array_equal(mask,cf.segment_no_match(s,tau,.5));seen.add(key);counts['literal_segmentation_witnesses']+=1
    # independent time-component accounting and coverage
    assert abs(x['pair_s']-sum(pairs[r][2]['wall_s'] for r in kb))<1e-10 and abs(x['wall_s']-x['pair_s']-x['ranking_s']-x['fusion_s'])<1e-10
   print('Audited prediction group',d,idx,flush=True)
  for m,l in product(VARIANTS,RULES):
   b=sorted([r for r in rows if (r['policy'],r['rule'])==(m,l)],key=lambda r:r['drive_index']);assert len(b)==11
   kb=[IDS[0]];hist=[];adm,C,ret=VARIANTS[m];fixed=None
   for x in b:
    q=x['query'];assert x['kb_before']==kb and len(kb)<=C and x['kb_size']==len(kb)
    fixed=min([r for r in kb if LABEL[r]=='day-clear'],default=None) if l=='L4' else None
    assert x['protected_anchor']==fixed and (fixed is None or x['anchor']==fixed)
    hist.append(x['usage']);use={r:sum(u.get(r,0) for u in hist[-3:]) for r in kb};assert x['usage_last3']==use
    add=adm=='M1' or not any(LABEL[r]==LABEL[q] for r in kb);victim=None
    if add:
     if len(kb)==C:
      candidates=set(kb)-({fixed} if fixed else set());assert candidates
      victim=sorted(candidates,key=lambda r:(use[r],IDS.index(r)) if ret=='R-use' else (IDS.index(r),))[0];kb=[r for r in kb if r!=victim]
     kb=kb+[q]
    assert x['store']==add and x['retired']==victim and x['kb_after']==kb and len(kb)<=C and x['kb_size_after']==len(kb) and (fixed is None or fixed in kb)
    counts['storage_transition']+=1;counts['actual_retirements']+=int(victim is not None)
   assert sum(x['retired'] is not None for x in b)>0,(d,m,l)
  allrows+=rows
 return allrows,dict(counts,max_geographic_error_delta_m=delta,complete=len(allrows)==352*len(descs))

def present(old,rows,out):
 op=old/'results/boreas';oldsum=list(csv.DictReader((op/'summary.csv').open()));oldprimary=[r for r in oldsum if r['cohort']=='primary_4_12'];originalrows=list(csv.DictReader((op/'per_drive.csv').open()));write_csv(out/'per_drive.csv',[flat(r) for r in rows]);shutil.copy2(op/'drive_order.csv',out/'drive_order.csv')
 summaries=[]
 for d in DESCS:
  dr=[r for r in rows if r['descriptor']==d];write_csv(out/f'per_drive_{d}.csv',[flat(r) for r in dr])
  for m,l in product(VARIANTS,RULES):
   a=[r for r in dr if (r['policy'],r['rule'])==(m,l)];assert len(a)==11;write_csv(out/'tables'/d/f'{m}_{l}.csv',[flat(r) for r in a])
   for cohort in COHORTS:
    b=[r for r in a if (cohort=='primary_4_12' and r['drive_index']>=4) or cohort=='all_evaluated' or r['condition']==cohort or (cohort.endswith('_primary') and r['condition']==cohort.removesuffix('_primary') and r['drive_index']>=4)];n=len(b);exp=9 if cohort=='primary_4_12' else 11 if cohort=='all_evaluated' else sum(LABEL[s]==cohort.removesuffix('_primary') for s in IDS[(3 if cohort.endswith('_primary') else 1):]);assert n==exp
    rr=dict(descriptor=d,policy=m,rule=l,cohort=cohort,n=n,expected_n=exp,complete=True)
    for k in ['acc10','acc25','frame_R95','frame_R99','seg_R95','seg_R99','kb_size','coverage25']:rr['mean_'+k]=float(np.mean([x[k] for x in b])) if n else None
    rr.update(final_kb_size=a[-1]['kb_size_after'],final_kb_members=';'.join(a[-1]['kb_after']),final_stored_frames=a[-1]['stored_frames_after'],final_descriptor_bytes=a[-1]['stored_descriptor_bytes_after'],total_wall_s=sum(x['wall_s'] for x in b) if n else None,all_evaluated_wall_s=sum(x['wall_s'] for x in a),last_evaluated_drive=12,retirements=sum(x['retired'] is not None for x in a),cohort_retirements=sum(x['retired'] is not None for x in b),source='P2.5b',cap=VARIANTS[m][1],admission=VARIANTS[m][0],retirement_rule=VARIANTS[m][2]);summaries.append(rr)
 # Original comparisons retain exact CSV field strings and numbers, only append new metadata.
 originals=[dict(r,retirements=0,cohort_retirements=0,source='P3.2 fresh P2.5',cap='',admission=r['policy'],retirement_rule='') for r in oldsum if r['policy'] in ('M1','M3')];all_s=summaries+originals
 assert len(summaries)==256*len(DESCS) and len(originals)==64*len(DESCS)
 write_csv(out/'summary.csv',all_s);write_csv(out/'summary_primary.csv',[r for r in all_s if r['cohort']=='primary_4_12']);write_csv(out/'summary_by_condition.csv',[r for r in all_s if r['cohort'] not in ('primary_4_12','all_evaluated')]);write_csv(out/'summary_all_drives.csv',[r for r in all_s if r['cohort']=='all_evaluated']);write_csv(out/'per_drive_original_M1_M3.csv',[r for r in originalrows if r['policy'] in ('M1','M3')]);shutil.copy2(op/'summary.csv',out/'P2_5_original_summary.csv')
 # Plot all 20 previous points and 32 capped points per descriptor, without jitter.
 prim=[r for r in summaries if r['cohort']=='primary_4_12']+oldprimary
 colors=plt.rcParams['axes.prop_cycle'].by_key()['color'];marks=['o','s','^','D'];base=['M0','M1','M2','M3','M4'];keyrows=[]
 for d in DESCS:
  groups=defaultdict(list)
  for r in prim:
   if r['descriptor']==d:groups[(100*float(r['mean_acc25']),100*float(r['mean_seg_R99']))].append((r['policy'],r['rule']))
  fig,ax=plt.subplots(figsize=(10,7));ordered=sorted(groups);ids={xy:i+1 for i,xy in enumerate(ordered)}
  for xy,combos in groups.items():
   for j,(m,l) in enumerate(combos):
    oldpoint=m in base;col=colors[base.index(m)] if oldpoint else colors[5+(['M1','M3'].index(VARIANTS[m][0])*2+VARIANTS[m][1]-2)];hollow=oldpoint or VARIANTS[m][2]=='R-age';ax.scatter(*xy,marker=marks[RULES.index(l)],s=(50 if oldpoint else 90)+10*(len(combos)-j-1),facecolors='none' if hollow else col,edgecolors=col,alpha=.8,linewidths=1.2,zorder=3+j);keyrows.append(dict(descriptor=d,point_id=ids[xy],policy=m,rule=l,accuracy_pct=xy[0],seg_R99_pct=xy[1]))
  ax.set(xlabel='Mean accuracy within 25 m (%)',ylabel='Mean recall at 99% precision after segmentation (%)',title=f'{d}: chronological KB maintenance with retirement (drives 4–12)');ax.grid(alpha=.2);ax.margins(.08)
  handles=[Line2D([0],[0],marker='o',color=colors[i],markerfacecolor='none',linestyle='',label=f'P2.5 {m}') for i,m in enumerate(base)]
  handles += [Line2D([0],[0],marker='o',color=colors[5+i],linestyle='',label=f'{m} cap {c}') for i,(m,c) in enumerate(product(['M1','M3'],[2,3]))]
  handles += [Line2D([0],[0],marker='o',color='gray',linestyle='',label='R-use (filled)'),Line2D([0],[0],marker='o',color='gray',markerfacecolor='none',linestyle='',label='R-age (open)')]+[Line2D([0],[0],marker=marks[i],color='gray',linestyle='',label=l) for i,l in enumerate(RULES)]
  ax.legend(handles=handles,ncol=4,loc='upper center',bbox_to_anchor=(.5,-.12),fontsize=9);fig.subplots_adjust(bottom=.26);fig.text(.5,.025,'Exact coordinates; coincident points overlap. See figure_points.csv for all 52 combinations.',ha='center',fontsize=9);fig.savefig(out/f'maintenance_capped_{d}.png',dpi=220,bbox_inches='tight');plt.close(fig)
 write_csv(out/'figure_points.csv',keyrows);return all_s

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--work',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--desc',choices=DESCS);ap.add_argument('--present-only',action='store_true');args=ap.parse_args();old=args.work/'original';P={s:np.array([[float(r['latitude']),float(r['longitude'])] for r in csv.DictReader((args.work/'data'/f'{s}_poses.csv').open())]) for s in IDS}
 if args.present_only:
  rows=[r for d in DESCS for r in json.loads((args.out/f'maintenance_capped_{d}.json').read_text())['records']];checks=Counter();delta=0.
  for d in DESCS:
   a=json.loads((args.out/f'audit_{d}.json').read_text());assert a.pop('complete');delta=max(delta,a.pop('max_geographic_error_delta_m'));checks.update(a)
  sums=present(old,rows,args.out);atomic(args.out/'independent_audit.json',dict(checks,max_geographic_error_delta_m=delta,complete=True));print(checks,flush=True)
 elif args.desc:
  with threadpool_limits(limits=4):rows,checks=audit(old,P,args.out,[args.desc])
  atomic(args.out/f'audit_{args.desc}.json',checks);print(checks,flush=True)
 else:
  with threadpool_limits(limits=4):rows,checks=audit(old,P,args.out);sums=present(old,rows,args.out)
  atomic(args.out/'independent_audit.json',checks);print(checks,flush=True)
if __name__=='__main__':main()
