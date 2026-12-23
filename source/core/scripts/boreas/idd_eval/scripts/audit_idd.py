"""Independent IDD geographic and metric replay, including vectorized literal Potts DP."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from audit_boreas import gps,nn_brute,readpose
from common import ROOT,sha,atomic
from mfvl import confidence

def masks(s,taus,lam=.5):
 n=len(s); t=len(taus); c0=taus.copy();c1=np.full(t,s[0]);back=np.zeros((n,t,2),bool)
 for j in range(1,n):
  back[j,:,0]=c0>c1+lam;back[j,:,1]=c1<=c0+lam
  c0,c1=np.minimum(c0,c1+lam)+taus,np.minimum(c1,c0+lam)+s[j]
 lab=np.zeros((t,n),bool);lab[:,-1]=c1<c0
 for j in range(n-1,0,-1):lab[:,j-1]=back[j,np.arange(t),lab[:,j].astype(int)]
 return lab

def metrics(s,e,nn,tol,seg):
 pos=nn<=tol; correct=e<=tol;fin=np.isfinite(s);ts=np.quantile(s[fin],np.linspace(0,1,100 if seg else 200));a=masks(s,ts) if seg else (fin[None,:] & (s[None,:]<=ts[:,None]));tp=(a&correct).sum(1);fp=(a&~correct).sum(1);p=np.divide(tp,tp+fp,out=np.ones(len(tp)),where=tp+fp>0);r=tp/max(1,pos.sum());o=np.argsort(r)
 return {f'positive@{tol}m':int(pos.sum()),f'coverage@{tol}m':float(pos.mean()),f'acc@{tol}m':float(correct[pos].mean()) if pos.any() else None,f'acc_all@{tol}m':float(correct.mean()),f'PR-AUC@{tol}m':float(np.trapezoid(p[o],r[o])),**{f'R@{int(th*100)}P@{tol}m':float(r[p>=th].max()) if (p>=th).any() else 0. for th in (.95,.99)}}

def main(data,out):
 manifest=json.loads((out/'idd_input_manifest.json').read_text());assert len(manifest)==9
 original={n:h for h,n in (x.split(maxsplit=1) for x in (data/'SHA256SUMS.txt').read_text().splitlines())};assert len(original)==16
 for n,h in original.items():assert sha(data/n)==h,n
 for n,h in manifest.items():assert original[n]==h
 sources=json.loads((ROOT/'source_manifest.json').read_text());assert all(sha(ROOT/n)==h for n,h in sources.items())
 P={d:readpose(data,d) for d in ('d0','d1','d2')};z=json.loads((out/'idd_multimodal_v2.json').read_text());rows=[];error_max=metric_max=0.;groups=segrows=literal=single_invariance=0;cov={};scales={}
 for d,qs in z.items():
  for q,cases in qs.items():
   others=[x for x in P if x!=q]
   assert set(cases)=={'full_multi','partial_multi',*('full_'+x for x in others)}
   for setup,rec in cases.items():
    f=out/'idd_records'/'records'/d/q/setup;assert json.loads((f/'complete.json').read_text())==rec
    refs=others if setup.endswith('multi') else [setup[5:]];bounds=[(0,.6),(.4,1)] if setup=='partial_multi' else [(0,1)]*len(refs);rp=[]
    assert len(rec['reference_slices'])==len(refs)
    for r,(a,b),sl in zip(refs,bounds,rec['reference_slices']):
     lo,hi=round(a*len(P[r])),round(b*len(P[r]));assert sl==dict(reference=r,start=lo,stop_exclusive=hi,full_frames=len(P[r]),retained_frames=hi-lo);rp.append(P[r][lo:hi])
    qp=P[q];nn=nn_brute(qp,rp);groups+=1;cov[q+'/'+setup]={'within25':int((nn<=25).sum()),'frames':len(qp),'max_nearest_m':float(nn.max())};scales[d+'/'+q+'/'+setup]=rec['scale'];assert rec['centering']==('retrieval-centred' if setup=='partial_multi' else 'coarse-to-fine proportional');assert len(rec['rows'])== (5 if setup=='partial_multi' else 17 if setup=='full_multi' else 13)
    with np.load(f/'frames.npz',allow_pickle=False) as t:
     assert np.array_equal(t['query_pos'],qp) and np.allclose(nn,t['nearest_m'],atol=1e-6,rtol=0)
     for k,row in enumerate(rec['rows']):
      assert (row['descriptor'],row['query'],row['setup'])==(d,q,setup);br,bf,s,old=(t[f'{k}_{x}'] for x in ('ref','frame','score','error'));s=s.astype(float);e=np.full(len(qp),np.inf)
      assert np.all((bf<0)|((br>=0)&(br<len(rp))))
      for i,p in enumerate(rp):
       ix=(br==i)&(bf>=0);assert np.all(bf[ix]<len(p));e[ix]=gps(qp[ix],p[bf[ix]])
      assert np.allclose(e,old,atol=1e-6,rtol=0);fin=np.isfinite(e);error_max=max(error_max,float(np.max(np.abs(e[fin]-old[fin]),initial=0)))
      seg=row['method'].endswith('/ segmentation');segrows+=seg
      if seg:
       ts=np.quantile(s[np.isfinite(s)],np.linspace(0,1,100));ms=masks(s,ts)
       for j in (0,25,50,75,99):assert np.array_equal(ms[j],confidence.segment_no_match(s,ts[j],.5));literal+=1
      vals={'median_err_m':float(np.median(e)),'query_frames':len(qp)}
      for tol in (10,25):vals.update(metrics(s,e,nn,tol,seg))
      for name,v in vals.items():
       if v is None:assert row[name] is None
       else:
        delta=abs(v-row[name]);metric_max=max(metric_max,delta);assert delta<(1e-6 if name=='median_err_m' else 1e-12),(d,q,setup,k,name,v,row[name])
      rows.append(row)
     if len(refs)==1:
      for eta in (.01,.1):
       idx=[k for k,r in enumerate(rec['rows']) if r['eta']==eta and ' / ' not in r['method']];assert len(idx)==3
       for k in idx[1:]:
        for suffix in ('ref','frame','score'):assert np.array_equal(t[f'{idx[0]}_{suffix}'],t[f'{k}_{suffix}'])
        single_invariance+=1
 assert groups==24 and len(rows)==288
 with (out/'idd_multimodal_v2_metrics.csv').open() as f:
  cr=list(csv.DictReader(f));assert len(cr)==len(rows)
  for c,r in zip(cr,rows):assert all(c[k]==('' if v is None else str(v)) for k,v in r.items())
 summary=list(csv.DictReader((out/'idd_multimodal_v2_summary.csv').open()));assert len(summary)==70
 for ss in summary:
  rr=[r for r in rows if r['descriptor']==ss['descriptor'] and r['method']==ss['method'] and (r['setup'] if r['setup'] in ('full_multi','partial_multi') else 'full_single')==ss['setup']];assert len(rr)==int(ss['cases'])
  for k in ('coverage@25m','acc@25m','acc_all@25m','R@99P@25m'):assert abs(np.mean([r[k] for r in rr])-float(ss['mean_'+k]))<1e-12
 a=dict(complete=True,groups=groups,metric_records=len(rows),input_manifest_entries_verified=len(original),required_input_hashes_verified=len(manifest),source_hashes_verified=len(sources),segmentation_records=segrows,literal_segmentation_mask_checks=literal,single_reference_eta_ref_invariance_comparisons=single_invariance,summary_rows=len(summary),max_error_replay_difference_m=error_max,max_metric_replay_difference=metric_max,coverage=cov,fine_scales=scales);atomic(out/'idd_audit.json',a);print(json.dumps(a,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--out',type=Path,default=ROOT/'results');a=p.parse_args();main(a.data,a.out)
