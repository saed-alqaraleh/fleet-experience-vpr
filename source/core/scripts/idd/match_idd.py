"""Fresh four-descriptor IDD evaluation, preserving P2.4 full/partial reference splits."""
import os,sys,argparse,csv,json,time,platform,hashlib,types
from pathlib import Path
import numpy as np
from numba import set_num_threads
from threadpoolctl import threadpool_limits
from mfvl import baselines,confidence,evaluate,maxflow_linker as mf
from bonn_single import viterbi
from fast_helpers import seq_fast,segment_pr,avail,segment_fast,ORIG_SEG
from extract_megaloc import sha,atomic_json
ROOT=Path(__file__).resolve().parent
DS={'megaloc':8448,'mixvpr':4096,'resnet101':2048,'hog':1024};DRIVES=('d0','d1','d2')
# Same overflow-only bound as the audited Boreas runs. No objective/scale changes.
SRC=(ROOT/'mfvl/maxflow_linker.py').read_text();OLD='    if big >= 2**31:\n        raise ValueError("graph too large for int32 capacities; lower `scale` or use windows")';NEW='    if big >= 2**31:\n        big = int(csh_int.sum(axis=(0, 1)).min()) + 1\n        if big >= 2**31:\n            raise ValueError("known feasible cut exceeds int32 capacity")';assert SRC.count(OLD)==1
safe=types.ModuleType('mfvl._idd_safe');sys.modules[safe.__name__]=safe;exec(compile(SRC.replace(OLD,NEW),safe.__name__,'exec'),safe.__dict__)

def writecsv(p,rs):
    keys=list(dict.fromkeys(k for r in rs for k in r));t=p.with_suffix('.tmp')
    with t.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rs)
    os.replace(t,p)
def prior(c):
    J,R=c.shape;diag=np.rint(np.arange(J)*(R-1)/max(1,J-1)).astype(int);return np.where(np.abs(np.arange(R)[None,:]-diag[:,None])>300,np.float32(3),c)
def merge(pairs):
    f=np.stack([p[0] for p in pairs]);s=np.stack([p[1] for p in pairs]);b=s.argmin(axis=0);j=np.arange(len(b));return b,f[b,j],s[b,j]
def path_one(c):
    C=prior(np.clip(c,0,1));C[C==3]=np.inf;f=viterbi(C,2,np.inf);assert (f>=0).all();s=C[np.arange(len(f)),f];assert np.isfinite(s).all();return f,s

def centres(c,partial,legacy=False):
    factor,k=(5,60) if legacy else (3,100)
    if not partial:return safe.coarse_to_fine_centres(c,factor=factor,k_coarse=k)
    # P2.4 partial traversal retrieval-centred initialization, with updated coarse parameters.
    J,R=c.shape;sub=c[::factor,::factor];Jc,Rc=sub.shape;diag=mf.coarse_centres(sub,window=51)
    res=safe.link_windowed([sub],k,centres=[diag],eta=.1,window=min(Jc,300),overlap=min(Jc-1,50));f=res.best_frame.astype(float);ok=f>=0
    f=np.interp(np.arange(Jc),np.flatnonzero(ok),f[ok]) if ok.any() else diag.astype(float)
    full=np.interp(np.arange(J),np.arange(Jc)*factor,f*factor);pad=np.pad(full,5,mode='edge');return np.clip(np.rint(np.median(np.lib.stride_tricks.sliding_window_view(pad,11),axis=1)).astype(int),0,R-1)

def metrics(res,qp,rp,near,seg=False):
    br,bf,s=res;e=evaluate.match_errors(br,bf,qp,rp);m=dict(query_frames=len(qp),median_err_m=float(np.median(e)) if np.isfinite(np.median(e)) else None)
    for tol in (10,25):
        p=near<=tol;pr=segment_pr(s,e,tol,p) if seg else evaluate.pr_curve(s,e,tol,p)
        m.update({f'positive@{tol}m':int(p.sum()),f'coverage@{tol}m':float(p.mean()),f'acc@{tol}m':float((e[p]<=tol).mean()) if p.any() else None,f'acc_all@{tol}m':float((e<=tol).mean()),f'PR-AUC@{tol}m':float(pr['auc'])})
        for prec in (95,99):
            ok=pr['precision']>=prec/100;m[f'R@{prec}P@{tol}m']=float(pr['recall'][ok].max()) if ok.any() else 0.
    return m,e

def run_group(out,desc,q,setup,qp,rp,cms,bounds,partial,cosine_s):
    folder=out/'records'/desc/q/setup;folder.mkdir(parents=True,exist_ok=True);done=folder/'complete.json';trace=folder/'frames.npz'
    if done.exists():
        r=json.loads(done.read_text());assert sha(trace)==r['trace_sha256'];return r
    near=np.min(np.stack([avail(qp,p) for p in rp]),axis=0);rows=[];tr=dict(nearest_m=near,query_pos=qp);cache={}
    def add(name,res,sec,eta=None,er=None,seg=False,coarse=None):
        m,e=metrics(res,qp,rp,near,seg);r=dict(descriptor=desc,query=q,setup=setup,method=name,eta=eta,eta_ref=er,coarse_factor=coarse,k_coarse=100 if coarse==3 else 60 if coarse==5 else None,match_seconds_excluding_cosine=sec,cosine_seconds=cosine_s,**m);key=str(len(rows));rows.append(r);tr.update({key+'_ref':res[0],key+'_frame':res[1],key+'_score':res[2],key+'_error':e});print(desc,q,setup,name,'acc10',m['acc@10m'],flush=True)
    def call(name,f):
        t=time.perf_counter();r=f();add(name,r,time.perf_counter()-t)
    call('single-frame',lambda:baselines.single_frame(cms));call('SeqSLAM',lambda:merge([seq_fast(c) for c in cms]))
    # Prior-based methods retain the P3.2 ±300-frame proportional prior.
    if not partial:
        t=time.perf_counter();cp=[prior(c) for c in cms];prior_s=time.perf_counter()-t
        t=time.perf_counter();add('single-frame + prior',baselines.single_frame(cp),time.perf_counter()-t+prior_s)
        t=time.perf_counter();add('SeqSLAM + prior',merge([seq_fast(c) for c in cp]),time.perf_counter()-t+prior_s);del cp
    call('forward-only path search (independent references)',lambda:merge([path_one(c) for c in cms]))
    # Include the earlier IDD eta_ref sweep, without redundant graph solving for single-ref coupling.
    for eta,legacy,ers in ((.01,True,[0.,.1,1.]+([.01] if len(cms)>1 else [])),(.1,False,[0.,.1,1.])):
        if partial and legacy:continue
        t=time.perf_counter();cen=[centres(c,partial,legacy) for c in cms];cs=time.perf_counter()-t
        for er in ers:
            key=(eta,er if len(cms)>1 else 0.)
            if key not in cache:
                t=time.perf_counter();r=safe.link_windowed(cms,30,eta=eta,eta_ref=er,centres=cen,reverse='inf',window=300,overlap=50,scale=1e4);sec=time.perf_counter()-t+cs;cache[key]=(r,sec)
            r,sec=cache[key];name=f'max-flow eta={eta:g}, eta_ref={er:g}'
            add(name,(r.best_ref,r.best_frame,r.best_cost),sec,eta,er,coarse=5 if legacy else 3)
            if not legacy:
                t=time.perf_counter();s=confidence.confidence_score(r,rp,a=1. if len(rp)>1 else 0.,metric='gps');confsec=time.perf_counter()-t
                if len(rp)>1:add(name+' / confidence',(r.best_ref,r.best_frame,s),sec+confsec,eta,er,coarse=3)
                add(name+' / segmentation',(r.best_ref,r.best_frame,s),sec+confsec,eta,er,True,coarse=3)
    tmp=trace.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**tr)
    os.replace(tmp,trace);r=dict(rows=rows,reference_slices=bounds,centering='retrieval-centred' if partial else 'coarse-to-fine proportional',trace_sha256=sha(trace));atomic_json(done,r);return r

def tests():
    rng=np.random.default_rng(24)
    for J,R in ((1,1),(5,9),(20,33),(31,65),(28,103)):
        for discrete in (True,False):
            c=rng.integers(0,20,(J,R)).astype(np.float32)/20 if discrete else rng.random((J,R),dtype=np.float32);a=baselines.seqslam(c,seq_len=10,v_min=.5,v_max=2.,n_v=20,contrast=False);b=seq_fast(c);assert np.array_equal(a[0],b[0]) and np.allclose(a[1],b[1],rtol=0,atol=1e-13)
    for n in (1,2,30,127):
        for discrete in (True,False):
            s=rng.integers(0,5,n).astype(float)/4 if discrete else rng.random(n)
            for t in np.quantile(s,np.linspace(0,1,11)):assert np.array_equal(ORIG_SEG(s,t,.5),segment_fast(s,t,.5))
    for _ in range(5):
        c=[rng.random((20,25),dtype=np.float32) for i in range(2)];cen=[centres(x,True) for x in c];r=safe.link_windowed(c,30,eta=.1,eta_ref=0,centres=cen);ind=[safe.link_windowed([x],30,eta=.1,centres=[z]) for x,z in zip(c,cen)];assert np.array_equal(r.ref_frame,np.stack([x.best_frame for x in ind]))
    print('Preflight parity: 10 SeqSLAM, 88 segmentation, 5 uncoupled graph tests passed',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path);p.add_argument('--threads',type=int,default=4);p.add_argument('--test-original-only',action='store_true',help=argparse.SUPPRESS);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);set_num_threads(a.threads)
    spec=json.loads((ROOT/'manifests/manifest.json').read_text())['idd'];ds=['hog','resnet101'] if a.test_original_only else list(DS);P={};hashes={}
    for d in DRIVES:
        p=a.data/f'{d}_poses.csv';assert sha(p)==spec[d]['pose_sha256'];hashes[p.name]=sha(p)
        with p.open(newline='',encoding='utf-8-sig') as f:rs=list(csv.DictReader(f))
        P[d]=np.array([[float(r['latitude']),float(r['longitude'])] for r in rs]);assert len(P[d])==spec[d]['n'] and np.isfinite(P[d]).all()
        for x in ds:
            f=a.data/f'{d}_{x}.npy';h=sha(f);assert x not in ('hog','resnet101') or h==spec[d][x+'_sha256'];hashes[f.name]=h
    config=dict(hashes=hashes,threads=a.threads,python=platform.python_version(),numpy=np.__version__,scipy=__import__('scipy').__version__,numba=__import__('numba').__version__,sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'fast_helpers.py',ROOT/'bonn_single.py',*sorted((ROOT/'mfvl').glob('*.py'))]},test_only=a.test_original_only)
    cfg=a.out/'configuration.json';assert not cfg.exists() or json.loads(cfg.read_text())==config,'Matching config/input changed';atomic_json(cfg,config)
    allres={};flat=[];audited=0
    with threadpool_limits(limits=a.threads):
        tests()
        for desc in ds:
            D={}
            for d in DRIVES:
                x=np.load(a.data/f'{d}_{desc}.npy',allow_pickle=False);assert x.shape==(len(P[d]),DS[desc]) and x.dtype==np.float16 and np.isfinite(x).all() and np.all(np.any(x!=0,axis=1));D[d]=x.astype(np.float32)
            allres[desc]={}
            for q in DRIVES:
                refs=[r for r in DRIVES if r!=q];pairs={};timing={};allres[desc][q]={}
                # Each full pair cosine matrix computed exactly once. Partial reference slices are exact column slices.
                for r in refs:
                    t=time.perf_counter();pairs[r]=mf.cosine_cost(D[q],D[r]);timing[r]=time.perf_counter()-t
                for ids,partial in ((refs,False),([refs[0]],False),([refs[1]],False),(refs,True)):
                    setup='partial_multi' if partial else 'full_multi' if len(ids)==2 else 'full_'+ids[0];bounds=[];rp=[];cms=[]
                    for r,(lo,hi) in zip(ids,[(0,.6),(.4,1)] if partial else [(0,1)]*len(ids)):
                        n=len(P[r]);i,j=round(lo*n),round(hi*n);bounds.append(dict(reference=r,start=i,stop_exclusive=j,full_frames=n,retained_frames=j-i));rp.append(P[r][i:j]);cms.append(np.ascontiguousarray(pairs[r][:,i:j]))
                    obj=run_group(a.out,desc,q,setup,P[q],rp,cms,bounds,partial,sum(timing[r] for r in ids));allres[desc][q][setup]=obj;flat.extend(obj['rows'])
                    with np.load(a.out/'records'/desc/q/setup/'frames.npz',allow_pickle=False) as z:
                        near=np.min(np.stack([avail(P[q],r) for r in rp]),axis=0);assert np.array_equal(z['nearest_m'],near)
                        for i,row in enumerate(obj['rows']):
                            k=str(i);res=tuple(z[k+'_'+v] for v in ('ref','frame','score'));m,e=metrics(res,P[q],rp,near,row['method'].endswith('/ segmentation'));assert np.allclose(e,z[k+'_error'],rtol=0,atol=1e-9)
                            for v,x in m.items():assert x==row[v] or (x is not None and row[v] is not None and abs(x-row[v])<1e-12),(row['method'],v,x,row[v])
                            audited+=1
                    atomic_json(a.out/'idd_results.json',allres);writecsv(a.out/'metrics.csv',flat)
    groups={}
    for row in flat:
        setup=row['setup'] if row['setup'] in ('full_multi','partial_multi') else 'full_single';groups.setdefault((row['descriptor'],setup,row['method']),[]).append(row)
    summary=[]
    for (desc,setup,method),rs in groups.items():
        r=dict(descriptor=desc,setup=setup,method=method,cases=len(rs))
        for k in ('coverage@10m','acc@10m','acc_all@10m','R@99P@10m','coverage@25m','acc@25m','acc_all@25m','R@99P@25m','median_err_m','match_seconds_excluding_cosine'):
            v=[x[k] for x in rs if x[k] is not None];r['mean_'+k]=float(np.mean(v)) if v else None
        summary.append(r)
    writecsv(a.out/'summary.csv',summary);expected=len(ds)*12;assert sum(len(q) for d in allres.values() for q in d.values())==expected and audited==len(flat)
    keys=('descriptor','query','setup','method');hist={tuple(r[k] for k in keys):r for r in csv.DictReader((ROOT/'historical_baseline_checks.csv').open())};checks=[]
    for row in flat:
        k=tuple(row[v] for v in keys)
        if k not in hist:continue
        prior_row=hist[k];item={v:row[v] for v in keys}
        for metric in ('acc@10m','acc@25m','R@99P@10m','R@99P@25m'):
            item[metric+'_delta']=float(row[metric])-float(prior_row[metric]) if row[metric] is not None and prior_row[metric] else None
        checks.append(item)
    assert len(checks)==84
    writecsv(a.out/'historical_spot_checks.csv',checks)
    delta=max(abs(v) for r in checks for k,v in r.items() if k.endswith('_delta') and v is not None)
    atomic_json(a.out/'audit.json',dict(complete=True,groups=expected,rows=len(flat),geographic_and_metric_replays=audited,test_only=a.test_original_only,inputs=hashes,historical_baseline_spot_checks=len(checks),max_historical_metric_delta=delta))
    lines=['# IDD fresh matching','',f'{expected} query/reference/descriptor groups; {len(flat)} method records, all replayed from saved traces. No historical results imported. Primary tolerance 10 m; 25 m retained for P2.4 continuity. Acc is conditional on geographic coverage; acc_all uses all query frames.','', 'Current min-cut: eta=.1, K=30, coarse factor=3, k_coarse=100, window=300, overlap=50. Legacy comparison uses factor=5, k_coarse=60, eta=.01. Path search F=2, h=infinity; each reference is solved independently, then per-frame lower path cost wins. Partial reference centering follows P2.4 retrieval initialization. Coupling sweep eta_ref=0,.1,1 retained. Single-reference identical coupling runs reuse the same graph output. Cosine time is shared across setups and is not summed as independent runtime.','', '| Descriptor | Setup | Method | Acc10 (%) | Acc25 (%) | R99@10 (%) |','|---|---|---|---:|---:|---:|']
    def fmt(x):return 'NA' if x is None else f'{100*x:.3f}'
    for r in summary:lines.append(f"| {r['descriptor']} | {r['setup']} | {r['method']} | {fmt(r['mean_acc@10m'])} | {fmt(r['mean_acc@25m'])} | {fmt(r['mean_R@99P@10m'])} |")
    (a.out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('MATCHING COMPLETE',a.out/'audit.json',flush=True)
if __name__=='__main__':main()
