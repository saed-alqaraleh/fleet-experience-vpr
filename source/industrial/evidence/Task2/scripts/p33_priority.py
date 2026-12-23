"""P3.3 priority tasks. Read-only experimental inputs; no images downloaded or matching rerun."""
from pathlib import Path
import os, sys, json, zipfile, hashlib, shutil, tempfile, re, io, difflib, datetime, traceback
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from zoneinfo import ZoneInfo
ROOT=Path('/content/drive/MyDrive/Boreas_AutoRun')
OUT=ROOT/'P3_3_priority'; OUT.mkdir(parents=True,exist_ok=True)
FINAL=ROOT/'P3_2b_FINAL_DELIVERY'/'P3_2b_FINAL_results_and_code.zip'
RUN=ROOT/'P3_2_consistent_fresh_cpu_fixed_t2'
MEGA=ROOT/'P3_2_megaloc/Boreas/P3_2_boreas_descriptors.zip'
ANCHOR='boreas-2021-04-08-12-44'
STATUS={}; NOTES=[]
def sha(b):return hashlib.sha256(b).hexdigest()
def member(z,suffix):
    names=[n for n in z.namelist() if n==suffix or n.endswith('/'+suffix)]
    if len(names)!=1:raise ValueError(f'{suffix}: {names}')
    return z.read(names[0])
def stage(name,fn):
    try:
        detail=fn();STATUS[name]={'status':'PASS','detail':detail}
        if isinstance(detail,dict) and (str(detail.get('historical_comparison','')).startswith('BLOCKED') or detail.get('unresolved_route_or_tags',0)):
            STATUS[name]['status']='PARTIAL'
    except Exception as e:STATUS[name]={'status':'BLOCKED','detail':str(e),'traceback':traceback.format_exc()}
    print(name,STATUS[name],flush=True)

def task2():
    from numba import njit
    assert FINAL.is_file(),FINAL
    tmp=Path(tempfile.mkdtemp(prefix='p33_'))
    with zipfile.ZipFile(FINAL) as z:
        # Read exact accepted tables and source modules; never import a modified matcher.
        d=pd.read_csv(io.BytesIO(member(z,'D2_selection.csv'))); assert len(d)==288
        pool=pd.read_csv(io.BytesIO(member(z,'scripts/boreas/selection/pool_source.csv')))
        b1=pd.read_csv(io.BytesIO(member(z,'B1_trust.csv')))
        for f in ['confidence.py','evaluate.py','__init__.py']:
            p=tmp/'mfvl'/f;p.parent.mkdir(exist_ok=True);p.write_bytes(member(z,'scripts/boreas/detours/mfvl/'+f))
        current_source=member(z,'scripts/boreas/selection/scripts/run_selection.py').decode()
        expected_pose=json.loads(member(z,'scripts/boreas/selection/input_manifest.json'))
        manifest=dict((n.strip(),h) for h,n in (line.split(maxsplit=1) for line in z.read('SHA256SUMS.txt').decode().splitlines() if line.strip()))
        for n in ['D2_selection.csv','B1_trust.csv','scripts/boreas/selection/pool_source.csv','scripts/boreas/selection/input_manifest.json','scripts/boreas/detours/mfvl/confidence.py','scripts/boreas/detours/mfvl/evaluate.py','scripts/boreas/selection/scripts/run_selection.py']:
            assert sha(z.read(n))==manifest[n],n
    d[d.method=='max-flow'].groupby(['descriptor','rule'])[['acc25','trust']].mean().reset_index().to_csv(OUT/'D2_P3_2b_original_means.csv',index=False)
    sys.path.insert(0,str(tmp))
    from mfvl import confidence as cf,evaluate as ev
    @njit
    def seg(s,tau,lam):
        J=len(s);back=np.zeros((2,J),np.int8);c0=tau;c1=s[0]
        for j in range(1,J):
            a=c0;b=c1
            if a<=b+lam:back[0,j]=0;c0=a+tau
            else:back[0,j]=1;c0=b+lam+tau
            if b<=a+lam:back[1,j]=1;c1=b+s[j]
            else:back[1,j]=0;c1=a+lam+s[j]
        lab=np.zeros(J,np.int8);lab[-1]=0 if c0<=c1 else 1
        for j in range(J-1,0,-1):lab[j-1]=back[lab[j],j]
        return lab.astype(np.bool_)
    rng=np.random.default_rng(33)
    for s in [rng.random(120),rng.integers(0,4,120).astype(float)]:
        for tau in np.quantile(s,np.linspace(0,1,11)):assert np.array_equal(seg(s,tau,.5),cf.segment_no_match(s,tau,.5))
    cf.segment_no_match=seg
    def trust(s,e,pos):
        p=cf.pr_from_segmentation(s,e,25,pos,.5); mask=p['precision']>=.99
        return float(p['recall'][mask].max()) if mask.any() else 0.
    def sphere(p):
        lat,lon=np.radians(p).T;return np.column_stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
    def dist(a,b):return ev.haversine(a[:,0],a[:,1],b[:,0],b[:,1])
    def near(q,p):return dist(q,p[cKDTree(sphere(p)).query(sphere(q))[1]])
    P={}; ids=set(pool.sequence)
    with zipfile.ZipFile(MEGA) as z:
        for r in pool.itertuples(index=False):
            name=r.sequence+'_poses.csv';raw=member(z,name)
            if sha(raw)!=expected_pose[name]:
                candidates=[ROOT/'Boreas_final.zip',ROOT/'Boreas_final_2.zip',ROOT/'P2_1_experience_pool/Boreas_P2_1_final.zip']+list(ROOT.glob('P1_1*/**/*.zip'))+list(ROOT.glob('P2_1*/**/*.zip'))
                for candidate in candidates:
                    if not candidate.is_file():continue
                    try:
                        with zipfile.ZipFile(candidate) as qz:rr=member(qz,name)
                        if sha(rr)==expected_pose[name]:raw=rr;break
                    except (ValueError,KeyError,zipfile.BadZipFile):continue
            assert sha(raw)==expected_pose[name],r.sequence;p=pd.read_csv(io.BytesIO(raw));assert len(p)==r.retained_frames
            P[r.sequence]=p[['latitude','longitude']].to_numpy();assert np.isfinite(P[r.sequence]).all()
    rank=pd.read_csv(RUN/'selection/ranking.csv');assert len(rank)==264
    s5=d[(d.rule=='S5 Single fixed reference')&(d.method=='max-flow')];assert len(s5)==24
    audit=[]; extra=[]
    for r in s5.to_dict('records'):
        desc,qn,q=r['descriptor'],r['query'],r['query_id']; assert r['references']==ANCHOR
        rr=rank[(rank.descriptor==desc)&(rank['query']==qn)].sort_values(['median_best_cost','sequence']);assert set(rr.sequence)==ids-{q} and len(rr)==11
        w=rr[rr.sequence!=ANCHOR].sequence.iloc[:2].tolist(); refs=[ANCHOR]+w
        fol=RUN/'selection/records'/desc/qn; traces=[]
        for sid in refs:
            f=fol/(sid+'_rank.npz');j=fol/(sid+'_rank.json');assert f.exists() and j.exists(),f
            with np.load(f,allow_pickle=False) as v: ix=v['frame']; c=v['cost']
            assert ix.shape==c.shape==(len(P[q]),) and np.all((ix>=0)&(ix<len(P[sid]))) and np.isfinite(c).all()
            med=rr[rr.sequence==sid].median_best_cost.iloc[0];assert abs(float(np.median(c))-med)<1e-12
            traces.append((ix,c,sha(f.read_bytes())))
        qp=P[q];ap=P[ANCHOR];af,c,_=traces[0];err=dist(qp,ap[af]);nn=near(qp,ap);pos=nn<=25;acc=float((err[pos]<=25).mean());single=trust(c,err,pos)
        assert abs(acc-r['acc25'])<1e-12 and abs(single-r['trust'])<1e-12,(desc,qn,acc,single,r['acc25'],r['trust'])
        score=cf.anchor_witness_score(c,ap[af],[P[sid][t[0]] for sid,t in zip(w,traces[1:])],a=1,d0=25)
        wit=trust(score,err,pos); historical=b1[(b1.descriptor==desc)&(b1['query']==qn)]
        if len(historical):assert abs(wit-historical.iloc[0].trust_witness)<1e-12
        # Preserve existing columns and metrics. Recompute confidence-dependent metrics; no fabricated runtime.
        row=r.copy();row.update(rule='S6 Fixed reference + 2 witnesses',method='anchor + witnesses',references=';'.join(refs),a=1,trust=wit,reused='saved independent rank traces; no new matching',fine_match_s_excluding_cached_cost_and_coarse=np.nan,overflow_windows=np.nan)
        for tol in (10,25):
            pp=nn<=tol; pr=ev.pr_curve(score,err,tol,pp);row[f'PR-AUC@{tol}m']=pr['auc']
            for k in (95,99):
                ok=pr['precision']>=k/100;row[f'R@{k}P@{tol}m']=float(pr['recall'][ok].max()) if ok.any() else 0.
        sg=cf.pr_from_segmentation(score,err,25,pos,.5); ok=sg['precision']>=.95;row['seg_R@95P@25m']=float(sg['recall'][ok].max()) if ok.any() else 0.;row['seg_PR-AUC@25m']=sg['auc']
        extra.append(row);audit.append(dict(descriptor=desc,query=qn,query_id=q,anchor=ANCHOR,witness1=w[0],witness2=w[1],acc25=acc,trust_single=single,trust_witness=wit,anchor_trace_sha256=traces[0][2],witness1_trace_sha256=traces[1][2],witness2_trace_sha256=traces[2][2]))
    result=pd.concat([d,pd.DataFrame(extra)],ignore_index=True);assert len(result)==312 and not result.duplicated(['descriptor','query','rule','method']).any()
    result.to_csv(OUT/'D2_selection_reconciled.csv',index=False);pd.DataFrame(audit).to_csv(OUT/'D2_witness_audit.csv',index=False)
    current=result[result.method.isin(['max-flow','anchor + witnesses'])].groupby(['descriptor','rule'])[['acc25','trust']].mean().reset_index();current.to_csv(OUT/'D2_reconciled_means.csv',index=False)
    # Test actual rule identity from all 24 groups, including top-2 ordering.
    for r in d[d.method=='max-flow'].itertuples(index=False):
        q=r.query_id; refs=r.references.split(';');rr=rank[(rank.descriptor==r.descriptor)&(rank['query']==r.query)].sort_values(['median_best_cost','sequence'])
        if r.rule=='S1 All':assert set(refs)==ids-{q}
        if r.rule=='S5 Single fixed reference':assert refs==[ANCHOR]
        if r.rule=='S4 top-2':assert set(refs)==set(rr.sequence.iloc[:2])
    NOTES.append('Current source selects all 11 other drives in S1, the top two ranked drives in S4 top-2, and April alone in S5. Multi-reference max-flow predictions and disagreement confidence differ from fixed-anchor prediction. The user-reported P2.2 MixVPR means (accuracy/trust) are S5 .997/.839, S1 .998/.998, top-2 .997/.996, anchor+witness .997/.997. Current MixVPR S5 .998474/.998474; S1 .991300/.849452; top-2 .988670/.986400. Night S1 accuracy .954782/trust .103693 versus S5 .995265/.995265. ResNet101 S5 trust .491986 vs reported historical .345. Current labels correct; no swapping. Prior factor 5 vs current factor 3 is a plausible protocol difference, not proven causal absent original source and controlled bridge. Do not merge protocols.')
    NOTES.append('P3.2b S1/S4/S5 labels verified against reference identities for all 24 groups; S6 holds anchor predictions and geographic coverage fixed, adds original B1 witness score, and reproduces 16 original B1 values and 24 S5 values. No new matching.')
    # Locate historical result archive without scanning raw camera files.
    old=[]
    for base,dirs,files in os.walk(ROOT.parent):
        dirs[:]=[x for x in dirs if x not in {'camera','raw_cache','checkpoints','records','groups','pairs','images_and_contact_sheets','.git','__pycache__'}]
        old.extend(Path(base)/n for n in files if n.lower()=='boreas_p2_2_final.zip' or ('p2_2' in n.lower() and 'boreas' in n.lower() and n.lower().endswith('.zip') and 'input' not in n.lower()))
    old+=list(Path('/content').glob('Boreas_P2_2_final.zip'))
    old=sorted(set(old),key=lambda p:(p.name!='Boreas_P2_2_final.zip',str(p)))
    if not old:
        NOTES.append('Historical P2.2 ZIP not found. Earlier record reports coarse factor 5; current source uses 3, k_coarse=100. Numerical causation and historical rule labels cannot be certified without the historical source and tables. Do not swap labels or claim factor alone explains differences.')
        return {'rows':len(result),'witness_rows':24,'historical_comparison':'BLOCKED: original P2.2 ZIP absent'}
    p=old[0];print('Historical P2.2:',p,flush=True)
    with zipfile.ZipFile(p) as z:
        names=[n for n in z.namelist() if n.endswith('/metrics.csv') or n=='metrics.csv']; sels=[n for n in z.namelist() if n.endswith('/run_selection.py') or n=='run_selection.py'];assert len(names)==1 and len(sels)==1,(names,sels)
        hist=pd.read_csv(io.BytesIO(z.read(names[0])));historical_source=z.read(sels[0]).decode();hist.to_csv(OUT/'D2_P2_2_original_metrics.csv',index=False)
        (OUT/'P2_2_vs_P3_2b_source.diff').write_text(''.join(difflib.unified_diff(historical_source.splitlines(True),current_source.splitlines(True),fromfile='P2.2',tofile='P3.2b')))
    hist=hist.rename(columns={'strategy':'rule','acc@25m':'acc25','seg_R@99P@25m':'trust'});keys=['descriptor','query','rule','method']; assert all(k in hist for k in keys+['acc25','trust'])
    comp=hist[keys+['acc25','trust','references']].merge(d[keys+['acc25','trust','references']],on=keys,suffixes=('_p22','_p32b'),how='outer',indicator=True);comp['delta_acc25']=comp.acc25_p32b-comp.acc25_p22;comp['delta_trust']=comp.trust_p32b-comp.trust_p22;comp.to_csv(OUT/'D2_paired_historical_comparison.csv',index=False)
    NOTES.append('Historical results and exact source diff exported; paired differences are observational, not a controlled factor-only ablation. Check old reference identities and confidence settings before assigning numerical causation.')
    return {'rows':len(result),'witness_rows':24,'historical_rows':len(hist),'paired_rows':len(comp)}

# Metadata only. The public S3 prefix list is independent of the catalog UI. Camera object listings give actual acquisition timestamps and total camera bytes without fetching images.
def inventory():
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    from concurrent.futures import ThreadPoolExecutor
    s3=boto3.client('s3',config=Config(signature_version=UNSIGNED,retries={'max_attempts':6,'mode':'standard'},max_pool_connections=16))
    seq=[]
    for page in s3.get_paginator('list_objects_v2').paginate(Bucket='boreas',Delimiter='/'):
        seq.extend(x['Prefix'].rstrip('/') for x in page.get('CommonPrefixes',[]) if re.fullmatch(r'boreas-\d{4}-\d{2}-\d{2}-\d{2}-\d{2}/',x['Prefix']))
    seq=sorted(set(seq));assert seq, 'No public sequence prefixes found'
    (OUT/'s3_sequence_ids.json').write_text(json.dumps(seq,indent=2))
    # Use the official browser-rendered catalog, capturing text and JSON (no media requests).
    from playwright.sync_api import sync_playwright
    url='https://www.boreas.utias.utoronto.ca/#/download'; payload=[]; texts=[]; dom=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,args=['--no-sandbox']);page=browser.new_page(viewport={'width':1600,'height':1000},timezone_id='America/Toronto')
        page.route('**/*',lambda r:r.abort() if r.request.resource_type in ('image','media','font') or re.search(r'/camera/\d+\.(png|jpg)',r.request.url) else r.continue_())
        def record(resp):
            try:
                ct=resp.headers.get('content-type','');length=int(resp.headers.get('content-length','0'))
                if 'json' in ct and length<20_000_000:payload.append({'url':resp.url,'json':resp.json()})
            except Exception:pass
        page.on('response',record);page.goto(url,wait_until='domcontentloaded',timeout=90000);page.wait_for_timeout(8000)
        # Collect rows and small cards for all catalog pages; do not click download.
        for i in range(120):
            body=page.locator('body').inner_text();texts.append(body)
            dom.extend(page.evaluate('''() => Array.from(document.querySelectorAll('tr,[role=row],article,li,div')).map(e=>e.innerText||'').filter(t=>t.length>8 && t.length<1400 && /20[12][0-9]/.test(t))'''))
            nxt=page.get_by_role('button',name=re.compile('^next( page)?$',re.I))
            if not nxt.count() or not nxt.first.is_enabled():break
            nxt.first.click();page.wait_for_timeout(400)
            if page.locator('body').inner_text()==body:break
        browser.close()
    (OUT/'official_catalog_text.txt').write_text('\n\n---PAGE---\n\n'.join(texts));(OUT/'official_catalog_dom.json').write_text(json.dumps(list(dict.fromkeys(dom)),indent=2));(OUT/'official_catalog_network.json').write_text(json.dumps(payload,indent=2))
    # Recover known official tags from the frozen original pool; supplement using exact catalog rows.
    with zipfile.ZipFile(FINAL) as z:pool=pd.read_csv(io.BytesIO(member(z,'scripts/boreas/selection/pool_source.csv')))
    known=pool.set_index('sequence').to_dict('index');used=set(known)|{'boreas-2025-08-13-09-21'}
    routes=['Glen Shields','St George','Suburbs','Industrial','Urban','Forest','Farm','Tunnel East','Tunnel West','Tunnel','Skyway','Regional','Freeway']
    weather=['Night','Dusk','Heavy Snow','Snowstorm','Snowing','Snow','Rain','Sun','Overcast','Clouds','Fog','Poor Visibility','Construction']
    records={}
    def walk(obj):
        if isinstance(obj,list):
            for v in obj:walk(v)
        elif isinstance(obj,dict):
            direct=[str(v) for v in obj.values() if isinstance(v,str)]
            for k in obj:
                if k in seq:records.setdefault(k,[]).append(obj[k])
            for v in direct:
                if v in seq:records.setdefault(v,[]).append(obj)
            for v in obj.values():
                if isinstance(v,(list,dict)):walk(v)
    for v in payload:walk(v.get('json'))
    def catalogue(sid):
        if sid in known:return known[sid]['route'],known[sid]['tags'],'frozen P2.2 official catalog snapshot',''
        # Require a unique exact sequence identity in the card; never infer tags from timestamp.
        date=sid[7:17];clock=sid[18:23].replace('-',':');iso=sid[7:];
        matches=[json.dumps(x,ensure_ascii=False) for x in records.get(sid,[]) if isinstance(x,(dict,list))]
        matches += [x for x in dom if (sid in x or (date in x and clock in x) or iso in x) and len(set(re.findall(r'boreas-\d{4}-\d{2}-\d{2}-\d{2}-\d{2}',x)))<=1 and len(set(re.findall(r'20[12][0-9]-[01][0-9]-[0-3][0-9]',x)))<=1]
        matches=sorted(set(matches),key=len)
        for x in matches:
            rs=[r for r in routes if re.search(r'\b'+re.escape(r)+r'\b',x,re.I)];ws=[w for w in weather if re.search(r'\b'+re.escape(w)+r'\b',x,re.I)]
            if 'Tunnel East' in rs or 'Tunnel West' in rs:rs=[r for r in rs if r!='Tunnel']
            if len(rs)==1 and ws:return ('Glen Shields' if rs[0]=='Suburbs' else rs[0]),', '.join(ws),'official catalog DOM (review raw row)',x
        return '', '', 'UNRESOLVED official catalog fields',''
    def meta(sid):
        n=0;size=0;first=None;last=None
        for p in s3.get_paginator('list_objects_v2').paginate(Bucket='boreas',Prefix=sid+'/camera/'):
            for o in p.get('Contents',[]):
                name=Path(o['Key']).name
                if re.fullmatch(r'\d+\.png',name):
                    t=int(name[:-4]);first=t if first is None else min(t,first);last=t if last is None else max(t,last);n+=1;size+=o['Size']
        loc=datetime.datetime.fromtimestamp(first/1e6,datetime.timezone.utc).astimezone(ZoneInfo('America/Toronto')) if first is not None else None
        route,tags,src,raw=catalogue(sid)
        # Availability must be checked, not inferred from train/test naming.
        flags={}
        for name in ['camera_poses.csv','gps_post_process.csv']:
            try:info=s3.head_object(Bucket='boreas',Key=f'{sid}/applanix/{name}');flags[name]=info['ContentLength']>0
            except Exception:flags[name]=False
        return dict(sequence=sid,date=loc.date().isoformat() if loc else '',start_time_local=loc.isoformat() if loc else '',duration_s=(last-first)/1e6 if loc else None,route=route,weather_lighting=tags,already_used=sid in used,metadata_source=src,catalog_raw=raw,camera_frames=n,camera_bytes=size,has_camera_pose_file=flags['camera_poses.csv'],has_postprocess_file=flags['gps_post_process.csv'])
    with ThreadPoolExecutor(max_workers=10) as ex: rows=list(ex.map(meta,seq))
    inv=pd.DataFrame(rows);inv.to_csv(OUT/'inventory.csv',index=False)
    # All explicit conditions retained; do not label snowstorm from snow alone.
    c=[]
    def add(r,reason,ref):
        c.append(dict(query=r.sequence,reference=ref,route=r.route,condition=r.weather_lighting,reason=reason,already_used=r.already_used,public_pose_files_present=bool(r.has_camera_pose_file and r.has_postprocess_file),camera_bytes=r.camera_bytes))
    for r in inv.itertuples(index=False):
        t=r.weather_lighting.lower();hard=any(x in t for x in ['night','dusk','heavy snow','snowstorm']) or ('snow' in t and ('poor visibility' in t or 'fog' in t));long=r.route=='Glen Shields' and r.sequence[7:11] not in ('2020','2021')
        if hard or long:add(r,'explicit hard condition' if hard else 'long-term Glen Shields',ANCHOR if r.route=='Glen Shields' else '')
    for route,g in inv[inv.route.ne('') & inv.route.ne('Glen Shields')].groupby('route'):
        if len(g)<2:continue
        clear=g[g.weather_lighting.str.contains(r'\bSun\b',case=False,regex=True)&~g.weather_lighting.str.contains('night|dusk|snow|rain|fog',case=False,regex=True)]
        if clear.empty:
            NOTES.append(f'Route {route}: {len(g)} traversals, no verified clear-day reference; not eligible until catalog is resolved.');continue
        ref=clear.sort_values('sequence').iloc[0].sequence
        def severity(t):
            t=t.lower();return 6 if 'night' in t and ('rain' in t or 'snow' in t) else 5 if 'snowstorm' in t or 'heavy snow' in t else 4 if 'night' in t else 3 if 'dusk' in t or 'snow' in t else 2 if 'rain' in t else 1 if 'overcast' in t or 'cloud' in t else 0
        q=g[g.sequence.ne(ref)].assign(severity=lambda v:v.weather_lighting.map(severity)).sort_values(['severity','sequence'],ascending=[False,True]).iloc[0];add(q,'hardest metadata condition on non-Glen route',ref)
        for row in c:
            if row['route']==route and not row['reference'] and row['query']!=ref:row['reference']=ref
    cand=pd.DataFrame(c).drop_duplicates(['query','reference']) if c else pd.DataFrame(columns=['query','reference','route','condition','reason','already_used','public_pose_files_present','camera_bytes']);cand.to_csv(OUT/'candidate_list.csv',index=False)
    unresolved=int((inv.route.eq('')|inv.weather_lighting.eq('')).sum());needed=set(cand['query'])|set(cand.reference)-{''};size=int(inv[inv.sequence.isin(needed)&~inv.already_used].camera_bytes.sum());
    NOTES.append(f'Inventory includes all {len(seq)} public date-named S3 prefixes; {unresolved} catalog fields unresolved; full camera size upper estimate for candidate union (excluding previously used sequences) {size/1e9:.2f} GB. No images fetched. Catalog labels and pose availability require review; no invented conditions. Non-date object-detection prefix excluded as not a traversal.')
    if unresolved:STATUS['inventory_catalog_completeness']={'status':'BLOCKED','detail':f'{unresolved} sequences need exact official route/tags'}
    return {'sequences':len(inv),'candidates':len(cand),'unresolved_route_or_tags':unresolved,'camera_upper_bound_GB':size/1e9}

if __name__=='__main__':
    stage('task2',task2);stage('inventory',inventory)
    (OUT/'report.md').write_text('# P3.3 priority tasks\n\n'+'\n\n'.join(NOTES)+'\n\n## Execution status\n\n```json\n'+json.dumps(STATUS,indent=2)+'\n```\n')
    (OUT/'status.json').write_text(json.dumps(STATUS,indent=2))
    with zipfile.ZipFile(OUT/'P3_3_priority_return.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in OUT.iterdir():
            if f.is_file() and f.suffix!='.zip':z.write(f,f.name)
        z.write(__file__,'scripts/p33_priority.py')
    print('RETURN:',OUT/'P3_3_priority_return.zip',flush=True)
