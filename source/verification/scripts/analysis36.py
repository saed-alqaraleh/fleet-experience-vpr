from P36_control import *
from geo import utm
from scipy.stats import rankdata
import itertools
from multiprocessing import Pool
out=Path('P36')
root=Path('dat')
E=root/'supporting/B1_recovery_evidence'
def read(f):return pd.read_csv(f,float_precision='round_trip')
def save(x,n):x.to_csv(out/('P36_'+n+'.csv'),index=False)
front=load_frontier(root/'scripts/boreas/maintenance')
mask=front.__globals__['segment_fast']
A='boreas-2021-04-08-12-44'
P={p.name.split('_')[0]:pd.read_csv(p)[['latitude','longitude']].values for p in E.glob('*positions.csv')}
D={p.name.split('_')[0]:read(p) for p in Path('.').glob('boreas*poses.csv')}
for k,z in D.items():P[k]=z[['latitude','longitude']].values
rp=read(root/'D3_replay_per_drive.csv').query("rule=='L4' and drive_index>=4 and descriptor in ['hog','resnet101'] and policy in ['M1','M1-C2-R-age','M1-C3-R-age']")
def data():
    pool=read(root/'scripts/boreas/selection/pool_source.csv')
    qs=dict(zip(['night','rain','snow','seasonal'],pool.sequence.iloc[1:5]))
    for r in read(root/'supporting/B1_witness_audit.csv').itertuples():
        q=qs[r.query];d=r.descriptor
        ids=[A,r.witness1,r.witness2];z=[np.load(E/d/r.query/(i+'_rank.npz')) for i in ids]
        a,w,v=[P[i][u['frame']] for i,u in zip(ids,z)]
        yield ('GS-B1',d,r.query,'rank2'),(q,z[0]['cost'],a,[w,v],distance(a,P[q]),None,None,r.trust_witness,r.trust_single)
    base=read(out/'P36_control_per_drive.csv')
    for r in rp.itertuples():
        d=r.descriptor;q=r.query
        def z(i):return np.load(Path('pairs')/d/q/(i+'.npz'))
        a=P[A][z(A)['frame']];w=[P[i][z(i)['frame']] for i in json.loads(r.witnesses)]
        b=base[(base.descriptor==d)&(base['query']==q)].iloc[0].recall_anchor_only
        yield ('GS-RP',d,str(r.drive_index),r.policy),(q,z(A)['cost'],a,w,distance(a,P[q]),None,None,r.trust,b)
    for r in read('snow.csv').itertuples():
        if r.descriptor=='hog':continue
        q=r.query;d=r.descriptor;prefix=q[-2:]+'_'+d+'_'
        z=np.load(prefix+'trust.npz');a=P['boreas-2024-12-05-14-12'][z['anchor_frame']]
        w=[P[i][np.load(prefix+i+'_rank.npz')['frame']] for i in ['boreas-2024-12-23-17-'+('01' if q.endswith('18') else '18'),'boreas-2024-12-23-16-44']]
        assert z['covered25'].all() and np.allclose(distance(a,P[q]),z['error_m'],atol=1e-7)
        yield ('IND',d,'17:'+q[-2:],'rank2'),(q,z['anchor_cost'],a,w,z['error_m'],None,z['witness_score'],r.trust_witness,r.trust_single)
def detdata():
    b=read(root/'supporting/B2_detours_all_rules.csv').query("rule=='segmentation' and descriptor in ['hog','resnet101']")
    for (d,q),g in b.groupby(['descriptor','case_id']):
        f='det_'+d+'_'+q.replace('/','_')+'_'
        v=np.load(f+'0.npz');u=np.load(f+'1.npz')
        assert np.array_equal(v['matched_frame'],u['matched_frame'])
        a=P[A][v['matched_frame']];w=[P[i][f] for i,f in zip(v['witness_sequences'],v['witness_frames'])]
        g=g.set_index('method')
        yield ('DET',d,q,'rank2'),(q,u['score'],a,w,u['error_m'],u['is_detour'],v['score'],g.loc['B_anchor_witness','R99'],g.loc['A1_maxflow','R99'])
def scores(c,a,w,orig):
    c=np.clip(c.astype(float),0,1)
    ds=np.stack([distance(a,i) for i in w])
    sp=ds[0]/2 if len(w)==1 else np.minimum(ds.min(0),distance(*w))
    clip=lambda x:np.minimum(x/25,2)
    s=c+clip(sp)
    if orig is not None:
        assert np.max(abs(s-orig))<1e-7,np.max(abs(s-orig))
        s=orig
    return [s,c,c+clip(ds.mean(0)),c+clip(ds.max(0)),c+clip(ds.min(0)),(ds>25).sum(0)+np.minimum(c,np.nextafter(1.,0.)-1e-15),clip(sp)]
def curve(s,g,on,full):
    if full:
        z,_=front(s,g,on,np.ones(len(s),bool),.5)
        ts=np.array([np.nan if v is None else v for v in z['threshold']])
        ac=np.asarray(z['accepted']);tp=np.rint(np.array(z['recall'])*on.sum()).astype(int)
        re=np.array(z['rejection'])
    else:
        ts=np.r_[np.nan,np.quantile(s,np.linspace(0,1,100))]
        m=np.array([mask(s,t,.5) for t in ts[1:]])
        ac=np.r_[0,m.sum(1)];tp=np.r_[0,(m&g).sum(1)];re=None
    j=np.flatnonzero(100*tp>=99*ac)
    k=(j[-1] if full else j[tp[j].argmax()])
    if tp[k]==0:k=0
    return ts,ac,tp,k,re
def blocks(q):
    p=D[q][['easting','northing']].values if q in D else utm(P[q])
    b=(np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]//500).astype(int)
    if q in D:
        counts=read('segments.csv').query('query==@q and descriptor=="megaloc"').sort_values('segment').covered_frames.values
        assert np.array_equal(np.bincount(b),counts)
    return b
def boot(s,g,z,b,draw):
    ts,ac,tp,k,_=z
    m=np.array([mask(s,t,.5) for t in ts[1:]])
    assert np.array_equal(m.sum(1),ac[1:]) and np.array_equal((m&g).sum(1),tp[1:])
    cuts=np.flatnonzero(np.diff(b))+1
    def counts(x):return np.add.reduceat(x,np.r_[0,cuts],axis=1).astype(np.int32)
    a=counts(m);t=counts(m&g)
    den=draw@np.bincount(b)
    vals=[]
    for v in np.array_split(draw,10):
        pos=t@v.T;neg=a@v.T
        vals.extend(np.where(100*pos>=99*neg,pos,0).max(0))
    return np.array(vals)/den
def analyze(job):
    key,rec=job
    group,d,u,pol=key;q,c,a,w,e,det,orig,s0,s1=rec
    on=np.ones(len(e),bool) if det is None else ~det
    g=(e<=25)&on;ss=scores(c,a,w,orig)
    rows=[];boots={};curves={}
    for j,s in enumerate(ss):
        z=curve(s,g,on,group in ('GS-RP','DET'));ts,ac,tp,k,re=z
        r=tp[k]/on.sum();prec=tp[k]/ac[k] if ac[k] else np.nan
        if j<2:
            assert abs(r-[s0,s1][j])<1e-10,(key,j,r,s0,s1)
            if det is None:
                curves[j]=(s,g,ts[k],r)
        nn=g.sum();auc=(rankdata(-s)[g].sum()-nn*(nn+1)/2)/(nn*(len(g)-nn)) if 0<nn<len(g) else np.nan
        hit=np.flatnonzero(tp>=.8*on.sum())
        dr=re[hit[0]] if det is not None and len(hit) else np.nan
        rows.append([*key,'S'+str(j),r,prec,auc,dr,int(bool(len(hit))) if det is not None else np.nan,ts[k],ac[k],tp[k],on.sum()])
    if group=='GS-RP' and pol=='M1-C2-R-age':
        row=rows[1].copy();row[3]='April-only';rows.append(row)
    return key,rows,boots,curves
if __name__=='__main__':
    import pickle
    for name,fn in [('core',data),('det',detdata)]:
        jobs=list(fn());print(name,len(jobs),flush=True)
        with Pool(4) as pool:
            res=[]
            for i,r in enumerate(pool.imap(analyze,jobs)):
                res.append(r)
                if i%10==0:print(i,r[0],flush=True)
        pickle.dump(res,open(name+'.pkl','wb'))
