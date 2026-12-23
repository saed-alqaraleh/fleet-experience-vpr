from tables import *
def pooled(history):
    if len(history)==1:return history[0][2]
    # Same parametric solver on disconnected chains. Reset at each boundary.
    import types
    cuts=np.cumsum([len(z[0]) for z in history])[:-1]
    s=np.concatenate([z[0] for z in history]);g=np.concatenate([z[1] for z in history])
    def separate(s,t,l):return np.concatenate([mask(a,t,l) for a in np.split(s,cuts)])
    src=(root/'scripts/boreas/maintenance/scripts/segment_frontier.py').read_text().split('def selftest')[0].replace('from maintenance_helpers import segment_fast','')
    src=src.replace('np.count_nonzero(mask[1:]!=mask[:-1])','(np.count_nonzero(mask[1:]!=mask[:-1])-np.count_nonzero(mask[cuts]!=mask[cuts-1]))')
    ns=dict(segment_fast=separate,cuts=cuts);exec(src,ns)
    o=np.ones(len(g),bool);z,_=ns['frontier'](s,g,o,o,.5)
    j=max((i for i,p in enumerate(z['precision']) if p>=.99),key=lambda i:(z['recall'][i],z['accepted'][i]))
    if z['recall'][j]==0:return np.nan
    t=z['threshold'][j];a=separate(s,t,.5);assert 100*(a&g).sum()>=99*a.sum()
    return t
def transfer(job):
    name,gr,d,pol,rule,sc,train,test,H,z=job
    t=pooled(H);s,g,_,oracle=z
    a=mask(s,t,.5) if np.isfinite(t) else np.zeros(len(s),bool)
    tp=(a&g).sum();p=tp/a.sum() if a.any() else np.nan
    return [name,gr,d,pol,rule,'S'+str(sc),train,test,t,p,tp/len(g),oracle,*[int(p<v) if a.any() else None for v in [.99,.98,.95]],a.sum(),tp,len(g)]
if __name__=='__main__':
    jobs=[]
    C={k:v for k,_,_,v in core}
    for d in ['hog','resnet101']:
        for pol in ['M1-C2-R-age','M1-C3-R-age','M1']:
            for sc in ([0,1] if pol=='M1-C2-R-age' else [0]):
                hist=[C['GS-RP',d,str(i),pol][sc] for i in range(4,13)]
                for i in range(1,9):
                    for j,rule in [(0,'all earlier'),(i-1,'previous only')]:
                        jobs.append(('T3' if sc else 'T1','GS-RP',d,'April-only' if sc else pol,rule,sc,str(j+4)+'-'+str(i+3),str(i+4),hist[j:i],hist[i]))
    for d in ['megaloc','mixvpr']:
        for sc in [0,1]:
            for x,y in [('17:01','17:18'),('17:18','17:01')]:
                jobs.append(('T2','IND',d,'rank2' if not sc else 'anchor','offline reverse' if y=='17:01' else ('forward shared witness' if sc==0 else 'forward'),sc,x,y,[C['IND',d,x,'rank2'][sc]],C['IND',d,y,'rank2'][sc]))
    with Pool(4) as pool:rows=pool.map(transfer,jobs,chunksize=1)
    x=pd.DataFrame(rows,columns='task rset descriptor policy rule score calibration target tau precision recall oracle_recall below99 below98 below95 accepted correct_accepted eligible'.split())
    save(x,'transfer')
    y=x.groupby(['task','rset','descriptor','policy','rule','score']).agg(drives=('target','size'),defined_precision=('precision','count'),mean_precision=('precision','mean'),mean_recall=('recall','mean'),mean_oracle_recall=('oracle_recall','mean'),below99=('below99','sum'),below98=('below98','sum'),below95=('below95','sum'),accepted=('accepted','sum'),correct_accepted=('correct_accepted','sum')).reset_index()
    y['no_accept']=y.drives-y.defined_precision
    save(y,'transfer_summary');print(y.to_string(index=False))
