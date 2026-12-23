from analysis36 import *
import pickle
core=pickle.load(open('core.pkl','rb'))
def bootstrap():
    rows=[];pools={}
    def add(label,gr,d,u,p,v,n):
        lo,hi=np.quantile(v,[.025,.975])
        rows.append([label,gr,d,u,p,lo,hi,n,len(v),np.mean(v< -1e-14)])
    B={k:v for k,_,v,_ in core}
    for (gr,d,u,pol),v in B.items():
        if not v or pol=='M1':continue
        for name,other in ([('C2',v[1]),('C3',B[gr,d,u,'M1'][0])] if gr=='GS-RP' else [('C1' if gr=='GS-B1' else 'C4',v[1])]):
            a=v[0];delta=(a[0]-other[0],a[1]-other[1],a[2])
            add(name,gr,d,u,*delta)
            if gr!='IND':pools.setdefault((name,gr,d),[]).append(delta)
    for key,group in pools.items():
        a,v,n=zip(*group);add(*key,'pooled',np.mean(a),np.mean(v,axis=0),sum(n))
    for d,g in rp.groupby('descriptor'):
        t=g.groupby('policy').wall_s.sum()
        rows.append(['C5','GS-RP',d,'fraction_saved',1-t['M1-C2-R-age']/t.M1,None,None,None,0,None])
    df=pd.DataFrame(rows,columns='comparison rset descriptor unit estimate lo95 hi95 n_segments n_draws share_of_draws_below_zero'.split())
    save(df,'bootstrap')
    print(df.query("unit in ['pooled','fraction_saved'] or comparison=='C4'").round(4).to_string(index=False))
def tables():
    res=core+pickle.load(open('det.pkl','rb'))
    cols='rset descriptor query_or_drive policy score recall99 precision auroc det_rejection80 det_attainable tau accepted correct_accepted eligible'.split()
    df=pd.DataFrame([row for k,rows,b,v in res for row in rows],columns=cols)
    save(df,'scores')
    summ=df.groupby(['rset','descriptor','policy','score']).agg(n=('recall99','size'),recall99=('recall99','mean'),precision=('precision','mean'),precision_n=('precision','count'),auroc=('auroc','mean'),auroc_n=('auroc','count'),det_rejection80=('det_rejection80','mean'),det_attainable=('det_rejection80','count')).reset_index()
    summ.loc[summ.rset!='DET','det_attainable']=np.nan
    save(summ,'scores_summary')
    print(summ.pivot(index=['rset','descriptor','policy'],columns='score',values='recall99').round(4).to_string())
    print(summ.query("rset=='DET'").pivot(index='descriptor',columns='score',values='det_rejection80').round(4))
