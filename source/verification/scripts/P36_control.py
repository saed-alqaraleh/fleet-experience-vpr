"""Reconstruction of the April-only analysis. Run with Python 3.10+, pandas, numpy and a C compiler on Linux.
python P36_control.py --archive /path/to/P3_2b_A_D_results.zip --pairs /path/to/storage/results/boreas/pairs --out P36
Only read existing predictions and archived helpers. No network calls.
"""
from pathlib import Path
import argparse,sys,json,hashlib,tempfile,zipfile
import pandas as pd
import numpy as np
def check(ok,msg):
    if not ok: raise ValueError(msg)
def distance(x,y):
    a,b=np.radians(x).T
    u,v=np.radians(y).T
    return 12742000*np.arcsin(np.sqrt(np.sin((u-a)/2)**2+np.cos(a)*np.cos(u)*np.sin((v-b)/2)**2))
def recall(frontier,s,e):
    o=np.ones(len(s),bool)
    curve,_=frontier(s,e<=25,o,o,.5)
    return max(r for r,p in zip(curve['recall'],curve['precision']) if p>=.99)
def load_frontier(directory):
    # Same recurrence and tie handling as the archived binary-chain code.
    import ctypes as c,subprocess
    code="""
    void dp(int n,double*s,double t,unsigned char*b,unsigned char*m){
    double a=t,c=s[0];for(int i=1;i<n;i++){double x=a,y=c;b[2*i]=x>y+.5;b[2*i+1]=y<=x+.5;a=t+(b[2*i]?y+.5:x);c=s[i]+(b[2*i+1]?y:x+.5);}
    m[n-1]=c<a;for(int i=n-1;i>0;i--)m[i-1]=b[2*i+m[i]];}
    """
    with tempfile.TemporaryDirectory() as tmp:
        so=str(Path(tmp)/'dp.so')
        subprocess.run(['cc','-O3','-shared','-fPIC','-x','c','-','-o',so],input=code,text=True,check=True)
        dp=c.CDLL(so).dp
        dp.argtypes=[c.c_int,c.c_void_p,c.c_double,c.c_void_p,c.c_void_p]
        dp.restype=None
    def segment_fast(s,t,lam):
        check(lam==.5 and len(s)>0,'chain settings')
        s=np.ascontiguousarray(s,float);n=len(s);b=np.empty(2*n,'u1');m=np.empty(n,bool)
        dp(n,s.ctypes.data,t,b.ctypes.data,m.ctypes.data)
        return m
    src=(directory/'scripts/segment_frontier.py').read_text().split('def selftest')[0]
    ns={'segment_fast':segment_fast}
    exec(src.replace('from maintenance_helpers import segment_fast',''),ns)
    return ns['frontier']
def run(root,pairs,out):
    directory=root/'scripts/boreas/maintenance'
    frontier=load_frontier(directory)
    data=pd.read_csv(root/'D3_replay_per_drive.csv',float_precision='round_trip')
    data=data[(data.rule=='L4')&data.drive_index.between(4,12)]
    april='boreas-2021-04-08-12-44'
    posroot=root/'supporting/B1_recovery_evidence'
    def pos(name):
        return pd.read_csv(posroot/(name+'_positions.csv'))[['latitude','longitude']].to_numpy()
    results=[]
    for desc,expected in [('hog',('0.6545','0.8535','0.931',3)),('resnet101',('0.3951','0.7554','0.870',7))]:
        dd=data[data.descriptor==desc]
        rows=[]
        for i in range(4,13):
            g=dd[dd.drive_index==i]
            def row(policy):
                r=g[g.policy==policy]
                check(len(r)==1,(desc,i,policy))
                return r.iloc[0]
            one,allrow=row('M1-C2-R-age'),row('M1')
            q=one['query']
            check(one.anchor==allrow.anchor==april and q==allrow['query'],(desc,i,'anchor'))
            witness,=json.loads(one.witnesses)
            check(witness==max(set(json.loads(allrow.kb_before))-{april}) and witness<q,(q,witness))
            def pair(ref):
                with np.load(pairs/desc/q/(ref+'.npz'),allow_pickle=False) as z:
                    f=z['frame'];cost=z['cost'].astype(float)
                coords=pos(ref)
                check(f.shape==cost.shape and (f>=0).all() and (f<len(coords)).all() and np.isfinite(cost).all(),ref)
                return coords[f],cost
            a,c=pair(april); w,_=pair(witness)
            e=distance(pos(q),a);acc=float((e<=25).mean())
            check(abs(acc-one.acc25)<1e-10 and abs(acc-allrow.acc25)<1e-10,(desc,i,'accuracy'))
            check(((c>=0)&(c<=1)).all(),(desc,i,'unexpected cost range'))
            r=recall(frontier,c,e)
            v=recall(frontier,c+np.minimum(distance(a,w)/50,2),e)
            check(abs(v-one.trust)<1e-10,(desc,i,'one witness',v,one.trust))
            rows.append([desc,i,q,r,v,allrow.trust,acc])
        x=np.asarray([a[3:] for a in rows])
        dif=x[:,1]-x[:,0]
        got=(f'{x[:,0].mean():.4f}',f'{x[:,1].mean():.4f}',f'{x[:,3].mean():.3f}',int((dif>1e-10).sum()))
        check(got==expected and (dif>=-1e-10).all(),(desc,expected,got,dif))
        print('PASS',desc,got)
        results.extend(rows)
    df=pd.DataFrame(results,columns='descriptor drive_index query recall_anchor_only recall_anchor_plus_1_recent recall_retain_all acc25'.split())
    out.mkdir(parents=True,exist_ok=True)
    df.to_csv(out/'P36_control_per_drive.csv',index=False,float_format='%.17g')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--pairs',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('P36'))
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(args.archive) as z:
            for name in z.namelist():
                check(Path(tmp).resolve() in (Path(tmp)/name).resolve().parents,'invalid path')
            z.extractall(tmp)
        root,=[f.parent for f in Path(tmp).rglob('D3_replay_per_drive.csv')]
        for line in (root/'SHA256SUMS.txt').read_text().splitlines():
            if line.strip():
                h,name=line.split(maxsplit=1)
                check(hashlib.sha256((root/name.lstrip('*')).read_bytes()).hexdigest()==h,name)
        run(root,args.pairs,args.out)
