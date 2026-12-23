from analysis36 import *
s=read(out/'P36_scores.csv')
b=read(out/'P36_bootstrap.csv')
x=read(out/'P36_transfer.csv')
assert [len(s),len(b),len(x)]==[1040,66,136]
assert (s.precision.dropna()>=.99).all()
assert s.query("rset=='DET'").groupby(['descriptor','query_or_drive']).det_attainable.nunique().max()==1
z=read(root/'B2_detours.csv')
for r in s.query("rset=='DET' and score in ['S0','S1']").itertuples():
    v=z[(z.descriptor==r.descriptor)&(z.case_id==r.query_or_drive)&(z.method==('B_anchor_witness' if r.score=='S0' else 'A1_maxflow'))].iloc[0]
    assert np.isclose(v.matched_r80_rejection,r.det_rejection80,equal_nan=True)
assert (b.query("comparison!='C5'").n_draws==2000).all()
assert np.allclose(x.correct_accepted/x.eligible,x.recall)
assert np.allclose(x.correct_accepted/x.accepted,x.precision,equal_nan=True)
for r in x.itertuples():
    if r.rset=='GS-RP':assert int(r.calibration.split('-')[-1])<int(r.target)
    pol='rank2' if r.rset=='IND' else r.policy
    f=s[(s.rset==r.rset)&(s.descriptor==r.descriptor)&(s.policy==pol)&(s.score==r.score)&(s.query_or_drive==r.target)]
    assert len(f)==1 and abs(f.recall99.iloc[0]-r.oracle_recall)<1e-10
print('Verified acceptance, case coverage, transfer denominators, chronology and target R99.')
