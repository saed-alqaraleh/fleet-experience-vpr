from tables import *
rng=np.random.default_rng(20261214)
draws={}
for key,rec in data():
 gr,d,u,pol=key
 if pol=='M1-C3-R-age':continue
 q=rec[0]
 src=next(a for a in core if a[0]==key)
 b=blocks(q);n=b.max()+1
 if (gr,u) not in draws:draws[gr,u]=rng.multinomial(n,np.ones(n)/n,2000).astype(np.int32)
 for j,(s,g,t,r) in src[3].items():
    z=curve(s,g,np.ones(len(g),bool),gr=='GS-RP')
    src[2][j]=(r,boot(s,g,z,b,draws[gr,u]),n)
bootstrap();tables()
