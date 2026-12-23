import sys; from check import *
NM={v:k for k,v in reg.name.items()}
def bname(x,y,z): return NM[int(W[int(math.floor(x))+OX,int(math.floor(y))+OY,int(math.floor(z))+OZ])]
def A(k,y): 
    f=dict(steve=steve,gold=gold,ig=ig,gb=gb,z1=z1,z2=z2,z3=z3)[k]; return lambda t:(f.xz(t)[0],y,f.xz(t)[1])
SUB=[(1.0,11.4,'gold',A('gold',.62)),(12.2,24.4,'gold',A('gold',.6)),(12.3,24.4,'steve',A('steve',1.5)),(24.8,28.3,'steve',A('steve',1.4)),(28.3,33.6,'steve',A('steve',1.3)),(33.6,37.4,'steve',A('steve',1.4)),(27.5,28.6,'hive',(13.9,2.5,.5)),(33.8,37.2,'campfire',(14.5,.4,.5)),(35.8,37.2,'hive',(13.9,2.5,.5)),
 (38.0,41.9,'gold',A('gold',.6)),(37.8,41.5,'steve',A('steve',1.4)),(43.4,45.4,'gold',A('gold',.6)),(43.3,45.4,'steve',A('steve',1.4)),(43.4,45.4,'cchest',(.5,.9,2.5)),(45.6,53.6,'gold',A('gold',.6)),(53.9,55.3,'steve',A('steve',1.4)),(55.8,58.6,'gold',A('gold',.6)),(59.6,61.0,'steve',A('steve',1.4)),(61.05,63.7,'pum',(-3.5,1.2,12.5)),(63.9,65.5,'gb',A('gb',.6)),(65.5,74.6,'statue',(-4.5,.6,9.5)),(70.3,72.6,'comp',(-5.5,.2,9.5)),(72.8,75.2,'door',(-10.4,1.,9.5)),
 (76.3,81.0,'gold',A('gold',.6)),(76.5,79.0,'steve',A('steve',1.4)),(82.2,84.6,'ironb',(6.5,1.4,8.5)),(82.0,85.0,'steve',A('steve',1.4)),(84.7,88.0,'ig',A('ig',2.)),(85.0,87.8,'gold',A('gold',.6)),(89.4,98.7,'steve',A('steve',1.3)),(90.2,T_H1,'z1',A('z1',1.4)),(91.5,T_H2,'z2',A('z2',1.4)),(98.8,T_H3,'z3',A('z3',1.4)),(93.3,101.0,'ig',A('ig',2.)),(101.6,104.4,'gold',A('gold',.6)),(105.9,114.6,'gold',A('gold',.6)),(105.9,111.5,'ig',A('ig',2.)),(108.0,110.5,'steve',A('steve',1.4)),(T_LANDZ,T_LANDZ+.6,'zland',(.15,.3,-5.35))]
T=np.arange(0,116.6,1/20.)
print('NAMES of touching blocks')
for (k,tr,a,b) in (('steve',steve,53.4,53.9),('steve',steve,88.3,89.3),('z2',z2,88.6,90.2),('z3',z3,89.4,90.5)):
    s=set()
    for t in np.arange(a,b,.05):
        x,z=tr.xz(t)
        for y in np.arange(.1,1.9,.2):
            for q in range(8):
                p=(x+.3*math.cos(q*math.pi/4),y,z+.3*math.sin(q*math.pi/4))
                if blk(*p): s.add((bname(*p),int(math.floor(p[0])),int(math.floor(p[1])),int(math.floor(p[2]))))
    print(k,sorted(s)[:14])
def ray(p,q,me,t):
    d=q-p; n=int(np.linalg.norm(d)/.08); hit=None
    for i in range(3,n-3):
        c=p+d*i/n
        if blk(*c): return 'B:'+bname(*c)
    for b in BOX+dyn(t):
        # slab test
        lo=0.;hi=1.
        ok=True
        for a in range(3):
            if abs(d[a])<1e-9:
                if not(b[a]<=p[a]<=b[a+3]): ok=False;break
                continue
            u0,u1=(b[a]-p[a])/d[a],(b[a+3]-p[a])/d[a]
            if u0>u1:u0,u1=u1,u0
            lo=max(lo,u0);hi=min(hi,u1)
        if ok and lo<hi and lo<.97: 
            if me=='cchest' and b[6]=='cchest' or me in('ironb',) and b[6]=='iron' or me=='campfire' and b[6]=='campfire' or me=='pum' and b[6]=='cblock' or me=='comp' and b[6]=='comp': continue
            return b[6]
    for k,(x,z,y0,h,r) in actors(t).items():
        if k==me or (me=='statue' and k=='gb') or k=='steve' and t<9.95: continue
        for i in range(3,n-3):
            c=p+d*i/n
            if y0<c[1]<y0+h and math.hypot(c[0]-x,c[2]-z)<r*(.8): return 'A:'+k
    return None
print('VISIBILITY')
for (a,b,nm,pf) in SUB:
    occ={};off=[]
    for t in np.arange(a,b,.05):
        c=camera(t); q=np.array(pf(t) if callable(pf) else pf,float); r=c.proj(q,1,1)
        if r is None or not(.06<r[0]<.94 and .05<r[1]<.93): off.append(t)
        h=ray(c.pos,q,nm,t)
        if h: occ.setdefault(h,[]).append(t)
    if occ or off:
        print('%6.1f-%6.1f %-8s'%(a,b,nm),end=' ')
        if off: rep('OFF',off)
        for k,v in occ.items(): rep('OCC '+k,v)
        print()
