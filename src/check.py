"""automated scene checks: camera clearance, line of sight, body/block and body/body overlap"""
import sys; from render import *
solid=np.array(reg.op)[w.W]>0 if False else None
from world import *
OPQ=(np.array(reg.op)[W]>0)|(np.array(reg.occ)[W]>0); PATH=SOLID_EXTRA>0
def blk(x,y,z):
    a,b,c=int(math.floor(x))+OX,int(math.floor(y))+OY,int(math.floor(z))+OZ
    if not(0<=a<NX and 0<=b<NY and 0<=c<NZ): return False
    if PATH[a,b,c]: return (y-math.floor(y))<15/16
    return bool(OPQ[a,b,c])
# boxes for non cube things: fences, lanterns posts, chests, statue, campfire ...
BOX=[]
for (x,y,z) in FENCE: BOX.append((x+.375,y,z+.375,x+.625,y+1,z+.625,'fence'))
for (x,y,z) in FENCE:
    for d in 'nswe':
        if (x+DIR[d][0],y,z+DIR[d][2]) in FENCE:
            X0,X1=sorted((x+.5,x+.5+DIR[d][0]*.5)); Z0,Z1=sorted((z+.5,z+.5+DIR[d][2]*.5)); BOX.append((X0-.06,y+.37,Z0-.06,X1+.06,y+.95,Z1+.06,'rail'))
for (x,y,z,_) in EMIT_A: BOX.append((x+.31,y,z+.31,x+.69,y+.65,z+.69,'lantern'))
for x in WX: BOX.append((x+.06,0,-9+.06,x+.94,.88,-8.06,'chest'))
BOX.append((.06,0,2.06,.94,.88,2.94,'cchest'))
def dyn(t):
    b=[]
    if t>T_CP: b.append((-4+.02,0,12.02,-3.02,.9 if t>T_POP else (2 if t>T_P1 else 1),12.98,'cblock'))
    if t>T_CF: b.append((14.05,0,.05,14.95,.45,.95,'campfire'))
    if TB[0]<t<T_IG: b.append((6,0,8,7,2,9,'iron')); 
    if TB[2]<t<T_IG: b.append((6,1,7,7,2,10,'iron'))
    if t>T_COMP: b.append((-6,0,9,-5,.15,10,'comp'))
    return b
def actors(t):
    """name -> x,z,y0,h,r"""
    o={}
    x,z=steve.xz(t); o['steve']=(x,z,0,1.8,.30)
    x,z=gold.xz(t); o['gold']=(x,z,0,1.0,.33)
    if t>T_IG: x,z=ig.xz(t); o['ig']=(x,z,0,2.7,.70)
    if t>T_POP+.6: x,z=gb.xz(t); o['gb']=(x,z,0,1.0,.33)
    if 88.6<t<T_H1: x,z=z1.xz(t); o['z1']=(x,z,0,1.9,.30)
    if 88.6<t<T_H2: x,z=z2.xz(t); o['z2']=(x,z,0,1.9,.30)
    if 88.6<t<T_H3: x,z=z3.xz(t); o['z3']=(x,z,0,1.9,.30)
    for i,c in enumerate(CHK): x,z=c.xz(t); o[f'ch{i}']=(x,z,0,.7,.2)
    return o
def rep(name,ts):
    if not ts: print(' ',name,'ok'); return
    a=[ts[0]]; p=ts[0]; seg=[]
    for t in ts[1:]+[1e9]:
        if t-p>.12: seg.append((a[0],p)); a=[t]
        p=t
    print(' ',name,' '.join('%.2f-%.2f'%s for s in seg))
if __name__=='__main__':
    T=np.arange(0,116.6,1/30.); 
    print('CAMERA clearance'); near={}; ins=[]
    for t in T:
        c=camera(t); p=c.pos
        if blk(*p): ins.append(t)
        # near plane neighbourhood
        for dx in(-.35,0,.35):
            for dy in(-.35,0,.35):
                for dz in(-.35,0,.35):
                    if blk(p[0]+dx,p[1]+dy,p[2]+dz): near.setdefault('block',set()).add(t)
        for b in BOX+dyn(t):
            d=math.sqrt(max(b[0]-p[0],0,p[0]-b[3])**2+max(b[1]-p[1],0,p[1]-b[4])**2+max(b[2]-p[2],0,p[2]-b[5])**2)
            if d<.9:
                v=np.array([(b[0]+b[3])/2,(b[1]+b[4])/2,(b[2]+b[5])/2])-p
                if v@c.f>-.2: near.setdefault(b[6],set()).add(t)
        for k,(x,z,y0,h,r) in actors(t).items():
            d=math.hypot(p[0]-x,p[2]-z)-r
            if d<1.0 and p[1]<y0+h+.6: near.setdefault('actor '+k,set()).add(t)
    rep('inside block',ins)
    for k,v in near.items(): rep('near '+k,sorted(v))
    print('BODY vs WORLD'); bad={}
    for t in T:
        ac=actors(t)
        if t<9.95 : ac.pop('steve')
        for k,(x,z,y0,h,r) in ac.items():
            if k=='steve' and 9.95<t<10.6: continue
            yb=gy(x,z)
            for y in np.arange(yb+.08,yb+h,.24):
                for a in range(8):
                    q=(x+r*math.cos(a*math.pi/4),y,z+r*math.sin(a*math.pi/4))
                    if blk(*q): bad.setdefault((k,'block'),set()).add(t)
            for b in BOX+dyn(t):
                if k=='gb' and b[6]=='cblock' : continue
                d=math.hypot(max(b[0]-x,0,x-b[3]),max(b[2]-z,0,z-b[5]))
                if d<r and b[1]<yb+h and b[4]>yb+.12: bad.setdefault((k,b[6]),set()).add(t)
    for k,v in bad.items(): rep(str(k),sorted(v))
    print('BODY vs BODY'); bb={}
    for t in T:
        ac=actors(t); ks=list(ac)
        if t<9.95: ks.remove('steve')
        for i in range(len(ks)):
            for j in range(i+1,len(ks)):
                a,b=ac[ks[i]],ac[ks[j]]
                if math.hypot(a[0]-b[0],a[1]-b[1])<a[4]+b[4]: bb.setdefault((ks[i],ks[j]),set()).add(t)
    for k,v in bb.items(): rep(str(k),sorted(v))
