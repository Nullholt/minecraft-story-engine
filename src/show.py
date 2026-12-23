import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import json,math,random,numpy as np
import world as w
from mc import *
from mc import _f,_u,_i
from fx import *
import ents as en
WORDS=json.load(open(ROOT+'audio/words_t.json')); END=116.6
def tw(word,n=1,e=False):
    c=0
    for r in WORDS:
        if r['w'].lower()==word.lower():
            c+=1
            if c==n: return r['e' if e else 's']
    raise KeyError((word,n))
SFX=[]
def S(t,name,g=1.,pitch=1.,pan=0.,pos=None): SFX.append((float(t),name,float(g),float(pitch),float(pan),pos))
P=Particles(); LAB=[]
# ---- key times from the voice
T_FRZ=tw('freezes'); T_SOL=tw('solid'); T_N=T_FRZ-9.0
HIT=[tw('One'),tw('Two',2),tw('Three'),tw('hit')]; assert HIT==sorted(HIT) and HIT[1]-HIT[0]<1.5
T_WAKE=HIT[3]+.10
T_POP=tw('pops'); T_DOOR=tw('reach')+.35
TB=[tw('four',2),tw('iron'),tw('blocks'),tw('blocks')+.28]; T_PUM=tw('pumpkin',2)+.05; T_IG=tw('big')-.05
T_H1=tw('throws')+.12; T_H2=tw('launches')+.12; T_H3=tw('gate')-.12; T_LAND=T_LANDZ=tw('stopped')+.30
T_FLW=tw('sticks')+.1; T_HEAD=tw('head')-.02
GA_FS=(1.6,-2.0); CH=(0,0,2); CHC=(.5,2.5); WX=[-4,-2,0,2,4]; ZS=-7.22
# ---------------------------------------------------------------- tracks
px=lambda z: float(w.PX(z))
steve=Track([(0,-18,-4.5),(9.9,-17.2,-4.5),(10.35,-14.6,-4.5),(12.55,.42,-1.3),(14.35,.42,-1.3),(14.8,.7,-.35),(15.25,1.9,-.35),(15.65,2.45,-1.0),(20.05,2.45,-1.0),(20.5,2.85,-.6),(24.15,2.85,-.6),(26.75,12.55,.5),(29.25,12.55,.5),
  (29.9,10.0,2.6),(30.55,9.6,6.2),(31.2,12.6,8.2),(31.85,16.4,6.6),(32.45,17.0,3.2),(32.95,14.0,2.4),(33.42,12.45,.45),(37.35,12.45,.45),(38.1,10.55,-.3),(41.45,10.55,-.3),(41.75,10.0,.95),(43.25,.5,4.15),(46.9,.5,4.15),(48.6,6.5,4.5),(50.6,9.2,-1.0),(52.2,8.2,-5.0),(53.45,7.4,-5.45),(53.75,5.5,-5.25),
  (54.0,4.5,-6.75),(55.35,-3.5,-6.75),(55.6,-3.7,-6.6),(56.3,-5.4,-5.0),(58.1,-5.4,-5.0),(59.4,-3.2,2.0),(60.85,-2.2,11.0),(63.72,-2.2,11.0),(64.25,-1.7,9.3),(65.0,-2.0,8.4),(66.6,-3.55,7.75),(74.7,-3.55,7.75),(75.4,-1.5,7.75),(76.1,1.75,8.25),(76.75,3.75,6.8),(80.9,3.75,6.8),(81.45,4.85,5.95),(85.35,4.85,5.95),
  (86.4,2.6,13.2),(87.6,px(21),21),(88.29,px(25),25),(88.3,px(37),37),(88.75,px(35.5),35.5),(91.85,2.4,15.8),(92.6,2.0,11.9),(93.75,1.9,11.7),(94.7,1.0,9.9),(95.3,1.25,9.2),(97.0,1.25,9.1),(97.6,-.2,8.4),(102.6,-.2,8.4),(103.6,1.4,7.6),(104.9,4.7,4.0),(106.0,4.1,.75),(110.7,4.1,.75),(112.3,4.75,-1.7),(113.5,4.3,-3.4),(114.5,3.5,-4.15),(118,2.7,-4.6)],
  faces=[(0,9.8,R(90)),(12.45,14.4,GA_FS),(15.2,24.1,GA_FS),(26.6,29.15,(14.5,.5)),(33.3,37.35,(14.5,.5)),(38.0,41.5,(9.4,-.4)),(43.15,45.9,CHC),(48.2,53.6,lambda t:(gold.xz(t)[0],-8.5)),(54.05,55.55,R(180)),(56.2,58.1,lambda t:gold.xz(t)),(60.8,65.2,(-3.5,12.2)),(66.5,74.7,(-4.5,9.5)),(76.6,81.0,lambda t:gold.xz(t)),(81.4,85.4,(6.5,8.5)),(92.7,93.6,R(200)),(94.4,95.0,(9,20)),(95.2,97.0,R(178)),(97.4,99.0,(2.2,11.0)),(99.0,102.7,(2.6,16)),(105.8,111.2,(1.4,.2)),(115.4,118,R(262))],jump=(88.3,))
gold=Track([(0,1.85,2.5),(2.45,1.85,2.5),(5.9,1.75,-.55),(8.4,1.66,-1.45),(T_FRZ-.05,1.6,-2.0),(24.7,1.6,-2.0),(31.6,9.35,-.4),(41.9,9.35,-.4),(44.6,1.85,2.5),(45.55,1.85,2.5),(46.85,2.25,-1.9),(48.45,4.5,ZS),(50.1,4.5,ZS),(50.5,2.5,ZS),(51.0,2.5,ZS),(51.35,.5,ZS),(52.0,.5,ZS),(52.8,-3.5,ZS),(53.75,-3.5,ZS),(54.5,-5.6,-4.6),(55.3,-7,-.5),(55.38,-7,0),(55.4,.35,-3.6),(55.45,.33,-3.75),(57.0,-1.5,ZS),(58.9,-1.5,ZS),(61.8,1.85,2.5),(62.6,1.85,2.5),(65.8,2.5,ZS),(66.6,2.5,ZS),(69.6,1.85,2.5),(70.4,1.85,2.5),(73.4,.5,ZS),(73.9,.5,ZS),(76.4,2.15,6.7),(77.95,2.15,6.7),(78.2,1.75,6.7),(78.35,1.75,6.7),(78.95,-1.6,5.6),(79.5,-1.9,1.2),(80.0,.2,-.4),(80.35,2.2,.2),(80.7,.9,.7),(81.0,-.62,1.5),(82.1,-.62,1.5),(82.5,-.72,3.4),(83.0,.6,6.0),(84.8,4.75,10.1),
  (88.0,4.75,10.1),(91.0,1.85,2.5),(91.9,1.85,2.5),(95.2,2.5,ZS),(95.9,2.5,ZS),(98.7,1.85,2.5),(99.35,1.85,2.5),(101.75,-1.5,ZS),(103.0,-1.5,ZS),(103.6,-1.2,-6.5),(105.5,-1.2,-6.5),(107.5,1.42,-.62),(109.55,1.42,-.62),(111.75,1.55,-2.0),(114.1,1.05,-4.7),(116.2,.7,-6.6),(118,.5,ZS)],
  faces=[(0,1.30,R(-90)),(1.30,1.40,R(-122)),(1.40,1.50,R(-165)),(1.50,1.60,R(-208)),(1.60,2.44,R(-238)),(T_FRZ-.4,20.3,R(180)),(20.45,24.6,lambda t:steve.xz(t)),(31.4,37.4,(14.5,.5)),(37.5,41.9,(10.6,-.3)),(44.5,45.45,CHC),(48.4,50.05,R(180)),(50.48,50.95,R(180)),(51.3,51.95,R(180)),(52.75,53.65,R(180)),(56.95,57.85,R(180)),(57.95,58.8,R(-10)),(61.7,62.5,R(-90)),(65.7,66.5,R(180)),(69.5,70.3,R(-90)),(76.4,78.25,R(90)),(81.05,82.1,R(75)),(84.7,87.9,(6.5,8.5)),(90.9,91.8,R(-90)),(95.1,95.8,R(180)),(98.6,99.3,R(-90)),(101.65,102.9,R(180)),(103.5,105.4,R(8)),(107.4,109.4,(1.6,1.1)),(117,118,R(180))],stride=.98,vref=1.9,jump=(55.4,),smh=.06)
ig=Track([(0,6.5,8.5),(92.45,6.5,8.5),(93.55,4.35,11.15),(94.7,4.35,11.15),(96.6,3.95,10.3),(97.9,3.95,10.3),(99.75,2.6,14.35),(101.5,2.6,14.35),(102.0,2.6,13.6),(102.05,2.3,5.4),(105.1,1.62,1.12),(110.3,1.62,1.12),(114.3,1.95,-2.2),(118,1.9,-3.2)],
  faces=[(0,86.3,R(90)),(86.6,92.4,(2.6,17)),(93.4,94.4,(2.95,12.35)),(94.9,95.9,(2.4,12.5)),(96.3,98.0,(2.2,10.25)),(99.6,100.9,(2.7,17.5)),(104.9,110.3,R(180))],stride=3.2,vref=3.0,smh=.11,jump=(102.05,))
z1=Track([(0,px(39),39),(88.7,px(38.2)+.9,38.2),(91.9,3.4,17.2),(92.7,3.2,13.0),(93.0,2.95,12.35),(118,2.95,12.35)],faces=[(92.8,118,lambda t:steve.xz(t))],vref=5.2)
z2=Track([(0,px(40),40),(88.9,px(39.2)-.8,39.2),(90.5,px(29)-1.25,29),(92.1,1.7,19.0),(94.5,2.3,16.6),(96.2,2.2,10.25),(118,2.2,10.25)],faces=[(95,118,lambda t:steve.xz(t))],vref=4.6)
z3=Track([(0,px(41),41),(89.0,px(40.4)+.2,40.4),(92.6,3.6,21.6),(96.5,3.0,21.0),(100.0,2.65,16.35),(118,2.65,16.35)],faces=[(98,118,R(180))],vref=4.0)
gb=Track([(0,-3.5,12.5),(T_POP+.45,-3.5,12.5),(T_POP+.95,-3.2,11.2),(65.35,-4.5,9.5),(118,-4.5,9.5)],faces=[(0,T_POP+.5,R(90)),(65.2,118,R(90))],stride=.98,vref=1.9,smh=.06)
# ---------------------------------------------------------------- time of day (ticks, monotone)
TOD_K=[(0,11950),(3,12330),(6,12720),(9,13180),(10.7,13620),(13.2,15500),(15.8,20800),(17.6,22700),(20.2,23650),(22.4,24700),(26,26200),(38,28500),(58,31500),(64.7,32500),(T_POP+1.6,32700),(66.95,32700+72000),(67.6,104900),(74.6,106300),(77.5,107700),(82,108420),(86,108760),(88.4,110200),(96,112300),(101.6,114600),(103.0,118300),(104.8,119500),(107.5,120350),(111,121300),(118,123000)]
_todt=np.array([k[0] for k in TOD_K],float);_todv=np.array([k[1] for k in TOD_K],float)
from scipy.interpolate import PchipInterpolator
_tod=PchipInterpolator(_todt,_todv)
tod=lambda t: float(_tod(clamp(t,0,118)))

# ---------------------------------------------------------------- models
CO=en.Copper(); ST=en.Humanoid(en.E('steve')); ZO=en.Humanoid(en.E('zombie'),True,True); IR=en.Iron(); BE=en.Bee(); CN=en.Chest(); CC=en.Chest(('chest_copper','chest_copper_exposed','chest_copper_weathered','chest_copper_oxidized'))
IT={k:item('item/'+v) for k,v in dict(iron='iron_ingot',gold='gold_ingot',coal='coal',red='redstone',dia='diamond',lapis='lapis_lazuli',em='emerald',comb='honeycomb',axe='iron_axe',shears='shears',pick='diamond_pickaxe',rawi='raw_iron',rawg='raw_gold',rawc='raw_copper',cop='copper_ingot').items()}
CPB=en.cubepart('copper_block'); PUM=en.cubepart(dict(u='pumpkin_top',d='pumpkin_top',n='pumpkin_side',s='carved_pumpkin',w='pumpkin_side',e='pumpkin_side')); IRB=en.cubepart('iron_block'); CF0,CF1=en.campfire_parts(); IDOOR=en.iron_door(); CMP=[en.comparator(False),en.comparator(True)]; DUST=[en.dust(p) for p in range(5)]
def small(p): return xform(p,Tr(0,-.5,0))
CFH=small(CF0[0]); PUMH=small(PUM); CPBH=small(CPB); IRBH=small(IRB); POP=en.crosspart('poppy'); 
def chick():
    t=en.E('chicken'); k=dict(tw=64,th=32); return dict(head=en.mk([((-2,-6,-2),(4,6,3),(0,0)),((-2,-4,-4),(4,2,2),(14,0)),((-1,-2,-3),(2,2,2),(14,4))],t,**k),body=en.mk([((-3,-4,-3),(6,8,6),(0,9))],t,**k),leg=en.mk([((-1,0,-3),(3,5,3),(26,0))],t,fl=DS,**k),rw=en.mk([((0,0,-3),(1,4,6),(24,13))],t,**k),lw=en.mk([((-1,0,-3),(1,4,6),(24,13))],t,**k))
CK=chick()
# ---------------------------------------------------------------- ground
def gy(x,z):
    s=0
    for dx in(-.22,.22):
        for dz in(-.22,.22): s+=-.0625 if w.SOLID_EXTRA[int(math.floor(x+dx))+w.OX,w.OY-1,int(math.floor(z+dz))+w.OZ] else 0
    return s/4
def gyt(tr,t): return .5*(gy(*tr.xz(t-.04))+gy(*tr.xz(t+.04)))
# ---------------------------------------------------------------- chests
OPW=[[] for _ in range(5)]; OPC=[(.25,2.05),(43.3,45.45),(61.95,62.5),(69.75,70.3),(91.1,91.8),(98.8,99.3)]
def vis(i,a,b,own='g'): OPW[i].append((a,b)); q=(WX[i]+.5,.5,-8.5); S(a+.02,'chest_open',.55 if own=='g' else .5,1.05,0.,q); S(b+.1,'chest_close',.5,1.05,0.,q)
vis(4,48.72,49.95); vis(3,50.52,50.93); vis(2,51.38,51.95); vis(0,52.85,53.62)
SDROP=[(4,54.04),(3,54.36),(2,54.69),(1,55.02),(0,55.34)]
for i,t in SDROP: OPW[i].append((t-.12,t+.38)); S(t-.08,'chest_open',.4,1.15+.04*(4-i),0.,(WX[i]+.5,.5,-8.5)); S(t+.10,'pop',.75,.9+.09*(4-i),0.,(WX[i]+.5,.5,-8.5))
vis(1,57.08,57.8); vis(3,65.75,66.35); vis(2,73.45,73.85); vis(3,95.25,95.85); vis(1,101.88,102.65)
for i in range(5): OPW[i].append((104.42+i*.14,111.5)); S(104.44+i*.14,'chest_open',.5,1+.05*i,0.,(WX[i]+.5,.5,-8.5))
for a,b in OPC: 
    if a<100: S(a+.02,'cchest_open',.5); S(b+.05,'cchest_close',.45)
def opening(L_,t):
    o=0
    for a,b in L_: o=max(o,min(eo(t,a,a+.30,2),1-ei(t,b,b+.24,2)))
    return o
CONT=[['iron'],['gold'],[],['red'],['dia']]
# ---------------------------------------------------------------- bees
random.seed(4)
BP=[dict(r=2.15+.21*i,y=1.55+.33*((i*2)%5),w=(.50+.07*i)*(1 if i%2 else -1),p=i*1.257+.6,s=i*1.7) for i in range(5)]     # lazy orbits around the hive tree, always clear of trunk and hive
def bee_calm(i,t):
    b=BP[i]; a=t*b['w']+b['p']+.35*math.sin(t*.7+i); return np.array([15.3+b['r']*math.sin(a),b['y']+.22*math.sin(t*1.7+b['s']),.5+b['r']*math.cos(a)])
def bee_mad(i,t):
    x,z=steve.xz(t-.26-.13*i); a=t*7+i*2.1; return np.array([x+.66*math.sin(a),1.5+.28*math.sin(a*1.3+i)+.1*i,z+.66*math.cos(a)])
T_CUT=tw('open')+.08; T_CALM=tw('smoke')
def bee_pos(i,t):
    m=ss(t,T_CUT+.35+.08*i,T_CUT+1.05+.08*i)*(1-ss(t,33.25+.1*i,34.9+.15*i)); p=bee_calm(i,t)*(1-m)+bee_mad(i,t)*m
    if t<23.5: k=1-ss(t,21.2+.35*i,22.6+.35*i); p=p*(1-k)+np.array([13.6,2.5,.5])*k
    if 104<t<107: k=1-ss(t,104.6+.4*i,106+.4*i); p=p*(1-k)+np.array([13.6,2.5,.5])*k
    if T_CUT-.05<t<T_CUT+1.1: 
        k=(1-ss(t,T_CUT+.1,T_CUT+.85))*ss(t,T_CUT-.05,T_CUT+.02); p=p*(1-k)+np.array([13.55,2.5,.5])*k
    if t>T_CALM-.4: k=ss(t,T_CALM-.4,T_CALM+1.0)*(1-ss(t,37.5,41)); q=np.array([13.02+.42*math.sin(t*.9+i*1.9),2.35+.24*i+.12*math.sin(t*1.3+i*2.3),.5+(.55+.2*i)*math.cos(t*.8+i*1.4)]); p=p*(1-k)+q*k
    return p
# ---------------------------------------------------------------- items flying into the copper chest
DUMP=[]; _r=random.Random(5); _k=['iron','gold','coal','red','dia','rawi','rawg','lapis','em','rawc','cop','iron','gold']
for i in range(30):
    t0=43.42+i*.056; DUMP.append((t0,.46+_r.random()*.12,_k[i%len(_k)],(_r.random()-.5)*.5,(_r.random()-.5)*.4,.85+_r.random()*.55,_r.random()*6.28)); 
    if i%2==0: S(t0+.44,'pop',.42,.8+_r.random()*.7)
def fly(p0,p1,h,u): p=np.array(p0,float)*(1-u)+np.array(p1,float)*u; p[1]+=4*h*u*(1-u); return p
# ---------------------------------------------------------------- particles
nr=np.random.default_rng(12)
def burst(t,p,n,tx,col,sp=1.6,up_=1.2,life=.6,size=.13,g=6.,spread=.18,**k):
    d=nr.normal(size=(n,3)); d/=np.linalg.norm(d,axis=1,keepdims=True); v=d*sp*(.35+.65*nr.random((n,1))); v[:,1]=np.abs(v[:,1])*.7+up_*(.4+.6*nr.random(n)); p0=np.array(p)+d*spread*nr.random((n,1))
    P.add(np.full(n,t)+nr.random(n)*k.pop('dt',.03),p0,v,life*(.55+.45*nr.random(n)),size*(.6+.6*nr.random(n)),tx,col,g=g,**k)
def crumbs(t,p,n,block,col=(1,1,1),sp=1.8,up_=1.6,size=.11,life=.75,spread=.4,floor=0.):
    u=nr.integers(0,12,(n,2)).astype(float); uv=np.concatenate([u,u+4],1); d=(nr.random((n,3))-.5)*2; v=d*sp*.6; v[:,1]=up_*(.3+.9*nr.random(n)); P.add(np.full(n,t)+nr.random(n)*.02,np.array(p)+d*spread,v,life*(.5+.5*nr.random(n)),size*(.7+.6*nr.random(n)),B(block),col,g=11.,uv=uv,floor=floor)
GEN=[PT(f'generic_{k}') for k in range(7,-1,-1)]; BSM=[PT(f'big_smoke_{k}') for k in range(12)]; SPL=[PT(f'splash_{k}') for k in range(4)]; GLOW=PT('glow'); GLINT=PT('glint')
def poof(t,p,n=26,sp=1.1,size=.32,spread=.45,col=(1,1,1),life=.95): 
    c=(.80+.2*nr.random((n,1)))*np.array(col); burst(t,p,n,GEN,c,sp=sp,up_=.7,life=life,size=size,g=-.6,spread=spread,drag=2.6,shrink=False,emi=0)
def scrape(t,p,n=26,cols=((.30,.62,.52),(.44,.78,.62)),r=.42):
    a=nr.random(n)*6.28; h=nr.random(n)*1.25; q=np.stack([p[0]+np.cos(a)*r,p[1]+h,p[2]+np.sin(a)*r],1); v=np.stack([np.cos(a)*1.5,nr.random(n)*1.2-.1,np.sin(a)*1.5],1)*(.4+nr.random((n,1))); c=np.array(cols)[nr.integers(0,len(cols),n)]
    P.add(np.full(n,t)+nr.random(n)*.04,q,v,.45+.45*nr.random(n),.12+.10*nr.random(n),GLOW,c,g=2.2,drag=1.5,emi=30)
def steps(tr,a,b,name='step_grass',every=1.18,g=.22,dustc=None,off=0):
    i0,i1=int(a*FPSI),int(b*FPSI); D=tr.D; n0=math.ceil(D[i0]/every)
    for k in range(n0,int(D[i1]/every)+1):
        i=int(np.searchsorted(D,k*every)); t=i/FPSI
        if tr.V[min(i,tr.n-1)]<.3: continue
        S(t,name,g*(.8+.4*random.random()),.92+.16*random.random(),0.,(float(tr.X[min(i,tr.n-1)]),.2,float(tr.Z[min(i,tr.n-1)])))
        if tr.V[i]>4.4: x,z=tr.X[i],tr.Z[i]; crumbs(t,(x,.05,z),4,'grass_dust',sp=.8,up_=1.0,size=.09,life=.45,spread=.12)
_g=Image.open(ROOT+'tex/block/grass_block_top.png').convert('RGBA'); _a=np.array(_g).astype(float); _a[:,:,:3]*=np.array(w.GRASS); 
from mc import _T
_T['block/grass_dust']=add_img('gd',Image.fromarray(_a.astype(np.uint8)))
# ---------------------------------------------------------------- scheduled effects + sfx
def boom(t,g=1.): S(t,'boom',g)
S(0.0,'whoosh_in',.55); S(.9,'cg_get',.5); 
burst(T_N,(1.85,.7,2.5),22,GLOW,(.40,.80,.68),sp=1.3,up_=.8,life=.8,size=.17,g=1.5,emi=30); S(T_N,'oxid',.9); boom(T_N,.55)
for k in range(1,9): S(T_N+k,'tick',.34+.03*k,1.0)
for i,t in enumerate(np.arange(5.2,T_FRZ,.62)):
    x,z=gold.xz(t); burst(t,(x,.55,z),5,GLOW,((.40,.70,.55) if i%2 else (.72,.42,.28)),sp=.5,up_=.2,life=.9,size=.10,g=3.2,floor=.02)
steps(gold,2.4,T_FRZ,'cg_step_ox',.49,.55); S(5.7,'cg_spin_ox',.35); S(8.6,'creak',.5); S(9.7,'creak',.6,.85)
S(T_FRZ,'statue',1.0); boom(T_SOL-.02,1.0); poof(T_FRZ,(1.6,.55,-2.0),14,sp=.8,size=.2,col=(.75,.95,.88)); S(T_FRZ+.52,'clink',.5); S(T_FRZ+.78,'clink',.3,1.15)
steps(steve,10.2,12.6,'step_grass',1.18,.30); S(9.95,'door',.7)
for k in (0,.30): S(tw('poke')+k,'statue_hit',.6,1.1+.1*k)
S(tw('axe')+.02,'pop',.55); steps(steve,14.3,15.7,'step_grass',1.18,.25)
for i,t in enumerate(HIT):
    S(t,'scrape',.95,.95+.06*i); S(t-.10,'swing',.35); scrape(t,(1.6,0,-2.0),34 if i<3 else 20,((.30,.62,.52),(.44,.78,.62)) if i<2 else ((.62,.62,.45),(.80,.50,.36)))
poof(T_WAKE,(1.6,.5,-2.0),16,sp=1.2,size=.2,col=(1,.86,.7)); burst(T_WAKE,(1.6,.8,-2.0),30,GLOW,(1.,.72,.38),sp=2.4,up_=1.4,life=.8,size=.17,g=3,emi=80); S(T_WAKE,'cg_spawn',.9); S(T_WAKE+.02,'chime',.55); S(T_WAKE+.70,'cg_step_reg',.7,.9); S(T_WAKE+1.0,'cg_spin_reg',.55); S(22.35,'pop',.5)
boom(tw('rescue'),1.)
for k in range(4): x,z=1.6,-2.0; burst(22.9+k*.33,(x,.6,z),4,GLOW,(.42,.75,.6),sp=.5,up_=.3,life=.7,size=.11,g=3)
S(24.35,'whoosh',.5); steps(steve,24.2,26.8,'step_grass',1.18,.28); steps(gold,24.7,31.6,'cg_step_reg',.49,.16)
S(T_CUT,'shear',.95); crumbs(T_CUT,(13.92,2.5,.5),16,'beehive_side',sp=1.2); S(T_CUT+.35,'bees_mad',.95); S(T_CUT+.40,'whoosh',.4,1.2); boom(T_CUT+.42,.5)
steps(steve,29.2,33.5,'step_grass',1.18,.34)
for t in (30.55,31.3): S(t,'hurt',.75,1+.05*(t>31)); burst(t,(*[steve.xz(t)[0]],1.2,steve.xz(t)[1]),7,PT('critical_hit'),(1,.9,.9),sp=1.6,up_=.8,life=.5,size=.18,g=4)
T_CF=tw('campfire')+.16; S(T_CF,'wood_place',.9); poof(T_CF,(14.5,.2,.5),10,sp=.9,size=.2); crumbs(T_CF,(14.5,.1,.5),12,'spruce_log'); S(T_CF+.15,'fire',.5)
n=110; t0=T_CF+.25+np.sort(nr.random(n))*12.5; P.add(t0,np.stack([14.5+(nr.random(n)-.5)*.35-.15,np.full(n,.55),.5+(nr.random(n)-.5)*.5],1),np.stack([-.10+(nr.random(n)-.5)*.16,.85+.35*nr.random(n),(nr.random(n)-.5)*.22],1),3.4+1.6*nr.random(n),.55+.35*nr.random(n),BSM,(.86,.86,.86),drag=.12,shrink=False,fade=True,blend=BLEND,alpha=.62,wob=.10,grow=.5)
S(T_CALM,'bees_calm',.6); S(T_CALM+.1,'chime_soft',.35)
T_SH2=tw('hive',2)-.02; S(T_SH2-.12,'shear',.8,1.08); boom(tw('hive',2),1.)
steps(steve,37.3,38.2,'step_grass',1.18,.25)
for k in range(4): 
    t=38.42+k*.40; S(t,'wax',.75,.92+.07*k)
for k in range(64):
    t=38.35+k*.036; a=k*.62; P.add([t],(9.35+.55*math.cos(a),.05+1.45*(k/64),-.4+.55*math.sin(a)),(0,.18,0),.75+.3*(k%3)/3,.20+.06*(k%2),GLOW,(1.,.80,.28) if k%3 else (1.,.94,.62),emi=95)
burst(40.05,(9.35,.8,-.4),34,GLOW,(1.,.86,.40),sp=1.7,up_=1.0,life=.9,size=.22,g=.8,emi=110,drag=1.2); S(40.02,'chime',.5,1.12); boom(tw('wax',3),1.)
steps(steve,41.4,43.3,'step_grass',1.18,.30); steps(gold,42,44.6,'cg_step_reg',.49,.25); steps(gold,45.6,48.5,'cg_step_reg',.49,.42); S(45.1,'cg_get',.6); S(tw('sixteen'),'pop',.5,1.2)
S(48.95,'cg_no',.55); S(50.72,'cg_no',.55,1.06); S(51.55,'orb',.35,.9); S(53.1,'cg_put',.65); S(53.1,'orb',.5,1.15); steps(gold,50.1,53,'cg_step_reg',.49,.32)
steps(steve,53.6,55.6,'step_wood',1.18,.30); steps(gold,55.5,57.1,'cg_step_reg',.49,.45); S(57.35,'cg_put',.65); S(58.0,'cg_spin_reg',.6); boom(tw('system'),1.)
S(58.7,'whoosh',.45); steps(steve,58.1,60.9,'step_grass',1.18,.28)
T_CP=tw('copper',4)-1.15 if False else 61.0; T_P1=tw('pumpkin',1)+.12; S(T_CP,'copper_place',.9); crumbs(T_CP,(-3.5,.1,12.5),12,'copper_block'); S(T_P1,'wood_place',.8,1.1); crumbs(T_P1,(-3.5,1.1,12.5),10,'pumpkin_side')
poof(T_POP,(-3.5,.9,12.5),34,sp=1.7,size=.36); S(T_POP,'cg_spawn',.95); S(T_POP,'pop',.7,.8); burst(T_POP,(-3.5,1.1,12.5),20,GLOW,(1,.62,.35),sp=2,up_=1.3,life=.7,size=.16,g=3,emi=60); S(T_POP+.72,'cg_step_reg',.6)
steps(gb,T_POP+.7,65.4,'cg_step_reg',.49,.35); T_GS=[65.55,66.0,66.4]; T_GF=66.72
for i,t in enumerate(T_GS): S(t,'oxid',.55,1.08-.06*i); burst(t,(-4.5,.7,9.5),16,GLOW,(.42,.76,.62),sp=1.2,up_=.6,life=.6,size=.14,g=1.5,emi=20)
S(64.85,'timelapse',.7); S(T_GF,'statue',.8,1.05); poof(T_GF,(-4.5,.5,9.5),10,sp=.8,size=.18,col=(.8,.95,.9)); boom(T_GF,.55)
T_PZ=[(66.7,'stand'),(tw('bend')+.05,'sit'),(tw('four',1)+.05,'run'),(tw('different')+.10,'star'),(tw('and',16)+0. if False else 70.25,'stand'),(70.95,'sit'),(71.55,'run'),(tw('last')+.12,'star')]; T_COMP=70.22
for i,(t,p) in enumerate(T_PZ[1:]): S(t,'statue_place',.75,.92+.07*((i)%4)); burst(t,(-4.5,.7,9.5),7,GLOW,(.42,.76,.62),sp=.9,up_=.5,life=.4,size=.10,g=2)
S(T_COMP,'click',.6); 
for t in (70.97,71.57,T_PZ[-1][0]+.02): S(t,'click',.5,1.05)
S(T_DOOR,'iron_door',1.); boom(tw('lock'),1.); S(T_DOOR+.10,'chime_soft',.4)
n=26; t0=T_DOOR+.05+nr.random(n)*2.2; P.add(t0,np.stack([-13.6+nr.random(n)*2.2,.3+nr.random(n)*1.5,8.6+nr.random(n)*1.8],1),(0,.18,0),.7+.6*nr.random(n),.15+.08*nr.random(n),GLOW,(.55,1,1),emi=90)
steps(steve,74.7,76.7,'step_grass',1.18,.28); T_BOP=tw('fight')+.10; S(T_BOP,'cg_hurt',.9); S(T_BOP-.08,'swing',.45); steps(gold,78.3,81,'cg_step_reg',.49,.42); S(78.35,'cg_panic',.7); S(tw('back',2),'cg_step_reg',.4,.8)
for i,t in enumerate(TB): S(t,'iron_place',.9,.9+.07*i); q=[(6.5,.1,8.5),(6.5,1.1,8.5),(6.5,1.1,7.5),(6.5,1.1,9.5)][i]; crumbs(t,q,10,'iron_block')
S(T_PUM,'wood_place',.9,1.05); crumbs(T_PUM,(6.5,2.1,8.5),10,'pumpkin_side'); poof(T_IG,(6.5,1.3,8.5),60,sp=2.6,size=.5,spread=1.1); S(T_IG,'ig_spawn',1.); boom(T_IG,.85); boom(tw('bodyguard'),1.); crumbs(T_IG,(6.5,.1,8.5),34,'grass_dust',sp=3.4,up_=3.2,size=.15,spread=.9)
steps(gold,82.1,84.9,'cg_step_reg',.49,.25); steps(steve,85.4,87.8,'step_grass',1.18,.26); S(87.6,'riser',.5); S(88.9,'zgroan',.55,.9); S(90.5,'zgroan',.7); steps(steve,88.8,92.7,'step_grass',1.18,.36)
S(T_H1-.75,'hurt',.85); S(T_H1-.80,'zgroan',.8,1.1); S(T_H1-.02,'ig_attack',1.); S(T_H1,'smack',.9); S(T_H1+.05,'whoosh',.6); S(T_H1+1.02,'zdie',.5); boom(T_H1,.75)
S(95.4,'zgroan',.6,.85); S(T_H2-.62,'hurt',.85,.97); S(T_H2-.02,'ig_attack',1.,.96); S(T_H2,'smack',.95); S(T_H2+.05,'whoosh_up',.8); boom(T_H2,.85)
S(98.9,'zgroan',.7,1.); S(T_H3-.02,'ig_attack',1.,1.05); S(T_H3,'smack',1.); S(T_H3+.04,'whoosh',.65,.9); boom(T_H3,.9); steps(ig,92.4,93.6,'ig_step',1.5,.7); steps(ig,98,99.8,'ig_step',1.5,.7); steps(ig,102.4,105.1,'ig_step',1.5,.28)
S(100.95,'whoosh',.5,1.1); steps(gold,100.9,101.9,'cg_step_reg',.49,.45); S(102.2,'cg_put',.6); S(T_LANDZ,'thud',1.); boom(T_LANDZ,.6); S(T_LANDZ+.55,'poof',.5)
def zfly(k,t):
    if k==1: a,T=T_H1,1.02; q0,q1,h=(2.95,0,12.35),(9.3,1.6,23.5),3.6; rot=(t-a)*9
    elif k==2: a,T=T_H2,T_LANDZ-T_H2; q0,q1,h=(2.2,0,10.25),(.15,0,-5.35),13.5; rot=(t-a)*7.3
    else: a,T=T_H3,1.25; q0,q1,h=(2.65,0,16.35),(3.6,1.2,37),2.3; rot=(t-a)*10
    u=(t-a)/T; return a,T,u,q0,q1,h,rot
for k,q in ((1,(2.95,1.2,12.35)),(2,(2.2,1.2,10.25)),(3,(2.65,1.2,16.35))):
    a=[T_H1,T_H2,T_H3][k-1]; burst(a,q,14,PT('critical_hit'),(1,.95,.85),sp=3.2,up_=1.2,life=.5,size=.24,g=3); crumbs(a,(q[0],.1,q[2]),16,'grass_dust',sp=2.4,up_=2.4,size=.13)
poof(T_H1+1.0,(9.3,2.2,23.5),24,size=.4); poof(T_H3+1.22,(3.6,1.6,37),24,size=.4); poof(T_LANDZ+.62,(.15,.4,-5.35),40,size=.36,sp=1.5,spread=.7); crumbs(T_LANDZ,(.15,.05,-5.35),40,'grass_dust',sp=3.4,up_=3.0,size=.14,spread=.5)
S(103.3,'morning',.7); S(tw('out',4) if False else 106.35,'ig_flower',.5); steps(gold,105.5,107.5,'cg_step_reg',.49,.38); S(T_FLW,'pop',.6,1.1); S(T_HEAD,'pop',.7,1.4); S(T_HEAD+.02,'chime',.6,1.06); boom(T_HEAD,.5)
S(T_HEAD+.25,'cg_spin_reg',.55); steps(gold,109.5,116.4,'cg_step_reg',.49,.40); steps(ig,110.3,115,'ig_step',1.5,.30); steps(steve,110.6,115.6,'step_grass',1.18,.2)
boom(tw('alone')+.02,1.); S(113.6,'whoosh_out',.5)
# ambient: chimney smoke, pollen, fireflies, oak leaves
n=150; t0=np.sort(nr.random(n))*118-3; P.add(t0,np.stack([-20.5+(nr.random(n)-.5)*.3,np.full(n,11.2),-2.5+(nr.random(n)-.5)*.3],1),np.stack([.25+.2*nr.random(n),.8+.3*nr.random(n),(nr.random(n)-.5)*.2],1),5+2*nr.random(n),.7+.4*nr.random(n),BSM,(.80,.80,.82),drag=.1,shrink=False,fade=True,blend=BLEND,alpha=.5,wob=.15,grow=.7)
n=170; t0=nr.random(n)*9-2; P.add(np.concatenate([nr.random(120)*12-1,nr.random(150)*17+86.5]),np.stack([nr.random(270)*30-8,.4+nr.random(270)*2.4,nr.random(270)*28-10],1),np.stack([(nr.random(270)-.5)*.3,(nr.random(270)-.4)*.25,(nr.random(270)-.5)*.3],1),2.2+2.5*nr.random(270),.07+.03*nr.random(270),GLOW,(.85,1.,.35),fade=False,emi=110,wob=.5)
n=260; P.add(nr.random(n)*64+21,np.stack([nr.random(n)*30-8,.3+nr.random(n)*3.2,nr.random(n)*28-10],1),np.stack([.15+(nr.random(n)-.5)*.2,(nr.random(n)-.5)*.1,(nr.random(n)-.5)*.2],1),3+3*nr.random(n),.035+.02*nr.random(n),GLOW,(1,1,.85),emi=0,wob=.4)
n=70; P.add(nr.random(n)*80+22,np.stack([15.5+(nr.random(n)-.5)*7,4+nr.random(n)*1.5,.5+(nr.random(n)-.5)*7],1),np.stack([-.25+(nr.random(n)-.5)*.3,-.55-.2*nr.random(n),(nr.random(n)-.5)*.3],1),6+2*nr.random(n),.14,[PT('generic_3')],np.array(w.FOL_OAK)*1.1,wob=.35,floor=.02,shrink=False)
# ---------------------------------------------------------------- draw
def pop(t,a,b=.26): return max(.001,eb(t,a,a+b,2.2)) if t<a+b else 1.
def heldspan(t,spans):
    for a,b,k in spans:
        if a<=t<b: return k,min(1,eb(t,a,a+.18,1.5))
    return None,1
STEVE_HELD=[(tw('axe')+.02,22.35,'axe'),(26.9,33.05,'shears'),(33.08,T_CF,'camp'),(35.6,37.15,'shears'),(37.2,41.5,'comb'),(53.75,55.45,'mix'),(58.6,60.85,'dia'),(60.9,T_P1,'pump'),(81.35,TB[3],'ironb'),(82.75,T_PUM,'pump'),(88.0,104.2,'pick')]
def draw_steve(F,t,lit):
    x,z,h,ph,am=steve.at(t); 
    if t<9.7: return
    y=gyt(steve,t); q=lit(x,y+1,z); kw=dict(age=t); ov=None; k,ks=heldspan(t,STEVE_HELD)
    if k=='mix': k=['dia','red','coal','gold','iron'][min(4,sum(t>a+.10 for _,a in SDROP))]
    if k: kw.update(held={'axe':IT['axe'],'shears':IT['shears'],'camp':CFH,'comb':IT['comb'],'dia':IT['dia'],'pump':PUMH,'ironb':IRBH,'pick':IT['pick'],'red':IT['red'],'coal':IT['coal'],'gold':IT['gold'],'iron':IT['iron']}[k],hold='tool' if k in('axe','shears','pick') else 'block' if k in('camp','pump','ironb') else 'item',heldscale=ks*(1.35 if k in('camp','pump','ironb') else 1.15))
    run=ss(am,.75,1.05); kw['lean']=.16*run
    hop=0
    if am>.95: hop=.10*abs(math.sin(ph))
    # pokes
    p0=tw('poke'); a=max(bump(t,p0-.16,p0+.20),bump(t,p0+.16,p0+.50)); 
    if a>0: kw['ra']=(-1.15-.42*a,-.12,0); kw['lean']=.10*a
    if 13.25<t<14.35: m=ss(t,13.3,13.6)*(1-ss(t,14.1,14.35)); kw['hr']=.30*m*math.sin((t-13.3)*3.4+.6); kw['hp']=.32*m; kw['ra']=(-.25*m,0,.1); kw['la']=(-2.5*m,-.25*m,-.1) if True else None
    for i,H_ in enumerate(HIT):
        s_=lin(t,H_-.17,H_+.19)
        if 0<s_<1: kw['swing']=s_; kw['lean']=.10*math.sin(math.pi*s_)
        wu=bump(t,H_-.42,H_-.12)
        if wu>0 and s_<=0: kw['ra']=(-math.pi/10-1.5*wu,0,-.2*wu)
    if T_WAKE<t<22.2: m=ss(t,T_WAKE+.35,T_WAKE+.6)*(1-ss(t,21.7,22.1)); hop+=.16*abs(math.sin((t-T_WAKE)*7.5))*m; kw['la']=(-2.7*m,0,-.25*m); kw['ra']=(-2.6*m,0,.25*m)
    for c in (T_CUT-.04,T_SH2-.1):
        s_=lin(t,c-.16,c+.20)
        if 0<s_<1: kw['swing']=s_
    if 27.6<t<28.9 or 35.9<t<37.0: kw.setdefault('ra',(-1.25,-.10,0)); kw['hp']=-.12
    if 29.0<t<33.3: m=ss(t,29.0,29.3)*(1-ss(t,33.0,33.3)); f=math.sin(t*23)*.35; kw['ra']=(-2.75*m,0,.35*m+f*m); kw['la']=(-2.75*m,0,-.35*m+f*m); kw['hp']=.05; kw['held']=None if t>29.2 else kw.get('held')
    if 30.55<t<30.95 or 31.3<t<31.7: ov=(1,0,0,.38)
    if 33.3<t<34.3: kw['crouch']=ss(t,33.35,33.55)*(1-ss(t,33.95,34.25)); kw['swing']=clamp(lin(t,T_CF-.14,T_CF+.2)) if T_CF-.14<t<T_CF+.2 else 0
    if 38.1<t<40.1: m=ss(t,38.1,38.35)*(1-ss(t,39.85,40.1)); a=math.sin((t-38.3)*2*math.pi*1.25); kw['ra']=(-.85*m-.20*m*math.cos((t-38.3)*15.7),-.35*m*a,0); kw['crouch']=.75*m; kw['hp']=.25*m; kw['lean']=.05
    if 43.2<t<45.6: m=ss(t,43.2,43.4)*(1-ss(t,45.2,45.6)); f=(t-43.3)*2*math.pi*2.6; kw['ra']=(-1.0*m-.75*m*math.sin(f),0,0); kw['la']=(-1.0*m+.75*m*math.sin(f),0,0); kw['hp']=.35*m
    if 48.9<t<53.4: m=ss(t,48.9,49.2)*(1-ss(t,53.1,53.4)); kw['hy']=.42*m*(math.sin((t-49)*9)*max(bump(t,49.0,49.9),bump(t,50.7,51.2))); kw['ra']=(-.3*m,-.55*m,.55*m); kw['la']=(-.3*m,.55*m,-.55*m); kw['hy']+=0
    for i,a in SDROP:
        b=bump(t,a-.16,a+.16)
        if b>0: kw['ra']=(-1.35*b,-.25*b,0); kw['lean']=.12*b
    if 60.9<t<62: s_=max(bump(t,T_CP-.14,T_CP+.18),bump(t,T_P1-.14,T_P1+.18)); kw['ra']=(-math.pi/10-1.0*s_,0,0)
    if T_POP<t<T_POP+1.: hop+=.12*abs(math.sin((t-T_POP)*8))*(1-ss(t,T_POP+.6,T_POP+1.))
    for a,_ in T_PZ[1:]+[(T_COMP,'')]:
        s_=lin(t,a-.13,a+.17)
        if 0<s_<1: kw['swing']=s_*.9
    if 76.6<t<81: m=ss(t,76.7,77.0)*(1-ss(t,78.5,78.9)); bo=math.sin(t*11)*.08; kw['ra']=(-1.75*m+bo,-.45*m,0); kw['la']=(-1.75*m-bo,.45*m,0); hop+=.05*m*abs(math.sin(t*9)); 
    s_=lin(t,T_BOP-.13,T_BOP+.17)
    if 0<s_<1: kw['ra']=(-1.62,-.05-.3*(1-math.sin(math.pi*s_)),0); kw['lean']=.14*math.sin(math.pi*s_)
    if 79.0<t<80.9: m=ss(t,79.0,79.3)*(1-ss(t,80.6,80.9)); kw['la']=(-2.45*m,-.3*m,-.12); kw['hr']=.12*m*math.sin(t*4)
    for a in TB+[T_PUM]:
        s_=lin(t,a-.13,a+.15)
        if 0<s_<1: kw['swing']=s_
    if T_IG<t<85.4: m=ss(t,T_IG,T_IG+.15)*(1-ss(t,85.1,85.4)); kw['lean']=-.10*m; kw['hp']=-.30*m
    if 88.7<t<92.6: f=math.sin(t*19); kw['la']=(-2.3+.35*f,0,-.25); kw['hy']=.0; kw['lean']=.20
    for a in (T_H1-.75,T_H2-.62):
        if a<t<a+.42: ov=(1,0,0,.40)
    for a,b in ((T_H1-.75,T_H1+.02),(T_H2-.62,T_H2+.02)):
        if a<t<b: f=math.sin(t*34); kw['ra']=(-2.2+.4*f,0,.3); kw['la']=(-2.2-.4*f,0,-.3); kw['roll']=.06*f; kw['lean']=-.10
    if T_H2<t<99: m=ss(t,T_H2+.05,T_H2+.35)*(1-ss(t,98.3,98.9)); kw['hp']=-.85*m
    if 109.0<t<110.4: m=ss(t,109.05,109.25)*(1-ss(t,110.0,110.4)); hop+=.12*abs(math.sin((t-109)*7))*m; kw['ra']=(-2.6*m,0,.25*m);kw['la']=(-2.6*m,0,-.25*m)
    ST.draw(F,x,y+hop,z,h,q,ph=ph,amp=am,ov=ov,**kw); en.shadow_quad(F,x,y+.016,z,.50*(1-hop*.6),.40)
GH=[(1.35,T_FRZ,'dia'),(45.05,53.12,'iron'),(55.5,57.36,'gold'),(62.3,66.1,'red'),(70.2,73.6,'coal'),(91.5,95.5,'red'),(99.15,102.2,'gold'),(T_FLW+.02,T_HEAD-.10,None)]
def gstage(t): 
    if t<T_N: return 2
    for i,h_ in enumerate(HIT[:3]):
        if t<h_: return 3-i
    return 0
def draw_gold(F,t,lit):
    x,z,h,ph,am=gold.at(t); y=gyt(gold,t); q=lit(x,y+.5,z); kw={}; stg=gstage(t); eyes=1.; ov=None; hop=0; sq=(1,1); sc=1.
    k,ks=heldspan(t,GH)
    if k: kw.update(held=IT[k],heldscale=.52*ks); c=math.cos(ph)*.10*am; kw['ra']=(-1.12+c,.0,.06); kw['la']=(-1.12-c,0,-.06)
    # reach into copper chest
    for a,b in OPC:
        if a<1: b=1.46      # grabs the diamond, then turns to us
        m=ss(t,a+.05,a+.4)*(1-ss(t,b-.35,b))
        if m>0 and not (43<t<44.7) and not (61<t<63 and False): kw.setdefault('hp',.42*m); kw['bodyrot']=(.26*m,0,0); r_=math.sin(t*13)*.18; kw['ra']=(-1.25*m-r_*m,0,.05); kw['la']=(-1.25*m+r_*m,0,-.05)
    # wall chests: peek + head shake / nod
    for a,b,kind in ((48.75,49.95,'no'),(50.52,50.93,'no'),(51.38,51.95,'empty'),(52.85,53.62,'same'),(57.08,57.8,'put'),(65.75,66.35,'put'),(73.45,73.85,'put'),(95.25,95.85,'put'),(101.88,102.65,'put')):
        m=ss(t,a,a+.22)*(1-ss(t,b-.2,b))
        if m>0:
            kw['hp']=.40*m; kw['bodyrot']=(.17*m,0,0)
            if kind=='no': kw['hy']=.55*m*math.sin((t-a-.15)*17); kw['hp']=.18*m
            if kind=='empty': kw['hr']=.32*m*math.sin((t-a)*9)
            if kind=='same': kw['hp']=.30*m+.22*m*math.sin((t-a)*16)
    if 48.0<t<48.75: m=ss(t,48.0,48.2)*(1-ss(t,48.62,48.8)); kw['hp']=-.62*m; kw['hr']=.36*m*math.sin((t-48.0)*8.5)
    if t<T_FRZ:
        # rust sets in: stutter and heavy steps
        rst=ss(t,4.8,10.2); st_=math.sin(t*47)*math.sin(t*13); kw['hr']=.05*rst*st_; kw['hp']=kw.get('hp',0)+.20*rst; kw['bodyrot']=(kw.get('bodyrot',(0,0,0))[0]+.10*rst,.05*rst*math.sin(t*31),0)
        eyes=1. if t<8.2 else clamp(.55+.45*math.sin(t*21)*math.sin(t*7.7)+.25*(1-lin(t,8.2,10.6)),.12,1)
        if T_N<t<T_N+.22: ov=(.45,.95,.8,.55*(1-lin(t,T_N,T_N+.22)))
        if T_N-.05<t<2.6: m=ss(t,T_N,T_N+.18)*(1-ss(t,2.25,2.5)); kw['hp']=kw.get('hp',0)+.38*m; kw['roll']=.05*m*math.sin(t*46)*(1-lin(t,T_N+.1,T_N+.5)); hop+=.10*bump(t,T_N,T_N+.22)
        kw['rodr']=(.05*math.sin(t*9),.05*math.sin(t*7.3)); am=max(am*1.25,.0)
        if t>10.1: m=ss(t,10.1,T_FRZ); 
    if T_FRZ-.35<=t<T_WAKE:
        m=ss(t,T_FRZ-.35,T_FRZ); lk=lambda a,b:a+(b-a)*m
        kw.update(ra=(-1.12,.0,.06),la=(-1.12,0,-.06),rl=(-.62*m,0,0),ll=(.62*m,0,0),bodyrot=(.12,.05*m,-.03*m),hp=.22,hr=.05*m); am=am*(1-m)
        if t>=T_FRZ: eyes=max(0,1-lin(t,T_FRZ,T_FRZ+.35)) if stg==3 else 0; am=0; ov=(.85,1,.95,.75*(1-lin(t,T_FRZ,T_FRZ+.22))) if t<T_FRZ+.22 else None
        p0=tw('poke'); kw['roll']=.085*ring(t,p0+.03,2.6,5)+.10*ring(t,p0+.33,2.6,4.5)
        for i,H_ in enumerate(HIT[:3]):
            kw['roll']+=.07*ring(t,H_,3.4,8)
            if 0<=t-H_<.16: ov=(1,1,.92,.60*(1-(t-H_)/.16))
    if t>=T_WAKE and t<24.6:
        a=t-T_WAKE; fl=1 if a>.55 else (1. if int(a*22)%2 else .15); eyes=fl
        if a<.3: ov=(1,.92,.7,.62*(1-a/.3))
        m=1-ss(t,T_WAKE,T_WAKE+.28); 
        if m>0: kw.update(ra=(-1.12*m,0,.06),la=(-1.12*m,0,-.06),rl=(-.62*m,0,0),ll=(.62*m,0,0),bodyrot=(.12*m,0,0),hp=.22*m)
        u=lin(t,T_WAKE+.26,T_WAKE+.70)
        if 0<u<1: hop=4*.46*u*(1-u); kw['ra']=(-2.4*math.sin(math.pi*u),0,.3); kw['la']=(-2.4*math.sin(math.pi*u),0,-.3); kw['rl']=(.3,0,.2);kw['ll']=(.3,0,-.2)
        an=bump(t,T_WAKE+.12,T_WAKE+.27)-bump(t,T_WAKE+.70,T_WAKE+.90); sq=(1+.13*bump(t,T_WAKE+.12,T_WAKE+.28)+.15*bump(t,T_WAKE+.70,T_WAKE+.92),1-.17*bump(t,T_WAKE+.12,T_WAKE+.28)-.19*bump(t,T_WAKE+.70,T_WAKE+.92))
        kw['spin']=2*math.pi*s5(t,T_WAKE+.95,T_WAKE+1.65)
        if t>21.6: kw['hp']=-.42*ss(t,21.6,21.8)*(1-ss(t,22.6,22.8)); hop+=.10*abs(math.sin((t-21.6)*9))*(1-ss(t,22.2,22.5))
        if 22.7<t<24.5: m=ss(t,22.7,22.95)*(1-ss(t,24.2,24.5)); kw['hp']=.35*m; kw['hy']=.4*m*math.sin((t-22.7)*4.2); kw['ra']=(-.9*m,0,.1); kw['la']=(-.9*m,0,-.1)
    if 38.2<t<40.1: m=ss(t,38.2,38.4)*(1-ss(t,39.9,40.1)); kw['roll']=.10*m*math.sin(t*19); kw['hr']=.12*m*math.sin(t*19+1); sq=(1+.03*math.sin(t*38)*m,1-.03*math.sin(t*38)*m); kw['ra']=(0,0,.35*m);kw['la']=(0,0,-.35*m)
    if 40.0<t<40.5: ov=(1,.95,.72,.45*bump(t,40.0,40.45))
    if 40.4<t<41.5: u=lin(t,40.5,40.9); hop=4*.30*u*(1-u); kw['spin']=2*math.pi*s5(t,40.95,41.5)
    if t>41.0:
        g=(t%7.3)-3.2
        if 0<g<.35 and t<T_BOP-1: ov=(1,.95,.75,.22*math.sin(math.pi*g/.35))
    if 57.9<t<59: kw['spin']=2*math.pi*s5(t,58.0,58.7); u=lin(t,57.98,58.36); hop=4*.22*u*(1-u)
    if 76.5<t<T_BOP: kw['hy']=.28*math.sin((t-76.5)*5.5); kw['hp']=-.22
    if T_BOP<=t<T_BOP+.34: ov=(1,0,0,.42); u=lin(t,T_BOP,T_BOP+.30); hop=4*.24*u*(1-u); kw['ra']=(-1.9*math.sin(math.pi*u),0,.5);kw['la']=(-1.9*math.sin(math.pi*u),0,-.5); kw['pitch']=-.30*math.sin(math.pi*u)
    if 78.33<t<81.0: m=ss(t,78.33,78.45)*(1-ss(t,80.8,81.0)); f=math.sin(t*33)*.3; kw['ra']=(-2.75*m,0,(.25+f)*m); kw['la']=(-2.75*m,0,(-.25+f)*m); hop+=.07*m*abs(math.sin(ph))
    if 81.0<t<82.1: sh=math.sin(t*78)*.018; x+=sh; pk=ss(t,81.25,81.45)*(1-ss(t,81.95,82.1)); sq=(1.05,.93-.02*math.sin(t*78)); kw['hr']=.18*pk
    if 84.8<t<87.9: kw['hp']=-.70*ss(t,84.85,85.05)*(1-ss(t,87.5,87.8)); u=lin(t,T_IG+.02,T_IG+.38); hop+=0
    if T_IG<t<T_IG+.45: u=lin(t,T_IG+.04,T_IG+.42); hop+=4*.20*u*(1-u)
    if 103.6<t<105.4: kw['hp']=-.16; u=(t-103.8)*1.8; hop+=.05*abs(math.sin(u*3.14)) if t>104.4 else 0
    if 107.35<t<109.5: 
        m=ss(t,107.35,107.6)*(1-ss(t,109.2,109.45)); kw['hp']=-.52*m; 
        r_=ss(t,T_FLW-.32,T_FLW)*(1-ss(t,T_FLW+.05,T_HEAD+.12)); up=ss(t,T_FLW+.10,T_HEAD-.05)*(1-ss(t,T_HEAD+.05,T_HEAD+.25)); kw['ra']=(-1.35*r_-2.75*up,0,.05-.30*up); kw['la']=(-1.35*r_-2.75*up,0,-.05+.30*up)
        if t>T_HEAD: u=lin(t,T_HEAD+.05,T_HEAD+.40); hop=4*.20*u*(1-u); 
    fl=None
    if t>=T_HEAD: fl=xform(POP,Sc(.62*pop(t,T_HEAD,.22))); kw['rodr']=(.10*ring(t,T_HEAD,2.4,3.4)+.03*math.sin(t*6)*am,.12*ring(t,T_HEAD+.05,2.1,3.)); 
    if 109.45<t: kw['hy']=kw.get('hy',0)
    if 111.5<t<112.6: kw['hy']=-.55*bump(t,111.5,112.6); kw['hp']=.18*bump(t,111.5,112.6)
    if T_HEAD+.45<t<T_HEAD+.5: pass
    CO.draw(F,x,y+hop,z,h,q,stage=stg,ph=ph,amp=am,eyes=eyes,ov=ov,sq=sq,flower=fl,scale=sc,**kw); en.shadow_quad(F,x,y+.016,z,.40*(1-hop*.5),.42)
def draw_b(F,t,lit):
    if t<61.0: return
    # block + pumpkin, then chest + golem
    q=lit(-3.5,.6,13.2)
    if t<T_POP: 
        s_=pop(t,T_CP); F.add(CPB,Tr(-3.5,0,12.5)@Sc(s_),q,kind='blk')
        if t>=T_P1: sh=.03*math.sin(t*70)*ss(t,T_POP-.45,T_POP); s_=pop(t,T_P1); F.add(PUM,Tr(-3.5+sh,1,12.5)@Ry(R(90))@Sc(s_),lit(-3.5,1.6,13.3),kind='blk')
        return
    CC.draw(F,-4,0,12,q,0,face=R(90),v=0,sq=(1+.12*bump(t,T_POP,T_POP+.25),1-.12*bump(t,T_POP,T_POP+.25)))
    x,z,h,ph,am=gb.at(t); u=lin(t,T_POP,T_POP+.55); y=1.0*(1-lin(t,T_POP+.10,T_POP+.72)**2)+4*.55*u*(1-u)*(t<T_POP+.55) if t<T_POP+.72 else gyt(gb,t); q=lit(x,y+.5,z); stg=sum(t>=a for a in T_GS); kw={}; eyes=1; ov=None; sq=(1,1)
    if t<T_POP+1.0: kw['ra']=(-2.3*(1-ss(t,T_POP+.6,T_POP+.95)),0,.4);kw['la']=(-2.3*(1-ss(t,T_POP+.6,T_POP+.95)),0,-.4); b=bump(t,T_POP+.72,T_POP+.95); sq=(1+.15*b,1-.18*b); kw['spin']=2*math.pi*s5(t,T_POP+.95,T_POP+1.45)
    for a in T_GS:
        if 0<=t-a<.18: ov=(.45,.95,.8,.5*(1-(t-a)/.18))
    if t>=T_GF:
        i=max(k for k,(a,_) in enumerate(T_PZ) if t>=a) if t>=T_PZ[0][0] else 0; a,p=T_PZ[i]; kw=dict(en.POSES[p]); eyes=0; am=0; j=ring(t,a,3.6,8); kw['roll']=.05*j; b=bump(t,a,a+.2); sq=(1+.06*b,1-.06*b); stg=3
        if 0<=t-T_GF<.2: ov=(.85,1,.95,.7*(1-(t-T_GF)/.2))
    elif t>65.4: j=math.sin(t*60)*.05; kw['hr']=j; kw['hy']=.2*math.sin(t*11)
    s0=min(1,eb(t,T_POP,T_POP+.2)) if t<T_POP+.2 else 1
    CO.draw(F,x,y,z,h,q,stage=stg,ph=ph,amp=am,eyes=eyes,ov=ov,sq=sq,scale=max(.05,s0),**kw); en.shadow_quad(F,x,gyt(gb,t)+.016,z,.40,.42)
def signal(t):
    if t<T_COMP: return 0
    p=[p for a,p in T_PZ if t>=a][-1]; return dict(stand=1,sit=2,run=3,star=4)[p]
def draw_lock(F,t,lit):
    s_=signal(t); q=lit(-6.5,.3,9.5)
    if t>=T_COMP: F.add(CMP[1 if s_ else 0],Tr(-5.5,gy(-5.5,9.5),9.5)@Ry(R(90))@Sc(pop(t,T_COMP,.2)),q,kind='blk')
    for i in range(4):
        p=max(0,s_-i); F.add(DUST[p],Tr(-6.5-i,gy(-6.5-i,9.5)+.004,9.5),lit(-6.5-i,.3,9.5),kind='flat')
    o=ss(t,T_DOOR,T_DOOR+.13); H_=Tr(-10,0,9)@Tr(-.094,0,.094)@Ry(-R(90)*o)@Tr(.094,0,-.094)@Tr(10,0,-9)
    for k in (0,1): F.add(IDOOR[k],H_@Tr(-11+.5,k+.5,9.5)@Ry(math.pi)@Tr(-.5,-.5,-.5),lit(-9.6,k+.5,9.5),kind='blk')
def draw_ig(F,t,lit):
    for i,(a,c) in enumerate(zip(TB,((6.5,0,8.5),(6.5,1,8.5),(6.5,1,7.5),(6.5,1,9.5)))):
        if a<=t<T_IG: F.add(IRB,Tr(*c)@Sc(pop(t,a,.2)),lit(7.4,c[1]+.5,c[2]),kind='blk')
    if T_PUM<=t<T_IG: sh=.03*math.sin(t*70)*ss(t,T_IG-.5,T_IG); F.add(PUM,Tr(6.5,2,8.5+sh)@Ry(R(90))@Sc(pop(t,T_PUM,.2)),lit(7.4,2.5,8.5),kind='blk')
    if t<T_IG: return
    x,z,h,d,am=ig.at(t); d=d/ig.k; y=gyt(ig,t); q=lit(x,y+1.6,z); kw={}; sc=1.
    if t<T_IG+.4: sc=.55+.45*eb(t,T_IG,T_IG+.32,2.6)
    if 85.0<t<88.2: m=ss(t,85.0,85.4)*(1-ss(t,87.0,87.6)); hx,hz=gold.xz(t); a=math.atan2(hx-x,hz-z)-h; a=(a+math.pi)%(2*math.pi)-math.pi; kw['hy']=clamp(-a,-1.0,1.0)*m; kw['hp']=.42*m
    for a in (T_H1,T_H2,T_H3):
        if a-.42<t<a+.55:
            wu=ss(t,a-.42,a-.12); up_=eo(t,a-.12,a+.07,2); dn=ss(t,a+.18,a+.52); r_=(.55*wu)*(1-up_)+(-2.75)*up_; r_=r_*(1-dn); kw['ra']=(r_,0,0);kw['la']=(r_,0,0); kw['lean']=(.10*wu-.22*up_)*(1-dn)
    if 105.2<t<110.4:
        m=ss(t,105.9,106.55)*(1-ss(t,108.9,109.4)); kw['ra']=(-.98*m+.02*math.sin(t*3),0,0); kw['la']=(0,0,0); kw['hp']=.55*m; 
        if 106.0<t<T_FLW: kw['flower']=xform(POP,Sc(pop(t,106.0,.25)*.95))
    if t>112: kw['hp']=.30
    IR.draw(F,x,y,z,h,q,dist=d,amp=min(am,1.)*1.15,scale=sc,**kw); en.shadow_quad(F,x,y+.016,z,.82*sc,.42)
def draw_z(F,t,lit):
    if t<88.6 or t>T_LANDZ+.7: return
    for k,tr,end in ((1,z1,T_H1),(2,z2,T_H2),(3,z3,T_H3)):
        x,z,h,ph,am=tr.at(t)
        if t<end:
            y=gyt(tr,t); sw=.09*math.sin(t*3+k); grab=1 if (k==1 and t>T_H1-.78) or (k==2 and t>T_H2-.66) else 0; f=.3*math.sin(t*16)*grab; ZO.draw(F,x,y,z,h,lit(x,y+1,z),ph=ph,amp=am*.8,ra=(-1.48+sw-f,-.08,.04),la=(-1.48-sw+f,.08,-.04),lean=.10+.05*am,age=t+k); en.shadow_quad(F,x,y+.016,z,.5,.40)
        else:
            a,T,u,q0,q1,hh,rot=zfly(k,t)
            if u<1:
                p=fly(q0,q1,hh,u); uh=u**2.4 if k==2 else u; p[0]=q0[0]*(1-uh)+q1[0]*uh; p[2]=q0[2]*(1-uh)+q1[2]*uh; ov=(1,0,0,.45) if t-a<.38 else None; lz_=lit(p[0],min(p[1]+1,20),p[2]); lz_=np.minimum(1,lz_*(1+.9*(k==2))+(.05 if k==2 else 0)); ZO.draw(F,p[0],p[1],p[2],h,lz_,spin=Rx(-rot)@Rz(rot*.35),ra=(-2.6+.5*math.sin(t*20),0,.5),la=(-2.6-.5*math.sin(t*20),0,-.5),rl=(.5*math.sin(t*22),0,.2),ll=(-.5*math.sin(t*22),0,-.2),ov=ov)
                if k==2 and u>.8: en.shadow_quad(F,q1[0],.02,q1[2],.55*ss(u,.8,1.),.42)
            elif k==2 and t<T_LANDZ+.62: # flat on the ground, then gone
                s_=1-.0*t; b=bump(t,T_LANDZ,T_LANDZ+.18); ZO.draw(F,q1[0],-.62+.12*b,q1[2],R(180),lit(q1[0],.6,q1[2]),spin=Rx(R(90)),ra=(-3.0,0,.35),la=(-3.0,0,-.35),rl=(0,0,.15),ll=(0,0,-.15),ov=(1,0,0,.45)); en.shadow_quad(F,q1[0],.018,q1[2],.62,.42)
CHK=[Track([(0,-6,11),(8,-5,12.5),(16,-7.5,13.5),(24,-6.5,11),(33,-3,13.2),(42,-1,12),(52,-6,14),(60,-7.6,14.6),(75,-7.5,13.8),(84,-6,14.6),(95,-7.6,14.6),(118,-6.5,13.6)],vref=1.2,stride=.7),Track([(0,11,12),(9,13,10.5),(20,10,13),(30,14.5,12),(42,16,9),(55,13,12.5),(70,10,13.6),(82,13.5,12.5),(95,16,13.5),(108,12,11),(118,10.5,9.5)],vref=1.2,stride=.7),Track([(0,8.7,-8.9),(12,9.5,-8),(26,8.6,-9.6),(40,10.8,-8.4),(60,8.8,-9.2),(80,10,-8),(100,9,-9.5),(118,8.4,-8.4)],vref=1.2,stride=.7)]
def draw_chick(F,t,lit):
    for i,tr in enumerate(CHK):
        x,z,h,ph,am=tr.at(t); y=gy(x,z); q=lit(x,y+.4,z); T=en.root(x,y,z,h); pk=max(0,math.sin(t*.9+i*2.1)-.78)*4.2; pk*=1-min(1,am*3); w_=(.35+.35*math.sin(t*30))*(1 if am>.6 else 0)+.05
        F.add(CK['body'],T@en.pose(0,16,0,math.pi/2),q); F.add(CK['head'],T@en.pose(0,15,-4,.95*pk),q); a=math.cos(ph)*1.1*min(1,am*2); F.add(CK['leg'],T@en.pose(-2,19,1,a),q); F.add(CK['leg'],T@en.pose(1,19,1,-a),q); F.add(CK['rw'],T@en.pose(-4,13,0,0,0,w_),q); F.add(CK['lw'],T@en.pose(4,13,0,0,0,-w_),q); en.shadow_quad(F,x,y+.016,z,.28,.38)
def bounce(t,a,y0,g=14.,e=.38):
    u=t-a; v=0.; y=y0
    for _ in range(5):
        T=(v+math.sqrt(v*v+2*g*y))/g
        if u<T: return y+v*u-.5*g*u*u
        u-=T; v=e*(g*T-v); y=0
        if v<.4: return 0.
    return 0.
def draw_items(F,t,lit):
    # diamond he drops
    if T_FRZ+.05<t<22.4:
        a=T_FRZ+.05; u=clamp((t-a)/.75); p=np.array([1.6-.20*u,0,-2.62-.55*(1-(1-u)**2)]); y=bounce(t,a,.52); s_=1.
        if t>22.1: k=ei(t,22.1,22.4); sx,sz=steve.xz(t); p=p*(1-k)+np.array([sx,0,sz])*k; y+=.9*k; s_=1-.6*k
        rest=ss(t,a+.7,a+1.2); bob=.06+.05*math.sin(t*3)*rest; F.add(IT['dia'],Tr(p[0],y+.20*rest+bob*rest+.12,p[2])@Ry((t-a)*(6-4.4*rest))@Rx(1.4*(1-rest)*math.sin((t-a)*9))@Sc(.46*s_),lit(p[0],.5,p[2])); en.shadow_quad(F,p[0],.016,p[2],.17,.36)
    # honeycomb out of the hive
    for j,(a,b,own) in enumerate(((T_CUT+.02,33.2,0),(T_SH2-.02,37.35,1))):
        for i in range(3):
            if not(a<t<b): continue
            u=t-a-.04*i; 
            if u<0: continue
            q1=(12.95-.35*i,0,1.35-.95*i) if own==0 else (13.05-.25*i,0,1.1-.6*i); k=clamp(u/.62); p=fly((13.85,2.45,.5),q1,.55,k); rest=ss(u,.62,.9); s_=.42
            if own==1 and u>.36: k2=ei(u,.36+.05*i,.60+.05*i); sx,sz=steve.xz(t); p=p*(1-k2)+np.array([sx,1.0,sz])*k2; s_=.42*(1-.7*k2)
            if own==1 and u>.62+.05*i: continue
            F.add(IT['comb'],Tr(p[0],p[1]+.22*max(rest,0)+.14,p[2])@Ry(u*(7-4*rest)+i)@Sc(s_),lit(p[0],p[1]+.5,p[2])); 
            if own==0: en.shadow_quad(F,p[0],.016,p[2],.17,.34)
    if 43.3<t<45.8:
        for (a,T,k,dx,dz,h_,r_) in DUMP:
            u=(t-a)/T
            if 0<u<1: sx,sz=steve.xz(t); p=fly((sx+dx*.35,1.25,sz-.45),(.5+dx*.5,.72,2.5+dz*.45),h_,u); F.add(IT[k],Tr(*p)@Ry(t*8+r_)@Rz(t*5+r_)@Sc(.40),lit(p[0],p[1],p[2]))
    for i,a in SDROP:
        u=(t-a+.06)/.20
        if 0<u<1: x_=WX[i]+.5; p=fly((x_,1.15,-7.1),(x_,.62,-8.5),.35,u); F.add(IT[['iron','gold','coal','red','dia'][i]],Tr(*p)@Ry(t*9)@Sc(.38),lit(*p))
    if 41.0<t<43.0: pass
    # poppy passing between them
    if T_FLW<=t<T_HEAD:
        u=lin(t,T_FLW,T_FLW+.22); v=ss(t,T_FLW+.30,T_HEAD); gx,gz=gold.xz(t); a=np.array([1.98,1.15,.18]); b=np.array([gx,.72,gz+.42]); c=np.array([gx,1.55,gz]); p=(a*(1-u)+b*u)*(1-v)+c*v; F.add(POP,Tr(p[0],p[1]-.12,p[2])@Sc(.66),lit(*p),kind='flat')
def draw_chests(F,t,lit):
    for i,x in enumerate(WX):
        o=opening(OPW[i],t); q=lit(x+.5,.9,-7.6); CN.draw(F,x,0,-9,q,o)
        full=t>104; its=list(CONT[i]); 
        if t>54.05: its=[['iron'],['gold'],['coal'],['red'],['dia']][i]
        if o>.08 and its:
            k=its[0]; n=9 if full else 3; r_=random.Random(i*7+1)
            for j in range(n):
                a=(j%3-1)*.24+(r_.random()-.5)*.08; b=((j//3)%3-1)*.22+(r_.random()-.5)*.08 if n>3 else (r_.random()-.5)*.25; y=.50+.10*(j%2)+(.13*(j//3) if full else 0)+(.10*o if full else 0); F.add(IT[k],Tr(x+.5+a,y,-8.5+b)@Ry(r_.random()*6.28)@Rx(-.9+r_.random()*.5)@Sc(.34),q)
    o=opening(OPC,t); v=0
    if t<16.5: v=2
    CC.draw(F,0,0,2,lit(.5,.9,3.4),o,v=v,sq=(1+.05*bump(t,2.2,2.45),1-.05*bump(t,2.2,2.45)))
    if o>.08:
        r_=random.Random(3)
        for j in range(7): F.add(IT[['iron','gold','dia','red','coal','cop','em'][j]],Tr(.5+(r_.random()-.5)*.55,.52+.05*(j%3),2.5+(r_.random()-.5)*.5)@Ry(r_.random()*6.28)@Rx(-1.+r_.random()*.6)@Sc(.32),lit(.5,.9,3.4))
def draw_misc(F,t,lit):
    p,x,y,z=w.DOOR[0]; o=ss(t,9.95,10.12)*(1-ss(t,11.3,11.5)); q=lit(x+1.3,y+.8,z+.5)
    for p,x,y,z in w.DOOR: F.add(p,Tr(x,y,z)@Tr(.094,0,.094)@Ry(-R(90)*o)@Tr(-.094,0,-.094),q,kind='blk')
    if t>=T_CF:
        s_=pop(t,T_CF,.22); q=lit(13.4,.4,.5); F.add(CF0[int(t*6)%len(CF0)],Tr(14.5,0,.5)@Sc(s_),q,kind='blk')
        if t>T_CF+.08: F.add(CF1[int(t*10)%len(CF1)],Tr(14.5,0,.5)@Sc(s_*ss(t,T_CF+.08,T_CF+.3)+.001),(1,1,1),kind='flat')
    for i in range(5):
        if t<21.2+.35*i or 85.5<t<104.6+.4*i: continue
        p=bee_pos(i,t); d=bee_pos(i,t+.03)-bee_pos(i,t-.03); h=math.atan2(d[0],d[2]); mad=T_CUT+.2+.05*i<t<34.6+.12*i; BE.draw(F,p[0],p[1],p[2],h,lit(*p),t,kind='bee_angry' if mad else 'bee_nectar' if i%2 else 'bee',pitch=.12+(.25 if mad else 0),scale=.62,seed=i*1.3)
        en.shadow_quad(F,p[0],.02,p[2],.2,.22)
def draw_all(F,t,lit):
    draw_chests(F,t,lit);draw_lock(F,t,lit);draw_misc(F,t,lit);draw_items(F,t,lit);draw_gold(F,t,lit);draw_steve(F,t,lit);draw_b(F,t,lit);draw_ig(F,t,lit);draw_z(F,t,lit);draw_chick(F,t,lit)

# sparkle where the flower really lands (rod tip at that instant)
def rodtip(t):
    F=Frame(); keep={}; o=CO.draw
    def dr(F_,*a,**k): 
        hm=o(F_,*a,**k); r=k.get('rodr',(0,0)); keep['m']=hm@Tr(0,-5,0)@Rz(r[1])@Rx(r[0])@Tr(0,5,0); return hm
    CO.draw=dr; draw_gold(F,t,lambda *a:np.ones(3)); CO.draw=o; return (keep['m']@np.array([0,-15,0,1.]))[:3]
burst(T_HEAD,tuple(rodtip(T_HEAD+.02)),10,GLOW,(1.,.82,.42),sp=1.0,up_=.5,life=.34,size=.15,g=.4,emi=90,drag=1.)
burst(T_HEAD+.30,tuple(rodtip(T_HEAD+.32)),20,GLOW,(1.,.82,.42),sp=1.25,up_=.8,life=.8,size=.17,g=.8,emi=90,drag=1.)
