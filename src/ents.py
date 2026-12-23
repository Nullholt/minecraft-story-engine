from mc import *
import math
PX=1/16
FLIP=np.diag([-1,-1,1,1.])
def mk(boxes,t,**k):
    m=M()
    for b in boxes: cube(m,b[0],b[1],b[2],t,inf=b[3] if len(b)>3 else 0,mirror=b[4] if len(b)>4 else False,**k)
    return m.bake()
def E(n): return tex('entity/'+n)
def head(h): return Ry(h+math.pi)          # model faces -z; heading h: 0=+z, pi/2=+x
def root(x,y,z,h,scale=1.,feet=24.): return Tr(x,y,z)@head(h)@Sc(scale*PX)@Tr(0,feet,0)@FLIP
class Anim: pass
# ------------------------------------------------------------------ humanoid
class Humanoid:
    def __init__(s,t,overlay=True,zombie=False):
        s.t=t; k=dict(tw=64,th=64)
        s.head=mk([((-4,-8,-4),(8,8,8),(0,0))]+([((-4,-8,-4),(8,8,8),(32,0),.5)] if overlay else []),t,**k)
        s.body=mk([((-4,0,-2),(8,12,4),(16,16))]+([((-4,0,-2),(8,12,4),(16,32),.25)] if overlay and not zombie else []),t,**k)
        s.ra=mk([((-3,-2,-2),(4,12,4),(40,16))]+([((-3,-2,-2),(4,12,4),(40,32),.25)] if overlay and not zombie else []),t,**k)
        s.la=mk([((-1,-2,-2),(4,12,4),(40,16) if zombie else (32,48),0,zombie)]+([((-1,-2,-2),(4,12,4),(48,48),.25)] if overlay and not zombie else []),t,**k)
        s.rl=mk([((-2,0,-2),(4,12,4),(0,16))]+([((-2,0,-2),(4,12,4),(0,32),.25)] if overlay and not zombie else []),t,**k)
        s.ll=mk([((-2,0,-2),(4,12,4),(0,16) if zombie else (16,48),0,zombie)]+([((-2,0,-2),(4,12,4),(0,48),.25)] if overlay and not zombie else []),t,**k)
    def draw(s,F,x,y,z,h,light,ph=0,amp=0,hy=0,hp=0,ra=None,la=None,crouch=0,ov=None,held=None,hold='tool',lean=0,roll=0,sit=0,swing=0,age=0,scale=.9375,spin=None,heldscale=1.,hr=0,rl=None,ll=None,bob=True):
        R0=root(x,y,z,h,scale)
        if spin is not None: R0=Tr(x,y,z)@head(h)@Tr(0,.9,0)@spin@Tr(0,-.9,0)@Sc(scale*PX)@Tr(0,24,0)@FLIP
        b=abs(math.cos(ph))*amp*.9 if bob else 0
        R0=R0@Tr(0,-b,0)
        if lean or roll: R0=R0@Tr(0,24,0)@Rz(roll)@Rx(lean)@Tr(0,-24,0)
        c=math.cos(ph); 
        la_=min(amp,1.)*1.18+max(0,amp-1)*.4; arx=-c*la_*.95; alx=c*la_*.95; rlx=c*la_; llx=-c*la_
        bz=math.cos(age*1.8)*.05+.05; bx=math.sin(age*1.34)*.05
        by=math.sin(math.sqrt(max(0,swing))*2*math.pi)*.2 if swing>0 else 0
        rA=[arx+bx,0,bz]; lA=[alx-bx,0,-bz]
        if held is not None and ra is None: rA[0]=rA[0]*.5-math.pi/10
        if ra is not None: rA=list(ra)
        if la is not None: lA=list(la)
        if swing>0:
            f1=1-(1-swing)**4; f2=math.sin(f1*math.pi); f3=math.sin(swing*math.pi)*.55; rA[0]-=f2*1.2+f3*.75; rA[1]+=by*2; rA[2]+=math.sin(swing*math.pi)*-.4
        cr=crouch; bodyrot=.5*cr; by0=3.2*cr
        T=R0
        BM=T@pose(0,by0,0,bodyrot,by,0); F.add(s.body,BM,light,ov=ov)
        F.add(s.head,T@pose(0,4.2*cr,0,hp,hy,hr),light,ov=ov)
        px=-math.cos(by)*5; pz=math.sin(by)*5
        RA=T@pose(px,2+3.2*cr,pz,rA[0]+.4*cr,rA[1],rA[2]); F.add(s.ra,RA,light,ov=ov)
        LA=T@pose(math.cos(by)*5,2+3.2*cr,-math.sin(by)*5,lA[0]+.4*cr,lA[1],lA[2]); F.add(s.la,LA,light,ov=ov)
        lz=4*cr; ly=12-(.2*cr if cr else 0)
        if rl is None: rl=(rlx,0,.005)
        if ll is None: ll=(llx,0,-.005)
        F.add(s.rl,T@pose(-1.9,ly,lz,*rl),light,ov=ov); F.add(s.ll,T@pose(1.9,ly,lz,*ll),light,ov=ov)
        if held is not None:
            q=RA@Rx(-math.pi/2)@Ry(math.pi)@Tr(1,2,-10)
            if hold=='tool': q=q@Tr(0,4,.5)@Rx(0)@Ry(R(-90))@Rz(R(55))@Sc(16*.85*heldscale)
            elif hold=='item': q=q@Tr(0,3,1)@Sc(16*.55*heldscale)
            elif hold=='block': q=q@Tr(0,2.5,0)@Rx(R(75))@Ry(R(45))@Sc(16*.375*heldscale)
            F.add(held,q,light)
        return RA
# ------------------------------------------------------------------ copper golem
GST=['','_exposed','_weathered','_oxidized']
class Copper:
    def __init__(s):
        k=dict(tw=64,th=64); s.tx=[E('copper_golem'+g) for g in GST]; s.ey=[E('copper_golem_eyes'+g) for g in GST]; t=s.tx[0]
        s.body=mk([((-4,-6,-3),(8,6,6),(0,15))],t,**k); s.head=mk([((-4,-5,-5),(8,5,10),(0,0),.015),((-1,-2,-6),(2,3,2),(56,0))],t,**k); s.rod=mk([((-1,-9,-1),(2,4,2),(37,8),-.015),((-2,-13,-2),(4,4,4),(37,0),-.015)],t,**k)
        s.ra=mk([((-3,-1,-2),(3,10,4),(36,16))],t,**k); s.la=mk([((0,-1,-2),(3,10,4),(50,16))],t,**k); s.rl=mk([((-4,0,-2),(4,5,4),(0,27))],t,**k); s.ll=mk([((0,0,-2),(4,5,4),(16,27))],t,**k)
        s.eyes=mk([((-4,-5,-5),(8,5,10),(0,0),.03)],s.ey[0],g=95,**k)
        s.P={}
        for i in range(4): s.P[i]={n:getattr(s,n).retex(t,s.tx[i]) for n in('body','head','rod','ra','la','rl','ll')}; s.P[i]['eyes']=s.eyes.retex(s.ey[0],s.ey[i])
    def draw(s,F,x,y,z,h,light,stage=0,ph=0,amp=0,hy=0,hp=0,hr=0,ra=None,la=None,rl=None,ll=None,held=None,heldscale=.5,eyes=1.,ov=None,bodyrot=(0,0,0),body=(0,0,0),spin=0,scale=1.,sq=(1,1),rodr=(0,0),flower=None,roll=0,heldoff=(0,0,0),pitch=0):
        P=s.P[stage]; c=math.cos(ph); sn=math.sin(ph)
        T=Tr(x,y,z)@head(h)@Rz(roll)@Rx(pitch)@Sc(scale*PX*sq[0],scale*PX*sq[1],scale*PX*sq[0])@Tr(0,24,0)@FLIP@Tr(0,24,0)
        bobb=abs(sn)*amp*.7
        if rl is None: rl=(c*.95*amp,0,0)
        if ll is None: ll=(-c*.95*amp,0,0)
        F.add(P['rl'],T@pose(0,-5,0,*rl),light,ov=ov); F.add(P['ll'],T@pose(0,-5,0,*ll),light,ov=ov)
        BM=T@pose(body[0],-5-bobb+body[1],body[2],bodyrot[0],bodyrot[1],bodyrot[2]+sn*.085*amp); F.add(P['body'],BM,light,ov=ov)
        if ra is None: ra=(-c*.8*amp,0,.03)
        if la is None: la=(c*.8*amp,0,-.03)
        F.add(P['ra'],BM@pose(-4,-6,0,*ra),light,ov=ov); F.add(P['la'],BM@pose(4,-6,0,*la),light,ov=ov)
        HM=BM@pose(0,-6,0,hp,hy+spin,hr-sn*.06*amp); F.add(P['head'],HM,light,ov=ov); RM=HM@Tr(0,-5,0)@Rz(rodr[1])@Rx(rodr[0])@Tr(0,5,0); F.add(P['rod'],RM,light,ov=ov)
        if eyes>.02: F.add(P['eyes'],HM,light,tint=(eyes,)*3 if eyes<1 else (1,1,1),glow=95*eyes)
        if held is not None: F.add(held,BM@Tr(0+heldoff[0],-3.2+heldoff[1],-7.6+heldoff[2])@Rx(R(-10))@FLIP@Sc(16*heldscale),light)
        if flower is not None: F.add(flower,RM@Tr(0,-13,0)@FLIP@Sc(16),light,kind='flat')
        return HM
POSES=dict( # statue poses: standing 1, sitting 2, running 3, star 4
 stand=dict(ra=(0,0,.02),la=(0,0,-.02),rl=(0,0,0),ll=(0,0,0)),
 sit=dict(ra=(-.55,0,.12),la=(-.55,0,-.12),rl=(-1.45,.12,0),ll=(-1.45,-.12,0),body=(0,3.6,1.2),bodyrot=(-.06,0,0),hp=.08),
 run=dict(ra=(.95,0,.05),la=(-1.1,0,-.05),rl=(-.95,0,0),ll=(.95,0,0),body=(0,-.4,-.6),bodyrot=(.16,.12,-.06),hp=-.1,hy=.06),
 star=dict(ra=(0,0,2.25),la=(0,0,-2.25),rl=(0,0,.42),ll=(0,0,-.42),body=(0,-.2,0),hp=-.14))
# ------------------------------------------------------------------ iron golem
def tri(a,b): return (abs(a%b-b*.5)-b*.25)/(b*.25)
class Iron:
    def __init__(s):
        t=E('iron_golem'); k=dict(tw=128,th=128); s.head=mk([((-4,-12,-5.5),(8,10,8),(0,0)),((-1,-5,-7.5),(2,4,2),(24,0))],t,**k); s.body=mk([((-9,-2,-6),(18,12,11),(0,40)),((-4.5,10,-3),(9,5,6),(0,70),.5)],t,**k)
        s.ra=mk([((-13,-2.5,-3),(4,30,6),(60,21))],t,**k); s.la=mk([((9,-2.5,-3),(4,30,6),(60,58))],t,**k); s.rl=mk([((-3.5,-3,-3),(6,16,5),(37,0))],t,**k); s.ll=mk([((-3.5,-3,-3),(6,16,5),(60,0),0,True)],t,**k)
        s.poppy=None
    def draw(s,F,x,y,z,h,light,dist=0,amp=0,hy=0,hp=0,ra=None,la=None,ov=None,flower=None,scale=1.,sq=(1,1),sway=True,lean=0):
        w=dist*4.0; T=Tr(x,y,z)@head(h)@Rz(R(6.5)*tri(w+6,13)*amp*.6 if sway else 0)@Rx(lean)@Sc(scale*PX*sq[0],scale*PX*sq[1],scale*PX*sq[0])@Tr(0,24,0)@FLIP
        lx=-1.5*tri(w,13)*amp*.62
        F.add(s.rl,T@pose(-4,11,0,lx,0,0),light,ov=ov);F.add(s.ll,T@pose(5,11,0,-lx,0,0),light,ov=ov);F.add(s.body,T@pose(0,-7,0),light,ov=ov);F.add(s.head,T@pose(0,-7,-2,hp,hy,0),light,ov=ov)
        if ra is None: ra=((-.2+1.5*tri(w,13))*amp*.6,0,0)
        if la is None: la=((-.2-1.5*tri(w,13))*amp*.6,0,0)
        RA=T@pose(0,-7,0,*ra); F.add(s.ra,RA,light,ov=ov);F.add(s.la,T@pose(0,-7,0,*la),light,ov=ov)
        if flower is not None:
            q=RA@Tr(-11,28.5,-1.5)@Rx(R(90))@FLIP@Sc(16*.8)@Tr(0,-.1,0); F.add(flower,q,light,kind='flat')
        return RA
# ------------------------------------------------------------------ bee
class Bee:
    def __init__(s):
        k=dict(tw=64,th=64); s.V={}
        for nm in('bee','bee_nectar','bee_angry'):
            t=E(nm); s.V[nm]=dict(body=mk([((-3.5,-4,-5),(7,7,10),(0,0))],t,**k),ant=mk([((1.5,-2,-3),(1,2,3),(2,0)),((-2.5,-2,-3),(1,2,3),(2,3))],t,**k),
              rw=mk([((-9,0,0),(9,0,6),(0,18))],t,fl=DS,**k),lw=mk([((0,0,0),(9,0,6),(0,18),0,True)],t,fl=DS,**k),l1=mk([((-5,0,0),(7,2,0),(26,1))],t,fl=DS,**k),l2=mk([((-5,0,0),(7,2,0),(26,3))],t,fl=DS,**k),l3=mk([((-5,0,0),(7,2,0),(26,5))],t,fl=DS,**k),st=mk([((0,-1,5),(0,1,2),(26,7))],t,fl=DS,**k))
    def draw(s,F,x,y,z,h,light,t,kind='bee',pitch=0,roll=0,scale=1.,seed=0):
        V=s.V[kind]; T=Tr(x,y,z)@head(h)@Rz(roll)@Rx(pitch)@Sc(scale*PX)@FLIP; f=math.cos((t+seed)*47)*math.pi*.17
        F.add(V['body'],T,light);F.add(V['st'],T,light);F.add(V['ant'],T@pose(0,-2,-5,.05*math.sin(t*9+seed),0,0),light)
        F.add(V['rw'],T@pose(-1.5,-4,-3,0,-.2618,f),light);F.add(V['lw'],T@pose(1.5,-4,-3,0,.2618,-f),light)
        lg=math.pi/4+.12*math.sin(t*4+seed)
        for l,zz in(('l1',-2),('l2',0),('l3',2)): F.add(V[l],T@pose(1.5,3,zz,lg,0,0),light)
# ------------------------------------------------------------------ chest (vanilla, y-up, no flip)
class Chest:
    def __init__(s,names=('chest_normal',)):
        s.V=[]
        for n in names:
            t=E(n); b=mk([((1,0,1),(14,10,14),(0,19))],t); l=mk([((1,0,0),(14,5,14),(0,0))],t); k=mk([((7,-2,14),(2,4,1),(0,0))],t); s.V.append((b,l,k))
    def draw(s,F,x,y,z,light,open_=0,face=0,v=0,scale=1.,sq=(1,1),ov=None):
        # x,z = cell min corner; face radians about centre, 0=front +z
        T=Tr(x+.5,y,z+.5)@Ry(face)@Sc(scale*sq[0],scale*sq[1],scale*sq[0])@Tr(-.5,0,-.5)@Sc(PX); b,l,k=s.V[v]; F.add(b,T,light,ov=ov); o=1-(1-open_)**3; Lm=T@Tr(0,9,1)@Rx(-o*math.pi/2*.92); F.add(l,Lm,light,ov=ov); F.add(k,Lm,light,ov=ov)
# ------------------------------------------------------------------ blocks as parts
def cubepart(t,g=0):
    m=M(); el(m,(0,0,0),(16,16,16),{k:(B(v) if isinstance(v,str) else v) for k,v in t.items()} if isinstance(t,dict) else B(t),g=g); return xform(m.bake(),Tr(-.5,0,-.5))
def crosspart(t,c=(1,1,1),h=16):
    m=M(); cross(m,B(t),c=c,h=h); return xform(m.bake(),Tr(-.5,0,-.5))
def campfire_parts():
    lg,ll=B('campfire_log'),frames('block/campfire_log_lit'); fr=frames('block/campfire_fire'); base=[]
    for lt in ll:
        m=M()
        def E_(f,t,fa): 
            for k,(tx,uv,rt) in fa.items(): el(m,f,t,tx,uv={k:uv},faces=k,uvrot={k:rt},g=26 if tx==lt else 0)
        E_((1,0,0),(5,4,16),dict(n=(lg,(0,4,4,8),0),e=(lt,(0,1,16,5),0),s=(lg,(0,4,4,8),0),w=(lt,(16,0,0,4),0),u=(lg,(0,0,16,4),90),d=(lg,(0,0,16,4),90)))
        E_((0,3,11),(16,7,15),dict(n=(lt,(16,0,0,4),0),e=(lg,(0,4,4,8),0),s=(lg,(0,0,16,4),0),w=(lg,(0,4,4,8),0),u=(lg,(0,0,16,4),180),d=(lt,(0,0,16,4),0)))
        E_((11,0,0),(15,4,16),dict(n=(lg,(0,4,4,8),0),e=(lt,(0,0,16,4),0),s=(lg,(0,4,4,8),0),w=(lt,(16,1,0,5),0),u=(lg,(0,0,16,4),90),d=(lg,(0,0,16,4),90)))
        E_((0,3,1),(16,7,5),dict(n=(lg,(0,0,16,4),0),e=(lg,(0,4,4,8),0),s=(lt,(16,0,0,4),0),w=(lg,(0,4,4,8),0),u=(lg,(0,0,16,4),180),d=(lt,(0,0,16,4),0)))
        E_((5,0,0),(11,1,16),dict(n=(lt,(0,15,6,16),0),s=(lt,(10,15,16,16),0),u=(lt,(0,8,16,14),90)))
        base.append(xform(m.bake(),Tr(-.5,0,-.5)))
    fires=[]
    for f in fr:
        m=M(); el(m,(.8,1,8),(15.2,17,8),f,faces='ns',uv=dict(n=(0,0,16,16),s=(0,0,16,16)),rot=((8,8,8),'y',45),g=120); el(m,(8,1,.8),(8,17,15.2),f,faces='we',uv=dict(w=(0,0,16,16),e=(0,0,16,16)),rot=((8,8,8),'y',45),g=120); fires.append(xform(m.bake(),Tr(-.5,0,-.5)))
    return base,fires
def iron_door():
    P=[]
    for t in('iron_door_bottom','iron_door_top'):
        m=M(); el(m,(0,0,0),(3,16,16),B(t),uv=dict(w=(0,0,16,16),e=(16,0,0,16),n=(3,0,0,16),s=(0,0,3,16),u=(13,0,16,16),d=(13,0,16,16))); P.append(m.bake())
    return P
def comparator(on):
    m=M(); s=B('smooth_stone'); top=B('comparator_on' if on else 'comparator'); el(m,(0,0,0),(16,2,16),dict(u=top,d=s,n=s,s=s,w=s,e=s)); tt=B('redstone_torch' if on else 'redstone_torch_off')
    for (x,z,y1) in ((4,11,7),(10,11,7),(7,2,5)): el(m,(x,2,z),(x+2,y1,z+2),tt,uv=dict(n=(7,6,9,6+y1-2),s=(7,6,9,6+y1-2),w=(7,6,9,6+y1-2),e=(7,6,9,6+y1-2),u=(7,6,9,8)),faces='unswe',g=60 if on and z>5 else 0)
    return xform(m.bake(),Tr(-.5,0,-.5))
def dust(p):
    m=M(); f=p/15 if p else 0; c=(.30,0,0) if p==0 else (min(1,.72+.07*p),.03+.012*p,.01); g=0 if p==0 else 40+18*p
    el(m,(0,.25,0),(16,.25,16),B('redstone_dust_line1'),faces='u',c=c,g=g,uvrot=dict(u=90)) ; el(m,(0,.27,0),(16,.27,16),B('redstone_dust_dot'),faces='u',c=c,g=g); return xform(m.bake(),Tr(-.5,0,-.5))
def shadow_quad(F,x,y,z,r,a=.42):
    global _SH
    try: _SH
    except NameError:
        n=64; yy,xx=np.mgrid[0:n,0:n]; d=np.hypot(xx-31.5,yy-31.5)/31.5; al=np.clip((1-d)*7,0,1)*255; im=np.zeros((n,n,4),np.uint8); im[:,:,3]=al; _SH=add_img('blob',Image.fromarray(im),0)
    V=np.zeros((1,4,8),F32); V[0,:,:3]=[(x-r,y,z-r),(x-r,y,z+r),(x+r,y,z+r),(x+r,y,z-r)]; V[0,:,3:5]=[(0,0),(0,64),(64,64),(64,0)]; I=np.array([[_SH,BLEND]],np.int32); A=np.zeros((1,6),F32); A[0,0]=a; F.raw(V,I,A,True)
