import ctypes,os,math,numpy as np
from PIL import Image
import sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/'
_LIB='librast.dylib' if sys.platform=='darwin' else 'librast.so'
L=ctypes.CDLL(os.path.join(ROOT,'src',_LIB))
F32=np.float32; fp=ctypes.POINTER(ctypes.c_float); ip=ctypes.POINTER(ctypes.c_int); up=ctypes.POINTER(ctypes.c_uint8)
def _f(a): return a.ctypes.data_as(fp)
def _i(a): return a.ctypes.data_as(ip)
def _u(a): return a.ctypes.data_as(up)
DS,NOFOG,ADD,BLEND=1,2,4,8
# ---------------------------------------------------------------- textures
_T={}; TS={}
def add_img(name,im,cut=1):
    a=np.array(im.convert('RGBA'),np.uint8).copy(); h,w=a.shape[:2]
    i=L.tex_add(_u(np.ascontiguousarray(a)),w,h,cut); _T[name]=i; TS[i]=(w,h); return i
def tex(name,cut=1):
    if name in _T: return _T[name]
    return add_img(name,Image.open(ROOT+'tex/'+name+'.png'),cut)
def frames(name,cut=1):
    im=Image.open(ROOT+'tex/'+name+'.png').convert('RGBA'); n=im.height//im.width
    return [add_img(f'{name}@{k}',im.crop((0,k*im.width,im.width,(k+1)*im.width)),cut) for k in range(n)]
def B(n): return tex('block/'+n)
# ---------------------------------------------------------------- matrices (column vectors)
def I4(): return np.eye(4)
def Tr(x,y,z): m=np.eye(4); m[:3,3]=(x,y,z); return m
def Sc(x,y=None,z=None):
    if y is None:y=z=x
    return np.diag([x,y,z,1.])
def Rx(a): c,s=math.cos(a),math.sin(a); return np.array([[1,0,0,0],[0,c,-s,0],[0,s,c,0],[0,0,0,1.]])
def Ry(a): c,s=math.cos(a),math.sin(a); return np.array([[c,0,s,0],[0,1,0,0],[-s,0,c,0],[0,0,0,1.]])
def Rz(a): c,s=math.cos(a),math.sin(a); return np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1.]])
def pose(x,y,z,rx=0,ry=0,rz=0): return Tr(x,y,z)@Rz(rz)@Ry(ry)@Rx(rx)
R=math.radians
# ---------------------------------------------------------------- mesh container
class M:
    def __init__(s): s.p=[];s.uv=[];s.n=[];s.t=[];s.f=[];s.g=[];s.c=[]
    def q(s,p,uv,n,t,f=0,g=0,c=(1,1,1)): s.p.append(p);s.uv.append(uv);s.n.append(n);s.t.append(t);s.f.append(f);s.g.append(g);s.c.append(c)
    def ext(s,o,m=None):
        for p,uv,n,t,f,g,c in zip(o.p,o.uv,o.n,o.t,o.f,o.g,o.c):
            if m is not None:
                p=[tuple((m[:3,:3]@np.array(a)+m[:3,3])) for a in p]; n=tuple(m[:3,:3]@np.array(n))
            s.q(p,uv,n,t,f,g,c)
        return s
    def bake(s):
        return Part(np.array(s.p,np.float64).reshape(-1,4,3),np.array(s.uv,F32).reshape(-1,4,2),np.array(s.n,np.float64).reshape(-1,3),np.array(s.t,np.int32),np.array(s.f,np.int32),np.array(s.g,F32),np.array(s.c,F32).reshape(-1,3))
class Part:
    __slots__=('p','uv','n','t','f','g','c','k')
    def __init__(s,p,uv,n,t,f,g,c): s.p,s.uv,s.n,s.t,s.f,s.g,s.c,s.k=p,uv,n,t,f,g,c,len(t)
    def retex(s,a,b): t=s.t.copy(); t[t==a]=b; return Part(s.p,s.uv,s.n,t,s.f,s.g,s.c)
def join(ps): return Part(*[np.concatenate([getattr(p,k) for p in ps]) for k in('p','uv','n','t','f','g','c')])
def xform(p,m):
    n=p.n@m[:3,:3].T; l=np.linalg.norm(n,axis=1,keepdims=True); return Part(p.p@m[:3,:3].T+m[:3,3],p.uv,n/np.maximum(l,1e-9),p.t,p.f,p.g,p.c)
# ---------------------------------------------------------------- block element (0..16 space -> 0..1)
NV={'u':(0,1,0),'d':(0,-1,0),'n':(0,0,-1),'s':(0,0,1),'w':(-1,0,0),'e':(1,0,0)}
def el(m,f,t,tx,uv=None,faces='udnswe',c=(1,1,1),g=0,fl=0,rot=None,uvrot={}):
    x0,y0,z0=f;x1,y1,z1=t; uv=uv or {}
    P={'u':((x0,y1,z0),(x0,y1,z1),(x1,y1,z1),(x1,y1,z0)),'d':((x0,y0,z1),(x0,y0,z0),(x1,y0,z0),(x1,y0,z1)),
       'n':((x1,y1,z0),(x1,y0,z0),(x0,y0,z0),(x0,y1,z0)),'s':((x0,y1,z1),(x0,y0,z1),(x1,y0,z1),(x1,y1,z1)),
       'w':((x0,y1,z0),(x0,y0,z0),(x0,y0,z1),(x0,y1,z1)),'e':((x1,y1,z1),(x1,y0,z1),(x1,y0,z0),(x1,y1,z0))}
    D={'d':(x0,16-z1,x1,16-z0),'u':(x0,z0,x1,z1),'n':(16-x1,16-y1,16-x0,16-y0),'s':(x0,16-y1,x1,16-y0),'w':(z0,16-y1,z1,16-y0),'e':(16-z1,16-y1,16-z0,16-y0)}
    for k in faces:
        tid=tx[k] if isinstance(tx,dict) else tx
        if tid is None: continue
        a,b,cc,d=uv.get(k,D[k]); q=[(a,b),(a,d),(cc,d),(cc,b)]
        r=uvrot.get(k,0)//90
        if r: q=q[-r:]+q[:-r]
        p=P[k]; n=NV[k]
        if rot:
            o,ax,ang=rot; Q=Tr(*o)@{'x':Rx,'y':Ry,'z':Rz}[ax](R(ang))@Tr(-o[0],-o[1],-o[2]); p=[tuple((Q@np.array([*v,1]))[:3]) for v in p]; n=tuple(Q[:3,:3]@np.array(n))
        m.q([(v[0]/16,v[1]/16,v[2]/16) for v in p],q,n,tid,fl,g,c)
    return m
def cross(m,t,c=(1,1,1),g=0,h=16,uv=(0,0,16,16),s=.8,off=(0,0,0)):
    a,b=s,16-s; ox,oy,oz=off
    for (x0,z0,x1,z1) in ((a,a,b,b),(a,b,b,a)):
        p=[(x0,h,z0),(x0,0,z0),(x1,0,z1),(x1,h,z1)]
        m.q([((x+ox)/16,(y+oy)/16,(z+oz)/16) for x,y,z in p],[(uv[0],uv[1]),(uv[0],uv[3]),(uv[2],uv[3]),(uv[2],uv[1])],(0,1,0),t,DS,g,c)
    return m
# ---------------------------------------------------------------- entity cube, exact vanilla ModelPart.Cube layout
def cube(m,o,s,uvo,t,inf=0,mirror=False,fl=0,g=0,c=(1,1,1),tw=64,th=64,faces='DUWNES'):
    x0,y0,z0=o; dx,dy,dz=s; x1,y1,z1=x0+dx+inf,y0+dy+inf,z0+dz+inf; x0-=inf;y0-=inf;z0-=inf
    if mirror:x0,x1=x1,x0
    v1,v2,v3,v4=(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0); v5,v6,v7,v8=(x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)
    u,v=uvo; f4,f5,f6,f7,f8,f9=u,u+dz,u+dz+dx,u+dz+dx+dx,u+dz+dx+dz,u+dz+dx+dz+dx; f10,f11,f12=v,v+dz,v+dz+dy
    P={'D':((v6,v5,v1,v2),(f5,f10,f6,f11),(0,-1,0)),'U':((v3,v4,v8,v7),(f6,f11,f7,f10),(0,1,0)),'W':((v1,v5,v8,v4),(f4,f11,f5,f12),(-1,0,0)),
       'N':((v2,v1,v4,v3),(f5,f11,f6,f12),(0,0,-1)),'E':((v6,v2,v3,v7),(f6,f11,f8,f12),(1,0,0)),'S':((v5,v6,v7,v8),(f8,f11,f9,f12),(0,0,1))}
    sx,sy=TS[t][0]/tw,TS[t][1]/th
    for k in faces:
        p,(a,b,cc,d),n=P[k]; q=[(cc,b),(a,b),(a,d),(cc,d)]
        if mirror: p=p[::-1]; q=q[::-1]; n=(-n[0],n[1],n[2])
        if (dx==0 and k in 'DUNS') or (dy==0 and k in 'WNES') or (dz==0 and k in 'DUWE'): continue
        m.q(list(p),[(a_*sx,b_*sy) for a_,b_ in q],n,t,fl,g,c)
    return m
# ---------------------------------------------------------------- extruded item (1/16 units, centred at 8,8,8)
_IT={}
def item(name,g=0):
    k=(name,g)
    if k in _IT: return _IT[k]
    t=tex(name); im=np.array(Image.open(ROOT+'tex/'+name+'.png').convert('RGBA')); a=im[:,:,3]>25; n=a.shape[0]; s=16/n; m=M(); z0,z1=7.5,8.5
    m.q([(0,16,z1),(0,0,z1),(16,0,z1),(16,16,z1)],[(0,0),(0,n),(n,n),(n,0)],(0,0,1),t,0,g)
    m.q([(16,16,z0),(16,0,z0),(0,0,z0),(0,16,z0)],[(n,0),(n,n),(0,n),(0,0)],(0,0,-1),t,0,g)
    for y in range(n):
        for x in range(n):
            if not a[y,x]: continue
            X0,X1,Y1,Y0=x*s,(x+1)*s,16-y*s,16-(y+1)*s; uv=[(x+.1,y+.1),(x+.1,y+.9),(x+.9,y+.9),(x+.9,y+.1)]
            if x==0 or not a[y,x-1]: m.q([(X0,Y1,z0),(X0,Y0,z0),(X0,Y0,z1),(X0,Y1,z1)],uv,(-1,0,0),t,0,g)
            if x==n-1 or not a[y,x+1]: m.q([(X1,Y1,z1),(X1,Y0,z1),(X1,Y0,z0),(X1,Y1,z0)],uv,(1,0,0),t,0,g)
            if y==0 or not a[y-1,x]: m.q([(X0,Y1,z0),(X0,Y1,z1),(X1,Y1,z1),(X1,Y1,z0)],uv,(0,1,0),t,0,g)
            if y==n-1 or not a[y+1,x]: m.q([(X0,Y0,z1),(X0,Y0,z0),(X1,Y0,z0),(X1,Y0,z1)],uv,(0,-1,0),t,0,g)
    _IT[k]=xform(m.bake(),Sc(1/16)@Tr(-8,-8,-8)); return _IT[k]
# ---------------------------------------------------------------- frame
def nrm(v): v=np.asarray(v,float); return v/np.linalg.norm(v)
L0=nrm((.2,1,-.7)); L1=nrm((-.2,1,.7))
def shade_ent(n): return np.minimum(1,.4+.6*(np.maximum(0,n@L0)+np.maximum(0,n@L1)))
def shade_blk(n): return n[:,0]**2*.6+n[:,2]**2*.8+np.where(n[:,1]>0,1.,.5)*n[:,1]**2
class Frame:
    def __init__(s): s.v=[];s.i=[];s.a=[];s.bv=[];s.bi=[];s.ba=[];s.bd=[]
    def add(s,p,m,light=(1,1,1),kind='ent',alpha=1.,ov=None,tint=(1,1,1),blend=0,glow=None,key=None):
        P=p.p@m[:3,:3].T+m[:3,3]; n=p.n@m[:3,:3].T; n=n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-9)
        sh=shade_ent(n) if kind=='ent' else shade_blk(n) if kind=='blk' else np.ones(p.k)
        em=p.g>0; col=np.where(em[:,None],1.,sh[:,None]*np.asarray(light)[None])*p.c*np.asarray(tint)[None]
        V=np.empty((p.k,4,8),F32); V[:,:,:3]=P; V[:,:,3:5]=p.uv; V[:,:,5:]=col[:,None,:]
        I=np.empty((p.k,2),np.int32); I[:,0]=p.t; I[:,1]=p.f|blend
        A=np.zeros((p.k,6),F32); A[:,0]=alpha; A[:,1]=p.g if glow is None else glow
        if ov is not None: A[:,2:]=ov
        if np.linalg.det(m[:3,:3])<0: V=V[:,::-1]
        if blend: s.bv.append(V);s.bi.append(I);s.ba.append(A);s.bd.append(P.mean(1) if key is None else np.repeat(np.asarray(key,float)[None],p.k,0))
        else: s.v.append(V);s.i.append(I);s.a.append(A)
    def raw(s,V,I,A,blend=False):
        if len(V)==0: return
        if blend: s.bv.append(V);s.bi.append(I);s.ba.append(A);s.bd.append(V[:,:,:3].mean(1).astype(float))
        else: s.v.append(V);s.i.append(I);s.a.append(A)
    def draw_opaque(s):
        if s.v:
            V=np.ascontiguousarray(np.concatenate(s.v));I=np.ascontiguousarray(np.concatenate(s.i));A=np.ascontiguousarray(np.concatenate(s.a)); L.quads(_f(V),_i(I),_f(A),len(V))
    def draw_blend(s,cam):
        if s.bv:
            V=np.concatenate(s.bv);I=np.concatenate(s.bi);A=np.concatenate(s.ba);D=np.concatenate(s.bd); o=np.argsort(-((D-cam)**2).sum(1),kind='stable'); V=np.ascontiguousarray(V[o]);I=np.ascontiguousarray(I[o]);A=np.ascontiguousarray(A[o]); L.quads(_f(V),_i(I),_f(A),len(V))
# ---------------------------------------------------------------- camera
class Cam:
    def __init__(s,pos,yaw,pitch,fov,roll=0,asp=720/1280):
        # yaw: heading, 0=+z(south), 90deg=+x(east); pitch>0 looks down
        f=np.array([math.sin(yaw)*math.cos(pitch),-math.sin(pitch),math.cos(yaw)*math.cos(pitch)]); r=np.cross(f,(0,1,0)); r/=np.linalg.norm(r); u=np.cross(r,f)
        if roll: c,q=math.cos(roll),math.sin(roll); r,u=r*c+u*q,u*c-r*q
        s.pos=np.asarray(pos,float);s.f=f;s.r=r;s.u=u;s.fy=1/math.tan(fov/2);s.fx=s.fy/asp
    def arr(s): return np.array([*s.pos,*s.r,*s.u,*s.f,s.fx,s.fy],F32)
    def proj(s,p,W,H):
        d=np.asarray(p,float)-s.pos; w=d@s.f
        if w<.05: return None
        return ((d@s.r)*s.fx/w*.5+.5)*W,(.5-(d@s.u)*s.fy/w*.5)*H,w
# ---------------------------------------------------------------- sky / light, vanilla curves
def tod_angle(ticks):
    f=(ticks/24000-.25)%1; g=.5-math.cos(f*math.pi)/2; return (f*2+g)/3
def clamp(x,a=0.,b=1.): return max(a,min(b,x))
SKYC=np.array([124,165,255.]); FOGC=np.array([190,214,255.])
def env(ticks,storm=0.):
    a=tod_angle(ticks); c=math.cos(a*2*math.pi)
    dark=(1-clamp(1-(c*2+.2)))*.8+.2; dark*=1-storm*.45
    k=clamp(c*2+.5); sky=SKYC*k*(1-storm*.55)+np.array([3,4,9.])*(1-k); fg=FOGC*np.array([k*.94+.06,k*.94+.06,k*.91+.09])*(1-storm*.55)
    sr=0.;sc=(1,.6,.3)
    if -.4<=c<=.4: q=c/.4*.5+.5; l=1-(1-math.sin(q*math.pi))*.99; sr=l*l; sc=(q*.3+.7,q*q*.7+.2,.2)
    st=clamp(1-(c*2+.25)); st=st*st*.5*(1-storm)
    sun=(-math.sin(a*2*math.pi),math.cos(a*2*math.pi),0.)
    f1=dark*.95+.05; sv=np.array([dark,dark,1.])*.65+.35
    return dict(angle=a,dark=dark,f1=f1,sv=sv,sky=sky,fog=fg,sunrise=sr,sunc=sc,stars=st,sun=sun)
def lparams(e,fa=1.,fb=0.,fc=0.,gain=1.45,gamma=.92,flash=0.): return np.array([e['f1'],*e['sv'],gain,gamma,fa,fb,fc,flash],F32)
