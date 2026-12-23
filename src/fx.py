import numpy as np,math
from mc import *
from mc import _f,_u
import world as w
# ---------------------------------------------------------------- time helpers
def lin(t,a,b): return clamp((t-a)/(b-a)) if b>a else float(t>=a)
def ss(t,a,b): x=lin(t,a,b); return x*x*(3-2*x)
def s5(t,a,b): x=lin(t,a,b); return x*x*x*(x*(6*x-15)+10)
def eo(t,a,b,p=3): return 1-(1-lin(t,a,b))**p
def ei(t,a,b,p=2): return lin(t,a,b)**p
def eb(t,a,b,s=1.9): x=lin(t,a,b)-1; return x*x*((s+1)*x+s)+1
def bump(t,a,b): x=lin(t,a,b); return math.sin(math.pi*x)
def bump2(t,a,b): return bump(t,a,b)**2
def ring(t,t0,f,d): return math.exp(-d*(t-t0))*math.sin(2*math.pi*f*(t-t0)) if t>t0 else 0.
def kf(t,ks,e=ss):
    if t<=ks[0][0]: return ks[0][1]
    for (a,v),(b,u) in zip(ks,ks[1:]):
        if t<=b: k=e(t,a,b); return v+(u-v)*k
    return ks[-1][1]
FPSI=240
def gauss(x,sig):
    s=sig*FPSI; r=int(s*3.2)+1; k=np.exp(-.5*(np.arange(-r,r+1)/s)**2); k/=k.sum(); p=np.pad(x,(r,r),mode='edge'); return np.convolve(p,k,'valid')
class Track:
    """waypoints [(t,x,z)], faces [(t0,t1,heading|(x,z)|callable)]"""
    def __init__(s,wp,faces=(),T=118.,sm=.10,smh=.075,stride=2.36,vref=4.3,y=None,h0=0.,jump=()):
        s.n=int(T*FPSI)+1; tt=np.arange(s.n)/FPSI; a=np.array([(q[0],q[1],q[2]) for q in wp],float); X=np.interp(tt,a[:,0],a[:,1]);Z=np.interp(tt,a[:,0],a[:,2]); s.X=gauss(X,sm);s.Z=gauss(Z,sm)
        for tj in jump:   # teleports (off camera): no smoothing across
            i=int(tj*FPSI); r=int(.5*FPSI); s.X[i-r:i+r]=X[i-r:i+r]; s.Z[i-r:i+r]=Z[i-r:i+r]
        vx=np.gradient(s.X)*FPSI;vz=np.gradient(s.Z)*FPSI; 
        for tj in jump: i=int(tj*FPSI); vx[i-3:i+4]=0;vz[i-3:i+4]=0
        s.V=np.hypot(vx,vz); s.vx,s.vz=vx,vz; s.D=np.cumsum(s.V)/FPSI; s.A=gauss(np.clip(s.V/vref,0,1.15),.05); s.k=2*math.pi/stride; s._H=None; s.faces=faces; s.h0=h0; s.smh=smh
    @property
    def H(s):
        if s._H is None:
            h=np.empty(s.n); last=s.h0; hv=np.arctan2(s.vx,s.vz)
            for i in range(s.n):
                if s.V[i]>.22: last=hv[i]
                h[i]=last
            for f in s.faces:
                i0,i1=int(f[0]*FPSI),min(s.n,int(f[1]*FPSI)); g=f[2]
                for i in range(i0,i1):
                    if callable(g): p=g(i/FPSI); h[i]=math.atan2(p[0]-s.X[i],p[1]-s.Z[i])
                    elif isinstance(g,tuple): h[i]=math.atan2(g[0]-s.X[i],g[1]-s.Z[i])
                    else: h[i]=g
            s._H=gauss(np.unwrap(h),s.smh)
        return s._H
    def at(s,t):
        f=clamp(t*FPSI,0,s.n-1.001); i=int(f);q=f-i; g=lambda A:A[i]*(1-q)+A[i+1]*q
        return g(s.X),g(s.Z),g(s.H),g(s.D)*s.k,g(s.A)
    def xz(s,t):
        f=clamp(t*FPSI,0,s.n-1.001); i=int(f);q=f-i; return s.X[i]*(1-q)+s.X[i+1]*q,s.Z[i]*(1-q)+s.Z[i+1]*q
def pchip(ts,vs,q):
    from scipy.interpolate import PchipInterpolator; return PchipInterpolator(ts,vs)(np.clip(q,ts[0],ts[-1]))
# ---------------------------------------------------------------- particles: closed form, deterministic
class Particles:
    def __init__(s): s.G=[]
    def add(s,t0,p,v,life,size,tx,col=(1,1,1),g=0.,drag=0.,floor=None,emi=0,blend=0,alpha=1.,uv=None,shrink=True,fade=False,grow=0.,wob=0.,seq=True):
        n=len(t0); b=lambda x,k=1:np.broadcast_to(np.asarray(x,float),(n,k) if k>1 else (n,)).copy()
        s.G.append(dict(t0=np.asarray(t0,float),p=b(p,3),v=b(v,3),life=b(life),size=b(size),tx=[tx] if isinstance(tx,int) else tx,col=b(col,3),g=g,drag=drag,floor=floor,emi=emi,blend=blend,alpha=alpha,uv=uv,shrink=shrink,fade=fade,grow=grow,wob=wob,seq=seq,a=float(np.min(t0)),b=float(np.max(np.asarray(t0)+b(life))),ph=np.random.default_rng(int(abs(np.sum(t0)*1000))%99991).random(n)*6.28))
    def draw(s,F,t,cam,lit):
        for q in s.G:
            if t<q['a'] or t>q['b']: continue
            a=t-q['t0']; m=(a>=0)&(a<q['life']); 
            if not m.any(): continue
            a=a[m];L_=q['life'][m]; d=q['drag']; k=(1-np.exp(-d*a))/d if d>0 else a; P=q['p'][m]+q['v'][m]*k[:,None]; P[:,1]+=-.5*q['g']*a*a
            if q['wob']: P[:,0]+=np.sin(a*3.1+q['ph'][m])*q['wob']*np.minimum(1,a);P[:,2]+=np.cos(a*2.7+q['ph'][m]*1.7)*q['wob']*np.minimum(1,a)
            r=a/L_; sz=q['size'][m]*(np.clip((1-r)*3,0,1) if q['shrink'] else 1)*(1+q['grow']*r)
            if q['floor'] is not None: P[:,1]=np.maximum(P[:,1],q['floor']+sz*.5)
            n=len(a); R_=cam.r[None]*sz[:,None]*.5;U_=cam.u[None]*sz[:,None]*.5; V=np.empty((n,4,8),F32); V[:,0,:3]=P-R_+U_;V[:,1,:3]=P-R_-U_;V[:,2,:3]=P+R_-U_;V[:,3,:3]=P+R_+U_
            tx=q['tx']; ti=np.minimum((r*len(tx)).astype(int),len(tx)-1) if q['seq'] else (q['ph'][m]*997).astype(int)%len(tx); T_=np.array(tx)[ti]; W_=np.array([TS[x][0] for x in T_],float)
            if q['uv'] is not None: u=q['uv'][m]; V[:,0,3:5]=u[:,[0,1]];V[:,1,3:5]=u[:,[0,3]];V[:,2,3:5]=u[:,[2,3]];V[:,3,3:5]=u[:,[2,1]]
            else: V[:,0,3:5]=0;V[:,1,3]=0;V[:,1,4]=W_;V[:,2,3]=W_;V[:,2,4]=W_;V[:,3,3]=W_;V[:,3,4]=0
            c=q['col'][m]*(1 if q['emi'] else lit(*P.mean(0))); V[:,:,5:]=c[:,None]; I=np.empty((n,2),np.int32); I[:,0]=T_;I[:,1]=DS|(q['blend']); A=np.zeros((n,6),F32); A[:,0]=q['alpha']*(np.clip((1-r)*2.2,0,1)*np.clip(a*8,0,1) if q['fade'] else 1); A[:,1]=q['emi']; F.raw(V,I,A,bool(q['blend']))
PT=lambda n:tex('particle/'+n)
# ---------------------------------------------------------------- sky objects / water / clouds
class Sky:
    def __init__(s):
        r=np.random.default_rng(3); n=1300; v=r.normal(size=(n,3)); v/=np.linalg.norm(v,axis=1,keepdims=True); s.sv=v; s.ss=.0011+.0016*r.random(n)**3; s.sb=.45+.55*r.random(n); s.white=add_img('white',Image.new('RGBA',(2,2),(255,255,255,255)))
        sun=Image.open(ROOT+'tex/env/sun.png').convert('RGBA'); s.sun=add_img('sunq',sun,0); mo=Image.open(ROOT+'tex/env/moon_phases.png').convert('RGBA').crop((0,0,32,32)); s.moon=add_img('moonq',mo,0)
        c=np.array(Image.open(ROOT+'tex/env/clouds.png').convert('RGBA'))[:,:,3]>128; s.cl=c; s.wf=[add_img(f'water@{k}',im,0) for k,im in enumerate(s._wf())]; s.WV,s.WD=w.water_quads()
    def _wf(s):
        im=Image.open(ROOT+'tex/block/water_still.png').convert('RGBA'); return [im.crop((0,k*16,16,k*16+16)) for k in range(im.height//16)]
    def clouds(s,F,t,e,cam,drift):
        c=12.; hy=74.; R_=17; ox=drift/c; i0=math.floor(cam.pos[0]/c-ox); k0=math.floor(cam.pos[2]/c); ii=np.arange(i0-R_,i0+R_+1);kk=np.arange(k0-R_,k0+R_+1); I,K=np.meshgrid(ii,kk,indexing='ij'); C=s.cl[(I+31)%256,(K+77)%256]; X_=(I+ox)*c;Z_=K*c
        ca=math.cos(e['angle']*2*math.pi); q=clamp(ca*2+.5); col=np.array([q*.9+.1,q*.9+.1,q*.85+.15])*255; sr=e['sunrise']; col=col*(1-sr*.35)+np.array(e['sunc'])*255*sr*.35
        base=(np.asarray(e['sky'])*.5+np.asarray(e['fog'])*.5)
        def push(m,corn,sh):
            i,k=np.nonzero(m)
            if not len(i): return
            n=len(i);V=np.zeros((n,4,8),F32); x=X_[i,k];z=Z_[i,k]
            for a,(dx,dy,dz) in enumerate(corn): V[:,a,0]=x+dx*c;V[:,a,1]=hy+dy*4;V[:,a,2]=z+dz*c
            d=np.hypot(x+6-cam.pos[0],z+6-cam.pos[2]); f=np.clip(1-(d-60)/135,0,1)[:,None]*.80*(.30+.70*q); cc=(base[None]*(1-f)+col[None]*sh*f)/255; ok=(f[:,0]>.02); V[:,:,5:]=cc[:,None]; V[:,:,3:5]=.5; Ii=np.zeros((n,2),np.int32);Ii[:,0]=s.white;Ii[:,1]=NOFOG|DS;A=np.zeros((n,6),F32);A[:,0]=1; F.raw(V[ok],Ii[ok],A[ok])
        below=cam.pos[1]<hy
        push(C,((0,0,1),(0,0,0),(1,0,0),(1,0,1)) if below else ((0,1,0),(0,1,1),(1,1,1),(1,1,0)),.86 if below else 1.)
        P=np.pad(s.cl,0); g=lambda a,b:s.cl[(I+31+a)%256,(K+77+b)%256]
        push(C&~g(1,0)&(X_+c<cam.pos[0]),((1,1,1),(1,0,1),(1,0,0),(1,1,0)),.93);push(C&~g(-1,0)&(X_>cam.pos[0]),((0,1,0),(0,0,0),(0,0,1),(0,1,1)),.93)
        push(C&~g(0,1)&(Z_+c<cam.pos[2]),((0,1,1),(0,0,1),(1,0,1),(1,1,1)),.97);push(C&~g(0,-1)&(Z_>cam.pos[2]),((1,1,0),(1,0,0),(0,0,0),(0,1,0)),.97)
    def celestial(s,F,e,cam):
        D=850.; sd=np.array(e['sun'],float); sd=sd*1.; tilt=Rx(R(14))[:3,:3]; sd=tilt@sd
        def quad(dir,half,tx,a,col=(1,1,1)):
            ax=nrm(np.cross(dir,(0,0,1)) if abs(dir[2])<.9 else np.cross(dir,(1,0,0))); ay=np.cross(dir,ax); c=cam.pos+dir*D; h=half*D; V=np.zeros((1,4,8),F32); V[0,:,:3]=[c-ax*h+ay*h,c-ax*h-ay*h,c+ax*h-ay*h,c+ax*h+ay*h]; W_,H_=TS[tx]; V[0,:,3:5]=[(0,0),(0,H_),(W_,H_),(W_,0)]; V[0,:,5:]=col; I=np.array([[tx,DS|NOFOG|ADD]],np.int32);A=np.zeros((1,6),F32);A[0,0]=a;A[0,1]=60*a; F.raw(V,I,A,True); F.bd[-1]=np.array([cam.pos+dir*D])
        if sd[1]>-.35: quad(sd,.30,s.sun,1.)
        md=e.get('moon'); md=-sd if md is None else nrm(md)
        if md[1]>-.35: quad(md,.20,s.moon,.95)
        b=e['stars']
        if b>.01:
            an=e['angle']*2*math.pi; Rm=(tilt@Rz(an)[:3,:3]); v=s.sv@Rm.T; m=v[:,1]>-.05; v=v[m]; r_=np.cross(v,(0.,1,0)); r_/=np.linalg.norm(r_,axis=1,keepdims=True)+1e-9; u=np.cross(r_,v); h=(s.ss[m]*D)[:,None]; c=cam.pos+v*D; n=len(v); V=np.zeros((n,4,8),F32); V[:,0,:3]=c-r_*h+u*h;V[:,1,:3]=c-r_*h-u*h;V[:,2,:3]=c+r_*h-u*h;V[:,3,:3]=c+r_*h+u*h; V[:,:,5:]=(s.sb[m]*min(1,b*2.2))[:,None,None]; V[:,:,3:5]=1.; I=np.zeros((n,2),np.int32);I[:,0]=s.white;I[:,1]=DS|NOFOG|ADD; A=np.zeros((n,6),F32);A[:,0]=1; F.raw(V,I,A,True); F.bd[-1]=c
    def water(s,F,t,lp,cam):
        V=s.WV.copy(); lv=np.zeros((1,4),F32); lv[0,0]=1; o=np.empty((1,3),F32); L.lightmap(_f(lp),_f(lv),_f(o),1); k=1-.09*s.WD; V[:,:,5:]=(np.array(w.WATER)*o[0])[None,None]*k[:,None,None]*1.25; n=len(V); I=np.empty((n,2),np.int32); I[:,0]=s.wf[int(t*10)%len(s.wf)]; I[:,1]=BLEND|DS; A=np.zeros((n,6),F32); A[:,0]=1.06; F.raw(V,I,A,True); F.bd[-1]=np.repeat(np.array([[cam.pos[0],cam.pos[1],cam.pos[2]+900.]]),n,0)
