"""full mix: voice, official game sounds placed in the scene, synthesised accents, ambience, original score"""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,math,random,subprocess,os
from cam import *            # brings show (SFX list, tracks, key times) and camera()
from scipy import signal
import soundfile as sf
import score
SR=48000; DUR=END; N=int(DUR*SR); MC=ROOT+'audio/mc/'; g_=np.random.default_rng(11); r_=random.Random(4); TAU=2*math.pi
def T_(d): return np.arange(int(d*SR))/SR
def ns(d,ch=1): x=g_.standard_normal((int(d*SR),ch)); return x[:,0] if ch==1 else x
def lp(x,f,o=2): return signal.sosfilt(signal.butter(o,f,'low',fs=SR,output='sos'),x,axis=0)
def hp(x,f,o=2): return signal.sosfilt(signal.butter(o,f,'high',fs=SR,output='sos'),x,axis=0)
def bp(x,a,b,o=2): return signal.sosfilt(signal.butter(o,[a,b],'band',fs=SR,output='sos'),x,axis=0)
def nz(x,p=1.): return x*(p/(np.abs(x).max()+1e-9))
def st2(x): return np.repeat(x[:,None],2,1) if x.ndim==1 else x
def fade(x,a=.002,b=.02): x=x.copy(); i=max(1,int(a*SR)); j=max(1,int(b*SR)); w1=np.linspace(0,1,i);w2=np.linspace(1,0,j); x[:i]=(x[:i].T*w1).T; x[-j:]=(x[-j:].T*w2).T; return x
def sweep(x,f0,f1,q=1.2,c=1.,mid=None):
    """time varying band pass, 128 sample blocks with state"""
    B_=128; y=np.zeros_like(x); z=np.zeros((1,2)); n=len(x)
    for i in range(0,n,B_):
        u=(i/n)**c; f=(f0*(f1/f0)**u) if mid is None else (f0*(mid/f0)**(u*2) if u<.5 else mid*(f1/mid)**(u*2-1)); f=min(f,18000); b,a=signal.iirpeak(f,q,fs=SR); sos=signal.tf2sos(b,a); y[i:i+B_],z=signal.sosfilt(sos,x[i:i+B_],zi=z)
    return y
def pitch(x,p):
    if abs(p-1)<1e-3: return x
    i=np.arange(0,len(x)-1,p); return np.stack([np.interp(i,np.arange(len(x)),x[:,c]) for c in range(x.shape[1])],1)
def trim(x,th=.004):
    k=np.nonzero(np.abs(x).max(1)>th*np.abs(x).max())[0]; return x[max(0,k[0]-48):k[-1]+480]
_c={}
def mc(f):
    if f not in _c: x,_=sf.read(MC+f+('.wav' if os.path.exists(MC+f+'.wav') else '.flac'),dtype='float32'); _c[f]=nz(trim(st2(x)),.5)
    return _c[f]
# ------------------------------------------------------------------ synthesised accents
def boom(d=1.5,f0=105,f1=35,k=3.0): t=T_(d); f=f1+(f0-f1)*np.exp(-t*15); x=np.sin(TAU*np.cumsum(f)/SR)*np.exp(-t*k); x+=.55*nz(lp(ns(d),170))*np.exp(-t*20); return fade(np.tanh(x*1.7),.002,.25)
def whoosh(d,f0,f1,mid=None,pk=.45,q=.9):
    t=T_(d)/d; e=np.where(t<pk,(t/pk)**1.8,((1-t)/(1-pk))**1.5); L_=sweep(ns(d),f0,f1,q,1,mid); R_=sweep(ns(d),f0*1.06,f1*1.05,q,1,mid*1.05 if mid else None); m=.5*(L_+R_); return fade(np.stack([.6*L_+.4*m,.6*R_+.4*m],1)*e[:,None])
def tick(f=165): t=T_(.22); return np.sin(TAU*np.cumsum(f*(.62+.38*np.exp(-t*40)))/SR)*np.exp(-t*26)+.10*np.sin(TAU*620*t)*np.exp(-t*90)
def metal(fs,d,k,seed=0): t=T_(d); r=np.random.default_rng(seed); x=sum(a*np.sin(TAU*f*t+r.random()*6)*np.exp(-t*k*(1+f/6000)) for f,a in fs); return x
def groan(d,f0,f1,seed=0,asp=.3):
    r=np.random.default_rng(seed); n=int(d*SR); u=np.arange(n)/n; j=np.interp(np.arange(n),np.linspace(0,n,int(d*26)+2),r.standard_normal(int(d*26)+2)); f=(f0+(f1-f0)*u)*(1+.07*j); ph=np.cumsum(f)/SR; x=2*(ph%1)-1; x=np.sign(x)*np.abs(x)**2.2; x*=1+.35*np.sin(TAU*31*u*d+j)            # rough
    x=x*.8+asp*r.standard_normal(n)*(.4+.6*(ph%1)); y=0
    for (a,b,q,g) in ((430,330,5,1.),(900,720,7,.55),(2300,2100,9,.16)): y=y+g*sweep(x,a,b,q)
    e=np.minimum(1,u/.12)**1.4*np.minimum(1,(1-u)/.35)**1.2; return fade(np.tanh(nz(lp(y,3400))*2.0)*e)
def punch(d=.32,f=150,body=1.,crack=1.): t=T_(d); x=body*np.sin(TAU*np.cumsum(45+(f-45)*np.exp(-t*30))/SR)*np.exp(-t*15); x+=crack*nz(bp(ns(d),700,3600))*np.exp(-t*62)*.8+.3*nz(lp(ns(d),500))*np.exp(-t*28); return fade(np.tanh(x*1.5),.0008,.05)
def chirp(f0,f1,d,vib=0): t=T_(d); u=t/d; f=f0*(f1/f0)**u*(1+vib*np.sin(TAU*32*t)); return np.sin(TAU*np.cumsum(f)/SR)*np.sin(np.pi*u)**.7
def birds(d,rate=1.1,seed=1):
    r=random.Random(seed); y=np.zeros((int(d*SR),2)); t=.1
    while t<d-1.2:
        k=r.choice([0,1,2,3]); b=r.uniform(2700,4600); pan=r.uniform(-.8,.8); q=[]
        if k==0: q=[(i*.13,chirp(b*1.15,b*.88,.09)) for i in range(r.randint(2,5))]
        elif k==1: q=[(0,chirp(b*.8,b*1.2,.16)),(.2,chirp(b*1.2,b*.9,.22,.02))]
        elif k==2: q=[(i*.075,chirp(b*1.3,b*1.05,.05)) for i in range(r.randint(5,9))]
        else: q=[(0,chirp(b,b*1.02,.24,.05)),(.32,chirp(b*.84,b*.80,.3,.02))]
        g=r.uniform(.25,1)
        for o,x in q: i=int((t+o)*SR); m=min(len(x),len(y)-i); y[i:i+m]+=g*x[:m,None]*np.array([math.sqrt((1-pan)/2),math.sqrt((1+pan)/2)])
        t+=r.expovariate(rate)+.25
    return y
SY={}
def syn(name,p):
    k=name
    if k in SY: return SY[k]
    if k=='boom': x=boom()
    elif k=='whoosh_in': x=whoosh(1.35,3600,260,None,.18,.7)
    elif k=='whoosh': x=whoosh(.75,350,500,2300,.42)
    elif k=='whoosh_up': x=whoosh(1.15,260,5200,None,.55,.8)
    elif k=='whoosh_out': x=whoosh(1.9,380,3300,None,.6,.7)
    elif k=='swing': x=whoosh(.22,900,1500,3000,.5)
    elif k=='tick': x=st2(nz(tick()))
    elif k=='riser': 
        d=1.5; t=T_(d); u=t/d; x=st2(nz(sweep(ns(d),300,5200,1.,1.2))*u**2.2*.8+sum(np.sin(TAU*np.cumsum(f*(1+.5*u*u))/SR) for f in(110,165.6,221))*u**2*.16); x=fade(x,.01,.03)
    elif k=='timelapse':
        d=2.0; t=T_(d); u=t/d; am=.55+.45*np.sin(TAU*np.cumsum(5+16*u*u)/SR); x=whoosh(d,300,1400,3600,.75,.8)*am[:,None]
    elif k=='morning': x=birds(4.2,3.2,8)*np.minimum(1,T_(4.2)/.6)[:,None]*np.minimum(1,(4.2-T_(4.2))/1.2)[:,None]
    elif k in('chime','chime_soft'): x=np.zeros((100,2))+1e-6
    elif k=='creak': x=pitch(mc('block/copper/step2'),.46)+0; y=pitch(mc('mob/coppergolem/oxidized/spin1'),.62); m=max(len(x),len(y)); z=np.zeros((m,2)); z[:len(x)]+=x*.7; z[:len(y)]+=y*.8; x=z
    elif k=='clink': x=st2(metal([(2960,1),(4710,.6),(6240,.4),(8100,.2)],.5,16,3))
    elif k=='door': x=np.zeros((int(.7*SR),2)); a=pitch(mc('dig/wood1'),1.15); x[:len(a)]+=a[:len(x)]; t=T_(.34); q=nz(bp(signal.sawtooth(TAU*np.cumsum(170+70*t/.34+9*np.sin(TAU*24*t))/SR),600,2400))*np.hanning(len(t)); i=int(.05*SR); x[i:i+len(q)]+=.10*q[:,None]
    elif k=='hurt': x=st2(punch(.26,190,.9,1.1))
    elif k=='smack': x=st2(np.concatenate([punch(.45,170,1.2,1.3),np.zeros(10)])); m=st2(metal([(410,1),(655,.7),(1130,.45),(1870,.3),(2660,.2)],.45,11,5))*.35; x[:len(m)]+=m[:len(x)]
    elif k=='fire': d=.9; x=st2(nz(bp(ns(d),300,3000))*np.exp(-T_(d)*3.2)*np.minimum(1,T_(d)/.05)*.7); 
    elif k=='iron_door': x=pitch(mc('block/copper_chest/copper_chest_open1'),.66); m=pitch(mc('step/stone2'),.7)*.9; x=x.copy(); x[:len(m)]+=m[:len(x)]; h=st2(metal([(310,1),(540,.6),(870,.5),(1480,.3)],.5,9,8))*.25; x[:len(h)]+=h[:len(x)]
    elif k=='zgroan': x=st2(groan(1.15,92,74,2))
    elif k=='zdie': x=st2(groan(.85,110,58,5,.4))
    elif k=='ig_spawn': 
        d=1.6; x=st2(boom(1.6,80,30,2.2))*.9; m=st2(metal([(188,1),(301,.8),(467,.6),(742,.45),(1190,.3),(1810,.18)],1.4,4.2,9)); x[:len(m)]+=.42*m; c=pitch(mc('block/copper/break1'),.5); x[:min(len(c),len(x))]+=c[:len(x)]*.8
    elif k=='ig_attack': x=whoosh(.42,500,900,2100,.55)*.6; m=pitch(mc('block/copper/break1'),.62); i=int(.10*SR); y=np.zeros((i+len(m),2)); y[:len(x)]+=x[:len(y)]; y[i:]+=m*.8; x=y
    elif k=='ig_step': a=pitch(mc('block/copper/step1'),.5)*.7; t=st2(punch(.3,95,1.,.15)); x=np.zeros((max(len(a),len(t)),2)); x[:len(a)]+=a; x[:len(t)]+=t*.55
    elif k=='ig_flower': x=pitch(mc('random/pop'),.8)
    elif k=='thud': x=st2(np.concatenate([punch(.55,120,1.4,.4),np.zeros(10)])); a=pitch(mc('dig/grass1'),.7); x[:min(len(a),len(x))]+=a[:len(x)]*.8
    elif k=='poof': d=.55; x=whoosh(d,1800,500,None,.08,.6)
    else: raise KeyError(k)
    SY[k]=nz(st2(x),.5); return SY[k]
MAP=dict(cg_get=['mob/coppergolem/no_item_get'],cg_put=['mob/coppergolem/item_drop'],cg_no=['mob/coppergolem/item_no_drop'],cg_spawn=['mob/coppergolem/spawn'],cg_hurt=['mob/coppergolem/regular/hurt1'],cg_panic=['mob/coppergolem/regular/hurt2'],
 cg_step_ox=[f'mob/coppergolem/oxidized/step{i}' for i in(1,3,5)],cg_step_reg=[f'mob/coppergolem/regular/step{i}' for i in(1,2,3,4,5)],cg_spin_ox=['mob/coppergolem/oxidized/spin1'],cg_spin_reg=['mob/coppergolem/regular/spin1','mob/coppergolem/regular/spin2'],
 oxid=['block/copper/break1'],statue=['block/copper_statue/become_statue1'],statue_hit=['block/copper_statue/hit1','block/copper_statue/hit2'],statue_place=[f'block/copper_statue/place{i}' for i in(1,2,3,4)],scrape=[f'item/axe/scrape{i}' for i in(1,2,3)],wax=['item/honeycomb/wax_on1','item/honeycomb/wax_on2'],shear=['block/beehive/shear'],
 chest_open=['block/chest/open'],chest_close=['block/chest/close1'],cchest_open=['block/copper_chest/copper_chest_open1'],cchest_close=['block/copper_chest/copper_chest_close1'],copper_place=['block/copper/step1'],iron_place=['step/stone2'],wood_place=['dig/wood1','dig/wood2'],step_grass=['step/grass1','step/grass2'],step_wood=['dig/wood2'],pop=['random/pop'],orb=['random/orb'],click=['random/click'])
CLASS=dict(boom=.88,whoosh_in=.42,whoosh=.40,whoosh_up=.55,whoosh_out=.6,swing=.30,tick=.30,riser=.6,timelapse=.55,morning=.10,creak=.42,clink=.22,door=.62,hurt=.72,fire=.4,iron_door=.80,zgroan=.34,zdie=.36,ig_spawn=.85,ig_attack=.58,ig_step=.55,ig_flower=.5,smack=.78,thud=.8,poof=.45,
 cg_get=.95,cg_put=.75,cg_no=.75,cg_spawn=.95,cg_hurt=.62,cg_panic=.5,cg_step_ox=.62,cg_step_reg=.55,cg_spin_ox=.7,cg_spin_reg=.6,oxid=.62,statue=.9,statue_hit=.85,statue_place=.80,scrape=.9,wax=.66,shear=.80,chest_open=.55,chest_close=.42,cchest_open=.62,cchest_close=.55,copper_place=.95,iron_place=.42,wood_place=.72,step_grass=.52,step_wood=.30,pop=.40,orb=.30,click=.62)
def place(buf,x,t,g=1.,pan=0.):
    i=int(round(t*SR)); 
    if i<0: x=x[-i:]; i=0
    m=min(len(x),len(buf)-i)
    if m>0: a=(pan+1)*math.pi/4; buf[i:i+m]+=x[:m]*np.array([math.cos(a),math.sin(a)])*math.sqrt(2)*g
def spatial(t,p,ref=4.8):
    c=camera(clamp(t,0,116.5)); d=np.asarray(p,float)-c.pos; r=float(np.linalg.norm(d)); x=float(d@c.r)/max(r,.5); return min(1.25,(ref/max(ref*.7,r))**.95),clamp(x*.75,-.8,.8)
def ir(d,k,lo,hi,pre=.0,seed=1):
    r=np.random.default_rng(seed); t=T_(d); x=r.standard_normal((len(t),2))*np.exp(-t*k)[:,None]; x=lp(hp(x,lo),hi); x[:int(pre*SR)]=0; return x/np.sqrt((x**2).sum(0))
def rev(x,h): return signal.fftconvolve(x,h,axes=0)[:len(x)]
def comp(x,th=-24.,ratio=3.,at=.004,rl=.09,knee=6.,mk=0.):
    e=np.abs(x).max(1); a=math.exp(-1/(SR*at)); b=math.exp(-1/(SR*rl)); D=32; q=e[:len(e)//D*D].reshape(-1,D).max(1); o=np.empty(len(q)); s=0.; a=a**D;b=b**D
    for i,v in enumerate(q): k=a if v>s else b; s=k*s+(1-k)*v; o[i]=s
    db=20*np.log10(o+1e-7); ov=db-th; gr=np.where(ov<-knee/2,0,np.where(ov>knee/2,ov*(1-1/ratio),(ov+knee/2)**2/(2*knee)*(1-1/ratio))); G=np.interp(np.arange(len(x)),np.arange(len(gr))*D+D/2,-gr); return x*(10**((G+mk)/20))[:,None],G
def limiter(x,ceil=-1.3,la=.004,rl=.06):
    up=signal.resample_poly(x,4,1,axis=0); p=np.abs(up).max(1); p=p[:len(p)//4*4].reshape(-1,4).max(1); p=np.pad(p,(0,len(x)-len(p)),mode='edge'); c=10**(ceil/20); g=np.minimum(1,c/np.maximum(p,1e-9)); w=int(la*SR); from scipy.ndimage import minimum_filter1d,uniform_filter1d
    g=minimum_filter1d(g,2*w+1); k=math.exp(-1/(SR*rl)); D=16; q=g[:len(g)//D*D].reshape(-1,D).min(1); o=np.empty(len(q)); s=1.
    for i,v in enumerate(q): s=v if v<s else (k**D)*s+(1-k**D)*v; o[i]=s
    g2=np.minimum(np.interp(np.arange(len(x)),np.arange(len(o))*D+D/2,o),g); g2=np.minimum(uniform_filter1d(g2,w),1); g2=np.minimum(g2,minimum_filter1d(g,1)); return x*uniform_filter1d(np.minimum(g2,g),w//2)[:,None]
def lufs(x): import pyloudnorm as pl; return pl.Meter(SR).integrated_loudness(x)
def shelf(x,f,db,hi=True):
    A=10**(db/40); w0=TAU*f/SR; c,s=math.cos(w0),math.sin(w0); al=s/2*math.sqrt(2); q=2*math.sqrt(A)*al; k=1 if hi else -1
    b=[A*((A+1)+k*(A-1)*c+q),-2*k*A*((A-1)+k*(A+1)*c),A*((A+1)+k*(A-1)*c-q)]; a=[(A+1)-k*(A-1)*c+q,2*k*((A-1)-k*(A+1)*c),(A+1)-k*(A-1)*c-q]; return signal.lfilter(np.array(b)/a[0],np.array(a)/a[0],x,axis=0)
def peakq(x,f,db,q=1.): A=10**(db/40); w0=TAU*f/SR; al=math.sin(w0)/(2*q); c=math.cos(w0); b=np.array([1+al*A,-2*c,1-al*A]); a=np.array([1+al/A,-2*c,1-al/A]); return signal.lfilter(b/a[0],a/a[0],x,axis=0)
def mix(out=ROOT+'audio/mix.wav',track=None):
    B={k:np.zeros((N,2)) for k in('vo','sfx','amb','mus')}
    # ---- voice
    v,_=sf.read(ROOT+'audio/vo_clean.wav'); v=st2(v)[:N]; v,_=comp(v,-15,1.8,.010,.14,10); v=limiter(v*10**((-17.6-lufs(v))/20),-4.0,.003,.05); v*=10**((-17.6-lufs(v))/20); B['vo'][:len(v)]+=v      # light touch only: no eq, no saturation
    # ---- effects
    lastk={}
    for (t,name,g,p,pan,pos) in SFX:
        soft=track is not None and t<2.62 and os.environ.get('OPEN','A')=='B'      # opening line: effects stay, the ringing golem jingle goes, the green hit is softer
        if soft and name=='cg_get': continue
        if soft: g*={'oxid':.40,'boom':.70}.get(name,1.)
        if name in('chime','chime_soft','bees_mad','bees_calm'): continue      # played by the score's bells, in key
        c=CLASS[name]; at=1.
        if pos is not None: at,pan=spatial(t,pos)
        if name in MAP:
            L_=MAP[name]; i=r_.randrange(len(L_)); 
            if len(L_)>1 and lastk.get(name)==i: i=(i+1)%len(L_)
            lastk[name]=i; x=pitch(mc(L_[i]),p)
            if name=='oxid' and not soft: y=pitch(mc('mob/coppergolem/oxidized/spin1'),1.25*p); m=max(len(x),len(y)); z=np.zeros((m,2)); z[:len(x)]+=x*.7; z[:len(y)]+=y*.9; x=z
            if name=='iron_place': m=pitch(mc('block/copper/step2'),.72*p); y=np.zeros((max(len(x),len(m)),2)); y[:len(x)]+=x; y[:len(m)]+=m*.8; x=y
            if name=='copper_place': m=pitch(mc('block/copper/break1'),.9*p); y=np.zeros((max(len(x),len(m)),2)); y[:len(x)]+=x*.8; y[:len(m)]+=m*.7; x=y
        else: x=pitch(syn(name,p),p)
        place(B['sfx'],x,t,g*c*at,pan)
    # bee swarm: loop pitched per layer, level follows the distance to the camera
    lb=mc('mob/bee/loop1'); L2=np.concatenate([lb,lb,lb,lb])
    def swarm(a,b,layers,g,fi,fo):
        n=int((b-a)*SR); y=np.zeros((n,2))
        for j,(pp,o) in enumerate(layers): x=pitch(L2,pp); o=int(o*SR); y+=x[o:o+n]*np.array([1-.4*(j%2),.6+.4*(j%2)])
        t=np.arange(n)/SR; e=np.minimum(1,t/fi)*np.minimum(1,(n/SR-t)/fo); tr=1+.35*np.sin(TAU*1.7*t)*np.sin(TAU*.6*t+1); place(B['sfx'],y*(e*tr)[:,None],a,g)
    swarm(T_CUT+.25,35.4,((1.30,.1),(1.42,1.3),(1.17,2.2)),.120,.25,1.1); swarm(26.0,T_CUT+.3,((.96,.4),),.055,1.2,.2); swarm(34.6,41.2,((.92,.7),(1.0,2.6)),.055,.9,2.6)
    # campfire crackle by distance
    a,b=T_CF+.12,116.; n=int((b-a)*SR); y=.05*nz(bp(ns((b-a)),120,900)[:n]); y=st2(y); rf=random.Random(9); t=0.
    while t<b-a-.1:
        d=rf.uniform(.004,.022); x=bp(ns(d+.01),rf.uniform(700,2500),rf.uniform(3500,9000))*np.exp(-T_(d+.01)*rf.uniform(150,500)); x=nz(x)*rf.uniform(.05,.8)**2; i=int(t*SR); m=min(len(x),n-i); y[i:i+m]+=x[:m,None]*np.array([rf.uniform(.6,1),rf.uniform(.6,1)]); t+=rf.expovariate(13)
    q=np.array([spatial(a+i*.1,(14.5,.4,.5),5.)[0] for i in range(int((b-a)/.1))]); e=np.interp(np.arange(n)/SR,np.arange(len(q))*.1,q**1.7); B['sfx'][int(a*SR):int(a*SR)+n]+=(y*e[:,None]*.17)[:N-int(a*SR)]
    # ---- ambience: crickets at night, birds by day, air
    tt=np.arange(N)/SR; ang=np.interp(tt,np.arange(0,118,.25),[env(tod(t))['f1'] for t in np.arange(0,118,.25)]); day=np.clip((ang-.40)/.45,0,1); night=np.clip(1-(ang-.22)/.35,0,1)
    cr=np.zeros((N,2)); 
    for f,rate,ph,pan,gg in ((4350,2.35,.0,-.5,1.),(4720,1.9,.7,.55,.8),(3950,2.7,.3,.1,.5)):
        e=((tt*rate+ph)%1); e=np.where(e<.42,np.sin(np.pi*e/.42),0)*(.5+.5*np.sign(np.sin(TAU*38*tt)))**1; e=lp(e,300); a_=(pan+1)*math.pi/4; cr+=gg*(np.sin(TAU*f*tt)*e)[:,None]*np.array([math.cos(a_),math.sin(a_)])
    B['amb']+=cr*night[:,None]*.0135; bd=birds(DUR,.95,2); bd=np.pad(bd,((0,max(0,N-len(bd))),(0,0)))[:N]; B['amb']+=lp(bd,7000)*day[:,None]*.017
    wd=lp(hp(ns(DUR,2),90),620); B['amb']+=nz(wd)[:N]*(.020+.012*np.sin(TAU*.07*tt)*np.sin(TAU*.031*tt+1))[:,None]
    B['amb']*=(np.minimum(1,tt/.4) if track is None else np.minimum(1,tt/.4))[:,None]
    # ---- score
    KT=dict(frz=T_FRZ,sol=T_SOL,poke=tw('poke'),hit=HIT,wake=T_WAKE,rescue=tw('rescue'),tn=T_N,cut=T_CUT,calm=T_CALM,hive=tw('hive',2),wax=tw('wax',3),sys=tw('system'),pop=T_POP,p1=T_P1,lapse=64.9,gf=T_GF,comp=T_COMP,poses=[a for a,_ in T_PZ],last=T_PZ[-1][0],door=T_DOOR,lock=tw('lock'),bop=T_BOP,tb=TB,pum=T_PUM,ig=T_IG,bodyguard=tw('bodyguard'),three=tw('three',2) if sum(r['w'].lower()=='three' for r in WORDS)>1 else 90.49,grab=tw('first',3) if False else 92.40,H=[T_H1,T_H2,T_H3],head=T_HEAD,alone=tw('alone'),
      chimes=[(t,g) for t,nm,g,*_ in SFX if nm=='chime'],soft=[(t,g) for t,nm,g,*_ in SFX if nm=='chime_soft'])
    lev={}
    if track is None:
        score.build(KT,WORDS); S_=score.render(); hall=ir(2.6,2.6,180,5200,.018,3)
        GN=dict(piano=1.15,celesta=.75,glock=.42,mbox=1.15,marimba=1.0,xylo=.62,cello=1.0,bass=.95,trem=.50,pizz=.95,harp=.80,timp=.95,str=.62,pad=.42,choir=.62,horn=.62,taiko=1.0,drums=.75); PN=dict(piano=-.05,celesta=.25,glock=.3,mbox=.0,marimba=-.25,xylo=.25,cello=.2,bass=.05,trem=-.2,pizz=.22,harp=-.35,timp=.1,str=-.12,pad=0,choir=0,horn=-.3,taiko=0,drums=.08); RV=dict(piano=.20,celesta=.35,glock=.4,mbox=.35,marimba=.2,xylo=.16,cello=.18,bass=.06,trem=.3,pizz=.2,harp=.35,timp=.25,str=.35,pad=.3,choir=.5,horn=.4,taiko=.28,drums=.08)
        dry=np.zeros((N,2)); wet=np.zeros((N,2)); lev={}
        for k,x in S_.items():
            x=np.pad(x,((0,max(0,N-len(x))),(0,0)))[:N].astype(float); 
            if k=='piano': x=lp(x,2600,1)
            if k in('str','trem','horn'): x=lp(x,3200,1)
            if k=='pad': x=lp(x,1100,2)
            if k in('harp','glock','mbox','celesta'): x=lp(x,4200,1)
            if k not in('bass','timp','taiko','drums','cello','piano','pad'): x=hp(x,120)
            a_=(PN[k]+1)*math.pi/4; y=x*np.array([math.cos(a_),math.sin(a_)])*math.sqrt(2)*GN[k]; dry+=y; wet+=y*RV[k]; lev[k]=20*np.log10(np.sqrt((y**2).mean())+1e-9)
        mus=dry+rev(wet,hall)*1.0
        # the freeze kills the music dead, the bop makes it skip a beat
        e=np.ones(N); 
        def dip(a,b,lo,fi=.03,fo=.05): nonlocal e; e=np.minimum(e,np.interp(tt,[a-fi,a,b,b+fo],[1,lo,lo,1]))
        dip(T_FRZ+.0,T_SOL-.02,.05,.05,.02); dip(T_BOP-.10,T_BOP-.02,.0,.02,.01); dip(T_BOP+.42,78.45,.10,.15,.05); dip(T_H1-.05,T_H1-.005,.1,.02,.004); dip(T_H2-.05,T_H2-.005,.1,.02,.004); dip(T_H3-.05,T_H3-.005,.1,.02,.004); mus*=e[:,None]
    else:      # a real song as the bed: from its first note, crossfaded round if it is short, and it holds its breath when he freezes
        raw=subprocess.run(['ffmpeg','-loglevel','error','-i',track,'-f','f32le','-ac','2','-ar',str(SR),'-'],stdout=subprocess.PIPE,check=True).stdout; y=np.frombuffer(raw,np.float32).reshape(-1,2).astype(float)
        k=np.nonzero(np.abs(y).max(1)>10**(-46/20)*np.abs(y).max())[0]; at_=os.environ.get('SONG_AT'); y=y[int(float(at_)*SR):] if at_ else y[max(0,k[0]-int(.05*SR)):k[-1]]; y=hp(y,70); X_=int(4*SR); w_=np.linspace(0,1,X_)[:,None]
        while len(y)<N+SR: z=y[:]; y=np.concatenate([y[:-X_],y[-X_:]*np.cos(w_*np.pi/2)+z[:X_]*np.sin(w_*np.pi/2),z[X_:]])
        mus=y[:N].copy(); e=np.interp(tt,[0,3.0,5.0,7.0,8.8,T_FRZ-.04,T_FRZ+.02,11.55,11.70,T_BOP-.08,T_BOP,T_BOP+.35,T_BOP+1.0,N/SR],[0,0,.18,.60,1,1,.04,.04,1,1,.15,.15,1,1]); mus*=e[:,None]
    # fader ride: each part of the story has a target level under the voice, applied at 65 percent so dynamics survive
    mus*=10**((-24.5-lufs(mus))/20)
    tg=np.interp(tt,[0,1.5,10.6,11.2,14.3,17.8,19.6,20.0,22.6,24,28.4,35.2,58,75.4,81.4,84.5,84.8,86.9,88,93.7,93.9,95.2,97.0,97.4,98.6,98.9,100.4,101.3,103.7,104.2,108.9,109.2,111,114.1,114.8,116.6],
      [-33,-35,-34,-38,-37,-36,-34,-31.5,-32,-35,-35,-35,-35,-36,-35,-32.5,-28,-31,-35,-33,-29,-34,-32,-27.5,-29,-34,-29,-32,-32,-34,-34,-31,-34,-33.5,-26,-24])
    kk=int(1.6*SR); ear=(lambda x:bp(x,180,5000)) if track is not None else (lambda x:x); pw=signal.fftconvolve((ear(mus)**2).mean(1),np.hanning(kk)/np.hanning(kk).sum(),'same').clip(1e-9); cur=10*np.log10(pw); ride=np.clip((tg-cur)*(.8 if track is None else .55),-14,14) if track is None else np.clip((np.interp(tt,[0,2,84,85,87,103,109,114.2,115.2,N/SR],[-34,-35,-34.5,-33,-35,-34.5,-33.5,-33.5,-28,-28])-cur)*.6,-9,9); ride=signal.fftconvolve(np.pad(ride,(kk,kk),mode='edge'),np.hanning(kk//2)/np.hanning(kk//2).sum(),'same')[kk:-kk]; mus*=(10**(ride/20))[:,None]
    if track is not None: mus*=np.interp(tt,[0,54.6,56.2,N/SR],[1.5,1.5,1,1])[:,None]      # first half is single decaying chords, lift it to match the pads
    # duck score and ambience under the voice
    env_=np.abs(B['vo']).max(1); k=int(.03*SR); env_=np.sqrt(signal.fftconvolve(env_**2,np.ones(k)/k,'same').clip(0)); on=np.clip((20*np.log10(env_+1e-6)+38)/14,0,1); at,rl=math.exp(-1/(SR*.035)),math.exp(-1/(SR*.38)); D=64; q=on[:N//D*D].reshape(-1,D).max(1); o=np.empty(len(q)); s=0
    for i,vv in enumerate(q): c=at**D if vv>s else rl**D; s=c*s+(1-c)*vv; o[i]=s
    dk=np.interp(np.arange(N),np.arange(len(o))*D,o); mus*=(10**(-4.5*dk/20))[:,None]; B['amb']*=(10**(-2.*dk/20))[:,None]
    mid=mus.copy(); mid=peakq(mid,900,-6.0,.55); mid=peakq(mid,2600,-7.0,.6); mus=mus*(1-dk[:,None])+mid*dk[:,None]     # carve a pocket for speech
    B['mus']=mus
    small=ir(.55,9,250,6000,.006,7); B['sfx']=B['sfx']+rev(B['sfx'],small)*.10
    # keep effects clear of the voice: gentle 2 dB dip only
    fx=B['sfx']; fx,_=comp(fx,-12,3,.002,.08); B['sfx']=limiter(fx*10**(-2.4/20),-9.0)
    B['mus']=B['mus']*10**(-2.4/20); B['amb']=B['amb']*10**(-2.4/20)
    if track is not None:      # park the song a fixed distance under the voice
        q=lambda x: (lambda b_: np.median([10*np.log10((b_[int(r['s']*SR):int(r['e']*SR)]**2).mean()+1e-12) for r in WORDS]))(bp(x,180,5000)); B['mus']*=10**(np.clip(q(B['vo'])-25-q(B['mus']),-14,14)/20)
    m=B['vo']+B['sfx']+B['amb']+B['mus']; m=hp(m,28); LT=-16.0
    for _ in range(3): m2=limiter(m*10**((LT-lufs(m))/20)); d=LT-lufs(m2); m=m*10**((LT-lufs(m)+d)/20)
    m2=limiter(m); 
    fi=np.ones(N); j=int(.35*SR); fi[-j:]=np.linspace(1,.0,j)**.7; m2*=fi[:,None]
    sf.write(out,m2.astype(np.float32),SR,subtype='FLOAT'); np.savez_compressed(ROOT+'audio/stems/bus.npz',**{k:v[::1].astype(np.float32) for k,v in B.items()}); return B,m2,lev
if __name__=='__main__':
    B,m,lev=mix(*( [sys.argv[2]] if len(sys.argv)>2 else []),track=sys.argv[1] if len(sys.argv)>1 else None)
    for k,x in B.items(): print(k,'LUFS %.1f peak %.1f'%(lufs(x),20*np.log10(np.abs(x).max())))
    print('MIX LUFS %.2f'%lufs(m)); 
    f=int(.5*SR); r=lambda x:20*np.log10(np.sqrt((x**2).mean())+1e-9)
    pk={}
    for (t,name,*_) in SFX:
        i=int(t*SR); w_=np.abs(B['sfx'][i:i+int(.18*SR)]).max(); pk.setdefault(name,[]).append(20*np.log10(w_+1e-9))
    print(' '.join('%s:%.0f'%(k,np.median(v)) for k,v in sorted(pk.items(),key=lambda q:-np.median(q[1]))))
    print('  t   vo   sfx   amb   mus  mix')
    for i in range(0,N-f,f*4): print('%5.1f'%(i/SR),*['%5.0f'%r(B[k][i:i+f*4]) for k in('vo','sfx','amb','mus')],'%5.0f'%r(m[i:i+f*4]))
