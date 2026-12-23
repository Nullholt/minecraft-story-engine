import sys,time,os,subprocess
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import world as w
from cam import *
from mc import _f,_u,_i
import cv2
w.EMIT_B.append((14,0,0,1.0))
for i in range(0,len(CX),12):
    c_=camera(i/FPSI); 
    if c_.pos[1]<3.2:
        for dx in range(-2,3):
            for dz in range(-2,3):
                a,b=int(math.floor(c_.pos[0]))+dx,int(math.floor(c_.pos[2]))+dz
                if math.hypot(a+.5-c_.pos[0],b+.5-c_.pos[2])<1.75: w.KEEP.add((a,b))
w.setup(); SKY=Sky()
STAT=dict(k=None)
def fogd(t): 
    return 85.,215.
def render(t,OW=720,OH=1280,SS=2,cam=None,cap=True):
    tk=tod(t); e=env(tk)
    if 88<t<102.9: e['moon']=(.05,.80,1.) ;
    c=cam or camera(t,OW/OH); f0,f1=fogd(t); fog=np.array([*e['fog'],f0,f1],F32); L.begin(OW*SS,OH*SS,_f(c.arr()),_f(fog))
    fl=1+.03*math.sin(t*9.1)+.025*math.sin(t*14.7+1); fb=(ss(t,T_CF,T_CF+.4) if t>T_CF else 0)*(.93+.05*math.sin(t*17)+.03*math.sin(t*31)); lp=lparams(e,.80*fl,.86*fb,0,gain=1.18,gamma=.86)
    key=tuple(np.round(lp,3)); L.mesh_light(w.MESH['id'],_f(lp)); L.mesh_draw(w.MESH['id'])
    def lit(x,y,z):
        l,_=w.smp(np.array([[x,y,z]],float),ao=False); o=np.empty((1,3),F32); L.lightmap(_f(lp),_f(l.astype(F32)),_f(o),1); return o[0]
    F=Frame(); draw_all(F,t,lit); P.draw(F,t,c,lit); drift=t*.7+(tk/24000)*260; SKY.clouds(F,t,e,c,drift); F.draw_opaque()
    s=np.array([*e['sky'],*e['fog'],*e['sun'],*e['sunc'],e['sunrise']*.92],F32); L.sky(_f(s)); SKY.celestial(F,e,c); SKY.water(F,t,lp,c); F.draw_blend(c.pos)
    o=np.empty((OH,OW,3),np.uint8); nt=1-clamp((e['f1']-.24)/.76); L.resolve(_u(o),OW,OH,_f(np.array([.42+.30*nt,.22],F32)))
    if cap: overlay(o,t,c)
    return o
# ---------------------------------------------------------------- captions + labels
YEL=(255,222,64);RED=(255,86,78);GRN=(96,236,104);CYA=(88,220,255);ORA=(255,158,84);WHI=(255,255,255)
CCOL={}
for k in 'nine two one three four sixteen fourth second third first'.split(): CCOL[k]=YEL
for k in 'freezes rusts rust dead zombies grabs problem fight'.split(): CCOL[k]=RED
for k in 'chests chest campfire signs door block blocks pumpkin fence gate'.split(): CCOL[k]=GRN
for k in 'diamonds signal'.split(): CCOL[k]=CYA
for k in 'copper wax honeycomb hive bees'.split(): CCOL[k]=ORA
CCOL['one#']=YEL
def sprite(txt,col,px,ss_=4):
    """outlined pixel text at fractional pixel size px, area filtered -> premultiplied RGBA float"""
    m=w.text_mask(txt); m=np.pad(m,1); o=np.zeros_like(m); 
    for dy in(-1,0,1):
        for dx in(-1,0,1): o|=np.roll(np.roll(m,dy,0),dx,1)
    H_,W_=m.shape; sc=8; big=np.repeat(np.repeat(np.dstack([m,o]).astype(np.float32),sc,0),sc,1); ow,oh=max(1,int(round(W_*px))),max(1,int(round(H_*px))); r=cv2.resize(big,(ow,oh),interpolation=cv2.INTER_AREA); M_,O_=r[:,:,0:1],r[:,:,1:2]; rgb=np.asarray(col,np.float32)[None,None]*M_; return np.dstack([rgb,O_])
def blit(o,s,cx,cy,a=1.):
    h,w_=s.shape[:2]; x0=int(round(cx-w_/2));y0=int(round(cy-h/2)); X0,Y0=max(0,x0),max(0,y0);X1,Y1=min(o.shape[1],x0+w_),min(o.shape[0],y0+h)
    if X1<=X0 or Y1<=Y0: return
    q=s[Y0-y0:Y1-y0,X0-x0:X1-x0]; d=o[Y0:Y1,X0:X1].astype(np.float32); o[Y0:Y1,X0:X1]=np.clip(d*(1-q[:,:,3:]*a)+q[:,:,:3]*a+.5,0,255).astype(np.uint8)
CAPS=[]
for i,r in enumerate(WORDS):
    e_=WORDS[i+1]['s'] if i+1<len(WORDS) else r['e']+.5; CAPS.append((r['s']-.03,min(e_-.03,r['e']+.45),r['w'].lower()))
def capcol(i,wd):
    if wd=='one' and i>0 and CAPS[i-1][2] in('just','that\'s','each','this','little','last','of'): 
        return WHI if CAPS[i-1][2] in('this','little','last') else YEL if CAPS[i-1][2]=='just' else WHI
    if wd=='second' and CAPS[i+1][2]=='golem': return WHI
    if wd in('first','second','third') and CAPS[i+1][2]!='one': return WHI
    return CCOL.get(wd,WHI)
# labels: t0,t1,text,anchor fn,colour,size
LB=[]
def lab(t0,t1,txt,p,col=YEL,sz=1.,typ=.040): LB.append((t0,t1,txt,p,col,sz,typ))
def gtop(dy=1.95): return lambda t:(gold.xz(t)[0],dy,gold.xz(t)[1])
for k in range(9,0,-1): lab(T_N+(9-k),T_N+(10-k),f'{k} s',gtop(1.98),YEL if k>3 else RED,1.12,0)
for i,t in enumerate(HIT): lab(t,t+.55 if i<3 else t+.62,str(i+1),lambda t_,t=t:(1.6,1.95+.35*(t_-t),-2.0),YEL,1.25,0)
lab(tw('rescue')-.04,23.0,'the rescue',(1.9,2.35,-1.9)); lab(tw('hive',2)-.04,38.0,'the hive',(14.0,3.45,.5)); lab(tw('wax',3)-.04,42.4,'the wax',(9.9,2.30,-.35))
lab(tw('sixteen'),tw('sixteen')+1.25,'x16',lambda t:(gold.xz(t)[0],1.95,gold.xz(t)[1]),YEL,1.,0); lab(48.05,48.7,'?',lambda t:(gold.xz(t)[0],1.98,gold.xz(t)[1]),WHI,1.3,0)
for x,t,s,c in ((4.5,49.0,'nope',RED),(2.5,50.72,'nope',RED),(.5,51.5,'empty',GRN),(-3.5,53.0,'same',GRN)): lab(t,t+(.95 if s=='nope' and x>4 else .60 if s!='same' else .85),s,(x,1.95,-8.0),c,1.,.02)
lab(tw('system')-.04,59.2,'the system',(-1.2,2.75,-7.6)); lab(tw('lock')-.04,75.5,'the lock',(-10.2,2.75,9.5)); lab(tw('bodyguard')-.04,87.3,'the bodyguard',lambda t:(ig.xz(t)[0],3.35,ig.xz(t)[1]))
for i,(a,b) in enumerate(((T_COMP+.06,70.93),(70.97,71.53),(71.57,T_PZ[-1][0]-.02),(T_PZ[-1][0]+.02,74.2))): lab(a,b,str(i+1),lambda t:(-4.5,1.95,9.5),YEL if i<3 else GRN,1.15,0)
def overlay(o,t,c):
    OH,OW=o.shape[:2]; k=OW/720
    for (a,b,txt,p,col,sz,typ) in LB:
        if not(a<=t<b): continue
        q=c.proj(p(t) if callable(p) else p,OW,OH)
        if q is None: continue
        px_=clamp(27./q[2],3.4,6.2)*sz*k; n=len(txt); 
        if typ==0:
            u=t-a; f=.72 if u<.025 else 1.16 if u<.075 else 1.06 if u<.11 else 1.; al=clamp((b-t)/.10); blit(o,sprite(txt,col,px_*f),clamp(q[0],60*k,OW-60*k),q[1],al); continue
        vis_=min(n,int((t-a)/typ)+1); al=clamp((b-t)/.25); full=w.text_mask(txt).shape[1]*px_; x=clamp(q[0],full/2+14*k,OW-full/2-14*k)-full/2; y=q[1]
        for i,ch in enumerate(txt):
            gw=w.glyph(ch).shape[1]; 
            if i<vis_ and ch!=' ':
                u=t-a-i*typ; f=1.32-.32*min(1,u/.09); s=sprite(ch,col,px_*f); blit(o,s,x+gw*px_/2,y-(f-1)*px_*5,al)
            x+=(gw+1)*px_
    for i,(a,b,wd) in enumerate(CAPS):
        if a<=t<b:
            u=t-a; f=.80 if u<.030 else 1.13 if u<.075 else 1.05 if u<.105 else 1.; blit(o,sprite(wd,capcol(i,wd),6.0*k*f),OW/2,OH*.70); break
if __name__=='__main__':
    S_=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'tmp')+'/'; os.makedirs(S_,exist_ok=True); A_=sys.argv[2:]; W0=300
    if A_[0]=='grid': a,b,st=map(float,A_[1:4]); ts=list(np.arange(a,b-1e-6,st)); ncol=int(A_[4]) if len(A_)>4 else 8; W0=int(A_[5]) if len(A_)>5 else 236
    else: ts=[float(x) for x in A_]; ncol=min(6,len(ts))
    t0=time.time(); im=[]
    for t in ts: 
        q=cv2.resize(render(t,720,1280,1),(W0,W0*16//9),interpolation=cv2.INTER_AREA); cv2.putText(q,'%.2f'%t,(4,14),cv2.FONT_HERSHEY_SIMPLEX,.42,(0,0,0),3,cv2.LINE_AA); cv2.putText(q,'%.2f'%t,(4,14),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,0),1,cv2.LINE_AA); im.append(q)
    print('%.2fs/frame'%((time.time()-t0)/len(ts))); rows=[]
    for i in range(0,len(im),ncol): rows.append(np.concatenate(im[i:i+ncol]+[np.zeros_like(im[0])]*(ncol-len(im[i:i+ncol])),1))
    cv2.imwrite(S_+sys.argv[1],np.concatenate(rows,0)[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,90])
