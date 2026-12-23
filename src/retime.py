import json,wave,numpy as np,re
SR=48000
w=wave.open('audio/vo1_48.wav'); x=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)/32768
W=json.load(open('audio/vo1_words.json')); txt=open('script.txt').read()
toks=re.findall(r"[A-Za-z']+[^A-Za-z']*",txt)
# gap wanted after a word that ends a sentence / clause (seconds of silence)
spec={} ; default={'.':.24,'?':.30,'...':.42}
import os
named=json.load(open('pauses.json')) if os.path.exists('pauses.json') else {}   # word or word#n -> seconds of silence after it
cnt={}; keys=[]
for r in W:
    k=r['w']; cnt[k]=cnt.get(k,0)+1; keys.append((k,f"{k}#{cnt[k]}"))
# silence map
hop=240; e=np.array([np.sqrt((x[i:i+480]**2).mean()) for i in range(0,len(x)-480,hop)]); quiet=e<10**(-41/20)
def silence_between(a,b):
    # longest quiet run inside window [a-.12,b+.12]
    i0=max(0,int((a-.15)*SR/hop)); i1=min(len(quiet)-1,int((b+.12)*SR/hop)); best=(0,0); s=None
    for i in range(i0,i1+1):
        if quiet[i]:
            if s is None:s=i
            if i-s+1>best[1]-best[0]: best=(s,i+1)
        else:s=None
    return best[0]*hop,best[1]*hop
out=[];mp=[];cur=0;pos=0
def emit(a,b):
    global pos
    out.append(x[a:b].copy()); mp.append((a/SR,b/SR,pos/SR)); pos+=b-a
start=int(max(0,W[0]['s']-.02)*SR); prev=start
for i,r in enumerate(W[:-1]):
    t=toks[i][len(r['w']):].strip()
    if not t or t==',': continue
    k,kn=keys[i]; g=named.get(kn,named.get(k,default.get(t,.24)))
    a,b=silence_between(r['e'],W[i+1]['s'])
    if b-a<int(.06*SR): print('no silence at',kn); continue
    have=(b-a)/SR; keep=g
    ha=min(int(keep*SR*.5),(b-a)//2); hb=min(int(keep*SR)-ha,(b-a)-ha)
    emit(prev,a+ha)
    extra=int(keep*SR)-ha-hb
    if extra>0: out.append(np.zeros(extra,np.float32)); pos+=extra
    prev=b-hb
emit(prev,len(x))
# short fades at joins
f=int(.006*SR)
for c in out:
    if len(c)>2*f and np.abs(c).max()>0: c[:f]*=np.linspace(0,1,f); c[-f:]*=np.linspace(1,0,f)
y=np.concatenate(out)
def tm(t):
    for a,b,p in mp:
        if t<=b: return p+max(0,t-a)
    return mp[-1][2]+t-mp[-1][0]
NW=[dict(w=r['w'],s=round(tm(r['s']+.004),3),e=round(tm(r['e']-.004),3)) for r in W]
json.dump(NW,open('audio/words.json','w')); y=np.concatenate([y,np.zeros(int(.2*SR),np.float32)])
ww=wave.open('audio/vo.wav','w'); ww.setparams((1,2,SR,0,'NONE','')); ww.writeframes((np.clip(y,-1,1)*32767).astype(np.int16).tobytes())
print('orig %.1f new %.1f  wpm %.0f'%(len(x)/SR,NW[-1]['e'],len(NW)/(NW[-1]['e']/60)))
ln=''; 
for i,r in enumerate(NW):
    ln+=f"{r['w']}{r['s']:.2f} "
    if toks[i].strip()[-1] in '.?': print(ln); ln=''
