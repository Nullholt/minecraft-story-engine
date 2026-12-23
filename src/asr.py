import json,sys,numpy as np,soundfile as sf,re
from scipy import signal
from pocketsphinx import Decoder,get_model_path
import os
W=json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'audio','words_t.json'))); 
def run(f):
    x,sr=sf.read(f); x=x.mean(1) if x.ndim>1 else x; x=signal.resample_poly(x,1,3); x=(x/np.abs(x).max()*28000).astype(np.int16)
    out=[]; cuts=[0]
    for a,b in zip(W,W[1:]):
        if b['s']-a['e']>.22 and b['s']-cuts[-1]>5: cuts.append((a['e']+b['s'])/2)
    cuts.append(len(x)/16000); hit=0;tot=0;miss=[]
    for a,b in zip(cuts,cuts[1:]):
        d=Decoder(lm=get_model_path('en-us/en-us.lm.bin'),samprate=16000,loglevel='FATAL'); d.start_utt(); d.process_raw(x[int(a*16000):int(b*16000)].tobytes(),full_utt=True); d.end_utt(); h=(d.hyp().hypstr if d.hyp() else '').lower().split(); r=[re.sub("[^a-z']",'',w['w'].lower()) for w in W if a<=w['s']<b]
        n,m=len(r),len(h); D=np.zeros((n+1,m+1),int)
        for i in range(n):
            for j in range(m): D[i+1,j+1]=D[i,j]+1 if r[i]==h[j] else max(D[i,j+1],D[i+1,j])
        hit+=D[n,m];tot+=n
    return hit/tot
for f in sys.argv[1:]: print(f.split('/')[-1],'word recall %.3f'%run(f))
