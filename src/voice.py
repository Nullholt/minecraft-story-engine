"""voice.py [tempo]: audio/vo.wav + words.json -> vo_clean.wav + words_t.json. Speed by PSOLA (most faithful), then gentle levelling only: no eq, no saturation."""
import numpy as np,soundfile as sf,json,sys,parselmouth
from scipy import signal
import os
R=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'audio')+'/'; SR=48000; T=float(sys.argv[1]) if len(sys.argv)>1 else 1.05
x,_=sf.read(R+'vo.wav'); x=x.mean(1) if x.ndim>1 else x
v=parselmouth.praat.call(parselmouth.Sound(x,SR),'Lengthen (overlap-add)',65,400,1/T).values[0] if abs(T-1)>1e-3 else x.copy()
W=[dict(w=r['w'],s=round(r['s']/T,3),e=round(r['e']/T,3)) for r in json.load(open(R+'words.json'))]; json.dump(W,open(R+'words_t.json','w'))
v=signal.sosfilt(signal.butter(2,70,'high',fs=SR,output='sos'),v); h=int(.01*SR); n=len(v)//h; r=np.sqrt((v[:n*h].reshape(n,h)**2).mean(1))
lv=20*np.log10(np.sqrt(signal.fftconvolve(r**2,np.hanning(45)/np.hanning(45).sum(),'same').clip(1e-10))); act=lv>-42; med=np.median(lv[act]); g=np.where(act,np.clip((med-lv)*.42,-5,4),np.nan); i=np.arange(n); g=np.interp(i,i[act],g[act]); g=signal.fftconvolve(np.pad(g,30,mode='edge'),np.hanning(31)/np.hanning(31).sum(),'same')[30:-30]; v[:n*h]*=10**(np.interp(np.arange(n*h),np.arange(n)*h+h/2,g)/20)
v/=np.abs(v).max(); sf.write(R+'vo_clean.wav',v,SR,subtype='FLOAT'); print('voice %.2f s, %d words, last word ends %.2f, %.0f wpm'%(len(v)/SR,len(W),W[-1]['e'],len(W)/W[-1]['e']*60))
