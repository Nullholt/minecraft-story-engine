"""single frame glitches: frame differs from both neighbours far more than the neighbours differ from each other"""
import cv2,sys,numpy as np
v=cv2.VideoCapture(sys.argv[1]); fps=v.get(5); F=[]; T=[]
while True:
    ok,f=v.read()
    if not ok: break
    F.append(cv2.resize(f,(90,160),interpolation=cv2.INTER_AREA).astype(np.int16))
F=np.array(F); d1=np.abs(F[1:]-F[:-1]).mean((1,2,3)); d2=np.abs(F[2:]-F[:-2]).mean((1,2,3))
g=(np.minimum(d1[:-1],d1[1:])-.62*d2); i=np.argsort(-g)[:12]; print('frames',len(F)); print('odd-one-out:',[(round((k+1)/fps,3),round(float(g[k]),2),round(float(d1[k]),1)) for k in i if g[k]>1.0])
j=np.argsort(-d1)[:14]; print('largest steps:',sorted([(round((k+1)/fps,2),round(float(d1[k]),1)) for k in j]))
lum=F.mean((1,2,3)); dl=np.abs(np.diff(lum)); j=np.argsort(-dl)[:10]; print('largest brightness steps:',sorted([(round((k+1)/fps,2),round(float(dl[k]),1)) for k in j]))
