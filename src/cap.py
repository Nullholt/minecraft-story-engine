import cv2,sys,numpy as np,json
# track caption changes: crop the caption band and look at bright/outlined text pixels
cap=cv2.VideoCapture(sys.argv[1]); fps=cap.get(5); n=int(cap.get(7)); W=int(cap.get(3)); H=int(cap.get(4))
print(fps,n,W,H)
y0,y1=int(H*.66),int(H*.74)
prev=None; ch=[]; rows=[]
grays=[]; 
prevg=None
flow=[]
i=0
orb=cv2.ORB_create(1500)
pk=pd=None
bf=cv2.BFMatcher(cv2.NORM_HAMMING,crossCheck=True)
while True:
    ok,f=cap.read()
    if not ok: break
    c=f[y0:y1].astype(np.int16)
    mx=c.max(2); mn=c.min(2)
    # text colours: white, yellow, cyan, green, red -> at least one channel >235 in band
    m=((mx>232)).astype(np.uint8)
    ys,xs=np.nonzero(m)
    bb=(int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())) if len(xs)>30 else None
    d=1.0
    if prev is not None:
        u=(m|prev).sum(); d=float((m^prev).sum())/max(1,u)
    prev=m
    # global motion by feature matching with caption masked
    g=cv2.cvtColor(cv2.resize(f,(360,640)),cv2.COLOR_BGR2GRAY)
    mask=np.full(g.shape,255,np.uint8); mask[int(640*.64):int(640*.76)]=0
    k,ds=orb.detectAndCompute(g,mask)
    M=None
    if pd is not None and ds is not None and len(k)>20:
        mt=bf.match(pd,ds)
        if len(mt)>15:
            A=np.float32([pk[a.queryIdx].pt for a in mt]); B=np.float32([k[a.trainIdx].pt for a in mt])
            M,_=cv2.estimateAffinePartial2D(A,B,ransacReprojThreshold=2)
    if M is not None:
        s=float(np.hypot(M[0,0],M[1,0])); r=float(np.degrees(np.arctan2(M[1,0],M[0,0])))
        cx,cy=180,320
        dx=float(M[0,0]*cx+M[0,1]*cy+M[0,2]-cx)*2; dy=float(M[1,0]*cx+M[1,1]*cy+M[1,2]-cy)*2
    else: s,r,dx,dy=None,None,None,None
    pk,pd=k,ds
    mad=float(np.abs(g.astype(int)-prevg.astype(int)).mean()) if prevg is not None else 0
    prevg=g
    rows.append(dict(i=i,t=i/fps,bb=bb,d=d,s=s,r=r,dx=dx,dy=dy,mad=mad,lum=float(g.mean())))
    i+=1
json.dump(rows,open(sys.argv[2],'w'))
