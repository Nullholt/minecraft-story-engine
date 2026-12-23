import re
import os
P=os.path.join(os.path.dirname(os.path.abspath(__file__)),'cam.py')
c=open(P).read()
def keys():
    i=c.index('KEYS=['); j=c.index('\ndef build_cam'); body=c[i+6:j]; d=0;tok='';ks=[]; b=body.strip(); b=b[:b.rindex(']')]
    for ch in b:
        if ch in '([': d+=1
        if ch in ')]': d-=1
        tok+=ch
        if d==0 and ch==')': ks.append(tok.strip().lstrip(',').strip()); tok=''
    return ks
tm=lambda k: float(re.match(r'\(([-\d.]+)',k).group(1))
def key(t0,t1,new):
    global c
    keep=[k for k in keys() if not(t0<=tm(k)<=t1)]+new; keep.sort(key=tm); i=c.index('KEYS=['); j=c.index('\ndef build_cam')
    lines=''.join(k+','+('\n ' if n%6==5 else '') for n,k in enumerate(keep)); c=c[:i]+'KEYS=[\n '+lines.rstrip().rstrip(',')+']'+c[j:]
def save(): open(P,'w').write(c)
