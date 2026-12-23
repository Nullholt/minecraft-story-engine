"""fast 360x640 30fps preview of any range, for motion analysis"""
import sys,os
from render import *
import subprocess,multiprocessing as mp
OUT,TA,TB_=os.path.abspath(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]); F_=30
def wk(k):
    a=TA+(TB_-TA)*k/2; b=TA+(TB_-TA)*(k+1)/2; i0,i1=int(round(a*F_)),int(round(b*F_)); f=OUT[:-4]+f'_{k}.mp4'; p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','360x640','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-threads','1',f],stdin=subprocess.PIPE,stderr=subprocess.DEVNULL)
    for i in range(i0,i1): p.stdin.write(render(i/F_,360,640,2).tobytes())
    p.stdin.close(); p.wait(); return f
if __name__=='__main__':
    with mp.get_context('fork').Pool(2) as P_: fs=P_.map(wk,[0,1])
    open(OUT[:-4]+'.txt','w').write(''.join(f"file '{f}'\n" for f in fs)); subprocess.run(['ffmpeg','-y','-loglevel','error','-f','concat','-safe','0','-i',OUT[:-4]+'.txt','-c','copy',OUT],stderr=subprocess.DEVNULL); print('ok',OUT)
