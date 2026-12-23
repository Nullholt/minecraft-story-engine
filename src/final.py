"""final.py out.mp4 t0 t1 W H fps SS crf [audio]  -> chunked parallel render, bt709 h264, muxed"""
import sys,os,subprocess,time,multiprocessing as mp
from render import *
import numpy as np,time,subprocess
OUT,TA,TB_,OW,OH,FPS,SS,CRF=os.path.abspath(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),int(sys.argv[7]),sys.argv[8]
WD_=OUT[:-4]+'_parts'; os.makedirs(WD_,exist_ok=True)
i0,i1=int(round(TA*FPS)),int(round(TB_*FPS)); CH_=int(4*FPS); jobs=[(k,a,min(a+CH_,i1)) for k,a in enumerate(range(i0,i1,CH_))]
def enc(f): return subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{OW}x{OH}','-r',str(FPS),'-i','-','-vf','scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p','-c:v','libx264','-preset',os.environ.get('PRESET','medium'),'-crf',CRF,'-profile:v','high','-g',str(FPS*2),'-bf','2','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-color_range','tv','-video_track_timescale','60000','-threads','1',f],stdin=subprocess.PIPE)
def work(j):
    k,a,b=j; f=f'{WD_}/{k:03d}.mp4'
    if os.path.exists(f) and not os.environ.get('FORCE'): return k,0
    s=time.time(); p=enc(f[:-4]+'.tmp.mp4')
    for i in range(a,b): p.stdin.write(render(i/FPS,OW,OH,SS).tobytes())
    p.stdin.close(); r=p.wait(); assert r==0; os.rename(f[:-4]+'.tmp.mp4',f); print(f'part {k+1}/{len(jobs)} {b-a} frames {time.time()-s:.0f}s',flush=True); return k,b-a
if __name__=='__main__':
    s=time.time(); ctx=mp.get_context('fork')
    with ctx.Pool(2) as P_: list(P_.imap_unordered(work,jobs,chunksize=1))
    open(WD_+'/list.txt','w').write(''.join(f"file '{WD_}/{k:03d}.mp4'\n" for k,_,_ in jobs)); v=OUT[:-4]+'_v.mp4'
    subprocess.run(['ffmpeg','-y','-loglevel','error','-f','concat','-safe','0','-i',WD_+'/list.txt','-c','copy',v],check=True)
    if len(sys.argv)>9:
        a=sys.argv[9]; subprocess.run(['ffmpeg','-y','-loglevel','error','-i',v,'-ss',str(TA),'-t',str(TB_-TA),'-i',a,'-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','320k','-ar','48000','-movflags','+faststart',OUT],check=True); os.remove(v)
    else: os.rename(v,OUT)
    print('done %.0fs'%(time.time()-s),OUT,os.path.getsize(OUT)//1024,'KB')
