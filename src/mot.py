"""mot.py video.mp4: camera motion against the reference and against episode 1. Make a 30 fps 360x640 copy first (prev.py does)."""
import json,numpy as np,subprocess,sys
import os
D=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/'; subprocess.run(['python3',D+'src/cap.py',sys.argv[1],D+'tmp/mot.json'],stdout=subprocess.DEVNULL)
r=json.load(open(D+'tmp/mot.json')); v=np.array([np.hypot(q['dx'],q['dy'])*30 if q['dx'] is not None else np.nan for q in r]); t=np.array([q['t'] for q in r])
print('median %.0f px/s, near still %.0f%%   (reference 111 / 21%%, episode 1 136 / 8%%)'%(np.nanmedian(v),100*np.nanmean(v<25))); print('slowest stretches:',sorted((round(float(np.nanmedian(v[(t>=a)&(t<a+2)]))),a) for a in range(0,int(t[-1])-1,2))[:8])
