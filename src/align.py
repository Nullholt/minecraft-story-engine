import sys,re,json,wave,numpy as np
from pocketsphinx import Decoder
wav,out=sys.argv[1],sys.argv[2]
txt=open('script.txt').read()
disp=[w for w in re.findall(r"[A-Za-z']+",txt)]
low=[w.lower() for w in disp]
w=wave.open(wav); pcm=w.readframes(w.getnframes()); sr=w.getframerate(); assert sr==16000
d=Decoder(lm=None,samprate=16000,loglevel='FATAL',beam=1e-80,wbeam=1e-60,pbeam=1e-80)
pron={}
import os
if os.path.exists('pron.json'): pron=json.load(open('pron.json'))     # word -> ARPAbet, for words the dictionary lacks
miss=set(x for x in low if d.lookup_word(x) is None); print('missing',miss)
pron={**pron,'golem':'G OW L AH M','bodyguard':'B AA D IY G AA R D','honeycomb':'HH AH N IY K OW M','campfire':'K AE M P F AY ER'}
for m in miss: d.add_word(m,pron[m],True) if m in pron else sys.exit('add this word to pron.json: '+m)
d.set_align_text(' '.join(low)); d.start_utt(); d.process_raw(pcm,full_utt=True); d.end_utt()
seg=[(s.word,s.start_frame/100,(s.end_frame+1)/100) for s in d.seg()]
ws=[s for s in seg if s[0] not in('<s>','</s>','<sil>','(NULL)','[NOISE]')]
ws=[(re.sub(r'\(\d+\)','',a),b,c) for a,b,c in ws]
print(len(ws),len(low)); assert [a for a,_,_ in ws]==low
# refine starts with energy: snap to onset when preceded by silence
x=np.frombuffer(pcm,np.int16).astype(float)/32768; hop=80; e=np.array([np.sqrt((x[i:i+320]**2).mean()) for i in range(0,len(x)-320,hop)]); db=20*np.log10(e+1e-6)
res=[]
for k,(a,b,c) in enumerate(ws): res.append(dict(w=disp[k],s=round(b,3),e=round(c,3)))
json.dump(res,open(out,'w'))
line=''
for r in res: line+=f"{r['w']}@{r['s']:.2f} "
print(line)
