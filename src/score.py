"""original score: written as notes on a time grid that lands on the story beats, rendered with sampled instruments (FluidR3, MIT)"""
import math,random,subprocess,os,numpy as np,mido,soundfile as sf
import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/'; SR=48000
SF2=os.environ.get('SF2_PATH','/usr/share/sounds/sf2/FluidR3_GM.sf2')
N0=dict(C=0,D=2,E=4,F=5,G=7,A=9,B=11)
def n(s):
    k=N0[s[0]]; i=1
    while s[i] in '#b': k+=1 if s[i]=='#' else -1; i+=1
    return k+12*(int(s[i:])+1)
CH={ # bass, open voicing
 'C':('C2','G3 C4 E4 G4 C5'),'Cadd':('C2','G3 D4 E4 G4 C5'),'Am':('A1','E3 A3 C4 E4 A4'),'Am9':('A1','E3 B3 C4 E4 G4'),'F':('F1','F3 A3 C4 E4 A4'),'Fadd':('F1','F3 A3 C4 G4 A4'),'G':('G1','G3 B3 D4 G4 B4'),
 'Gs':('G1','G3 C4 D4 G4 C5'),'Dm':('D2','D3 A3 D4 F4 A4'),'Em':('E2','E3 B3 E4 G4 B4'),'E7s':('E2','E3 A3 B3 D4 E4'),'E7':('E2','E3 G#3 B3 D4 E4'),'Bb':('Bb1','F3 Bb3 D4 F4 Bb4'),'Adim':('A1','Eb3 A3 C4 Eb4 A4')}
PROG=dict(piano=0,celesta=8,glock=9,mbox=10,marimba=12,xylo=13,cello=42,bass=43,trem=44,pizz=45,harp=46,timp=47,str=49,pad=89,choir=52,horn=60,taiko=116,drums=-1)
ST={k:[] for k in PROG}; rr=random.Random(3)
def nt(st,t,d,p,v,hz=.006): ST[st].append((max(0,t+rr.uniform(-hz,hz)),d,n(p) if isinstance(p,str) else p,int(max(1,min(127,v*rr.uniform(.93,1.07))))))
def tones(c): b,q=CH[c]; return n(b),[n(x) for x in q.split()]
def grid(a,b,s=.272): k=max(1,round((b-a)/s)); return k,(b-a)/k
ARP=[0,2,1,3,2,4,3,2]
def arp(a,b,c,v=44,st='piano',pat=ARP,s=.272,bass=True,oct=0):
    k,h=grid(a,b,s); b_,q=tones(c)
    if bass: nt(st,a,b-a+.3,b_+12,v+4); nt(st,a,b-a+.2,b_+24 if b_<34 else b_+12,v-8) if k>3 else None
    for i in range(k): nt(st,a+i*h,h*2.6,q[pat[i%len(pat)]]+12*oct,v*(1.08 if i%4==0 else .88 if i%2 else .96))
def pad(a,b,c,v=50,st='pad',dy=0): b_,q=tones(c); [nt(st,a,b-a+.25,p+dy,v,0) for p in (b_+12,q[0],q[1],q[2],q[3])]
def strs(a,b,c,v=46,hi=False): b_,q=tones(c); [nt('str',a,b-a+.15,p,v,.01) for p in (b_+12,q[1],q[2],q[3])+((q[4]+0,) if hi else ())]
def bassn(a,b,c,v=52,st='bass'): b_,_=tones(c); nt(st,a,min(b-a,1.6),b_+12 if b_<33 else b_,v)
def groove(a,b,v=1.,s=.272,shk=True):
    k,h=grid(a,b,s)
    for i in range(k):
        if i%8 in(0,5): nt('drums',a+i*h,.2,36,50*v)
        if i%8==4: nt('drums',a+i*h,.2,37,40*v)
        if shk: nt('drums',a+i*h,.1,42 if i%2==0 else 70,(26 if i%2==0 else 20)*v)
def mel(st,seq,v=60):   # [(t,dur,note[,vel])]
    for x in seq: nt(st,x[0],x[1],x[2],x[3] if len(x)>3 else v)
def build(T,words):
    """calm bed: slow pads low down, a few soft piano notes that answer the narrator in his pauses. nothing busy under speech."""
    frz,sol,wake,resc,cut,calm,hv,wx,sy,pop,gf,cp,last,lk,bop,ig,bg=[T[k] for k in('frz','sol','wake','rescue','cut','calm','hive','wax','sys','pop','gf','comp','last','lock','bop','ig','bodyguard')]; h4=T['hit'][3]; H1,H2,H3=T['H']; hd,al=T['head'],T['alone']
    C=[(0.0,3.9,'Am9'),(3.9,7.9,'F'),(7.9,frz,'Dm'),(sol,14.36,'Am9'),(14.36,17.86,'F'),(17.86,wake,'Gs'),(wake,resc,'F'),(resc,24.4,'C'),(24.4,cut,'Am'),(cut,32.2,'Dm'),(32.2,calm,'E7s'),(calm,hv,'F'),(hv,39.4,'C'),(39.4,wx,'G'),
       (wx,46.0,'C'),(46.0,49.6,'Am'),(49.6,54.0,'F'),(54.0,sy,'G'),(sy,61.0,'C'),(61.0,pop,'F'),(pop,gf,'Am9'),(gf,cp,'F'),(cp,last,'Am'),(last,lk,'Gs'),(lk,75.42,'C'),(75.42,bop,'Am9'),(78.5,81.4,'Dm'),(81.4,ig,'G'),(ig,87.1,'C'),
       (87.1,90.45,'Am'),(90.45,H1,'F'),(H1,95.2,'Dm'),(95.2,H2,'Am'),(H2,98.69,'C'),(98.69,H3,'F'),(H3,101.0,'Am9'),(103.8,106.9,'F'),(106.9,hd,'G'),(hd,110.1,'C'),(110.1,112.0,'Am'),(112.0,112.9,'F'),(112.9,al,'Gs'),(al,117.4,'C')]
    LOW={'C':(36,48,55,64),'Am':(33,45,52,60),'Am9':(33,45,52,59),'F':(41,48,53,57),'G':(43,50,55,59),'Gs':(43,50,55,60),'Dm':(38,45,50,53),'E7s':(40,47,52,57)}
    UP={'C':(72,76,79,84),'Am':(69,72,76,81),'Am9':(71,72,76,83),'F':(69,72,77,81),'G':(71,74,79,83),'Gs':(72,74,79,84),'Dm':(69,74,77,81),'E7s':(69,71,76,80)}
    for a,b,c in C:
        for k,p in enumerate(LOW[c]): nt('pad',a,b-a+.45,p,(50,46,42,36)[k],0)
        nt('piano',a+.01,min(4.,b-a+1.2),LOW[c][0]+(12 if LOW[c][0]<36 else 0),34); nt('piano',a+.03,min(3.6,b-a+1.),LOW[c][1]+(0 if LOW[c][0]>=36 else 7),26)
    at=lambda t: next((c for a,b,c in C if a<=t<b),None)
    # the piano only speaks when he does not
    gaps=[(p['e'],q['s']) for p,q in zip(words,words[1:]) if q['s']-p['e']>.20]; k=0; lastt=-9
    for a,b in gaps:
        c=at(a+.05); g=b-a
        if c is None or 100.9<a<103.8 or abs(a-frz)<.6: continue
        if a-lastt<.9: continue
        u=UP[c]; seq=(1,2,0,3,2,1); nt('piano',a+.03,2.6,u[seq[k%6]],38 if g<.45 else 44); k+=1; lastt=a
        if g>.75: nt('piano',a+.40,2.4,u[seq[k%6]],36); k+=1; lastt=a+.4
    # story moments, all short and all quiet
    [nt('harp',wake+i*.05,1.6,p,40) for i,p in enumerate((60,65,69,72,77,81))]; [nt('harp',calm+i*.07,1.6,p,34) for i,p in enumerate((65,69,72,77,81))]; [nt('harp',pop+i*.045,1.0,p,36) for i,p in enumerate((60,64,67,72,76))]
    for t in (resc,hv,wx,sy,lk,bg): nt('str',t,1.5,LOW['C'][1],40,0); nt('str',t,1.5,55,34,0)
    [nt('horn',ig,2.0,p,46,0) for p in (48,55,60)]; nt('timp',ig,1.4,'C2',84,0); nt('taiko',ig,1.4,43,86,0); [nt('timp',T['pum']+.15+i*.1,.12,'G2',18+5*i) for i in range(int((ig-T['pum']-.18)/.1))]
    # night: only a low heartbeat of cellos under him, drums on the throws
    def pulse(a,b,p,v0,v1,h=.50):
        n_=max(1,int((b-a)/h)); 
        for i in range(n_): nt('cello',a+i*h,.22,p,v0+(v1-v0)*i/n_,.004); nt('cello',a+i*h+h*.5,.14,p,(v0+(v1-v0)*i/n_)*.6,.004)
    pulse(87.6,H1-.2,33,36,58); pulse(95.3,H2-.2,34,40,60); pulse(98.75,H3-.1,33,46,62)
    for t in (H1,H2,H3): nt('timp',t,1.,'A1',92,0); nt('taiko',t,1.,43,94,0); [nt('str',t,.8,p,48,0) for p in (45,52)]
    [nt('harp',H2+.12+i*.07,.9,p,40+i) for i,p in enumerate((60,64,67,72,76,79,84,88))]; [nt('choir',H2+.15,1.3,p,44,0) for p in (55,60,64)]
    # meanwhile, in the shed: a tiny music box
    mel('mbox',[(101.52,.6,'G5'),(101.98,.6,'E5'),(102.86,.6,'C6'),(103.30,.7,'G5')],50)
    # home
    [nt('harp',hd+i*.05,1.4,p,42) for i,p in enumerate((60,64,67,72,76,79))]; strs(103.93,hd,'F',22); strs(hd,110.1,'C',30)
    for p,v in ((48,44),(55,38),(64,42),(72,44),(76,48)): nt('piano',al+.42,3.2,p,v,.004)
    nt('piano',al+1.05,2.8,79,40); nt('piano',al+1.55,2.6,84,38); strs(al,116.4,'C',34)
    for t,g in T['chimes']: [nt('glock',t+i*.07,1.0,p,30*g) for i,p in enumerate((84,88,91))]
    for t,g in T['soft']: [nt('celesta',t+i*.09,1.0,p,34*g) for i,p in enumerate((84,91))]
def render():
    out={}
    for st,ns in ST.items():
        if not ns: continue
        mid=mido.MidiFile(ticks_per_beat=960); tr=mido.MidiTrack(); mid.tracks.append(tr); tr.append(mido.MetaMessage('set_tempo',tempo=500000,time=0)); ch=9 if st=='drums' else 0
        if ch==0: tr.append(mido.Message('program_change',channel=0,program=PROG[st],time=0))
        ev=[]
        for t,d,p,v in ns: ev.append((t,1,p,v)); ev.append((t+max(.04,d),0,p,0))
        ev.sort(key=lambda e:(e[0],e[1])); last=0
        for t,on,p,v in ev:
            k=int(round(t*1920)); tr.append(mido.Message('note_on' if on else 'note_off',channel=ch,note=int(p),velocity=int(v) if on else 0,time=max(0,k-last))); last=max(last,k)
        tr.append(mido.Message('note_off',channel=ch,note=0,velocity=0,time=1920*4)); f=ROOT+f'audio/stems/{st}.mid'; mid.save(f); o=f[:-3]+'wav'
        subprocess.run(['fluidsynth','-ni','-q','-g','0.55','-R','0','-C','0','-r',str(SR),'-O','float','-T','wav','-F',o,SF2,f],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); x,_=sf.read(o,dtype='float32'); out[st]=x
    return out
