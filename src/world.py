import numpy as np,math,random
from mc import *
from mc import _f,_i,_u
NX,NY,NZ=224,64,224; OX,OY,OZ=112,10,112
GRASS=(0.575,0.800,0.480); FOL_SPR=(0.38,0.60,0.38); FOL_OAK=(0.42,0.70,0.26); FOL_BIR=(.50,.65,.33); WATER=(.25,.46,.90)
rng=random.Random(7); nr=np.random.default_rng(7)
# ---- baked grass side
def _bake_side():
    a=np.array(Image.open(ROOT+'tex/block/grass_block_side.png').convert('RGBA')).astype(float); o=np.array(Image.open(ROOT+'tex/block/grass_block_side_overlay.png').convert('RGBA')).astype(float)
    k=o[:,:,3:]/255; t=np.array(GRASS)*1.0; a[:,:,:3]=a[:,:,:3]*(1-k)+o[:,:,:3]*t*k; return add_img('grass_side_baked',Image.fromarray(a.astype(np.uint8)))
FN='udnswe'; DIR=dict(u=(0,1,0),d=(0,-1,0),n=(0,0,-1),s=(0,0,1),w=(-1,0,0),e=(1,0,0))
class Reg:
    def __init__(s): s.name={'air':0}; s.ft=[[-1]*6]; s.op=[0]; s.occ=[0]; s.kind=[0]; s.tint=[[(1,1,1)]*6]; s.glow=[0]; s.rotc=[0]
    def add(s,n,t,op=1,occ=1,tint=None,glow=0,cut=1):
        i=len(s.ft); s.name[n]=i
        if isinstance(t,str): t={k:t for k in FN}
        s.ft.append([ (tex('block/'+t[k],cut) if isinstance(t[k],str) else t[k]) for k in FN]); s.op.append(op); s.occ.append(occ); s.glow.append(glow)
        s.tint.append([(tint.get(k,(1,1,1)) if isinstance(tint,dict) else (tint or (1,1,1))) for k in FN]); return i
reg=Reg()
def tsb(t,s,b): return dict(u=t,d=b,n=s,s=s,w=s,e=s)
gs=_bake_side(); reg.add('grass',tsb('grass_block_top',gs,'dirt'),tint={'u':GRASS})
for n in 'dirt coarse_dirt sand gravel stone cobblestone mossy_cobblestone stone_bricks andesite spruce_planks oak_planks dark_oak_planks birch_planks iron_block diamond_block bricks moss_block coal_ore iron_ore gold_ore diamond_ore copper_ore chiseled_stone_bricks mossy_stone_bricks cracked_stone_bricks bookshelf copper_block smooth_stone stripped_spruce_log'.split(): reg.add(n,n)
reg.add('podzol',tsb('podzol_top','podzol_side','dirt'))
for w in 'spruce oak birch'.split(): reg.add(w+'_log',tsb(w+'_log_top',w+'_log',w+'_log_top'))
reg.add('stripped_spruce_y',tsb('stripped_spruce_log_top','stripped_spruce_log','stripped_spruce_log_top')); reg.add('dark_oak_log',tsb('dark_oak_log','dark_oak_log','dark_oak_log'))
def rotlog(n,side,top,ax):
    # axis x / z logs: need rotated side uv; bake rotated textures
    im=Image.open(ROOT+f'tex/block/{side}.png').convert('RGBA'); rt=add_img(side+'_r90',im.rotate(90)) if side+'_r90' not in TNAMES else TNAMES[side+'_r90']; TNAMES[side+'_r90']=rt
    if ax=='x': reg.add(n,dict(u=rt,d=rt,n=rt,s=rt,w=top,e=top))
    else: reg.add(n,dict(u=side,d=side,n=top,s=top,w=rt,e=rt))
TNAMES={}
rotlog('spruce_log_x','spruce_log','spruce_log_top','x'); rotlog('spruce_log_z','spruce_log','spruce_log_top','z'); rotlog('stripped_x','stripped_spruce_log','stripped_spruce_log_top','x'); rotlog('stripped_z','stripped_spruce_log','stripped_spruce_log_top','z')
for n,t in (('spruce_leaves',FOL_SPR),('oak_leaves',FOL_OAK),('birch_leaves',FOL_BIR)): reg.add(n,n,op=0,occ=1,tint=t)
reg.add('barrel',tsb('barrel_top','barrel_side','barrel_bottom')); reg.add('barrel_s',dict(u='barrel_side',d='barrel_side',n='barrel_bottom',s='barrel_top',w='barrel_side',e='barrel_side'))
reg.add('crafting',dict(u='crafting_table_top',d='spruce_planks',n='crafting_table_front',s='crafting_table_front',w='crafting_table_side',e='crafting_table_side'))
reg.add('furnace_s',dict(u='furnace_top',d='furnace_top',n='furnace_side',s='furnace_front_on',w='furnace_side',e='furnace_side')); reg.add('hay',tsb('hay_block_top','hay_block_side','hay_block_top'))
reg.add('hive_w',dict(u='beehive_end',d='beehive_end',n='beehive_side',s='beehive_side',w='beehive_front_honey',e='beehive_side'))
W=np.zeros((NX,NY,NZ),np.uint16); SOLID_EXTRA=np.zeros((NX,NY,NZ),np.uint8)
def put(x,y,z,n):
    W[x+OX,y+OY,z+OZ]=reg.name[n]
def get(x,y,z): return W[x+OX,y+OY,z+OZ]
def fill(x0,y0,z0,x1,y1,z1,n): W[x0+OX:x1+OX+1,y0+OY:y1+OY+1,z0+OZ:z1+OZ+1]=reg.name[n]
# ---- noise
def vnoise(X,Z,s,seed):
    r=np.random.default_rng(seed).random((64,64)); x=X/s+100;z=Z/s+100; i=np.floor(x).astype(int);j=np.floor(z).astype(int); f=x-i;g=z-j; f=f*f*(3-2*f);g=g*g*(3-2*g); a=lambda p,q:r[p%64,q%64]
    return (a(i,j)*(1-f)+a(i+1,j)*f)*(1-g)+(a(i,j+1)*(1-f)+a(i+1,j+1)*f)*g
xs=np.arange(NX)-OX; zs=np.arange(NZ)-OZ; X,Zz=np.meshgrid(xs,zs,indexing='ij')
RR=np.hypot(X/1.05,(Zz-2)/1.0); n1=vnoise(X,Zz,17,1)*.6+vnoise(X,Zz,8,2)*.4; n2=vnoise(X,Zz,34,3)
hills=np.clip((RR-30)/14,0,1)*(n1*2.6-.7)+np.clip((RR-52)/48,0,1)**1.4*(n2*15+n1*9-5)
# mountain ridge to the north-west for depth
hills+=np.clip((RR-70)/30,0,1)*np.clip(1-np.hypot(X+58,Zz+82)/46,0,1)*26
bank=np.clip(1-np.hypot((X-44)/1.2,(Zz+50))/52,0,1); hills*=1-np.clip(bank*2.2,0,.86)
lake=np.hypot((X-33)/1.35,(Zz+37)/1.0)+ (vnoise(X,Zz,9,5)-.5)*9; lk=np.clip((21-lake)/6,0,1)
H=np.round(np.clip(hills,0,44)).astype(int)
near=np.clip((lake-19)/10,0,1); H=np.where(lake<29,np.round(H*near).astype(int),H); H=np.where(lake<20,-1-np.round(np.clip((20-lake)/4,0,4)).astype(int),H)
# mine path corridor to the south
PX=lambda z: 2.5+2.2*np.sin((z-15)/9.0)*np.clip((z-15)/10,0,1)
cor=np.abs(X-PX(Zz)); m=(Zz>12)&(Zz<44); H=np.where(m&(cor<3.2),0,H); H=np.where(m&(cor<6)&(cor>=3.2),np.minimum(H,1),H)
mine=np.clip(1-np.hypot((X-PX(41.))/13,(Zz-51)/11.5),0,1); H=np.where((Zz>=41),np.maximum(H,np.round(mine**.55*13).astype(int)),H)
stone_top=(mine>.05)&(Zz>=41)
SURF=np.empty((NX,NZ),object)
for i in range(NX):
    for k in range(NZ):
        h=H[i,k]; x,z=xs[i],zs[k]; W[i,0:h+OY,k]=reg.name['stone']; W[i,max(0,h+OY-3):h+OY,k]=reg.name['dirt']; top='grass'
        if lake[i,k]<22.0+rng.random()*1.2 and h<=0: top='sand' if rng.random()<.85 else 'gravel'
        if h<-1 and rng.random()<.4: top='gravel'
        if stone_top[i,k]: top=('grass' if (zs[k]>47 and rng.random()<.93) else 'stone' if rng.random()<.8 else 'cobblestone'); W[i,max(0,h+OY-6):h+OY,k]=reg.name['stone']
        if h>24+rng.random()*5: top='stone'; 
        W[i,h+OY-1,k]=reg.name[top]; SURF[i,k]=top
def surf(x,z): return H[x+OX,z+OZ]
# ---- special (non-cube) models: list of (Part in world coords)
SP=[]; EMIT_A=[]; EMIT_B=[]; EMIT_C=[]
def sp(mesh,x,y,z,m=None):
    p=mesh.bake() if isinstance(mesh,M) else mesh; q=Tr(x,y,z)
    if m is not None: q=q@Tr(.5,.5,.5)@m@Tr(-.5,-.5,-.5)
    SP.append(xform(p,q))
def yrot(f): return Ry({'n':0,'w':math.pi/2,'s':math.pi,'e':-math.pi/2}[f])   # model authored facing north
P=lambda n:B(n)
def lantern_mesh(hang=False,t='lantern'):
    fr=frames('block/'+t)[0] if t=='lantern' else P(t); m=M(); o=1 if hang else 0
    side=(0,2,6,9); tb=(0,9,6,15); el(m,(5,o,5),(11,7+o,11),fr,uv=dict(n=side,s=side,w=side,e=side,u=tb,d=tb),g=70)
    sc=(1,0,5,2); el(m,(6,7+o,6),(10,9+o,10),fr,uv=dict(n=sc,s=sc,w=sc,e=sc,u=(1,10,5,14)),faces='unswe',g=0)
    if hang:
        for a,uv in ((45,(14,1,11,5)),(-45,(14,6,11,12))):
            y0,y1=(11,15) if a==45 else (10,16)
            el(m,(6.5,y0,8),(9.5,y1,8),fr,uv=dict(n=uv,s=(uv[2],uv[1],uv[0],uv[3])),faces='ns',rot=((8,8,8),'y',a),fl=DS)
    else:
        for a,uv in ((45,(14,1,11,3)),(-45,(14,10,11,12))): el(m,(6.5,9,8),(9.5,11,8),fr,uv=dict(n=uv,s=(uv[2],uv[1],uv[0],uv[3])),faces='ns',rot=((8,8,8),'y',a),fl=DS)
    return m
def lantern(x,y,z,hang=False): sp(lantern_mesh(hang),x,y,z); EMIT_A.append((x,y,z,1.0))
FENCE=set(); GATE=set(); FTYPE={}
def fence(x,y,z,t='spruce_planks'): FENCE.add((x,y,z)); FTYPE[(x,y,z)]=t
def fence_mesh(t,c):
    m=M(); tx=P(t); el(m,(6,0,6),(10,16,10),tx)
    for d in c:
        for y0,y1 in ((12,15),(6,9)):
            f,g={'n':((7,y0,0),(9,y1,6)),'s':((7,y0,10),(9,y1,16)),'w':((0,y0,7),(6,y1,9)),'e':((10,y0,7),(16,y1,9))}[d]; el(m,f,g,tx,faces='udwe' if d in 'ns' else 'udns')
    return m
def stairs(x,y,z,t,face,top=False):
    # face: direction the high side is on
    m=M(); tx=P(t); 
    if not top: el(m,(0,0,0),(16,8,16),tx); el(m,(0,8,0),(16,16,8),tx,faces='unswe')
    else: el(m,(0,8,0),(16,16,16),tx); el(m,(0,0,0),(16,8,8),tx,faces='dnswe')
    sp(m,x,y,z,yrot(face))
def slab(x,y,z,t,top=False):
    m=M(); el(m,(0,8 if top else 0,0),(16,16 if top else 8,16),P(t)); sp(m,x,y,z)
def pane(x,y,z,ax):
    m=M(); g=P('glass'); e=P('glass_pane_top')
    if ax=='z': el(m,(7,0,0),(9,16,16),dict(w=g,e=g,u=e,d=e,n=e,s=e),uv=dict(n=(7,0,9,16),s=(7,0,9,16)),faces='we',fl=DS)
    else: el(m,(0,0,7),(16,16,9),dict(n=g,s=g,u=e,d=e,w=e,e=e),faces='ns',fl=DS)
    sp(m,x,y,z)
def plant(x,y,z,t,c=(1,1,1),j=True,h=16):
    r=random.Random(x*7349+z*917+13); o=((r.random()-.5)*7,0,(r.random()-.5)*7) if j else (0,0,0); m=M(); cross(m,P(t),c=c,off=o,h=h); sp(m,x,y,z); return o
def tall(x,y,z,t,c):
    r=random.Random(x*7349+z*917+13); o=((r.random()-.5)*6,0,(r.random()-.5)*6); 
    for k,s in enumerate(('_bottom','_top')): m=M(); cross(m,P(t+s),c=c,off=o); sp(m,x,y+k,z)
def flat(x,y,z,t,c=(1,1,1),h=.25,r=0):
    m=M(); el(m,(0,h,0),(16,h,16),P(t),faces='u',c=c,uvrot=dict(u=r)); sp(m,x,y,z)
def wsign(x,y,z,txt,face='s'):
    # wall sign: board 16x8x(4/3) at 2/3 scale like vanilla (24x12x2 *2/3 /16)
    m=M(); t=tex('entity/sign_spruce'); cube(m,(-12,-6,-1),(24,12,2),(0,0),t,tw=64,th=32); k=2/3/16
    SP.append(xform(xform(m.bake(),Sc(k,-k,-k)),Tr(x+.5,y+.5,z+1/24.+.003)))
    im=text_img(txt,(30,18,8)); w,h=im.size; ti=add_img('sign_'+txt,im); k=min(.0165*1.35,.86/max(1,text_mask(txt).shape[1])); m2=M(); W2,H2=w*k/2,h*k/2; m2.q([(-W2,H2,0),(-W2,-H2,0),(W2,-H2,0),(W2,H2,0)],[(0,0),(0,h),(w,h),(w,0)],(0,0,1),ti)
    SP.append(xform(m2.bake(),Tr(x+.5,y+.5,z+1/12.+.008)))
# ---- minecraft font
_font=np.array(Image.open(ROOT+'tex/font/ascii.png').convert('RGBA'))[:,:,3]>0
def glyph(ch):
    o=ord(ch); g=_font[(o//16)*8:(o//16)*8+8,(o%16)*8:(o%16)*8+8]; 
    if ch==' ': return np.zeros((8,3),bool)
    c=np.nonzero(g.any(0))[0]; return g[:,:c.max()+1] if len(c) else np.zeros((8,3),bool)
def text_mask(s):
    a=[]; 
    for i,ch in enumerate(s):
        a.append(glyph(ch)); 
        if i<len(s)-1:a.append(np.zeros((8,1),bool))
    return np.concatenate(a,1)
def text_img(s,col):
    m=text_mask(s); w2=1
    while w2<m.shape[1]: w2*=2
    pad=np.zeros((8,w2),bool); o=(w2-m.shape[1])//2; pad[:,o:o+m.shape[1]]=m; a=np.zeros((8,w2,4),np.uint8); a[pad]=(*col,255); a[~pad]=(*col,0); return Image.fromarray(a)
# ---------------------------------------------------------------- trees
def leaf(x,y,z,n):
    if abs(x)<OX-1 and abs(z)<OZ-1 and y+OY<NY-1 and get(x,y,z)==0: put(x,y,z,n)
TRUNKS=[]
def spruce(x,z,ht,rad,lo,seed,y=None):
    r=random.Random(seed); y=surf(x,z) if y is None else y
    if y+ht+OY>NY-4: return
    for k in range(ht): put(x,y+k,z,'spruce_log')
    TRUNKS.append((x,z)); i=r.randint(0,1);j=1;k0=0; top=y+ht
    for l in range(1,-(ht-lo)-1,-1):
        yy=top+l-1
        for dx in range(-i,i+1):
            for dz in range(-i,i+1):
                if abs(dx)==i and abs(dz)==i and i>0: continue
                leaf(x+dx,yy,z+dz,'spruce_leaves')
        if i>=j: i=k0;k0=1;j=min(j+1,rad)
        else:i+=1
def oak(x,z,ht,seed,kind='oak',y=None):
    r=random.Random(seed); y=surf(x,z) if y is None else y
    for k in range(ht): put(x,y+k,z,kind+'_log')
    TRUNKS.append((x,z))
    for dy,rd in ((-3,2),(-2,2),(-1,1),(0,1)):
        for dx in range(-rd,rd+1):
            for dz in range(-rd,rd+1):
                if abs(dx)==rd and abs(dz)==rd and (dy==0 or r.random()<.5): continue
                leaf(x+dx,y+ht+dy,z+dz,kind+'_leaves')
def bigoak(x,z,seed):
    r=random.Random(seed); y=surf(x,z)
    for k in range(6): put(x,y+k,z,'oak_log')
    TRUNKS.append((x,z))
    for (cx,cy,cz,rd) in ((0,6,0,3.1),(1.6,5.2,1.2,2.4),(-1.2,5.3,-1.4,2.4),(1.4,5.6,-1.6,2.1),(0,7.8,0,2.1)):
        for dx in range(-4,5):
            for dy in range(-3,4):
                for dz in range(-4,5):
                    if (dx*dx+(dy*1.35)**2+dz*dz)<rd*rd*(.8+.3*r.random()): leaf(int(round(x+cx+dx)),int(round(y+cy+dy)),int(round(z+cz+dz)),'oak_leaves')
# ---------------------------------------------------------------- structures
def build():
    G=-1
    # paths (dirt path, 15/16 high): remove cube, add special
    path=set()
    def pth(x0,z0,x1,z1,w,wob=.0):
        n=int(max(abs(x1-x0),abs(z1-z0))*3)+1
        for i in range(n+1):
            t=i/n; cx=x0+(x1-x0)*t+math.sin(t*7+x0)*wob; cz=z0+(z1-z0)*t+math.cos(t*6+z0)*wob
            for dx in range(-3,4):
                for dz in range(-3,4):
                    px,pz=int(math.floor(cx+dx)),int(math.floor(cz+dz))
                    if math.hypot(px+.5-cx,pz+.5-cz)<w*(.92+.25*random.Random(px*31+pz*77).random()): path.add((px,pz))
    pth(2.6,16,2.0,5.5,1.25,.3); pth(1.4,1.0,.8,-6,1.15,.35); pth(-13.5,-4.5,-.5,-1,1.05,.5); pth(2,-1.5,11.5,.4,1.05,.5); pth(1.2,6.5,-5,8.8,1.0,.3)
    for z in range(16,42): pth(float(PX(z)),z,float(PX(z+1)),z+1,1.45,.15)
    keep={(x,z) for x in range(-2,4) for z in range(0,6)}
    for (x,z) in path:
        if surf(x,z)!=0 or (x,z) in keep: continue
        r=random.Random(x*13+z*7).random(); 
        if r<.05: put(x,G,z,'coarse_dirt'); continue
        if r<.065: put(x,G,z,'gravel'); continue
        W[x+OX,G+OY,z+OZ]=0; SOLID_EXTRA[x+OX,G+OY,z+OZ]=1
        m=M(); el(m,(0,0,0),(16,15,16),dict(u=P('dirt_path_top'),d=P('dirt'),n=P('dirt_path_side'),s=P('dirt_path_side'),w=P('dirt_path_side'),e=P('dirt_path_side')),faces='unswe'); sp(m,x,G,z)
    # natural patches
    for (cx,cz,r0,kinds) in ((-7,3,2.0,('coarse_dirt','podzol')),(9,9,2.1,('coarse_dirt','podzol')),(8,-5,1.7,('podzol','coarse_dirt')),(-9,-9,2.2,('podzol','coarse_dirt')),(18,9,2.4,('podzol','coarse_dirt')),(24,-3,2.6,('podzol','coarse_dirt')),(-20,5,2.0,('podzol','coarse_dirt')),(13,21,3,('podzol','coarse_dirt')),(-8,20,3,('podzol','coarse_dirt'))):
        for x in range(int(cx-4),int(cx+5)):
            for z in range(int(cz-4),int(cz+5)):
                d=math.hypot(x-cx,(z-cz)*1.2)+random.Random(x*5+z*11).random()*1.0
                if d<r0 and get(x,G,z)==reg.name['grass'] and surf(x,z)==0: put(x,G,z,kinds[1] if d<r0*.5 else kinds[0])
    # ------------- storage shed (north)
    fill(-6,G,-10,6,G,-7,'spruce_planks')
    for x in range(-6,7): put(x,G,-7,'stripped_x')
    for y in range(0,4):
        for x in range(-6,7): put(x,y,-10,'spruce_log' if x in(-6,6) else 'oak_planks' if y<4 else 'spruce_planks')
    for x in range(-5,6): put(x,0,-10,'spruce_planks'); put(x,3,-10,'spruce_planks')
    for x in (-6,6):
        for y in range(0,4): put(x,y,-7,'spruce_log')
        for z in (-9,-8): put(x,0,z,'spruce_planks'); 
        for z in (-9,-8): fence(x,1,z)
    for x in range(-6,7): put(x,4,-7,'stripped_x')
    for x in (-6,6):
        for z in (-9,-8): put(x,4,z,'stripped_z') if z==-8 else put(x,3,z,'stripped_z')
    for x in range(-7,8):
        slab(x,5,-6,'dark_oak_planks'); slab(x,5,-7,'dark_oak_planks'); slab(x,4,-8,'dark_oak_planks',True) if abs(x)!=6 else slab(x,5,-8,'dark_oak_planks'); slab(x,4,-9,'dark_oak_planks',True); slab(x,4,-10,'dark_oak_planks'); slab(x,4,-11,'dark_oak_planks')
    for x in (-3,3): lantern(x,3,-7,True)
    put(-5,0,-9,'barrel'); put(-5,1,-9,'barrel_s'); put(5,0,-9,'crafting'); lantern(5,1,-9)
    for i,(x,t) in enumerate(((-4,'iron'),(-2,'gold'),(0,'coal'),(2,'redstone'),(4,'diamond'))): wsign(x,2,-9,t)
    # firewood against the shed, hay by the fence, barrels by the house
    for z in (-10,-9,-8): put(7,0,z,'spruce_log_z')
    for z in (-10,-9): put(7,1,z,'spruce_log_z')
    for (x,y,z) in ((13,0,-10),(14,0,-10),(13,1,-10),(14,0,-9)): put(x,y,z,'hay')
    put(-14,0,-8,'barrel'); put(-14,0,-7,'barrel'); put(-14,1,-8,'barrel')
    # ------------- copper chest pad
    for x in range(-1,3):
        for z in range(1,5):
            r=random.Random(x*3+z*5+2).random(); put(x,G,z,'stone_bricks' if r<.55 else 'mossy_stone_bricks' if r<.78 else 'cracked_stone_bricks' if r<.9 else 'cobblestone')
    # lantern post beside the freeze spot
    lantern(3,0,-3)
    # ------------- house (west)
    x0,x1,z0,z1=-24,-15,-9,-1
    fill(x0,G,z0,x1,G,z1,'spruce_planks')
    for x in range(x0,x1+1):
        for z in range(z0,z1+1):
            edge=x in(x0,x1) or z in(z0,z1); cor_=(x in(x0,x1)) and (z in(z0,z1))
            if not edge: continue
            for y in range(0,4): put(x,y,z,'spruce_log' if cor_ else ('cobblestone' if random.Random(x*3+z).random()<.7 else 'mossy_cobblestone') if y==0 else 'spruce_planks')
    for z in range(z0,z1+1): 
        if z not in(z0,z1): put(x1,3,z,'stripped_z')
    def gable(xw):
        for i,y in enumerate(range(4,9)):
            for z in range(z0+i,z1-i+1): put(xw,y,z,'spruce_planks')
    gable(x1); gable(x0)
    for x in range(x0-1,x1+2):
        for i in range(0,5): stairs(x,3+i,z0-1+i,'dark_oak_planks','s'); stairs(x,3+i,z1+1-i,'dark_oak_planks','n')
        slab(x,8,-5,'dark_oak_planks')
    for z in (z0-1+4,z1+1-4): pass
    # door (east side), windows
    for y in (0,1): W[x1+OX,y+OY,-5+OZ]=0
    for y,t in ((0,'spruce_door_bottom'),(1,'spruce_door_top')):
        m=M(); tx=P(t); el(m,(0,0,0),(3,16,16),tx,uv=dict(w=(0,0,16,16),e=(16,0,0,16),n=(3,0,0,16),s=(0,0,3,16),u=(13,0,16,16),d=(13,0,16,16))); DOOR.append((m.bake(),x1,y,-5))
    for z in (-8,-7,-3,-2):
        for y in (1,2): W[x1+OX,y+OY,z+OZ]=0; pane(x1,y,z,'z')
    for y in (5,6): W[x1+OX,y+OY,-5+OZ]=0; pane(x1,y,-5,'z')
    for x in (-20,-19):
        for y in (1,2): W[x+OX,y+OY,z1+OZ]=0; pane(x,y,z1,'x')
    for z in (-6,-4): 
        m=lantern_mesh(True); sp(m,x1+1,2,z); EMIT_A.append((x1+1,2,z,1.0)); fence(x1+1,3,z)
    EMIT_A.extend([(-19,2,-5,1.0),(-17,2,-3,.95),(-17,2,-7,.95)]); put(-20,0,-8,'bookshelf');put(-20,1,-8,'bookshelf');put(-19,0,-8,'furnace_s');put(-18,0,-8,'crafting')
    stairs(x1+1,-1,-5,'cobblestone','w') if False else None
    # chimney
    for y in range(0,11): put(-21,y,-3,'cobblestone' if random.Random(y*7).random()<.75 else 'mossy_cobblestone') if y>5 else None
    # ------------- bee garden (east): big oak, hive on the west side of the trunk
    bigoak(15,0,5); put(14,2,0,'hive_w')
    # ------------- vault bunker (south-west), door faces east at x=-11,z=9
    for x in range(-18,-10):
        for z in range(5,14):
            e=math.hypot((x+14.2)/4.6,(z-9.4)/5.0); hh=int(round(4.6*math.sqrt(max(0,1-e*e))+.25)) if e<1 else 0
            for y in range(0,hh): put(x,y,z,'dirt' if y<hh-1 else 'grass')
    for z in range(7,12):
        for y in range(0,4): put(-11,y,z,random.Random(z*5+y*3).choice(['stone_bricks','stone_bricks','mossy_stone_bricks','cracked_stone_bricks']))
    for z in (7,11): 
        for y in range(0,3): put(-11,y,z,'stone_bricks')
        put(-11,3,z,'chiseled_stone_bricks')
    for x in range(-15,-11):
        for z in range(8,11):
            for y in range(0,3): W[x+OX,y+OY,z+OZ]=0
            put(x,3,z,'stone_bricks'); put(x,G,z,'smooth_stone')
    for x in range(-15,-11):
        for y in range(0,3): put(x,y,7,'stone_bricks'); put(x,y,11,'stone_bricks')
    for z in range(7,12):
        for y in range(0,4): put(-16,y,z,'stone_bricks')
    for x in range(-15,-11):
        for z in range(8,11): 
            if get(x,4,z)==0 : put(x,4,z,'grass')
    for y in (0,1): W[-11+OX,y+OY,9+OZ]=0
    put(-15,0,9,'diamond_block'); put(-15,1,9,'diamond_block'); put(-15,0,8,'diamond_block'); put(-15,0,10,'diamond_block'); lantern(-14,0,8); 
    fence(-10,0,7,'spruce_planks'); lantern(-10,1,7)
    # ------------- yard fence with gate at z=16
    zf=16; 
    for x in range(-9,22):
        if x in (1,2,3): continue
        if surf(x,zf)==0: fence(x,0,zf)
    for x in (0,4): fence(x,1,zf); lantern(x,2,zf)
    for z in range(-12,17): 
        if surf(21,z)==0: fence(21,0,z)
    for x in range(9,22): 
        if surf(x,-12)==0: fence(x,0,-12)
    for z in range(14,17): fence(-9,0,z)
    # ------------- mine mouth (south)
    mz=42; cx=int(round(float(PX(mz))))
    for z in range(mz-1,mz+9):
        for x in range(cx-1,cx+2):
            for y in range(0,3): W[x+OX,y+OY,z+OZ]=0
            put(x,G,z,'stone')
    for z in (mz-1,mz+3):
        for x in (cx-2,cx+2):
            for y in range(0,3): put(x,y,z,'spruce_log')
        for x in range(cx-2,cx+3): put(x,3,z,'spruce_log_x')
    for (dx,y,z,o) in ((-2,1,mz+1,'coal_ore'),(2,2,mz+1,'iron_ore'),(-3,2,mz,'copper_ore'),(3,0,mz,'gold_ore'),(-2,0,mz+2,'copper_ore')): put(cx+dx,y,z,o)
    lantern(cx-2,0,mz-2); lantern(cx,2,mz-1,True); lantern(cx+1,0,mz+3); fence(cx+3,0,mz-3); lantern(cx+3,1,mz-3)
    for z in (22,31): px=int(round(float(PX(z))))+(3 if z==22 else -4); yy=surf(px,z); fence(px,yy,z); lantern(px,yy+1,z)
DOOR=[]
def forest():
    r=random.Random(21); pts=[]
    def ok(x,z,d):
        for (a,b) in TRUNKS:
            if abs(a-x)<d and abs(b-z)<d and math.hypot(a-x,b-z)<d: return False
        return True
    fixed=[(-9,-16,9,3),(-2,-17,11,3),(5,-16,9,3),(-15,-15,10,3),(-26,-13,11,3),(-28,3,10,3),(-23,11,11,3),(-20,19,10,3),(-12,20,11,3),(26,7,9,3),(17,20,10,3),(9,22,10,3),(-4,22,9,3),(25,17,11,3)]
    for (x,z,h,rd) in fixed: spruce(x,z,h,rd,2+(x&1),x*31+z)
    n=0
    for _ in range(14000):
        a=r.random()*2*math.pi; rad=23+ (r.random()**.8)*80; x=int(math.cos(a)*rad); z=int(math.sin(a)*rad)+2
        if abs(x)>OX-5 or abs(z)>OZ-5: continue
        rr=math.hypot(x,z-2); 
        if rr<25 or (-26<x<-12 and -12<z<3) or (abs(x)<24 and -13<z<18): continue
        if 12<z<46 and abs(x-float(PX(z)))<4.2: continue
        if z>=40 and mine[x+OX,z+OZ]>.02: continue
        if SURF[x+OX,z+OZ]!='grass' or surf(x,z)<0 or lake[x+OX,z+OZ]<24: continue
        ang=math.degrees(math.atan2(x-6,-(z+2)))
        if 18<ang<78 and rr<52 and r.random()<.93: continue
        if rr<31: continue
        d=4.1 if rr<50 else 4.6 if rr<75 else 5.0
        if not ok(x,z,d): continue
        if r.random()<.86: spruce(x,z,(r.randint(8,12) if rr<46 else r.randint(9,15)),3 if r.random()<.75 else 2,r.randint(1,3),x*977+z)
        else: oak(x,z,r.randint(5,7),x*31+z*7,'birch' if r.random()<.4 else 'oak')
        n+=1
    print('trees',n+len(fixed))
def clear_path():
    k=0; lv=[reg.name[n] for n in('spruce_leaves','oak_leaves','birch_leaves')]
    for z in range(12,48):
        c=float(PX(z+.5))
        for x in range(int(c)-5,int(c)+6):
            if abs(x+.5-c)<3.0:
                for y in range(0,5):
                    if get(x,y,z) in lv: W[x+OX,y+OY,z+OZ]=0; k+=1
    print('cleared leaves',k)
def flora():
    r=random.Random(99); g=GRASS; free=lambda x,z: get(x,surf(x,z),z)==0 and get(x,surf(x,z)-1,z)==reg.name['grass'] and (x,surf(x,z),z) not in FENCE
    keepout=[(-3.5,12.5,2.4),(1.6,-2,3.0),(1.4,1,2.6),(.5,2.5,3.4),(4,-5.5,2.2),(0,-5.5,2.4),(-4,-5.5,2.2),(5,9,2.6),(-5,9.5,3.6),(6.5,7.5,2.4),(2.5,11,3.4),(13.2,.6,2.6),(-8,9.5,3.0)]
    for x in range(-70,71):
        for z in range(-70,71):
            if surf(x,z)<0 or not free(x,z): continue
            y=surf(x,z); rr=math.hypot(x,z-2); 
            if any(math.hypot(x+.5-a,z+.5-b)<c for a,b,c in keepout) or (x,z) in KEEP: continue
            yard=(-12<x<21 and -7<z<16); q=r.random(); bee=math.hypot(x-14,z-1)
            if bee<7.5 and yard:
                if q<.16: plant(x,y,z,r.choice(['poppy','poppy','dandelion','cornflower','oxeye_daisy','azure_bluet'])); continue
                if q<.30: plant(x,y,z,'short_grass',g); continue
            elif yard:
                if q<.045: plant(x,y,z,'short_grass',g)
                elif q<.058: plant(x,y,z,r.choice(['dandelion','poppy','azure_bluet','oxeye_daisy']))
                continue
            elif rr<62:
                c=vn[x+OX,z+OZ]; 
                if q<.10+c*.34: plant(x,y,z,'short_grass' if r.random()<.7 else 'fern',g)
                elif q<.14+c*.40: tall(x,y,z,'tall_grass' if r.random()<.55 else 'large_fern',g)
                elif q<.155+c*.40: plant(x,y,z,r.choice(['sweet_berry_bush_stage3','poppy','dandelion','bush'] if r.random()<.8 else ['oxeye_daisy']),(1,1,1) )
            elif q<.12: plant(x,y,z,'short_grass',g)
vn=vnoise(X,Zz,11,8)
KEEP=set()

# ---------------------------------------------------------------- lighting + meshing
LF={}
def light_fields():
    op=np.array(reg.op,np.uint8)[W]; op|=SOLID_EXTRA; lv=np.isin(W,[reg.name[n] for n in('spruce_leaves','oak_leaves','birch_leaves')])
    sky=np.zeros(W.shape,F32); cur=np.ones((NX,NZ),F32)
    for y in range(NY-1,-1,-1):
        cur=np.where(op[:,y,:]>0,0,np.where(lv[:,y,:],np.maximum(0,cur-1/15),cur)); sky[:,y,:]=cur
    dec=np.where(lv,2/15,1/15).astype(F32)
    for _ in range(14):
        m=np.zeros_like(sky); m[1:]=np.maximum(m[1:],sky[:-1]); m[:-1]=np.maximum(m[:-1],sky[1:]); m[:,1:]=np.maximum(m[:,1:],sky[:,:-1]); m[:,:-1]=np.maximum(m[:,:-1],sky[:,1:]); m[:,:,1:]=np.maximum(m[:,:,1:],sky[:,:,:-1]); m[:,:,:-1]=np.maximum(m[:,:,:-1],sky[:,:,1:])
        sky=np.where(op>0,0,np.maximum(sky,m-dec))
    q=op.copy(); q[lv&(op==0)]=2; q=np.ascontiguousarray(q)
    def fl(seeds):
        o=np.zeros(W.shape,F32)
        if seeds: s=np.array([[x+OX,y+OY,z+OZ,l] for x,y,z,l in seeds],F32); L.flood(_u(q),NX,NY,NZ,_f(s),len(s),_f(o))
        return o
    LF.update(op=op,occ=np.array(reg.occ,np.uint8)[W],sky=sky,A=fl(EMIT_A),B=fl(EMIT_B),C=fl(EMIT_C)); LF['F']=np.stack([LF['sky'],LF['A'],LF['B'],LF['C']],-1)
def smp(p,n=None,off=.35,ao=True):
    """trilinear light at points (m,3) -> (m,4) light, (m,) ao"""
    q=p+(n*off if n is not None else 0); g=q+np.array([OX,OY,OZ])-.5; i=np.floor(g).astype(int); f=g-i; F=LF['F'];op=LF['op'];oc=LF['occ']; num=np.zeros((len(p),4));den=np.zeros(len(p))+1e-6;a=np.zeros(len(p)); far=np.zeros((len(p),4))
    for dx in(0,1):
        for dy in(0,1):
            for dz in(0,1):
                X_=np.clip(i[:,0]+dx,0,NX-1);Y_=np.clip(i[:,1]+dy,0,NY-1);Z_=np.clip(i[:,2]+dz,0,NZ-1); w=(f[:,0] if dx else 1-f[:,0])*(f[:,1] if dy else 1-f[:,1])*(f[:,2] if dz else 1-f[:,2])
                o=op[X_,Y_,Z_]>0; num+=F[X_,Y_,Z_]*(w*~o)[:,None]; den+=w*~o; a+=w*np.where(oc[X_,Y_,Z_]>0,.2,1.); far=np.maximum(far,F[X_,Y_,Z_])
    l=num/den[:,None]; bad=den<.02; l[bad]=far[bad]; return l,(a if ao else np.ones(len(p)))
MESH={}
CORN={k:None for k in FN}
_c={'u':((0,1,0),(0,1,1),(1,1,1),(1,1,0)),'d':((0,0,1),(0,0,0),(1,0,0),(1,0,1)),'n':((1,1,0),(1,0,0),(0,0,0),(0,1,0)),'s':((0,1,1),(0,0,1),(1,0,1),(1,1,1)),'w':((0,1,0),(0,0,0),(0,0,1),(0,1,1)),'e':((1,1,1),(1,0,1),(1,0,0),(1,1,0))}
SH=dict(u=1.,d=.5,n=.8,s=.8,w=.6,e=.6)
def mesh_world():
    ft=np.array(reg.ft);op=np.array(reg.op);tint=np.array(reg.tint,F32);glow=np.array(reg.glow,F32)
    pw=np.pad(W,1); po=np.pad(LF['op'],1); pc=np.pad(LF['occ'],1); pf=np.pad(LF['F'],((1,1),(1,1),(1,1),(0,0))); pf[:,-1,:,0]=1
    lvs=np.zeros(len(op),bool); 
    for n in('spruce_leaves','oak_leaves','birch_leaves'): lvs[reg.name[n]]=True
    isL=lvs[pw]; exposed=np.zeros(pw.shape,bool); air=(pw==0)
    for ax in range(3):
        for s_ in(1,-1): exposed|=np.roll(air,s_,ax)
    cubes=(pw>0); Pp=[];Ll=[];Tt=[];Ff=[];Gg=[]
    rotset=np.zeros(len(op),bool); 
    for n in('grass','dirt','sand','coarse_dirt','podzol','gravel','moss_block'): rotset[reg.name[n]]=True
    gn=1+.10*(np.pad(vnoise(X,Zz,6,31),((1,2),(1,2)),mode='edge')-.5)+.07*(np.pad(vnoise(X,Zz,2.3,32),((1,2),(1,2)),mode='edge')-.5)
    UV=np.array([(0,0),(0,16),(16,16),(16,0)],F32)
    for fi,k in enumerate(FN):
        n=DIR[k]; nb=tuple(slice(1+n[a],pw.shape[a]-1+n[a]) for a in range(3)); core=(slice(1,-1),)*3; me=pw[core]; nW=pw[nb]; no=op[nW]>0
        vis=(me>0)&~no&~(isL[core]&isL[nb]); inner=isL[core]&isL[nb]&(exposed[core]|exposed[nb]) if k in 'use' else np.zeros_like(vis)
        # hide faces at world border and bottom
        vis[0]&=k!='w';vis[-1]&=k!='e';vis[:,:,0]&=k!='n';vis[:,:,-1]&=k!='s'; 
        if k=='d': vis[:,0]=False
        for vv,fl_ in((vis,0),(inner,DS)):
            i,j,l=np.nonzero(vv); m=len(i)
            if not m: continue
            ids=me[i,j,l]; ax=[a for a in range(3) if n[a]!=0][0]; ot=[a for a in range(3) if a!=ax]; base=np.stack([i,j,l],1)+1; f=base+np.array(n)
            pos=np.empty((m,4,3),F32); lit=np.empty((m,4,7),F32); uv=np.repeat(UV[None],m,0).copy()
            if k in 'ud':
                r=(i*73856093^j*19349663^l*83492791)%4; r=np.where(rotset[ids],r,0); idx=(np.arange(4)[None]+r[:,None])%4; uv=UV[idx]
            ff=pf[f[:,0],f[:,1],f[:,2]]
            for c in range(4):
                o=np.array(_c[k][c]); pos[:,c]=np.stack([i,j,l],1)-np.array([OX,OY,OZ])+o; e1=np.zeros(3,int);e2=np.zeros(3,int); e1[ot[0]]=1 if o[ot[0]] else -1; e2[ot[1]]=1 if o[ot[1]] else -1
                s1=f+e1;s2=f+e2;cr=f+e1+e2; g=lambda A,q:A[np.clip(q[:,0],0,A.shape[0]-1),np.clip(q[:,1],0,A.shape[1]-1),np.clip(q[:,2],0,A.shape[2]-1)]
                c0,c1,c2,c3=g(pc,f)>0,g(pc,s1)>0,g(pc,s2)>0,g(pc,cr)>0; c3=c3|(c1&c2); ao=(np.where(c0,.2,1)+np.where(c1,.2,1)+np.where(c2,.2,1)+np.where(c3,.2,1))/4
                l0=ff; b1,b2=g(po,s1)>0,g(po,s2)>0; l1=np.where(b1[:,None],ff,g(pf,s1)); l2=np.where(b2[:,None],ff,g(pf,s2)); b3=(g(po,cr)>0)|(b1&b2); l3=np.where(b3[:,None],ff,g(pf,cr)); li=(l0+l1+l2+l3)/4
                if fl_: ao=np.maximum(ao,.62)
                t=tint[ids,fi]; ist=(t[:,0]!=1)|(t[:,1]!=1); nn=np.where(ist,gn[np.clip(i+o[0],0,NX),np.clip(l+o[2],0,NZ)],1.)
                lit[:,c,:3]=t*(ao*SH[k]*nn)[:,None]; lit[:,c,3:]=li
            Pp.append(np.concatenate([pos,uv],-1));Ll.append(lit);Tt.append(ft[ids,fi].astype(np.int32));Ff.append(np.full(m,fl_,np.int32));Gg.append(glow[ids])
    sps=list(SP); 
    for (x,y,z) in FENCE:
        c=[d for d in 'nswe' if (x+DIR[d][0],y,z+DIR[d][2]) in FENCE or op[get(x+DIR[d][0],y,z+DIR[d][2])]>0]; sps.append(xform(fence_mesh(FTYPE[(x,y,z)],c).bake(),Tr(x,y,z)))
    S=join(sps); n=S.k; pos=S.p.reshape(-1,3); nn=np.repeat(S.n,4,0); ds=np.repeat((S.f&DS)>0,4); cen=np.repeat(S.p.mean(1),4,0)
    li,ao=smp(np.where(ds[:,None],cen,pos),np.where(ds[:,None],0,nn),.35); ao=np.where(ds,1,np.clip(ao*1.12,0,1)); sh=shade_blk(nn); lit=np.empty((n*4,7),F32); em=np.repeat(S.g>0,4); lit[:,:3]=np.repeat(S.c,4,0)*np.where(em,1,ao*sh)[:,None]; lit[:,3:]=li
    Pp.append(np.concatenate([S.p.astype(F32),S.uv],-1));Ll.append(lit.reshape(n,4,7));Tt.append(S.t);Ff.append(S.f);Gg.append(S.g)
    P_=np.concatenate(Pp);L_=np.concatenate(Ll);T_=np.concatenate(Tt);F_=np.concatenate(Ff);G_=np.concatenate(Gg)
    cx=np.floor(P_[:,:,0].mean(1)/12).astype(int)+40;cz=np.floor(P_[:,:,2].mean(1)/12).astype(int)+40;cid=cx*200+cz; o=np.argsort(cid,kind='stable'); P_,L_,T_,F_,G_,cid=P_[o],L_[o],T_[o],F_[o],G_[o],cid[o]
    st=np.concatenate([[0],np.nonzero(np.diff(cid))[0]+1,[len(cid)]]).astype(np.int32); P_,L_=np.ascontiguousarray(P_.astype(F32)),np.ascontiguousarray(L_)
    MESH['id']=L.mesh_add(_f(P_),_f(L_),_i(np.ascontiguousarray(T_)),_i(np.ascontiguousarray(F_)),_f(np.ascontiguousarray(G_.astype(F32))),len(T_),_i(st),len(st)-1); print('quads',len(T_),'chunks',len(st)-1)
def water_quads():
    """water surface + animated texture handled per frame"""
    m=(H<-0.5)&(lake<22); i,k=np.nonzero(m); n=len(i); V=np.empty((n,4,8),F32); o=np.array([(0,0),(0,1),(1,1),(1,0)]); 
    for c in range(4): V[:,c,0]=i-OX+o[c,0];V[:,c,1]=-.115;V[:,c,2]=k-OZ+o[c,1];V[:,c,3]=o[c,0]*16;V[:,c,4]=o[c,1]*16
    d=np.minimum(4,-1-H[i,k]+1); return V,d
def setup():
    import time; t=time.time(); build(); forest(); clear_path(); flora(); print('build %.1f'%(time.time()-t)); light_fields(); print('light %.1f'%(time.time()-t)); mesh_world(); print('mesh %.1f'%(time.time()-t))
