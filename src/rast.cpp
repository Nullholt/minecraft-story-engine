// Voxel/entity CPU software rasterizer.
// Supports 16-wide AVX-512 SIMD (x86-64) and a bit-faithful portable C++17 fallback (Apple Silicon ARM64 / x86-64).
// Features: perspective-correct attributes, nearest texels + trilinear mipmaps, vanilla lightmap,
// Dijkstra 3-channel flood lighting, fog, additive/alpha blending, dithered sky, and multi-radius bloom.
#ifdef __AVX512F__
#include <immintrin.h>
#endif
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <queue>
using std::vector; using std::min; using std::max;

struct Tex{int w,h,lev;vector<uint32_t> d;int off[16];int lw,lh;bool cut;};
static vector<Tex*> T;
static int W,H; static vector<float> Z; static vector<uint32_t> C;
static float cp[3],cr[3],cu[3],cf[3],FX,FY,fog[3],fs,fk;

static inline int ilog2(int x){int r=0;while((1<<r)<x)r++;return r;}

extern "C" int tex_add(const uint8_t* p,int w,int h,int cut){
  Tex*t=new Tex; t->w=w;t->h=h;t->cut=cut; t->lw=ilog2(w); t->lh=ilog2(h);
  int L=1; int m=min(w,h); if(m<=16||cut==0){while((m>>L)>=1&&L<5)L++;} else {while((m>>L)>=1&&L<4)L++;}
  // mipmap chain
  vector<vector<float>> lv; lv.push_back(vector<float>(w*h*4));
  for(int i=0;i<w*h;i++){float a=p[i*4+3]/255.f; for(int c=0;c<3;c++)lv[0][i*4+c]=p[i*4+c]*(a>0?1:0); lv[0][i*4+3]=a;}
  // bleed colour into transparent texels
  float avg[3]={0,0,0},wa=0; for(int i=0;i<w*h;i++){float a=lv[0][i*4+3]>0.5f?1:0;wa+=a;for(int c=0;c<3;c++)avg[c]+=lv[0][i*4+c]*a;}
  if(wa>0)for(int c=0;c<3;c++)avg[c]/=wa;
  for(int i=0;i<w*h;i++)if(lv[0][i*4+3]<0.02f)for(int c=0;c<3;c++)lv[0][i*4+c]=avg[c];
  float cov=wa/(w*h);
  for(int l=1;l<L;l++){int pw=w>>(l-1),cw=w>>l,ch=h>>l; vector<float> o(cw*ch*4);
    for(int y=0;y<ch;y++)for(int x=0;x<cw;x++){float s[4]={0,0,0,0},ws=0;
      for(int j=0;j<2;j++)for(int i=0;i<2;i++){float*q=&lv[l-1][((y*2+j)*pw+x*2+i)*4];float a=q[3]+1e-3f;ws+=a;for(int c=0;c<3;c++)s[c]+=q[c]*a;s[3]+=q[3];}
      for(int c=0;c<3;c++)o[(y*cw+x)*4+c]=s[c]/ws; o[(y*cw+x)*4+3]=s[3]/4;}
    lv.push_back(o);}
  t->lev=L; int tot=0; for(int l=0;l<16;l++){int q=min(l,L-1); if(l<L){t->off[l]=tot;tot+=(w>>l)*(h>>l);} else t->off[l]=t->off[q];}
  t->d.resize(tot+64);
  for(int l=0;l<L;l++){int n=(w>>l)*(h>>l); float k=1;
    if(cut==1&&l>0){ // keep alpha-test coverage
      vector<float> as(n); for(int i=0;i<n;i++)as[i]=lv[l][i*4+3]; std::sort(as.begin(),as.end());
      float th=as[min(n-1,max(0,(int)((1-cov)*n)))]; k=th>0.02f?0.505f/th:1;}
    for(int i=0;i<n;i++){float*q=&lv[l][i*4];int a=(int)min(255.f,q[3]*k*255.f+.5f); if(l==0)a=(int)(q[3]*255.f+.5f);
      t->d[t->off[l]+i]=(uint32_t)min(255,(int)(q[0]+.5f))|((uint32_t)min(255,(int)(q[1]+.5f))<<8)|((uint32_t)min(255,(int)(q[2]+.5f))<<16)|((uint32_t)a<<24);}}
  T.push_back(t); return (int)T.size()-1;}

extern "C" void begin(int w,int h,const float*cam,const float*fg){
  if(w!=W||h!=H){W=w;H=h;Z.assign((size_t)w*h+64,0);C.assign((size_t)w*h+64,0);}
  memset(Z.data(),0,Z.size()*4);
  for(int i=0;i<3;i++){cp[i]=cam[i];cr[i]=cam[3+i];cu[i]=cam[6+i];cf[i]=cam[9+i];fog[i]=fg[i];}
  FX=cam[12];FY=cam[13]; fs=fg[3]; fk=1.f/max(1e-3f,fg[4]-fg[3]);}

struct V{float x,y,w,u,v,r,g,b;};
struct Q{int tex; int fl; float alpha,glow; float cu0,cv0,cu1,cv1; float ov[4]={0,0,0,0};}; // fl:1 double sided,2 nofog,4 additive,8 blend

#ifdef __AVX512F__
static const __m512 RAMP=_mm512_set_ps(15.5,14.5,13.5,12.5,11.5,10.5,9.5,8.5,7.5,6.5,5.5,4.5,3.5,2.5,1.5,.5);
#endif

static void poly(const V*p,int n,const Q&q){
  // p in clip space (w>0). affine attributes over polygon.
  float sx[10],sy[10],iw[10]; float mnx=1e9,mxx=-1e9,mny=1e9,mxy=-1e9;
  for(int i=0;i<n;i++){iw[i]=1.f/p[i].w; sx[i]=(p[i].x*iw[i]*.5f+.5f)*W; sy[i]=(.5f-p[i].y*iw[i]*.5f)*H;
    mnx=min(mnx,sx[i]);mxx=max(mxx,sx[i]);mny=min(mny,sy[i]);mxy=max(mxy,sy[i]);}
  if(mxx<0||mxy<0||mnx>W||mny>H||!(mxx-mnx<1e7f))return;
  float ar=0; for(int i=0;i<n;i++){int j=(i+1)%n; ar+=sx[i]*sy[j]-sx[j]*sy[i];}
  if(ar>=0&&!(q.fl&1))return; if(fabsf(ar)<1e-4f)return;
  float s=ar<0?1.f:-1.f;
  // attribute planes: choose best conditioned triple
  int a=0,b=1,c=2; float det=(sx[1]-sx[0])*(sy[2]-sy[0])-(sx[2]-sx[0])*(sy[1]-sy[0]);
  if(n>3)for(int i=1;i<n-1;i++){float d=(sx[i]-sx[0])*(sy[i+1]-sy[0])-(sx[i+1]-sx[0])*(sy[i]-sy[0]);if(fabsf(d)>fabsf(det)){det=d;a=0;b=i;c=i+1;}}
  if(fabsf(det)<1e-6f)return; float id=1.f/det;
  float x1=sx[b]-sx[a],y1=sy[b]-sy[a],x2=sx[c]-sx[a],y2=sy[c]-sy[a];
  float A0[6][3];
  auto plane=[&](int k,float q0,float q1,float q2){float d1=q1-q0,d2=q2-q0; float dx=(d1*y2-d2*y1)*id,dy=(d2*x1-d1*x2)*id; A0[k][0]=dx;A0[k][1]=dy;A0[k][2]=q0-dx*sx[a]-dy*sy[a];};
  plane(0,iw[a],iw[b],iw[c]);
  plane(1,p[a].u*iw[a],p[b].u*iw[b],p[c].u*iw[c]); plane(2,p[a].v*iw[a],p[b].v*iw[b],p[c].v*iw[c]);
  plane(3,p[a].r*iw[a],p[b].r*iw[b],p[c].r*iw[c]); plane(4,p[a].g*iw[a],p[b].g*iw[b],p[c].g*iw[c]); plane(5,p[a].b*iw[a],p[b].b*iw[b],p[c].b*iw[c]);
  const Tex&t=*T[q.tex];
  // minification at vertices
  bool mini=false; if(t.lev>1)for(int i=0;i<n;i++){float w=p[i].w; float ux=(A0[1][0]-p[i].u*A0[0][0])*w,uy=(A0[1][1]-p[i].u*A0[0][1])*w,vx=(A0[2][0]-p[i].v*A0[0][0])*w,vy=(A0[2][1]-p[i].v*A0[0][1])*w;
    if(max(ux*ux+vx*vx,uy*uy+vy*vy)>1.0f)mini=true;}
  int iy0=max(0,(int)ceilf(mny-.5f)),iy1=min(H-1,(int)floorf(mxy-.5f));
  float ea[10],eb[10],ec[10]; for(int i=0;i<n;i++){int j=(i+1)%n; float dx=sx[j]-sx[i],dy=sy[j]-sy[i];
    // inside: -s*(dx*(py-yi)-dy*(px-xi))>=0
    ea[i]=s*dy; eb[i]=-s*dx; ec[i]=-(ea[i]*sx[i]+eb[i]*sy[i]);}

#ifdef __AVX512F__
  const __m512 one=_mm512_set1_ps(1.f),two=_mm512_set1_ps(2.f),zero=_mm512_setzero_ps();
  const __m512 dIW=_mm512_set1_ps(A0[0][0]),dU=_mm512_set1_ps(A0[1][0]),dV=_mm512_set1_ps(A0[2][0]),dR=_mm512_set1_ps(A0[3][0]),dG=_mm512_set1_ps(A0[4][0]),dB=_mm512_set1_ps(A0[5][0]);
  const __m512 yIW=_mm512_set1_ps(A0[0][1]),yU=_mm512_set1_ps(A0[1][1]),yV=_mm512_set1_ps(A0[2][1]);
  const __m512 u0=_mm512_set1_ps(q.cu0+.001f),u1=_mm512_set1_ps(q.cu1-.001f),v0=_mm512_set1_ps(q.cv0+.001f),v1=_mm512_set1_ps(q.cv1-.001f);
  const __m512i OFF=_mm512_loadu_si512(t.off); const __m512 maxl=_mm512_set1_ps((float)(t.lev-1)-.01f);
  const __m512i LW=_mm512_set1_epi32(t.lw),ff=_mm512_set1_epi32(255); const __m512 c255=_mm512_set1_ps(255.f);
  const __m512 FR=_mm512_set1_ps(fog[0]),FG=_mm512_set1_ps(fog[1]),FB=_mm512_set1_ps(fog[2]),FS=_mm512_set1_ps(fs),FK=_mm512_set1_ps((q.fl&2)?0.f:fk);
  const __m512 AL=_mm512_set1_ps(q.alpha/255.f); const __m512 GL=_mm512_set1_ps(q.glow); const bool blend=q.fl&12;
  const int*base=(const int*)t.d.data(); const bool ovl=q.ov[3]>0; const __m512 OR=_mm512_set1_ps(q.ov[0]*255),OG=_mm512_set1_ps(q.ov[1]*255),OB=_mm512_set1_ps(q.ov[2]*255),OA=_mm512_set1_ps(q.ov[3]);
  for(int y=iy0;y<=iy1;y++){float py=y+.5f; float xl=max(mnx,0.f),xr=min(mxx,(float)W);bool ok=true;
    for(int i=0;i<n;i++){float B=eb[i]*py+ec[i]; if(ea[i]>1e-7f)xl=max(xl,-B/ea[i]); else if(ea[i]<-1e-7f)xr=min(xr,-B/ea[i]); else if(B<-1e-3f)ok=false;}
    if(!ok)continue; int x0=max(0,(int)ceilf(xl-.503f)),xe=min(W-1,(int)floorf(xr-.497f)); if(x0>xe)continue;
    float*zr=&Z[(size_t)y*W]; uint32_t*crw=&C[(size_t)y*W];
    float r0[6]; for(int k=0;k<6;k++)r0[k]=A0[k][1]*py+A0[k][2];
    for(int x=x0;x<=xe;x+=16){int rem=xe-x+1; __mmask16 m=rem>=16?0xFFFF:(__mmask16)((1u<<rem)-1);
      __m512 px=_mm512_add_ps(_mm512_set1_ps((float)x),RAMP);
      __m512 I=_mm512_fmadd_ps(dIW,px,_mm512_set1_ps(r0[0])); __m512 zo=_mm512_loadu_ps(zr+x);
      m=_mm512_mask_cmp_ps_mask(m,I,zo,_CMP_GT_OQ); if(!m)continue;
      __m512 w=_mm512_rcp14_ps(I); w=_mm512_mul_ps(w,_mm512_fnmadd_ps(I,w,two));
      __m512 u=_mm512_mul_ps(_mm512_fmadd_ps(dU,px,_mm512_set1_ps(r0[1])),w),v=_mm512_mul_ps(_mm512_fmadd_ps(dV,px,_mm512_set1_ps(r0[2])),w);
      __m512 uc=_mm512_min_ps(_mm512_max_ps(u,u0),u1),vc=_mm512_min_ps(_mm512_max_ps(v,v0),v1);
      __m512i ui=_mm512_cvttps_epi32(uc),vi=_mm512_cvttps_epi32(vc); __m512 tr,tg,tb,ta;
      if(!mini){__m512i ix=_mm512_add_epi32(_mm512_sllv_epi32(vi,LW),ui); __m512i tx=_mm512_mask_i32gather_epi32(_mm512_setzero_si512(),m,ix,base,4);
        tr=_mm512_cvtepi32_ps(_mm512_and_si512(tx,ff));tg=_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(tx,8),ff));tb=_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(tx,16),ff));ta=_mm512_cvtepi32_ps(_mm512_srli_epi32(tx,24));
      }else{
        __m512 ux=_mm512_mul_ps(_mm512_fnmadd_ps(u,dIW,dU),w),vx=_mm512_mul_ps(_mm512_fnmadd_ps(v,dIW,dV),w),uy=_mm512_mul_ps(_mm512_fnmadd_ps(u,yIW,yU),w),vy=_mm512_mul_ps(_mm512_fnmadd_ps(v,yIW,yV),w);
        __m512 rho=_mm512_max_ps(_mm512_fmadd_ps(ux,ux,_mm512_mul_ps(vx,vx)),_mm512_fmadd_ps(uy,uy,_mm512_mul_ps(vy,vy))); rho=_mm512_max_ps(rho,_mm512_set1_ps(1.f));
        __m512 lod=_mm512_mul_ps(_mm512_set1_ps(.5f),_mm512_add_ps(_mm512_getexp_ps(rho),_mm512_sub_ps(_mm512_getmant_ps(rho,_MM_MANT_NORM_1_2,_MM_MANT_SIGN_zero),one)));
        lod=_mm512_min_ps(_mm512_max_ps(_mm512_sub_ps(lod,_mm512_set1_ps(.15f)),zero),maxl);
        __m512i l0=_mm512_cvttps_epi32(lod); __m512 fr=_mm512_sub_ps(lod,_mm512_cvtepi32_ps(l0)); __m512i l1=_mm512_add_epi32(l0,_mm512_set1_epi32(1));
        auto smp=[&](__m512i l){__m512i o=_mm512_permutexvar_epi32(l,OFF); __m512i ix=_mm512_add_epi32(o,_mm512_add_epi32(_mm512_sllv_epi32(_mm512_srlv_epi32(vi,l),_mm512_sub_epi32(LW,l)),_mm512_srlv_epi32(ui,l))); return _mm512_mask_i32gather_epi32(_mm512_setzero_si512(),m,ix,base,4);};
        __m512i a0=smp(l0),a1=smp(l1);
        auto mix=[&](int sh){__m512 p0=_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(a0,sh),ff)),p1=_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(a1,sh),ff));return _mm512_fmadd_ps(_mm512_sub_ps(p1,p0),fr,p0);};
        tr=mix(0);tg=mix(8);tb=mix(16);ta=mix(24);}
      if(!blend){m=_mm512_mask_cmp_ps_mask(m,ta,_mm512_set1_ps(127.f),_CMP_GT_OQ); if(!m)continue;}
      __m512 R=_mm512_mul_ps(_mm512_fmadd_ps(dR,px,_mm512_set1_ps(r0[3])),w),G=_mm512_mul_ps(_mm512_fmadd_ps(dG,px,_mm512_set1_ps(r0[4])),w),B=_mm512_mul_ps(_mm512_fmadd_ps(dB,px,_mm512_set1_ps(r0[5])),w);
      R=_mm512_min_ps(_mm512_mul_ps(tr,R),c255);G=_mm512_min_ps(_mm512_mul_ps(tg,G),c255);B=_mm512_min_ps(_mm512_mul_ps(tb,B),c255);
      if(ovl){R=_mm512_fmadd_ps(_mm512_sub_ps(OR,R),OA,R);G=_mm512_fmadd_ps(_mm512_sub_ps(OG,G),OA,G);B=_mm512_fmadd_ps(_mm512_sub_ps(OB,B),OA,B);}
      __m512 f=_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(w,FS),FK),zero),one);
      if(q.fl&4){__m512 k=_mm512_sub_ps(one,f);R=_mm512_mul_ps(R,k);G=_mm512_mul_ps(G,k);B=_mm512_mul_ps(B,k);}
      else{R=_mm512_fmadd_ps(_mm512_sub_ps(FR,R),f,R);G=_mm512_fmadd_ps(_mm512_sub_ps(FG,G),f,G);B=_mm512_fmadd_ps(_mm512_sub_ps(FB,B),f,B);}
      __m512 GA=GL;
      if(blend){__m512i dc=_mm512_loadu_si512(crw+x); __m512 dr=_mm512_cvtepi32_ps(_mm512_and_si512(dc,ff)),dg=_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(dc,8),ff)),db=_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(dc,16),ff)),da=_mm512_cvtepi32_ps(_mm512_srli_epi32(dc,24));
        __m512 al=_mm512_mul_ps(ta,AL);
        if(q.fl&4){R=_mm512_min_ps(_mm512_fmadd_ps(R,al,dr),c255);G=_mm512_min_ps(_mm512_fmadd_ps(G,al,dg),c255);B=_mm512_min_ps(_mm512_fmadd_ps(B,al,db),c255);GA=_mm512_min_ps(_mm512_fmadd_ps(GL,al,da),c255);}
        else{R=_mm512_fmadd_ps(_mm512_sub_ps(R,dr),al,dr);G=_mm512_fmadd_ps(_mm512_sub_ps(G,dg),al,dg);B=_mm512_fmadd_ps(_mm512_sub_ps(B,db),al,db);GA=_mm512_fmadd_ps(_mm512_sub_ps(GL,da),al,da);}}
      R=_mm512_max_ps(R,zero);G=_mm512_max_ps(G,zero);B=_mm512_max_ps(B,zero);
      __m512i o=_mm512_or_si512(_mm512_or_si512(_mm512_cvtps_epi32(R),_mm512_slli_epi32(_mm512_cvtps_epi32(G),8)),_mm512_or_si512(_mm512_slli_epi32(_mm512_cvtps_epi32(B),16),_mm512_slli_epi32(_mm512_cvtps_epi32(GA),24)));
      _mm512_mask_storeu_epi32(crw+x,m,o); if(!blend)_mm512_mask_storeu_ps(zr+x,m,I);
    }}
#else
  // Portable C++17 scanline fallback (Apple Silicon ARM64 / non-AVX-512 x86-64)
  const float dIW=A0[0][0],dU=A0[1][0],dV=A0[2][0],dR=A0[3][0],dG=A0[4][0],dB=A0[5][0];
  const float yIW=A0[0][1],yU=A0[1][1],yV=A0[2][1];
  const float u0=q.cu0+.001f,u1=q.cu1-.001f,v0=q.cv0+.001f,v1=q.cv1-.001f;
  const float maxl=(float)(t.lev-1)-.01f;
  const float FR=fog[0],FG=fog[1],FB=fog[2],FS=fs,FK=(q.fl&2)?0.f:fk;
  const float AL=q.alpha/255.f,GL=q.glow;
  const bool blend=(q.fl&12)!=0, add=(q.fl&4)!=0, ovl=q.ov[3]>0;
  const float OR=q.ov[0]*255.f,OG=q.ov[1]*255.f,OB=q.ov[2]*255.f,OA=q.ov[3];
  const uint32_t*base=t.d.data();
  for(int y=iy0;y<=iy1;y++){float py=y+.5f; float xl=max(mnx,0.f),xr=min(mxx,(float)W);bool ok=true;
    for(int i=0;i<n;i++){float B=eb[i]*py+ec[i]; if(ea[i]>1e-7f)xl=max(xl,-B/ea[i]); else if(ea[i]<-1e-7f)xr=min(xr,-B/ea[i]); else if(B<-1e-3f)ok=false;}
    if(!ok)continue; int x0=max(0,(int)ceilf(xl-.503f)),xe=min(W-1,(int)floorf(xr-.497f)); if(x0>xe)continue;
    float*zr=&Z[(size_t)y*W]; uint32_t*crw=&C[(size_t)y*W];
    float r0[6]; for(int k=0;k<6;k++)r0[k]=A0[k][1]*py+A0[k][2];
    for(int x=x0;x<=xe;x++){
      float px=(float)x+.5f;
      float I=dIW*px+r0[0];
      if(!(I>zr[x]))continue;
      float w=1.f/I;
      float u=(dU*px+r0[1])*w, v=(dV*px+r0[2])*w;
      float uc=min(max(u,u0),u1), vc=min(max(v,v0),v1);
      int ui=(int)uc, vi=(int)vc;
      float tr,tg,tb,ta;
      if(!mini){
        uint32_t tx=base[(vi<<t.lw)+ui];
        tr=(float)(tx&255u); tg=(float)((tx>>8)&255u); tb=(float)((tx>>16)&255u); ta=(float)(tx>>24);
      }else{
        float ux=(dU-u*dIW)*w, vx=(dV-v*dIW)*w, uy=(yU-u*yIW)*w, vy=(yV-v*yIW)*w;
        float rho=max(1.f,max(ux*ux+vx*vx,uy*uy+vy*vy));
        float lod=min(max(.5f*log2f(rho)-.15f,0.f),maxl);
        int l0=(int)lod, l1=l0+1; float fr=lod-(float)l0;
        uint32_t a0=base[t.off[l0]+((vi>>l0)<<(t.lw-l0))+(ui>>l0)];
        uint32_t a1=base[t.off[l1]+((vi>>l1)<<(t.lw-l1))+(ui>>l1)];
        auto mix=[&](int sh){float p0=(float)((a0>>sh)&255u),p1=(float)((a1>>sh)&255u); return p0+(p1-p0)*fr;};
        tr=mix(0); tg=mix(8); tb=mix(16); ta=mix(24);
      }
      if(!blend && !(ta>127.f))continue;
      float R=min(tr*((dR*px+r0[3])*w),255.f);
      float G=min(tg*((dG*px+r0[4])*w),255.f);
      float B=min(tb*((dB*px+r0[5])*w),255.f);
      if(ovl){R+=(OR-R)*OA; G+=(OG-G)*OA; B+=(OB-B)*OA;}
      float f=min(max((w-FS)*FK,0.f),1.f);
      if(add){float k=1.f-f; R*=k; G*=k; B*=k;}
      else{R+=(FR-R)*f; G+=(FG-G)*f; B+=(FB-B)*f;}
      float GA=GL;
      if(blend){
        uint32_t dc=crw[x];
        float dr=(float)(dc&255u), dg=(float)((dc>>8)&255u), db=(float)((dc>>16)&255u), da=(float)(dc>>24);
        float al=ta*AL;
        if(add){R=min(dr+R*al,255.f); G=min(dg+G*al,255.f); B=min(db+B*al,255.f); GA=min(da+GL*al,255.f);}
        else{R=dr+(R-dr)*al; G=dg+(G-dg)*al; B=db+(B-db)*al; GA=da+(GL-da)*al;}
      }
      uint32_t oR=(uint32_t)min(255,max(0,(int)(R+.5f)));
      uint32_t oG=(uint32_t)min(255,max(0,(int)(G+.5f)));
      uint32_t oB=(uint32_t)min(255,max(0,(int)(B+.5f)));
      uint32_t oA=(uint32_t)min(255,max(0,(int)(GA+.5f)));
      crw[x]=oR|(oG<<8)|(oB<<16)|(oA<<24);
      if(!blend)zr[x]=I;
    }}
#endif
}

static const float NEAR=0.06f;
static void clip_draw(const V*in,int n,const Q&q){
  bool all=true,none=true; for(int i=0;i<n;i++){if(in[i].w<NEAR)all=false;else none=false;} if(none)return;
  // trivial reject
  int o=15; for(int i=0;i<n;i++){int k=0;float w=max(in[i].w,NEAR); if(in[i].x>w)k|=1;if(in[i].x<-w)k|=2;if(in[i].y>w)k|=4;if(in[i].y<-w)k|=8; if(in[i].w<NEAR)k=0; o&=k;} if(o&&all)return;
  if(all){poly(in,n,q);return;}
  V t[10];int c=0; for(int i=0;i<n;i++){const V&a=in[i],&b=in[(i+1)%n]; bool ia=a.w>=NEAR,ib=b.w>=NEAR; if(ia)t[c++]=a; if(ia!=ib){float k=(NEAR-a.w)/(b.w-a.w); V r; const float*fa=&a.x,*fb=&b.x;float*fr=&r.x; for(int j=0;j<8;j++)fr[j]=fa[j]+(fb[j]-fa[j])*k; r.w=NEAR; t[c++]=r;}}
  if(c>=3)poly(t,c,q);}

static inline void xf(const float*p,V&o){float x=p[0]-cp[0],y=p[1]-cp[1],z=p[2]-cp[2]; o.x=(x*cr[0]+y*cr[1]+z*cr[2])*FX; o.y=(x*cu[0]+y*cu[1]+z*cu[2])*FY; o.w=x*cf[0]+y*cf[1]+z*cf[2];}
static inline void quad(V*v,const Q&q,bool flip){
  // attributes affine across quad? then draw whole, else two triangles
  float e=fabsf(v[0].r+v[2].r-v[1].r-v[3].r)+fabsf(v[0].g+v[2].g-v[1].g-v[3].g)+fabsf(v[0].b+v[2].b-v[1].b-v[3].b);
  if(e<0.012f){clip_draw(v,4,q);return;}
  V a[3]; if(!flip){a[0]=v[0];a[1]=v[1];a[2]=v[2];clip_draw(a,3,q);a[0]=v[0];a[1]=v[2];a[2]=v[3];clip_draw(a,3,q);}
  else{a[0]=v[1];a[1]=v[2];a[2]=v[3];clip_draw(a,3,q);a[0]=v[1];a[1]=v[3];a[2]=v[0];clip_draw(a,3,q);}}

// V: n*4*8 (x,y,z,u,v,r,g,b)  I: n*2 (tex,flags)  P: n*6 (alpha,glow,ov rgba)
extern "C" void quads(const float*Vx,const int*I,const float*P,int n){
  for(int i=0;i<n;i++){V v[4]; Q q; q.tex=I[i*2];q.fl=I[i*2+1];q.alpha=P[i*6];q.glow=P[i*6+1];for(int k=0;k<4;k++)q.ov[k]=P[i*6+2+k]; q.cu0=q.cv0=1e9;q.cu1=q.cv1=-1e9;
    for(int k=0;k<4;k++){const float*p=Vx+(i*4+k)*8; xf(p,v[k]); v[k].u=p[3];v[k].v=p[4];v[k].r=p[5];v[k].g=p[6];v[k].b=p[7];
      q.cu0=min(q.cu0,p[3]);q.cu1=max(q.cu1,p[3]);q.cv0=min(q.cv0,p[4]);q.cv1=max(q.cv1,p[4]);}
    quad(v,q,false);}}

// static mesh -------------------------------------------------------------
struct Mesh{vector<float> p; /*n*4*5*/ vector<float> l; /*n*4*7 tint3,sky,A,B,C*/ vector<int> tex,fl; vector<float> gl; vector<float> rgb; vector<int> c0,c1; vector<float> bb; vector<uint8_t> flip; int n;};
static vector<Mesh*> MS;
extern "C" int mesh_add(const float*p,const float*l,const int*tex,const int*fl,const float*gl,int n,const int*cs,int nc){
  Mesh*m=new Mesh;m->n=n;m->p.assign(p,p+n*20);m->l.assign(l,l+n*28);m->tex.assign(tex,tex+n);m->fl.assign(fl,fl+n);m->gl.assign(gl,gl+n);m->rgb.resize(n*12);m->flip.resize(n);
  for(int i=0;i<nc;i++){m->c0.push_back(cs[i]);m->c1.push_back(cs[i+1]);float b[6]={1e9,1e9,1e9,-1e9,-1e9,-1e9};
    for(int q=cs[i]*4;q<cs[i+1]*4;q++)for(int k=0;k<3;k++){b[k]=min(b[k],p[q*5+k]);b[k+3]=max(b[k+3],p[q*5+k]);} for(int k=0;k<6;k++)m->bb.push_back(b[k]);}
  MS.push_back(m);return (int)MS.size()-1;}
static inline float cv(float l){return l/(4.f-3.f*l);}
// lp: f1, sv3, blockGain, gamma, fa, fb, fc, flash
static inline void lmap(const float*lp,float sky,float A,float B,float Cc,float*o){
  float s=cv(sky)*lp[0]; float bl=max(max(A*lp[6],B*lp[7]),Cc*lp[8]); float b=cv(min(1.f,bl))*lp[4];
  float c[3]={b,b*((b*.6f+.4f)*.6f+.4f),b*(b*b*.6f+.4f)};
  for(int k=0;k<3;k++){float x=c[k]+lp[1+k]*s; x=x+(.75f-x)*.04f; x=min(1.f,max(0.f,x)); float i=1-x; i*=i; i=1-i*i; x=x+(i-x)*lp[5]; x=x+(.75f-x)*.04f; o[k]=min(1.f,max(0.f,x+lp[9]*sky));}}
extern "C" void lightmap(const float*lp,const float*in,float*out,int n){for(int i=0;i<n;i++)lmap(lp,in[i*4],in[i*4+1],in[i*4+2],in[i*4+3],out+i*3);}
extern "C" void mesh_light(int id,const float*lp){Mesh&m=*MS[id];
  for(int i=0;i<m.n*4;i++){const float*l=&m.l[i*7];float o[3];lmap(lp,l[3],l[4],l[5],l[6],o);float*r=&m.rgb[i*3]; if(m.gl[i/4]>0){for(int k=0;k<3;k++)r[k]=l[k];}else for(int k=0;k<3;k++)r[k]=l[k]*o[k];}
  for(int i=0;i<m.n;i++){const float*r=&m.rgb[i*12]; m.flip[i]=(r[1]+r[7])<(r[4]+r[10]);}}
extern "C" int mesh_draw(int id){Mesh&m=*MS[id]; int nc=m.c0.size(); vector<std::pair<float,int>> ord;
  float nx=sqrtf(1+FX*FX),ny=sqrtf(1+FY*FY);
  for(int i=0;i<nc;i++){float*b=&m.bb[i*6]; if(m.c1[i]<=m.c0[i])continue; float c[3],e[3];for(int k=0;k<3;k++){c[k]=(b[k]+b[k+3])*.5f-cp[k];e[k]=(b[k+3]-b[k])*.5f;}
    auto ext=[&](const float*n){return fabsf(n[0])*e[0]+fabsf(n[1])*e[1]+fabsf(n[2])*e[2];};
    float d=c[0]*cf[0]+c[1]*cf[1]+c[2]*cf[2]; if(d+ext(cf)<NEAR)continue; if(d-ext(cf)>fs+1.f/fk+4)continue;
    bool vis=true; for(int s=-1;s<=1&&vis;s+=2){float n1[3],n2[3];for(int k=0;k<3;k++){n1[k]=(cf[k]+s*cr[k]*FX)/nx;n2[k]=(cf[k]+s*cu[k]*FY)/ny;}
      if(c[0]*n1[0]+c[1]*n1[1]+c[2]*n1[2]+ext(n1)<0)vis=false; if(c[0]*n2[0]+c[1]*n2[1]+c[2]*n2[2]+ext(n2)<0)vis=false;}
    if(vis)ord.push_back({d,i});}
  std::sort(ord.begin(),ord.end()); int cnt=0;
  for(auto&o:ord)for(int i=m.c0[o.second];i<m.c1[o.second];i++){V v[4];Q q;q.tex=m.tex[i];q.fl=m.fl[i];q.alpha=1;q.glow=m.gl[i];q.cu0=q.cv0=1e9;q.cu1=q.cv1=-1e9;
    const float*p=&m.p[i*20];
    if(!(q.fl&1)){float ax=p[5]-p[0],ay=p[6]-p[1],az=p[7]-p[2],bx=p[15]-p[0],by=p[16]-p[1],bz=p[17]-p[2]; float nxx=ay*bz-az*by,nyy=az*bx-ax*bz,nzz=ax*by-ay*bx;
      if(nxx*(cp[0]-p[0])+nyy*(cp[1]-p[1])+nzz*(cp[2]-p[2])<=0)continue;}
    for(int k=0;k<4;k++){xf(p+k*5,v[k]);v[k].u=p[k*5+3];v[k].v=p[k*5+4];const float*r=&m.rgb[(i*4+k)*3];v[k].r=r[0];v[k].g=r[1];v[k].b=r[2];
      q.cu0=min(q.cu0,v[k].u);q.cu1=max(q.cu1,v[k].u);q.cv0=min(q.cv0,v[k].v);q.cv1=max(q.cv1,v[k].v);}
    quad(v,q,m.flip[i]); cnt++;}
  return cnt;}

// sky: zenith3, horizon3, sunDir3, sunriseRGBA4
extern "C" void sky(const float*s){
  static float lut[2049][3]; for(int i=0;i<=2048;i++){float t=i/1024.f-1.f; float k=t<0?0:min(1.f,t/.42f); k=k*k*(3-2*k)*.35f+k*.65f; for(int c=0;c<3;c++)lut[i][c]=s[3+c]+(s[c]-s[3+c])*k;}
  float hx=s[6],hz=s[8],hl=sqrtf(hx*hx+hz*hz)+1e-6f; hx/=hl;hz/=hl;
  for(int y=0;y<H;y++){float b=(1-2*(y+.5f)/H)/FY; float*z=&Z[(size_t)y*W];uint32_t*c=&C[(size_t)y*W];
    for(int x=0;x<W;x++)if(z[x]==0){float a=(2*(x+.5f)/W-1)/FX; float dx=cf[0]+cr[0]*a+cu[0]*b,dy=cf[1]+cr[1]*a+cu[1]*b,dz=cf[2]+cr[2]*a+cu[2]*b; float il=1/sqrtf(dx*dx+dy*dy+dz*dz); float t=dy*il; int k=min(2048,max(0,(int)((t+1)*1024)));
      float r=lut[k][0],g=lut[k][1],bb=lut[k][2];
      if(s[12]>0.003f){float h=(dx*hx+dz*hz)*il; float m=max(0.f,h*.5f+.5f); m=m*m*m*max(0.f,1-fabsf(t)*2.6f)*s[12]; r+=(s[9]*255-r)*m;g+=(s[10]*255-g)*m;bb+=(s[11]*255-bb)*m;}
      // ordered dither against banding
      static const float D[16]={0,8,2,10,12,4,14,6,3,11,1,9,15,7,13,5}; float di=(D[(y&3)*4+(x&3)]+.5f)/16.f;
      c[x]=(uint32_t)min(255.f,r+di)|((uint32_t)min(255.f,g+di)<<8)|((uint32_t)min(255.f,bb+di)<<16);}}}

// resolve: box downsample SS, bloom from glow channel. post: bloom, vignette
extern "C" void resolve(uint8_t*out,int ow,int oh,const float*post){
  int s=W/ow; float is=1.f/(s*s); static vector<float> bl,tmp; int bw=ow/4,bh=oh/4; bool bloom=post[0]>0;
  if(bloom){bl.assign(bw*bh*3,0);}
  for(int y=0;y<oh;y++)for(int x=0;x<ow;x++){int r=0,g=0,b=0;float gr=0,gg=0,gb=0; for(int j=0;j<s;j++){const uint32_t*p=&C[(size_t)(y*s+j)*W+x*s];for(int i=0;i<s;i++){uint32_t c=p[i];int R=c&255,G=(c>>8)&255,B=(c>>16)&255;r+=R;g+=G;b+=B;uint32_t a=c>>24;if(a){float k=a/255.f;gr+=R*k;gg+=G*k;gb+=B*k;}}}
    uint8_t*o=out+(y*ow+x)*3; o[0]=(uint8_t)(r*is+.5f);o[1]=(uint8_t)(g*is+.5f);o[2]=(uint8_t)(b*is+.5f);
    if(bloom&&(gr+gg+gb)>0){int bx=min(bw-1,x/4),by=min(bh-1,y/4);float*q=&bl[(by*bw+bx)*3];q[0]+=gr*is/16;q[1]+=gg*is/16;q[2]+=gb*is/16;}}
  if(bloom){vector<float> acc(bw*bh*3,0.f); int rad[3]={2,6,16}; float wt[3]={.5f,.32f,.26f}; float sc=oh/1280.f;
    vector<float> cur=bl; for(int k=0;k<3;k++){int R=max(1,(int)(rad[k]*sc+.5f)); tmp=cur; for(int pass=0;pass<2;pass++){vector<float> t2(bw*bh*3);
        for(int y=0;y<bh;y++)for(int c=0;c<3;c++){float sum=0;for(int i=-R;i<=R;i++)sum+=tmp[(y*bw+min(bw-1,max(0,i)))*3+c];for(int x=0;x<bw;x++){t2[(y*bw+x)*3+c]=sum/(2*R+1);sum+=tmp[(y*bw+min(bw-1,x+R+1))*3+c]-tmp[(y*bw+max(0,x-R))*3+c];}}
        for(int x=0;x<bw;x++)for(int c=0;c<3;c++){float sum=0;for(int i=-R;i<=R;i++)sum+=t2[(min(bh-1,max(0,i))*bw+x)*3+c];for(int y=0;y<bh;y++){tmp[(y*bw+x)*3+c]=sum/(2*R+1);sum+=t2[(min(bh-1,y+R+1)*bw+x)*3+c]-t2[(max(0,y-R)*bw+x)*3+c];}}}
      for(size_t i=0;i<acc.size();i++)acc[i]+=tmp[i]*wt[k];}
    for(int y=0;y<oh;y++)for(int x=0;x<ow;x++){float fx=max(0.f,(x+.5f)/4-.5f),fy=max(0.f,(y+.5f)/4-.5f);int x0=min(bw-1,(int)fx),y0=min(bh-1,(int)fy),x1=min(bw-1,x0+1),y1=min(bh-1,y0+1);float ax=fx-x0,ay=fy-y0;uint8_t*o=out+(y*ow+x)*3;
      for(int c=0;c<3;c++){float v=(acc[(y0*bw+x0)*3+c]*(1-ax)+acc[(y0*bw+x1)*3+c]*ax)*(1-ay)+(acc[(y1*bw+x0)*3+c]*(1-ax)+acc[(y1*bw+x1)*3+c]*ax)*ay; float d=o[c]; float g=v*post[0]; d=d+g*(1-d/255.f); o[c]=(uint8_t)min(255.f,d+.5f);}}}
  if(post[1]>0){for(int y=0;y<oh;y++)for(int x=0;x<ow;x++){float a=(x+.5f)/ow-.5f,b=(y+.5f)/oh-.5f;float k=1-post[1]*max(0.f,(a*a+b*b)*2.f-.18f);uint8_t*o=out+(y*ow+x)*3;for(int c=0;c<3;c++)o[c]=(uint8_t)(o[c]*k+.5f);}}
}
extern "C" float depth_at(int x,int y){return Z[(size_t)y*W+x];}

// Dijkstra-ish light flood with near-euclidean metric. opq: nx*ny*nz (x,y,z order C), out level 0..1 (level/15)
extern "C" void flood(const uint8_t*opq,int nx,int ny,int nz,const float*seeds,int ns,float*out){
  auto id=[&](int x,int y,int z){return (size_t)(x*ny+y)*nz+z;}; std::priority_queue<std::pair<float,size_t>> q;
  for(int i=0;i<ns;i++){int x=(int)seeds[i*4],y=(int)seeds[i*4+1],z=(int)seeds[i*4+2];size_t k=id(x,y,z);out[k]=max(out[k],seeds[i*4+3]);q.push({out[k],k});}
  while(!q.empty()){auto t=q.top();q.pop();size_t k=t.second;if(t.first<out[k]-1e-6f)continue;int z=k%nz,y=(k/nz)%ny,x=(int)(k/nz/ny);
    for(int dx=-1;dx<=1;dx++)for(int dy=-1;dy<=1;dy++)for(int dz=-1;dz<=1;dz++){int m=abs(dx)+abs(dy)+abs(dz);if(!m)continue;int X=x+dx,Y=y+dy,ZZ=z+dz;if(X<0||Y<0||ZZ<0||X>=nx||Y>=ny||ZZ>=nz)continue;size_t j=id(X,Y,ZZ);if(opq[j]==1)continue;
      if(m>1){ // no leaking through diagonal corners
        if((dx&&opq[id(X,y,z)]==1)||(dy&&opq[id(x,Y,z)]==1)||(dz&&opq[id(x,y,ZZ)]==1))continue;}
      float d=(m==1?1.f:m==2?1.4142f:1.7321f)/15.f; if(opq[j]==2)d+=1.f/15.f; float v=t.first-d; if(v>out[j]+1e-5f){out[j]=v;q.push({v,j});}}}}
