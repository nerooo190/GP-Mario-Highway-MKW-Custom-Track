/* PCM16 stereo (raw s16le) -> looping BRSTM (GC DSP-ADPCM).
   usage: brstm in.raw out.brstm rate loop_start loop_end */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#define NB 14336   /* samples per 0x2000 block */
typedef int16_t s16; typedef uint8_t u8;
static void w32(u8*p,uint32_t v){p[0]=v>>24;p[1]=v>>16;p[2]=v>>8;p[3]=v;}
static void w16(u8*p,int v){p[0]=(v>>8)&255;p[1]=v&255;}
static int clampi(int v,int a,int b){return v<a?a:v>b?b:v;}
/* 8 predictor pairs: k-means over per-frame LPC(2), refined by actual assignment error */
static void coefs(const s16*x,int n,s16 c[16]){
  int nf=n/14; double*R=malloc(nf*5*sizeof(double)); int m=0;
  for(int f=1;f<nf;f++){const s16*p=x+f*14;double a=0,b=0,d=0,e=0,g=0;
    for(int i=0;i<14;i++){double s=p[i],s1=p[i-1],s2=p[i-2];a+=s1*s1;b+=s1*s2;d+=s2*s2;e+=s*s1;g+=s*s2;}
    if(a+d<1000)continue; double*r=R+5*m++;double z=1/(a+d+1);r[0]=a*z;r[1]=b*z;r[2]=d*z;r[3]=e*z;r[4]=g*z;}
  double k[8][2]={{0,0},{.9,0},{1.8,-.85},{1.95,-.97},{1.5,-.6},{1.2,-.35},{.5,.2},{1.7,-.75}};
  for(int it=0;it<40;it++){double S[8][5];memset(S,0,sizeof S);
    for(int f=0;f<m;f++){double*r=R+5*f,be=1e30;int bi=0;
      for(int j=0;j<8;j++){double A=k[j][0],B=k[j][1];double er=A*A*r[0]+2*A*B*r[1]+B*B*r[2]-2*A*r[3]-2*B*r[4];if(er<be){be=er;bi=j;}}
      for(int q=0;q<5;q++)S[bi][q]+=r[q];}
    for(int j=0;j<8;j++){double D=S[j][0]*S[j][2]-S[j][1]*S[j][1];if(D<1e-9)continue;
      k[j][0]=(S[j][3]*S[j][2]-S[j][4]*S[j][1])/D;k[j][1]=(S[j][4]*S[j][0]-S[j][3]*S[j][1])/D;}}
  for(int j=0;j<16;j++)c[j]=clampi((int)lrint(k[j/2][j&1]*2048),-32768,32767);free(R);}
static void frame(const s16*x,const s16 c[16],int h[2],u8 o[8]){
  double best=1e30;int bh0=0,bh1=0;
  for(int p=0;p<8;p++)for(int sh=0;sh<=11;sh++){
    int h1=h[0],h2=h[1],q[14];double e=0;
    for(int i=0;i<14&&e<best;i++){int pr=c[p*2]*h1+c[p*2+1]*h2;
      int v=(int)lrint((x[i]*2048.0-pr)/(2048.0*(1<<sh)));v=clampi(v,-8,7);q[i]=v;
      int y=clampi((((v*(1<<sh))*2048)+1024+pr)>>11,-32768,32767);double d=x[i]-y;e+=d*d;h2=h1;h1=y;}
    if(e<best){best=e;bh0=h1;bh1=h2;o[0]=p<<4|sh;for(int i=0;i<14;i+=2)o[1+i/2]=(q[i]&15)<<4|(q[i+1]&15);}}
  h[0]=bh0;h[1]=bh1;}
int main(int ac,char**av){
  if(ac<6)return 2;FILE*f=fopen(av[1],"rb");fseek(f,0,2);long sz=ftell(f);rewind(f);
  int rate=atoi(av[3]);int n=sz/4;int ls=atoi(av[4])/NB*NB,le=atoi(av[5]);if(le>n)le=n;
  s16*in=malloc(sz);if(fread(in,1,sz,f)!=(size_t)sz)return 1;fclose(f);n=le;
  int nb=(n+NB-1)/NB,last=n-(nb-1)*NB,lb=(last+13)/14*8,lp=(lb+31)&~31;
  u8*A[2];s16 C[2][16];s16*hist[2];int lh[2][2];int lps[2];double sig=0,noi=0;
  for(int ch=0;ch<2;ch++){int N=nb*NB;s16*xb=calloc(N+16,2);s16*x=xb+2;for(int i=0;i<n;i++)x[i]=in[2*i+ch];
    coefs(x,n,C[ch]);A[ch]=calloc(nb,0x2000);hist[ch]=calloc(nb+1,4);int h[2]={0,0};lh[ch][0]=lh[ch][1]=0;
    for(int i=0;i<N/14;i++){if(i%1024==0){hist[ch][i/1024*2]=h[0];hist[ch][i/1024*2+1]=h[1];}
      if(i*14==ls){lh[ch][0]=h[0];lh[ch][1]=h[1];}
      u8*o=A[ch]+i*8;int h1=h[0],h2=h[1];frame(x+i*14,C[ch],h,o);
      int p=o[0]>>4,sc=1<<(o[0]&15);for(int k=0;k<14;k++){int v=(o[1+k/2]>>(k&1?0:4))&15;if(v>7)v-=16;
        int y=clampi((v*sc*2048+1024+C[ch][p*2]*h1+C[ch][p*2+1]*h2)>>11,-32768,32767);double d=x[i*14+k]-y;if(i*14+k<n){noi+=d*d;sig+=(double)x[i*14+k]*x[i*14+k];}h2=h1;h1=y;}
      if(h1!=h[0]||h2!=h[1]){fprintf(stderr,"decoder mismatch\n");return 1;}}
    lps[ch]=A[ch][ls/14*8];free(xb);}
  /* header */
  int headsz=0x140+0x0,adpc=(8+nb*8+31)&~31;static u8 H[0x800];
  u8*h=H+0x40;memcpy(h,"HEAD",4);u8*b=h+8;
  w32(b,0x01000000);w32(b+4,0x18);w32(b+8,0x01000000);w32(b+12,0x4c);w32(b+16,0x01000000);w32(b+20,0x5c);
  u8*s=b+0x18;s[0]=2;s[1]=1;s[2]=2;w16(s+4,rate);w32(s+8,ls);w32(s+12,n);
  w32(s+20,nb);w32(s+24,0x2000);w32(s+28,NB);w32(s+32,lb);w32(s+36,last);w32(s+40,lp);w32(s+44,NB);w32(s+48,4);
  u8*t=b+0x4c;t[0]=1;t[1]=0;w32(t+4,0x01000000);w32(t+8,0x58);u8*ti=b+0x58;ti[0]=2;ti[1]=0;ti[2]=1; /* 0x58..0x5b */
  u8*c=b+0x5c;c[0]=2;w32(c+4,0x01000000);w32(c+8,0x70);w32(c+12,0x01000000);w32(c+16,0xa8);
  for(int ch=0;ch<2;ch++){int o=0x70+ch*0x38;u8*q=b+o;w32(q,0x01000000);w32(q+4,o+8);q+=8;
    for(int i=0;i<16;i++)w16(q+2*i,C[ch][i]);w16(q+0x20,0);w16(q+0x22,A[ch][0]);w16(q+0x28,lps[ch]);w16(q+0x2a,lh[ch][0]);w16(q+0x2c,lh[ch][1]);}
  headsz=(8+0x70+0x70+31)&~31;w32(h+4,headsz);
  int ao=0x40+headsz,do_=ao+adpc;long dlen=(long)(nb-1)*0x4000+lp*2;w32(s+16,do_+0x20);
  long tot=do_+0x20+dlen;memcpy(H,"RSTM",4);w32(H+4,0xfeff0100);w32(H+8,tot);w16(H+12,0x40);w16(H+14,2);
  w32(H+16,0x40);w32(H+20,headsz);w32(H+24,ao);w32(H+28,adpc);w32(H+32,do_);w32(H+36,0x20+dlen);
  u8*ad=calloc(adpc,1);memcpy(ad,"ADPC",4);w32(ad+4,adpc);
  for(int i=0;i<nb;i++)for(int ch=0;ch<2;ch++){w16(ad+8+i*8+ch*4,hist[ch][i*2]);w16(ad+10+i*8+ch*4,hist[ch][i*2+1]);}
  u8 dh[0x20]={'D','A','T','A'};w32(dh+4,0x20+dlen);w32(dh+8,0x18);
  FILE*o=fopen(av[2],"wb");fwrite(H,1,0x40+headsz,o);fwrite(ad,1,adpc,o);fwrite(dh,1,0x20,o);
  for(int i=0;i<nb;i++)for(int ch=0;ch<2;ch++)fwrite(A[ch]+i*0x2000,1,i==nb-1?lp:0x2000,o);
  fclose(o);printf("%s: %d Hz, %.2f s, loop %d..%d, SNR %.1f dB\n",av[2],rate,(double)n/rate,ls,n,10*log10(sig/noi));}
