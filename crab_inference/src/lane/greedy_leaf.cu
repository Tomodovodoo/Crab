// Native greedy leaf. Each square contributes to its horizontal five-square
// segment, vertical segment, and a learned global hotspot pool.
#define LEAF_CTX 96
#define LEAF_WORDS 771
#define LEAF_FEATURES 96
#define LEAF_STEM 40
#define LEAF_POOL 3008
K leaf_bench_data(int n,unsigned short* x){
    int i=I;if(i<n){unsigned v=(unsigned)i*747796405u+2891336453u;v=((v>>((v>>28u)+4u))^v)*277803737u;x[i]=to_half((int)(v>>16)/32768.f-1.f);}
}
K leaf_unpack(int rows,const unsigned* packed,unsigned* cells,float* ctx){
    int i=I,b=i/675,j=i%675;if(b>=rows)return;
    const unsigned* row=packed+b*LEAF_WORDS;
    cells[i]=row[j];
    if(j>=128)return;
    const float* input=(const float*)(row+675);
    float v=j<87?input[j]:0.f;
    if(j>=54 && j<81){
        // Recover unassigned tile probabilities from counts scaled by 1/8.
        float total=0;for(int k=54;k<81;k++)total+=input[k];
        v=total>0?v/total:0;
    }
    ctx[b*128+j]=v;
}
K leaf_expand(int rows,const unsigned* packed,unsigned short* features,unsigned short* context) {
    int i=I;
    if(i<rows*LEAF_CTX) {
        int j=i%LEAF_CTX;
        float v=j<87?__uint_as_float(packed[LEAF_WORDS*(i/LEAF_CTX)+675+j]):0.f;
        context[i]=to_half(v);
    }
    if(i>=rows*225*LEAF_FEATURES)return;
    int j=i%LEAF_FEATURES, square=(i/LEAF_FEATURES)%225;
    const unsigned* row=packed+(i/(225*LEAF_FEATURES))*LEAF_WORDS;
    unsigned cell=row[3*square], h=row[3*square+1], v=row[3*square+2];
    int tile=cell&127;
    const float* c=(const float*)(row+675);
    float x=0;
    if(j<27)x=tile==j;
    else if(j==27)x=(cell&128)!=0;
    else if(j<54)x=(h>>(j-27))&1;
    else if(j<80)x=(v>>(j-54+1))&1;
    else if(j<84)x=__popc((j%2?v:h)&row[675+90+(j-80)/2])*(1.f/7);
    else if(j<86)x=tile?c[(j-84)*27+((cell&128)?26:tile-1)]:0;
    else if(j==86)x=((cell>>9)&3)*.5f;
    else if(j==87)x=((cell>>11)&3)*.5f;
    else if(j==88)x=((cell>>13)&255)/32.f;
    else if(j==89)x=((cell>>21)&255)/32.f;
    else if(j==90)x=(square%15-7)/7.f;
    else if(j==91)x=(square/15-7)/7.f;
    else if(j==92)x=(square%5-2)*.5f;
    else if(j==93)x=((square/15)%5-2)*.5f;
    else if(j==94)x=tile==0 && (h!=0x07fffffe || v!=0x07fffffe);
    else x=1;
    features[i]=to_half(x);
}
K leaf_condition(int n,const float* projection,const float* film,float* token) {
    int i=I;if(i>=n)return;
    int k=i%LEAF_STEM,b=i/(225*LEAF_STEM);
    const float* f=film+b*2*LEAF_STEM;
    float a=projection[i]*(1.f+tanhf(f[k]))+f[LEAF_STEM+k];
    token[i]=k<32?a/(1.f+expf(-a)):expf(2.f*tanhf(a));
}
__device__ int region_square(int g,int i) {
    if(g<45)return (g/3)*15+(g%3)*5+i;
    if(g<90){int j=g-45;return (j%3*5+i)*15+j/3;}
    return i;
}
K leaf_pool(const float* tokens,const unsigned short* ctx,unsigned short* output,float* inverse) {
    int g=blockIdx.x,b=blockIdx.y,k=threadIdx.x, side=g<45?0:(g<90?1:2);
    int count=g==90?225:5;
    float acc=0.f,total=0.f;
    for(int j=0;j<count;j++) {
        const float* p=tokens+(225*b+region_square(g,j))*LEAF_STEM;
        float w=p[32+side];acc+=w*p[k];total+=w;
    }
    output[b*LEAF_POOL+32*g+k]=to_half(acc/total);
    if(k==0)inverse[91*b+g]=1.f/total;
    if(g<3)output[b*LEAF_POOL+91*32+g*32+k]=ctx[b*LEAF_CTX+g*32+k];
}
K leaf_decode(int n,const unsigned* packed,const float* raw,float* forecast) {
    int b=I;if(b>=n)return;
    const float* y=raw+b*48; const float* x=(const float*)(packed+b*LEAF_WORDS+675);
    float anchor=fminf(1.f-1e-6f,fmaxf(1e-6f,x[84]));
    float tie=.02f*fminf(anchor,1.f-anchor);
    float mx=fmaxf(y[0],fmaxf(y[1],y[2]));
    float w=(anchor-.5f*tie)*expf(y[0]-mx),d=tie*expf(y[1]-mx),l=(1-anchor-.5f*tie)*expf(y[2]-mx);
    float inv=1.f/(w+d+l);float* out=forecast+b*46;
    out[0]=w*inv;out[1]=d*inv;out[2]=l*inv;
    out[3]=(y[0]==y[1] && y[1]==y[2])?x[84]:(w+.5f*d)*inv;
    float peak=-1.e30f;
    for(int j=0;j<40;j++)peak=fmaxf(peak,y[3+j]);
    float s=0,mu=0,m2=0;
    for(int j=0;j<40;j++){float p=expf(y[3+j]-peak),z=(j-19.5f)*10.f;s+=p;mu+=p*z;m2+=p*z*z;}
    for(int j=0;j<40;j++)out[6+j]=expf(y[3+j]-peak)/s;
    mu/=s;out[4]=x[87]+mu;out[5]=sqrtf(fmaxf(0.f,m2/s-mu*mu));
}
