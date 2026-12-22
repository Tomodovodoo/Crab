// Each example has 15 rows and 15 columns. Both directions use one matrix.
K physical_expand(int n,const unsigned* board,const float* ctx,unsigned short* out) {
    int i=I; if(i>=n) return;
    int f=i%64,pos=i/64%15,line=i/960%30,b=i/(960*30);
    int axis=line/15,coord=line%15,q=axis?15*pos+coord:15*coord+pos;
    const unsigned* cell=board+(225*b+q)*3;
    unsigned p=cell[0], tile=p&127, mask=cell[1+axis];
    const float* c=ctx+192*b;
    float v=0.f;
    if(f<27) v=(tile==f);
    else if(f<53) {
        int letter=f-27;
        v=((mask>>(1+letter))&1)*(1.f+c[96+letter]*2.f);
    } else if(f==53) v=(p>>7)&1;
    else if(f==54) v=(p>>8)&1;
    else if(f==55) v=tile?0.f:((p>>9)&3)*.5f;
    else if(f==56) v=tile?0.f:((p>>11)&3)*.5f;
    else if(f==57) v=((p>>(13+8*axis))&255)/32.f;
    else if(f==58) v=((p>>(21-8*axis))&255)/32.f;
    else if(f==59) v=__popc(mask)/26.f;
    else if(f==60) v=mask?c[122]:0.f;
    else if(f==61) v=(coord-7)/7.f;
    else if(f==62) v=(pos-7)/7.f;
    else v=1.f;
    out[i]=to_half(v);
}
__device__ float pl_sig(float x){return 1.f/(1.f+expf(-x));}
K physical_condition(int n,const float* z,const float* film,float* h){
    int i=I;if(i>=n)return;
    int c=i%128,b=i/(128*30);
    float u=z[i]+film[256*b+c],gain=1.f+.5f*tanhf(film[256*b+128+c]);
    h[i]=gain*u*pl_sig(u);
}
K physical_condition_back(int n,const float* z,const float* film,const float* dh,float* dz,float* df){
    int i=I;if(i>=n)return;
    int c=i%128,b=i/128;float t=tanhf(film[256*b+128+c]),ds=0.f,dg=0.f;
    for(int j=0;j<30;j++){
        int k=(30*b+j)*128+c;float u=z[k]+film[256*b+c],s=pl_sig(u);
        float d=dh[k]*(1.f+.5f*t)*s*(1.f+u*(1.f-s));
        dz[k]=d; ds+=d;dg+=dh[k]*u*s;
    }
    df[256*b+c]=ds;df[256*b+128+c]=dg*.5f*(1.f-t*t);
}
// Position j reads eight channels from orthogonal line j at their intersection.
// Every cross coordinate has one producer and one consumer in the backward pass.
K physical_cross(int n,const float* h,unsigned short* x) {
    int i=I;if(i>=n)return;
    int f=i%256,line=i/256%30,b=i/(30*256),j=f-128;
    float v=0.f;
    if(f<128)v=h[(b*30+line)*128+f];
    else if(j<120)v=h[(b*30+(1-line/15)*15+j/8)*128+8*(line%15)+j%8];
    x[i]=to_half(v);
}
K physical_cross_back(int n,const float* dx,float* dh) {
    int i=I;if(i>=n)return;
    int f=i%128,line=i/128%30,b=i/(30*128);
    float d=dx[(b*30+line)*256+f];
    if(f<120) d+=dx[(b*30+(1-line/15)*15+f/8)*256+128+8*(line%15)+f%8];
    dh[i]+=d;
}
K physical_pool(int n,const float* h,const float* ctx,unsigned short* out){
    int i=I;if(i>=n)return;
    int f=i%448,b=i/448;
    if(f>=256){out[i]=to_half(ctx[b*192+f-256]);return;}
    int c=f%128;float v=f<128?0.f:-1e30f;
    for(int j=0;j<30;j++){float a=h[(b*30+j)*128+c];v=f<128?v+a:fmaxf(v,a);}
    out[i]=to_half(f<128?v/30.f:v);
}
K physical_pool_back(int n,const float* h,const float* dx,float* dh){
    int i=I;if(i>=n)return;
    int c=i%128,b=i/128,win=0;
    for(int j=1;j<30;j++)if(h[(b*30+j)*128+c]>h[(b*30+win)*128+c])win=j;
    for(int j=0;j<30;j++)dh[(b*30+j)*128+c]=dx[b*448+c]/30.f+(j==win?dx[b*448+128+c]:0.f);
}
__device__ void physical_value(const float* y,const float* c,float& p,float& q,float& mu,float& scale){
    if(c[127]<0.f){p=q=c[187];mu=64.f*c[190];scale=1.f;return;}
    p=pl_sig(c[189]+y[0]);
    float s0=32.f*c[188];mu=c[189]*s0+32.f*y[1];scale=s0*expf(1.5f*tanhf(y[2]));
    q=pl_sig(mu/scale);
}
K physical_forecast(int n,int residual,const float* y,const float* c,float* out){
    int i=I;if(i>=n)return;float p,q,mu,s;physical_value(y+8*i,c+192*i,p,q,mu,s);
    if(residual && c[192*i+127]>0.f){
        s=32.f*c[192*i+188];
        q=pl_sig(c[192*i+189]);
        mu=(c[192*i+189]+y[8*i])*s;
    }
    out[4*i]=p;out[4*i+1]=q;out[4*i+2]=mu;out[4*i+3]=s;
}
K physical_loss(int n,int residual,const float* y,const float* c,const float* score,float* grad){
    int i=I;if(i>=n)return;float p,q,mu,s,pj,qj,mj,sj;
    if(c[192*i+127]<0.f)return;
    physical_value(y+8*i,c+192*i,p,q,mu,s);int j=i^1;
    physical_value(y+8*j,c+192*j,pj,qj,mj,sj);
    float t=terminal_mp(score[i]),tj=terminal_mp(score[j]);
    if(residual){
        float gap=p-pj-(t-tj);
        grad[8*i]=(256.f/n)*gap*p*(1.f-p);
        return;
    }
    float gap=.5f*(p+q-pj-qj)-(t-tj);
    float dp=p-t+gap*p*(1.f-p);
    float dq=.5f*(q-t)+gap*q*(1.f-q);
    float e=(mu-score[i])/s,de=tanhf(.5f*e),v=tanhf(y[8*i+2]),a=128.f/n;
    grad[8*i]=a*dp;
    grad[8*i+1]=a*(dq+.25f*de)*32.f/s;
    grad[8*i+2]=a*(.25f*(1.f-e*de)-dq*mu/s)*1.5f*(1.f-v*v);
}

// A stored pair starts with the common game seed, then two signed
// terminal spreads and their public-plus-physical tensors, all little endian.
K physical_field_gather(const unsigned* packed,const unsigned* ids,
                        unsigned* cells,float* ctx,float* target) {
    int b=blockIdx.x, i=threadIdx.x;
    unsigned source=128u*ids[b/128]+b%128;
    const unsigned* row=packed+1738ull*(source/2)+2+868*(source%2);
    if(i==0) target[b]=__uint_as_float(row[0]);
    for(int f=i;f<675;f+=blockDim.x) cells[b*675+f]=row[1+f];
    for(int f=i;f<192;f+=blockDim.x) ctx[b*192+f]=__uint_as_float(row[676+f]);
}

// One warp owns a physical game position. Each lane reads a single ordinal.
// Estimate each move on one half, and estimate its target on the other half.
K physical_field_gradient(int n,int residual,float weight,const float* logits,const float* ctx,
                          const float* scores,float* grad) {
    int ordinal=threadIdx.x, first=128*blockIdx.x+4*ordinal;
    int order[4]={0,1,2,3};
    if(ordinal%3==1){order[1]=2;order[2]=1;}
    if(ordinal%3==2){order[1]=3;order[2]=1;order[3]=2;}
    __shared__ float estimated[32][4],truth[32][4],difference[2][4];
    float p[4],q[4],mu[4],scale[4];
    for(int k=0;k<4;k++){
        int i=first+k;
        physical_value(logits+8*i,ctx+192*i,p[k],q[k],mu[k],scale[k]);
        estimated[ordinal][order[k]]=residual?p[k]:.5f*(p[k]+q[k]);
        truth[ordinal][order[k]]=terminal_mp(scores[i]);
    }
    __syncwarp();
    if(ordinal<8){
        int half=ordinal/4,move=ordinal%4;
        float d=0.f;
        for(int j=half;j<32;j+=2) d+=estimated[j][move]-truth[j^1][move];
        difference[half][move]=d/16.f;
    }
    __syncwarp();
    const float* gap=difference[ordinal%2];
    float center=.25f*(gap[0]+gap[1]+gap[2]+gap[3]);
    for(int k=0;k<4;k++){
        int i=first+k;
        if(ctx[192*i+127]<0.f)continue;
        float e=(128.f/n)*weight*(gap[order[k]]-center);
        if(residual){
            grad[8*i]+=2.f*e*p[k]*(1.f-p[k]);
            continue;
        }
        float ds=e*q[k]*(1.f-q[k]);
        grad[8*i]+=e*p[k]*(1.f-p[k]);
        grad[8*i+1]+=ds*32.f/scale[k];
        float t=tanhf(logits[8*i+2]);
        grad[8*i+2]-=ds*mu[k]/scale[k]*1.5f*(1.f-t*t);
    }
}
