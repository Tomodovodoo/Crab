// FP32 reductions include every parameter before the final pooling step.
K leaf_grad_metrics(int n,const float* absgrad,const float* gapgrad,float* stats){
    int i=I;
    float a=i<n?absgrad[i]/128.f:0.f,g=i<n?gapgrad[i]/128.f:0.f;
    float aa=sum32(a*a),gg=sum32(g*g),ag=sum32(a*g);
    __shared__ float sums[3][4];int lane=threadIdx.x%32,warp=threadIdx.x/32;
    if(!lane){sums[0][warp]=aa;sums[1][warp]=gg;sums[2][warp]=ag;}__syncthreads();
    if(threadIdx.x<3){int j=threadIdx.x;atomicAdd(stats+j,sums[j][0]+sums[j][1]+sums[j][2]+sums[j][3]);}
}
// Metadata per row: signed terminal spread, root sign, at horizon learnable,
// absolute exposure, fixed/native MP, group offset and group size.
K leaf_objective(int n,float scale,const unsigned* packed,const float* meta,
                 const float* pred,float* absolute,float* contrast,float* losses){
    int i=I;if(i>=n)return;
    const float* m=meta+7*i;
    const float* p=pred+46*i;
    const float* x=(const float*)(packed+LEAF_WORDS*i+675);
    int first=(int)m[5], count=(int)m[6];
    float avg_err=0,avg_shift=0;
    for(int j=first;j<first+count;j++){
        const float* s=meta+7*j;
        float mp=s[2]?pred[46*j+3]:s[4];
        avg_err+=s[1]*(mp-terminal_mp(s[0]));
        avg_shift+=s[1]*(mp-s[4]);
    }
    avg_err/=count;avg_shift/=count;
    float err=m[1]*(p[3]-terminal_mp(m[0]));
    float ge=m[2]*m[1]*(err-avg_err);
    // Separate absolute anchor on the common sibling correction.
    float anchor=m[2]*m[1]*avg_shift;
    int cls=m[0]>0?0:(m[0]==0?1:2);
    for(int j=0;j<3;j++){
        float jac=p[j]*(1.f-0.5f*j-p[3]);
        absolute[48*i+j]=scale*(m[3]*(p[j]-(j==cls)) + anchor*jac);
        contrast[48*i+j]=scale*ge*jac;
    }
    float bin=fminf(39.f,fmaxf(0.f,(m[0]-x[87])*.1f+19.5f));
    float spread_ce=0.f;
    for(int j=0;j<40;j++){
        float target=fmaxf(0.f,1.f-fabsf(bin-j));
        absolute[48*i+3+j]=scale*.5f*m[3]*(p[6+j]-target);
        if(target>0)spread_ce-=target*logf(fmaxf(1.e-30f,p[6+j]));
    }
    atomicAdd(losses,scale/128.f*m[3]*(-logf(fmaxf(1.e-30f,p[cls]))));
    atomicAdd(losses+1,scale/128.f*m[3]*spread_ce);
    if(m[2])atomicAdd(losses+2,scale/128.f*(err-avg_err)*(err-avg_err));
}
__device__ float leaf_half(unsigned short h) {
    float x;asm("cvt.f32.f16 %0,%1;":"=f"(x):"h"(h));return x;
}
// One lane for each value channel. Include value movement and the derivative
// of the learned attention weights in each overlapping region.
K leaf_token_back(int n,const float* proj,const float* film,const float* tokens,
                  const unsigned short* pool,const float* inverse,const float* dp,
                  float* dz,float* da){
    int sq=blockIdx.x,b=sq/225,q=sq%225,k=threadIdx.x;
    const int gs[3]={(q/15)*3+(q%15)/5,45+(q%15)*3+(q/15)/5,90};
    float dv=0;
    float dw[3];
    for(int role=0;role<3;role++){
        int g=gs[role],i=b*LEAF_POOL+32*g+k;
        float inv=inverse[91*b+g],v=tokens[sq*LEAF_STEM+k];
        dv+=dp[i]*tokens[sq*LEAF_STEM+32+role]*inv;
        dw[role]=sum32(dp[i]*(v-leaf_half(pool[i])))*inv;
    }
    for(int ch=k;ch<LEAF_STEM;ch+=32){
        const float* f=film+b*2*LEAF_STEM;
        float gain=1+tanhf(f[ch]),a=proj[sq*LEAF_STEM+ch]*gain+f[LEAF_STEM+ch];
        float grad=0;
        if(ch<32){float s=1.f/(1.f+expf(-a));grad=dv*s*(1+a*(1-s));}
        else if(ch<35){float t=tanhf(a);grad=dw[ch-32]*tokens[sq*LEAF_STEM+ch]*2*(1-t*t);}
        da[sq*LEAF_STEM+ch]=grad;
        dz[sq*LEAF_STEM+ch]=grad*gain;
    }
}
K leaf_film_back(int rows,const float* proj,const float* film,const float* da,float* df){
    int i=I;if(i>=rows*LEAF_STEM)return;
    int b=i/LEAF_STEM,ch=i%LEAF_STEM;
    float gs=0,bs=0;
    for(int q=0;q<225;q++){
        int s=(225*b+q)*LEAF_STEM+ch;float g=da[s];
        gs+=g*proj[s];bs+=g;
    }
    float t=tanhf(film[2*LEAF_STEM*b+ch]);
    df[2*LEAF_STEM*b+ch]=gs*(1-t*t);df[2*LEAF_STEM*b+LEAF_STEM+ch]=bs;
}

K scaled_half(int n,const float* dx,float scale,unsigned short* result){
    int i=I;
    if(i<n)result[i]=to_half(fmaf(scale,dx[i],0.f));
}
K gateback_half(int n,int m,const float* x,const float* dy,unsigned short* dx){
    int i=I;
    if(i>=n)return;
    int a=(i/m)*2*m+i%m;
    float v=x[a],p=1/(1+expf(-v));
    dx[a]=to_half(dy[i]*x[a+m]*p*(1+v*(1-p)));
    dx[a+m]=to_half(dy[i]*v*p);
}
