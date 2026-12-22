// One private token per kept rack, one for unseen tiles and one for state.
// z[board,225,32] is immutable. Multiple rows may refer to the same board.
#define K extern "C" __global__ void
// Raw pool counts have their own projection into the spatial residual stream.
// The two kept racks already participate in the square stem's cross-checks.
K pool_offset(int rows, int width, const float* input, const float* weights, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    float sum = 0;
    for (int tile = 0; tile < 27; tile++)
        sum += input[(i / width) * 93 + 56 + tile] * weights[tile * width + i % width];
    out[i] = sum;
}
K pool_weight_grad(int rows, int width, const float* input, const float* derivative, float* grad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 27 * width) return;
    float sum = 0;
    for (int row = 0; row < rows; row++)
        sum += input[row * 93 + 56 + i / width] * derivative[row * width + i % width];
    grad[i] = sum;
}
__device__ float warp_sum(float v) {
    for (int s=16;s;s/=2) v+=__shfl_xor_sync(0xffffffff,v,s);
    return v;
}
__device__ float warp_max(float v) {
    for (int s=16;s;s/=2) v=fmaxf(v,__shfl_xor_sync(0xffffffff,v,s));
    return v;
}
// Each role has its own embedding, including its own intercept.
// Three 28-component tile tokens, then a 9-component state token.
K project(const float* inputs, const float* weights, float* tokens) {
    int row=blockIdx.x/4, role=blockIdx.x%4, c=threadIdx.x;
    int offset=role*28, width=role==3?9:28;
    float v=0;
    for(int j=0;j<width;j++) v+=inputs[row*93+offset+j]*weights[(offset+j)*32+c];
    tokens[blockIdx.x*32+c]=v;
}
K project_grad(int rows,const float* inputs,const float* dt,float* dw) {
    int j=blockIdx.x,c=threadIdx.x,role=j/28;
    float val=0;
    for(int r=0;r<rows;r++) val+=inputs[r*93+j]*dt[(r*4+role)*32+c];
    dw[j*32+c]=val;
}
// Two outputs share a hotspot distribution. A FiLM token scales and
// shifts each channel before applying tanh. An attention token supplies
// a dot-product key query and a separate linear value readout.
__device__ void square(int film,const float* z,const float* t,float& logit,float (&v)[2]) {
    logit=0; v[0]=0; v[1]=0;
    for(int k=0;k<16;k++) {
        float q=t[k], h=t[k+16];
        if(film) {
            logit+=tanhf((1+q)*z[k]+h)*0.25f;
            v[k/8]+=tanhf((1+q)*z[16+k]+h)*0.125f;
        } else {
            logit+=q*z[k]*0.25f;
            v[k/8]+=(1+h)*z[16+k]*0.125f;
        }
    }
}
K attend(int film,const int* boards,const float* z,const float* tokens,
         float* prob,float* pooled) {
    int t=blockIdx.x,r=t/4,lane=threadIdx.x;
    const float* board=z+boards[r]*225*32;
    float logits[8], values[8][2], high=-1e30f;
    for(int i=0;i<8;i++) {
        int sq=i*32+lane;
        if(sq>=225) break;
        square(film,board+sq*32,tokens+t*32,logits[i],values[i]);
        high=fmaxf(high,logits[i]);
    }
    high=warp_max(high);
    float total=0, y[2]={0,0};
    for(int i=0;i<8 && i*32+lane<225;i++) {
        logits[i]=expf(logits[i]-high);
        total+=logits[i];
    }
    float inv=1/warp_sum(total);
    for(int i=0;i<8 && i*32+lane<225;i++) {
        float p=logits[i]*inv;
        prob[t*225+i*32+lane]=p;
        for(int k=0;k<2;k++) y[k]+=p*values[i][k];
    }
    for(int k=0;k<2;k++) {
        float v=warp_sum(y[k]);
        if(!lane) pooled[t*2+k]=v;
    }
}
K attend_grad(int film,const int* boards,const float* z,const float* tokens,
              const float* prob,const float* pooled,const float* dy,const float* weights,float* dz,float* dt) {
    int t=blockIdx.x,r=t/4,lane=threadIdx.x;
    float dtoken[32]={};
    for(int sq=lane;sq<225;sq+=32) {
        int offset=(boards[r]*225+sq)*32;
        const float* x=z+offset;
        const float* tok=tokens+t*32;
        float p=prob[t*225+sq],v[2],ignored;
        square(film,x,tok,ignored,v);
        float dl=0;
        for(int k=0;k<2;k++) dl+=weights[93*32+(t%4)*2+k]*dy[2*r+k]*p*(v[k]-pooled[t*2+k]);
        for(int k=0;k<16;k++) {
            float q=tok[k], h=tok[k+16], dv=weights[93*32+(t%4)*2+k/8]*p*dy[2*r+k/8]*0.125f;
            float dk=dl*0.25f, dxk, dxv;
            if(film) {
                float key=tanhf((1+q)*x[k]+h), value=tanhf((1+q)*x[16+k]+h);
                dk*=1-key*key; dv*=1-value*value;
                dxk=(1+q)*dk; dxv=(1+q)*dv;
                dtoken[k]+=dk*x[k]+dv*x[k+16];
                dtoken[k+16]+=dk+dv;
            } else {
                dxk=dk*q; dxv=dv*(1+h);
                dtoken[k]+=dk*x[k]; dtoken[16+k]+=dv*x[k+16];
            }
            atomicAdd(dz+offset+k,dxk);
            atomicAdd(dz+offset+k+16,dxv);
        }
    }
    for(int k=0;k<32;k++) {
        float v=warp_sum(dtoken[k]);
        if(!lane) dt[t*32+k]=v;
    }
}
K combine(int rows,const float* pooled,const float* weights,float* pred) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=rows*2) return;
    int r=i/2,k=i%2;
    float value=weights[93*32+8+k];
    for(int t=0;t<4;t++) value+=weights[93*32+2*t+k]*pooled[(r*4+t)*2+k];
    pred[i]=value;
}
K combine_grad(int rows,const float* pooled,const float* dy,float* dw) {
    int i=blockIdx.x,k=i%2;
    float v=0;
    for(int r=threadIdx.x;r<rows;r+=32) v+=dy[r*2+k]*(i>=8?1.f:pooled[r*8+i]);
    v=warp_sum(v);
    if(!threadIdx.x) dw[93*32+i]=v;
}

// Targets are the spread residual in units of 32 points and terminal MP.
// The second output shifts the native log odds. Use fractional BCE for
// replicated settlements. The spread objective is half squared error.
K loss_grad(int rows,float scale,const float* target,const float* pred,float* dy) {
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r>=rows) return;
    float p=1/(1+expf(-target[3*r+2]-pred[2*r+1]));
    int s=r^1;  // adjacent rows are siblings from one physical deal
    float other=1/(1+expf(-target[3*s+2]-pred[2*s+1]));
    float spread_error=pred[2*r]-target[3*r];
    float spread_gap_error=spread_error-(pred[2*s]-target[3*s]);
    float mp_error=p-target[3*r+1];
    float mp_gap_error=mp_error-(other-target[3*s+1]);
    dy[2*r]=0.1f*scale*(spread_error+spread_gap_error)/rows;
    dy[2*r+1]=scale*(mp_error+mp_gap_error*p*(1-p))/rows;
}
K update(int n,float rate,float c1,float c2,float inv_scale,
         const float* dw,float* w,float* m,float* v) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float g=dw[i]*inv_scale;
    float a=m[i]=0.9f*m[i]+0.1f*g;
    float b=v[i]=0.999f*v[i]+0.001f*g*g;
    w[i]-=rate*(a*c1/(sqrtf(b*c2)+1e-8f)+0.01f*w[i]);
}
