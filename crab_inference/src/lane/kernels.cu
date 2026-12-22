// All token activations are [example, row, column, channel]. Reductions use FP32.
#define I (int)(blockIdx.x*blockDim.x+threadIdx.x)
#define K extern "C" __global__ void
__device__ float terminal_mp(float s){return s>0?1.f:(s==0?.5f:0.f);}
__device__ float mp_at(const float* y,const float* meta,int i){
    return 1.f/(1.f+expf(-(meta[5*i+2]+y[48*i+41])));
}
// The score-independent trunk predicts a terminal spread shift and scale.
__device__ float critic_scale(float raw) {
    return 8.f+32.f*(fmaxf(raw,0.f)+log1pf(expf(-fabsf(raw))));
}
__device__ float critic_logit(const float* y,const float* m) {
    return (m[4]+32.f*y[42])/critic_scale(y[41]);
}
// Each batch contains complete contiguous same-world sibling groups.
K cutoff_grad(int rows,int groups,int distribution,float pair_weight,const float* y,const float* meta,float* grad){
    int i=I;if(i>=rows)return;
    const float* m=meta+5*i;
    if(distribution){
        const float* z=y+48*i;
        int j=i^1;
        float scale=critic_scale(z[41]),mu=m[4]+32.f*z[42];
        float v=mu/scale,p=1.f/(1.f+expf(-v)),t=terminal_mp(m[1]);
        float other=1.f/(1.f+expf(-critic_logit(y+48*j,meta+5*j)));
        float gap=(p-t)-(other-terminal_mp(meta[5*j+1]));
        float dv=p-t+4.f*gap*p*(1.f-p);
        float e=(mu-m[1])/scale, de=tanhf(.5f*e);
        float norm=128.f/rows;
        grad[48*i+42]=norm*32.f*(dv+de)/scale;
        grad[48*i+41]=norm*(1.f-e*de-v*dv)/scale*32.f/(1.f+expf(-z[41]));
        return;
    }
    int lo=i,hi=i+1;
    while(lo>0 && meta[5*(lo-1)]==m[0])--lo;
    while(hi<rows && meta[5*hi]==m[0])++hi;
    float norm=128.f/(groups*(hi-lo));
    float p=mp_at(y,meta,i),target=terminal_mp(m[1]);
    float pair=0.f;int peers=0;
    for(int j=lo;j<hi;++j){
        if(!meta[5*j+3] || !m[3] || j==i)continue;
        ++peers;
        pair+=(p-mp_at(y,meta,j))-(target-terminal_mp(meta[5*j+1]));
    }
    float dp=peers?4.f*pair*p*(1.f-p)/(peers*(peers+1)):0.f;
    float e=(m[4]-m[1])/32.f+y[48*i+42];
    float gap=0;
    for(int j=lo;j<hi;j++) if(j!=i) gap+=e-((meta[j*5+4]-meta[j*5+1])/32.f+y[j*48+42]);
    grad[48*i+42]=norm*(.2f*tanhf(e)+.2f*tanhf(gap));
    grad[48*i+41]=norm*(p-target)+128.f/groups*pair_weight*dp;
    float z[41],mx=-1e30f,den=0.f;
    for(int k=0;k<41;++k){
        float d=((k-20)*10.f-m[4])/65.f;
        z[k]=y[48*i+k]-.5f*d*d;mx=fmaxf(mx,z[k]);
    }
    for(int k=0;k<41;++k){z[k]=expf(z[k]-mx);den+=z[k];}
    int bin=min(40,max(0,(int)roundf(m[1]/10.f)+20));
    for(int k=0;k<41;++k)grad[48*i+k]=norm*(z[k]/den-(k==bin));
}
__device__ float sum32(float x) {
    for(int d=16;d;d/=2) x+=__shfl_xor_sync(0xffffffff,x,d);
    return x;
}
__device__ unsigned short to_half(float x){
    unsigned short h;
    asm("cvt.rn.f16.f32 %0,%1;":"=h"(h):"f"(x));
    return h;
}
K halfcast(int n,const float* x,unsigned short* y){
    int i=I; if(i<n)y[i]=to_half(x[i]);
}
// One block per physical wave. Compute each group's CE and mean pair
// penalty with equal weight per group; combine waves on the arm's stream.
K cutoff_objective(int rows,int distribution,float pair,const float* y,const float* meta,double* stats){
    __shared__ double loss[32];
    int lane=threadIdx.x, groups=0;
    double sum=0;
    for(int i=lane;i<rows;i+=32){
        const float* m=meta+5*i;
        if(distribution){
            int j=i^1;
            const float* z=y+i*48;
            double scale=critic_scale(z[41]),v=critic_logit(z,m);
            double t=terminal_mp(m[1]),e=(m[4]+32.*z[42]-m[1])/scale;
            double p=1./(1.+exp(-v));
            double q=1./(1.+exp(-double(critic_logit(y+j*48,meta+j*5))));
            double gap=(p-t)-(q-terminal_mp(meta[j*5+1]));
            sum+=.5*(log(scale)+fabs(e)+2.*log1p(exp(-fabs(e)))
                     +fmax(v,0.)-t*v+log1p(exp(-fabs(v)))+gap*gap);
            groups+=(i%2==0);
            continue;
        }
        int lo=i,hi=i+1;
        while(lo>0 && meta[5*(lo-1)]==m[0])--lo;
        while(hi<rows && meta[5*hi]==m[0])++hi;
        groups+=(i==lo);
        double t=terminal_mp(m[1]),v=(double)m[2]+y[i*48+41];
        double ce=fmax(v,0.)-v*t+log1p(exp(-fabs(v)));
        int bin=min(40,max(0,(int)roundf(m[1]/10.f)+20));
        float z[41],mx=-1e30f;
        double den=0;
        for(int k=0;k<41;k++){
            float d=((k-20)*10.f-m[4])/65.f;
            z[k]=y[48*i+k]-.5f*d*d;
            mx=fmaxf(mx,z[k]);
        }
        for(int k=0;k<41;k++)den+=exp((double)z[k]-mx);
        double e=(m[4]-m[1])/32.+y[i*48+42];
        int j=(i==lo)?i+1:i-1;
        double gap=e-((meta[5*j+4]-meta[5*j+1])/32.+y[j*48+42]);
        double reg=.2*(fabs(e)+log1p(exp(-2*fabs(e)))-log(2.))+.1*(fabs(gap)+log1p(exp(-2*fabs(gap)))-log(2.));
        sum+=(reg+ce+mx-z[bin]+log(den))/(hi-lo);
        if(m[3] && pair){
            double squared=0;
            int peers=0;
            for(int j=lo;j<hi;j++)if(j!=i && meta[5*j+3]){
                double e=(mp_at(y,meta,i)-mp_at(y,meta,j))-(t-terminal_mp(meta[5*j+1]));
                squared+=e*e;
                peers++;
            }
            if(peers)sum+=pair*squared/(peers*(peers+1));
        }
    }
    loss[lane]=sum;
    __syncwarp();
    for(int d=16;d;d/=2)groups+=__shfl_down_sync(0xffffffff,groups,d);
    if(!lane){
        double total=0;
        for(int j=0;j<32;j++)total+=loss[j];
        stats[0]+=total;
        stats[1]+=groups;
    }
}
K add(int n,const float* a,float* b,float scale){int i=I;if(i<n)b[i]+=scale*a[i];}
K rms_norm(int h,const float* x,const float* gain,float* y,float* inv){
    int r=blockIdx.x,l=threadIdx.x; float ss=0;
    for(int c=l;c<h;c+=32){float v=x[r*h+c];ss+=v*v;}
    float k=rsqrtf(sum32(ss)/h+1e-5f);
    if(!l)inv[r]=k;
    for(int c=l;c<h;c+=32)y[r*h+c]=x[r*h+c]*k*gain[c];
}
K normback(int h,const float* x,const float* gain,const float* inv,const float* dy,float* dx,float* dg){
    int r=blockIdx.x,l=threadIdx.x; float dot=0,k=inv[r];
    for(int c=l;c<h;c+=32)dot+=x[r*h+c]*dy[r*h+c]*gain[c];
    dot=sum32(dot)*k*k/h;
    for(int c=l;c<h;c+=32){int i=r*h+c;dx[i]+=k*(dy[i]*gain[c]-x[i]*dot);atomicAdd(dg+c,dy[i]*x[i]*k);}
}
// Bit 0 alternates the head axes. Bit 1 selects all 15 destinations with a
// learned relative bias over offsets -14..14. Older checkpoints use +/-7.
__device__ int axial_offset(int mode, int slot, int position) {
    return (mode & 2) ? slot - position : slot - 7;
}
__device__ int axial_bias(int mode, int head, int slot, int offset) {
    return (mode & 2) ? head * 29 + offset + 14 : head * 15 + slot;
}
K attend(int h,int flip,int side,const float* qkv,const float* bias,float* prob,float* out){
    int z=blockIdx.x,heads=h/32,r=z/heads,head=z%heads,l=threadIdx.x;
    int axis=(head+flip)&1, pos=axis?(r/side)%side:r%side, stride=axis?side:1;
    int c=head*32+l,i=r*3*h+c;
    float q=qkv[i],maxlog=-1e30f,den=0,acc=0,logit[15];
    for(int j=0;j<15;j++){int d=axial_offset(flip,j,pos);
        if(pos+d<0||pos+d>=side){logit[j]=-1e30f;continue;}
        float a=sum32(q*qkv[i+d*stride*3*h+h])*0.1767766953f+bias[axial_bias(flip,head,j,d)];
        logit[j]=a; maxlog=fmaxf(a,maxlog);
    }
    for(int j=0;j<15;j++){logit[j]=expf(logit[j]-maxlog);den+=logit[j];}
    for(int j=0;j<15;j++){int d=axial_offset(flip,j,pos);float p=logit[j]/den;
        if(!l)prob[z*15+j]=p;
        if(pos+d>=0&&pos+d<side)acc+=p*qkv[i+d*stride*3*h+2*h];}
    out[r*h+c]=acc;
}
K attback(int h,int flip,int side,const float* qkv,const float* prob,const float* y,const float* dy,float* dqkv,float* db){
    int z=blockIdx.x,heads=h/32,r=z/heads,head=z%heads,l=threadIdx.x;
    int axis=(head+flip)&1,pos=axis?(r/side)%side:r%side,stride=axis?side:1;
    int c=head*32+l,i=r*3*h+c;float dq=0,g=dy[r*h+c],v=y[r*h+c];
    for(int j=0;j<15;j++){int d=axial_offset(flip,j,pos);if(pos+d<0||pos+d>=side)continue;
        int k=i+d*stride*3*h;float p=prob[z*15+j];
        float ds=p*sum32(g*(qkv[k+2*h]-v));
        if(!l)atomicAdd(db+axial_bias(flip,head,j,d),ds);
        dq+=ds*qkv[k+h];atomicAdd(dqkv+k+h,ds*0.1767766953f*qkv[i]);
        atomicAdd(dqkv+k+2*h,p*g);
    }dqkv[i]=dq*0.1767766953f;
}
K gate(int n,int m,const float* x,float* y){int i=I;if(i>=n)return;int a=(i/m)*2*m+i%m;float v=x[a];y[i]=v/(1+expf(-v))*x[a+m];}
// Streaming trainer uses one writer per gradient. Reduce shared gains and
// attention biases in a fixed order rather than scheduling atomic additions.
K normback_rows(int h,const float* x,const float* gain,const float* inv,const float* dy,float* dx,float* terms){
    int r=blockIdx.x,l=threadIdx.x;
    float k=inv[r],dot=0;
    for(int c=l;c<h;c+=32)dot+=x[r*h+c]*dy[r*h+c]*gain[c];
    dot=sum32(dot)*k*k/h;
    for(int c=l;c<h;c+=32){
        int i=r*h+c;
        dx[i]+=k*(dy[i]*gain[c]-x[i]*dot);
        terms[i]=dy[i]*x[i]*k;
    }
}
K sum_columns(int rows,int cols,const float* terms,float* out){
    int col=blockIdx.x,l=threadIdx.x;
    float v=0;
    for(int r=l;r<rows;r+=32)v+=terms[r*cols+col];
    v=sum32(v);
    if(!l)out[col]=v;
}
K attback_query(int h,int flip,int side,const float* qkv,const float* prob,const float* y,const float* dy,float* dqkv,float* ds){
    int z=blockIdx.x,heads=h/32,r=z/heads,head=z%heads,l=threadIdx.x;
    int axis=(head+flip)&1,pos=axis?(r/side)%side:r%side,stride=axis?side:1;
    int c=head*32+l,i=r*3*h+c;
    float dq=0;
    for(int j=0;j<15;j++){
        int d=axial_offset(flip,j,pos);float term=0;
        if(pos+d>=0 && pos+d<side){
            int k=i+d*stride*3*h;
            term=prob[z*15+j]*sum32(dy[r*h+c]*(qkv[k+2*h]-y[r*h+c]));
            dq+=term*qkv[k+h];
        }
        if(!l)ds[z*15+j]=term;
    }
    dqkv[i]=dq*0.1767766953f;
}
K attback_key(int h,int flip,int side,const float* qkv,const float* prob,const float* dy,const float* ds,float* dqkv){
    int z=blockIdx.x,heads=h/32,r=z/heads,head=z%heads,l=threadIdx.x;
    int axis=(head+flip)&1,pos=axis?(r/side)%side:r%side,stride=axis?side:1;
    int c=head*32+l,i=r*3*h+c;
    float dk=0,dv=0;
    for(int j=0;j<15;j++){
        int d=(flip&2)?pos-j:j-7;
        if(pos-d<0 || pos-d>=side)continue;
        int q=r-d*stride,t=(q*heads+head)*15+((flip&2)?pos:j);
        dk+=ds[t]*0.1767766953f*qkv[q*3*h+c];
        dv+=prob[t]*dy[q*h+c];
    }
    dqkv[i+h]=dk;dqkv[i+2*h]=dv;
}
// Sum softmax derivatives by signed distance for the full-line checkpoint.
K axial_relative_grad(int rows, int width, int flip, const float* scores, float* bias) {
    int index = blockIdx.x, head = index / 29, offset = index % 29 - 14;
    int heads = width / 32;
    bool vertical = (head + flip) & 1;
    float sum = 0;
    for (int row = threadIdx.x; row < rows; row += 32) {
        int position = vertical ? (row / 15) % 15 : row % 15;
        int destination = position + offset;
        if (destination >= 0 && destination < 15) {
            sum += scores[(row * heads + head) * 15 + destination];
        }
    }
    sum = sum32(sum);
    if (threadIdx.x == 0) bias[index] = sum;
}

K axial_film(int count, int width, const float* input, const float* parameters, float* output) {
    int i = I;
    if (i >= count) return;
    int offset = (i / width / 225) * 2 * width + i % width;
    float scale = 1.f + .25f * tanhf(parameters[offset]);
    output[i] = input[i] * scale + .25f * parameters[offset + width];
}

K axial_film_back(int width, const float* input, const float* parameters,
                  float* derivative, float* parameter_grad) {
    int channel = blockIdx.x % width, board = blockIdx.x / width;
    int offset = board * 2 * width + channel;
    float gain = tanhf(parameters[offset]);
    float scale_sum = 0, shift_sum = 0;
    for (int square = threadIdx.x; square < 225; square += 32) {
        int i = (board * 225 + square) * width + channel;
        float upstream = derivative[i];
        scale_sum += upstream * input[i];
        shift_sum += upstream;
        derivative[i] = upstream * (1.f + .25f * gain);
    }
    scale_sum = sum32(scale_sum);
    shift_sum = sum32(shift_sum);
    if (threadIdx.x == 0) {
        parameter_grad[offset] = .25f * (1.f - gain * gain) * scale_sum;
        parameter_grad[offset + width] = .25f * shift_sum;
    }
}
K gateback(int n,int m,const float* x,const float* dy,float* dx){
    int i=I;if(i>=n)return;int a=(i/m)*2*m+i%m;float v=x[a],p=1/(1+expf(-v));
    dx[a]=dy[i]*x[a+m]*p*(1+v*(1-p));dx[a+m]=dy[i]*v*p;
}
K pool(int n,int h,const float* x,float* y){
    int i=I;if(i>=n)return;int b=i/h,c=i%h;float s=0;
    for(int q=0;q<225;q++)s+=x[(225*b+q)*h+c];y[i]=s/225;
}
K poolback(int n,int h,const float* dy,float* dx){int i=I;if(i<n)dx[i]=dy[i/(225*h)*h+i%h]/225;}
K adam(int n,float lr,float c1,float c2,float decay,float ema,const float* grad,float* w,float* m,float* v,float* avg){
    int i=I;if(i>=n)return;float g=grad[i]/128.f;float a=m[i]=0.9f*m[i]+0.1f*g;
    float b=v[i]=0.999f*v[i]+0.001f*g*g;
    float p=w[i]-lr*(c1*a/(sqrtf(c2*b)+1e-8f)+decay*w[i]);w[i]=p;avg[i]+= (1-ema)*(p-avg[i]);
}
__constant__ int english_points[26]={1,3,3,2,1,4,2,4,1,8,5,1,3,1,1,3,10,1,1,1,1,4,4,8,4,10};
K expand(int n,int integrated,const unsigned* cells,const float* ctx,unsigned short* out){
    int i=I;if(i>=n)return;int width=integrated==6?256:224;int r=i/width,c=i%width,b=r/225,q=r%225;
    unsigned p=cells[r*3];unsigned tile=p&127;float v=0;
    if(c<27)v=tile==c;
    else if(c==27)v=(p>>7)&1;
    else if(c==28)v=(p>>8)&1;
    else if(c==29)v=tile?0:((p>>9)&3)*.5f;
    else if(c==30)v=tile?0:((p>>11)&3)*.5f;
    else if(c<83)v=(cells[r*3+1+(c-31)/26]>>(1+(c-31)%26))&1;
    else if(c==83)v=((p>>13)&255)/32.f;
    else if(c==84)v=((p>>21)&255)/32.f;
    else if(c==85)v=(q/15-7)/7.f;
    else if(c==86)v=(q%15-7)/7.f;
    else if(c==87)v=1;
    else if (integrated == 6 && c>=250) v=ctx[128*b+81+c-250];
    else if (integrated == 6) {
        int plane=c-88, hand=plane/54, axis=(plane/27)%2, letter=plane%27;
        unsigned mask=cells[3*r+1+axis];
        bool allowed=letter==26 ? mask!=0 : ((mask>>(1+letter))&1)!=0;
        v=allowed ? ctx[128*b+27*hand+letter] : 0.f;
    }
    else if (integrated >= 4) {
        if (c < 192) {
            int plane = c - 88, axis = (plane / 26) % 2, letter = plane % 26;
            int inventory = plane >= 52 ? (ctx[b*128+127] == 1.f ? 96 : 27) : 0;
            unsigned allowed = (cells[3 * r + 1 + axis] >> (letter + 1)) & 1;
            v = allowed * ctx[b * 128 + inventory + letter];
        } else if (c < 200) {
            int span = c - 192, axis = (span / 2) % 2;
            int step = (span & 1) ? 1 : -1, stride = axis ? 15 : 1;
            int position = axis ? q / 15 : q % 15, count = 0;
            for (int dest = position + step; dest >= 0 && dest < 15; dest += step) {
                bool occupied = (cells[3 * (r + (dest - position) * stride)] & 127) != 0;
                if (occupied != (span < 4)) break;
                count++;
            }
            v = count / 14.f;
        } else if (c < 204) {
            int plane = c - 200;
            int blank = plane >= 2 ? (ctx[b*128+127] == 1.f ? 122 : 53) : 26;
            v = cells[3 * r + 1 + (plane & 1)] ? ctx[b * 128 + blank] : 0.f;
        } else if (c < 208) {
            int plane = c - 204;
            unsigned mask = cells[3 * r + 1 + (plane & 1)];
            v = plane < 2 ? __popc(mask) / 26.f : (mask != 0 && mask != 0x07fffffeu);
        } else {
            v = ctx[b * 128 + 80 + c - 208];
        }
    }
    else if(integrated && c>=88 && c<96 && tile==0){
        int seat=(c-88)/4, axis=(c/2)&1, blank=c&1;
        unsigned mask=cells[r*3+1+axis]>>1;
        const float* rack=ctx+b*128+seat*96;
        float scale=1.f;
        if(integrated>=2 && seat==1 && ctx[b*128+92]==1.f){
            rack=ctx+b*128+27;
            float held=7.f*ctx[b*128+82];
            scale=2.f*held/fmaxf(1.f,86.f*ctx[b*128+81]+held);
        }
        if(blank)v=mask?rack[26]*scale:0;
        else for(int t=0;t<26;t++) if((mask>>t)&1){
            float points=integrated>=2 ? english_points[t]*(1+((p>>9)&3))*(1+((p>>11)&3))*.25f : 1.f;
            v+=rack[t]*scale*points;
        }
    }
    else if(c>=96)v=ctx[b*128+c-96];
    // Fold 3x3 square neighborhoods into 25 patch tokens. Position within a
    // patch selects distinct input projection weights.
    int dest=(integrated==3 || integrated==5) ? ((b*25+(q/45)*5+(q%15)/3)*9+(q/15%3)*3+q%3)*224+c : i;
    out[dest]=to_half(v);
}
K score_independent_context(int n,const float* ctx,float* out){
    int i=I;if(i>=n)return;
    int c=i%128,base=i-c;
    float v=ctx[i];
    if(c==83 || c==84)v=0.f;
    if(c==90 && ctx[base+92]==0.f)v-=(ctx[base+83]-ctx[base+84])*6.25f;
    out[i]=v;
}

// A trained token channel supplies each head's logit. Each warp reduces one
// head over the whole board and stores its normalized weights for backprop.
K hotspot(int tokens,int width,int h,const float* x,float* probs,float* out){
    // A negative token count enables full-row, full-column and global heads.
    // The line heads assign equal mass to each line and learn where on that
    // line to spend it, retaining rare high-value lanes on crowded boards.
    bool axial=tokens<0; tokens=abs(tokens);
    int head=blockIdx.x, lane=threadIdx.x, base=head/(h/32)*tokens*width;
    int start=base+(head%(h/32))*32, query=width==h?start:base+h+head%(h/32);
    int axis=(head%(h/32))%3;
    if(axial && axis!=2){
        float pooled=0;
        for(int line=0;line<15;line++){
            int start_q=axis?line:15*line, stride=axis?15:1;
            float maxlog=-1e30f;
            for(int j=0;j<15;j++)maxlog=fmaxf(maxlog,x[query+(start_q+stride*j)*width]);
            float den=0,mean=0;
            for(int j=0;j<15;j++){
                int q=start_q+stride*j;
                float w=expf(x[query+q*width]-maxlog);
                mean+=w*x[start+q*width+lane];den+=w;
                if(!lane)probs[head*tokens+q]=w;
            }
            pooled+=mean/den;
            if(!lane)for(int j=0;j<15;j++)probs[head*tokens+start_q+stride*j]/=15.f*den;
        }
        out[head*32+lane]=pooled/15.f;
        return;
    }
    float mx=-1e30f;
    for(int q=0;q<tokens;q++)mx=fmaxf(mx,x[query+q*width]);
    float sum=0,den=0;
    for(int q=0;q<tokens;q++){
        float w=expf(x[query+q*width]-mx);
        den+=w;sum+=w*x[start+q*width+lane];
        if(!lane)probs[head*tokens+q]=w;
    }
    if(!lane)for(int q=0;q<tokens;q++)probs[head*tokens+q]/=den;
    out[head*32+lane]=sum/den;
}
K hotspot_back(int tokens,int width,int h,const float* x,const float* probs,const float* pool,const float* dy,float* dx){
    bool axial=tokens<0;tokens=abs(tokens);
    int warp=blockIdx.x, lane=threadIdx.x,r=warp/(h/32),head=(r/tokens)*(h/32)+warp%(h/32);
    int i=r*width+(warp%(h/32))*32+lane,c=head*32+lane;
    float mean=pool[c];int axis=(warp%(h/32))%3;
    if(axial && axis!=2){
        int q=r%tokens, start_q=axis?q%15:(q/15)*15, stride=axis?15:1;
        mean=0;
        for(int j=0;j<15;j++){
            int s=start_q+stride*j;
            mean+=15.f*probs[head*tokens+s]*x[i+(s-q)*width];
        }
    }
    float p=probs[head*tokens+r%tokens],ds=sum32((x[i]-mean)*dy[c]);
    dx[i]=p*(dy[c]+(width==h && !lane?ds:0));
    if(width!=h && !lane)dx[r*width+h+warp%(h/32)]=p*ds;
}
K block_context(int n,int h,int layer,int tokens,const float* ctx,float* x){
    int i=I;if(i<n)x[i]+=.25f*ctx[(i/h/tokens)*128+((i%h+layer*37)%128)];
}
K grad_squared(int n,const float* g,float* total){
    int i=I;float v=i<n?g[i]/128.f:0.f;
    v=sum32(v*v);if(!(threadIdx.x%32))atomicAdd(total,v);
}
K gather_pairs(int n,const unsigned* ids,const unsigned* packed,unsigned* cells,float* ctx,float* meta){
    int i=I;if(i>=n)return;
    int r=i/808,c=i%808;
    unsigned word=packed[(2*ids[r/2]+r%2)*808+c];
    if(c<675)cells[r*675+c]=word;
    else if(c<803)ctx[r*128+c-675]=__uint_as_float(word);
    else meta[r*5+c-803]=c==803?(float)(r/2):__uint_as_float(word);
}
K record_norm(const float* squared,double* stats){
    if(threadIdx.x)return;
    stats[2]+=sqrtf(*squared);stats[3]+=1;
}

// Replicate only the readout for additional terminal draws. All five draws
// share a single trunk pass and one AdamW update per pair of observations.
K draw_readouts(int repeats,int rows,const unsigned* ids,const int* extra,const float* y,const float* meta,float* repeated,float* labels){
    int i=I;if(i>=rows*repeats*48)return;
    int r=i/48,c=i%48,draw=r/rows,src=r%rows;
    repeated[i]=y[src*48+c];
    if(c<5){
        float v=meta[src*5+c];
        if(c==0)v=r/2;
        if(c==1 && draw)v=(float)extra[ids[src/2]*(repeats-1)*2+(draw-1)*2+src%2];
        labels[r*5+c]=v;
    }
}
K combine_draw_grad(int repeats,int n,const float* repeated,float* grad){
    int i=I;if(i>=n)return;
    float v=0;
    for(int draw=0;draw<repeats;draw++)v+=repeated[draw*n+i];
    grad[i]=v;
}

// Cross entropy against the linear projection onto adjacent bin centers,
// plus the Brier score at the observed post-action margin.
K trajectory_gradient(int rows, int regularized, const float* logits, const float* labels, unsigned short* grad) {
    int row = blockIdx.x, lane = threadIdx.x;
    float margin = labels[4*row], spread = labels[4*row+1];
    __shared__ float weights[64], scratch[64];
    float z = lane < 48 ? logits[row*48+lane] : -1e30f;
    scratch[lane] = z;
    __syncthreads();
    for(int n=32;n;n/=2) { if(lane<n) scratch[lane]=fmaxf(scratch[lane],scratch[lane+n]); __syncthreads(); }
    weights[lane] = lane < 48 ? expf(z-scratch[0]) : 0.f;
    __syncthreads();
    scratch[lane]=weights[lane];
    __syncthreads();
    for(int n=32;n;n/=2) { if(lane<n) scratch[lane]+=scratch[lane+n]; __syncthreads(); }
    float prob=weights[lane]/scratch[0];
    float win=fminf(1.f,fmaxf(0.f,(lane-23.f)+margin/8.f));
    __syncthreads();
    scratch[lane]=prob*win;
    __syncthreads();
    for(int n=32;n;n/=2) { if(lane<n) scratch[lane]+=scratch[lane+n]; __syncthreads(); }
    float mp=scratch[0];
    // Derivative of the ranked probability score w.r.t. each bin mass.
    // End bins collect tail mass; CDF targets use the settled remaining spread.
    float ranked=0.f;
    if(regularized) {
        weights[lane]=prob;
        __syncthreads();
        float cumulative=0.f;
        for(int j=0;j<47;++j) {
            cumulative+=weights[j];
            if(j>=lane) ranked+=2.f*(cumulative-(spread-margin<(j-23.f)*8.f))/47.f;
        }
        __syncthreads();
        scratch[lane]=prob*ranked;
        __syncthreads();
        for(int n=32;n;n/=2) { if(lane<n) scratch[lane]+=scratch[lane+n]; __syncthreads(); }
        ranked=prob*(ranked-scratch[0]);
    }
    if(lane<48) {
        float center=fminf(47.f,fmaxf(0.f,(spread-margin)/8.f+23.5f));
        float projected=fmaxf(0.f,1.f-fabsf(lane-center));
        float d=prob-projected+2.f*(mp-terminal_mp(spread))*prob*(win-mp);
        if(regularized) {
            float scale=labels[4*row+3], mu=labels[4*row+2]-margin;
            float left=(lane-24.f)*8.f;
            float prior=0.f;
            if(scale>0.f) {
                float lo=lane==0?0.f:1.f/(1.f+expf((mu-left)/scale));
                float hi=lane==47?1.f:1.f/(1.f+expf((mu-left-8.f)/scale));
                prior=.18f*(prob-(hi-lo));
            }
            d=.12f*(prob-projected)+prior+ranked+2.f*(mp-terminal_mp(spread))*prob*(win-mp);
        }
        grad[row*48+lane]=to_half(128.f*d/rows);
    }
}

// The first nine hotspot value channels of each 3x3 token forecast the nine
// squares separately. A fixed negative bias initializes a rare-event prior.
K reply_square_gradient(int n, int width, const float* tokens,
                        const unsigned char* counts, float* dx) {
    int i=I;
    if(i>=n) return;
    int q=i%225, row=q/15, col=q%15;
    int token=(i/225)*25+(row/3)*5+col/3;
    int j=token*width+(row%3)*3+col%3;
    float p=1.f/(1.f+expf(3.5f-tokens[j]));
    dx[j]+=(128.f*8.f/n)*(p-counts[i]/32.f);
}

// Separate choice likelihood, conditional D3 match expectation, mean reply
// score and completed terminal outcome. The D3 residual also learns differences
// within each common-rack field, cancelling much of the rack draw noise.
K afterfield_gradient(int rows, int groups, int kl_only, const float* output, const float* labels,
                      unsigned short* gradient) {
    int row = I;
    if (row >= rows) return;
    const int stride = 12;
    const int heads = 48;
    const float* target = labels + row * stride;
    const float* y = output + row * heads;
    unsigned short* grad = gradient + row * heads;

    int first = row, end = (int)target[0];
    while (first > 0 && labels[(first - 1) * stride] == target[0]) --first;
    int count = end - first;
    float max_policy = -1e30f, sum_error = 0.f;
    for (int j = first; j < end; ++j) {
        const float* t = labels + j * stride;
        const float* prediction = output + j * heads;
        max_policy = fmaxf(max_policy, t[1] + prediction[0]);
        float mp = 1.f / (1.f + expf(-(t[2] + prediction[1])));
        sum_error += mp - t[3];
    }
    float denominator = 0.f;
    for (int j = first; j < end; ++j)
        denominator += expf(labels[stride*j+1] + output[heads*j] - max_policy);

    float norm = 128.f / (groups * count);
    float policy = expf(target[1] + y[0] - max_policy) / denominator;
    float d3_mp = 1.f / (1.f + expf(-(target[2] + y[1])));
    float error = d3_mp - target[3];
    grad[0] = to_half(128.f / groups * (policy - target[6]));
    grad[1] = to_half(norm * (error + 64.f * d3_mp * (1.f - d3_mp) *
                                    (error - sum_error / count)));
    grad[2] = to_half(norm * (y[2] - (target[4] - 40.f) / 16.f));
    if (target[5] >= 0.f) {
        // Two sibling actions carry independently settled terminal match points.
        float terminal_mp = 1.f / (1.f + expf(-(target[2] + y[3])));
        grad[3] = to_half(64.f / groups * (terminal_mp - target[5]));
    }

    if (target[7] < 0.f) return;
    float teacher_mp = 1.f / (1.f + expf(-(target[2] + y[4])));
    float teacher_gradient = kl_only ? 0.f : norm * (teacher_mp - target[7]);
    if (target[11] >= 0.f) {
        // Learn the teacher's within-position preference as well as its absolute
        // probability. The searched-choice head keeps its own factual target.
        const float temperature = .18f;
        float largest = -1e30f, sum = 0.f;
        for (int j = first; j < end; ++j)
            largest = fmaxf(largest, (labels[stride*j+2] + output[heads*j+4]) / temperature);
        for (int j = first; j < end; ++j)
            sum += expf((labels[stride*j+2] + output[heads*j+4]) / temperature - largest);
        float prob = expf((target[2] + y[4]) / temperature - largest) / sum;
        teacher_gradient += 64.f / (groups * temperature) * (prob - target[11]);
    }
    grad[4] = to_half(teacher_gradient);
    grad[5] = to_half(norm * (y[5] - target[8]));
    grad[6] = to_half(norm * (1.f / (1.f + expf(-y[6])) - target[9]));
    grad[7] = to_half(norm * (y[7] - (target[10] - 40.f) / 16.f));
}

// One independently projected logit per square and event. A count of 255
// masks an unobserved target; zeros from an observed pass are valid labels.
K afterfield_map_gradient(int n, int channels, int width, float weight_scale, const float* tokens,
                          const unsigned char* counts, float* dx) {
    int i = I;
    if (i >= n || counts[i] == 255) return;
    int channel = i % channels;
    int weight = (channel < 2) ? 8 : 4;
    int j = (i / channels) * width + (width - 4) + channel;
    float prior = channel < 2 ? -3.5f : -5.f;
    float p = 1.f / (1.f + expf(-(tokens[j] + prior)));
    dx[j] = weight_scale * (128.f * weight * channels / n) * (p - counts[i] / 32.f);
}

// The resolved terminal spread is in last-mover order. Its sign supervises
// WDL and its difference from the postmove margin supervises the swing.
K settled_field_gradient(int rows, float spread_scale, const float* output, const float* labels, unsigned short* g) {
    int i=I;
    if (i>=rows) return;
    const float* t=labels+3*i;
    const float* y=output+48*i;
    float norm=128.f/rows;
    float win=1.f/(1.f+expf(-(t[0]+y[3])));
    g[48*i+3]=to_half(norm*(win-(t[2]>0.f ? 1.f : t[2]==0.f ? .5f : 0.f)));
    float bin=fmaxf(0.f,fminf(39.f,(t[2]-t[1])/10.f+19.5f));
    float mx=-1.e30f,den=0.f;
    for (int k=0;k<40;++k) mx=fmaxf(mx,y[8+k]);
    for (int k=0;k<40;++k) den+=expf(y[8+k]-mx);
    for (int k=0;k<40;++k) {
        float p=expf(y[8+k]-mx)/den, mass=fmaxf(0.f,1.f-fabsf(bin-k));
        g[48*i+8+k]=to_half(norm*spread_scale*(p-mass));
    }
}

// Four choices on the same physical draw tape. Center terminal errors only
// within that field and retain soft distributions, including at tied games.
// Each root contributes 8 * mean(max(0, target_gap - model_gap)^2)
// across confirmed unordered pairs. The signed gap is antisymmetric.
K replicated_pair_gradient(int rows, int groups, const float* y, const float* labels,
                           const float* gaps, unsigned short* gradient) {
    const int row = I;
    if (row >= rows) return;
    const int end = (int)labels[12*row];
    int first = row;
    while (first && (int)labels[12*(first-1)] == end) --first;
    int pairs = 0;
    for (int i = first; i < end; ++i)
        for (int j = i+1; j < end; ++j)
            pairs += gaps[16*i + j-first] != 0.f;
    if (!pairs) return;
    float p = 1.f / (1.f + expf(-(labels[12*row+2] + y[48*row+1])));
    float dp = 0.f;
    for (int j = first; j < end; ++j) {
        float gap = gaps[16*row + j-first];
        if (gap == 0.f) continue;
        float other = 1.f / (1.f + expf(-(labels[12*j+2] + y[48*j+1])));
        float sign = gap > 0.f ? 1.f : -1.f;
        dp -= sign * fmaxf(0.f, fabsf(gap) - sign*(p-other));
    }
    int index = 48*row+1;
    float base;
    asm("cvt.f32.f16 %0,%1;":"=f"(base):"h"(gradient[index]));
    gradient[index] = to_half(base + (128.f * 16.f / (pairs*groups)) * dp*p*(1.f-p));
}

// The four candidates share the same searched terminal deals. The centered
// squared residual uses the exact root-perspective blend consumed by search.
// Bits 1, 2, 4 and 8 isolate WDL, spread CE, centered blend residual and
// replicated pair residual for the shared-trunk diagnostic. Training uses all four.
K confirmed_field_gradient(int rows, int terms, float gap_weight, float spread_scale, const float* out, const float* targets,
                           const float* gaps, const unsigned char* widths, unsigned short* grad) {
    int first = 4 * I;
    if (first >= rows) return;
    float direct[4], hist_mp[4], peak[4], denominator[4], residual[4], mean = 0.f;
    int width = widths[I];
    for (int j = 0; j < width; ++j) {
        const float* y = out + 48 * (first + j);
        const float* t = targets + 43 * (first + j);
        direct[j] = 1.f / (1.f + expf(-t[0] - y[3]));
        peak[j] = -1.e30f;
        for (int k = 0; k < 40; ++k) peak[j] = fmaxf(peak[j], y[k+8]);
        denominator[j] = 0.f;
        hist_mp[j] = 0.f;
        for (int k = 0; k < 40; ++k) {
            float e = expf(y[k+8] - peak[j]);
            float wins = fminf(1.f, fmaxf(0.f, t[42] / 10.f + k - 19.f));
            denominator[j] += e;
            hist_mp[j] += e * wins;
        }
        hist_mp[j] /= denominator[j];
        float blend = fabsf(t[42]) >= 190.f ? direct[j] : .5f*(direct[j] + hist_mp[j]);
        residual[j] = blend - t[1];
        mean += residual[j] / width;
    }
    // Each nonzero entry is a signed gap replicated on two independent halves.
    // Weight each group once even if all six comparisons are confirmed.
    float pair_grad[4] = {0.f, 0.f, 0.f, 0.f};
    int active = 0, edge = 0;
    for (int a = 0; a < 4; ++a) {
        for (int b = a + 1; b < 4; ++b, ++edge) {
            float gap = gaps[6*I + edge];
            if (b >= width || gap == 0.f) continue;
            float pa = residual[a] + targets[43*(first+a)+1];
            float pb = residual[b] + targets[43*(first+b)+1];
            float error = pa - pb - gap;
            pair_grad[a] += error;
            pair_grad[b] -= error;
            ++active;
        }
    }
    float norm = (128.f / rows) * (4.f / width);
    for (int j = 0; j < width; ++j) {
        const float* t = targets + 43*(first+j);
        const float* y = out + 48*(first+j);
        unsigned short* g = grad + 48*(first+j);
        float center = (terms & 4) ? 32.f * (residual[j] - mean) : 0.f;
        if (active && (terms & 8)) center += 8.f * pair_grad[j] / active;
        center *= gap_weight;
        float hist_weight = fabsf(t[42]) >= 190.f ? 0.f : .5f;
        float p = direct[j];
        float wdl = (terms & 1) ? p - t[1] : 0.f;
        g[3] = to_half(norm * (wdl + center*(1.f - hist_weight)*p*(1.f - p)));
        for (int k = 0; k < 40; ++k) {
            float pi = expf(y[k+8] - peak[j]) / denominator[j];
            float wins = fminf(1.f, fmaxf(0.f, t[42] / 10.f + k - 19.f));
            float spread = (terms & 2) ? spread_scale * (pi - t[k+2]) : 0.f;
            g[k+8] = to_half(norm*(spread + center*hist_weight*pi*(wins - hist_mp[j])));
        }
    }
}

K keep_gradient_heads(int count, int first, int last, unsigned short* gradient) {
    if (I < count && (I % 48 < first || I % 48 > last)) gradient[I] = 0;
}

// Three FP64 sums per warp. Remove the training loss scale from both operands.
K trunk_products(int n, int offset, const float* a, const float* b, double* sums) {
    int lane = threadIdx.x, start = 1024 * blockIdx.x;
    double aa = 0., ab = 0., bb = 0.;
    for (int j = start + lane; j < min(n, start + 1024); j += 32) {
        double x = a[j] / 128., y = b[j] / 128.;
        aa += x*x; ab += x*y; bb += y*y;
    }
    for (int shift = 16; shift; shift /= 2) {
        aa += __shfl_down_sync(0xffffffff, aa, shift);
        ab += __shfl_down_sync(0xffffffff, ab, shift);
        bb += __shfl_down_sync(0xffffffff, bb, shift);
    }
    if (lane == 0) {
        int i = 3 * (offset + blockIdx.x);
        sums[i] = aa; sums[i+1] = ab; sums[i+2] = bb;
    }
}
