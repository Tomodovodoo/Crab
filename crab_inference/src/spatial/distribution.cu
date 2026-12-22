// Six independent hotspot pools. Each warp owns one board and one statistic.
K outcome_pool(int boards, const float* z, float* pooled, const float* upstream, float* dz) {
    int i = I / 32, lane = I % 32;
    if (i >= boards * 6) return;
    int h = i % 6, base = i / 6 * 225 * O;
    float mx = -1e30f, den = 0.f, sum = 0.f;
    for (int q = lane; q < 225; q += 32) mx = fmaxf(mx, z[base+q*O+h]);
    mx = max32(mx);
    for (int q = lane; q < 225; q += 32) {
        int j = base+q*O+h;
        float w = expf(z[j]-mx);
        den += w;
        sum += w*z[j+6];
    }
    den = sum32(den);
    float v = sum32(sum)/den;
    if (!lane) pooled[i] = v;
    if (dz) for (int q = lane; q < 225; q += 32) {
        int j = base+q*O+h;
        float g = upstream[i]*expf(z[j]-mx)/den;
        dz[j] = g*(z[j+6]-v);
        dz[j+6] = g;
    }
}
__device__ float outcome_sigmoid(float x) { return 1.f/(1.f+expf(-x)); }

// t = E[z], E[z^2], P(win)+0.5 P(tie), native MP, four-reply residual,
// opponent score, baseline margin / 64. z is settled spread minus baseline, /64.
// One thread owns a pair to differentiate the contrast on the common hidden deals.
K outcome_loss(int pairs, float scale, const float* pooled, const float* targets,
               float* output, float* grad) {
    int i = I;
    if (i >= pairs) return;
    float correction_err[2], horizon_err[2], pn[2], ps[2];
    for (int k=0;k<2;k++) {
        int b=2*i+k;
        const float* x=pooled+6*b;
        const float* t=targets+7*b;
        float* o=output+6*b;
        float sd=0.25f+fmaxf(x[1],0.f)+log1pf(expf(-fabsf(x[1])));
        float mean_err=x[0]-t[0];
        float second=fmaxf(0.f,t[1]-t[0]*t[0])+mean_err*mean_err;
        float native=outcome_sigmoid(1.6f*t[6]+x[2]);
        float searched=outcome_sigmoid(1.6f*t[6]+x[2]+x[3]);
        o[0]=64.f*(x[0]+t[6]); o[1]=64.f*sd;
        o[2]=native; o[3]=searched; o[4]=64.f*(t[6]+x[4]); o[5]=32.f*(1.f+x[5]);
        pn[k]=native; ps[k]=searched;
        correction_err[k]=(searched-native)-(t[2]-t[3]);
        horizon_err[k]=x[4]-t[4];
        if (grad) {
            float* g=grad+6*b;
            g[0]=mean_err/(sd*sd);
            g[1]=outcome_sigmoid(x[1])*(1.f-second/(sd*sd))/sd;
            // Cross entropy for the searched and native soft labels.
            g[2]=native-t[3]+searched-t[2];
            g[3]=searched-t[2];
            g[4]=horizon_err[k];
            g[5]=x[5]-t[5];
        }
    }
    if (grad) for (int k=0;k<2;k++) {
        float* g=grad+6*(2*i+k);
        float delta=8.f*(correction_err[k]-correction_err[1-k]);
        float ds=delta*ps[k]*(1.f-ps[k]);
        g[2]+=ds-delta*pn[k]*(1.f-pn[k]); g[3]+=ds;
        g[4]+=horizon_err[k]-horizon_err[1-k];
        for (int h=0;h<6;h++) g[h]*=scale/(2.f*pairs);
    }
}

// Supervise two value-pooling keys with the marginal first response of the
// searched opponent. For a placement, the target mass is shared equally among
// its newly placed tiles. Exchange and pass supply separate categorical mass.
K outcome_reply(int boards, float scale, const float* z, const float* targets,
                float* losses, float* dz) {
    int i=I/32, lane=I%32;
    if (i>=boards*2) return;
    int b=i/2, h=(i%2==0)?3:5, j=12+2*(i%2);
    z+=b*225*O;
    const float* t=targets+b*227;
    float mx=-1e30f, ex=0.f, pass=0.f;
    for(int q=lane;q<225;q+=32) {
        mx=fmaxf(mx,z[q*O+h]);
        ex+=z[q*O+j]; pass+=z[q*O+j+1];
    }
    mx=max32(mx); ex=sum32(ex)/225.f; pass=sum32(pass)/225.f;
    float den=0.f, expected=0.f;
    for(int q=lane;q<225;q+=32){
        den+=expf(z[q*O+h]-mx);
        expected+=t[q]*z[q*O+h];
    }
    den=sum32(den); expected=sum32(expected);
    float placed=fmaxf(0.f,1.f-t[225]-t[226]);
    float kmax=fmaxf(0.f,fmaxf(ex,pass));
    float kden=expf(-kmax)+expf(ex-kmax)+expf(pass-kmax);
    if (!lane) losses[i]=placed*(logf(den)+mx)-expected+logf(kden)+kmax-t[225]*ex-t[226]*pass;
    if(!dz)return;
    dz+=b*225*O;
    float factor=0.25f*scale/(boards*2);
    for(int q=lane;q<225;q+=32) {
        dz[q*O+h]+=factor*(placed*expf(z[q*O+h]-mx)/den-t[q]);
        dz[q*O+j]=factor*(expf(ex-kmax)/kden-t[225])/225.f;
        dz[q*O+j+1]=factor*(expf(pass-kmax)/kden-t[226])/225.f;
    }
}
