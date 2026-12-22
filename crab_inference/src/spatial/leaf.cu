// Sampled-world cutoff. The learned logits are residuals to a discretized
// logistic on final spread. Tails absorb all points outside [-128,128].
__device__ float leaf_softplus(float x) {
    return fmaxf(x, 0.f) + log1pf(expf(-fabsf(x)));
}
__device__ float leaf_prior(int bin, float anchor, float width) {
    float hi = (bin - 128.5f - anchor) / width;
    float lo = hi - 1.f/width;
    if (bin == 0) return -leaf_softplus(-hi);
    if (bin == 258) return -leaf_softplus(lo);
    return hi + logf(-expm1f(-1.f/width)) - leaf_softplus(hi) - leaf_softplus(lo);
}
// A 32-channel query learns which squares matter in each channel group.
// The eight warps in a block cover disjoint squares on the same board.
K leaf_attention(int heads, int conditioned, const act* tokens, const float* keys, float* attention) {
    __shared__ float scores[225];
    int group = blockIdx.x, row = group / heads, ch = (group % heads)*32;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, c = heads*32;
    float key = keys[(conditioned ? row*c : 0)+ch+lane];
    for (int q=warp; q<225; q+=blockDim.x/32) {
        float score = sum32(key * ld(tokens, (row*225+q)*c+ch+lane));
        if (!lane) scores[q] = score;
    }
    __syncthreads();
    if (warp) return;
    float peak = -1.e30f, den = 0.f;
    for (int q=lane; q<225; q+=32) peak = fmaxf(peak, scores[q]);
    peak = max32(peak);
    for (int q=lane; q<225; q+=32) {
        scores[q] = expf(scores[q]-peak);
        den += scores[q];
    }
    den = sum32(den);
    for (int q=lane; q<225; q+=32) attention[group*225+q] = scores[q]/den;
}
K leaf_pool(int b, int c, int side, const act* tokens, const float* attention,
            const float* extra, float* pooled) {
    int i = I, k = c + side;
    if (i >= b*k) return;
    int row = i/k, ch = i%k;
    if (ch >= c) { pooled[i] = extra[row*side + ch-c]; return; }
    float sum = 0.f;
    const float* weights = attention + (row*(c/32)+ch/32)*225;
    for (int q=0; q<225; ++q) sum += weights[q] * ld(tokens, (row*225+q)*c+ch);
    pooled[i] = sum;
}
// Intersect the two integer partitions (absolute outcomes and relative
// corrections). Each finite singleton occurs exactly once. Their four
// tail/tail intersections include the gap when the supports are disjoint.
template<bool extended=false>
__device__ void leaf_delta_pmf(int row,int lane,const float* logits,const float* extra,
        const float* labels,float scale,float* mp,float* detail,float* deriv,
        const float* soft=nullptr,float contrast=0.f,bool sister=false,float searched_mp=-1.f) {
    const float* x=extra+128*row;
    const float anchor=64.f*(x[0]+x[126]), width=64.f*x[125];
    const int shift=(int)roundf(anchor);
    const int target=deriv ? (int)labels[row*228] : -1;
    float observed=target>129 ? 1.f : target==129 ? .5f : 0.f;
    if (extended) {
        float credit=0.f;
        for(int j=lane;j<259;j+=32) credit+=soft[j]*(j>129 ? 1.f : j==129 ? .5f : 0.f);
        observed=sum32(credit);
        if (searched_mp >= 0.f) observed=searched_mp;
    }
    __shared__ float logmass[518];
    __shared__ int relative[518], absolute[518];
    float peak=-3.402823466e38f, target_peak=-3.402823466e38f;
    float lp=-3.402823466e38f,hp=lp,ls=0.f,hs=0.f;
    for (int i=lane;i<518;i+=32) {
        int lo=0, hi=0, j, k;
        bool left=false,right=false,valid=true;
        if (i<257) {
            lo=hi=i-128; j=i+1;
            int r=j-shift;
            k=r<0 ? 0 : r>258 ? 258 : r;
        } else if (i<514) {
            k=i-256; lo=hi=shift+k-129;
            valid=lo < -128 || lo > 128;
            j=lo<0 ? 0 : 258;
        } else if (i==514) {
            j=k=0; left=true; hi=(shift<0 ? shift : 0)-129;
        } else if (i==515) {
            j=k=258; right=true; lo=(shift>0 ? shift : 0)+129;
        } else if (i==516) {
            j=0; k=258; lo=shift+129; hi=-129; valid=lo<=hi;
        } else {
            j=258; k=0; lo=129; hi=shift-129; valid=lo<=hi;
        }
        absolute[i]=valid ? j : -1;
        relative[i]=k;
        if (!valid) continue;
        float zhi=(hi+.5f-anchor)/width, zlo=(lo-.5f-anchor)/width;
        float prior=left ? -leaf_softplus(-zhi) : right ? -leaf_softplus(zlo) :
            zhi+logf(-expm1f(-(hi-lo+1)/width))-leaf_softplus(zhi)-leaf_softplus(zlo);
        float z=logits[row*260+k]+prior;
        logmass[i]=z;
        peak=fmaxf(z,peak);
        if (j==target) target_peak=fmaxf(z,target_peak);
        if (extended && j==0) lp=fmaxf(lp,z);
        if (extended && j==258) hp=fmaxf(hp,z);
    }
    peak=max32(peak);
    target_peak=max32(target_peak);
    if (extended) {lp=max32(lp); hp=max32(hp);}
    float den=0.f,target_den=0.f,win=0.f;
    for (int i=lane;i<518;i+=32) {
        int j=absolute[i];
        if (j<0) continue;
        float weight=expf(logmass[i]-peak);
        den+=weight;
        win+=weight*(j>129 ? 1.f : j==129 ? .5f : 0.f);
        if (j==target) target_den+=expf(logmass[i]-target_peak);
        if(extended && j==0) ls+=expf(logmass[i]-lp);
        if(extended && j==258) hs+=expf(logmass[i]-hp);
    }
    den=sum32(den);
    win=sum32(win)/den;
    target_den=sum32(target_den);
    if(extended) {ls=sum32(ls); hs=sum32(hs);}
    float low=0.f,high=0.f,dlow=0.f,dhigh=0.f;
    if (detail || deriv) for (int i=lane;i<518;i+=32) {
        int j=absolute[i], k=relative[i];
        if (j<0) continue;
        float p=expf(logmass[i]-peak)/den;
        if (detail) {
            if (j==0) low+=p;
            else if (j==258) high+=p;
            else detail[row*260+j]=p;
        }
        if (deriv) {
            // CE subtracts the posterior over pieces inside the target bin.
            float post=j==target ? expf(logmass[i]-target_peak)/target_den : 0.f;
            float value=j>129 ? 1.f : j==129 ? .5f : 0.f;
            float g=scale*(p-post+2.f*(win-observed)*p*(value-win));
            if (extended) {
                // Finite absolute bins have a single piece. The overflow
                // bins distribute their soft label over conditional pieces.
                float fraction=j==0 ? expf(logmass[i]-lp)/ls :
                    j==258 ? expf(logmass[i]-hp)/hs : 1.f;
                g=scale*(sister ? contrast*p*(value-win) :
                    p-soft[j]*fraction+2.f*(win-observed)*p*(value-win));
            }
            if (k==0) dlow+=g;
            else if (k==258) dhigh+=g;
            else deriv[row*260+k]=g;
        }
    }
    low=sum32(low); high=sum32(high); dlow=sum32(dlow); dhigh=sum32(dhigh);
    if (!lane) {
        // A NaN stays one, for the host's range check: fmaxf alone reads it as 0.
        mp[row]=isnan(win) ? win : fminf(1.f,fmaxf(0.f,win));
        float location=anchor+64.f*logits[row*260+259];
        if (detail) {
            detail[row*260]=low; detail[row*260+258]=high; detail[row*260+259]=location;
        }
        if (deriv) {
            deriv[row*260]=dlow; deriv[row*260+258]=dhigh;
            deriv[row*260+259]=scale*fminf(1.f,fmaxf(-1.f,(location-labels[row*228+1])/64.f));
            if(extended) deriv[row*260+259]=(sister || searched_mp >= 0.f) ? 0.f :
                scale*fminf(1.f,fmaxf(-1.f,(location-soft[259])/64.f));
        }
    }
}
// Group layout per row: first row index, count and searched MP. Masked
// groups have count zero. Every member reads the same frozen prediction array.
K leaf_return_back(const float* logits,const float* extra,const float* labels,
                   const float* targets,const float* groups,const float* selected_mp,
                   float scale,float contrast_scale,float* mp,float* deriv) {
    int r=blockIdx.x, first=(int)groups[3*r], n=(int)groups[3*r+1];
    float slope=0.f;
    if(n < 0) {
        // Searched labels supply independent MP and precision. No location target.
        leaf_delta_pmf<true>(r,threadIdx.x,logits,extra,labels,scale*groups[3*r],
            mp,nullptr,deriv,targets+r*260,0.f,false,groups[3*r+2]);
        return;
    }
    if(n) {
        for(int j=first;j<first+n;++j)
            slope+=(selected_mp[r]-selected_mp[j])-(groups[3*r+2]-groups[3*j+2]);
        slope*=contrast_scale*2.f/(n*(n-1));
    }
    leaf_delta_pmf<true>(r,threadIdx.x,logits,extra,labels,scale,mp,nullptr,deriv,
        targets+r*260,slope,n>0);
}
// Training-only +2/+4 margin changes in units of 64 points. NaN masks an
// unwitnessed horizon. The two projections include their own bias.
K leaf_change_delta(int c,const act* x,const float* w,const float* target,float scale,float* delta) {
    int r=blockIdx.x/2,h=blockIdx.x%2,l=threadIdx.x;
    float z=0.f;
    for(int j=l;j<c;j+=32) z+=ld(x,r*c+j)*w[2*j+h];
    z=sum32(z)+w[2*c+h];
    if(!l) delta[2*r+h]=isnan(target[2*r+h]) ? 0.f :
        scale*fminf(1.f,fmaxf(-1.f,z-target[2*r+h]/64.f));
}
K leaf_change_weights(int b,int c,const act* x,const float* delta,float* dw) {
    int j=blockIdx.x/2,h=blockIdx.x%2,l=threadIdx.x;
    float sum=0.f;
    for(int r=l;r<b;r+=32) sum+=(j==c ? 1.f : ld(x,r*c+j))*delta[2*r+h];
    sum=sum32(sum);
    if(!l) dw[2*j+h]=sum;
}
K leaf_change_hidden(int n,int c,const float* delta,const float* w,float* dx) {
    int i=I;
    if(i<n) dx[i]+=delta[2*(i/c)]*w[2*(i%c)]+delta[2*(i/c)+1]*w[2*(i%c)+1];
}
// One warp per board. Evaluation may request just match points without
// materializing the probabilities or transferring any auxiliary predictions.
K leaf_pmf(int b, int v2, const float* logits, const float* extra, const float* labels,
           float scale, float* mp, float* detail, float* deriv) {
    int row = blockIdx.x, lane = threadIdx.x;
    if (row >= b) return;
    if (v2) {
        leaf_delta_pmf(row,lane,logits,extra,labels,scale,mp,detail,deriv);
        return;
    }
    float anchor = extra[row*128] * 64.f;
    const float width = 40.f;
    float peak = -1.e30f;
    for (int j=lane; j<259; j+=32)
        peak = fmaxf(peak, logits[row*260+j] + leaf_prior(j,anchor,width));
    peak = max32(peak);
    float sum = 0.f;
    for (int j=lane; j<259; j+=32)
        sum += expf(logits[row*260+j] + leaf_prior(j,anchor,width) - peak);
    sum = sum32(sum);
    float win = 0.f;
    for (int j=lane; j<259; j+=32) {
        float p = expf(logits[row*260+j] + leaf_prior(j,anchor,width) - peak)/sum;
        if (detail) detail[row*260+j] = p;
        if (deriv) deriv[row*260+j] = p;
        win += p * (j>129 ? 1.f : (j==129 ? 0.5f : 0.f));
    }
    win = sum32(win);
    if (deriv) {
        int target = (int)labels[row*228];
        for (int j=lane; j<259; j+=32) {
            deriv[row*260+j] = scale*(deriv[row*260+j] - (j==target));
        }
    }
    if (!lane) {
        mp[row] = isnan(win) ? win : fminf(1.f, fmaxf(0.f,win));
        float location = anchor + 64.f*logits[row*260+259];
        if (detail) detail[row*260+259] = location;
        if (deriv) deriv[row*260+259] = scale*fminf(1.f,fmaxf(-1.f,(location-labels[row*228+1])/64.f));
    }
}
// Placement reads the square; reply score reads the board. Both paths run only in backward.
K leaf_aux_back(int replies, int batch, int c, int stride, const act* tokens, const float* pooled, const float* w,
                const float* labels, float scale, float placement_weight, float* da) {
    int job = blockIdx.x, event = (job/226)%replies, row = job/(226*replies), q = job%226, lane = threadIdx.x;
    bool score = q == 225;
    const float* y = labels + (event*batch+row)*228;
    float delta = 0.f;
    if (y[2] >= 0.f) {
        float z = 0.f;
        for (int ch=lane; ch<c; ch+=32) {
            float x = score ? pooled[row*stride+ch] : ld(tokens, (row*225+q)*c+ch);
            z += x*w[(ch*replies+event)*2+score];
        }
        z = sum32(z) + w[(c*replies+event)*2+score];
        delta = score ? fminf(1.f,fmaxf(-1.f,z-y[2]/64.f))
                      : placement_weight*(1.f/(1.f+expf(-z))-y[3+q])/225.f;
    }
    if (!lane) da[job] = scale*delta;
}
// A warp owns a square and reads its token once for both reply events.
K leaf_aux_tile(int replies, int batch, int c, int stride, const act* tokens,
                const float* pooled, const float* w, const float* labels,
                float scale, float placement_weight, float* da) {
    int job=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    if (job>=batch*226) return;
    int row=job/226, q=job%226, score=q==225;
    float z[2]={};
    for (int ch=lane; ch<c; ch+=32) {
        float x=score ? pooled[row*stride+ch] : ld(tokens,(row*225+q)*c+ch);
        for (int e=0; e<replies; ++e) z[e]+=x*w[(ch*replies+e)*2+score];
    }
    for (int e=0; e<replies; ++e) {
        float a=sum32(z[e])+w[(c*replies+e)*2+score];
        if (!lane) {
            const float* y=labels+(e*batch+row)*228;
            float delta=0.f;
            if (y[2]>=0.f) delta=score ? fminf(1.f,fmaxf(-1.f,a-y[2]/64.f))
                : placement_weight*(1.f/(1.f+expf(-a))-y[3+q])/225.f;
            da[(row*replies+e)*226+q]=scale*delta;
        }
    }
}
// One board, one reply and 32 adjacent projection channels. Reduce over
// squares locally. A final column sum combines per-board parameter gradients.
K leaf_readout_tile(int replies, int c, int stride, const act* tokens,
                     const float* pooled, const float* ds, const float* da,
                     float* dkeys, float* partial) {
    __shared__ float place[8][32], key[8][32];
    int e=blockIdx.x%replies, group=blockIdx.x/replies, groups=c/32+1;
    int row=group/groups, lane=threadIdx.x%32, warp=threadIdx.x/32;
    int ch=(group%groups)*32+lane, base=(row*replies+e)*226;
    float p=0.f, k=0.f;
    if (ch<=c) for (int q=warp; q<225; q+=8) {
        int sq=row*225+q;
        float x=ch<c ? ld(tokens,sq*c+ch) : 1.f;
        p+=x*da[base+q];
        if (e==0 && ch<c) k+=x*ds[sq*(c/32)+ch/32];
    }
    place[warp][lane]=p;
    key[warp][lane]=k;
    __syncthreads();
    if (warp || ch>c) return;
    p=k=0.f;
    for (int w=0; w<8; ++w) { p+=place[w][lane]; k+=key[w][lane]; }
    if (e==0 && ch<c) dkeys[row*c+ch]=k;
    int i=((row*(c+1)+ch)*replies+e)*2;
    partial[i]=p;
    partial[i+1]=(ch<c ? pooled[row*stride+ch] : 1.f)*da[base+225];
}
K leaf_score_back(int replies, int n, int c, int stride, const float* da, const float* w, float* dp) {
    int i = I;
    if (i<n) for (int e=0; e<replies; ++e)
        dp[(i/c)*stride+i%c] += da[((i/c)*replies+e)*226+225]*w[((i%c)*replies+e)*2+1];
}
K leaf_token_back(int replies, int c, int stride, int conditioned, const act* tokens, const float* dp, const float* pooled,
                  const float* attention, const float* keys, const float* aux,
                  const float* da, float* ds, float* grad) {
    int job = blockIdx.x, heads = c/32, sq = job/heads, row = sq/225, q = sq%225;
    int head = job%heads, ch = head*32 + threadIdx.x, i = sq*c+ch;
    float upstream = dp[row*stride+ch], a = attention[(row*heads+head)*225+q];
    float dscore = a*sum32(upstream*(ld(tokens,i)-pooled[row*stride+ch]));
    if (!threadIdx.x) ds[job] = dscore;
    float value = a*upstream + dscore*keys[(conditioned ? row*c : 0)+ch];
    for (int e=0; e<replies; ++e) value += da[(row*replies+e)*226+q]*aux[(ch*replies+e)*2];
    grad[i] = value;
}
K leaf_readout_back(int replies, int b, int c, int stride, int conditioned, const act* tokens, const float* pooled,
                    const float* ds, const float* da, float* dkeys, float* daux) {
    int ch = blockIdx.x/replies, e = blockIdx.x%replies, lane = threadIdx.x;
    float key = 0.f, placement = 0.f, score = 0.f;
    for (int sq=lane; sq<b*225; sq+=32) {
        float x = ch == c ? 1.f : ld(tokens, sq*c+ch);
        placement += x*da[((sq/225)*replies+e)*226+sq%225];
        if (!conditioned && ch<c && e==0) key += x*ds[sq*(c/32)+ch/32];
    }
    for (int row=lane; row<b; row+=32)
        score += (ch == c ? 1.f : pooled[row*stride+ch])*da[(row*replies+e)*226+225];
    key = sum32(key);
    placement = sum32(placement);
    score = sum32(score);
    if (!lane) {
        if (!conditioned && ch<c && e==0) dkeys[ch] = key;
        daux[(ch*replies+e)*2] = placement;
        daux[(ch*replies+e)*2+1] = score;
    }
}

// One warp per board/channel. Chain dquery through the context projection in Rust.
K leaf_query_back(int c, const act* tokens, const float* ds, float* dq) {
    int i = blockIdx.x, row = i/c, ch = i%c, lane = threadIdx.x;
    float sum = 0.f;
    for (int q=lane; q<225; q+=32) {
        int sq = row*225+q;
        sum += ld(tokens, sq*c+ch) * ds[sq*(c/32)+ch/32];
    }
    sum = sum32(sum);
    if (!lane) dq[i] = sum;
}

K leaf_join(int n,const float* ctx,const float* extra,float* joined) {
    int i=I;
    if (i<n) joined[i]=i%192<64 ? ctx[(i/192)*64+i%192] : extra[(i/192)*128+i%192-64];
}

// Each block submits one partial sum for the complete-model norm.
// A negative factor latches failure across already queued updates. On one
// stream, all parameter kernels see the same decision before the next batch.
K leaf_clip_factor(float unscale, const float* norm2, float* factor) {
    if (I != 0 || *factor < 0.f) return;
    *factor = isfinite(*norm2) ? unscale / fmaxf(1.f, sqrtf(*norm2)) : -1.f;
}
K leaf_squared_norm(int n,float inv_scale,const float* x,float* norm2) {
    __shared__ float warp_sum[8];
    float sum=0.f;
    for (int i=I;i<n;i+=gridDim.x*blockDim.x) {
        float v=x[i]*inv_scale;
        sum+=v*v;
    }
    sum=sum32(sum);
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    if (!lane) warp_sum[warp]=sum;
    __syncthreads();
    if (!warp) {
        sum=sum32(lane<8 ? warp_sum[lane] : 0.f);
        if (!lane) atomicAdd(norm2,sum);
    }
}
// Diagnostic only. Apply each upstream derivative separately through
// the same token-value and attention-score Jacobians, before adding heads.
K leaf_head_norms(int replies,int c,int stride,const act* tokens,const float* pooled,
                  const float* pmf_dp,const float* a,const float* keys,
                  const float* aux,const float* da,float inv_scale,float* norms) {
    int job=blockIdx.x,heads=c/32,sq=job/heads,r=sq/225,q=sq%225;
    int h=job%heads,ch=h*32+threadIdx.x,i=sq*c+ch;
    float weight=a[(r*heads+h)*225+q], key=keys[r*c+ch];
    float center=ld(tokens,i)-pooled[r*stride+ch];
    float pmf=pmf_dp[r*stride+ch], score=0.f, placement=0.f;
    for (int e=0; e<replies; ++e) {
        score += da[(r*replies+e)*226+225]*aux[(ch*replies+e)*2+1];
        placement += da[(r*replies+e)*226+q]*aux[(ch*replies+e)*2];
    }
    float u=inv_scale*weight*(pmf+key*sum32(pmf*center));
    float v=inv_scale*placement;
    float w=inv_scale*weight*(score+key*sum32(score*center));
    float x=sum32(u*u), y=sum32(v*v), z=sum32(w*w);
    if (!threadIdx.x) { atomicAdd(norms,x); atomicAdd(norms+1,y); atomicAdd(norms+2,z); }
}
K leaf_pmf_only(int n,const float* all,float* pmf) {
    int i=I;
    if (i<n) pmf[i]=i%260==259 ? 0.f : all[i];
}

// Diagnostic only. Expected win/tie credit conditional on a relative bin.
// The two overflow bins may straddle zero when the anchor is far from zero.
__device__ float leaf_bin_credit(int bin, int shift, float anchor, float width) {
    if (bin > 0 && bin < 258) {
        int spread = shift + bin - 129;
        return spread > 0 ? 1.f : spread == 0 ? .5f : 0.f;
    }
    float edge = shift + (bin == 0 ? -128.5f : 128.5f);
    float credit = 0.f;
    for (int i=0; i<2; ++i) {
        float t = i - .5f;
        if (bin == 0 && t < edge) {
            // 1 - F(t)/F(edge)
            credit -= .5f * expm1f(leaf_softplus((anchor-edge)/width)
                                  - leaf_softplus((anchor-t)/width));
        } else if (bin == 258) {
            // S(t)/S(edge) above the lower edge; otherwise certainty.
            credit += t <= edge ? .5f : .5f * expf(leaf_softplus((edge-anchor)/width)
                                                 - leaf_softplus((t-anchor)/width));
        }
    }
    return credit;
}

// Split a copy of the value derivative. No optimizer input is modified.
K leaf_split_loss(const float* logits, const float* extra, const float* labels,
                  const float* mp, const float* total, float scale, float* ce, float* brier) {
    int r = blockIdx.x, lane = threadIdx.x;
    float anchor = 64.f*(extra[r*128] + extra[r*128+126]);
    float width = 64.f*extra[r*128+125];
    int shift = (int)roundf(anchor);
    __shared__ float z[259];
    float peak = -3.402823466e38f;
    for (int k=lane; k<259; k+=32) {
        z[k] = logits[r*260+k] + leaf_prior(k,anchor-shift,width);
        peak = fmaxf(peak,z[k]);
    }
    peak = max32(peak);
    float den = 0.f;
    for (int k=lane; k<259; k+=32) den += expf(z[k]-peak);
    den = sum32(den);
    int target = (int)labels[r*228];
    float win = mp[r], y = target>129 ? 1.f : target==129 ? .5f : 0.f;
    for (int k=lane; k<259; k+=32) {
        float mass = expf(z[k]-peak)/den;
        int j = r*260+k;
        brier[j] = scale*2.f*(win-y)*mass*(leaf_bin_credit(k,shift,anchor,width)-win);
        ce[j] = total[j]-brier[j];
    }
    if (!lane) { ce[r*260+259]=0.f; brier[r*260+259]=0.f; }
}
