// CRABNET2 training kernels (crab_inference/net2.rs). Appended to kernels.cu,
// whose embedding, neighbour-sum, row reader, softmax and trunk-weight kernels
// are shared; the host defines OFF_* from the CRABNET2 layout plus F, BINS and
// HW = 3 + BINS + SQ, the per-observer head width (wdl, spread, heat).
//
// A batch holds state slots (one board trunk each) and observer slots.
// otab[4 * o] = {dataset observer, state slot}. Policy row blocks are
// {state slot, first row, end row, observer slot}.

// out = in + u, u = relu(b + in.W_self + nbr.W_nbr). grid (S, SQ), block D
extern "C" __global__ void res_fwd(const float* w, int off_self, int off_nbr, int off_b,
                                   const float* in, const float* nbr, float* u, float* out) {
    const size_t i = (size_t)blockIdx.x * SQ + blockIdx.y;
    const int c = threadIdx.x;
    __shared__ float self_[D], nb[D];
    self_[c] = in[i * D + c];
    nb[c] = nbr[i * D + c];
    __syncthreads();
    float o = w[off_b + c];
    for (int k = 0; k < D; k++)
        o += w[off_self + k * D + c] * self_[k] + w[off_nbr + k * D + c] * nb[k];
    o = fmaxf(o, 0.0f);
    u[i * D + c] = o;
    out[i * D + c] = self_[c] + o;
}

// grid S, block D
extern "C" __global__ void mean_squares(const float* H, float* g) {
    const int c = threadIdx.x;
    const float* h = H + (size_t)blockIdx.x * SQ * D;
    float acc = 0.0f;
    for (int s = 0; s < SQ; s++) acc += h[s * D + c];
    g[blockIdx.x * D + c] = acc / SQ;
}

// Private state, rack query base, value hidden layer, wdl and spread logits and
// the heat projection r. grid O, block D
extern "C" __global__ void obs_fwd(const float* w, const float* feats, const unsigned char* racks,
                                   const unsigned int* otab, const float* g, float* p1, float* p,
                                   float* qb, float* z, float* r, float* head) {
    const int o = blockIdx.x, c = threadIdx.x;
    const unsigned int id = otab[o * 4], state = otab[o * 4 + 1];
    const float* x = feats + (size_t)id * F;
    const unsigned char* rack = racks + (size_t)id * 27;
    __shared__ float a[D], b[D];
    float v = w[OFF_BP1 + c];
    for (int f = 0; f < F; f++) v += x[f] * w[OFF_WP1 + f * D + c];
    v = fmaxf(v, 0.0f);
    a[c] = v;
    p1[o * D + c] = v;
    __syncthreads();
    v = w[OFF_BP2 + c];
    for (int k = 0; k < D; k++) v += a[k] * w[OFF_WP2 + k * D + c];
    v = fmaxf(v, 0.0f);
    b[c] = v;
    p[o * D + c] = v;
    __syncthreads();
    v = w[OFF_BQ + c];
    for (int t = 0; t < 27; t++) v += rack[t] * (w[OFF_WR + t * D + c] + w[OFF_WL + t * D + c]);
    for (int k = 0; k < D; k++) v += b[k] * w[OFF_WPQ + k * D + c];
    qb[o * D + c] = v;
    v = w[OFF_BV + c];
    for (int k = 0; k < D; k++)
        v += g[state * D + k] * w[OFF_WVG + k * D + c] + b[k] * w[OFF_WVP + k * D + c];
    v = fmaxf(v, 0.0f);
    a[c] = v;
    z[o * D + c] = v;
    __syncthreads();
    float* out = head + (size_t)o * HW;
    for (int j = c; j < 3; j += D) {
        v = w[OFF_BWDL + j];
        for (int k = 0; k < D; k++) v += a[k] * w[OFF_WWDL + k * 3 + j];
        out[j] = v;
    }
    for (int j = c; j < BINS; j += D) {
        v = w[OFF_BSP + j];
        for (int k = 0; k < D; k++) v += a[k] * w[OFF_WSP + k * BINS + j];
        out[3 + j] = v;
    }
    v = 0.0f;
    for (int k = 0; k < D; k++) v += a[k] * w[OFF_WHEAT + k * D + c];
    r[o * D + c] = v;
}

// heat[s] = bheat[s] + H[s].r. grid O, block SQ
extern "C" __global__ void heat_fwd(const float* w, const unsigned int* otab, const float* H,
                                    const float* r, float* head) {
    const int o = blockIdx.x, s = threadIdx.x;
    const float* h = H + ((size_t)otab[o * 4 + 1] * SQ + s) * D;
    float v = w[OFF_BHEAT + s];
    for (int c = 0; c < D; c++) v += h[c] * r[o * D + c];
    head[(size_t)o * HW + 3 + BINS + s] = v;
}

// grid blocks, block 32
extern "C" __global__ void rows_fwd2(const float* w, const unsigned short* rows,
                                     const unsigned int* blocks, const unsigned int* otab,
                                     const unsigned char* racks, const float* H, const float* Q,
                                     float* logits, float* match) {
    const unsigned int* blk = blocks + (size_t)blockIdx.x * 4;
    const int lane = threadIdx.x;
    const float* hb = H + (size_t)blk[0] * SQ * D;
    const float* q = Q + (size_t)blk[3] * D;
    const unsigned char* rk = racks + (size_t)otab[blk[3] * 4] * 27;
    for (unsigned int r = blk[1]; r < blk[2]; r++) {
        const RowState st = read_row(w, rows + (size_t)r * RW, hb, q, lane);
        float v = st.a0 * st.t0 + st.a1 * st.t1;
        float u = (w[OFF_MATCH_G + lane] * st.a0 + w[OFF_MATCH_M + lane]) * st.t0
                + (w[OFF_MATCH_G + lane + 32] * st.a1 + w[OFF_MATCH_M + lane + 32]) * st.t1;
        if (lane < 27) {
            const int leave = (int)rk[lane] - st.consumed;
            v += w[OFF_LEAVE_V + lane] * leave + w[OFF_DUP_G + lane] * max(leave - 1, 0);
            u += w[OFF_MATCH_LEAVE + lane] * leave;
        }
        for (int o = 16; o > 0; o >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, o);
            u += __shfl_xor_sync(0xffffffffu, u, o);
        }
        if (lane == 0) {
            // Static-equity base: klv_beta * (score + leave term in 1/128 points, word 11).
            const float klvq = (float)(short)rows[(size_t)r * RW + 11] * (1.0f / 128.0f);
            logits[r] = w[OFF_ALPHA] * (float)st.score + v + w[OFF_KLV_BETA] * ((float)st.score + klvq);
            match[r] = w[OFF_MATCH_B0] + w[OFF_MATCH_BETA] * (float)st.score + u;
        }
    }
}

// Head losses and their logit gradients. labels[4 * observer] = {wdl class,
// spread bin, heat labelled}. hloss[3 * o] = wdl CE, spread CE, mean heat BCE.
// grid O, block 1
extern "C" __global__ void heads_grad(const unsigned int* otab, const unsigned int* labels,
                                      const unsigned char* heat_t, const float* head, float* dhead,
                                      float* hloss, float s_wdl, float s_spread, float s_heat) {
    const int o = blockIdx.x;
    const unsigned int id = otab[o * 4];
    const unsigned int* lab = labels + (size_t)id * 4;
    const float* h = head + (size_t)o * HW;
    float* d = dhead + (size_t)o * HW;
    for (int part = 0; part < 2; part++) {
        const int first = part ? 3 : 0, n = part ? BINS : 3;
        const float scale = part ? s_spread : s_wdl;
        float top = h[first];
        for (int j = 1; j < n; j++) top = fmaxf(top, h[first + j]);
        float sum = 0.0f;
        for (int j = 0; j < n; j++) sum += expf(h[first + j] - top);
        for (int j = 0; j < n; j++)
            d[first + j] = scale * (expf(h[first + j] - top) / sum - ((unsigned int)j == lab[part] ? 1.0f : 0.0f));
        hloss[o * 3 + part] = top + logf(sum) - h[first + lab[part]];
    }
    float bce = 0.0f;
    for (int s = 0; s < SQ; s++) {
        const float x = h[3 + BINS + s];
        const float y = heat_t[(size_t)id * SQ + s];
        d[3 + BINS + s] = lab[2] ? s_heat * (1.0f / (1.0f + expf(-x)) - y) : 0.0f;
        bce += fmaxf(x, 0.0f) - x * y + log1pf(expf(-fabsf(x)));
    }
    hloss[o * 3 + 2] = lab[2] ? bce / SQ : 0.0f;
}

// Match cross-entropy of decisions with at most four rows and its gradient in
// the match logits. targets[4 * b + i] is the expected match points of row i.
// loss[b] is the mean over the decision's rows. With two rows and pair_scale,
// also the cross-entropy of sigmoid(x1 - x0) against (y1 - y0 + 1) / 2, the
// difference of the pair's match points mapped to [0, 1], whose gradient is
// scaled by pair_scale and which is added to loss[b] times pair_weight.
// grid B, block 1
extern "C" __global__ void match_grad(const unsigned int* pos, const float* match,
                                      const float* targets, float* gm, float* loss,
                                      float scale, float pair_scale, float pair_weight) {
    const int b = blockIdx.x;
    const unsigned int start = pos[4 * b + 1];
    const int n = (int)(pos[4 * b + 2] - start);
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        const float x = match[start + i], y = targets[4 * b + i];
        gm[start + i] = scale / n * (1.0f / (1.0f + expf(-x)) - y);
        sum += fmaxf(x, 0.0f) - x * y + log1pf(expf(-fabsf(x)));
    }
    sum /= n;
    if (n == 2 && pair_scale != 0.0f) {
        const float d = match[start + 1] - match[start];
        const float y = 0.5f * (targets[4 * b + 1] - targets[4 * b] + 1.0f);
        const float g = pair_scale * (1.0f / (1.0f + expf(-d)) - y);
        gm[start + 1] += g;
        gm[start] -= g;
        sum += pair_weight * (fmaxf(d, 0.0f) - d * y + log1pf(expf(-fabsf(d))));
    }
    loss[b] = sum;
}

// As rows_back, but the rack query gradient goes to dQ for obs_back, and gm
// carries the gradient in each row's match logit.
// grid blocks, block 32
extern "C" __global__ void rows_back2(const float* w, const unsigned short* rows,
                                      const unsigned int* blocks, const unsigned int* otab,
                                      const unsigned char* racks, const float* H, const float* Q,
                                      const float* g, const float* gm, float* grad, float* dH, float* dQ) {
    const unsigned int* blk = blocks + (size_t)blockIdx.x * 4;
    const int lane = threadIdx.x, c0 = lane, c1 = lane + 32;
    const float* hb = H + (size_t)blk[0] * SQ * D;
    float* dhb = dH + (size_t)blk[0] * SQ * D;
    const float* q = Q + (size_t)blk[3] * D;
    const unsigned char* rk = racks + (size_t)otab[blk[3] * 4] * 27;
    float kind0[3] = {0.0f, 0.0f, 0.0f}, kind1[3] = {0.0f, 0.0f, 0.0f};
    float q0 = 0.0f, q1 = 0.0f, leave_acc = 0.0f, dup_acc = 0.0f, alpha_acc = 0.0f;
    const float mg0 = w[OFF_MATCH_G + c0], mg1 = w[OFF_MATCH_G + c1];
    const float mm0 = w[OFF_MATCH_M + c0], mm1 = w[OFF_MATCH_M + c1];
    float g_acc0 = 0.0f, g_acc1 = 0.0f, m_acc0 = 0.0f, m_acc1 = 0.0f;
    float mleave_acc = 0.0f, beta_acc = 0.0f, b0_acc = 0.0f;
    for (unsigned int r = blk[1]; r < blk[2]; r++) {
        const unsigned short* row = rows + (size_t)r * RW;
        const RowState st = read_row(w, row, hb, q, lane);
        const float gr = g[r], mr = gm[r];
        const float da0 = (gr + mr * mg0) * st.t0, da1 = (gr + mr * mg1) * st.t1;
        const float dq0 = (gr * st.a0 + mr * (mg0 * st.a0 + mm0)) * (1.0f - st.t0 * st.t0);
        const float dq1 = (gr * st.a1 + mr * (mg1 * st.a1 + mm1)) * (1.0f - st.t1 * st.t1);
        g_acc0 += mr * st.a0 * st.t0;
        g_acc1 += mr * st.a1 * st.t1;
        m_acc0 += mr * st.t0;
        m_acc1 += mr * st.t1;
        kind0[st.kind] += da0;
        kind1[st.kind] += da1;
        q0 += dq0;
        q1 += dq1;
        for (int i = 0; i < st.n; i++) {
            const int s = row[4 + i];
            int physical;
            if (st.kind == 0) {
                const int square = (s >> 6) - 1, letter = s & 31, blank = (s >> 5) & 1;
                const int code = letter + (blank ? 26 : 0);
                atomicAdd(&dhb[square * D + c0], da0);
                atomicAdd(&dhb[square * D + c1], da1);
                atomicAdd(&grad[OFF_PLACED + code * D + c0], da0);
                atomicAdd(&grad[OFF_PLACED + code * D + c1], da1);
                physical = blank ? 26 : letter;
            } else {
                physical = s;
                atomicAdd(&grad[OFF_EXCHANGED + physical * D + c0], da0);
                atomicAdd(&grad[OFF_EXCHANGED + physical * D + c1], da1);
            }
            atomicAdd(&grad[OFF_WL + physical * D + c0], -dq0);
            atomicAdd(&grad[OFF_WL + physical * D + c1], -dq1);
        }
        if (lane < 27) {
            const int leave = (int)rk[lane] - st.consumed;
            leave_acc += gr * leave;
            dup_acc += gr * max(leave - 1, 0);
            mleave_acc += mr * leave;
        }
        if (lane == 31) {
            alpha_acc += gr * (float)st.score;
            beta_acc += mr * (float)st.score;
            b0_acc += mr;
        }
    }
    atomicAdd(&grad[OFF_MATCH_G + c0], g_acc0);
    atomicAdd(&grad[OFF_MATCH_G + c1], g_acc1);
    atomicAdd(&grad[OFF_MATCH_M + c0], m_acc0);
    atomicAdd(&grad[OFF_MATCH_M + c1], m_acc1);
    for (int k = 0; k < 3; k++) {
        atomicAdd(&grad[OFF_KIND + k * D + c0], kind0[k]);
        atomicAdd(&grad[OFF_KIND + k * D + c1], kind1[k]);
    }
    atomicAdd(&dQ[blk[3] * D + c0], q0);
    atomicAdd(&dQ[blk[3] * D + c1], q1);
    if (lane < 27) {
        atomicAdd(&grad[OFF_LEAVE_V + lane], leave_acc);
        atomicAdd(&grad[OFF_DUP_G + lane], dup_acc);
        atomicAdd(&grad[OFF_MATCH_LEAVE + lane], mleave_acc);
    }
    if (lane == 31) {
        atomicAdd(&grad[OFF_ALPHA], alpha_acc);
        atomicAdd(&grad[OFF_MATCH_BETA], beta_acc);
        atomicAdd(&grad[OFF_MATCH_B0], b0_acc);
    }
}

// Backward through the heads, the value layer, the rack query base and the
// private-state layers of one observer. Thread c owns input unit c of each
// weight matrix. grid O, block D (F == D)
extern "C" __global__ void obs_back(const float* w, const float* feats, const unsigned char* racks,
                                    const unsigned int* otab, const float* H, const float* g,
                                    const float* p1, const float* p, const float* z,
                                    const float* dhead, const float* dQ, float* grad, float* dG) {
    const int o = blockIdx.x, c = threadIdx.x;
    const unsigned int id = otab[o * 4], state = otab[o * 4 + 1];
    const float* h = H + (size_t)state * SQ * D;
    const unsigned char* rack = racks + (size_t)id * 27;
    const float* dwdl = dhead + (size_t)o * HW;
    const float* dsp = dwdl + 3;
    const float* dheat = dsp + BINS;
    const float zk = z[o * D + c], pk = p[o * D + c], p1k = p1[o * D + c], gk = g[state * D + c];
    __shared__ float sdr[D], sdq[D], sdz[D], sdp[D], sd1[D];
    float v = 0.0f;
    for (int s = 0; s < SQ; s++) v += h[s * D + c] * dheat[s];
    sdr[c] = v;
    sdq[c] = dQ[o * D + c];
    __syncthreads();
    float dz = 0.0f;
    for (int j = 0; j < 3; j++) {
        atomicAdd(&grad[OFF_WWDL + c * 3 + j], zk * dwdl[j]);
        dz += w[OFF_WWDL + c * 3 + j] * dwdl[j];
    }
    for (int j = 0; j < BINS; j++) {
        atomicAdd(&grad[OFF_WSP + c * BINS + j], zk * dsp[j]);
        dz += w[OFF_WSP + c * BINS + j] * dsp[j];
    }
    for (int j = 0; j < D; j++) {
        atomicAdd(&grad[OFF_WHEAT + c * D + j], zk * sdr[j]);
        dz += w[OFF_WHEAT + c * D + j] * sdr[j];
    }
    for (int j = c; j < 3; j += D) atomicAdd(&grad[OFF_BWDL + j], dwdl[j]);
    for (int j = c; j < BINS; j += D) atomicAdd(&grad[OFF_BSP + j], dsp[j]);
    for (int s = c; s < SQ; s += D) atomicAdd(&grad[OFF_BHEAT + s], dheat[s]);
    dz = zk > 0.0f ? dz : 0.0f;
    sdz[c] = dz;
    atomicAdd(&grad[OFF_BV + c], dz);
    __syncthreads();
    float dp = 0.0f, dg = 0.0f;
    for (int j = 0; j < D; j++) {
        const float zz = sdz[j], qq = sdq[j];
        atomicAdd(&grad[OFF_WVG + c * D + j], gk * zz);
        atomicAdd(&grad[OFF_WVP + c * D + j], pk * zz);
        atomicAdd(&grad[OFF_WPQ + c * D + j], pk * qq);
        dg += w[OFF_WVG + c * D + j] * zz;
        dp += w[OFF_WVP + c * D + j] * zz + w[OFF_WPQ + c * D + j] * qq;
    }
    atomicAdd(&dG[state * D + c], dg);
    atomicAdd(&grad[OFF_BQ + c], sdq[c]);
    for (int t = 0; t < 27; t++) {
        if (rack[t] == 0) continue;
        atomicAdd(&grad[OFF_WR + t * D + c], rack[t] * sdq[c]);
        atomicAdd(&grad[OFF_WL + t * D + c], rack[t] * sdq[c]);
    }
    dp = pk > 0.0f ? dp : 0.0f;
    sdp[c] = dp;
    atomicAdd(&grad[OFF_BP2 + c], dp);
    __syncthreads();
    float d1 = 0.0f;
    for (int j = 0; j < D; j++) {
        atomicAdd(&grad[OFF_WP2 + c * D + j], p1k * sdp[j]);
        d1 += w[OFF_WP2 + c * D + j] * sdp[j];
    }
    d1 = p1k > 0.0f ? d1 : 0.0f;
    sd1[c] = d1;
    atomicAdd(&grad[OFF_BP1 + c], d1);
    __syncthreads();
    const float x = feats[(size_t)id * F + c];
    if (x != 0.0f)
        for (int j = 0; j < D; j++) atomicAdd(&grad[OFF_WP1 + c * D + j], x * sd1[j]);
}

// dH[s] += dheat[s] * r. grid (O, SQ), block D
extern "C" __global__ void heat_back(const unsigned int* otab, const float* r, const float* dhead,
                                     float* dH) {
    const int o = blockIdx.x, s = blockIdx.y, c = threadIdx.x;
    const float d = dhead[(size_t)o * HW + 3 + BINS + s];
    if (d != 0.0f) atomicAdd(&dH[((size_t)otab[o * 4 + 1] * SQ + s) * D + c], d * r[o * D + c]);
}

// dH[s] += dG / SQ. grid (S, SQ), block D
extern "C" __global__ void mean_back(const float* dG, float* dH) {
    dH[((size_t)blockIdx.x * SQ + blockIdx.y) * D + threadIdx.x] += dG[blockIdx.x * D + threadIdx.x] / SQ;
}

// dIn = dOut + the layer's input gradient, with dOut masked by u > 0.
// grid (S, SQ), block D
extern "C" __global__ void res_back_input(const float* w, int off_self, int off_nbr,
                                          const float* u, const float* dOut, float* dIn) {
    const int b = blockIdx.x, s = blockIdx.y, c = threadIdx.x;
    const float* o = u + (size_t)b * SQ * D;
    const float* d = dOut + (size_t)b * SQ * D;
    __shared__ float zs[D], zn[D];
    const int r = s / 15, col = s % 15;
    float acc = 0.0f;
    if (r > 0) acc += DZ(s - 15);
    if (col > 0) acc += DZ(s - 1);
    if (col < 14) acc += DZ(s + 1);
    if (r < 14) acc += DZ(s + 15);
    zs[c] = DZ(s);
    zn[c] = acc;
    __syncthreads();
    float v = d[s * D + c];
    for (int j = 0; j < D; j++)
        v += w[off_self + c * D + j] * zs[j] + w[off_nbr + c * D + j] * zn[j];
    dIn[((size_t)b * SQ + s) * D + c] = v;
}

// Adam with decoupled decay everywhere except [keep_begin, keep_end).
// grid ceil(n / 256), block 256
extern "C" __global__ void adam2(float* w, const float* g, float* m, float* v, int n, float lr,
                                 float bias1, float bias2, float decay, int keep_begin, int keep_end, int fixed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || i == fixed) return;
    const float gi = g[i];
    m[i] = 0.9f * m[i] + 0.1f * gi;
    v[i] = 0.999f * v[i] + 0.001f * gi * gi;
    float x = w[i];
    if (i < keep_begin || i >= keep_end) x -= lr * decay * x;
    w[i] = x - lr * (m[i] / bias1) / (sqrtf(v[i] / bias2) + 1e-8f);
}
