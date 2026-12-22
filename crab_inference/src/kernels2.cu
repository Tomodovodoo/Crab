// CRABNET2 trunk, private state and position heads. Compiled together with
// kernels.cu, whose `score` kernel serves the policy rows with these offsets.
// The host prepends D, F, BINS, LAYER and the OFF_* layout defines.

// grid (boards, SQ), block D
extern "C" __global__ void trunk_embed(const float* w, const unsigned char* codes, float* h) {
    const int b = blockIdx.x, s = blockIdx.y, c = threadIdx.x;
    h[(b * SQ + s) * D + c] = w[OFF_EMBED + board_code(codes[b * SQ + s]) * D + c] + w[OFF_POSITION + s * D + c];
}

// Residual layer: out = in + relu(b + in.w_self + nbr(in).w_nbr). grid (boards, SQ), block D
extern "C" __global__ void trunk_res(const float* w, unsigned int layer, const float* in, float* out) {
    const int b = blockIdx.x, s = blockIdx.y, c = threadIdx.x;
    const float* h = in + (size_t)b * SQ * D;
    const float* lw = w + OFF_TRUNK + layer * LAYER;
    __shared__ float self_[D], nbr[D];
    const int r = s / 15, col = s % 15;
    float acc = 0.0f;
    if (r > 0) acc += h[(s - 15) * D + c];
    if (col > 0) acc += h[(s - 1) * D + c];
    if (col < 14) acc += h[(s + 1) * D + c];
    if (r < 14) acc += h[(s + 15) * D + c];
    self_[c] = h[s * D + c];
    nbr[c] = acc;
    __syncthreads();
    float o = lw[2 * D * D + c];
    for (int k = 0; k < D; k++)
        o += lw[k * D + c] * self_[k] + lw[D * D + k * D + c] * nbr[k];
    out[((size_t)b * SQ + s) * D + c] = self_[c] + fmaxf(o, 0.0f);
}

// Mean over squares. grid boards, block D
extern "C" __global__ void pool(const float* h, float* g) {
    const int b = blockIdx.x, c = threadIdx.x;
    float acc = 0.0f;
    for (int s = 0; s < SQ; s++) acc += h[((size_t)b * SQ + s) * D + c];
    g[b * D + c] = acc / (float)SQ;
}

// Private MLP and the policy query base for each world. grid (racksets, 64), block D
extern "C" __global__ void private_query(const float* w, const unsigned char* racks, const float* feats, float* P, float* Q) {
    const int rs = blockIdx.x, world = blockIdx.y, c = threadIdx.x;
    const int i = rs * 64 + world;
    const float* x = feats + (size_t)i * F;
    __shared__ float p1[D], p[D];
    float o = w[OFF_BP1 + c];
    for (int k = 0; k < F; k++) o += x[k] * w[OFF_WP1 + k * D + c];
    p1[c] = fmaxf(o, 0.0f);
    __syncthreads();
    o = w[OFF_BP2 + c];
    for (int k = 0; k < D; k++) o += p1[k] * w[OFF_WP2 + k * D + c];
    p[c] = fmaxf(o, 0.0f);
    P[(size_t)i * D + c] = p[c];
    __syncthreads();
    const unsigned char* rack = racks + (size_t)i * 27;
    float q = w[OFF_BQ + c];
    for (int t = 0; t < 27; t++) q += rack[t] * (w[OFF_WR + t * D + c] + w[OFF_WL + t * D + c]);
    for (int k = 0; k < D; k++) q += p[k] * w[OFF_WPQ + k * D + c];
    Q[(size_t)i * D + c] = q;
}

struct HeadWork {
    unsigned int board, rackset, out, worlds;
};

// WDL, spread bins and heatmap for each requested (afterboard, world).
// grid (head works, 64), block D. Output per world: wdl[3], spread[BINS], heat[SQ].
extern "C" __global__ void heads(const float* w, const HeadWork* hw, const float* H, const float* G, const float* P, float* out) {
    const HeadWork job = hw[blockIdx.x];
    const int world = blockIdx.y, c = threadIdx.x;
    if ((unsigned int)world >= job.worlds) return;
    const float* g = G + job.board * D;
    const float* p = P + ((size_t)job.rackset * 64 + world) * D;
    __shared__ float z[D], r[D];
    float o = w[OFF_BV + c];
    for (int k = 0; k < D; k++) o += g[k] * w[OFF_WVG + k * D + c] + p[k] * w[OFF_WVP + k * D + c];
    z[c] = fmaxf(o, 0.0f);
    __syncthreads();
    float* dst = out + ((size_t)job.out * 64 + world) * (3 + BINS + SQ);
    for (int j = c; j < 3 + BINS; j += D) {
        const bool wdl = j < 3;
        const int n = wdl ? 3 : BINS, col = wdl ? j : j - 3;
        const float* m = w + (wdl ? OFF_WWDL : OFF_WSP);
        float v = w[(wdl ? OFF_BWDL : OFF_BSP) + col];
        for (int k = 0; k < D; k++) v += z[k] * m[k * n + col];
        dst[j] = v;
    }
    float rc = 0.0f;
    for (int k = 0; k < D; k++) rc += z[k] * w[OFF_WHEAT + k * D + c];
    r[c] = rc;
    __syncthreads();
    const float* h = H + (size_t)job.board * SQ * D;
    for (int s = c; s < SQ; s += D) {
        float v = w[OFF_BHEAT + s];
        for (int k = 0; k < D; k++) v += h[s * D + k] * r[k];
        dst[3 + BINS + s] = v;
    }
}
