// Training forward and backward for the reply scorer in crab_inference/model.rs.
// Compiled at startup by NVRTC. The host prepends #defines for D and the weight
// layout (OFF_*). Gradients land in a buffer with the same layout as the weights.
//
// A batch holds B position slots. pos[4 * slot] = {dataset position, first row,
// end row, chosen row}; rows index the dataset-wide row arrays. A row is RW
// 16-bit words: score low, score high, kind, tile count, then up to seven
// movegen place slots or physical exchange tiles.
#define SQ 225
#define RW 12

// grid (B, SQ), block D
extern "C" __global__ void embed_fwd(const float* w, const unsigned char* codes,
                                     const unsigned int* pos, float* h0) {
    const int b = blockIdx.x, s = blockIdx.y, c = threadIdx.x;
    const int code = codes[(size_t)pos[b * 4] * SQ + s];
    h0[((size_t)b * SQ + s) * D + c] = w[OFF_EMBED + code * D + c] + w[OFF_POSITION + s * D + c];
}

// Sum over in-board neighbours: up, left, right, down. grid (B, SQ), block D
extern "C" __global__ void nbr_sum(const float* in, float* out) {
    const int b = blockIdx.x, s = blockIdx.y, c = threadIdx.x;
    const float* h = in + (size_t)b * SQ * D;
    const int r = s / 15, col = s % 15;
    float acc = 0.0f;
    if (r > 0) acc += h[(s - 15) * D + c];
    if (col > 0) acc += h[(s - 1) * D + c];
    if (col < 14) acc += h[(s + 1) * D + c];
    if (r < 14) acc += h[(s + 15) * D + c];
    out[((size_t)b * SQ + s) * D + c] = acc;
}

// out = relu(b + in.W_self + nbr.W_nbr). grid (B, SQ), block D
extern "C" __global__ void layer_fwd(const float* w, int off_self, int off_nbr, int off_b,
                                     const float* in, const float* nbr, float* out) {
    const size_t i = (size_t)blockIdx.x * SQ + blockIdx.y;
    const int c = threadIdx.x;
    __shared__ float self_[D], nb[D];
    self_[c] = in[i * D + c];
    nb[c] = nbr[i * D + c];
    __syncthreads();
    float o = w[off_b + c];
    for (int k = 0; k < D; k++)
        o += w[off_self + k * D + c] * self_[k] + w[off_nbr + k * D + c] * nb[k];
    out[i * D + c] = fmaxf(o, 0.0f);
}

// q = bq + rack.(wr + wl); rows subtract wl for the tiles they consume. grid B, block D
extern "C" __global__ void rack_query(const float* w, const unsigned char* racks,
                                      const unsigned int* pos, float* q) {
    const int b = blockIdx.x, c = threadIdx.x;
    const unsigned char* rack = racks + (size_t)pos[b * 4] * 27;
    float o = w[OFF_BQ + c];
    for (int t = 0; t < 27; t++)
        o += rack[t] * (w[OFF_WR + t * D + c] + w[OFF_WL + t * D + c]);
    q[b * D + c] = o;
}

struct RowState {
    float a0, a1, t0, t1;
    int consumed, score, kind, n;
};

// Lane l owns channels l and l + 32 and tile type l.
__device__ __forceinline__ RowState read_row(const float* w, const unsigned short* row,
                                             const float* hb, const float* q, int lane) {
    const int c0 = lane, c1 = lane + 32;
    RowState st;
    st.score = (int)((unsigned int)row[0] | ((unsigned int)row[1] << 16));
    st.kind = row[2];
    st.n = row[3];
    st.a0 = w[OFF_KIND + st.kind * D + c0];
    st.a1 = w[OFF_KIND + st.kind * D + c1];
    st.consumed = 0;
    float qc0 = 0.0f, qc1 = 0.0f;
    for (int i = 0; i < st.n; i++) {
        const int s = row[4 + i];
        int physical;
        if (st.kind == 0) {
            const int square = (s >> 6) - 1, letter = s & 31, blank = (s >> 5) & 1;
            const int code = letter + (blank ? 26 : 0);
            st.a0 += hb[square * D + c0] + w[OFF_PLACED + code * D + c0];
            st.a1 += hb[square * D + c1] + w[OFF_PLACED + code * D + c1];
            physical = blank ? 26 : letter;
        } else {
            physical = s;
            st.a0 += w[OFF_EXCHANGED + physical * D + c0];
            st.a1 += w[OFF_EXCHANGED + physical * D + c1];
        }
        qc0 += w[OFF_WL + physical * D + c0];
        qc1 += w[OFF_WL + physical * D + c1];
        st.consumed += physical == lane;
    }
    st.t0 = tanhf(q[c0] - qc0);
    st.t1 = tanhf(q[c1] - qc1);
    return st;
}

// blocks[4 * i] = {slot, first row, end row}. grid blocks, block 32
extern "C" __global__ void rows_fwd(const float* w, const unsigned short* rows,
                                    const unsigned int* blocks, const unsigned int* pos,
                                    const unsigned char* racks, const float* H, const float* Q,
                                    float* logits) {
    const unsigned int* blk = blocks + (size_t)blockIdx.x * 4;
    const unsigned int slot = blk[0];
    const int lane = threadIdx.x;
    const float* hb = H + (size_t)slot * SQ * D;
    const float* q = Q + (size_t)slot * D;
    const unsigned char* rk = racks + (size_t)pos[slot * 4] * 27;
    for (unsigned int r = blk[1]; r < blk[2]; r++) {
        const RowState st = read_row(w, rows + (size_t)r * RW, hb, q, lane);
        float v = st.a0 * st.t0 + st.a1 * st.t1;
        if (lane < 27) {
            const int leave = (int)rk[lane] - st.consumed;
            v += w[OFF_LEAVE_V + lane] * leave + w[OFF_DUP_G + lane] * max(leave - 1, 0);
        }
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) logits[r] = w[OFF_ALPHA] * (float)st.score + v;
    }
}

#define THREADS 256
#define REDUCE(op)                                         \
    __syncthreads();                                       \
    for (int o = THREADS / 2; o > 0; o >>= 1) {            \
        if (t < o) red[t] = op(red[t], red[t + o]);        \
        __syncthreads();                                   \
    }
__device__ __forceinline__ float add(float a, float b) { return a + b; }

// Listwise cross-entropy against the chosen row. g = scale * (softmax - onehot).
// A chosen row of UINT_MAX masks the decision.
// grid B, block THREADS
extern "C" __global__ void softmax_grad(const unsigned int* pos, const float* logits, float* g,
                                        float* loss, float scale) {
    const unsigned int* p = pos + (size_t)blockIdx.x * 4;
    const unsigned int begin = p[1], end = p[2], chosen = p[3];
    const int t = threadIdx.x;
    // chosen = UINT_MAX: no policy target; zero gradient and loss.
    if (chosen == 0xffffffffu) {
        for (unsigned int r = begin + t; r < end; r += THREADS) g[r] = 0.0f;
        if (t == 0) loss[blockIdx.x] = 0.0f;
        return;
    }
    __shared__ float red[THREADS];
    float m = -3.402823466e38f;
    for (unsigned int r = begin + t; r < end; r += THREADS) m = fmaxf(m, logits[r]);
    red[t] = m;
    REDUCE(fmaxf)
    const float top = red[0];
    __syncthreads();
    float sum = 0.0f;
    for (unsigned int r = begin + t; r < end; r += THREADS) sum += expf(logits[r] - top);
    red[t] = sum;
    REDUCE(add)
    const float z = red[0];
    for (unsigned int r = begin + t; r < end; r += THREADS)
        g[r] = scale * (expf(logits[r] - top) / z - (r == chosen ? 1.0f : 0.0f));
    if (t == 0) loss[blockIdx.x] = top + logf(z) - logits[chosen];
}

// One worker per position. Centering the residual centers both the four
// predictions and their targets. Its squared mean equals a scaled pair loss.
extern "C" __global__ void quartet_grad(const unsigned int* pos, const float* logits,
                                       const float* targets, float* g, float* loss, float scale) {
    const unsigned int start = pos[4 * blockIdx.x + 1];
    float residual[4], mean = 0.0f, mse = 0.0f;
    for (int i = 0; i < 4; ++i) {
        residual[i] = logits[start+i] - targets[start+i];
        mean += 0.25f * residual[i];
    }
    for (int i = 0; i < 4; ++i) {
        const float e = residual[i] - mean;
        mse += 0.25f * e * e;
        g[start+i] = scale * 0.5f * e;
    }
    loss[blockIdx.x] = mse;
}

// Scatters d loss / d logit into the head weights and the trunk output.
// grid blocks, block 32
extern "C" __global__ void rows_back(const float* w, const unsigned short* rows,
                                     const unsigned int* blocks, const unsigned int* pos,
                                     const unsigned char* racks, const float* H, const float* Q,
                                     const float* g, float* grad, float* dH) {
    const unsigned int* blk = blocks + (size_t)blockIdx.x * 4;
    const unsigned int slot = blk[0];
    const int lane = threadIdx.x, c0 = lane, c1 = lane + 32;
    const float* hb = H + (size_t)slot * SQ * D;
    float* dhb = dH + (size_t)slot * SQ * D;
    const float* q = Q + (size_t)slot * D;
    const unsigned char* rk = racks + (size_t)pos[slot * 4] * 27;
    float kind0[3] = {0.0f, 0.0f, 0.0f}, kind1[3] = {0.0f, 0.0f, 0.0f};
    float q0 = 0.0f, q1 = 0.0f, leave_acc = 0.0f, dup_acc = 0.0f, alpha_acc = 0.0f;
    for (unsigned int r = blk[1]; r < blk[2]; r++) {
        const unsigned short* row = rows + (size_t)r * RW;
        const RowState st = read_row(w, row, hb, q, lane);
        const float gr = g[r];
        const float da0 = gr * st.t0, da1 = gr * st.t1;
        const float dq0 = gr * st.a0 * (1.0f - st.t0 * st.t0);
        const float dq1 = gr * st.a1 * (1.0f - st.t1 * st.t1);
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
        }
        if (lane == 31) alpha_acc += gr * (float)st.score;
    }
    for (int k = 0; k < 3; k++) {
        atomicAdd(&grad[OFF_KIND + k * D + c0], kind0[k]);
        atomicAdd(&grad[OFF_KIND + k * D + c1], kind1[k]);
    }
    atomicAdd(&grad[OFF_BQ + c0], q0);
    atomicAdd(&grad[OFF_BQ + c1], q1);
    for (int t = 0; t < 27; t++) {
        if (rk[t] == 0) continue;
        atomicAdd(&grad[OFF_WR + t * D + c0], rk[t] * q0);
        atomicAdd(&grad[OFF_WR + t * D + c1], rk[t] * q1);
        atomicAdd(&grad[OFF_WL + t * D + c0], rk[t] * q0);
        atomicAdd(&grad[OFF_WL + t * D + c1], rk[t] * q1);
    }
    if (lane < 27) {
        atomicAdd(&grad[OFF_LEAVE_V + lane], leave_acc);
        atomicAdd(&grad[OFF_DUP_G + lane], dup_acc);
    }
    if (lane == 31) atomicAdd(&grad[OFF_ALPHA], alpha_acc);
}

// Weight gradients of one trunk layer. dOut is masked by out > 0 here.
// grid (D, ceil(total / chunk)), block D
extern "C" __global__ void layer_back_weights(int off_self, int off_nbr, int off_b,
                                              const float* in, const float* nbr, const float* out,
                                              const float* dOut, float* grad, int total, int chunk) {
    const int k = blockIdx.x, c = threadIdx.x;
    const int first = blockIdx.y * chunk, last = min(total, first + chunk);
    float self_acc = 0.0f, nbr_acc = 0.0f, bias_acc = 0.0f;
    for (int i = first; i < last; i++) {
        const size_t at = (size_t)i * D;
        const float dz = out[at + c] > 0.0f ? dOut[at + c] : 0.0f;
        self_acc += in[at + k] * dz;
        nbr_acc += nbr[at + k] * dz;
        bias_acc += dz;
    }
    atomicAdd(&grad[off_self + k * D + c], self_acc);
    atomicAdd(&grad[off_nbr + k * D + c], nbr_acc);
    if (k == 0) atomicAdd(&grad[off_b + c], bias_acc);
}

// Gradient of one trunk layer's input. The neighbour relation is symmetric.
// grid (B, SQ), block D
extern "C" __global__ void layer_back_input(const float* w, int off_self, int off_nbr,
                                            const float* out, const float* dOut, float* dIn) {
    const int b = blockIdx.x, s = blockIdx.y, c = threadIdx.x;
    const float* o = out + (size_t)b * SQ * D;
    const float* d = dOut + (size_t)b * SQ * D;
    __shared__ float zs[D], zn[D];
#define DZ(sq) (o[(sq) * D + c] > 0.0f ? d[(sq) * D + c] : 0.0f)
    const int r = s / 15, col = s % 15;
    float acc = 0.0f;
    if (r > 0) acc += DZ(s - 15);
    if (col > 0) acc += DZ(s - 1);
    if (col < 14) acc += DZ(s + 1);
    if (r < 14) acc += DZ(s + 15);
    zs[c] = DZ(s);
    zn[c] = acc;
    __syncthreads();
    float v = 0.0f;
    for (int j = 0; j < D; j++)
        v += w[off_self + c * D + j] * zs[j] + w[off_nbr + c * D + j] * zn[j];
    dIn[((size_t)b * SQ + s) * D + c] = v;
}

// grid SQ, block D
extern "C" __global__ void embed_back(const unsigned char* codes, const unsigned int* pos,
                                      const float* d0, float* grad, int batch) {
    const int s = blockIdx.x, c = threadIdx.x;
    float acc = 0.0f;
    for (int b = 0; b < batch; b++) {
        const float v = d0[((size_t)b * SQ + s) * D + c];
        const int code = codes[(size_t)pos[b * 4] * SQ + s];
        atomicAdd(&grad[OFF_EMBED + code * D + c], v);
        acc += v;
    }
    grad[OFF_POSITION + s * D + c] += acc;
}

// Adam with decoupled weight decay on [0, decay_end). grid ceil(n / 256), block 256
extern "C" __global__ void adam(float* w, const float* g, float* m, float* v, int n, float lr,
                                float bias1, float bias2, float decay, int decay_end) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gi = g[i];
    m[i] = 0.9f * m[i] + 0.1f * gi;
    v[i] = 0.999f * v[i] + 0.001f * gi * gi;
    float x = w[i];
    if (i < decay_end) x -= lr * decay * x;
    w[i] = x - lr * (m[i] / bias1) / (sqrtf(v[i] / bias2) + 1e-8f);
}
