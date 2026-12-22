// Compiled at startup by NVRTC. The host prepends #defines for D, the weight
// layout (OFF_*) and ROWS_PER_BLOCK. Host structs in gpu.rs mirror these.
#define SQ 225

struct Row {
    unsigned long long mask;
    int score;
    unsigned char kind; // 0 place, 1 exchange, 2 pass
    unsigned char n;
    unsigned short slot[7]; // movegen place slots, or physical tiles for an exchange
    unsigned int pad;
};

struct Work {
    unsigned int board;    // unique board index in this batch
    unsigned int rackset;  // unique rack set index in this batch
    unsigned int id_base;  // global action index of the first row of this shard
    unsigned int row_start;
    unsigned int trace;    // world whose per-action logits are read back, or ~0
    unsigned int pad[3];
};

struct Block {
    unsigned int work, begin, end, pad;
};

__device__ __forceinline__ int board_code(unsigned char b) {
    if (b == 0) return 0;
    return (b & 128) ? 26 + (b & 127) : b;
}

__device__ __forceinline__ float h0(const float* w, const unsigned char* bd, int s, int c) {
    return w[OFF_EMBED + board_code(bd[s]) * D + c] + w[OFF_POSITION + s * D + c];
}

// grid (boards, SQ), block D. Layer one reads board codes directly.
extern "C" __global__ void trunk1(const float* w, const unsigned char* codes, float* out) {
    const int b = blockIdx.x, s = blockIdx.y, c = threadIdx.x;
    const unsigned char* bd = codes + b * SQ;
    __shared__ float self_[D], nbr[D];
    const int r = s / 15, col = s % 15;
    float acc = 0.0f;
    if (r > 0) acc += h0(w, bd, s - 15, c);
    if (col > 0) acc += h0(w, bd, s - 1, c);
    if (col < 14) acc += h0(w, bd, s + 1, c);
    if (r < 14) acc += h0(w, bd, s + 15, c);
    self_[c] = h0(w, bd, s, c);
    nbr[c] = acc;
    __syncthreads();
    float o = w[OFF_B1 + c];
    for (int k = 0; k < D; k++)
        o += w[OFF_W1_SELF + k * D + c] * self_[k] + w[OFF_W1_NBR + k * D + c] * nbr[k];
    out[(b * SQ + s) * D + c] = fmaxf(o, 0.0f);
}

extern "C" __global__ void trunk2(const float* w, const float* in, float* out) {
    const int b = blockIdx.x, s = blockIdx.y, c = threadIdx.x;
    const float* h = in + b * SQ * D;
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
    float o = w[OFF_B2 + c];
    for (int k = 0; k < D; k++)
        o += w[OFF_W2_SELF + k * D + c] * self_[k] + w[OFF_W2_NBR + k * D + c] * nbr[k];
    out[(b * SQ + s) * D + c] = fmaxf(o, 0.0f);
}

// Private rack query, linear in tile counts: q = bq + rack.(wr + wl) - consumed.wl.
// grid (racksets, 64), block D.
extern "C" __global__ void rack_query(const float* w, const unsigned char* racks, float* q) {
    const int rs = blockIdx.x, world = blockIdx.y, c = threadIdx.x;
    const unsigned char* rack = racks + (rs * 64 + world) * 27;
    float o = w[OFF_BQ + c];
    for (int t = 0; t < 27; t++)
        o += rack[t] * (w[OFF_WR + t * D + c] + w[OFF_WL + t * D + c]);
    q[(rs * 64 + world) * D + c] = o;
}

__device__ __forceinline__ unsigned long long pack_key(float v, unsigned int id) {
    unsigned int bits = __float_as_uint(v);
    bits = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    return ((unsigned long long)bits << 32) | (0xffffffffu - id);
}

// One warp per row; lane l owns channels l and l + 32 and tile type l.
// Each block covers rows of a single work and reduces its worlds in shared memory.
extern "C" __global__ void score(
    const float* w, const unsigned char* tables, const Row* rows, const Work* works, const Block* blocks,
    const unsigned char* racks, const float* H, const float* Q,
    unsigned long long* best_out, float* trace_logit, float* trace_leave, float* trace_match,
    unsigned int* error)
{
    const Block blk = blocks[blockIdx.x];
    const Work wk = works[blk.work];
    __shared__ unsigned long long best[64];
    if (threadIdx.x < 64) best[threadIdx.x] = 0;
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c0 = lane, c1 = lane + 32;
    const float* hb = H + (size_t)wk.board * SQ * D;
    const float* q = Q + (size_t)wk.rackset * 64 * D;
    const unsigned char* rk = racks + wk.rackset * 64 * 27;
    for (unsigned int r = blk.begin + warp; r < blk.end; r += blockDim.x >> 5) {
        const Row row = rows[r];
        float a0 = w[OFF_KIND + row.kind * D + c0], a1 = w[OFF_KIND + row.kind * D + c1];
        float qc0 = 0.0f, qc1 = 0.0f;
        int consumed = 0;
        for (int i = 0; i < row.n; i++) {
            const unsigned int s = row.slot[i];
            int physical;
            if (row.kind == 0) {
                const int square = (s >> 6) - 1, letter = s & 31, blank = (s >> 5) & 1;
                const int code = letter + (blank ? 26 : 0);
                a0 += hb[square * D + c0] + w[OFF_PLACED + code * D + c0];
                a1 += hb[square * D + c1] + w[OFF_PLACED + code * D + c1];
                physical = blank ? 26 : letter;
            } else {
                physical = s;
                a0 += w[OFF_EXCHANGED + physical * D + c0];
                a1 += w[OFF_EXCHANGED + physical * D + c1];
            }
            qc0 += w[OFF_WL + physical * D + c0];
            qc1 += w[OFF_WL + physical * D + c1];
            consumed += physical == lane;
        }
        const float base = w[OFF_ALPHA] * (float)row.score;
        const unsigned int id = wk.id_base + (r - wk.row_start);
        unsigned long long m = row.mask;
        while (m) {
            const int world = __ffsll((long long)m) - 1;
            m &= m - 1;
            const float t0 = tanhf(q[world * D + c0] - qc0), t1 = tanhf(q[world * D + c1] - qc1);
            float dot = a0 * t0 + a1 * t1;
            float lv = 0.0f;
            int leave = 0;
            if (lane < 27) {
                leave = (int)rk[world * 27 + lane] - consumed;
                if (leave < 0) atomicOr(error, 1u);
                lv = w[OFF_LEAVE_V + lane] * leave + w[OFF_DUP_G + lane] * max(leave - 1, 0);
            }
            // The traced world also reads back the match-point logit (net2.rs
            // Layout); world is uniform across the warp, so the shuffles are too.
            if ((unsigned int)world == wk.trace) {
#ifdef OFF_MATCH_G
                float md = (w[OFF_MATCH_G + c0] * a0 + w[OFF_MATCH_M + c0]) * t0 + (w[OFF_MATCH_G + c1] * a1 + w[OFF_MATCH_M + c1]) * t1;
                if (lane < 27) md += w[OFF_MATCH_LEAVE + lane] * leave;
                for (int o = 16; o > 0; o >>= 1) md += __shfl_xor_sync(0xffffffffu, md, o);
                if (lane == 0) trace_match[r] = w[OFF_MATCH_B0] + w[OFF_MATCH_BETA] * (float)row.score + md;
#else
                if (lane == 0) trace_match[r] = __int_as_float(0x7fc00000);
#endif
            }
            for (int o = 16; o > 0; o >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, o);
                lv += __shfl_xor_sync(0xffffffffu, lv, o);
            }
#ifdef KLV_BETA
            const unsigned char* table = tables + (wk.rackset * 64 + world) * 288;
            int key = consumed * table[lane];
            for (int o = 16; o > 0; o >>= 1) key += __shfl_xor_sync(0xffffffffu, key, o);
#endif
            if (lane == 0) {
                float v = base + dot + lv;
#ifdef KLV_BETA
                const short term = ((const short*)(table + 32))[key];
                v += w[KLV_BETA] * ((float)row.score + term / 128.0f);
#endif
                if (!(v == v)) atomicOr(error, 2u);
                atomicMax(&best[world], pack_key(v, id));
                if ((unsigned int)world == wk.trace) {
                    trace_logit[r] = v;
                    trace_leave[r] = lv;
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < 64 && best[threadIdx.x])
        atomicMax(&best_out[blk.work * 64 + threadIdx.x], best[threadIdx.x]);
}
