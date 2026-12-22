// Token activations are [board, square, channel]. Square q is row q/15, column q%15.
// The residual stream, product outputs and derivatives are FP32. A tensor a kernel
// writes for a dense product has type `act`: FP16 when HALF is set, FP32 otherwise.
// Attention head matrices follow HALF_ATT in the same way.
#define I (int)(blockIdx.x * blockDim.x + threadIdx.x)
#define K extern "C" __global__ void
#define SCALE 0.1767766953f
#define FEATURES 216
#define D 64
#define O 32

__device__ float sum32(float x) {
    for (int d = 16; d; d /= 2) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}
__device__ float max32(float x) {
    for (int d = 16; d; d /= 2) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, d));
    return x;
}
typedef unsigned short half;
__device__ half to_half(float x) {
    half h;
    asm("cvt.rn.f16.f32 %0,%1;" : "=h"(h) : "f"(x));
    return h;
}
__device__ float ld(const float* p, size_t i) { return p[i]; }
__device__ float ld(const half* p, size_t i) {
    float f;
    asm("cvt.f32.f16 %0,%1;" : "=f"(f) : "h"(p[i]));
    return f;
}
__device__ void st(float* p, size_t i, float v) { p[i] = v; }
__device__ void st(half* p, size_t i, float v) { p[i] = to_half(v); }
#if HALF
typedef half act;
#else
typedef float act;
#endif
#if HALF_ATT
typedef half att;
#else
typedef float att;
#endif
K fill_act(int n, float value, act* x) {
    int i = I;
    if (i < n) st(x, i, value);
}
K fill_att(int n, float value, att* x) {
    int i = I;
    if (i < n) st(x, i, value);
}
K rack_to_att(int n, const float* x, att* y) {
    int i = I;
    if (i < n) st(y, i, x[i]);
}
// Each warp normalizes 225 candidate squares for one board and one sampled rack.
K rack_softmax(int racks, float scale, const unsigned* cells, const unsigned* rack_masks, att* scores) {
    int row = blockIdx.x, lane = threadIdx.x, b = row / racks;
    unsigned rack = rack_masks[row];
    float values[8], mx = -1e30f;
    for (int j = 0; j < 8; ++j) {
        int sq = j * 32 + lane;
        float value = -1e30f;
        if (sq < 225) {
            const unsigned* cell = cells + (b * 225 + sq) * 3;
            value = scale * ld(scores, row * 225 + sq)
                + 0.125f * (__popc(cell[1] & rack) + __popc(cell[2] & rack));
        }
        values[j] = value;
        mx = fmaxf(mx, value);
    }
    mx = max32(mx);
    float sum = 0.f;
    for (int j = 0; j < 8; ++j) {
        values[j] = expf(values[j] - mx);
        sum += values[j];
    }
    sum = sum32(sum);
    for (int j = 0; j < 8; ++j) {
        int sq = j * 32 + lane;
        if (sq < 225) st(scores, row * 225 + sq, values[j] / sum);
    }
}
K rack_residual(int n, const float* query, const att* pooled, act* combined) {
    int i = I;
    if (i < n) st(combined, i, query[i] + ld(pooled, i));
}
K rack_att_grad(int n, float scale, const att* part, const float* residual, float* result) {
    int i = I;
    if (i < n) result[i] = scale * ld(part, i) + residual[i];
}
K rack_att_real(int n, float factor, const att* part, float* result) {
    int i = I;
    if (i < n) result[i] = factor * ld(part, i);
}
// Two adjacent boards per root, each with the same set of racks.
K rack_loss(int n, int racks, float scale, const float* target, const float* pred, float* dy) {
    int i = I;
    if (i >= n) return;
    int sib = ((i / racks) ^ 1) * racks + i % racks;
    float p = 1.f / (1.f + expf(-pred[2*i]));
    float other = 1.f / (1.f + expf(-pred[2*sib]));
    float e = p - target[2*i], gap = e - (other - target[2*sib]);
    dy[2*i] = scale / n * (e + gap*p*(1-p));
    dy[2*i+1] = 0.1f * scale / n * (pred[2*i+1] - target[2*i+1]);
}
// BCE with a native logistic offset and Huber loss for residual spread.
K settled_rack_loss(int n, float scale, const float* target, const float* query,
                    const float* pred, float* dy) {
    int i = I;
    if (i >= n) return;
    float odds = query[128*i + 111] + pred[2*i];
    float p = 1.f / (1.f + expf(-odds));
    dy[2*i] = scale / n * (p - target[2*i]);
    float error = pred[2*i+1] - target[2*i+1];
    dy[2*i+1] = 0.25f * scale / n * fminf(1.f, fmaxf(-1.f, error));
}
// Logistic spread density plus Bernoulli terminal match points. Spread targets
// and location corrections are both expressed in units of 50 points.
K density_loss(int n, float grad_scale, const float* target, const float* query,
               const float* slope, const float* pred, float* dy) {
    int i = I;
    if (i >= n) return;
    float log_scale = tanhf(pred[2*i]);
    float inv = expf(-log_scale);
    float gain = slope[i]*inv;
    float z = (target[2*i+1]-pred[2*i+1])*gain;
    float odds = (query[128*i+111]+slope[i]*pred[2*i+1])*inv;
    float error = 1.f/(1.f+expf(-odds))-target[2*i];
    float tail = tanhf(0.5f*z);
    dy[2*i] = grad_scale/n*(1.f-z*tail-odds*error)*(1.f-log_scale*log_scale);
    dy[2*i+1] = grad_scale/n*gain*(error-tail);
}
K to_act(int n, const float* x, act* y) {
    int i = I;
    if (i < n) st(y, i, x[i]);
}
// Used only for whole allocations with widths divisible by four.
template<class T> struct alignas(sizeof(T)*4) Quad { T v[4]; };
K to_act4(int count, const Quad<float>* x, Quad<act>* y) {
    int i = I;
    if (i >= count) return;
    Quad<float> a = x[i];
    Quad<act> b;
    for (int j=0; j<4; ++j) st(b.v,j,a.v[j]);
    y[i] = b;
}
K fill(int n, float value, float* x) {
    int i = I;
    if (i < n) x[i] = value;
}
K copy(int n, const float* x, float* y) {
    int i = I;
    if (i < n) y[i] = x[i];
}
K accumulate(int n, const float* x, float* y) {
    int i = I;
    if (i < n) y[i] += x[i];
}
K noop(int n) {}

// Both cross-check axes, the mover's rack and the unseen pool enter every square.
__device__ float square_feature(int c, int r, const unsigned* cells, const float* ctx) {
    int b = r / 225, q = r % 225;
    const unsigned* p = cells + 3 * r;
    const float* x = ctx ? ctx + 64 * b : nullptr;
    unsigned w = p[0], tile = w & 127;
    float v = 0;
    if (c < 27) v = tile == c;
    else if (c == 27) v = (w >> 7) & 1;
    else if (c == 28) v = tile ? 0 : ((w >> 9) & 3) * .5f;
    else if (c == 29) v = tile ? 0 : ((w >> 11) & 3) * .5f;
    else if (c < 82) v = (p[1 + (c - 30) / 26] >> (1 + (c - 30) % 26)) & 1;
    else if (c == 82) v = ((w >> 13) & 255) / 32.f;
    else if (c == 83) v = ((w >> 21) & 255) / 32.f;
    else if (c == 84) v = (q / 15 - 7) / 7.f;
    else if (c == 85) v = (q % 15 - 7) / 7.f;
    else if (c == 86) v = 1;
    else if (c < 90) v = (w >> (29 + c - 87)) & 1;
    else if (c < 92) v = ((p[1 + c - 90] >> 27) & 15) / 15.f;
    else if (c < 94) v = p[1 + c - 92] >> 31;
    else if (c < 96) v = __popc(p[1 + c - 94] & 0x07fffffe) / 26.f;
    else if (c < 200) {
        int plane = c - 96, axis = plane / 26 % 2, letter = plane % 26;
        v = ((p[1 + axis] >> (1 + letter)) & 1) * x[(plane >= 52 ? 27 : 0) + letter];
    } else if (c < 204) {
        int plane = c - 200;
        v = (p[1 + (plane & 1)] & 0x07fffffe) ? x[plane >= 2 ? 53 : 26] : 0;
    } else if (c < 212) {
        // Contiguous occupied and empty runs on each side along each axis.
        int span = c - 204, axis = span / 2 % 2, step = (span & 1) ? 1 : -1;
        int stride = axis ? 15 : 1, pos = axis ? q / 15 : q % 15, count = 0;
        for (int d = pos + step; d >= 0 && d < 15; d += step) {
            bool occupied = (cells[3 * (r + (d - pos) * stride)] & 127) != 0;
            if (occupied != (span < 4)) break;
            count++;
        }
        v = count / 14.f;
    } else {
        int plane = c - 212, axis = plane / 2;
        unsigned m = p[1 + axis] & 0x07fffffe;
        const float* rack = x + 27 * (plane % 2);
        float count = m ? rack[26] : 0;
        for (int t = 0; t < 26; t++)
            if (m & (2u << t)) count += rack[t];
        v = count;
    }
    return v;
}
K square_features(int n, const unsigned* cells, const float* ctx, act* out) {
    int i = I;
    if (i < n) st(out, i, square_feature(i % FEATURES, i / FEATURES, cells, ctx));
}
// The private critic appends 52 letter, two blank and two aggregate
// compatibility planes for the previous mover's retained rack. One warp writes a
// square's FEATURES + 56 planes: the 26 letters share one address computation.
K leaf_square_features(int squares, const unsigned* cells, const float* ctx, const float* extra, act* out) {
    int r = I / 32, l = I % 32;
    if (r >= squares) return;
    act* y = out + r * (FEATURES + 56);
    for (int j = l; j < 96; j += 32) st(y, j, square_feature(j, r, cells, ctx));
    const float* x = ctx + r / 225 * 64;
    const float* keep = extra + r / 225 * 128 + 1;
    if (l < 26) {
        unsigned bit = 2u << l;
        bool a = cells[3 * r + 1] & bit, b = cells[3 * r + 2] & bit;
        float p = x[l], q = x[l + 27], z = keep[l];
        st(y, 96 + l, a ? p : 0.f); st(y, 122 + l, b ? p : 0.f);
        st(y, 148 + l, a ? q : 0.f); st(y, 174 + l, b ? q : 0.f);
        st(y, FEATURES + l, a ? z : 0.f); st(y, FEATURES + 26 + l, b ? z : 0.f);
    }
    if (l < 6) {
        // Blank and aggregate compatibility for the mover's rack, the pool and the kept rack.
        unsigned mask = cells[3 * r + 1 + (l & 1)] & 0x07fffffe;
        const float* rack = l < 4 ? x + (l / 2) * 27 : keep;
        float count = mask ? rack[26] : 0.f;
        st(y, l < 4 ? 200 + l : FEATURES + 48 + l, count);
        for (int t = 0; t < 26; t++) if (mask & (2u << t)) count += rack[t];
        st(y, l < 4 ? 212 + (l % 2) * 2 + l / 2 : FEATURES + 50 + l, count);
    } else if (l < 14) {
        st(y, 198 + l, square_feature(198 + l, r, cells, ctx));
    }
}
// The 104 planes that depend on the board alone: 0..96 and the eight run lengths.
K public_features(int n, const unsigned* cells, act* out) {
    int i = I;
    if (i >= n) return;
    int c = i % 104;
    st(out, i, square_feature(c < 96 ? c : c + 108, i / 104, cells, nullptr));
}
K position_add(int n, int c, const float* position, float* x) {
    int i = I;
    if (i < n) x[i] += position[i % (225 * c)];
}
K position_sum(int n, int c, int boards, const float* dx, float* out) {
    int i = I;
    if (i >= n) return;
    float sum = 0;
    for (int b = 0; b < boards; b++) sum += dx[b * 225 * c + i];
    out[i] = sum;
}

// Oriented lane stem. Rows and columns share one fully connected projection.
__device__ int lane_square(int lane, int offset) {
    return lane < 15 ? lane * 15 + offset : offset * 15 + lane - 15;
}
K lane_features(int n, const unsigned* cells, act* x) {
    int i = I;
    if (i >= n) return;
    int ex = i / (30 * 960), lane = i / 960 % 30, j = i / 64 % 15, f = i % 64;
    const unsigned* p = cells + 3 * (ex * 225 + lane_square(lane, j));
    unsigned tile = p[0] & 127, axis = lane >= 15, mask = p[1 + axis];
    float v = 0;
    if (f < 27) v = tile == f;
    else if (f < 53) v = (mask >> (1 + f - 27)) & 1;
    else if (f == 53) v = (p[0] >> 7) & 1;
    else if (f == 54) v = ((p[0] >> (axis ? 21 : 13)) & 255) / 32.f;
    else if (f == 55) v = !tile ? ((p[0] >> 9) & 3) * 0.5f : 0;
    else if (f == 56) v = !tile ? ((p[0] >> 11) & 3) * 0.5f : 0;
    else if (f == 57) v = lane % 15 / 14.f;
    else if (f == 58) v = 1;
    else if (f == 59) v = (p[0] >> 29) & 1;
    else if (f == 60) v = (p[0] >> (30 + axis)) & 1;
    else if (f == 61) v = ((mask >> 27) & 15) / 15.f;
    else if (f == 62) v = mask >> 31;
    else v = __popc(mask & 0x07fffffe) / 26.f;
    st(x, i, v);
}
K lane_condition(int n, int width, const float* context, const float* h, act* out) {
    int i = I;
    if (i < n) st(out, i, fmaxf(0.f, h[i] + context[i / (30 * width) * width + i % width]));
}
K lane_mask(int n, const act* h, const float* dh, act* out) {
    int i = I;
    if (i < n) st(out, i, ld(h, i) > 0 ? dh[i] : 0.f);
}
K lane_sum(int n, int width, const act* dh, float* out) {
    int i = I;
    if (i >= n) return;
    float sum = 0;
    for (int lane = 0; lane < 30; lane++)
        sum += ld(dh, (i / width * 30 + lane) * width + i % width);
    out[i] = sum;
}
K lane_join(int n, const float* lines, const unsigned* cells, const float* ctx, act* s) {
    int i = I;
    if (i >= n) return;
    int c = i % (D + 4), q = i / (D + 4) % 225, b = i / (225 * (D + 4));
    if (c < D) {
        int row = (b * 450 + q) * D + c, col = (b * 450 + 225 + (q % 15) * 15 + q / 15) * D + c;
        st(s, i, fmaxf(0.f, lines[row] + lines[col]));
    } else {
        int axis = (c - D) / 2;
        unsigned m = cells[(b * 225 + q) * 3 + 1 + axis] & 0x07fffffe;
        const float* rack = ctx + b * 64 + 27 * ((c - D) % 2);
        float count = m ? rack[26] : 0;
        for (int t = 0; t < 26; t++)
            if (m & (2u << t)) count += rack[t];
        st(s, i, count);
    }
}
K lane_unjoin(int n, const act* s, const float* ds, act* dl) {
    int i = I;
    if (i >= n) return;
    int c = i % D, j = i / D % 15, lane = i / (D * 15) % 30, b = i / (D * 450);
    int k = (b * 225 + lane_square(lane, j)) * (D + 4) + c;
    st(dl, i, ld(s, k) > 0 ? ds[k] : 0.f);
}

// One warp per row and NORM_WARPS rows per block (`norm_rows`): one-warp blocks left two
// thirds of an SM's thread slots empty. The lane and reduction order are unchanged.
#define NORM_ROW int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x % 32; \
    if (r >= rows) return;
K rms_norm(int h, int rows, const float* x, const float* gain, act* y, float* inv) {
    NORM_ROW
    float ss = 0;
    for (int c = l; c < h; c += 32) {
        float v = x[r * h + c];
        ss += v * v;
    }
    float k = rsqrtf(sum32(ss) / h + 1e-5f);
    if (!l) inv[r] = k;
    for (int c = l; c < h; c += 32) st(y, r * h + c, x[r * h + c] * k * gain[c]);
}
// The square stem's context and position terms join the stream inside its first norm.
K stem_norm(int h, int rows, const float* context, const float* position, const float* gain,
            float* x, act* y, float* inv) {
    NORM_ROW
    const float* ctx = context + r / 225 * h;
    const float* pos = position + r % 225 * h;
    float ss = 0;
    for (int c = l; c < h; c += 32) {
        float v = x[r * h + c] + (ctx[c] + pos[c]);
        x[r * h + c] = v;
        ss += v * v;
    }
    float k = rsqrtf(sum32(ss) / h + 1e-5f);
    if (!l) inv[r] = k;
    for (int c = l; c < h; c += 32) st(y, r * h + c, x[r * h + c] * k * gain[c]);
}
// One writer per output. The gain derivative is reduced by sum_columns.
K rms_norm_back(int h, const float* x, const float* gain, const float* inv, const float* dy,
                float* dx, float* terms) {
    int r = blockIdx.x, l = threadIdx.x;
    float k = inv[r], dot = 0;
    for (int c = l; c < h; c += 32) dot += x[r * h + c] * dy[r * h + c] * gain[c];
    dot = sum32(dot) * k * k / h;
    for (int c = l; c < h; c += 32) {
        int i = r * h + c;
        dx[i] += k * (dy[i] * gain[c] - x[i] * dot);
        terms[i] = dy[i] * x[i] * k;
    }
}
// Eight warps cover 32 rows. Reduce gain derivatives before writing them
// out; the residual derivative already lives in dx and is added in place.
K rms_back_tile(int rows, int c, const float* x, const float* gain, const float* inv,
                const float* dy, float* dx, float* partial) {
    extern __shared__ float terms[];
    int warp=threadIdx.x/32, lane=threadIdx.x%32;
    for (int ch=lane; ch<c; ch+=32) terms[warp*c+ch]=0.f;
    for (int off=warp; off<32; off+=8) {
        int r=blockIdx.x*32+off;
        if (r>=rows) break;
        float dot=0.f, k=inv[r];
        for (int ch=lane; ch<c; ch+=32) dot+=x[r*c+ch]*dy[r*c+ch]*gain[ch];
        dot=sum32(dot)*k*k/c;
        for (int ch=lane; ch<c; ch+=32) {
            int i=r*c+ch;
            dx[i]+=k*(dy[i]*gain[ch]-x[i]*dot);
            terms[warp*c+ch]+=dy[i]*x[i]*k;
        }
    }
    __syncthreads();
    for (int ch=threadIdx.x; ch<c; ch+=blockDim.x) {
        float sum=0.f;
        for (int w=0; w<8; ++w) sum+=terms[w*c+ch];
        partial[blockIdx.x*c+ch]=sum;
    }
}
K sum_columns(int rows, int cols, const float* terms, float* out) {
    int col = blockIdx.x, l = threadIdx.x;
    float v = 0;
    for (int r = l; r < rows; r += 32) v += terms[r * cols + col];
    v = sum32(v);
    if (!l) out[col] = v;
}
K residual(int n, int c, int board, float s, const float* x, const float* f, float* y) {
    int i = I;
    if (i < n) y[i] = x[i] + s * (board ? f[i / (225 * c) * c + i % c] : f[i]);
}
K residual_norm(int width, int rows, int board, float scale, const float* x, const float* f,
                const float* gain, float* next, act* normed, float* inv) {
    extern __shared__ float shared_rows[];
    int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (r >= rows) return;
    float* row = shared_rows + threadIdx.x / 32 * width;
    int base = r*width, fbase = (board ? r/225 : r)*width;
    float ss = 0.f;
    for (int c=lane; c<width; c+=32) {
        float v = x[base+c] + scale*f[fbase+c];
        next[base+c] = v;
        row[c] = v;
        ss += v*v;
    }
    float k = rsqrtf(sum32(ss)/width + 1e-5f);
    if (!lane) inv[r] = k;
    // Each lane reads its own row entries.
    for (int c=lane; c<width; c+=32) st(normed,base+c,row[c]*k*gain[c]);
}
// Inference: a projection with FP16 sums arrives as FP16 and joins the FP32 stream here.
K residual_norm_half(int width, int rows, float scale, const float* x, const half* f,
                     const float* gain, float* next, act* normed, float* inv) {
    extern __shared__ float shared_rows[];
    int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32, base = r*width;
    if (r >= rows) return;
    float* row = shared_rows + threadIdx.x / 32 * width;
    float ss = 0.f;
    for (int c=lane; c<width; c+=32) {
        float v = x[base+c] + scale*ld(f,base+c);
        next[base+c] = v;
        row[c] = v;
        ss += v*v;
    }
    float k = rsqrtf(sum32(ss)/width + 1e-5f);
    if (!lane) inv[r] = k;
    for (int c=lane; c<width; c+=32) st(normed,base+c,row[c]*k*gain[c]);
}
K gate4(int count, int width, const Quad<float>* x, Quad<act>* out) {
    int i = I;
    if (i >= count) return;
    int a = (i/width)*2*width+i%width;
    Quad<float> v=x[a], u=x[a+width];
    Quad<act> result;
    for (int j=0; j<4; ++j) st(result.v,j,v.v[j]/(1+expf(-v.v[j]))*u.v[j]);
    out[i]=result;
}
// Inference: the expansion arrives as FP16.
K gate4_half(int count, int width, const Quad<half>* x, Quad<act>* out) {
    int i = I;
    if (i >= count) return;
    int a = (i/width)*2*width+i%width;
    Quad<half> v=x[a], u=x[a+width];
    Quad<act> result;
    for (int j=0; j<4; ++j) {
        float z=ld(v.v,j);
        st(result.v,j,z/(1+expf(-z))*ld(u.v,j));
    }
    out[i]=result;
}
K gate_back4(int count, int width, const Quad<float>* x, const Quad<float>* dy, Quad<act>* dx) {
    int i = I;
    if (i >= count) return;
    int a = (i/width)*2*width+i%width;
    Quad<float> v=x[a], u=x[a+width], g=dy[i];
    Quad<act> left,right;
    for (int j=0; j<4; ++j) {
        float z=v.v[j], p=1/(1+expf(-z));
        st(left.v,j,g.v[j]*u.v[j]*p*(1+z*(1-p)));
        st(right.v,j,g.v[j]*z*p);
    }
    dx[a]=left;
    dx[a+width]=right;
}

K gate(int n, int m, const float* x, act* y) {
    int i = I;
    if (i >= n) return;
    int a = (i / m) * 2 * m + i % m;
    float v = x[a];
    st(y, i, v / (1 + expf(-v)) * x[a + m]);
}
K gate_back(int n, int m, const float* x, const float* dy, act* dx) {
    int i = I;
    if (i >= n) return;
    int a = (i / m) * 2 * m + i % m;
    float v = x[a], p = 1 / (1 + expf(-v));
    st(dx, a, dy[i] * x[a + m] * p * (1 + v * (1 - p)));
    st(dx, a + m, dy[i] * v * p);
}

// Axial attention. One warp owns a (square, head) query and its 32 channels.
// sel 0 and 1 give even and odd heads opposite axes. sel 2 reads rows, sel 3 columns.
__device__ int head_axis(int sel, int head) { return sel >= 2 ? sel - 2 : (head + sel) & 1; }
K axial(int c, int sel, const float* qkv, const float* bias, float* prob, act* out) {
    int z = blockIdx.x, heads = c / 32, r = z / heads, head = z % heads, l = threadIdx.x;
    int axis = head_axis(sel, head), pos = axis ? (r / 15) % 15 : r % 15, stride = axis ? 15 : 1;
    int ch = head * 32 + l, i = r * 3 * c + ch;
    float q = qkv[i], mx = -1e30f, den = 0, acc = 0, logit[15];
    for (int j = 0; j < 15; j++) {
        float a = sum32(q * qkv[i + (j - pos) * stride * 3 * c + c]) * SCALE +
                  bias[head * 29 + j - pos + 14];
        logit[j] = a;
        mx = fmaxf(mx, a);
    }
    for (int j = 0; j < 15; j++) {
        logit[j] = expf(logit[j] - mx);
        den += logit[j];
    }
    for (int j = 0; j < 15; j++) {
        float p = logit[j] / den;
        if (!l) prob[z * 15 + j] = p;
        acc += p * qkv[i + (j - pos) * stride * 3 * c + 2 * c];
    }
    st(out, r * c + ch, acc);
}
K axial_query(int c, int sel, const float* qkv, const float* prob, const act* y,
              const float* dy, act* dqkv, float* ds) {
    int z = blockIdx.x, heads = c / 32, r = z / heads, head = z % heads, l = threadIdx.x;
    int axis = head_axis(sel, head), pos = axis ? (r / 15) % 15 : r % 15, stride = axis ? 15 : 1;
    int ch = head * 32 + l, i = r * 3 * c + ch;
    float g = dy[r * c + ch], v = ld(y, r * c + ch), dq = 0;
    for (int j = 0; j < 15; j++) {
        int k = i + (j - pos) * stride * 3 * c;
        float term = prob[z * 15 + j] * sum32(g * (qkv[k + 2 * c] - v));
        dq += term * qkv[k + c];
        if (!l) ds[z * 15 + j] = term;
    }
    st(dqkv, i, dq * SCALE);
}
K axial_key(int c, int sel, const float* qkv, const float* prob, const float* dy,
            const float* ds, act* dqkv) {
    int z = blockIdx.x, heads = c / 32, r = z / heads, head = z % heads, l = threadIdx.x;
    int axis = head_axis(sel, head), pos = axis ? (r / 15) % 15 : r % 15, stride = axis ? 15 : 1;
    int ch = head * 32 + l, i = r * 3 * c + ch;
    float dk = 0, dv = 0;
    for (int j = 0; j < 15; j++) {
        int query = r + (j - pos) * stride, t = (query * heads + head) * 15 + pos;
        dk += ds[t] * SCALE * qkv[query * 3 * c + ch];
        dv += prob[t] * dy[query * c + ch];
    }
    st(dqkv, i + c, dk);
    st(dqkv, i + 2 * c, dv);
}
// One block owns a board lane and head.
// The channel dimension stays contiguous for row and column heads alike.
__device__ int axial_lane_square(int sel, int heads, int head, int pos) {
    int line = blockIdx.x / heads;
    int start = (line / 15) * 225, lane = line % 15;
    return start + (head_axis(sel, head) ? pos * 15 + lane : lane * 15 + pos);
}
K axial_lane(int c, int sel, const float* qkv, const float* bias, float* prob, act* out) {
    // Transpose keys as they enter shared memory. The padded stride lets
    // adjacent channels write to different banks.
    __shared__ float queries[15][32], keys[32][17], values[15][32];
    int heads = c / 32, head = blockIdx.x % heads;
    int pos = threadIdx.x / 32, channel = threadIdx.x % 32;
    int r = axial_lane_square(sel, heads, head, pos), ch = head * 32 + channel;
    int i = r * 3 * c + ch;
    queries[pos][channel] = qkv[i];
    keys[channel][pos] = qkv[i + c];
    values[pos][channel] = qkv[i + 2*c];
    __syncthreads();

    // Two lanes per key split the dot product. Match sum32's reduction
    // order (16, 8, 4, 2, 1) and round each product before its first add.
    int key = channel % 16;
    int at = key < 15 ? key : 14;
    float terms[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int d = j + (channel / 16) * 8;
        float lo = __fmul_rn(queries[pos][d], keys[d][at]);
        float hi = __fmul_rn(queries[pos][d+16], keys[d+16][at]);
        float pair = lo + hi;
        terms[j] = pair + __shfl_xor_sync(0xffffffff, pair, 16);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) terms[j] += terms[j+4];
    float dot = (terms[0]+terms[2]) + (terms[1]+terms[3]);
    float logit = key < 15 ? dot * SCALE + bias[head*29 + key-pos+14] : -1e30f;
    float peak = max32(logit);
    float weight = expf(logit - peak), den = 0.f;
    // Preserve the key order of the scalar softmax and weighted sum.
    #pragma unroll
    for (int j = 0; j < 15; ++j) den += __shfl_sync(0xffffffff, weight, j);
    float p = weight / den, acc = 0.f;
    if (channel < 15) prob[(r*heads + head)*15 + channel] = p;
    #pragma unroll
    for (int j = 0; j < 15; ++j) {
        acc += __shfl_sync(0xffffffff, p, j) * values[j][channel];
    }
    st(out, r*c + ch, acc);
}
// Group channels in the order of the first two sum32 reductions (16, then 8).
// Every product of two finite FP16 values is exact in FP32.
__device__ __forceinline__ Quad<float> axial_four(const half* x, int i) {
    return {{ld(x, i), ld(x, i+16), ld(x, i+8), ld(x, i+24)}};
}
__device__ __forceinline__ float axial_dot4(Quad<float> q, Quad<float> k) {
    return (q.v[0]*k.v[0] + q.v[1]*k.v[1]) + (q.v[2]*k.v[2] + q.v[3]*k.v[3]);
}
// Inference only. Each eight-thread group scores one query against 15 keys.
// Each thread computes two logits and accumulates four output channels.
K axial_lane_half(int c, int sel, const half* qkv, const float* bias, act* out) {
    __shared__ Quad<float> queries[15][9], keys[8][17], values[15][8];
    int heads = c / 32, head = blockIdx.x % heads;
    int group = threadIdx.x / 8, lane = threadIdx.x % 8;
    // Keep every lane active for the shuffles. The extra group reads a valid
    // query and writes nothing. The extra key never enters the softmax.
    int pos = min(group, 14), high = min(lane + 8, 14);
    int r = axial_lane_square(sel, heads, head, pos), ch = head * 32 + lane;
    if (group < 15) {
        int i = r * 3 * c + ch;
        queries[pos][lane] = axial_four(qkv, i);
        keys[lane][pos] = axial_four(qkv, i+c);
        values[pos][lane] = axial_four(qkv, i+2*c);
    }
    __syncthreads();

    float a[8], b[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        Quad<float> q = queries[pos][d];
        a[d] = axial_dot4(q, keys[d][lane]);
        b[d] = axial_dot4(q, keys[d][high]);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        a[j] += a[j+4];
        b[j] += b[j+4];
    }
    float dot0 = (a[0]+a[2]) + (a[1]+a[3]);
    float dot1 = (b[0]+b[2]) + (b[1]+b[3]);
    float x0 = dot0 * SCALE + bias[head*29 + lane-pos+14];
    float x1 = lane < 7 ? dot1 * SCALE + bias[head*29 + high-pos+14] : -1e30f;
    float peak = fmaxf(x0, x1);
    #pragma unroll
    for (int d = 4; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d, 8));

    // Preserve axial_lane's left-to-right order for both sums.
    float w0 = expf(x0 - peak), w1 = expf(x1 - peak), den = 0.f;
    #pragma unroll
    for (int j = 0; j < 15; ++j) den += __shfl_sync(0xffffffff, j < 8 ? w0 : w1, j % 8, 8);
    float p0 = w0 / den, p1 = w1 / den;
    Quad<float> acc = {};
    #pragma unroll
    for (int j = 0; j < 15; ++j) {
        float p = __shfl_sync(0xffffffff, j < 8 ? p0 : p1, j % 8, 8);
        Quad<float> v = values[j][lane];
        #pragma unroll
        for (int t = 0; t < 4; ++t) acc.v[t] += p * v.v[t];
    }
    if (group < 15) {
        int i = r * c + ch;
        st(out, i, acc.v[0]);
        st(out, i+16, acc.v[1]);
        st(out, i+8, acc.v[2]);
        st(out, i+24, acc.v[3]);
    }
}
K axial_lane_back(int c, int sel, const float* qkv, const float* prob, const act* y,
                  const float* dy, act* dqkv, float* ds) {
    __shared__ float queries[15][32], keys[15][32], values[15][32], upstream[15][32];
    __shared__ float weights[15][15], derivatives[15][15];
    int heads = c / 32, head = blockIdx.x % heads;
    int pos = threadIdx.x / 32, channel = threadIdx.x % 32;
    int r = axial_lane_square(sel, heads, head, pos), ch = head * 32 + channel;
    int i = r*3*c + ch, row = (r*heads + head)*15;
    float g = dy[r*c + ch], v = ld(y, r*c + ch);
    queries[pos][channel] = qkv[i];
    keys[pos][channel] = qkv[i+c];
    values[pos][channel] = qkv[i+2*c];
    upstream[pos][channel] = g;
    if (channel < 15) weights[pos][channel] = prob[row + channel];
    __syncthreads();
    float dq = 0.f;
    for (int j = 0; j < 15; ++j) {
        float term = weights[pos][j] * sum32(g * (values[j][channel] - v));
        dq += term * keys[j][channel];
        if (!channel) derivatives[pos][j] = term;
    }
    st(dqkv, i, dq * SCALE);
    __syncthreads();
    if (channel < 15) ds[row + channel] = derivatives[pos][channel];
    float dk = 0.f, dv = 0.f;
    for (int j = 0; j < 15; ++j) {
        dk += derivatives[j][pos] * SCALE * queries[j][channel];
        dv += weights[j][pos] * upstream[j][channel];
    }
    st(dqkv, i+c, dk);
    st(dqkv, i+2*c, dv);
}
K axial_bias(int rows, int c, int sel, const float* ds, float* bias) {
    int index = blockIdx.x, head = index / 29, offset = index % 29 - 14, heads = c / 32;
    int axis = head_axis(sel, head);
    float sum = 0;
    for (int r = threadIdx.x; r < rows; r += 32) {
        int dest = (axis ? (r / 15) % 15 : r % 15) + offset;
        if (dest >= 0 && dest < 15) sum += ds[(r * heads + head) * 15 + dest];
    }
    sum = sum32(sum);
    if (!threadIdx.x) bias[index] = sum;
}

// Full-board attention. Head matrices are [board, head, square, 32] for batched GEMM.
K split_heads(int n, int c, int parts, float scale, const float* x, att* a, att* b, att* v) {
    int i = I;
    if (i >= n) return;
    int heads = c / 32, d = i % 32, t = i / 32 % 225, h = i / (32 * 225) % heads;
    const float* src = x + ((size_t)(i / (32 * 225 * heads)) * 225 + t) * parts * c + h * 32 + d;
    st(a, i, src[0] * scale);
    if (parts == 3) {
        st(b, i, src[c]);
        st(v, i, src[2 * c]);
    }
}
K merge_heads(int n, int c, int parts, float scale, const att* a, const att* b, const att* v,
              act* out) {
    int i = I;
    if (i >= n) return;
    int heads = c / 32, ch = i % c, part = i / c % parts, r = i / (c * parts);
    size_t src = (((size_t)(r / 225) * heads + ch / 32) * 225 + r % 225) * 32 + ch % 32;
    st(out, i, part == 0 ? ld(a, src) * scale : (part == 1 ? ld(b, src) : ld(v, src)));
}
// One warp normalizes one query row of 225 keys after adding the 29x29 relative bias.
K full_softmax(int heads, const float* bias, att* s) {
    int z = blockIdx.x, l = threadIdx.x, i = z % 225, h = z / 225 % heads;
    att* row = s + (size_t)z * 225;
    const float* b = bias + h * 841 + (14 - i / 15) * 29 + 14 - i % 15;
    float a[8], mx = -1e30f, den = 0;
    int count = 0;
    for (int j = l; j < 225; j += 32, count++) {
        a[count] = ld(row, j) + b[(j / 15) * 29 + j % 15];
        mx = fmaxf(mx, a[count]);
    }
    mx = max32(mx);
    for (int t = 0; t < count; t++) {
        a[t] = expf(a[t] - mx);
        den += a[t];
    }
    den = 1.f / sum32(den);
    for (int t = 0, j = l; t < count; t++, j += 32) st(row, j, a[t] * den);
}
K full_softmax_back(const att* prob, att* d) {
    int z = blockIdx.x, l = threadIdx.x;
    const att* p = prob + (size_t)z * 225;
    att* row = d + (size_t)z * 225;
    float dot = 0;
    for (int j = l; j < 225; j += 32) dot += ld(p, j) * ld(row, j);
    dot = sum32(dot);
    for (int j = l; j < 225; j += 32) st(row, j, ld(p, j) * (ld(row, j) - dot));
}
K full_bias(int boards, int heads, const att* ds, float* bias) {
    int index = blockIdx.x, h = index / 841, dr = index / 29 % 29 - 14, dc = index % 29 - 14;
    float sum = 0;
    for (int t = threadIdx.x; t < boards * 225; t += 32) {
        int i = t % 225, row = i / 15 + dr, col = i % 15 + dc;
        if (row >= 0 && row < 15 && col >= 0 && col < 15)
            sum += ld(ds, (((size_t)(t / 225) * heads + h) * 225 + i) * 225 + row * 15 + col);
    }
    sum = sum32(sum);
    if (!threadIdx.x) bias[index] = sum;
}

// Dense k x k convolution as a neighbor gather followed by one GEMM.
// One thread copies four adjacent channels. width is measured in quads.
K gather3x4(int count, int width, const Quad<act>* x, Quad<act>* out) {
    int i=I;
    if (i>=count) return;
    int tap_row=i/width, r=tap_row/9, t=tap_row%9, q=r%225;
    int y=q/15+t/3-1, col=q%15+t%3-1;
    Quad<act> value={};
    if ((unsigned)y<15 && (unsigned)col<15)
        value=x[((size_t)(r-q+y*15+col))*width+i%width];
    out[i]=value;
}
// The convolution weight [tap*c + cin, cout] as the NHWC filter [cout, kh, kw, cin] that
// cuDNN reads, with tap = 3*kh + kw: the transpose of the weight matrix, FP16 to FP16.
K conv_filter(int n, int rows, int cols, const half* w, half* filter) {
    int i=I;
    if (i<n) filter[i]=w[(size_t)(i%rows)*cols+i/rows];
}
K ungather3x4(int count, int width, const Quad<float>* dg, Quad<float>* dx) {
    int i=I;
    if (i>=count) return;
    int r=i/width, q=r%225;
    Quad<float> sum={};
    for (int t=0; t<9; ++t) {
        int y=q/15-t/3+1, col=q%15-t%3+1;
        if ((unsigned)y>=15 || (unsigned)col>=15) continue;
        Quad<float> value=dg[(((size_t)(r-q+y*15+col))*9+t)*width+i%width];
        for (int j=0; j<4; ++j) sum.v[j]+=value.v[j];
    }
    dx[i]=sum;
}
K gather(int n, int c, int k, int silu, const act* x, act* g) {
    int i = I;
    if (i >= n) return;
    int ch = i % c, t = i / c % (k * k), r = i / (c * k * k), q = r % 225;
    int row = q / 15 + t / k - k / 2, col = q % 15 + t % k - k / 2;
    float v = 0;
    if (row >= 0 && row < 15 && col >= 0 && col < 15) {
        v = ld(x, (r - q + row * 15 + col) * c + ch);
        if (silu) v = v / (1 + expf(-v));
    }
    st(g, i, v);
}
K ungather(int n, int c, int k, int silu, const act* x, const float* dg, float* dx) {
    int i = I;
    if (i >= n) return;
    int ch = i % c, r = i / c, q = r % 225;
    float sum = 0;
    for (int t = 0; t < k * k; t++) {
        int row = q / 15 - (t / k - k / 2), col = q % 15 - (t % k - k / 2);
        if (row >= 0 && row < 15 && col >= 0 && col < 15)
            sum += dg[((size_t)(r - q + row * 15 + col) * k * k + t) * c + ch];
    }
    if (silu) {
        float v = ld(x, i), p = 1 / (1 + expf(-v));
        sum *= p * (1 + v * (1 - p));
    }
    dx[i] = sum;
}

// Depthwise taps. k > 0 is a k x k window. k == 0 covers the whole row and column.
__device__ int tap_square(int q, int k, int t, int sign) {
    int row = q / 15, col = q % 15;
    if (k) {
        row += sign * (t / k - k / 2);
        col += sign * (t % k - k / 2);
    } else if (t < 29) col += sign * (t - 14);
    else row += sign * (t - 43);
    return row >= 0 && row < 15 && col >= 0 && col < 15 ? row * 15 + col : -1;
}
template <class T>
__device__ float taps_at(int i, int c, int k, int sign, const T* x, const float* w) {
    int ch = i % c, r = i / c, q = r % 225, taps = k ? k * k : 58;
    float sum = 0;
    for (int t = 0; t < taps; t++) {
        int src = tap_square(q, k, t, sign);
        if (src >= 0) sum += w[t * c + ch] * ld(x, (r - q + src) * c + ch);
    }
    return sum;
}
K depthwise(int n, int c, int k, const act* x, const float* w, float* y) {
    int i = I;
    if (i < n) y[i] = taps_at(i, c, k, 1, x, w);
}
K depthwise_back(int n, int c, int k, float s, const float* dy, const float* w, float* dx) {
    int i = I;
    if (i < n) dx[i] = s * taps_at(i, c, k, -1, dy, w);
}
K depthwise_grad(int rows, int c, int k, float s, const act* x, const float* dy, float* dw) {
    int index = blockIdx.x, ch = index % c, t = index / c;
    float sum = 0;
    for (int r = threadIdx.x; r < rows; r += 32) {
        int q = r % 225, src = tap_square(q, k, t, 1);
        if (src >= 0) sum += dy[r * c + ch] * ld(x, (r - q + src) * c + ch);
    }
    sum = sum32(sum) * s;
    if (!threadIdx.x) dw[index] = sum;
}

// Board mean and maximum of each channel, projected and broadcast to every square.
K board_pool(int n, int c, const act* x, act* pooled, int* arg) {
    int i = I;
    if (i >= n) return;
    int b = i / c, ch = i % c, at = 0;
    float sum = 0, mx = -1e30f;
    for (int q = 0; q < 225; q++) {
        float v = ld(x, (b * 225 + q) * c + ch);
        sum += v;
        if (v > mx) {
            mx = v;
            at = q;
        }
    }
    st(pooled, b * 2 * c + ch, sum / 225);
    st(pooled, b * 2 * c + c + ch, mx);
    arg[i] = at;
}
K board_sum(int n, int c, float s, const float* dx, float* out) {
    int i = I;
    if (i >= n) return;
    float sum = 0;
    for (int q = 0; q < 225; q++) sum += dx[(i / c * 225 + q) * c + i % c];
    out[i] = s * sum;
}
K board_pool_back(int n, int c, const float* dp, const int* arg, float* dn) {
    int i = I;
    if (i >= n) return;
    int ch = i % c, r = i / c, b = r / 225;
    dn[i] = dp[b * 2 * c + ch] / 225 + (arg[b * c + ch] == r % 225 ? dp[b * 2 * c + c + ch] : 0);
}

// Before-board head. A move adds its square/letter logits and one value pooled
// over its placed squares. The blank channel separates a blank from a natural tile.
__device__ float action_danger(const float* z, const unsigned short* slots, float* dz,
                               float grad) {
    float maximum = -1e30f, linear = 0.f;
    int count = 0;
    for (; count < 7 && slots[count]; ++count) {
        int slot = slots[count], q = (slot >> 6) - 1;
        const float* cell = z + q * O;
        linear += cell[slot & 31] + ((slot & 32) ? cell[26] : 0.f);
        maximum = fmaxf(maximum, cell[27]);
    }
    if (!count) return 0.f;
    float weights[7], denom = 0.f, value = 0.f;
    for (int j = 0; j < count; ++j) {
        const float* cell = z + ((slots[j] >> 6) - 1) * O;
        weights[j] = expf(cell[27] - maximum);
        denom += weights[j];
        value += weights[j] * cell[28];
    }
    value /= denom;
    if (dz) {
        for (int j = 0; j < count; ++j) {
            int slot = slots[j], offset = ((slot >> 6) - 1) * O;
            float* d = dz + offset;
            float dw = grad * weights[j] / denom;
            d[slot & 31] += grad;
            if (slot & 32) d[26] += grad;
            d[27] += dw * (z[offset + 28] - value);
            d[28] += dw;
        }
    }
    return linear + value;
}
K danger_moves(int count, const float* z, const unsigned short* slots, float* out) {
    int i = I;
    if (i < count) out[i] = 8.f * action_danger(z, slots + 7 * i, nullptr, 0.f);
}
// One thread owns both siblings of a root and their overlapping square gradients.
K danger_pairs(int count, float scale, const float* z, const unsigned short* slots,
               const float* target, float* pred, float* dz) {
    int i = I;
    if (i >= count) return;
    z += i * 225 * O;
    slots += i * 14;
    float gap = action_danger(z, slots, nullptr, 0.f) - action_danger(z, slots + 7, nullptr, 0.f);
    pred[i] = 8.f * gap;
    if (!dz) return;
    dz += i * 225 * O;
    float d = scale * (gap - target[i] / 8.f) / count;
    action_danger(z, slots, dz, d);
    action_danger(z, slots + 7, dz, -d);
}
// Afterboard head. Eight hotspot heads pool a value over the whole board.
// Boards 2i and 2i+1 are the two candidate afterboards of root i.
__device__ float board_value(const float* z, float* dz, float grad) {
    float total = 0;
    for (int h = 0; h < 8; h++) {
        float mx = -1e30f, den = 0, value = 0;
        for (int q = 0; q < 225; q++) mx = fmaxf(mx, z[q * O + h]);
        for (int q = 0; q < 225; q++) {
            float w = expf(z[q * O + h] - mx);
            den += w;
            value += w * z[q * O + 8 + h];
        }
        value /= den;
        total += value;
        if (dz)
            for (int q = 0; q < 225; q++) {
                float w = expf(z[q * O + h] - mx) / den;
                dz[q * O + h] = grad * w * (z[q * O + 8 + h] - value);
                dz[q * O + 8 + h] = grad * w;
            }
    }
    return total;
}
K value_pairs(int count, float scale, const float* z, const float* target, float* pred,
              float* dz) {
    int i = I;
    if (i >= count) return;
    z += i * 450 * O;
    float gap = board_value(z, nullptr, 0.f) - board_value(z + 225 * O, nullptr, 0.f);
    pred[i] = 8.f * gap;
    if (!dz) return;
    dz += i * 450 * O;
    float d = scale * (gap - target[i] / 8.f) / count;
    board_value(z, dz, d);
    board_value(z + 225 * O, dz + 225 * O, -d);
}

K adam(int n, float lr, float c1, float c2, float decay, float ema, float unscale,
       const float* clip, const float* grad, float* w, float* m, float* v, float* avg, act* operand) {
    int i = I;
    if (i >= n) return;
    if (clip) {
        unscale = *clip;
        if (unscale < 0.f) return;
    }
    float g = grad[i] * unscale;
    float a = m[i] = 0.9f * m[i] + 0.1f * g;
    float b = v[i] = 0.999f * v[i] + 0.001f * g * g;
    float p = w[i] - lr * (c1 * a / (sqrtf(c2 * b) + 1e-8f) + decay * w[i]);
    w[i] = p;
#if HALF
    st(operand, i, p);
#endif
    avg[i] += (1 - ema) * (p - avg[i]);
}
// Device-resident roots. `per` is one before-board or two afterboards per root.
K gather_roots(int n, int per, const int* index, const unsigned* all_cells, const float* all_ctx,
               const unsigned short* all_slots, const float* all_target, unsigned* cells,
               float* ctx, unsigned short* slots, float* target) {
    int i = I, width = per * 675;
    if (i >= n * width) return;
    int b = i / width, j = i % width;
    size_t src = index[b];
    cells[i] = all_cells[src * width + j];
    if (j < per * 64) ctx[b * per * 64 + j] = all_ctx[src * per * 64 + j];
    if (j < 14) slots[b * 14 + j] = all_slots[src * 14 + j];
    if (j == 0) target[b] = all_target[src];
}

// Cross entropy of the searched action over the root's legal training field.
// One thread owns a board so overlapping placements can share square derivatives.
K searched_policy(int n, float scale, const float* z, const unsigned short* packed,
                  const int* offsets, const float* equities, float* losses, float* dz) {
    int i = I;
    if (i >= n) return;
    z += i * 225 * O;
    int start = offsets[i], end = offsets[i+1];
    float maximum = -1e30f, sum = 0.f, chosen = 0.f;
    for (int j = start; j < end; ++j) {
        float x = (equities[j] - 8.f * action_danger(z, packed + 7*j, nullptr, 0.f)) / 3.f;
        if (j == start) chosen = x;
        float next = fmaxf(maximum, x);
        sum = sum * expf(maximum - next) + expf(x - next);
        maximum = next;
    }
    losses[i] = maximum - chosen + logf(sum);
    if (!dz) return;
    dz += i * 225 * O;
    for (int j = start; j < end; ++j) {
        float x = (equities[j] - 8.f * action_danger(z, packed + 7*j, nullptr, 0.f)) / 3.f;
        float grad = (-8.f/3.f) * scale / n * (expf(x-maximum)/sum - (j==start));
        action_danger(z, packed + 7*j, dz, grad);
    }
}

// Send each newly placed tile's contextual square embedding to its move query.
// A blank assigned to a letter has its own embedding for that assignment.
K move_message(int rows, int moves, int width, const unsigned short* slots,
               const act* tokens, const float* embedding, float* query,
               const float* upstream, float* dt, float* de) {
    int i = I;
    if (i >= rows * width) return;
    int row = i / width, channel = i % width;
    float sum = 0.f;
    for (int k = 0; k < 7; ++k) {
        unsigned slot = slots[row*7+k];
        if (!slot) break;
        int square = (slot >> 6) - 1;
        int ti = ((row/moves)*225 + square)*width + channel;
        int ei = ((slot & 31) + ((slot & 32) ? 26 : 0))*width + channel;
        if (upstream) {
            atomicAdd(dt+ti, upstream[i]*embedding[ei]);
            atomicAdd(de+ei, upstream[i]*ld(tokens,ti));
        } else {
            sum += ld(tokens,ti)*embedding[ei];
        }
    }
    if (query) query[i] += sum;
}

// Two adjacent candidate moves share their board. Match the teacher's absolute
// log odds and the difference between siblings. Head 1 fits completed outcomes.
K move_distill(int n, float scale, const float* inputs, const float* target,
               const float* pred, float* dy) {
    int i = I;
    if (i >= n) return;
    int j = i ^ 1;
    float anchor = inputs[128*i+111];
    float error = pred[2*i] + anchor - target[2*i];
    float other = pred[2*j] + inputs[128*j+111] - target[2*j];
    dy[2*i] = scale/n * (0.25f*error + 4.f*(error-other));
    float p = 1.f/(1.f+expf(-(anchor+pred[2*i+1])));
    dy[2*i+1] = scale/n * 0.25f * (p-target[2*i+1]);
}

// The first four queries predict the public reply. The fifth evaluates the
// pre-reply state with the root mover's pre-refill leave and the static best
// response. It never supplies a logit to the simulated responder.
K prefix_reply_gradient(int groups, float scale, const float* x, const float* y,
                        const float* targets, float* grad) {
    int i = I;
    if (i >= groups) return;
    const float* t = targets + 4*i;
    int count = (int)t[0], chosen = (int)t[1];
    float logits[4], peak = -1.e30f, mass = 0.f;
    for (int j=0; j<count; j++) {
        int k = 5*i+j;
        logits[j] = y[4*k] + 10.f*x[128*k+83] + 4.f*x[128*k+84];
        peak = fmaxf(peak, logits[j]);
    }
    float w = scale/groups;
    for (int j=0; j<count; j++) mass += expf(logits[j]-peak);
    for (int j=0; j<4; j++) {
        int k = 5*i+j;
        grad[4*k] = j<count ? 0.25f*w*(expf(logits[j]-peak)/mass-(j==chosen)) : 0.f;
        grad[4*k+1] = grad[4*k+2] = grad[4*k+3] = 0.f;
    }
    float center = 0.f, error = 0.f, p=0.f, a=0.f, s=0.f, z=0.f, r=0.f;
    float correction_error=0.f, correction_mean=0.f;
    for (int b=0; b<4; b++) {
        int sibling = (i/4)*4+b, k=5*sibling+4;
        float spread = targets[4*sibling+2];
        float mu = x[128*k+119]+y[4*k+1], u=x[128*k+120]+y[4*k+2];
        float sc=0.15f+fmaxf(u,0.f)+log1pf(expf(-fabsf(u)));
        float prob=1.f/(1.f+expf(-mu/sc)), e=prob-(spread>0.f)-0.5f*(spread==0.f);
        float residual=y[4*k+3] - ((spread>0.f)+0.5f*(spread==0.f)-targets[4*sibling+3]);
        correction_mean+=0.25f*residual;
        if (sibling==i) correction_error=residual;
        center += 0.25f*e;
        if (sibling==i) {error=e; p=prob; a=u; s=sc; z=mu/sc; r=(spread/50.f-mu)/sc;}
    }
    int k=5*i+4;
    float slope=tanhf(0.5f*r), dz=0.5f*error+4.f*(error-center)*p*(1.f-p);
    grad[4*k]=0.f;
    grad[4*k+1]=w*(dz-0.25f*slope)/s;
    grad[4*k+2]=w*(0.25f*(1.f-r*slope)-z*dz)/(s*(1.f+expf(-a)));
    grad[4*k+3]=w*(correction_error+8.f*(correction_error-correction_mean));
}
