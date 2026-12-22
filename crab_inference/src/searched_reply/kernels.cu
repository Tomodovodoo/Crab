#define IDX ((int)(blockIdx.x * blockDim.x + threadIdx.x))
// One orientation at a time. Both directions share the same weights.
__device__ int square(int lane, int offset) {
  return lane < 15 ? lane * 15 + offset : offset * 15 + lane - 15;
}
extern "C" __global__ void expand(int b, const unsigned *cells, float *x) {
  int i = IDX;
  if (i >= b * 30 * 960)
    return;
  int ex = i / (30 * 960), lane = i / 960 % 30, j = i / 64 % 15, f = i % 64;
  const unsigned *p = cells + 3 * (ex * 225 + square(lane, j));
  unsigned tile = p[0] & 127, axis = lane >= 15, mask = p[1 + axis];
  float v = 0;
  if (f < 27)
    v = tile == f;
  else if (f < 53)
    v = (mask >> (1 + f - 27)) & 1;
  else if (f == 53)
    v = (p[0] >> 7) & 1;
  else if (f == 54)
    v = ((p[0] >> (axis ? 21 : 13)) & 255) / 32.f;
  else if (f == 55)
    v = !tile ? ((p[0] >> 9) & 3) * 0.5f : 0;
  else if (f == 56)
    v = !tile ? ((p[0] >> 11) & 3) * 0.5f : 0;
  else if (f == 57)
    v = lane % 15 / 14.f;
  else if (f == 58)
    v = 1;
#if SPANS
  else if (f == 59)
    v = (p[0] >> 29) & 1;
  else if (f == 60)
    v = (p[0] >> (30 + axis)) & 1;
  else if (f == 61)
    v = ((mask >> 27) & 15) / 15.f;
  else if (f == 62)
    v = mask >> 31;
  else if (f == 63)
    v = __popc(mask & 0x07fffffe) / 26.f;
#endif
  x[i] = v;
}
extern "C" __global__ void condition(int n, float *h, const float *ctx) {
  int i = IDX;
  if (i < n)
    h[i] = fmaxf(0.f, h[i] + ctx[(i / (30 * H)) * H + i % H]);
}
extern "C" __global__ void splitgrad(int n, const float *h, float *d,
                                     float *dc) {
  int i = IDX;
  if (i >= n)
    return;
  float z = h[i] > 0 ? d[i] : 0;
  d[i] = z;
  atomicAdd(dc + (i / (30 * H)) * H + i % H, z);
}
// The raw permitted count reads each physical letter at the point where the
// two orientations meet. Blanks can use any nonempty cross set.
extern "C" __global__ void join(int n, const float *lines,
                                const unsigned *cells, const float *ctx,
                                float *s) {
  int i = IDX;
  if (i >= n)
    return;
  int c = i % (D + 4), q = i / (D + 4) % 225, b = i / (225 * (D + 4));
  if (c < D) {
    int row = (b * 450 + q) * D + c,
        col = (b * 450 + 225 + (q % 15) * 15 + q / 15) * D + c;
    s[i] = fmaxf(0.f, lines[row] + lines[col]);
  } else {
    int axis = (c - D) / 2, unseen = (c - D) % 2;
    unsigned m = cells[(b * 225 + q) * 3 + 1 + axis] & 0x07fffffe;
    const float *rack = ctx + b * 64 + 27 * unseen;
    float count = m ? rack[26] : 0;
    for (int t = 0; t < 26; t++)
      if (m & (2u << t))
        count += rack[t];
    s[i] = count;
  }
}
extern "C" __global__ void unjoin(int n, const float *s, const float *ds,
                                  float *dl) {
  int i = IDX;
  if (i >= n)
    return;
  int c = i % D, j = i / D % 15, lane = i / (D * 15) % 30, b = i / (D * 450);
  int k = (b * 225 + square(lane, j)) * (D + 4) + c;
  dl[i] = s[k] > 0 ? ds[k] : 0;
}
// One block per example, one lane per square. Three scalar heads share a
// learned softmax over board hotspots. The placement map supervises it.
extern "C" __global__ void loss(const float *z, const int *labels, float *dz,
                                float *out, int batch, int training) {
  int b = blockIdx.x, q = threadIdx.x;
  const int *t = training ? labels + b * 11 : labels;
  __shared__ float w[256], reduce[256], pooled[3], deriv[3];
  float a = q < 225 ? z[(b * 225 + q) * O] : -1e30f;
  reduce[q] = a;
  __syncthreads();
  for (int k = 128; k; k /= 2) {
    if (q < k)
      reduce[q] = fmaxf(reduce[q], reduce[q + k]);
    __syncthreads();
  }
  float maxa = reduce[0];
  __syncthreads();
  reduce[q] = q < 225 ? expf(a - maxa) : 0;
  __syncthreads();
  for (int k = 128; k; k /= 2) {
    if (q < k)
      reduce[q] += reduce[q + k];
    __syncthreads();
  }
  w[q] = q < 225 ? expf(a - maxa) / reduce[0] : 0;
  __syncthreads();
  for (int j = 0; j < 3; j++) {
    reduce[q] = q < 225 ? w[q] * z[(b * 225 + q) * O + 1 + j] : 0;
    __syncthreads();
    for (int k = 128; k; k /= 2) {
      if (q < k)
        reduce[q] += reduce[q + k];
      __syncthreads();
    }
    if (q == 0) {
      float v = reduce[0], p = j == 0 ? v : 1.f / (1.f + expf(-v));
      float target = !training ? 0
                     : j == 0  ? t[7] / 64.f
                               : (j == 1 ? (float)(t[8] == 7) : t[9] * 0.5f);
      out[b * 4 + j] = p;
      pooled[j] = v;
      deriv[j] = (p - target) * (j == 2 ? 0.25f : 1.f);
    }
    __syncthreads();
  }
  if (!training || q >= 225)
    return;
  int slot = -1;
  for (int j = 0; j < t[8]; j++)
    if ((t[j] >> 6) - 1 == q)
      slot = t[j];
  float *d = dz + (b * 225 + q) * O;
  const float *logit = z + (b * 225 + q) * O;
  float da = t[8] > 0 ? w[q] - (slot >= 0 ? 1.f / t[8] : 0.f) : 0;
  for (int j = 0; j < 3; j++) {
    da += w[q] * (logit[j + 1] - pooled[j]) * deriv[j];
    d[j + 1] = w[q] * deriv[j] / batch;
  }
  d[0] = da / batch;
  if (slot >= 0) {
    float mx = logit[4];
    for (int j = 1; j < 26; j++)
      mx = fmaxf(mx, logit[4 + j]);
    float denom = 0;
    for (int j = 0; j < 26; j++)
      denom += expf(logit[4 + j] - mx);
    for (int j = 0; j < 26; j++)
      d[4 + j] = 0.25f *
                 (expf(logit[4 + j] - mx) / denom - ((slot & 31) == j)) /
                 (t[8] * batch);
    atomicAdd(out + b * 4 + 3, -logf(fmaxf(w[q], 1e-30f)) / t[8]);
  }
}
extern "C" __global__ void adam(int n, float lr, float bc1, float bc2,
                                const float *g, float *m, float *v, float *w) {
  int i = IDX;
  if (i >= n)
    return;
  float a = m[i] = 0.9f * m[i] + 0.1f * g[i],
        s = v[i] = 0.999f * v[i] + 0.001f * g[i] * g[i];
  w[i] -= lr * (a / bc1 / (sqrtf(s / bc2) + 1e-8f) + 0.001f * w[i]);
}
extern "C" __global__ void gather(int n, const int *index,
                                  const unsigned *all_cells,
                                  const float *all_ctx, const int *all_labels,
                                  unsigned *cells, float *ctx, int *labels) {
  int i = IDX;
  if (i >= n * 675)
    return;
  int b = i / 675, j = i % 675, src = index[b];
  cells[i] = all_cells[src * 675 + j];
  if (j < 64)
    ctx[b * 64 + j] = all_ctx[src * 64 + j];
  if (j < 11)
    labels[b * 11 + j] = all_labels[src * 11 + j];
}
// Additional sibling loss. Each adjacent pair is the same root and physical
// deal.
extern "C" __global__ void pairgrad(const float *z, const int *t,
                                    const float *out, float *dz, int batch) {
  int b = blockIdx.x, q = threadIdx.x;
  __shared__ float reduction[256];
  float a = q < 225 ? z[(b * 225 + q) * O] : -1e30f;
  reduction[q] = a;
  __syncthreads();
  for (int k = 128; k; k /= 2) {
    if (q < k)
      reduction[q] = fmaxf(reduction[q], reduction[q + k]);
    __syncthreads();
  }
  float mx = reduction[0];
  __syncthreads();
  float e = q < 225 ? expf(a - mx) : 0;
  reduction[q] = e;
  __syncthreads();
  for (int k = 128; k; k /= 2) {
    if (q < k)
      reduction[q] += reduction[q + k];
    __syncthreads();
  }
  float w = e / reduction[0];
  __syncthreads();
  reduction[q] = q < 225 ? w * z[(b * 225 + q) * O + 3] : 0;
  __syncthreads();
  for (int k = 128; k; k /= 2) {
    if (q < k)
      reduction[q] += reduction[q + k];
    __syncthreads();
  }
  if (q >= 225)
    return;
  float p = out[b * 4 + 2], gap = p - out[(b ^ 1) * 4 + 2],
        target = (t[b * 11 + 9] - t[(b ^ 1) * 11 + 9]) * 0.5f;
  float d = 2.f * (gap - target) * p * (1.f - p) / batch;
  dz[(b * 225 + q) * O + 3] += d * w;
  dz[(b * 225 + q) * O] += d * w * (z[(b * 225 + q) * O + 3] - reduction[0]);
}
extern "C" __global__ void repeat_board(int batch, const int *indices,
                                        const float *stem,
                                        const unsigned *unique_cells,
                                        float *out, unsigned *cells) {
  int i = IDX;
  if (i < batch * 30 * H)
    out[i] = stem[indices[i / (30 * H)] * 30 * H + i % (30 * H)];
  if (i < batch * 675)
    cells[i] = unique_cells[indices[i / 675] * 675 + i % 675];
}
// Factor the reply danger difference into square/letter contributions computed
// on the before-board. The blank channel distinguishes a blank from a natural.
// Pool a second board effect once per move. A threat common to several
// placed tiles can receive one value even when the move covers seven squares.
__device__ float action_danger(const float *z, const unsigned short *slots,
                               float *dz, float grad) {
  float maximum = -1e30f, linear = 0.f;
  int count = 0;
  for (; count < 7 && slots[count]; ++count) {
    int slot = slots[count], q = (slot >> 6) - 1;
    const float *cell = z + q * O;
    linear += cell[slot & 31] + ((slot & 32) ? cell[26] : 0.f);
    maximum = fmaxf(maximum, cell[27]);
  }
  if (!count) return 0.f;
  float weights[7], denom = 0.f, value = 0.f;
  for (int j = 0; j < count; ++j) {
    const float *cell = z + ((slots[j] >> 6) - 1) * O;
    weights[j] = expf(cell[27] - maximum);
    denom += weights[j];
    value += weights[j] * cell[28];
  }
  value /= denom;
  if (dz) {
    for (int j = 0; j < count; ++j) {
      int slot = slots[j], offset = ((slot >> 6) - 1) * O;
      float *d = dz + offset;
      float dw = grad * weights[j] / denom;
      d[slot & 31] += grad;
      if (slot & 32) d[26] += grad;
      d[27] += dw * (z[offset + 28] - value);
      d[28] += dw;
    }
  }
  return linear + value;
}

extern "C" __global__ void danger_moves(int count, const float *z,
    const unsigned short *slots, float *out) {
  int i = IDX;
  if (i < count) out[i] = 8.f * action_danger(z, slots + 7*i, nullptr, 0.f);
}

// One thread owns both siblings and accumulates overlapping square gradients.
extern "C" __global__ void danger_pairs(int count, const float *z,
    const unsigned short *slots, const float *target, float *pred, float *dz) {
  int i = IDX;
  if (i >= count) return;
  z += i * 225 * O;
  dz += i * 225 * O;
  slots += i * 14;
  float gap = action_danger(z, slots, nullptr, 0.f) - action_danger(z, slots + 7, nullptr, 0.f);
  pred[i] = 8.f * gap;
  float d = (gap - target[i] / 8.f) / count;
  action_danger(z, slots, dz, d);
  action_danger(z, slots + 7, dz, -d);
}
