// Inference only. Retain FP32 reductions and the FP32 residual stream.
K leaf_film_inplace(int count, int h, const float* film, float* x) {
    int i = I;
    if (i >= count) return;
    int channel = (i / h / 225) * 2 * h + i % h;
    x[i] = x[i] * (1.f + .25f * tanhf(film[channel])) + .25f * film[channel + h];
}

K leaf_residual(int count, float scale, const unsigned short* delta, float* x) {
    int i = I;
    if (i < count) x[i] += scale * leaf_half(delta[i]);
}

K leaf_norm16(int h, const float* x, const float* gain, unsigned short* y) {
    int base = blockIdx.x * h;
    float squared = 0.f;
    for (int c = threadIdx.x; c < h; c += 32) {
        float v = x[base + c];
        squared += v * v;
    }
    float inv = rsqrtf(sum32(squared) / h + 1e-5f);
    for (int c = threadIdx.x; c < h; c += 32) {
        y[base + c] = to_half(x[base + c] * inv * gain[c]);
    }
}

K leaf_gate16(int count, int width, const unsigned short* up, unsigned short* out) {
    int i = I;
    if (i >= count) return;
    int base = (i / width) * 2 * width + i % width;
    float v = leaf_half(up[base]);
    out[i] = to_half(v / (1.f + expf(-v)) * leaf_half(up[base + width]));
}

// One warp per square and head. Keep the 15 logits in registers until reduction.
K leaf_attend16(int h, int mode, const unsigned short* qkv, const float* bias,
                unsigned short* out) {
    int heads = h / 32;
    int square = blockIdx.x / heads;
    int head = blockIdx.x % heads;
    bool vertical = (head + mode) & 1;
    int pos = vertical ? (square / 15) % 15 : square % 15;
    int stride = vertical ? 15 : 1;
    int channel = head * 32 + threadIdx.x;
    int base = square * 3 * h + channel;
    float query = leaf_half(qkv[base]);
    float max_logit = -1.e30f;
    float logits[15];
    for (int j = 0; j < 15; j++) {
        int offset = j - pos;
        int key = base + offset * stride * 3 * h + h;
        float dot = sum32(query * leaf_half(qkv[key]));
        logits[j] = dot * 0.1767766953f + bias[head * 29 + offset + 14];
        max_logit = fmaxf(max_logit, logits[j]);
    }
    float total = 0.f;
    float weighted = 0.f;
    for (int j = 0; j < 15; j++) {
        float weight = expf(logits[j] - max_logit);
        int value = base + (j - pos) * stride * 3 * h + 2 * h;
        total += weight;
        weighted += weight * leaf_half(qkv[value]);
    }
    out[square * h + channel] = to_half(weighted / total);
}
