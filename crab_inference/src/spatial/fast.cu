// Inference kernels of the 256-wide FP16 leaf trunk on SM80 and later: tensor-core
// products with an epilogue that would otherwise be a separate pass over the tokens.
// Compiled as its own module (`compute_80`), so the PTX of every other kernel is unchanged.
// Each kernel reproduces the arithmetic of the cuBLAS product and kernel pair it replaces.
using U = unsigned;
using H = unsigned short;
#define DEV __device__ __forceinline__
#define K extern "C" __global__ void
struct F4 { U a, b, c, d; };
struct F2 { U a, b; };
DEV U addr(const H* p) { return (U)__cvta_generic_to_shared(p); }
DEV void cp16(H* d, const H* s) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(addr(d)), "l"(s) : "memory");
}
DEV void commit_wait1() { asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;" ::: "memory"); }
DEV void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
DEV F4 ldm(const H* p) {
    F4 r;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                 : "=r"(r.a), "=r"(r.b), "=r"(r.c), "=r"(r.d) : "r"(addr(p)) : "memory");
    return r;
}
DEV F4 ldm_t(const H* p) {
    F4 r;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
                 : "=r"(r.a), "=r"(r.b), "=r"(r.c), "=r"(r.d) : "r"(addr(p)) : "memory");
    return r;
}
// FP16 sums.
DEV void mma16(F2& acc, F4 x, U a, U b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
        : "+r"(acc.a), "+r"(acc.b) : "r"(x.a), "r"(x.b), "r"(x.c), "r"(x.d), "r"(a), "r"(b));
}
DEV float widen(H h) { float x; asm("cvt.f32.f16 %0,%1;" : "=f"(x) : "h"(h)); return x; }
DEV H narrow(float x) { H h; asm("cvt.rn.f16.f32 %0,%1;" : "=h"(h) : "f"(x)); return h; }
DEV float sum32(float x) {
    for (int d = 16; d; d /= 2) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}
// The A tile holds 32 halves of each row as four 8-half chunks, swizzled by row pair.
DEV int a_addr(int row, int k_chunk) { return row * 32 + (k_chunk ^ ((row >> 1) & 3)) * 8; }

// ---------------------------------------------------------------------------------
// Feedforward expansion and SiLU gate. One CTA computes 64 gate channel pairs (columns
// j and j + 512 of the 256 x 1024 expansion) for 64 tokens with FP16 sums in the same
// sixteen ordered tensor-core steps as cuBLAS, then gates in registers: the 28,800 x 1,024
// expansion is never written. Matches cuBLAS plus gate4_half bit for bit.
DEV H gate_one(H v, H u) {
    float z = widen(v);
    return narrow(z / (1 + expf(-z)) * widen(u));
}
DEV U gate_pair(U v, U u) { return U(gate_one(H(v), H(u))) | (U(gate_one(H(v >> 16), H(u >> 16))) << 16); }
DEV int up_b_addr(int k, int col_chunk) { return k * 128 + (col_chunk ^ (k & 7)) * 8; }
template <int M, int Threads>
DEV void up_prefetch(H* shared, const H* x, const H* w, int first, int rows, int k) {
    int t = threadIdx.x;
#pragma unroll
    for (int q = t; q < M * 4; q += Threads) {
        int row = q / 4, col = q % 4;
        // Rows past the end read a valid row and are never stored.
        int r = min(first + row, rows - 1);
        cp16(shared + a_addr(row, col), x + r * 256 + k + col * 8);
    }
#pragma unroll
    for (int q = t; q < 32 * 16; q += Threads) {
        int row = q / 16, col = q % 16;
        cp16(shared + M * 32 + up_b_addr(row, col), w + (k + row) * 1024 + (col % 8) * 8 + (col / 8) * 512);
    }
}
K ffn_up_gate(int rows, const H* x, const H* w, H* y) {
    constexpr int M = 64, WM = 32, WN = 32, Threads = 128, Size = (M + 128) * 32;
    constexpr int I = WM / 16, J = WN / 8;
    __shared__ __align__(16) H sm[2 * Size];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int first = (blockIdx.x / 8) * M, begin = (blockIdx.x % 8) * 64;
    int wm = warp / (64 / WN) * WM, wn = warp % (64 / WN) * WN;
    F2 acc[I][J][2] = {};
    w += begin;
    up_prefetch<M, Threads>(sm, x, w, first, rows, 0);
    commit();
#pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        H* a = sm + (k & 1) * Size;
        H* b = a + M * 32;
        if (k < 7) up_prefetch<M, Threads>(sm + ((k + 1) & 1) * Size, x, w, first, rows, (k + 1) * 32);
        commit_wait1();
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            F4 ar[I];
#pragma unroll
            for (int i = 0; i < I; ++i) ar[i] = ldm(a + a_addr(wm + i * 16 + lane % 16, p * 2 + lane / 16));
#pragma unroll
            for (int j = 0; j < J; ++j) {
                F4 br = ldm_t(b + up_b_addr(p * 16 + lane % 16, wn / 8 + j + (lane / 16) * 8));
#pragma unroll
                for (int i = 0; i < I; ++i) {
                    mma16(acc[i][j][0], ar[i], br.a, br.b);
                    mma16(acc[i][j][1], ar[i], br.c, br.d);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < I; ++i)
#pragma unroll
        for (int j = 0; j < J; ++j)
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                int row = wm + i * 16 + lane / 4 + u * 8;
                int col = wn + j * 8 + lane % 4 * 2;
                U left = u ? acc[i][j][0].b : acc[i][j][0].a;
                U right = u ? acc[i][j][1].b : acc[i][j][1].a;
                if (first + row < rows) *(U*)(y + (first + row) * 512 + begin + col) = gate_pair(left, right);
            }
}
