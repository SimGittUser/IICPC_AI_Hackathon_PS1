// Header-free so the pinned torch wheel's NVRTC can compile this file.
// Every thread reads each of its weights once for the entire group of B requests.
// Row addresses travel as kernel arguments, including when a CUDA graph is captured.
using HalfBits = unsigned short;
template<int B> struct Rows {
    const HalfBits* x[B];
    HalfBits* y[B];
};

#ifndef GEMV_HOST_TEST
__device__ __forceinline__ float unpack(HalfBits v) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(v));
    return f;
}

__device__ __forceinline__ HalfBits pack(float f) {
    HalfBits v;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(v) : "f"(f));
    return v;
}
#endif

// Q, O, gate and up. One half warp per output. The three 512-wide
// segments have independent FP32 sums. Even the final lane fold is ordered.
template<int B>
__device__ __forceinline__ void gemv2t(const HalfBits* __restrict__ w,
                                      const HalfBits* bias, const Rows<B>& rows) {
    const int t = threadIdx.x, lane = t % 16, col = t / 16;
    const int first = blockIdx.x * 8;
    const HalfBits* weight = w + (first + col) * 1536;
    float total[B] = {};
    #pragma unroll 1
    for (int g = 0; g < 3; ++g) {
        float acc[B] = {};
        #pragma unroll 4
        for (int i = 0; i < 32; ++i) {
            const int k = 512*g + 16*i + lane;
            const float a = unpack(weight[k]);
            #pragma unroll
            for (int r = 0; r < B; ++r) {
                // FP16 products are exactly representable in FP32.
                acc[r] = __fmaf_rn(a, unpack(rows.x[r][k]), acc[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < B; ++r)
            total[r] = __fadd_rn(total[r], acc[r]);
    }

    // Transpose through shared memory. Padding avoids stride-16 bank conflicts.
    // One thread per (row, output) now performs the final serial additions.
    __shared__ float sums[B * 8][17];
    #pragma unroll
    for (int r = 0; r < B; ++r) sums[8*r + col][lane] = total[r];
    __syncthreads();
    if (t < 8*B) {
        const int n = first + t % 8;
        float result = sums[t][0];
        #pragma unroll
        for (int i = 1; i < 16; ++i) result = __fadd_rn(result, sums[t][i]);
        if (bias) result = __fadd_rn(result, unpack(bias[n]));
        #pragma unroll
        for (int r = 0; r < B; ++r)
            if (r == t / 8) rows.y[r][n] = pack(result);
    }
}

// K/V and down use whole warps. The head uses four independent 8-lane
// groups per warp. Launch exactly N / (128/L) blocks, with no inactive lanes.
template<int B, int K, int L>
__device__ __forceinline__ void gemvx(const HalfBits* __restrict__ w,
                                     const HalfBits* bias, const Rows<B>& rows) {
    const int lane = threadIdx.x % L;
    const int n = blockIdx.x * (128/L) + threadIdx.x / L;
    float acc[B] = {};
    #pragma unroll 4
    for (int k = lane; k < K; k += L) {
        const float a = unpack(w[n*K + k]);
        #pragma unroll
        for (int r = 0; r < B; ++r)
            acc[r] = __fmaf_rn(a, unpack(rows.x[r][k]), acc[r]);
    }
    #pragma unroll
    for (int d = L/2; d; d /= 2) {
        #pragma unroll
        for (int r = 0; r < B; ++r) {
            const float other = __shfl_down_sync(0xffffffffu, acc[r], d, L);
            acc[r] = __fadd_rn(acc[r], other);
        }
    }
    if (!lane) {
        #pragma unroll
        for (int r = 0; r < B; ++r) {
            float result = acc[r];
            if (bias) result = __fadd_rn(result, unpack(bias[n]));
            rows.y[r][n] = pack(result);
        }
    }
}
