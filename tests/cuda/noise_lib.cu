// goop_cuda/csrc/noise.h behind a C interface for tests/cuda/test_noise.py: g++ -x c++ makes the CPU's library of it, nvcc the GPU's.
#include "noise.h"
typedef int64_t i64;
typedef uint64_t u64;

// Every row of the table's tail equally often: the samples of a test almost never reach the last ones.
NOISE_FN int32_t rare(i64 i) { return noise_value((uint32_t)i, (uint32_t)i * 2654435761u >> i % 32, 14); }

extern "C" {
void cpu_philox(uint32_t* c, u64 key) {
    NoiseBits b = philox4x32_10({{c[0], c[1], c[2], c[3]}}, key);
    for (int i = 0; i < 4; i++) c[i] = b.w[i];
}
void cpu_fill(u64 seed, i64 event, i64 pmt, i64 first, i64 n, int32_t* x) { noise_fill(seed, event, pmt, first, n, x); }
void cpu_single(u64 seed, i64 event, i64 pmt, i64 first, i64 n, int32_t* x) { for (i64 i = 0; i < n; i++) x[i] = noise(seed, event, pmt, first + i); }
void cpu_blocks(u64 seed, i64 event, i64 pmt, i64 first, i64 n, int32_t* x) { for (i64 i = 0; i < n; i += 4) noise_block(seed, event, pmt, (first + i) >> 2, x + i); }
void cpu_digitize(const i64* level, const int32_t* x, i64 sigma, i64 top, i64 n, uint16_t* adc) { for (i64 i = 0; i < n; i++) adc[i] = digitize(level[i], x[i], sigma, top); }
// The sizes for u = 2 start + 1, 2 start + 3, ...: each has the same probability.
void cpu_sizes(i64 start, i64 n, i64 octave, uint32_t* x) { for (i64 i = 0; i < n; i++) x[i] = noise_value(0, (uint32_t)(2 * (start + i) + 1), octave); }
void cpu_rare(i64 n, int32_t* x) { for (i64 i = 0; i < n; i++) x[i] = rare(i); }
}

#ifdef __CUDACC__
constexpr int THREADS = 256;

// Samples lie [pmt][tick], `ticks` of them (a multiple of 4) for each PMT. mode 0: noise_block, 1: noise, 2: Philox alone, 3: rare.
__global__ void fill_kernel(u64 seed, int event, i64 first, i64 ticks, i64 n, int mode, int4* x) {
    for (i64 i = blockIdx.x * THREADS + threadIdx.x; i < n / 4; i += (i64)gridDim.x * THREADS) {
        int pmt = i / (ticks / 4);
        i64 block = (first >> 2) + i % (ticks / 4);
        int v[4];
        if (mode == 0) noise_block(seed, event, pmt, block, v);
        else if (mode == 1) for (int j = 0; j < 4; j++) v[j] = noise(seed, event, pmt, first + i % (ticks / 4) * 4 + j);  // any first, so nvcc cannot share the Philox block
        else if (mode == 3) for (int j = 0; j < 4; j++) v[j] = rare(4 * i + j);
        else { NoiseBits b = noise_bits(seed, event, pmt, block, 0); for (int j = 0; j < 4; j++) v[j] = b.w[j]; }
        x[i] = {v[0], v[1], v[2], v[3]};
    }
}

// Noise on a flat pedestal, digitized: what the reader adds per event.
__global__ void adc_kernel(u64 seed, int event, i64 first, i64 ticks, i64 n, i64 level, unsigned sigma, unsigned top, ushort4* adc) {
    for (i64 i = blockIdx.x * THREADS + threadIdx.x; i < n / 4; i += (i64)gridDim.x * THREADS) {
        int v[4];
        noise_block(seed, event, i / (ticks / 4), (first >> 2) + i % (ticks / 4), v);
        for (int& a : v) a = digitize(level, a, sigma, top);
        adc[i] = {(unsigned short)v[0], (unsigned short)v[1], (unsigned short)v[2], (unsigned short)v[3]};
    }
}

extern "C" {
int gpu_fill(u64 seed, i64 event, i64 first, i64 ticks, i64 n, i64 mode, int4* x) {
    fill_kernel<<<4096, THREADS>>>(seed, event, first, ticks, n, mode, x);
    return cudaGetLastError();
}
int gpu_adc(u64 seed, i64 event, i64 first, i64 ticks, i64 n, i64 level, i64 sigma, i64 top, ushort4* adc) {
    adc_kernel<<<4096, THREADS>>>(seed, event, first, ticks, n, level, sigma, top, adc);
    return cudaGetLastError();
}
}
#endif
