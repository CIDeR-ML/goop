// The kernels behind goop_cuda/waveform.py, which says what they are for and sets FRAC and BLOCK.
// Times are integers in units of 2^-FRAC ns; the output tick is 1 ns.
#include <cub/device/device_radix_sort.cuh>
#include <curand_kernel.h>

typedef long long i64;
typedef unsigned long long u64;
constexpr int THREADS = 256;

struct Draws { float cdf[2][4], tau[2][4], tts, jitter; };                 // two mixtures of exponentials, two Gaussians
struct Pulse { float amp[3], rate[3], loss[3], keep[3], pedestal, top; };  // loss, keep: 1 - exp(-rate), exp(-rate BLOCK)

static __device__ float uniform(unsigned x) { return (x + 0.5f) * 0x1p-32f; }

static __device__ float exponential(const float* cdf, const float* tau, unsigned which, unsigned x) {
    int k = 0;
    while (k < 3 && uniform(which) >= cdf[k]) k++;
    return -tau[k] * logf(uniform(x));
}

// EACH: the photoelectrons have a `fast` (fraction of the first part of the scintillation mixture, which then has two parts) or `stages` (1: scintillation delay, 2: shifter's), or both.
template <bool EACH> __global__ void draw_kernel(i64 n, uint2 seed, Draws d, const float* fast, const unsigned char* stages, float* delay, float* weight) {
    const Draws all = d;
    for (i64 i = blockIdx.x * THREADS + threadIdx.x; i < n; i += (i64)gridDim.x * THREADS) {
        if constexpr (EACH) {
            if (fast) d.cdf[0][0] = fast[i];
            if (stages) for (int m = 0; m < 2; m++) for (int k = 0; k < 4; k++) d.tau[m][k] = stages[i] >> m & 1 ? all.tau[m][k] : 0;
        }
        uint4 a = curand_Philox4x32_10({(unsigned)i, (unsigned)(i >> 32), 0, 0}, seed), b = curand_Philox4x32_10({(unsigned)i, (unsigned)(i >> 32), 1, 0}, seed);
        float s, c, r = sqrtf(-2 * logf(uniform(b.x)));
        sincospif(2 * uniform(b.y), &s, &c);
        delay[i] = exponential(d.cdf[0], d.tau[0], a.x, a.y) + exponential(d.cdf[1], d.tau[1], a.z, a.w) + d.tts * r * c;
        weight[i] = 1 + d.jitter * r * s;
    }
}

// From the photoelectron to the end of its tick; with fine > 0 its time is first floored to 1/fine ns.
static __device__ float to_tick_end(i64 p, int fine) {
    int f = p & ((1 << FRAC) - 1);
    return fine ? 1 - ((f * fine) >> FRAC) / (float)fine : ((1 << FRAC) - f) * (1.f / (1 << FRAC));
}

// What each block's own photoelectrons leave of each exponential at the block's end.
__global__ void sums_kernel(int n_blocks, const int* first, const i64* p, const float* w, Pulse h, int fine, float3* sums) {
    for (int b = blockIdx.x * THREADS + threadIdx.x; b < n_blocks; b += gridDim.x * THREADS) {
        float s[3] = {};
        for (int i = first[b]; i < first[b + 1]; i++) {
            float dt = BLOCK - 1 - (int)((p[i] >> FRAC) - (i64)b * BLOCK) + to_tick_end(p[i], fine);
            for (int m = 0; m < 3; m++) s[m] += w[i] * expf(-dt * h.rate[m]);
        }
        sums[b] = {s[0], s[1], s[2]};
    }
}

// The average over a tick of amp rate exp(-rate t) is amp (S - S'), S and S' being the sum of the exponentials at the tick's two ends.
// The amplitudes add up to 0 (AC coupling), so a photoelectron adds -amp S' in its own tick.
__global__ void response_kernel(int from, int to, int window, const int* first, const i64* p, const float* w, Pulse h, int fine, const float3* sums, uint4* adc) {
    for (int b = from + blockIdx.x * THREADS + threadIdx.x; b < to; b += gridDim.x * THREADS) {
        float s[3] = {};
        for (int a = max(0, b - window); a < b; a++) {
            float3 c = sums[a];
            s[0] = s[0] * h.keep[0] + c.x; s[1] = s[1] * h.keep[1] + c.y; s[2] = s[2] * h.keep[2] + c.z;
        }
        int i = first[b], end = first[b + 1];
        int next = i < end ? (int)((p[i] >> FRAC) - (i64)b * BLOCK) : BLOCK;
        for (int k = 0; k < BLOCK; k += 8) {
            unsigned out[4];  // 8 samples in one store
            for (int j = 0; j < 8; j++) {
                float y = 0;
                for (int m = 0; m < 3; m++) { float d = s[m] * h.loss[m]; s[m] -= d; y += h.amp[m] * d; }
                while (next == k + j) {
                    float dt = to_tick_end(p[i], fine), own = 0;
                    for (int m = 0; m < 3; m++) { float e = expf(-dt * h.rate[m]); s[m] += w[i] * e; own += h.amp[m] * e; }
                    y -= w[i] * own;
                    next = ++i < end ? (int)((p[i] >> FRAC) - (i64)b * BLOCK) : BLOCK;
                }
                unsigned v = (unsigned)fminf(fmaxf(rintf(y + h.pedestal), 0), h.top);
                out[j / 2] = j % 2 ? out[j / 2] | v << 16 : v;
            }
            adc[((i64)b * BLOCK + k) / 8] = {out[0], out[1], out[2], out[3]};
        }
    }
}

static int blocks(i64 n) { return (int)min(max((n + THREADS - 1) / THREADS, (i64)1), (i64)1 << 20); }  // CUDA refuses 0

extern "C" {
int draw(i64 n, u64 seed, const Draws* d, const float* fast, const unsigned char* stages, float* delay, float* weight) {
    uint2 key = make_uint2((unsigned)seed, (unsigned)(seed >> 32));
    if (fast || stages) draw_kernel<true><<<blocks(n), THREADS>>>(n, key, *d, fast, stages, delay, weight);
    else draw_kernel<false><<<blocks(n), THREADS>>>(n, key, *d, fast, stages, delay, weight);
    return cudaGetLastError();
}

// Sorts by the lowest `bits` bits; value = NULL: the keys alone. With temp = NULL it only sets *bytes, the size of temp.
int sort_pairs(void* temp, size_t* bytes, const u64* key, u64* key_out, const float* value, float* value_out, i64 n, i64 bits) {
    if (!value) return cub::DeviceRadixSort::SortKeys(temp, *bytes, key, key_out, n, 0, bits);
    return cub::DeviceRadixSort::SortPairs(temp, *bytes, key, key_out, value, value_out, n, 0, bits);
}

int sums(i64 n_blocks, const int* first, const i64* p, const float* w, const Pulse* h, i64 fine, float3* sums) {
    sums_kernel<<<blocks(n_blocks), THREADS>>>(n_blocks, first, p, w, *h, fine, sums);
    return cudaGetLastError();
}

// The samples of the blocks from .. to - 1, from the sums of all.
int response(i64 from, i64 to, i64 window, const int* first, const i64* p, const float* w, const Pulse* h, i64 fine, const float3* sums, uint4* adc) {
    response_kernel<<<blocks(to - from), THREADS>>>(from, to, window, first, p, w, *h, fine, sums, adc);
    return cudaGetLastError();
}
}
