// Cherenkov photons of Geant4 steps, for goop_cuda/light.py, which has the law.
#include <curand_kernel.h>

typedef float real;  // tests/cuda/test_light.py also builds it with double
typedef long long i64;
typedef unsigned long long u64;
constexpr int THREADS = 256;
constexpr float MOST = 1e6f;         // photons tried per step: below it the sum of the gaps in float32 is good to 2e-5 of the step, far above it the sum would never end
constexpr i64 REFUSED = 1ll << 40;   // the count of such a step

struct Steps { i64 n; const float3* middle; const double* t; const float *de, *dx, *p, *theta, *phi, *mass; const int *pdg, *label; };
struct Light { double per_mm, w_min, c; i64 cells; const real *k, *w; };  // light.py's Spectrum; c: speed of light in mm/ns
struct Found { unsigned step, trial; real place; };
struct Photons { real *pos, *dir, *pol, *wavelength; double* t; int* label; };

static __device__ real uniform(unsigned x) { return (x + (real)0.5) * (real)0x1p-32; }

// The words of trial j of step i: x the gap to it, y its wavelength, z whether it stays, w the angle around the track.
static __device__ uint4 words(uint2 key, unsigned i, unsigned j) { return curand_Philox4x32_10({j, i, 0, 0}, key); }

// 1 / wavelength and w = 1 / (n^2 - 1), and b = (m / p)^2 at the place along the step.
struct Point {
    real k, w, b;
    __device__ Point(const Steps& s, const Light& l, i64 i, unsigned word, real place) {
        u64 at = (u64)word * l.cells;  // cell of the table and, in its lower half, the place in it
        unsigned c = at >> 32;
        real f = uniform((unsigned)at), m = s.mass[i], p2 = (real)s.p[i] * s.p[i], e = fmax(p2 / (sqrt(p2 + m * m) + m) - place * s.de[i], (real)0);
        k = l.k[c] + f * (l.k[c + 1] - l.k[c]); w = l.w[c] + f * (l.w[c + 1] - l.w[c]); b = m * m / (e * (e + 2 * m));
    }
};

// One step's photons in order along the track. The gaps between the points of a Poisson process of `mean` points per step are exponential,
// so adding up gaps until the step is left gives a number that is exactly Poisson and places that are uniform.
template <class Keep> static __device__ i64 photons(const Steps& s, const Light& l, uint2 key, i64 i, Keep keep) {
    real m = s.mass[i], top = 1 - m * m / ((real)s.p[i] * s.p[i]) * (real)l.w_min;
    int charge = s.pdg[i] > 1000000000 ? s.pdg[i] / 10000 % 1000 : 1;  // nuclei: 100ZZZAAAI
    real mean = (real)l.per_mm * charge * charge * s.dx[i] * top, place = 0;
    if (s.label[i] < 0 || !(top > 0) || !(mean > 0)) return 0;
    if (!(mean < MOST)) return REFUSED;
    i64 kept = 0;
    for (unsigned j = 0;; j++) {
        uint4 u = words(key, i, j);
        place -= log(uniform(u.x)) / mean;
        if (!(place < 1)) return kept;
        Point q(s, l, i, u.y, place);
        if (uniform(u.z) * top < 1 - q.b * q.w) keep(kept++, j, place);
    }
}

__global__ void count_kernel(Steps s, Light l, uint2 key, i64* count) {
    for (i64 i = blockIdx.x * THREADS + threadIdx.x; i < s.n; i += (i64)gridDim.x * THREADS)
        count[i] = photons(s, l, key, i, [](i64, unsigned, real) {});
}

__global__ void find_kernel(Steps s, Light l, uint2 key, const i64* end, Found* found) {
    for (i64 i = blockIdx.x * THREADS + threadIdx.x; i < s.n; i += (i64)gridDim.x * THREADS) {
        i64 first = i ? end[i - 1] : 0;
        if (end[i] > first) photons(s, l, key, i, [&](i64 n, unsigned j, real place) { found[first + n] = {(unsigned)i, j, place}; });
    }
}

// Photon by photon, not in find_kernel: neighbouring threads then write to neighbouring places, which takes less than half the time.
__global__ void make_kernel(Steps s, Light l, uint2 key, i64 n, const Found* found, Photons h) {
    for (i64 j = blockIdx.x * THREADS + threadIdx.x; j < n; j += (i64)gridDim.x * THREADS) {
        Found a = found[j];
        unsigned i = a.step;
        uint4 u = words(key, i, a.trial);
        Point q(s, l, i, u.y, a.place);
        real st, ct, sp, cp, up, side, cone = sqrt((1 + q.b) * q.w / (1 + q.w)), sine = sqrt((1 - q.b * q.w) / (1 + q.w)), along = (a.place - (real)0.5) * s.dx[i];
        sincos((real)s.theta[i], &st, &ct); sincos((real)s.phi[i], &sp, &cp); sincospi(2 * uniform(u.w), &side, &up);
        float3 m = s.middle[i];
        const real middle[3] = {m.x, m.y, m.z}, track[3] = {st * cp, st * sp, ct}, out[3] = {ct * cp * up - sp * side, ct * sp * up + cp * side, -st * up};  // out: at right angles to the track
        for (int x = 0; x < 3; x++) {
            h.pos[3 * j + x] = middle[x] + track[x] * along;
            h.dir[3 * j + x] = track[x] * cone + out[x] * sine;
            h.pol[3 * j + x] = out[x] * cone - track[x] * sine;
        }
        h.wavelength[j] = 1 / q.k;
        h.t[j] = s.t[i] + along * sqrt(1 + q.b) / l.c;
        h.label[j] = s.label[i];
    }
}

static int blocks(i64 n) { return (int)min(max((n + THREADS - 1) / THREADS, (i64)1), (i64)1 << 20); }  // CUDA refuses 0

extern "C" {
int count(const Steps* s, const Light* l, u64 key, i64* count) {
    count_kernel<<<blocks(s->n), THREADS>>>(*s, *l, make_uint2((unsigned)key, (unsigned)(key >> 32)), count);
    return cudaGetLastError();
}

int make(const Steps* s, const Light* l, u64 key, const i64* end, i64 n, Found* found, const Photons* h) {  // end: the running sum of `count`, n its last; found: room for n
    uint2 k = make_uint2((unsigned)key, (unsigned)(key >> 32));
    find_kernel<<<blocks(s->n), THREADS>>>(*s, *l, k, end, found);
    make_kernel<<<blocks(n), THREADS>>>(*s, *l, k, n, found, *h);
    return cudaGetLastError();
}
}
