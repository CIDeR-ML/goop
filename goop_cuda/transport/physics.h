// What happens to a photon at a point: random numbers, tables, bulk processes, surfaces.
// Every operation is TriChroma's (chroma/triton/engine/physics.py), rounded as in the kernel that Triton compiles: LLVM and ptxas fuse some products with
// their sums. Here nothing is left to a compiler (-fmad=false): a fused product is an fmaf, the rest is rounded one by one.
#pragma once
#include <cuda_runtime.h>
#include "scene.h"
#define FN __device__ __forceinline__

// Threads that leave a loop or a function by different exits do what follows in separate groups, one after the other, since the compiler gives each exit its own way on.
// A value that it cannot look through makes them meet again.
FN int together(int x) { int y; asm volatile("mov.b32 %0, %1;" : "=r"(y) : "r"(x)); return y; }

#define UNARY(name, op) FN float name(float x) { float y; asm(op " %0, %1;" : "=f"(y) : "f"(x)); return y; }
UNARY(root, "sqrt.approx.ftz.f32")
UNARY(reciprocal, "rcp.approx.ftz.f32")
UNARY(inverse_root, "rsqrt.approx.ftz.f32")
UNARY(up, "cvt.rpi.ftz.f32.f32")
UNARY(down, "cvt.rmi.ftz.f32.f32")
UNARY(magnitude, "abs.ftz.f32")
FN float quotient(float a, float b) { float y; asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }
FN float over(float a, float b) { return a * reciprocal(b); }  // the same for 2^-126 <= |b| <= 2^126: div.full is (a s) rcp(b s) with s = 1 there
FN float quotient_plus(float a, float b, float c) {  // a / b + c where ptxas fuses the last product of div.full with the sum
    float s = fabsf(b) > 0x1p126f ? 0.25f : fabsf(b) < 0x1p-126f ? 0x1p24f : 1.f, r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(b * s));
    return fmaf(a * s, r, c);
}
FN float fmaz(float a, float b, float c) { float y; asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(y) : "f"(a), "f"(b), "f"(c)); return y; }
FN float mulz(float a, float b) { float y; asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }

FN float3 vec(const float *a) { return {a[0], a[1], a[2]}; }
FN float3 operator*(float3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
FN float3 operator-(float3 a, float3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
FN float3 along(float s, float3 d, float3 a) { return {fmaf(s, d.x, a.x), fmaf(s, d.y, a.y), fmaf(s, d.z, a.z)}; }
FN float dot(float3 a, float3 b) { return fmaf(a.z, b.z, fmaf(a.x, b.x, a.y * b.y)); }
FN float3 cross(float3 a, float3 b) { return {fmaf(a.y, b.z, -(a.z * b.y)), fmaf(a.z, b.x, -(a.x * b.z)), fmaf(a.x, b.y, -(a.y * b.x))}; }
FN float3 normalize(float3 a) { return a * reciprocal(root(dot(a, a))); }  // 1 / x is rcp(x) for a root x: 0, inf, NaN or from 1e-19 to 2e19
FN float3 across(float3 a, float3 b) { float3 c = cross(a, b); return c * reciprocal(root(fmaf(c.z, c.z, fmaf(c.y, c.y, c.x * c.x)))); }  // normalized; the squares are summed in another order here

constexpr int NO_HIT = 1, BULK_ABSORB = 2, SURFACE_DETECT = 4, SURFACE_ABSORB = 8, RAYLEIGH = 16, DIFFUSE = 32, SPECULAR = 64, SURFACE_REEMIT = 128, TRANSMIT = 256, BULK_REEMIT = 512,
              NAN_ABORT = 1 << 31, TERMINAL = 15 | 1 << 29 | 1 << 31;

struct Photon {
    float3 p, d, e;   // position, direction, polarization
    float t, wl;
    uint32_t i;       // number in the call
    int steps, flags;
    int last;         // triangle it was at last, -1 none, -2 wire, -3 - w: wire w, which it left outwards
    int medium;       // that it is in, -1 unknown (KNOWN_MEDIUM)
    int cell;         // where geometry.h (leaves) holds, -1 none
    bool unwired;     // its ray is known to meet no wire
    int row;          // of its wavelength in Scene::media and surfaces, -1: none, the tables are read. If there is one row, row_of says it
};

// ---- random numbers: Philox4x32-10 keyed by the seed; counter = photon number, steps done, block
struct Key { uint32_t k[10]; uint64_t first; };  // seed + round * 0x9E3779B9; number of the call's first photon
FN uint64_t wide(uint32_t a, uint32_t b) { uint64_t y; asm("mul.wide.u32 %0, %1, %2;" : "=l"(y) : "r"(a), "r"(b)); return y; }  // one instruction; the compiler makes four of (uint64_t)a * b
FN uint4 philox(const Key &K, uint64_t id, uint32_t c2, uint32_t c3) {
    uint32_t c0 = (uint32_t)id, c1 = (uint32_t)(id >> 32), k1 = 0;
    for (int i = 0; i < 10; i++) {
        uint64_t b = wide(c2, 0xCD9E8D57u), a = wide(c0, 0xD2511F53u);
        c0 = (uint32_t)(b >> 32) ^ c1 ^ K.k[i]; c2 = (uint32_t)(a >> 32) ^ c3 ^ k1; c1 = (uint32_t)b; c3 = (uint32_t)a;
        k1 += 0xBB67AE85u;
    }
    return {c0, c1, c2, c3};
}
FN float uniform(uint32_t w) { return __uint_as_float(w >> 9 | 0x3f800000) - (1.f - 0x1p-24f); }  // (w >> 9) 2^-23 + 2^-24, exactly
enum Block { TRANSPORT, SURFACE, WLS, WLS_DIR, REEMIT, REEMIT_DIR, DIFFUSE_POL, DIFFUSE_TRIAL = 8 };

// ---- functions
constexpr float TWO_PI = 6.28318548f;
FN void sincos_(float a, float &s, float &c) {  // libdevice's sinf and cosf for |a| < 105615
    float j = a * 0.636619747f + 12582912.f, n = j - 12582912.f;  // 1.5 x 2^23: rounds to the nearest integer, whose last bits are those of j
    int q = __float_as_int(j);
    float t = fmaz(n, __int_as_float(0xBFC90FDA), a); t = fmaz(n, __int_as_float(0xB3A22168), t); t = fmaz(n, __int_as_float(0xA7C234C5), t);
    float x = mulz(t, t), u = fmaz(x, t, 0.f);
    float ps = fmaz(__int_as_float(0xB94D4153), x, __int_as_float(0x3C0885E4)); ps = fmaz(ps, x, __int_as_float(0xBE2AAAA8));
    float pc = fmaz(__int_as_float(0x37CBAC00), x, __int_as_float(0xBAB607ED)); pc = fmaz(pc, x, __int_as_float(0x3D2AAABB)); pc = fmaz(pc, x, __int_as_float(0xBEFFFFFF));
    float rs = fmaz(ps, u, t), rc = fmaz(pc, x, 1.f);
    s = q & 1 ? rc : rs; c = q & 1 ? rs : rc;
    if (q & 2) s = fmaz(s, -1.f, 0.f);
    if (q + 1 & 2) c = fmaz(c, -1.f, 0.f);
}
FN float cos_third(float a) {  // cosf((a - 2 pi) / 3) for 0 <= a <= pi: always the quadrant n = -1 of sincos_
    float t = (a + -TWO_PI) * 0x1.555556p-2f;
    t = fmaz(-1.f, __int_as_float(0xBFC90FDA), t); t = fmaz(-1.f, __int_as_float(0xB3A22168), t); t = fmaz(-1.f, __int_as_float(0xA7C234C5), t);
    float x = mulz(t, t), u = fmaz(x, t, 0.f), ps = fmaz(__int_as_float(0xB94D4153), x, __int_as_float(0x3C0885E4));
    return fmaz(fmaz(ps, x, __int_as_float(0xBE2AAAA8)), u, t);
}
FN float log_(float u) {  // libdevice's logf for a normal u
    int ix = __float_as_int(u), e = ix - 1059760811 & 0xff800000;
    float f = __int_as_float(ix - e) - 1.f, i = fmaz((float)e, 0x1p-23f, 0.f), p = fmaz(__int_as_float(0xBE055027), f, __int_as_float(0x3E1039F6));
    p = fmaz(p, f, __int_as_float(0xBDF8CDCC)); p = fmaz(p, f, __int_as_float(0x3E0F2955)); p = fmaz(p, f, __int_as_float(0xBE2AD8B9)); p = fmaz(p, f, __int_as_float(0x3E4CED0B));
    p = fmaz(p, f, __int_as_float(0xBE7FFF22)); p = fmaz(p, f, __int_as_float(0x3EAAAA78)); p = fmaz(p, f, -0.5f);
    return fmaz(i, __int_as_float(0x3F317218), fmaz(f * p, f, f));
}
FN float acos_(float x) {  // libdevice's acosf
    float a = magnitude(x);
    bool far = a > 0.57f;
    float y = far ? root((1.f - a) * 0.5f) : a, z = y * y;
    float r = fmaz(fmaz(fmaz(fmaz(0.0517513789f, z, 0.018166976f), z, 0.0467568599f), z, 0.0748465732f), z, 0.166670144f);
    r = fmaz(z * r, y, y);
    r = far ? r + r : 1.57079637f - r;
    return x < 0.f ? 3.14159274f - r : r;
}
#include "changes.h"
FN float3 sphere(uint32_t w_theta, uint32_t w_z) {
    float s, c, u = fmaf(uniform(w_z), 2.f, -1.f), r = root(fmaf(-u, u, 1.f));
    sincos_turn(w_theta, s, c);
    return {r * c, r * s, u};
}

// ---- tables versus wavelength
struct Bin { int j; float dx; bool below, above; };
FN Bin bin(const Scene &S, float x) {
    Bin b;
    b.above = x > fmaf(S.dwl, NW - 1.f, S.wl0); b.below = x < S.wl0;
    b.j = b.above ? NW - 2 : min(max((int)quotient(x - S.wl0, S.dwl), 0), NW - 2);
    b.dx = x - fmaf((float)b.j, S.dwl, S.wl0);
    return b;
}
FN float look(const Scene &S, const float *table, int row, const Bin &b) {
    const float *a = table + row * NW + b.j;
    float left = a[0], right = a[1];
    return b.above ? right : b.below ? left : quotient_plus((right - left) * b.dx, S.dwl, left);
}
FN Medium medium_from_tables(const Scene &S, int m, float wl) {
    Bin b = bin(S, wl);
    float n = look(S, S.index, m, b), v = SPEEDS ? look(S, S.speed, m, b) : NAN;  // NaN: the material has no speed of its own
    return {n, look(S, S.absorption, m, b), look(S, S.scattering, m, b), reciprocal(v == v ? v : quotient(299.792458f, n))};
}
FN Surface surface_from_tables(const Scene &S, int s, float wl) {
    Bin b = bin(S, wl);
    return {look(S, S.s_absorb, s, b), look(S, S.s_detect, s, b), look(S, S.s_diffuse, s, b), look(S, S.s_specular, s, b)};
}
FN int row_of(const Scene &S, const Photon &p) { return ROWS > 1 ? p.row : p.wl == S.shifted[0] ? 0 : -1; }  // a register less if there is one row
FN Medium medium(const Scene &S, int m, const Photon &p) { int r = row_of(S, p); return r >= 0 ? S.media[r * MEDIA + m] : medium_from_tables(S, m, p.wl); }
FN Surface surface(const Scene &S, int s, const Photon &p) { int r = row_of(S, p); return r >= 0 ? S.surfaces[r * SURFACES + s] : surface_from_tables(S, s, p.wl); }
FN int row_of(const Scene &S, float wl) { return wl >= S.shifted[0] && wl <= S.shifted[1] ? ROWS - 1 : -1; }  // of light that was not made by a source
FN float sample_cdf(const float *cdf, int n, float u, float start, float step, bool fused) {
    int lo = 0, hi = n - 1;
    while (lo < hi - 1) { int half = lo + hi >> 1; float v = cdf[half]; if (u < v) hi = half; else if (u >= v) lo = half; else break; }
    float left = cdf[lo], width = cdf[hi] - left, base = fmaf((float)lo, step, start);
    return fused ? quotient_plus((u - left) * step, width, base) : base + quotient((u - left) * step, width);
}

// ---- bulk
FN float3 turned(float3 a, float st, float ct, float sp, float cp) {  // the direction at angles theta, phi from a
    float s = root(fmaf(-a.z, a.z, 1.f));
    bool pole = s != s || s < 0.00001f;
    float r = reciprocal(s), ca = pole ? 1.f : a.x * r, sa = pole ? 0.f : a.y * r, zc = a.z * cp;
    return {fmaf(a.x, ct, st * fmaf(zc, ca, -(sp * sa))), fmaf(a.y, ct, st * fmaf(zc, sa, sp * ca)), fmaf(a.z, ct, -(st * cp * s))};
}
FN void rayleigh(Photon &p, uint32_t w_cos, uint32_t w_phi) {
    float c = dipole_cosine(w_cos), st, ct, sp, cp;
    sincos_of(c, st, ct);
    sincos_turn(w_phi, sp, cp);
    float3 a = p.e, d = turned(a, st, ct, sp, cp);
    p.e = normalize(1.f - fabsf(c) < 1e-6f ? turned(a, 1.f, -4.37113883e-08f, sp, cp) : along(-c, d, a));
    p.d = normalize(d);
}
FN bool reemit(Photon &p, const Scene &S, const Key &K, int m, float absorption) {  // after an absorption: does one of the medium's components re-emit?
    int first = S.c_offset[m], n = S.c_offset[m + 1] - first;
    if (n <= 0) return false;
    Bin b = bin(S, p.wl);
    uint64_t id = K.first + p.i;
    uint4 w = philox(K, id, p.steps, REEMIT);
    float u = uniform(w.x), sum = 0;
    int c = first;
    for (int k = 0; k < n; k++) {
        sum = quotient_plus(absorption, look(S, S.c_absorption, first + k, b), sum);
        c = first + k;
        if (u < sum) break;
    }
    if (!(uniform(w.y) < look(S, S.c_prob, c, b))) return false;
    p.wl = sample_cdf(S.c_wavelength + c * NW, NW, uniform(w.z), S.wl0, S.dwl, FUSE_REEMIT_WL);
    p.row = row_of(S, p.wl);
    p.t += sample_cdf(S.c_time + (int64_t)c * NT, NT, uniform(w.w), S.time0, S.dtime, FUSE_REEMIT_TIME);
    w = philox(K, id, p.steps, REEMIT_DIR);
    p.d = sphere(w.x, w.y);
    p.e = across(sphere(w.z, w.w), p.d);
    return true;
}

// ---- surfaces and interfaces, n = unit normal on the photon's side
FN float3 mirrored(float3 a, float3 n) { float s = dot(a, n); s = s + s; return {fmaf(-n.x, s, a.x), fmaf(-n.y, s, a.y), fmaf(-n.z, s, a.z)}; }
FN void scatter_diffusely(Photon &p, const Key &K, float3 n) {
    uint64_t id = K.first + p.i;
    for (int trial = 0;; trial++) {
        uint4 w = philox(K, id, p.steps, DIFFUSE_TRIAL + trial);
        float s, c, z = fmaf(uniform(w.y), 2.f, -1.f), r = root(fmaf(-z, z, 1.f));
        sincos_turn(w.x, s, c);
        float3 d{r * c, r * s, z};
        float up = dot(d, n);
        if (up < 0.f) { d = {0.f - d.x, fmaf(-r, s, 0.f), 0.f - z}; up = 0.f - up; }
        p.d = d;
        if (uniform(w.z) < up) break;
    }
    uint4 w = philox(K, id, p.steps, DIFFUSE_POL);
    p.e = across(sphere(w.x, w.y), p.d);
    p.flags |= DIFFUSE;
}
FN void refract(Photon &p, float3 n, float n1, float n2, uint32_t w_pol, uint32_t w_reflect) {
    float dn = dot(p.d, n), ci = fminf(fmaxf(0.f - dn, 0.f), 1.f);
    float eta = quotient(n1, n2), eta2 = eta * eta, sin2 = fmaxf(fmaf(-ci, ci, 1.f), 0.f);
    bool total = sin2 * eta2 > 1.f;
    float ct = root(fmaxf(fmaf(-sin2, eta2, 1.f), 0.f)), a = n2 * ct, b = n1 * ct;
    float ds = fabsf(fmaf(n1, ci, a)), dp = fabsf(fmaf(n2, ci, b));
    float rs = ds > 1e-20f ? quotient(fmaf(n1, ci, -a), fmaxf(ds, 1e-20f)) : 0.f, rp = dp > 1e-20f ? quotient(fmaf(n2, ci, -b), fmaxf(dp, 1e-20f)) : 0.f;
    float3 s = cross(p.d, n);
    float norm2 = dot(s, s);
    s = norm2 < 1e-12f ? p.e : s * inverse_root(fmaxf(norm2, 1e-20f));  // at normal incidence, the polarization
    float es = dot(p.e, s);
    bool polar = uniform(w_pol) < fminf(fmaxf(es * es, 0.f), 1.f);  // perpendicular to the plane of incidence
    if (total || uniform(w_reflect) < (polar ? rs * rs : rp * rp)) {
        float twice = dn + dn;
        p.d = {fmaf(-n.x, twice, p.d.x), fmaf(-n.y, twice, p.d.y), fmaf(-n.z, twice, p.d.z)};
        p.flags |= SPECULAR;
    } else {
        float k = fmaf(ci, eta, -ct);
        p.d = {fmaf(p.d.x, eta, n.x * k), fmaf(p.d.y, eta, n.y * k), fmaf(p.d.z, eta, n.z * k)};
    }
    if (polar) p.e = s;
    else { float3 q = cross(s, p.d); p.e = q * inverse_root(fmaxf(dot(q, q), 1e-20f)); }
}
// At surface s with these values at the photon's wavelength; true: the photon passes on to the interface.
FN bool meet(Photon &p, const Scene &S, const Key &K, int s, Surface values, float3 n, uint4 w) {
    auto [absorb, detect, diffuse, specular] = values;
    float u = uniform(w.x);
#if HAS_WLS
    if (S.s_model[s] == 2) {
        uint64_t id = K.first + p.i;
        uint4 v = philox(K, id, p.steps, WLS);
        if (u < absorb) {
            if (!(uniform(w.y) < look(S, S.s_reemit, s, bin(S, p.wl)))) { p.flags |= SURFACE_ABSORB; return false; }
            p.wl = sample_cdf(S.s_cdf + s * NW, NW, uniform(v.y), S.wl0, S.dwl, FUSE_WLS_WL);
            p.row = row_of(S, p.wl);
            v = philox(K, id, p.steps, WLS_DIR);
            p.d = sphere(v.x, v.y);
            p.e = across(sphere(v.z, v.w), p.d);
            p.flags |= SURFACE_REEMIT;
            return false;
        }
        if (!(u < absorb + specular + diffuse)) { p.flags |= TRANSMIT; return true; }
        if (!(uniform(v.x) * (specular + diffuse) < specular)) { scatter_diffusely(p, K, n); return false; }
        p.d = mirrored(p.d, n); p.e = mirrored(p.e, n); p.flags |= SPECULAR;
        return false;
    }
#endif
    if (S.s_model[s] != 0) return false;
    if (u < absorb) { p.flags |= SURFACE_ABSORB; return false; }
    float sum = absorb + detect;
    if (u < sum) { p.flags |= SURFACE_DETECT; return false; }
    sum += diffuse;
    if (u < sum) { scatter_diffusely(p, K, n); return false; }
    if (!(u < sum + specular)) return true;
    p.d = mirrored(p.d, n); p.e = mirrored(p.e, n); p.flags |= SPECULAR;
    return false;
}
