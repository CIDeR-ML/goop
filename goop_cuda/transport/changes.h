// The switches of the transport: the places where it may leave TriChroma's bits, each behind its own macro. 0: TriChroma's way, bit for bit; 1: the change. KNOWN_MEDIUM is in transport.cu and geometry.h.
// Pure functions of numbers, without a scene.
// Included by physics.h after uniform, sincos_, log_ and acos_; compiled with -fmad=false like all of the transport.
#pragma once

// ---- FAST_FUNCTIONS: the GPU's own sine, cosine and logarithm instead of a software library's
#if FAST_FUNCTIONS
FN float log_uniform(uint32_t w) {  // ln((w + 1/2) / 2^32). The GPU's logarithm is wrong by up to 2e-7 near 1, more than many absorptions in argon need: there the series in 1 - u, which the word gives exactly
    bool near = w >= 0xfe000000u;
    float x = fmaf((float)(near ? ~w : w), 0x1p-32f, 0x1p-33f);
    return near ? fmaf(x, -0.5f * x, -x) : 0.69314718f * __log2f(x);
}
FN float least_path(uint32_t w) { return (float)~w * 0x1p-32f; }  // 1 - u: -log_uniform is never less (tried for all words)
FN void sincos_turn(uint32_t w, float &s, float &c) { float a = (float)((int)w >> 7) * (0x1p-25f * TWO_PI); s = __sinf(a); c = __cosf(a); }  // the angle 2 pi w / 2^32, in [-pi, pi)
FN float dipole_cosine(uint32_t w) { float c = __cosf((acos_(fmaf(uniform(w), -2.f, 1.f)) + -TWO_PI) * 0x1.555556p-2f); return fminf(fmaxf(c + c, -1.f), 1.f); }
FN void sincos_of(float cosine, float &s, float &c) { s = root(fmaf(-cosine, cosine, 1.f)); c = cosine; }
#else
FN float log_uniform(uint32_t w) { return log_(uniform(w)); }
FN float least_path(uint32_t) { return 5e-8f; }  // 23 bits give none below 2^-24
FN void sincos_turn(uint32_t w, float &s, float &c) { sincos_(uniform(w) * TWO_PI, s, c); }
FN float dipole_cosine(uint32_t w) {  // of the density 3/4 (1 - c^2): the root of (2 + 3 c - c^3) / 4 = u
    float c = cos_third(acos_(fmaf(uniform(w), -2.f, 1.f)));
    return fminf(fmaxf(c + c, -1.f), 1.f);
}
FN void sincos_of(float cosine, float &s, float &c) { sincos_(acos_(cosine), s, c); }
#endif

// How far to the next absorption or scattering, and which of the two. Not a change; a function of its own because KNOWN_MEDIUM (transport.cu) needs it before the search.
struct Path { float length; bool absorbed; };
FN Path free_path(float absorption, float scattering, uint32_t x, uint32_t y) {
    float a = (0.f - absorption) * log_uniform(x), s = (0.f - scattering) * log_uniform(y);
    return {a <= s ? a : s, a <= s};
}

// ---- SURFACE_NUMBERS: a photon that reaches a surface has not used the step's numbers z and w, which are for a scattering
// at_surface: x and y for the surface, z and w for the interface where there is no surface. past_surface: z and w for a photon that a surface let through.
#if SURFACE_NUMBERS
template <class Block> FN uint4 at_surface(uint4 w, Block) { return {w.z, w.w, w.z, w.w}; }
template <class Block> FN uint4 past_surface(uint4, Block block) { return block(); }  // the surface has used both
#else
template <class Block> FN uint4 at_surface(uint4, Block block) { return block(); }
template <class Block> FN uint4 past_surface(uint4 w, Block) { return w; }
#endif
