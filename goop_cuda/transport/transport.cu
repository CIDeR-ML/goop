// Photon transport with TriChroma's bits, but for the changes that are switched on (changes.h, KNOWN_MEDIUM), as a wavefront: kernels over compact queues of photon states, started in turn until no photon is left.
//   VOID    the step of a photon for which no search can matter but that of the nearest box: over 80% of all steps
//   OPEN    the full step beside the wires, if no instance of a mesh is near
//   NEAR    the full step near instances, if their triangles turn out not to matter
//   search  the nearest triangle, for all others
//   MESH    their full step
// VOID, OPEN and NEAR hand on a photon unchanged when its step is not of their kind, and keep it as long as its steps are. A thread whose photon has left takes the next one from the queue, so warps stay full.
// A photon's result depends on its state and its number alone, never on this schedule: `finish` too sends a photon that is due in VOID through free_step, whose rules differ in one point from the full step's. What allows to skip a search, whatever the rounding, is said at in_void, leaves, covered, clear, Search and passes in geometry.h.
// A photon's wavelength matters only through the constants of the media and surfaces: those of the sources' wavelengths and of shifted light are tabulated once (rows: scene.h), any other's are read from the tables.
#include <immintrin.h>
#include "geometry.h"

enum Kind { VOID, OPEN, NEAR, MESH, DEAD, HIT, WAITS };
struct Queue { float4 *a, *b, *c; int *last; float *wl; };  // save and load say what; wl only if there are several wavelengths
using Count = unsigned long long;
struct Round { Count count[4], take[5]; uint32_t base, fresh; };  // 64 bits, or the compiler adds a sum over the warp to every atomic operation
struct Shared { Count next, hits, astray, ahead; Round round[2]; };  // astray, ahead: see act
struct Run {
    Queue queue[2][4];                                             // for the round now and the next
    float4 *ray[2];                                                // of the photons in MESH: before the search {largest t, the only instance or -2}, then {t, slot, instance or -1, tie}
    Shared *shared;
    const float3 *source; const uint32_t *first, *coarse; int shift;  // photons first[i] .. first[i + 1] - 1 start at source[i]; coarse[k]: the source of photon k << shift
    float *flight; int *channel, *origin; float *wave;             // hits
    float4 *state;                                                 // given photons, 4 per photon, numbered from `made` on, after those of the sources
    bool ends;                                                     // the photons are all given, and their ends are wanted in `state`; else hits
    int sources;
    uint32_t made, total, capacity, max_hits;
    int max_steps;
    Key key;
    float wavelength;                                              // of the photons from the sources, if it is one
};

constexpr bool SHIFTS = HAS_WLS || HAS_REEMIT;
constexpr bool WAVES = SHIFTS || ROWS > 1;
constexpr bool DIES = ROWS > 1 && !HAS_REEMIT;  // free_step ends absorbed photons itself. In argon of one wavelength practically none is absorbed, and this would cost 2% of the time
constexpr int bits(int n) { return n ? 1 + bits(n / 2) : 0; }
constexpr int ROW_BITS = ROWS > 1 ? bits(ROWS) : 0, MEDIUM_BITS = KNOWN_MEDIUM ? bits(MEDIA) : 0;  // the row and the medium share a word with the steps
extern "C" int most_steps() { return 1 << 27 - ROW_BITS - MEDIUM_BITS; }
FN void save(const Queue &q, const Run &R, uint32_t i, const Photon &p) {
    q.a[i] = {p.p.x, p.p.y, p.p.z, p.t};
    q.b[i] = {p.d.x, p.d.y, p.d.z, __uint_as_float(p.i)};
    q.c[i] = {p.e.x, p.e.y, p.e.z, __int_as_float(((p.steps << ROW_BITS | (ROWS > 1 ? p.row + 1 : 0)) << MEDIUM_BITS | (KNOWN_MEDIUM ? p.medium + 1 : 0)) << 4 | p.unwired << 3 | p.cell & 7)};
    q.last[i] = p.last;
    if (WAVES) q.wl[i] = p.wl;
    if (R.ends) R.state[4 * p.i + 2].w = __int_as_float(p.flags);  // the history
}
FN Photon load(const Queue &q, const Run &R, uint32_t i) {
    float4 a = q.a[i], b = q.b[i], c = q.c[i];
    uint32_t id = __float_as_uint(b.w);
    int more = __float_as_int(c.w);
    return {{a.x, a.y, a.z}, {b.x, b.y, b.z}, {c.x, c.y, c.z}, a.w, WAVES ? q.wl[i] : id >= R.made ? R.state[4 * (id - R.made) + 1].w : R.wavelength, id, more >> 4 + MEDIUM_BITS + ROW_BITS, R.ends ? __float_as_int(R.state[4 * id + 2].w) : 0,
            q.last[i], KNOWN_MEDIUM ? (more >> 4 & (1 << MEDIUM_BITS) - 1) - 1 : -1, more << 29 >> 29, (more & 8) != 0, (more >> 4 + MEDIUM_BITS & (1 << ROW_BITS) - 1) - 1};
}

FN uint32_t source_of(const Run &R, uint32_t i) {
    uint32_t k = i >> R.shift, lo = R.coarse[k], hi = R.coarse[k + 1] + 1;
    while (hi - lo > 1) { uint32_t mid = (lo + hi) / 2; if (R.first[mid] <= i) lo = mid; else hi = mid; }
    return lo;
}
FN Photon make(const Scene &S, const Run &R, uint32_t i) {  // isotropic, randomly polarized; draws of a step that no photon reaches
    uint4 w = philox(R.key, R.key.first + i, ~0u, 0);
    float3 d = sphere(w.x, w.y), e;
    float s, c, up = copysignf(1.f, d.z), a = -1.f / (up + d.z), b = d.x * d.y * a;
    sincos_turn(w.z, s, c);
    e = float3{1.f + up * d.x * d.x * a, up * b, -up * d.x} * c;       // two unit vectors normal to d (Duff et al., JCGT 6-1, 2017)
    e = along(s, {b, up + d.y * d.y * a, -d.y}, e);
    int row = SOURCES > 1 ? __umulhi(w.w, SOURCES) : 0;
    return {R.source[source_of(R, i)], d, e, 0.f, SOURCES > 1 ? S.wavelengths[row] : R.wavelength, i, 0, 0, -1, -1, -1, false, row};
}
FN int place(const Scene &S, const Photon &p) { return !NCELL || p.cell < 0 ? NEAR : row_of(S, p) >= 0 && in_zone(S, p.p) ? VOID : OPEN; }
FN Medium of_cell(const Scene &S, const Photon &p) { return S.media[(ROWS > 1 ? p.row : 0) * MEDIA + CELL(p.cell, here)]; }  // the constants for a photon in VOID, where each has a row
FN void locate(Photon &p, const Scene &S) {  // what the state holds besides the photon itself
    if (p.last < 0 && unit(p.d)) p.cell = cell_of(S, p.p);
    if (KNOWN_MEDIUM && p.cell >= 0 && in_void(S, p.p)) p.medium = S.cell[p.cell].here;  // in the rest of the cell there are solids
}
FN int start(Photon &p, const Scene &S, const Run &R, uint32_t i) {
    if (i >= R.made) {
        const float4 *s = R.state + 4 * (i - R.made);
        float4 a = s[0], b = s[1], c = s[2], d = s[3];
        int row = __float_as_int(d.y);  // of the sources, if it is one of theirs
        p = {{a.x, a.y, a.z}, {b.x, b.y, b.z}, {c.x, c.y, c.z}, a.w, b.w, i, 0, __float_as_int(c.w), max(__float_as_int(d.x), -2), -1, -1, false, row >= 0 ? row : row_of(S, b.w)};  // below -2 `last` says which wire, here alone
        if (p.flags & TERMINAL) { R.state[4 * (i - R.made) + 3].y = 0.f; return DEAD; }  // 0 steps
    } else p = make(S, R, i);
    p.d = normalize(p.d); p.e = normalize(p.e);
    locate(p, S);
    return place(S, p);
}
FN int next(Photon &p, const Scene &S, const Run &R) {  // after a step
    p.steps++;
    if (!(p.flags & TERMINAL) && p.steps < R.max_steps) return place(S, p);
    if (R.ends) {
        float4 *s = R.state + 4 * p.i;
        s[0] = {p.p.x, p.p.y, p.p.z, p.t}; s[1] = {p.d.x, p.d.y, p.d.z, p.wl};
        s[2] = {p.e.x, p.e.y, p.e.z, __int_as_float(p.flags)}; s[3] = {__int_as_float(max(p.last, -2)), __int_as_float(p.steps), __int_as_float(KNOWN_MEDIUM ? p.medium : -1), 0};
    }
    if (!(p.flags & SURFACE_DETECT) || p.last < 0) return DEAD;
    int lo = 0, hi = S.nsolids;
    while (hi - lo > 1) { int mid = (lo + hi) / 2; if (S.offsets[mid] <= p.last) lo = mid; else hi = mid; }
    p.last = S.channels[lo];
    return p.last >= 0 ? HIT : DEAD;
}
FN void hit(const Photon &p, const Run &R, uint32_t i) {
    if (i < R.max_hits) { R.flight[i] = p.t; R.channel[i] = p.last; R.origin[i] = p.i < R.made ? source_of(R, p.i) : R.sources + (p.i - R.made); R.wave[i] = p.wl; }
}

struct Side { float3 N, n; int here, there; };  // unit normal, the same on the photon's side, the media on this side and behind
FN Side side(const Hit &h, float3 d) {
    float length = root(dot(h.n, h.n)), il = length > 0.f ? quotient(1.f, length) : 0.f;
    float3 N = h.n * il;
    if (fmaf(0.f - d.z, N.z, fmaf(0.f - d.x, N.x, (0.f - d.y) * N.y)) > 0.f) return {N, N, h.outer, h.inner};
    return {N, {fmaf(-h.n.x, il, 0.f), fmaf(-h.n.y, il, 0.f), 0.f - N.z}, h.inner, h.outer};
}
// The step of a photon in the zone (geometry.h) if no search can matter to it, else the stage that takes it and nothing done but `unwired`; WAITS and nothing done if it takes `clear` and that is not `all`owed.
// One way through: a thread that returned early would make the others do the rest in groups, one after the other.
// M: the constants of the cell's medium in the photon's row. With one row they are operands in constant memory, which cost nothing.
#define HERE(field) (ROWS > 1 ? M.field : CELL(cell, medium.field))
FN int free_step(Photon &p, Medium &M, const Scene &S, const Run &R, bool all) {
    const int cell = p.cell;
    float3 inv{reciprocal(p.d.x), reciprocal(p.d.y), reciprocal(p.d.z)}, t = to_walls(S, cell, p.p, p.d, inv);
    float T = fminf(fminf(t.x, t.y), t.z);
    uint4 w = philox(R.key, R.key.first + p.i, p.steps, TRANSPORT);
    float ds = (0.f - HERE(scattering)) * log_uniform(w.y), da = INFINITY;
    bool scattered = ds <= T;
    float travel = scattered ? ds : T;
    auto absorbs = [&] { if (!(travel < least_path(w.x) * HERE(absorption))) da = (0.f - HERE(absorption)) * log_uniform(w.x); return da <= travel; };
    bool absorbed = DIES && absorbs(), stops = scattered | absorbed;
    if (absorbed) travel = ds = da;
    // A path that meets nothing is in the cell's medium. With KNOWN_MEDIUM that is all it takes; TriChroma sees the medium at the wall, if nothing hides it.
    float3 q = along(travel, p.d, p.p), e = stops && !KNOWN_MEDIUM ? along(T, p.d, p.p) : q;
    int a = stops ? 3 : t.x == T ? 0 : t.y == T ? 1 : 2, to = VOID;
    if (!((T > 2e-6f) & in_cell(S, cell, q, a))) to = OPEN;
    if (!DIES && absorbs()) to = OPEN;
    if (OPEN_AXES && to == VOID && !(cell_in_void(S, p.p) & cell_in_void(S, e))) {
        int c = all ? clear(S, p.p, p.d, inv, KNOWN_MEDIUM ? travel : T, ds) : CLEAR;
        if (c != CLEAR) p.unwired = c == SHADED && (!KNOWN_MEDIUM || p.medium == CELL(cell, here)), to = c == WIRED ? OPEN : NEAR;  // no wire on the path in the cell's medium: says nothing if the full step takes another
        if (!all) to = WAITS;
    }
    if (together(to) != VOID) return to;
    int wall = 0;
    if (absorbed) { p.last = -1; p.flags |= BULK_ABSORB; }
    else if (scattered) { p.last = -1; rayleigh(p, w.z, w.w); p.flags |= RAYLEIGH; }
    else {
        bool low = pick(p.d, a) < 0.f;
        wall = 2 * a + !low;
        const Wall &W = S.cell[cell].side[wall];
        int surface = W.surface, triangle = W.triangle;
        if (surface == -2 || R.ends) { Hit h = on_face(S, {T, W.box, W.face, false}, q); surface = h.surface; triangle = h.triangle; }
        float inwards = low ? 1.f : -1.f;
        if ((t.x == T) + (t.y == T) + (t.z == T) != 1 || surface < 0 ||
            meet(p, S, R.key, surface, S.surfaces[(ROWS > 1 ? p.row : 0) * SURFACES + surface], {a == 0 ? inwards : 0.f, a == 1 ? inwards : 0.f, a == 2 ? inwards : 0.f}, at_surface(w, [&] { return philox(R.key, R.key.first + p.i, p.steps, SURFACE); }))) to = OPEN;
        else p.last = triangle;
    }
    if (together(to) != VOID) return to;
    p.t = FUSE_TIME ? fmaf(travel, HERE(slowness), p.t) : p.t + travel * HERE(slowness);
    p.p = q;
    p.medium = CELL(cell, here);
    if (!stops && !stands(S, cell, wall, q, p.d)) p.cell = p.medium = -1;  // a wavelength shifter can send it out
    if (p.flags & TERMINAL || p.steps + 1 >= R.max_steps) return next(p, S, R);
    if (HAS_WLS && p.flags & SURFACE_REEMIT) M = S.media[max(p.row, 0) * MEDIA + CELL(cell, here)];
    p.steps++;
    return place(S, p);
}

// The full step, in parts. First the face of a box, of which only t is looked at yet.
struct Ray { float3 inv; Face box; int wall; Hit h; bool walled, broken; int here; Medium M; uint4 w; Path path; };  // here: the medium, if that is known; M, w, path go with it
FN void enter(const Photon &p, const Scene &S, const Run &R, Ray &r, int medium_here) {
    if (r.here < 0) r.w = philox(R.key, R.key.first + p.i, p.steps, TRANSPORT);
    r.here = medium_here; r.M = medium(S, medium_here, p);
    r.path = free_path(r.M.absorption, r.M.scattering, r.w.x, r.w.y);
}
// Counts photon i, but once, however often it goes astray. Two whose bits coincide count as one: too few rather than too many.
constexpr uint32_t SEEN = 1 << 20;
static __device__ uint32_t seen[2][SEEN / 32];  // a bit for each photon in Shared::astray, and in Shared::ahead
FN void count_once(Count &count, uint32_t *bits, uint32_t i) { if (!(atomicOr(&bits[i % SEEN / 32], 1u << i % 32) >> i % 32 & 1)) atomicAdd(&count, (Count)1); }
// One photon in LOOKS_ON looks beyond the end of its path: whether the surface there agrees with the medium that it remembers. Its result is that of the others.
FN bool looks_on(const Photon &p) { return KNOWN_MEDIUM && p.i % LOOKS_ON == 0; }
// A surface matters up to the end of the path, if that is known. Not if it ends outside of the detector: there a ray may meet nothing at all, which only the search can tell.
FN float matters(const Photon &p, const Scene &S, const Ray &r) { return r.here >= 0 && !outside(S, along(r.path.length, p.d, p.p)) ? r.path.length : INFINITY; }
FN void look(const Photon &p, const Scene &S, const Run &R, Ray &r) {
    float check = p.d.x * p.d.y * p.d.z * p.p.x * p.p.y * p.p.z;
    r.broken = check != check;
    r.inv = finite_inverse(p.d);
    float T;
    r.walled = p.cell >= 0 && leaves(S, p.cell, p.p, p.d, r.inv, T, r.wall);
    if (r.walled) { const Wall &W = S.cell[p.cell].side[r.wall]; r.box = {T, W.box, W.face, W.out != 0}; } else r.box = nearest_face(S, p.p, p.d, r.inv, p.last);
    r.here = -1;
#if KNOWN_MEDIUM
    if (p.medium >= 0) enter(p, S, R, r, p.medium);
    float end = looks_on(p) ? INFINITY : matters(p, S, r);
    if (r.box.t >= end) r.box.t = end, r.box.face = -1;
#endif
    r.h = Hit{r.box.t, r.box.face >= 0 ? -4 : -1};
}
FN void look_at_wires(const Photon &p, const Scene &S, Ray &r) {  // nearer than what r.h holds
    if (NWIRES == 0 || p.unwired) return;
    wires(S, p.p, p.d, p.last <= -3 ? -3 - p.last : -1, NFENCE && r.walled ? planes_met(S, p.p, p.d, r.inv, r.h.t) : ~0u >> 32 - NWIRES, r.h);
}
// Triangles matter up to this t; those a wire hides, by as much as rounding can be wrong
FN float bound(const Ray &r) { return r.h.triangle == -2 ? fminf(fmaf(r.h.t, WIDER, 1e-5f), r.box.t) : r.h.t; }
FN int settle(const Photon &p, const Scene &S, Ray &r, float4 best) {  // the nearest triangle, from the search -> its instance, -1 if not known
    int slot = __float_as_int(best.y), found = __float_as_int(best.z);
    bool sure = !HAS_SHELL && unit(p.d);
    if (r.broken || sure && (found < 0 || !(best.x < r.box.t))) return -1;
    if (sure && !__float_as_int(best.w) && certain(S, p.p, p.d, r.inv, best.x, found, slot, r.h)) return found;
    int node = first_instance(S, p.p, p.d, r.inv, r.h.t);
    if (node >= 0) meshes(S, p.p, p.d, r.inv, p.last, node, r.h);
    return -1;
}
FN int act(Photon &p, const Scene &S, const Run &R, Ray &r) {  // what happens to the photon -> its next stage; MESH and nothing done if that depends on a mesh (h.triangle -5)
    if (r.broken) { p.flags |= NO_HIT | NAN_ABORT; return next(p, S, R); }
    Hit h = r.h;
    bool box = h.triangle == -4;
    if (box) h = on_face(S, r.box, along(h.t, p.d, p.p));
    float end = looks_on(p) ? matters(p, S, r) : INFINITY;
    bool beyond = end < INFINITY && h.t >= end;
    bool ends = KNOWN_MEDIUM && h.triangle == -1 && h.t < INFINITY;  // the path, before any surface
    if (h.triangle == -1 && !ends && !beyond) { p.last = -1; p.flags |= NO_HIT; return next(p, S, R); }
    bool mesh = h.triangle == -5;  // a mesh from outside, not before h.t
    Side s = ends ? Side{{}, {}, r.here, 0} : mesh ? Side{{}, {}, S.cell[0].here, 0} : side(h, p.d);
    if (beyond) {
        if (h.triangle != -1 && s.here != r.here) count_once(R.shared->ahead, seen[1], p.i / LOOKS_ON);  // its path ended in the wrong medium
        h = Hit{end, -1}; s = {{}, {}, r.here, 0}; box = mesh = false;
    }
    int here = s.here;
    // The photon remembered another medium than this surface names. That does this one no harm, but others like it ended on the way, in the wrong medium: at least as many as would now with a second path.
    bool astray = KNOWN_MEDIUM && r.here >= 0 && here != r.here && free_path(r.M.absorption, r.M.scattering, r.w.z, r.w.w).length <= h.t;
    if (here != r.here) enter(p, S, R, r, here);  // the surface knows better

    const Medium M = r.M;
    uint4 w = r.w;
    bool stops = r.path.length <= h.t, absorbed = stops && r.path.absorbed, scattered = stops && !r.path.absorbed;
    if (mesh && !stops) return MESH;
    if (astray) count_once(R.shared->astray, seen[0], p.i);
#if KNOWN_MEDIUM
    // Nor is a medium remembered outside of the outermost solid. A wire does not say whether it is there.
    if (h.triangle != -2) p.medium = outermost(S, h.triangle) && dot(p.d, h.n) < 0.f ? -1 : here;
#endif
    p.last = -1;
    p.unwired = false;
    float travel = stops ? r.path.length : h.t;
    p.t = FUSE_TIME ? fmaf(travel, M.slowness, p.t) : p.t + travel * M.slowness;
    p.p = along(travel, p.d, p.p);
    if (absorbed) p.flags |= HAS_REEMIT && reemit(p, S, R.key, here, M.absorption) ? BULK_REEMIT : BULK_ABSORB;
    else if (scattered) { rayleigh(p, w.z, w.w); p.flags |= RAYLEIGH; }
    else {
        auto block = [&] { return philox(R.key, R.key.first + p.i, p.steps, SURFACE); };
        w = at_surface(w, block);
        bool passes = h.surface < 0;
        if (!passes && meet(p, S, R.key, h.surface, surface(S, h.surface, p), s.n, w)) { passes = true; w = past_surface(w, block); }
        if (together(passes)) refract(p, s.n, M.n, medium(S, s.there, p).n, w.z, w.w);
#if KNOWN_MEDIUM
        if (dot(p.d, s.n) < 0.f) p.medium = outermost(S, h.triangle) || h.triangle == -2 ? -1 : s.there;  // light that a wire lets through does not meet it again: TriChroma leaves it in the medium around
#endif
        p.last = h.triangle >= 0 ? h.triangle : dot(p.d, s.N) > 0.f ? -3 - h.wire : -2;
    }
    if (absorbed || scattered || !box) p.cell = unit(p.d) ? cell_of(S, p.p) : -1;
    else if (!(r.walled && in_cell(S, p.cell, p.p, r.wall >> 1) && stands(S, p.cell, r.wall, p.p, p.d))) p.cell = -1;
    int kind = next(p, S, R);
    return kind < MESH && !(absorbed || scattered || box) && h.triangle >= 0 ? MESH : kind;  // it is at a mesh
}
template <int STAGE> FN int step(Photon &p, const Scene &S, const Run &R, float4 &ray) {
    Ray r;
    look(p, S, R, r);
    int mine = STAGE == MESH ? settle(p, S, r, ray) : -1;
    look_at_wires(p, S, r);  // after the meshes, as TriChroma; or before, when they are not searched yet
    if (STAGE < MESH) p.unwired = r.h.triangle != -2;
    if (STAGE == OPEN && !r.broken && together(shaded(S, p.p, p.d, r.inv, reach(S, bound(r))) != 0)) return NEAR;
    if (STAGE == NEAR && !r.broken) {
        int only = together(near_instance(S, p.p, p.d, r.inv, reach(S, bound(r)), p.cell >= 0));
        ray = {bound(r), __int_as_float(only)};
        float before;
        int seen = together(only == -1 ? MISSED_IT : only >= 0 && p.cell >= 0 ? passes(S, only, p.p, p.d, ray.x, before) : UNKNOWN);
        if (seen == UNKNOWN || seen == ENTERS_IT && r.h.triangle == -2) return MESH;
        if (seen == ENTERS_IT) r.h = {before, -5};
    }
    int kind = act(p, S, R, r);
    if (STAGE == MESH && kind == MESH) {
        float t; int wall;
        if (!(p.cell >= 0 && leaves(S, p.cell, p.p, p.d, finite_inverse(p.d), t, wall))) t = INFINITY;
        if (KNOWN_MEDIUM && p.medium >= 0) { r.here = -1; enter(p, S, R, r, p.medium); if (!looks_on(p)) t = fminf(t, matters(p, S, r)); }
        ray = {t, __int_as_float(mine >= 0 ? -3 - mine : -2)};
    }
    return kind;
}

constexpr int FIRST = NCELL ? VOID : NEAR;
template <int STAGE> __global__ void stage(const __grid_constant__ Scene S, const __grid_constant__ Run R, int turn) {
    Round &now = R.shared->round[turn & 1], &then = R.shared->round[~turn & 1];
    uint32_t waiting = now.count[STAGE], fresh = STAGE == FIRST ? now.fresh : 0, base = now.base;
    // Photons for a later stage go to it in this round, all others in the next
    auto count = [&](int k) { return k == HIT ? &R.shared->hits : k > STAGE ? &now.count[k] : &then.count[k]; };
    if (waiting + fresh == 0) return;
    int lane = threadIdx.x & 31;
    uint32_t below = (1u << lane) - 1;
    Photon p;
    Medium M;  // for free_step, read once
    float4 ray;
    int kind = DEAD;
    int dry = 0;  // steps since the queue ran out
    bool waits = false;  // VOID: its step takes `clear`, which few steps do: threads wait until some have come together
    while (true) {
        uint32_t idle = STAGE == MESH ? ~0u : __ballot_sync(~0u, kind != STAGE);  // in MESH every photon leaves after its step
        bool quit = __popc(idle) == 32 && dry || __popc(idle) >= QUIT && dry > 4;  // too few left: they go on in the next round, in full warps
        if (quit || !dry && __popc(idle) >= REFILL) {
            uint32_t slot = 0;
#pragma unroll
            for (int k = VOID; k <= HIT; k++) {  // hand on those that have left
                if (k == DEAD || k == MESH && STAGE < NEAR || k == STAGE && !quit && STAGE != MESH) continue;
                uint32_t leave = __ballot_sync(~0u, kind == k), at = 0;
                if (!leave) continue;
                if (lane == __ffs(leave) - 1) at = atomicAdd(count(k), (Count)__popc(leave));
                at = __shfl_sync(~0u, at, __ffs(leave) - 1);
                if (kind == k) slot = at + __popc(leave & below);
            }
            if (kind == HIT) hit(p, R, slot);
            else if (kind != DEAD && (kind != STAGE || quit || STAGE == MESH)) {
                int when = turn + (kind <= STAGE) & 1;
                save(R.queue[when][kind], R, slot, p);
                if constexpr (STAGE >= NEAR) if (kind == MESH) R.ray[when][slot] = ray;
            }
            if (quit) return;
            uint32_t at = 0, n = __popc(idle);
            if (lane == 0) at = atomicAdd(&now.take[STAGE], (Count)n);
            at = __shfl_sync(~0u, at, 0);
            dry = at + n >= waiting + fresh ? 1 : 0;
            if (idle >> lane & 1) {
                at += __popc(idle & below);
                kind = DEAD;
                if (at < waiting) { p = load(R.queue[turn & 1][STAGE], R, at); kind = STAGE; if constexpr (STAGE == MESH) ray = R.ray[turn & 1][at]; }
                else if (at < waiting + fresh) kind = start(p, S, R, base + at - waiting);
                if (STAGE == VOID && ROWS > 1 && kind == VOID) M = of_cell(S, p);
            }
        }
        if constexpr (STAGE == VOID) {
            uint32_t waiting = __ballot_sync(~0u, waits);
            bool all = !KNOWN_MEDIUM || __popc(waiting) >= PARK || (waiting | __ballot_sync(~0u, kind != VOID)) == ~0u;
            if (kind == VOID && (all || !waits)) { kind = free_step(p, M, S, R, all); waits = kind == WAITS; if (waits) kind = VOID; }
        } else if (kind == STAGE) kind = step<STAGE>(p, S, R, ray);
        dry += dry > 0;
    }
}

// The searches for the photons in MESH and nothing else: few registers, so that many warps can wait for memory. Searches differ much in length: a thread whose search has ended takes the next ray while the others go on.
__global__ void search(const __grid_constant__ Scene S, const __grid_constant__ Run R, int turn) {
    Round &now = R.shared->round[turn & 1];
    const Queue &queue = R.queue[turn & 1][MESH];
    float4 *ray = R.ray[turn & 1];
    uint32_t waiting = now.count[MESH], mine = ~0u;
    if (!waiting) return;
    int lane = threadIdx.x & 31;
    uint32_t below = (1u << lane) - 1;
    Search q; int stack[STACK];
    q.node = NONE;
    auto start = [&] { float4 a = queue.a[mine], b = queue.b[mine]; return Start{{a.x, a.y, a.z}, {b.x, b.y, b.z}}; };
    bool dry = false;
    while (true) {
        uint32_t idle = __ballot_sync(~0u, q.node == NONE);
        if (__popc(idle) >= (dry ? 32 : ATTEND)) {
            if (q.node == NONE && mine < waiting) { ray[mine] = {q.best, __int_as_float(q.slot), __int_as_float(q.found), __int_as_float(q.tie)}; mine = ~0u; }
            if (dry) break;
            uint32_t at = 0;
            if (lane == 0) at = atomicAdd(&now.take[4], (Count)__popc(idle));
            at = __shfl_sync(~0u, at, 0);
            dry = at + __popc(idle) >= waiting;
            if (idle >> lane & 1) {
                mine = at + __popc(idle & below);
                if (mine < waiting) {
                    float4 c = ray[mine];
                    int only = __float_as_int(c.y);
                    q.begin(start(), c.x, only);
                    if (only <= -3) q.begin_at(-3 - only, S.proxies[5 * (-3 - only) + 4].y, stack);
                }
            }
        }
        bool inner = q.node >= 0 && q.node != NONE, leaf = q.node < 0;
        if (!__ballot_sync(~0u, inner) || __popc(__ballot_sync(~0u, leaf)) >= LEAVES) { if (leaf) q.leaf(S, stack, start, queue.last[mine]); }
        if (inner) q.descend(S, stack, start);
    }
}

FN int whole_step(Photon &p, const Scene &S, const Run &R) {
    Ray r; Search q; int stack[STACK];
    p.unwired = false;
    look(p, S, R, r);
    auto start = [&] { return Start{p.p, p.d}; };
    q.begin(start(), r.box.t, -2);
    while (!r.broken && q.node != NONE) if (q.node < 0) q.leaf(S, stack, start, p.last); else q.descend(S, stack, start);
    settle(p, S, r, {q.best, __int_as_float(q.slot), __int_as_float(q.found), __int_as_float(q.tie)});
    look_at_wires(p, S, r);
    return act(p, S, R, r);
}
// The last photons, too few to fill the stages: each thread takes one after the other to its end.
__global__ void finish(const __grid_constant__ Scene S, const __grid_constant__ Run R, int turn) {
    Round &now = R.shared->round[turn & 1];
    while (true) {
        uint32_t i = atomicAdd(&now.take[0], (Count)1);
        int kind = VOID;
        while (kind <= MESH && i >= now.count[kind]) i -= now.count[kind++];
        if (kind > MESH) return;
        Photon p = load(R.queue[turn & 1][kind], R, i);
        // free_step knows the cell's medium when the photon remembers a wrong one (known_medium)
        while (kind < DEAD) {
            if (!NCELL || kind != VOID) { kind = whole_step(p, S, R); continue; }
            Medium M = of_cell(S, p);
            kind = free_step(p, M, S, R, true);
        }
        if (kind == HIT) hit(p, R, atomicAdd(&R.shared->hits, (Count)1));
    }
}

// One thread between two rounds: how many new photons fit, and a word to the host.
__global__ void begin(const __grid_constant__ Run R, int turn, volatile uint32_t *alive) {
    Shared &s = *R.shared;
    if (turn == 0) s = {};
    Round &now = s.round[turn & 1];
    s.round[~turn & 1] = {};
    uint32_t left = R.total - s.next, old = now.count[VOID] + now.count[OPEN] + now.count[NEAR] + now.count[MESH], room = R.capacity - old;
    now.base = s.next; now.fresh = left < room ? left : room;
    s.next += now.fresh;
    alive[turn & 63] = s.next < R.total ? ~0u : old + now.fresh + 1;  // 0: not yet there; ~0: not all photons are started, however few fit
}

extern "C" int trace(const Scene *S, const Run *R, uint32_t *alive, const int *blocks, Count *astray) {  // astray[2]
    cudaStream_t q = 0;
    int turn = 0;
    void *bits;
    if (cudaGetSymbolAddress(&bits, seen) != cudaSuccess || cudaMemsetAsync(bits, 0, sizeof seen, q) != cudaSuccess) return -1;
    for (;; turn++) {
        if (turn >= AHEAD) {  // the host stays a few rounds ahead of the GPU
            volatile uint32_t *a = alive + (turn - AHEAD) % 64;
            for (uint32_t n = 1; !*a; n++) {  // a kernel that fails never writes it: now and then ask the stream
                _mm_pause();
                cudaError_t error = n % (1 << 20) ? cudaPeekAtLastError() : cudaStreamQuery(q);
                if (error != cudaSuccess && error != cudaErrorNotReady) { cudaGetLastError(); return -1; }
            }
            if (*a <= FINISH + 1) break;
        }
        alive[turn % 64] = 0;
        begin<<<1, 1, 0, q>>>(*R, turn, alive);
        if (NCELL) { stage<VOID><<<blocks[0], 128, 0, q>>>(*S, *R, turn); stage<OPEN><<<blocks[1], 128, 0, q>>>(*S, *R, turn); }
        stage<NEAR><<<blocks[2], 128, 0, q>>>(*S, *R, turn);
        if (!HAS_SHELL) search<<<blocks[3], 128, 0, q>>>(*S, *R, turn);
        stage<MESH><<<blocks[4], 128, 0, q>>>(*S, *R, turn);
    }
    finish<<<blocks[4], 128, 0, q>>>(*S, *R, turn);
    Shared s;
    cudaMemcpy(&s, R->shared, sizeof s, cudaMemcpyDeviceToHost);
    if (cudaGetLastError()) return -1;  // a launch returns nothing: that CUDA refused one, for lack of memory say, is known only here
    astray[0] = s.astray; astray[1] = s.ahead;
    return s.hits;
}

// The rows, by the operations that read the tables in every step.
__global__ void read_tables(const __grid_constant__ Scene S, Medium *media, Surface *surfaces) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= ROWS) return;
    for (int i = 0; i < MEDIA; i++) media[row * MEDIA + i] = medium_from_tables(S, i, S.wavelengths[row]);
    for (int i = 0; i < SURFACES; i++) surfaces[row * SURFACES + i] = surface_from_tables(S, i, S.wavelengths[row]);
}
// Do all wavelengths that shifters emit have the constants of the last row, bit for bit? Every float32 between S.shifted is tried.
__global__ void try_shifted(const __grid_constant__ Scene S, uint32_t *others) {
    auto same = [](const void *a, const void *b) { auto x = (const uint32_t *)a, y = (const uint32_t *)b; return x[0] == y[0] && x[1] == y[1] && x[2] == y[2] && x[3] == y[3]; };
    uint32_t last = __float_as_uint(S.shifted[1]);
    for (uint32_t w = __float_as_uint(S.shifted[0]) + blockIdx.x * blockDim.x + threadIdx.x; w <= last && !*(volatile uint32_t *)others; w += gridDim.x * blockDim.x) {
        bool good = true;
        for (int i = 0; i < MEDIA; i++) { Medium x = medium_from_tables(S, i, __uint_as_float(w)); good &= same(&x, S.media + (ROWS - 1) * MEDIA + i); }
        for (int i = 0; i < SURFACES; i++) { Surface x = surface_from_tables(S, i, __uint_as_float(w)); good &= same(&x, S.surfaces + (ROWS - 1) * SURFACES + i); }
        if (!good) atomicAdd(others, 1u);
    }
}
// Fills the rows. 1: shifted light may use the last one; 0: it may not, or there is none; -1: failed.
extern "C" int tables(const Scene *S, uint32_t *others) {
    read_tables<<<(ROWS + 127) / 128, 128>>>(*S, (Medium *)S->media, (Surface *)S->surfaces);
    uint32_t found = 0;
    if (S->shifted[0] <= S->shifted[1]) try_shifted<<<1024, 128>>>(*S, others);
    cudaMemcpy(&found, others, 4, cudaMemcpyDeviceToHost);
    if (cudaGetLastError()) return -1;
    return S->shifted[0] <= S->shifted[1] && !found;
}

// An exact Poisson number: below a mean of 10 by adding up the probabilities, above by rejection (PTRS: W. Hoermann, Insurance: Mathematics and Economics 12 (1993) 39), in float64 as in numpy.
// The one of torch, cuRAND's, is an approximation for means above about 400. Random numbers: as of `make`, from block 1 on.
FN int64_t poisson(const Key &K, uint64_t id, double mean) {
    if (!(mean < 0x1p32)) return 1ll << 32;  // refused later
    double b = 0.931 + 2.53 * sqrt(mean), a = 0.02483 * b - 0.059, close = 0.9277 - 3.6224 / (b - 2);
    for (uint32_t trial = 1;; trial++) {
        uint4 w = philox(K, id, ~0u, trial);
        double u = ((uint64_t)w.x << 21 ^ w.y >> 11) * 0x1p-53 + 0x1p-54, v = ((uint64_t)w.z << 21 ^ w.w >> 11) * 0x1p-53 + 0x1p-54;
        if (mean < 10) {
            int k = 0;
            for (double p = exp(-mean), sum = p; u > sum && p > 0; sum += p) p *= mean / ++k;
            return k;
        }
        double edge = 0.5 - fabs(u - 0.5), k = floor((2 * a / edge + b) * (u - 0.5) + mean + 0.43);
        if (edge >= 0.07 && v <= close) return k;
        if (k >= 0 && !(edge < 0.013 && v > edge) && log(v * (1.1239 + 1.1328 / (b - 3.4)) / (a / (edge * edge) + b)) <= k * log(mean) - mean - lgamma(k + 1)) return k;
    }
}
__global__ void draw_counts(const __grid_constant__ Key K, const float *mean, uint32_t n, int64_t *count) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) count[i] = poisson(K, K.first + i, mean[i]);
}
extern "C" int counts(const Key *K, const float *mean, uint32_t n, int64_t *count) {
    draw_counts<<<256, 128>>>(*K, mean, n, count);
    return cudaGetLastError();
}

// The photons that trace makes, before their first step.
__global__ void write_photons(const __grid_constant__ Scene S, const __grid_constant__ Run R) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < R.total; i += gridDim.x * blockDim.x) {
        Photon p = make(S, R, i);
        float4 *s = R.state + 4 * i;
        s[0] = {p.p.x, p.p.y, p.p.z, p.t}; s[1] = {p.d.x, p.d.y, p.d.z, p.wl}; s[2] = {p.e.x, p.e.y, p.e.z, 0}; s[3] = {__int_as_float(source_of(R, i)), __int_as_float(p.row), 0, 0};
    }
}
extern "C" int photons(const Scene *S, const Run *R) {
    write_photons<<<1024, 128>>>(*S, *R);
    cudaDeviceSynchronize();
    return cudaGetLastError();
}
