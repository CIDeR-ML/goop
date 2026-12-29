// The nearest surface on a ray: analytic boxes, instances of triangle meshes, wire planes. TriChroma's tests (chroma/triton/engine/traverse.py), operation by operation.
#pragma once
#include <cuda_fp16.h>
#include "physics.h"

struct Hit {
    float t;
    int triangle;                 // -1 none, -2 wire, -4 a box's face (then only t is valid)
    float3 n;                     // winding normal, or out of the wire
    int inner, outer, surface;
    int wire;                     // plane << 20 | k + 2^19
};
constexpr float FAR = 1e30f;

FN float finite_inverse(float d) { return reciprocal(fabsf(d) > 1e-30f ? d : d < 0.f ? -1e-30f : 1e-30f); }
FN float3 finite_inverse(float3 d) { return {finite_inverse(d.x), finite_inverse(d.y), finite_inverse(d.z)}; }
// TriChroma does not normalize a direction after a refraction, where the deviation of its square from 1 grows by (n1 / n2)^2; between touching solids light can take this step again and again, up to lengths
// of 1e7 (tests/cuda/exact/cells.py: windows). What is said here in mm along a ray holds for directions of length 1: a photon with another one is in no cell, and TriChroma's own search finds its triangle.
FN bool unit(float3 d) { return fabsf(dot(d, d) - 1.f) < 1e-5f; }
FN int octant(float3 d) { return (d.x < 0.f) | (d.y < 0.f) << 1 | (d.z < 0.f) << 2; }
FN float pick(float3 a, int i) { return i == 0 ? a.x : i == 1 ? a.y : a.z; }

// ---- boxes. face = 2 axis + (1 on the upper side)
struct Face { float t; int box, face; bool out; };  // face -1: none; out: the ray leaves the box there
FN Face nearest_face(const Scene &S, float3 o, float3 d, float3 inv, int last) {
    Face h{INFINITY, 0, -1, false};
    int inside = 0;               // a ray in a box meets that box's faces before those of a box around it
    for (int b = 0; b < NBOX; b++) {
        const Box &B = S.box[b];
        if (inside & B.holds) continue;
        float near = -INFINITY, far = INFINITY;
        int fnear = -1, ffar = -1;
        bool miss = false;
        for (int a = 0; a < 3; a++) {
            float oa = pick(o, a), da = pick(d, a), i = pick(inv, a), t0 = (B.lo[a] - oa) * i, t1 = (B.hi[a] - oa) * i;
            bool up = da > 0.f;
            if (da == 0.f) { miss |= oa < B.lo[a] || oa > B.hi[a]; continue; }
            float n = up ? t0 : t1, f = up ? t1 : t0;
            if (n > near) near = n, fnear = 2 * a + !up;
            if (f < far) far = f, ffar = 2 * a + up;
        }
        if (miss || near > far) continue;
        int stands = last >= B.first && last < B.end ? __float_as_int(S.box_tris[4 * (B.face[0][0] + last - B.first) + 3].y) : -1;  // the face that it starts on
        bool out = near <= 0.f || fnear == stands;
        int f = out ? ffar : fnear;
        if (out && ffar == stands) continue;  // it leaves the box
        inside |= (out && far > 0.f) << b;
        int a = max(f, 0) >> 1;
        float plane = f & 1 ? B.hi[a] : B.lo[a], da = pick(d, a), t = quotient(plane - pick(o, a), da), speed = fabsf(da), slack = fmaf(fabsf(plane), 1e-6f, 1e-6f);
        // a photon on the plane of its exit face, within rounding, meets it at once: surfaces of two solids may coincide there
        bool snap = out && fabsf(t) * speed <= slack;
        if (!(snap ? t * fmaxf(speed, 1e-6f) > 0.f - slack && t > -1.f : t > (out ? 1e-6f : 0.f)) || f < 0 || !(t < h.t)) continue;
        h = {fmaxf(t, 0.f), b, f, out};
    }
    return h;
}
FN Hit on_face(const Scene &S, const Face &f, float3 p) {  // the triangle of the face that holds the point p, or that it misses least
    const Box &B = S.box[f.box];
    int a = f.face >> 1, first = B.face[f.face][0], found = first;
    float pb = pick(p, (a + 1) % 3), pc = pick(p, (a + 2) % 3), best = -INFINITY;
    for (int i = first; i < first + B.face[f.face][1] && best < 0.f; i++) {
        float4 r = S.box_tris[4 * i], s = S.box_tris[4 * i + 1];
        float e0 = fmaf(r.x, pb, fmaf(r.y, pc, r.z)), e1 = fmaf(r.w, pb, fmaf(s.x, pc, s.y)), e2 = fmaf(s.z, pb, fmaf(s.w, pc, S.box_tris[4 * i + 2].x)), e = fminf(fminf(e0, e1), e2);
        if (e > best) best = e, found = i;
    }
    float4 r = S.box_tris[4 * found + 2], s = S.box_tris[4 * found + 3];
    return {f.t, __float_as_int(r.y), {a == 0 ? s.z : 0.f, a == 1 ? s.z : 0.f, a == 2 ? s.z : 0.f}, __float_as_int(r.z), __float_as_int(r.w), __float_as_int(s.x), 0};
}
// Both ends of the ray to the box face are in the void: no search can find anything before that face, whatever its rounding. Let C be the largest coordinate
// of the void and e = 2^-24. The segment stays within C e of the void, and scene.py keeps every leaf of the top tree and every wire plane's slab 1e-5 C = 168 C e away from it.
// - A leaf's box lies beyond a plane normal to some axis a. If the ray moves away from it, the computed exit distance is negative, for a - o and the sign of its product are exact;
//   else the true distance to the plane is at least t + 1e-5 C / |d_a| with t |d_a| <= 2 C, and `enters` compares it with t, both with less than 21 e of relative error (subtraction,
//   reciprocal, product, 1e-6 of widening): 42 C e < 168 C e, the box is not entered. Triangles are only tested in leaves that are entered.
// - `wires` drops a plane with |n0| > reach if the ray moves away from it or |n0| - reach > t |dn|. Sum of the errors of n0 and t |dn|: less than 35 C e.
// & and not &&, whose exits are branches: the threads that took different ones would do the rest of the step one group after the other
FN bool within(const float *lo, const float *hi, float3 p) { return (p.x > lo[0]) & (p.x < hi[0]) & (p.y > lo[1]) & (p.y < hi[1]) & (p.z > lo[2]) & (p.z < hi[2]); }
FN bool in_void(const Scene &S, float3 p) { return within(S.void_lo, S.void_hi, p); }

// ---- cells: the box that the ray meets first, from the six walls around the photon
// p.cell = c only if the photon is `margin` = 1e-5 C away from all walls of c, or from all but one on which it stands (see there). No box has a face inside a cell, those that touch it from outside do so
// with a face as large as its wall, all others keep `margin` away (scene.py: find_cells). So nearest_face finds the wall with the smallest t, by the same operations as here, if there is only one and its t
// is above the 1e-6 below which TriChroma ignores a face: the other faces' t are larger by far more than their rounding. One medium lies in front of all six walls.
// A field of cell c, by selection between operands: a load from an address that differs between the threads of a warp takes about 9 cycles.
#define CELL(c, field) (NCELL == 1 ? S.cell[0].field : NCELL == 2 ? c ? S.cell[1].field : S.cell[0].field : S.cell[c].field)
#define SIDE(c, field, a) (SAME_AXES >> (a) & 1 ? S.cell[0].field[a] : CELL(c, field[a]))
FN float3 to_walls(const Scene &S, int c, float3 o, float3 d, float3 inv) {
    return {((d.x < 0.f ? SIDE(c, low, 0) : SIDE(c, high, 0)) - o.x) * inv.x, ((d.y < 0.f ? SIDE(c, low, 1) : SIDE(c, high, 1)) - o.y) * inv.y, ((d.z < 0.f ? SIDE(c, low, 2) : SIDE(c, high, 2)) - o.z) * inv.z};
}
FN bool leaves(const Scene &S, int c, float3 o, float3 d, float3 inv, float &t, int &wall) {  // false: ask nearest_face
    auto [x, y, z] = to_walls(S, c, o, d, inv);
    t = fminf(fminf(x, y), z);
    wall = x == t ? !(d.x < 0.f) : y == t ? 2 + !(d.y < 0.f) : 4 + !(d.z < 0.f);
    return t > 2e-6f && (x == t) + (y == t) + (z == t) == 1;
}
FN bool in_cell(const Scene &S, int c, float3 p, int but = 3) {  // `margin` away from all walls (but those normal to one axis)
    return (but == 0 | (p.x > SIDE(c, lo, 0)) & (p.x < SIDE(c, hi, 0))) & (but == 1 | (p.y > SIDE(c, lo, 1)) & (p.y < SIDE(c, hi, 1))) & (but == 2 | (p.z > SIDE(c, lo, 2)) & (p.z < SIDE(c, hi, 2)));
}
// in_void for a point in a cell or on its wall. On the other axes the void reaches as far as the cells: there the point is in it, or off by its rounding, which in_void's margin holds.
FN bool cell_in_void(const Scene &S, float3 p) {
    bool in = true;
#pragma unroll
    for (int a = 0; a < 3; a++) if (OPEN_AXES >> a & 1) in &= (pick(p, a) > S.void_lo[a]) & (pick(p, a) < S.void_hi[a]);
    return in;
}
// The photon stands on the cell's wall normal to axis a, and goes inwards so steeply that rounding, which may have put it behind the wall, does not matter
FN bool stands(const Scene &S, int c, int wall, float3 p, float3 d) {
    float inwards = wall & 1 ? -pick(d, wall >> 1) : pick(d, wall >> 1), plane = wall & 1 ? S.cell[c].high[wall >> 1] : S.cell[c].low[wall >> 1];
    return fabsf(pick(p, wall >> 1) - plane) < 0.5f * S.margin * inwards;
}
FN int cell_of(const Scene &S, float3 p) {
    for (int c = 0; c < NCELL; c++) if (in_cell(S, c, p)) return c;
    return -1;
}

// Which instances does a ray within a cell come near before t = until? An instance there lies beyond a side of the void. The part of the ray that is as far out as the first of them lies over a rectangle
// of that side's grid, and scene.py (shadows) has made a table whose sums over any rectangle count the instances over it. The lowest COUNT bits: how many, 0: the ray stays 1e-5 of the scene's
// size away from all their boxes, so `enters` accepts none (see in_void); if 1, the bits above are its number + 2, or 0 if the numbers have no room. One beyond two sides may count twice.
FN uint32_t covered(const Scene &S, int side, float3 o, float3 d, float t0, float t1) {
    const float *frame = S.shadows[side];
    int a = side >> 1, b = (a + 1) % 3, c = (a + 2) % 3;
    float scale = S.shadow_scale, xb = pick(o, b) * scale - frame[0], xc = pick(o, c) * scale - frame[1], db = pick(d, b) * scale, dc = pick(d, c) * scale;
    float b0 = fmaf(t0, db, xb), b1 = fmaf(t1, db, xb), c0 = fmaf(t0, dc, xc), c1 = fmaf(t1, dc, xc);
    auto place = [](float x) { return __float_as_int(fminf(fmaxf(x, 0.f), GRID - 1.f) + 12582912.f) - 0x4b400000; };  // rounds
    int i0 = place(fminf(b0, b1)), i1 = place(fmaxf(b0, b1)), j0 = place(fminf(c0, c1)), j1 = place(fmaxf(c0, c1));
    uint32_t low = (side * 2 * GRID + 2 * i0) * 2 * GRID, high = low + (2 * (i1 - i0) + 1) * 2 * GRID;
    return S.shadow[high + 2 * j1 + 1] - S.shadow[low + 2 * j1 + 1] - S.shadow[high + 2 * j0] + S.shadow[low + 2 * j0];
}
FN uint32_t shaded(const Scene &S, float3 o, float3 d, float3 inv, float until) {
    uint32_t sum = 0;
#pragma unroll
    for (int a = 0; a < 3; a++) if (OPEN_AXES >> a & 1) {
        float oa = pick(o, a), ia = pick(inv, a), low = (S.shadows[2 * a][3] - oa) * ia, high = (S.shadows[2 * a + 1][3] - oa) * ia;  // where it passes the first boxes of the two sides
        bool up = !(ia < 0.f);
        float in = up ? low : high, out = up ? high : low;  // it may start behind one side, and leave through the other
        while (true) {
            bool inwards = in > 0.f, outwards = out < until;
            if (!inwards && !outwards) break;
            sum += covered(S, 2 * a + (inwards ? !up : up), o, d, inwards ? 0.f : fmaxf(out, 0.f), inwards ? fminf(in, until) : until);
            if (!inwards) break;
            in = 0.f;
        }
    }
    return sum;
}

FN bool outside(const Scene &S, float3 p) { return p.x < S.lo[0] || p.x > S.hi[0] || p.y < S.lo[1] || p.y > S.hi[1] || p.z < S.lo[2] || p.z > S.hi[2]; }  // of the whole detector
FN bool outermost(const Scene &S, int triangle) { return triangle >= S.outermost[0] && triangle < S.outermost[1]; }

// ---- fences: all wire planes, if they are normal to one axis A and reach from wall to wall
#define FENCE(up, i, field) (SAME_FENCES || !(up) ? S.fence[0][i].field : S.fence[1][i].field)
#define DEPTH(up, i) ((up) ? S.fence[1][i].depth : S.fence[0][i].depth)
enum { MISSED, TOUCHED, UNSURE };
FN int meets(const Scene &S, const Fence &F, float3 o, float3 d, float t) {  // the ray crosses the plane at t: does it certainly miss all wires, certainly hit one alone, or neither?
    constexpr int A = FENCED > 0 ? FENCED : 0, B = (A + 1) % 3, D = (A + 2) % 3;
    float da = pick(d, A), db = pick(d, B), dc = pick(d, D);
    float v = fmaf(fmaf(t, db, pick(o, B)), F.vb, fmaf(fmaf(t, dc, pick(o, D)), F.vc, -F.v0)), dv = fmaf(db, F.vb, dc * F.vc);  // in pitches
    float k = (v + 12582912.f) - 12582912.f, from = v - k, x = fmaf(da * da, fmaf(from, from, -F.thick2), -F.r2 * (dv * dv));
    return x > F.band ? MISSED : x < -F.band && fabsf(da) > F.steep && fabsf(da) < S.flat && fabsf(k) <= F.last ? TOUCHED : UNSURE;
}
FN bool in_zone(const Scene &S, float3 p) {  // not between the wires
#if NFENCE
    float a = pick(p, FENCED);
    return a > S.void_lo[FENCED] && a < S.void_hi[FENCED] || a < S.zone_lo || a > S.zone_hi;
#else
    return NWIRES == 0;
#endif
}
// A ray within a cell from a point in the zone to the wall at t = T, or to a scattering at t = ds. Is it certain that it gets there, through the cell's medium?
enum { CLEAR, WIRED, SHADED, SHADED_WIRED };  // yes; no, because of the wires; no, because of the instances alone, it misses all wires; because of the instances, and it touches a wire
FN int clear(const Scene &S, float3 o, float3 d, float3 inv, float T, float ds) {
    float until = T;
    bool wired = false;
#if NFENCE
    constexpr int A = FENCED, B = (A + 1) % 3, D = (A + 2) % 3;
    float ia = pick(inv, A), oa = pick(o, A), da = pick(d, A), db = pick(d, B), dc = pick(d, D), ob = pick(o, B), oc = pick(o, D), da2 = da * da, wide = S.reach * fabsf(ia);
    bool up = !(ia < 0.f), behind = up ? oa < S.void_lo[A] : oa > S.void_hi[A];  // behind: it starts beyond the planes of one side, and must not reach those of the other
    bool side = behind != up, slants = fabsf(da) < S.flat;
    float touched = INFINITY, doubt = behind ? fmaf((DEPTH(up, 0) - oa) * ia, 0.99999f, -wide) : INFINITY;  // just before the first wire that it certainly touches, and before any that it might touch
#pragma unroll
    for (int i = 0; i < NFENCE; i++) {
        float t = (DEPTH(side, i) - oa) * ia, dv = fmaf(db, FENCE(side, i, vb), dc * FENCE(side, i, vc));
        float v = fmaf(fmaf(t, db, ob), FENCE(side, i, vb), fmaf(fmaf(t, dc, oc), FENCE(side, i, vc), -FENCE(side, i, v0))), k = (v + 12582912.f) - 12582912.f, from = v - k;
        float x = fmaf(da2, fmaf(from, from, -FENCE(side, i, thick2)), -FENCE(side, i, r2) * (dv * dv)), before = fmaf(t, 0.99999f, -wide);
        bool touches = slants && x < -FENCE(side, i, band) && fabsf(da) > FENCE(side, i, steep) && fabsf(k) <= FENCE(side, i, last) && fmaf(t, 1.00001f, wide) < T;
        if (touches) touched = fminf(touched, before);
        if (!(x > FENCE(side, i, band)) && !touches) doubt = fminf(doubt, before);
    }
    // tol = 2e-6 C bounds the rounding of the distance between ray and wire. x > band: farther from the nearest wire than r + tol, no hit. x < -band: nearer than r - tol, and `steep`, `flat` and `last` say that
    // the hit lies within the plane's depth and on a wire that exists there (scene.py: find_fences). Such a wire is met from outside, by a depth far above the rounding of the normal: before it, the photon is in the cell's medium.
    if (!(doubt > fminf(touched, T)) || touched < T && !(ds < touched)) return WIRED;
    if (touched < T) wired = true, until = fmaf(touched, 1.0001f, fmaf(3.f, wide, S.blur));  // what it hides does not matter
#elif NWIRES
    return WIRED;
#endif
    return !shaded(S, o, d, inv, until) ? CLEAR : wired ? SHADED_WIRED : SHADED;
}

// ---- trees, threaded: a node is followed by its first child, or by `next` when the ray misses it
struct Node { int next, leaf; };
FN bool enters(const Scene &S, int i, float3 o, float3 inv, float tmax, Node &node) {
    float4 a = S.nodes[2 * i], b = S.nodes[2 * i + 1];
    float near = fmaxf(fmaxf((a.x - o.x) * inv.x, (a.y - o.y) * inv.y), (a.z - o.z) * inv.z), far = fminf(fminf((a.w - o.x) * inv.x, (b.x - o.y) * inv.y), (b.y - o.z) * inv.z);
    node = {__float_as_int(b.z), __float_as_int(b.w)};
    return fmaxf(fmaf(fabsf(near), -1e-6f, near), 0.f) <= fminf(fmaf(fabsf(far), 1e-6f, far), tmax);
}
FN int first_instance(const Scene &S, float3 o, float3 d, float3 inv, float tmax) {  // the first leaf of the top tree that the ray reaches, -1 none
    int i = octant(d) * TOP_NODES + (TOP_NODES > 1);
    while (i >= 0) {
        Node node;
        bool in = enters(S, i, o, inv, tmax, node);
        if (in && node.leaf >= 0) return i;
        i = in ? i + 1 : node.next;
    }
    return -1;
}

// Watertight test (Woop, Benthin and Wald 2013): vertices sheared along the ray's largest axis z.
struct Shear { int z; float sx, sy, sz; float3 o; };
FN float3 turn(float3 a, int z) { return z == 0 ? float3{a.y, a.z, a.x} : z == 1 ? float3{a.z, a.x, a.y} : a; }
FN Shear shear(float3 o, float3 d) {
    float x = fabsf(d.x), y = fabsf(d.y), z = fabsf(d.z);
    Shear s; s.z = x >= y && x >= z ? 0 : y >= z ? 1 : 2;
    float3 e = turn(d, s.z);
    s.sx = quotient_plus(-e.x, e.z, 0.f); s.sy = quotient_plus(-e.y, e.z, 0.f); s.sz = quotient(1.f, e.z); s.o = turn(o, s.z);
    return s;
}
FN bool cuts(const Shear &s, float4 a, float4 b, float4 c, float &t) {  // vertices a.xyz, a.w b.xy, b.zw c.x
    auto put = [&](float3 v) { float3 q = turn(v, s.z) - s.o; return float3{fmaf(s.sx, q.z, q.x), fmaf(s.sy, q.z, q.y), q.z}; };
    float3 A = put({a.x, a.y, a.z}), B = put({a.w, b.x, b.y}), C = put({b.z, b.w, c.x});
    float u = C.x * B.y - C.y * B.x, v = A.x * C.y - A.y * C.x, w = B.x * A.y - B.y * A.x, det = u + v + w;
    if (!(u >= 0.f && v >= 0.f && w >= 0.f || u <= 0.f && v <= 0.f && w <= 0.f) || !(det != 0.f)) return false;
    t = quotient(fmaf(s.sz * C.z, w, fmaf(s.sz * A.z, u, s.sz * B.z * v)), det);
    return true;
}

struct Local { float3 o, d; };
FN Local local(const float4 *I, float3 o, float3 d) {  // the ray in the frame of an instance's mesh
    float4 a = I[0], b = I[1], c = I[2];
    float3 x{a.x, a.y, a.z}, y{a.w, b.x, b.y}, z{b.z, b.w, c.x}, w = o - float3{c.y, c.z, c.w};
    return {{dot(x, w), dot(y, w), dot(z, w)}, {dot(x, d), dot(y, d), dot(z, d)}};
}
FN void triangle_hit(const Scene &S, int instance, int slot, Hit &h) {
    const float4 *I = S.instances + 7 * instance;
    float4 a = I[0], b = I[1], c = I[2], m = I[3], v0 = S.triangles[3 * slot], v1 = S.triangles[3 * slot + 1], v2 = S.triangles[3 * slot + 2];
    float3 p{v0.x, v0.y, v0.z}, n = cross(float3{v0.w, v1.x, v1.y} - p, float3{v1.z, v1.w, v2.x} - p);
    h.n = float3{dot({a.x, a.w, b.z}, n), dot({a.y, b.x, b.w}, n), dot({a.z, b.y, c.x}, n)} * m.x;
    int code = __float_as_int(m.w) + __float_as_int(v2.y);
    h.inner = S.material1[code]; h.outer = S.material2[code]; h.surface = S.surface[code];
}
FN bool in_core(float3 p, int round, float4 c, float4 half) {  // of a mesh whose middle is empty
    float3 u = p - float3{c.x, c.y, c.z};
    float d2 = (round & 1 ? u.x * u.x : 0.f) + (round & 2 ? u.y * u.y : 0.f) + (round & 4 ? u.z * u.z : 0.f);
    return d2 <= c.w && fabsf(u.x) <= half.x && fabsf(u.y) <= half.y && fabsf(u.z) <= half.z;
}
FN void meshes(const Scene &S, float3 o, float3 d, float3 inv, int last, int node, Hit &h) {  // from the leaf `node` of the top tree
    float3 lo = o, li = inv;
    Shear s;
    int back = -1, instance = -1, base = 0, found = -1, slot = 0;  // back: where the top tree goes on
    bool mesh = false;
    // An instance around the others is searched last, when nearer hits shorten the search; of equal hits the one that the tree's order meets first wins.
    int around = -1;
    bool resumed = false, later = false;                           // later: the best hit was found after the place of that instance
    while (true) {
        if (node < 0) {
            if (mesh) { node = back; mesh = false; lo = o; li = inv; continue; }
            if (around < 0) break;
            node = around; around = -1; resumed = true;
        }
        Node n;
        if (!enters(S, node, lo, li, h.t, n)) { node = n.next; continue; }
        if (n.leaf < 0) { node++; continue; }
        if (mesh) {
            for (int k = n.leaf >> 4; k < (n.leaf >> 4) + (n.leaf & 15); k++) {
                float4 a = S.triangles[3 * k], b = S.triangles[3 * k + 1], c = S.triangles[3 * k + 2];
                float t;
                if (!cuts(s, a, b, c, t) || !(t > 1e-6f) || base + __float_as_int(c.y) == last) continue;
                if (!(t < h.t || resumed && later && t == h.t)) continue;
                h.t = t; h.triangle = base + __float_as_int(c.y); found = instance; slot = k;
                later = !resumed && around >= 0 || !resumed && later;
            }
            node = n.next;
            continue;
        }
        const float4 *I = S.instances + 7 * (n.leaf >> 4);
        float4 m = I[3], e = I[4];
        int shell = __float_as_int(e.w), next = resumed ? -1 : n.next;
        if (!resumed && around < 0 && shell >= 0) { around = node; later = false; node = next; continue; }
        auto [q, r] = local(I, o, d);
        if (shell >= 0 && shell & 512) {  // no triangle of it is nearer than h.t if the ray stays in its empty core until then
            float4 core = I[5], half = I[6];
            if (in_core(q, shell & 7, core, half) && in_core(along(h.t, r, q), shell & 7, core, half)) { node = next; continue; }
        }
        lo = q; li = finite_inverse(r); s = shear(q, r);
        instance = n.leaf >> 4; base = __float_as_int(m.z); back = next; mesh = true;
        node = __float_as_int(m.y) + octant(r) * __float_as_int(e.z);
    }
    if (found >= 0) triangle_hit(S, found, slot, h);
}

// ---- The same nearest triangle, found with fewer memory accesses: trees of 4 children per node with the leaves of TriChroma's trees.
// A node: lower x, upper x, lower y, .. of the four children's boxes, and their links: another node, or ~leaf; 0 none.
// `enters` accepts a box although rounding (1e-6 of the distances to its planes, and less) would leave a gap, and it may accept a box but not the box around it: WIDER covers both.
constexpr float WIDER = 1.000005f;
constexpr int NONE = INT32_MAX;
FN bool box_entered(const Scene &S, int i, float3 o, float3 inv, float tmax) {  // `enters` for a leaf in the copy of the tree for directions up all axes
    float4 a = S.nodes[2 * i], b = S.nodes[2 * i + 1];
    float3 lo{a.x, a.y, a.z}, hi{a.w, b.x, b.y};
    if (inv.x < 0.f) lo.x = a.w, hi.x = a.x;
    if (inv.y < 0.f) lo.y = b.x, hi.y = a.y;
    if (inv.z < 0.f) lo.z = b.y, hi.z = a.z;
    float near = fmaxf(fmaxf((lo.x - o.x) * inv.x, (lo.y - o.y) * inv.y), (lo.z - o.z) * inv.z), far = fminf(fminf((hi.x - o.x) * inv.x, (hi.y - o.y) * inv.y), (hi.z - o.z) * inv.z);
    return fmaxf(fmaf(fabsf(near), -1e-6f, near), 0.f) <= fminf(fmaf(fabsf(far), 1e-6f, far), tmax);
}
// TriChroma's answer is a triangle T with the smallest t of all that `cuts` accepts, among those whose leaf it enters; which one, if several share that t, depends on its order.
// Here every triangle with t <= the best so far is tested if its leaf can be entered at all. If exactly one, T, has the smallest t, and its leaf and its instance's are entered up to that
// very t, then TriChroma, which never gets below that t, tests it and keeps it. Else (a tie, a t that does not fit the box) its own traversal decides: false.
// What may be skipped: a box farther than the best t, but `cuts` may give a t before the leaf's box when the triangle is seen edge-on. t is a mean of its vertices' distances along the
// ray's largest axis, and there the ray is in the leaf's extent both at t and when it is in the box: the two are at most sqrt(3) diagonals of the leaf apart (S.blur).
FN __half2 halves(float x) { __half2 h; *(float *)&h = x; return h; }
FN float reach(const Scene &S, float t) { return fmaf(t, WIDER * WIDER, S.blur); }  // no box entered later can hold a triangle nearer than t
struct Start { float3 o, d; };
struct Search {                                                    // of the nearest triangle; it can be left after any node, and gone on with later. `start` gives the ray, which few steps need
    float3 o, i;                  // the ray's start and inverse direction, in the frame of the tree that it is in
    Shear s;
    float best;                   // the smallest t so far; no box of the top tree matters beyond reach(best)
    int node, n, bottom;          // the next node, NONE at the end; the stack's height, and its height below the mesh
    int instance, found, slot;    // the instance that it is in, -1 none; that of the best triangle, -1 none
    int skip;                     // the triangle where the ray starts, as a number in the instance
    int own; float gap;           // the instance at whose surface it starts, searched first (then -2 - it), -1 none; the distance from there to the others
    bool tie;

    FN void begin(Start r, float t, int only) { o = r.o; i = finite_inverse(r.d); best = t; node = only >= 0 ? ~(only << 4) : 0; n = bottom = 0; instance = found = own = -1; tie = false; }
    // The other instances are at least `apart` away from the box of the one where the ray starts: a triangle of that one with a t below this, less S.blur, is nearer than any of theirs.
    FN void begin_at(int mine, float apart, int *stack) { own = mine; gap = apart; node = ~(own << 4); stack[n++] = 0; }
    template <class F> FN void pop(const Scene &S, const int *stack, const F &start) {
        if (n > bottom) { node = stack[--n]; return; }
        node = NONE;
        if (instance >= 0 && n > 0) {  // back to the top tree
            if (instance == own) { if (reach(S, best) < gap) return; own = -2 - own; }
            Start r = start();
            instance = -1; bottom = 0; o = r.o; i = finite_inverse(r.d); node = stack[--n];
        }
    }
    template <class F> FN void descend(const Scene &S, int *stack, const F &start) {  // to the nearest child that the ray enters; the others go on the stack
        const float4 *N = S.wide + 4 * node;
        const int axis = instance >= 0 ? s.z : -1;
        const float tmax = instance >= 0 ? best * WIDER : reach(S, best);
        float4 x = N[0], y = N[1], z = N[2], l = N[3];  // the lower sides of the four children, then the upper ones, in half precision, rounded outwards
        float t[4];
        int link[4] = {__float_as_int(l.x), __float_as_int(l.y), __float_as_int(l.z), __float_as_int(l.w)};
        auto pair = [&](int k, float x0, float x1, float y0, float y1, float z0, float z1) {
            auto child = [&](int k, auto part) {
                auto at = [&](float sides) { return part(halves(sides)); };
                float ax = (at(i.x < 0.f ? x1 : x0) - o.x) * i.x, ay = (at(i.y < 0.f ? y1 : y0) - o.y) * i.y, az = (at(i.z < 0.f ? z1 : z0) - o.z) * i.z;
                float bx = (at(i.x < 0.f ? x0 : x1) - o.x) * i.x, by = (at(i.y < 0.f ? y0 : y1) - o.y) * i.y, bz = (at(i.z < 0.f ? z0 : z1) - o.z) * i.z;
                float near = fmaxf(fmaxf(ax, ay), fmaxf(az, 0.f)), far = fminf(fminf(bx, by), bz), ahead = axis < 0 ? near : axis == 0 ? ax : axis == 1 ? ay : az;
                t[k] = near <= far * WIDER && ahead <= tmax ? near : INFINITY;
            };
            child(k, [](__half2 h) { return __low2float(h); }); child(k + 1, [](__half2 h) { return __high2float(h); });
        };
        pair(0, x.x, x.z, y.x, y.z, z.x, z.z); pair(2, x.y, x.w, y.y, y.w, z.y, z.w);
        auto sort = [&](int i, int j) { bool swap = t[j] < t[i]; float u = t[i]; int k = link[i]; if (swap) t[i] = t[j], link[i] = link[j], t[j] = u, link[j] = k; };
        sort(0, 1); sort(2, 3); sort(0, 2); sort(1, 3); sort(1, 2);
        for (int k = 3; k > 0; k--) if (t[k] < INFINITY) stack[n++] = link[k];
        if (t[0] < INFINITY) node = link[0]; else pop(S, stack, start);
    }
    template <class F> FN void leaf(const Scene &S, const int *stack, const F &start, int last) {  // enter an instance, or test the triangles
        int first = ~node >> 4, count = ~node & 15;
        if (instance < 0) {
            if (first == -2 - own) { pop(S, stack, start); return; }
            instance = first;
            const float4 *I = S.instances + 7 * instance;
            Start r = start();
            Local l = local(I, r.o, r.d);
            o = l.o; i = finite_inverse(l.d); s = shear(l.o, l.d); skip = last - __float_as_int(I[3].z); node = __float_as_int(I[4].x); bottom = n;
            return;
        }
        for (int k = first; k < first + count; k++) {
            float4 a = S.triangles[3 * k], b = S.triangles[3 * k + 1], c = S.triangles[3 * k + 2];
            float t;
            if (!cuts(s, a, b, c, t) || !(t > 1e-6f) || __float_as_int(c.y) == skip) continue;
            if (t < best) best = t, found = instance, slot = k, tie = false;
            else if (t == best && found >= 0) tie = true;
        }
        pop(S, stack, start);
    }
};
FN bool certain(const Scene &S, float3 o, float3 d, float3 inv, float t, int found, int slot, Hit &h) {  // is the only triangle with the smallest t TriChroma's?
    const float4 *I = S.instances + 7 * found;
    Local l = local(I, o, d);
    if (!box_entered(S, __float_as_int(I[6].w), o, inv, t) || !box_entered(S, __float_as_int(S.triangles[3 * slot + 2].z), l.o, finite_inverse(l.d), t)) return false;
    h.t = t; h.triangle = __float_as_int(I[3].z) + __float_as_int(S.triangles[3 * slot + 2].y);
    triangle_hit(S, found, slot, h);
    return true;
}
FN int near_instance(const Scene &S, float3 o, float3 d, float3 inv, float until, bool in_cell) {  // -1: TriChroma enters none; its number if that is the only one near, else -2
    if (!OPEN_AXES || !in_cell) return first_instance(S, o, d, inv, until) < 0 ? -1 : -2;
    uint32_t near = shaded(S, o, d, inv, until), n = near & (1u << COUNT) - 1;
    int only = (int)(near >> COUNT) - 2;
    return n == 0 ? -1 : n == 1 && only < INSTANCES ? only : -2;
}

// An instance's mesh by two cylinders that hold the boxes of all its leaves (the hull) and one within it (the core), all around one axis, which points to the front; heights from its front end.
// MISSED_IT: the ray misses the hull, which is 2e-5 C larger than it need be, or reaches it only beyond `end`: no leaf is entered. The boxes and not the triangles, because of a triangle seen edge-on
// the t can lie anywhere in its leaf's box.
// ENTERS_IT: before t = `before` the photon is in the cell's medium, whichever triangle is the nearest. scene.py (proxies) has checked that the triangles with that medium outside form a closed surface
// around all others, and that the core lies DEEP = 2 mm behind the planes of all triangles in front of the height k.w, the inner ones 3 errors behind the outer. A ray from in front of the mesh that
// gets into the core, and to that height only later, by the depth of the leaves behind it (P[4].x), has then crossed the closed surface at one of its front triangles from outside: the test is watertight.
// That is the nearest triangle, and its t is not below the hull's by more than S.slack = 3 errors.
enum { MISSED_IT, ENTERS_IT, UNKNOWN };
FN int passes(const Scene &S, int instance, float3 o, float3 d, float end, float &before) {
    const float4 *P = S.proxies + 5 * instance;
    float4 c = P[0], a = P[1], h = P[2], k = P[3];
    float3 w = o - float3{c.x, c.y, c.z}, u{a.x, a.y, a.z};
    float dz = dot(d, u), z = dot(w, u), A = fmaf(-dz, dz, dot(d, d)), iA = reciprocal(A), iz = finite_inverse(dz), middle = fmaf(z, dz, -dot(w, d)) * iA, x = dot(w, cross(d, u));
    if (!(A > 0.01f)) return UNKNOWN;  // too steep for the t of the round sides
    auto cylinder = [&](float r2, float low, float high) {  // where the ray enters it, or infinity
        float disc = fmaf(r2, A, -(x * x)), half = root(fmaxf(disc, 0.f)) * iA, t0 = (low - z) * iz, t1 = (high - z) * iz;
        float in = fmaxf(middle - half, fminf(t0, t1)), out = fminf(middle + half, fmaxf(t0, t1));
        return disc >= 0.f && in <= out && out > 0.f ? in : INFINITY;
    };
    before = fminf(cylinder(c.w, h.x, h.y), cylinder(a.w, h.z, h.w));
    if (!(before < reach(S, end))) return MISSED_IT;
    if (KNOWN_MEDIUM) return UNKNOWN;  // the path ends behind `before`, or the medium is not known
    float in = cylinder(k.x, k.y, k.z);
    before -= S.slack;
    return z > S.slack && in < end - S.slack && (k.w - z) * iz >= in + P[4].x ? ENTERS_IT : UNKNOWN;
}

// ---- wire planes: parallel cylinders at v = v0 + k pitch
FN Wires plane(const Scene &S, int i) {
    union { float4 row[7]; Wires W; } u;
#pragma unroll
    for (int k = 0; k < 7; k++) u.row[k] = S.wires[7 * i + k];
    return u.W;
}
FN void wires(const Scene &S, float3 o, float3 d, int left, uint32_t planes, Hit &h) {  // left: the wire that it has just left; planes: bits of those to be searched
    const float cap = KNOWN_MEDIUM ? fminf(h.t, FAR) : h.triangle != -1 ? h.t : FAR;
    float best = FAR;
    int surface = -1, inner = 0, outer = 0, wire = -1;
    float3 normal{0, 0, 0};
    for (; planes; planes &= planes - 1) {
        int i = __ffs(planes) - 1;
        const Wires W = plane(S, i);
        float3 w = o - vec(W.o), N = vec(W.n);
        float dn = dot(d, N), n0 = dot(w, N), reach = W.radius + 0.01f;
        if (fabsf(n0) > reach && (dn * n0 > 0.f || fabsf(n0) - reach > cap * fabsf(dn))) continue;
        float3 U = vec(W.u), V = vec(W.v);
        float du = dot(d, U), dv = dot(d, V), u0 = dot(w, U), v0 = dot(w, V) - W.v0;
        bool flat_u = fabsf(du) < 1e-7f, flat_n = fabsf(dn) <= 1e-7f;
        if (flat_u && (u0 < W.umin || u0 > W.umax)) continue;
        float iu = reciprocal(du), t1 = (W.umin - u0) * iu, t2 = (W.umax - u0) * iu;
        float t_in = flat_u ? -FAR : fminf(t1, t2), t_out = flat_u ? FAR : fmaxf(t1, t2);
        if (!(t_in <= t_out)) continue;
        float lo = fmaxf(t_in, 1e-4f), hi = fminf(t_out, cap);
        if (flat_n) { if (fabsf(n0) > W.pad) continue; }
        else { float in = reciprocal(dn), a = (0.f - W.pad - n0) * in, b = (W.pad - n0) * in; lo = fmaxf(lo, fminf(a, b)); hi = fminf(hi, fmaxf(a, b)); }
        if (!(hi >= lo)) continue;
        if (flat_n && fabsf(dv) > 1e-7f) hi = fminf(hi, fmaf(W.span, reciprocal(fabsf(dv)), lo));
        float a = fmaf(dv, lo, v0), b = fmaf(dv, hi, v0), slack = fmaf(fminf(fabsf(hi), 1e6f) + (fabsf(a) + fabsf(b)), 4e-7f, 1e-3f);
        int k0 = max((int)up((fminf(a, b) - W.pad - slack) * W.inv_pitch), W.kmin), k1 = min((int)down((fmaxf(a, b) + W.pad + slack) * W.inv_pitch), W.kmax);
        // TriChroma tests all of k0 .. k1 and keeps the nearest hit. A hit needs c^2 <= A r^2, so |c| < near, a bound with 1e-6 of the scene's size for its rounding: that leaves few k, if A is at most 1.
        float A = fmaf(dv, dv, dn * dn);
        bool few = A < 1.0001f;
        const float near = W.radius + 0.01f + S.rounding + 2e-6f * (fabsf(o.x) + fabsf(o.y) + fabsf(o.z));
        if (few && fabsf(dn) > 1e-3f) {
            float per = reciprocal(dn * W.pitch), middle = fmaf(dn, v0, -(dv * n0)) * per, half = near * fabsf(per);
            k0 = max(k0, (int)up(fmaxf(middle - half, -1e9f))); k1 = min(k1, (int)down(fminf(middle + half, 1e9f)));
        }
        if (k0 > k1) continue;
        // The hits of neighbours are more than (pitch |dv| - 2 r) / A apart: if that is positive, the first hit in the ray's order is the nearest.
        bool ordered = few && W.pitch * fabsf(dv) > 2.f * near;
        int skip = left >= 0 && left >> 20 == i ? (left & 0xfffff) - (1 << 19) : INT32_MIN, found = INT32_MIN;
        float iA = quotient(1.f, A), Arr = A * W.r2, outer2 = W.r2 + W.eps0, inner2 = W.r2 - W.eps0;
        for (int k = ordered && dv < 0.f ? k1 : k0, more = k1 - k0; more >= 0 && !(ordered && found != INT32_MIN); more--, k += ordered && dv < 0.f ? -1 : 1) {
            float v = fmaf(-W.pitch, (float)k, v0), c = fmaf(dn, v, -(dv * n0)), disc = fmaf(-c, c, Arr);
            if (!(disc >= 0.f) || k == skip) continue;
            float B = 0.f - fmaf(dv, v, dn * n0), sq = root(fmaxf(disc, 0.f)), r2 = fmaf(v, v, n0 * n0), t = 1e-4f;
            bool out = r2 > outer2, in = r2 < inner2;
            if (out || in) { t = iA * (out ? B - sq : B + sq); if (t <= 1e-4f) continue; }
            float u = fmaf(du, t, u0);
            if (u >= W.umin && u <= W.umax && t < best && t >= t_in && t <= t_out) best = t, found = k;
        }
        if (found == INT32_MIN) continue;
        float v = fmaf(-W.pitch, (float)found, v0), c = fmaf(dn, v, -(dv * n0)), sq = root(fmaxf(fmaf(-c, c, Arr), 0.f)), r2 = fmaf(v, v, n0 * n0);
        bool out = r2 > outer2, in = r2 < inner2;
        if (out) sq = 0.f - sq;
        float nv = out || in ? fmaf(dn, c, dv * sq) : fmaf(dv, best, v), nn = out || in ? fmaf(0.f - dv, c, dn * sq) : fmaf(dn, best, n0), length = root(fmaf(nv, nv, nn * nn));
        if (!(length > 0.f)) continue;
        float il = quotient(1.f, length);
        nv *= il; nn *= il;
        normal = {fmaf(V.x, nv, N.x * nn), fmaf(V.y, nv, N.y * nn), fmaf(V.z, nv, N.z * nn)};
        surface = W.surface; inner = W.inner; outer = W.outer; wire = (i << 20) + found + (1 << 19);
    }
    if (surface >= 0 && (KNOWN_MEDIUM && h.triangle == -1 ? best : best + 1e-6f) < h.t) h = {best, -2, normal, inner, outer, surface, wire};
}
FN uint32_t planes_met(const Scene &S, float3 o, float3 d, float3 inv, float until) {  // the planes that a ray within a cell does not certainly miss
    uint32_t planes = 0;
#if NFENCE
    float ia = pick(inv, FENCED), oa = pick(o, FENCED);
    float first = until;
#pragma unroll
    for (int k = 0; k < 2 * NFENCE; k++) {
        bool side = k >= NFENCE;
        int i = side ? k - NFENCE : k;
        float n0 = DEPTH(side, i) - oa, t = n0 * ia;
        if (fabsf(n0) > S.reach && (t < 0.f || t * 0.99999f - S.reach * fabsf(ia) > first)) continue;
        int found = fabsf(n0) > S.reach ? meets(S, S.fence[side][i], o, d, t) : UNSURE;
        if (found == MISSED) continue;
        planes |= 1u << S.fence_plane[side][i];
        if (found == TOUCHED) first = fminf(first, t * 1.00001f + S.reach * fabsf(ia));
    }
#endif
    return planes;
}
