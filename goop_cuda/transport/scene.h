// TriChroma's compiled scene (chroma/triton/engine/scene.py documents every record) and what scene.py adds to it, passed to every kernel by value. The field order there is this one.
#pragma once
#include <cstdint>

struct Box { float lo[3], hi[3]; int face[6][2]; int first, end; int holds; };  // face: first of box_tris, count; its triangles' numbers; the boxes in it
struct Wires { float o[3], u[3], v[3], n[3], pitch, radius, umin, umax, v0; int kmin, kmax, surface, inner, outer; float inv_pitch, pad, r2, eps0, span, spare; };

struct Medium { float n, absorption, scattering, slowness; };
struct Surface { float absorb, detect, diffuse, specular; };

struct Wall { int triangle, surface, there, box, face, out; };  // a triangle of the face; its surface, -2 if the triangles differ; the medium behind
struct Cell {                        // a part of space without a box's face inside, whose six walls are faces of boxes (scene.py: find_cells)
    float low[3], high[3], lo[3], hi[3];  // the walls; `margin` inside them
    float void_lo[3], void_hi[3];    // the part of that in the void
    int here;                        // the medium on this side of the walls
    Medium medium;                   // its constants, if there is one row
    Wall side[6];
};
struct Fence { float vb, vc, v0, thick2, r2, band, steep, last, depth; };  // a wire plane as geometry.h (clear) needs it

struct Scene {
    Box box[NBOX + 1];
    int side[NBOX + 1][6][2];        // the medium in front of a box's face [on the way in, on the way out], -1 if its triangles differ
    float void_lo[3], void_hi[3];    // no instance and no wire comes near this box
    float shifted[2];                // from .. to: these wavelengths, which shifting surfaces emit, all have the constants of the last row; from > to: there is no such row. If there is one row: its wavelength, twice
    float rounding;                  // 1e-6 of the largest coordinate, far above the rounding of a position
    float blur;                      // geometry.h: Search
    float slack;                     // geometry.h: passes
    float margin;
    Cell cell[NCELL + 1];
    Fence fence[2][NFENCE + 1]; int fence_plane[2][NFENCE + 1]; float zone_lo, zone_hi, reach, flat;
    float shadows[6][4], shadow_scale; const uint32_t *shadow;  // geometry.h: clear
    const float4 *wide;              // 4 per node: geometry.h: descend
    const float4 *proxies;           // 5 per instance: geometry.h: passes
    const float *wavelengths;        // of the rows: first the SOURCES equally likely ones of the sources, then shifted[0]
    const Medium *media; const Surface *surfaces;  // [row][medium], [row][surface]: the tables' values at these wavelengths
    const float4 *nodes;             // 2 per node: near corner, far corner, next node on a miss, leaf; 8 copies of each tree, one per octant of the direction
    const float4 *instances;         // 7 per instance; word 16: its root in `wide` (TriChroma: its solid), word 27: its node in the top tree
    const float4 *triangles;         // 3 per slot; word 10: the node of its leaf
    const float4 *box_tris;          // 4 per triangle
    const float4 *wires;             // 7 per plane: a Wires
    const int *material1, *material2, *surface;  // of a triangle of an instance
    // tables [row][wavelength], uniform grid
    const float *index, *absorption, *scattering, *speed, *s_absorb, *s_detect, *s_diffuse, *s_specular, *s_reemit, *s_cdf;
    const float *c_prob, *c_wavelength, *c_time, *c_absorption;
    const int *c_offset, *s_model;
    const int *offsets, *channels;   // of the solids: first triangle, channel
    int nsolids;
    float lo[3], hi[3];              // of the whole detector
    int outermost[2];                // KNOWN_MEDIUM: triangles first .. end - 1 are the closed surface around everything
    float wl0, dwl, time0, dtime;
};
