"""TriChroma's compiled scene, unchanged, and what the kernels need to skip a search, as the Scene of scene.h."""
import ctypes as C
import heapq

import numpy as np
from chroma.triton.engine.scene import compile_scene
from scipy.spatial import ConvexHull

ARRAYS = ("nodes", "instances", "triangles", "box_tris", "wires", "material1", "material2", "surface", "index", "absorption", "scattering", "speed", "s_absorb", "s_detect", "s_diffuse", "s_specular",
          "s_reemit", "s_cdf", "c_prob", "c_wavelength", "c_time", "c_absorption", "c_offset", "s_model", "offsets", "channels")
ints = lambda a: np.ascontiguousarray(a, np.float32).view(np.int32)


def largest_box(lo, hi, obstacles):
    """The largest part (axis-aligned box) of the box lo, hi that no obstacle [n,2,3] enters, None if there is none or it is hard to find.
    Best first: the largest box so far is the answer if it is empty, else an obstacle near its middle leaves the six parts beside itself."""
    volume = lambda l, h: float(np.prod(h - l))
    heap, tie = [(-volume(lo, hi), 0, lo, hi, obstacles)], 0
    for _ in range(3000):
        if not heap: return None
        _, _, lo, hi, ob = heapq.heappop(heap)
        ob = ob[(ob[:, 0] < hi).all(1) & (ob[:, 1] > lo).all(1)]
        if not len(ob): return lo, hi
        cut = ob[((ob.mean(1) - (lo + hi) / 2) ** 2).sum(1).argmin()]
        for a in range(3):
            for l, h in ((lo[a], cut[0, a]), (cut[1, a], hi[a])):
                if l < h:
                    tie += 1; L, H = lo.copy(), hi.copy(); L[a], H[a] = l, h
                    heapq.heappush(heap, (-volume(L, H), tie, L, H, ob))


def outwards(x, way):
    with np.errstate(over="ignore"): h = x.astype(np.float16)  # beyond 65504: infinity
    return np.where((h > x) if way < 0 else (h < x), np.nextafter(h, np.float16(way)), h)


def wide_trees(s):
    """TriChroma's trees with up to 4 children per node (geometry.h: Search) and the same leaves, the top tree first.
    -> nodes [n,16], root of each mesh by its root in TriChroma's nodes, the most entries of a stack, node of each leaf by its word"""
    out, roots, leaves, deepest = [], {}, {}, []
    meshes = {int(r): int(n) for r, n in ints(s.instances)[:, [13, 18]]}
    for root, size in [(0, s.tlas_node_count), *meshes.items()]:
        n = s.nodes[root:root + size]  # the copy for directions up all axes, in preorder: a first child follows its parent, its `next` is the second child
        lo, hi, after, leaf = n[:, :3].astype(float), n[:, 3:6].astype(float), ints(n[:, 6]) - root, ints(n[:, 7])
        leaves |= {int(leaf[i]): root + int(i) for i in np.flatnonzero(leaf >= 0)} if root else {}
        roots[root], todo, deep = len(out), [(0, 0)], 0
        out.append(None)
        for i, (node, depth) in enumerate(todo):
            kids = [node] if leaf[node] >= 0 else [node + 1, after[node + 1]]
            while len(kids) < 4 and any(leaf[k] < 0 for k in kids):  # open the largest one
                k = max((k for k in kids if leaf[k] < 0), key=lambda k: (e := hi[k] - lo[k]) @ np.roll(e, 1))
                at = kids.index(k); kids[at:at + 1] = [k + 1, after[k + 1]]
            q = np.full((3, 2, 4), np.inf, np.float16); q[:, 1] = -np.inf  # no child: a box that no ray enters
            q[:, 0, :len(kids)], q[:, 1, :len(kids)] = outwards(lo[kids], -np.inf).T, outwards(hi[kids], np.inf).T
            link = np.zeros(4, np.int32)
            for c, k in enumerate(kids):
                link[c] = ~leaf[k] if leaf[k] >= 0 else len(out)
                if leaf[k] < 0: out.append(None); todo.append((k, depth + 1))
            out[roots[root] + i] = np.concatenate([q.ravel().view(np.float32), link.view(np.float32)])
            deep = max(deep, depth + 1)
        deepest.append(3 * deep)
    return np.array(out, np.float32), roots, deepest[0] + max(deepest[1:]) + 1, leaves


def find_void(s):
    """A box that every leaf of the top tree and every wire plane's slab keeps 1e-5 of its size away from (geometry.h: in_void says why so much)."""
    empty = np.zeros(3), np.zeros(3)
    if not len(s.boxes): return empty
    world = s.boxes[-1, :6].reshape(2, 3).astype(float)
    far = 1e-5 * np.abs(world).max()
    n = s.nodes[:s.tlas_node_count]  # the tree's copy for directions up all axes: near corner = lower corner
    slabs = []
    for w in s.wires.astype(float):
        a = np.flatnonzero(w[9:12])
        if len(a) != 1: return empty  # not normal to an axis: shortcut, no void beside such a plane
        slab = np.array([[-np.inf] * 3, [np.inf] * 3])
        slab[:, a[0]] = w[a[0]] + np.array([-1, 1]) * (w[13] + 0.01)
        slabs.append(slab)
    obstacles = np.concatenate([n[ints(n[:, 7]) >= 0, :6].reshape(-1, 2, 3).astype(float), np.array(slabs).reshape(-1, 2, 3)])
    obstacles += np.array([[-far], [far]])
    return largest_box(*world, np.clip(obstacles, world[0] - 1, world[1] + 1)) or empty


def media_beside(s):
    """[box, face, 0 on the way into the box, 1 on the way out] -> the medium on the photon's side of the face, -1 if its triangles differ."""
    side = np.full((len(s.boxes) + 1, 6, 2), -1, np.int32)
    for b, box in enumerate(s.boxes):
        for f, (first, count) in enumerate(ints(box[6:18]).reshape(6, 2)):
            t = s.box_tris[first:first + count]
            inner, outer = ints(t[:, 10:12]).T
            outwards = t[:, 14] == (1 if f & 1 else -1)  # the winding normal, whose side is `outer`
            for out, media in enumerate((np.where(outwards, outer, inner), np.where(outwards, inner, outer))):
                if (media == media[0]).all(): side[b, f, out] = media[0]
    return side


def find_cells(s, void, side):
    """Boxes without a box's face inside, whose six walls are faces of boxes: what geometry.h (leaves) needs to know the nearest face from the walls alone.
    -> per cell: walls [3,2], and for each of them (box, face, on the way out)"""
    lo, hi = s.boxes[:, :3].astype(float), s.boxes[:, 3:6].astype(float)
    margin, world, cells = 1e-5 * np.abs(s.boxes[-1, :6]).max(), (lo[-1], hi[-1]), []
    plates = np.array([[lo[b], hi[b]] for b in range(len(lo)) for _ in range(6)])
    for k, plate in enumerate(plates): plate[:, k % 6 >> 1] = plate[k & 1, k % 6 >> 1]
    seen = list(plates)
    for _ in range(4):
        found = largest_box(*void, np.array(seen))
        if found is None: break
        seen.append(np.array(found))
        l, h = (x.copy() for x in found)
        for a in range(3):  # where the void ends before the next face, the cell goes on
            b, c = (a + 1) % 3, (a + 2) % 3
            beside = [p for p in plates if all(p[0, i] < h[i] and p[1, i] > l[i] for i in (b, c))]
            l[a] = max((p[1, a] for p in beside if p[1, a] <= l[a]), default=-np.inf); h[a] = min((p[0, a] for p in beside if p[0, a] >= h[a]), default=np.inf)
        around = [b for b in range(len(lo)) if (lo[b] <= l).all() and (hi[b] >= h).all()]
        walls = {}
        good = bool(around) and all((lo[b] <= lo[around[0]]).all() and (hi[b] >= hi[around[0]]).all() for b in around)
        for b in set(range(len(lo))) - set(around):
            below, above, covers = l - hi[b], lo[b] - h, (lo[b] <= l) & (hi[b] >= h)
            gap = np.where(covers, np.inf, np.maximum(below, above))
            touches = (gap == 0) & (covers.sum() == 2)
            good &= bool((touches | (gap > margin)).all())
            for a in np.flatnonzero(touches): walls.setdefault((a, int(above[a] == 0)), []).append((b, 2 * a + int(below[a] == 0), 0))
        for a in range(3):
            for up, x, y in (0, l, lo), (1, h, hi):
                if good and x[a] == y[around[0], a]: walls.setdefault((a, up), []).append((around[0], 2 * a + up, 1))
        if good and all(len(walls.get((a, up), ())) == 1 for a in range(3) for up in (0, 1)):
            walls = [walls[a, up][0] for a in range(3) for up in (0, 1)]
            media = {int(side[w]) for w in walls}
            if len(media) == 1 and min(media) >= 0 and (h - l > 4 * margin).all(): cells.append((np.stack([l, h], 1), walls, media.pop()))
    return cells, margin


GRID = 256


def shadows(s, void, cells, margin):
    """For each side of the void where a cell goes on: a grid of places, the edges between neighbours and the corners between four. An instance whose box lies behind that side adds
    1 + (its number + 2) << COUNT to the places that it covers and the corners among them, and takes the same from the edges among them: in every rectangle of places that it touches, these sum to that one
    value. -> the sums over all places below and left [6,2 GRID,2 GRID], (middle of the first place [2], -, depth of the first box) [6], bits of the axes, places per mm, COUNT. The numbers are left out if they do not fit into 32 bits with it."""
    n = s.nodes[:s.tlas_node_count]
    n = n[ints(n[:, 7]) >= 0]
    number = ints(n[:, 7]) >> 4
    count = (3 * len(n)).bit_length()  # of the largest sum: no box lies beyond both sides of an axis
    numbered = count + int(number.max(initial=0) + 2).bit_length() <= 32
    sums, frames, axes = np.zeros((6, 2 * GRID, 2 * GRID), np.uint32), np.zeros((6, 4), np.float32), 0
    sign = np.where(np.add.outer(np.arange(2 * GRID), np.arange(2 * GRID)) % 2, -1, 1)
    if not cells: return sums, frames, axes, 0, count
    walls = np.array([w for w, *_ in cells])
    low, high = walls[..., 0].min(0), walls[..., 1].max(0)
    out = [[low[a] < void[0][a], high[a] > void[1][a]] for a in range(3)]  # does a cell go on there?
    scale = GRID / max([1, *(high[i] - low[i] for a in range(3) if any(out[a]) for i in range(3) if i != a)])
    boxes = n[:, :6].reshape(-1, 2, 3).astype(float) + np.array([[-2 * margin], [2 * margin]])
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        for up in (0, 1):
            k = 2 * a + up
            there = boxes[:, 0, a] >= void[1][a] - 1.5 * margin if up else boxes[:, 1, a] <= void[0][a] + 1.5 * margin
            behind = boxes[there]
            frames[k] = 0, 0, 0, np.inf if up else -np.inf
            if not out[a][up]: continue
            axes |= 1 << a
            covered = np.zeros((2 * GRID, 2 * GRID), np.int64)
            for box, i in zip(behind, number[there]):
                (i0, j0), (i1, j1) = (np.floor((box[e, [b, c]] - low[[b, c]]) * scale + shift) for e, shift in ((0, -1e-3), (1, 1e-3)))
                if i1 >= 0 and j1 >= 0 and i0 < GRID and j0 < GRID: covered[2 * int(max(i0, 0)):2 * int(min(i1, GRID - 1)) + 1, 2 * int(max(j0, 0)):2 * int(min(j1, GRID - 1)) + 1] += 1 + (int(i) + 2 << count) * numbered
            sums[k, 1:, 1:] = (covered * sign).cumsum(0).cumsum(1)[:-1, :-1].astype(np.uint32)
            if len(behind): frames[k, 3] = behind[:, 0, a].min() if up else behind[:, 1, a].max()
            frames[k, :2] = low[[b, c]] * scale + 0.5
    return sums, frames, axes, scale, count


def find_fences(s, void, cells, frames):
    """The wire planes beside the void in the order in which a ray meets them, [towards lower, higher coordinates], as geometry.h (clear) needs them, and the axis that all are normal to;
    None if it cannot judge them."""
    w, k = s.wires.astype(float), ints(s.wires)
    if not len(w) or not cells: return None
    axis = int(np.abs(w[0, 9:12]).argmax())
    b, c = (axis + 1) % 3, (axis + 2) % 3
    if (k[:, 19] < 0).any() or (w[:, [9 + b, 9 + c, 3 + axis, 6 + axis]] != 0).any() or {int(x) for x in k[:, 21]} != {here for *_, here in cells}: return None
    tol, bend, fences, planes = 2e-6 * max(np.abs(s.boxes[-1, :6]).max(), np.abs(w[:, [0, 1, 2, 16]]).max()), 0.0, [], []  # tol: of the distance between a ray and a wire
    for up in (0, 1):
        away = lambda x: abs(x - void[up][axis])
        order = sorted((i for i in range(len(w)) if (w[i, axis] > void[1][axis] if up else w[i, axis] < void[0][axis])), key=lambda i: away(w[i, axis]))
        depth = [away(w[i, axis]) for i in order] + [away(frames[2 * axis + up, 3])]
        if any(y - x < 2 * w[:, 13].max() + 1 for x, y in zip(depth, depth[1:])): return None
        fences.append([]); planes.append(order)
        for i in order:
            pitch, r, umin, umax, v0 = w[i, 12:17]
            v, u = w[i, 6:9], np.where(np.abs(w[i, 3:6]) < 1e-10, 0, w[i, 3:6])  # cos 90 degrees = 6e-17 moves no float
            v0, u0 = w[i, :3] @ v + v0, w[i, :3] @ u
            corners = np.array([[y, z] for walls, *_ in cells if walls[axis, up] * (2 * up - 1) > w[i, axis] * (2 * up - 1) for y in walls[b] for z in walls[c]]).reshape(-1, 2)
            # A hit in a cell is 0.01 mm and more before and behind a wall, measured along `axis`, and so farther from the ends of wires that reach the cell's corners than rounding, unless the ray hardly slants:
            # then it does not count as touching a wire. Wires along another axis, which no rounding shifts, need only reach the walls.
            on = corners @ u[[b, c]] - u0
            beyond = min(on.min(initial=np.inf) - umin, umax - on.max(initial=-np.inf))
            origin = w[i, [b, c]]
            short = (2.3 if origin.any() else 1.5) * np.spacing(np.float32(np.linalg.norm(corners - origin, axis=1).max(initial=0))) - beyond  # 0.5 of a last bit per rounding: (difference), product, sum, sum
            if short > 0 and not (np.count_nonzero(u) == 1 and u0 == 0 and beyond >= 0): bend = max(bend, short / max(np.abs(u[[b, c]]).min() * (0.01 + 2 * tol) - 0.7 * tol, 1e-9))
            sign = np.sign(v[np.flatnonzero(np.abs(v) > 1e-6)[0]])
            fences[-1].append([*(sign * np.array([v[b], v[c], v0]) / pitch), (r / pitch) ** 2, r * r, (2 * r * tol + tol * tol) / pitch ** 2, 2.02 * (r + tol) / pitch, min(-k[i, 17], k[i, 18]), w[i, axis]])
    if len(fences[0]) != len(fences[1]): return None
    reach = w[:, 13].max() + 0.01 + 5 * tol  # half of find_cells' margin more, by which a photon may stand behind a wall
    return np.array(fences, np.float32), axis, np.array(planes, np.int32), [w[:, axis].min() - reach, w[:, axis].max() + reach, reach, 1 / np.hypot(1, bend) - 6e-6 if bend else 2]


DEEP = 2.0  # mm


def closed(v):
    """Is every edge of the triangles v [n,3,3] shared by exactly two, in opposite directions?"""
    points = np.unique(v.reshape(-1, 3), axis=0, return_inverse=True)[1].reshape(-1, 3).astype(np.int64)
    edges = np.stack([points, np.roll(points, -1, 1)], -1).reshape(-1, 2)
    there, back = (np.sort(edges[:, i] << 32 | edges[:, 1 - i]) for i in (0, 1))
    return len(np.unique(there)) == len(there) and (there == back).all()


def turns(v, points):
    """How often the closed surface v winds around each point (van Oosterom and Strackee 1983)."""
    out = []
    for p in points:
        a, b, c = np.moveaxis(v - p, 1, 0)
        x, y, z = (np.linalg.norm(q, axis=1) for q in (a, b, c))
        dot = lambda q, w: (q * w).sum(1)
        out.append(2 * np.arctan2(dot(a, np.cross(b, c)), x * y * z + dot(a, b) * z + dot(b, c) * x + dot(c, a) * y).sum() / (4 * np.pi))
    return np.round(np.array(out), 6)


def proxies(s, cells, far):
    """What geometry.h (passes) needs of each instance: [instance,5,4], and the most that the t of a triangle seen as there described can be wrong."""
    records = ints(s.instances)
    out = np.zeros((len(records), 5, 4), np.float32); out[:, :2, 3] = np.inf; out[:, 2] = -np.inf, np.inf, -np.inf, np.inf; out[:, 3, 0] = -1  # never missed, never entered
    here, slack, rng = {c[2] for c in cells}, 0.0, np.random.default_rng(0)
    here, grow = here.pop() if len(here) == 1 else None, 2e-5 * far
    for root, size in {(int(r[13]), int(r[18])) for r in records} if here is not None else ():
        mine = np.flatnonzero((records[:, 13] == root) & (records[:, 18] == size))
        turn = s.instances[mine][:, :9].reshape(-1, 3, 3).astype(float)
        if np.abs(turn @ turn.transpose(0, 2, 1) - np.eye(3)).max() > 1e-5: continue
        n = s.nodes[root:root + size]
        n = n[ints(n[:, 7]) >= 0]
        low, high, count = n[:, :3].astype(float), n[:, 3:6].astype(float), ints(n[:, 7]) & 15
        slots, leaf = np.concatenate([np.arange(w >> 4, (w >> 4) + (w & 15)) for w in ints(n[:, 7])]), np.repeat(np.arange(len(n)), count)
        v32 = s.tri_data[slots, :9].reshape(-1, 3, 3)
        v, middle = v32.astype(float), (low.min(0) + high.max(0)) / 2
        corner = np.maximum(high - middle, middle - low)
        radius = np.stack([np.hypot(corner[:, (a + 1) % 3], corner[:, (a + 2) % 3]) for a in range(3)], 1)  # of the cylinder around a leaf's box
        a = int(np.argmin(radius.max(0) ** 2 * (high.max(0) - low.min(0))))
        b, c, radius = (a + 1) % 3, (a + 2) % 3, radius[:, a]
        # the hull: a cylinder for the leaves that reach above a height, one for those that reach below
        cuts = []
        for z in np.unique(low[:, a])[::4]:
            above, below = high[:, a] > z, low[:, a] < z
            if above.any() and below.any():
                parts = [(radius[above].max(), z, high[:, a].max()), (radius[below].max(), low[:, a].min(), z)]
                cuts.append((sum(q[0] ** 2 + q[0] * (q[2] - q[1]) for q in parts), parts))
        whole = (radius.max(), low[:, a].min(), high[:, a].max())
        hull = min(cuts, key=lambda q: q[0])[1] if cuts else [whole, whole]
        # the core, if the triangles with the cell's medium outside are one closed surface around all others
        codes = ints(s.tri_data[slots, 9])[None] + records[mine, 15][:, None]
        outer = s.code_m2[codes] == here
        best = None
        if (outer == outer[0]).all() and outer.any() and closed(v32[outer[0]]) and (turns(v[outer[0]], np.unique(v[~outer[0]].reshape(-1, 3), axis=0)) == 1).all():
            outer, size = outer[0], np.linalg.norm(high.max(0) - low.min(0))
            error = 1e-6 * far * size / DEEP
            normal = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); normal /= np.linalg.norm(normal, axis=1)[:, None]
            depth = (normal * (v[:, 0] - middle)).sum(1)
            # rays from in front of it, to try cores with
            for up in (1, -1):
                top = high[:, a].max() if up > 0 else -low[:, a].min()
                R = whole[0]
                o, u = rng.random((4096, 2)) * 6 * R - 3 * R, rng.random(4096)
                phi = rng.random(4096) * 2 * np.pi
                d = np.stack([np.sqrt(1 - u) * np.cos(phi), np.sqrt(1 - u) * np.sin(phi), -np.sqrt(u)], 1)
                A, B, X = 1 - u, (o * d[:, :2]).sum(1), o[:, 0] * d[:, 1] - o[:, 1] * d[:, 0]
                heights = up * (high if up > 0 else low)[:, a]  # upper end of each leaf
                for z1 in np.linspace(top - (whole[2] - whole[1]), top, 26)[1:-1]:
                    front = (heights > z1)[leaf]
                    back = heights <= z1
                    late = 1.74 * max((high - low)[back][:, [b, c]].max(initial=0), 0)
                    m, room = normal[front], depth[front]
                    axis_low = m[:, a] * up
                    inside = np.where(outer[front], 1, np.sign(room - axis_low * (z1 - middle[a] * up)))
                    m, room, axis_low = m * inside[:, None], room * inside, axis_low * inside
                    if (~outer[front]).any():  # the inner triangles of the front lie well behind the outer ones' planes
                        f = np.flatnonzero(front)
                        O, I = f[outer[f]], f[~outer[f]]
                        if (depth[O][:, None] - normal[O] @ (v[I].reshape(-1, 3) - middle).T).min() < 3 * error: continue
                    for k0 in (z1 + 1.5 * grow, z1 + late):
                        for k1 in np.linspace(k0, top, 12)[:-1]:
                            space = room - DEEP - np.maximum(axis_low * (k0 - middle[a] * up), axis_low * (k1 - middle[a] * up))
                            side = np.hypot(m[:, b], m[:, c])
                            Rk = np.where(side > 1e-6, space / np.maximum(side, 1e-6), np.where(space > 0, np.inf, -np.inf)).min() - grow
                            if not 0 < Rk < np.inf: continue
                            half = np.sqrt(np.maximum(Rk * Rk * A - X * X, 0)) / A
                            t0, t1 = np.maximum(-B / A - half, (k1 - top) / d[:, 2]), np.minimum(-B / A + half, (k0 - top) / d[:, 2])
                            good = ((Rk * Rk * A > X * X) & (t0 < t1) & ((z1 - top) / d[:, 2] >= t0 + late)).mean()
                            if best is None or good > best[0]: best = good, up, z1, late, k0, k1, Rk
            if best: slack = max(slack, 3 * error)
        good, up, z1, late, k0, k1, Rk = best or (0, 1, 0, 0, 0, 0, -1)
        top = high[:, a].max() if up > 0 else -low[:, a].min()
        point = middle.copy(); point[a] = up * top
        rows = []
        for R, l, u in hull: rows += [R + grow, *sorted((up * l - top, up * u - top))]
        out[mine, 0, :3] = np.einsum("nji,j->ni", turn, point) + s.instances[mine][:, 9:12]
        out[mine, 1, :3] = up * turn[:, a]
        out[mine, 0, 3], out[mine, 1, 3] = rows[0] ** 2, rows[3] ** 2
        out[mine, 2] = rows[1] - grow, rows[2] + grow, rows[4] - grow, rows[5] + grow
        out[mine, 3] = Rk * abs(Rk), k0 - top, k1 - top, z1 - top
        out[mine, 4, 0] = late
        out[mine[np.linalg.det(turn) < 0], 3, 0] = -1  # a mirrored mesh has the media of its sides exchanged: no core
    n = s.nodes[:s.tlas_node_count]
    n = n[ints(n[:, 7]) >= 0]
    low, high, which = n[:, :3].astype(float), n[:, 3:6].astype(float), ints(n[:, 7]) >> 4
    for k in range(len(n)):  # 1 mm, and more than the rounding of a position, less than the distance to the next instance's box
        gap = np.linalg.norm(np.maximum(np.maximum(low - high[k], low[k] - high), 0), axis=1)
        out[which[k], 4, 1] = np.delete(gap, k).min(initial=np.inf) - 1 - 1e-6 * np.abs(n[:, :6]).max()
    return out, slack


def shifted_range(u, grid):
    """The shortest and the longest wavelength that a shifting surface emits; (1, 0) without one.
    shortcut: one range, so one row, for all shifters; give each its own if a detector with several is slow."""
    ends = []
    for cdf in np.asarray(u.reemission_cdf)[np.asarray(u.model) == 2]:
        first, last = np.searchsorted(cdf, [2.0**-24, 1 - 2.0**-24], side="right") - 1  # the kernel's smallest and largest random number
        ends += [max(first, 0), min(last + 1, len(grid) - 1)]
    return (float(grid[min(ends)]), float(grid[max(ends)])) if ends else (1.0, 0.0)


def compile(geometry, sources):
    """`sources`: equally likely wavelengths of the sources' photons -> Scene (its pointers still to be set), {name: array}, defines"""
    grid = getattr(geometry, "wavelengths", None)  # of the tables; None: Chroma's 5 nm
    s = compile_scene(geometry, wavelengths=grid)
    m, u, wl, time = s.optics.materials, s.optics.surfaces, s.optics.wavelength_grid, s.optics.time_grid
    bad = {int(x) for x in np.asarray(u.model)[np.asarray(u.present, bool)]} - {0, 2}
    if bad: raise NotImplementedError(f"surface models {sorted(bad)}: only Chroma's default and wavelength-shifting surfaces are supported")
    if np.diff(m.component_offsets).max(initial=0) > 4: raise NotImplementedError("more than 4 re-emitting components: TriChroma has a kernel for each number, and which sums its compiler fuses is tested up to 4")
    if len(s.wires) > 32 or np.abs(ints(s.wires)[:, 17:19]).max(initial=0) >= 2**19: raise NotImplementedError("more than 32 wire planes or 2^20 wires in one: a wire's number has no room")
    # The speed of light: Chroma's c / n, unless the material has a table `group_velocity`
    speed = np.array([np.interp(wl.values, *np.asarray(x.group_velocity).T) if getattr(x, "group_velocity", None) is not None else np.full(wl.count, np.nan) for x in s.materials], np.float32)
    if (speed <= 0).any(): raise ValueError("a group velocity that is not positive")
    # Media with the same constants are one, whichever objects name them: known_medium compares their numbers. One that re-emits light stays as it is
    seen, constants = {}, np.hstack([m.refractive_index, m.absorption_length, m.scattering_length, speed]).astype(np.float32)
    one = np.array([i if parts else seen.setdefault(x.tobytes(), i) for i, (x, parts) in enumerate(zip(constants, np.diff(m.component_offsets)))], np.int32)
    s.code_m1[:], s.code_m2[:], ints(s.box_tris)[:, 10:12], ints(s.wires)[:, 20:22] = one[s.code_m1], one[s.code_m2], one[ints(s.box_tris)[:, 10:12]], one[ints(s.wires)[:, 20:22]]
    shifted = shifted_range(u, wl.values)
    rows = np.append(np.asarray(sources, np.float32), np.float32(shifted[:1] if shifted[0] <= shifted[1] else []))
    if len(rows) == 1: shifted = (rows[0],) * 2
    arrays = dict(zip(ARRAYS, (
        s.nodes, s.instances, s.tri_data, s.box_tris, np.pad(s.wires[:, :27], ((0, 1), (0, 1))), s.code_m1, s.code_m2, s.code_surface, m.refractive_index, m.absorption_length, m.scattering_length, speed, u.absorb, u.detect,
        u.reflect_diffuse, u.reflect_specular, u.reemit, u.reemission_cdf, m.component_reemission_prob, m.component_reemission_wavelength_cdf, m.component_reemission_time_cdf,
        m.component_absorption_length, m.component_offsets, u.model, s.solid_tri_offset, s.solid_id_to_channel_index)))
    integers = "material1", "material2", "surface", "c_offset", "s_model", "offsets", "channels"
    arrays = {k: np.ascontiguousarray(a, np.int32 if k in integers else np.float32) for k, a in arrays.items()}
    wide, roots, stack, leaves = wide_trees(s)
    # words of TriChroma's records that it does not use: of a triangle the node of its leaf, of an instance that and the root in `wide`
    slots = ints(arrays["triangles"]).copy()
    for word, node in leaves.items(): slots[word >> 4:(word >> 4) + (word & 15), 10] = node
    records, top = ints(arrays["instances"]).copy(), ints(s.nodes[:s.tlas_node_count])
    records[top[top[:, 7] >= 0, 7] >> 4, 27] = np.flatnonzero(top[:, 7] >= 0)
    records[:, 16] = [roots[int(r)] for r in records[:, 13]]
    arrays |= dict(wide=wide, triangles=slots.view(np.float32), instances=records.view(np.float32), wavelengths=rows, media=np.zeros((len(rows) * len(m.names), 4), np.float32), surfaces=np.zeros((len(rows) * u.count, 4), np.float32))  # filled on the GPU: tables() in transport.cu
    boxes, side = s.boxes[:, :21].astype(np.float32), media_beside(s)  # scene.h's Box and Wires are the first words of TriChroma's records
    lo, hi = find_void(s)
    cells, margin = find_cells(s, (lo, hi), side) if lo[0] < hi[0] else ([], 0)
    sums, frames, axes, scale, bits = shadows(s, (lo, hi), cells, margin)
    arrays["shadow"] = sums.view(np.int32)
    fences, fenced, planes, zone = find_fences(s, (lo, hi), cells, frames) or (np.zeros((2, 0, 9), np.float32), -1, np.zeros((2, 0), np.int32), [0, 0, 0, 0])
    # the largest leaf of a mesh, in the world, times sqrt(3): geometry.h: Search
    size = {w: np.linalg.norm(s.nodes[i, 3:6].astype(float) - s.nodes[i, :3]) for w, i in leaves.items()}
    largest = lambda r: max(size[int(w)] for w in ints(s.nodes[r[13]:r[13] + r[18], 7]) if w >= 0)
    longest = {tuple(r[[13, 18]]): largest(r) for r in ints(s.instances)}
    blur = 1.8 * max(longest[tuple(r[[13, 18]])] / np.linalg.svd(m[:9].reshape(3, 3).astype(float), compute_uv=False).min() for r, m in zip(ints(s.instances), s.instances))
    F, I = C.c_float, C.c_int32
    arrays["proxies"], slack = proxies(s, cells, np.abs(s.boxes[-1, :6]).max() if cells else 0)

    class Wall(C.Structure): _fields_ = [("triangle", I), ("surface", I), ("there", I), ("box", I), ("face", I), ("out", I)]
    class Cell(C.Structure):
        _fields_ = [("low", F * 3), ("high", F * 3), ("lo", F * 3), ("hi", F * 3), ("void_lo", F * 3), ("void_hi", F * 3), ("here", I), ("medium", F * 4), ("side", Wall * 6)]
    class Scene(C.Structure):
        _fields_ = [("box", F * 21 * (len(boxes) + 1)), ("side", C.c_int32 * side.size), ("void_lo", F * 3), ("void_hi", F * 3), ("shifted", F * 2), ("rounding", F), ("blur", F), ("slack", F),
                    ("margin", F), ("cell", Cell * (len(cells) + 1)), ("fence", F * 9 * (fences.shape[1] + 1) * 2), ("fence_plane", I * (fences.shape[1] + 1) * 2), ("zone_lo", F), ("zone_hi", F), ("reach", F), ("flat", F), ("shadows", F * 4 * 6), ("shadow_scale", F), ("shadow", C.c_void_p), ("wide", C.c_void_p), ("proxies", C.c_void_p), ("wavelengths", C.c_void_p), ("media", C.c_void_p), ("surfaces", C.c_void_p), *((k, C.c_void_p) for k in ARRAYS), ("nsolids", C.c_int), ("lo", F * 3), ("hi", F * 3), ("outermost", C.c_int32 * 2), ("wl0", F), ("dwl", F), ("time0", F), ("dtime", F)]
    largest = float(np.abs(s.nodes[:s.tlas_node_count, :6]).max(initial=np.abs(s.boxes[:, :6]).max(initial=np.abs(s.wires[:, [0, 1, 2, 14, 15, 16]]).max(initial=1))))
    scene = Scene(rounding=2e-6 * largest, void_lo=tuple(lo), void_hi=tuple(hi), shifted=shifted, blur=blur, slack=slack, nsolids=len(s.solid_id_to_channel_index), lo=tuple(geometry.mesh.vertices.min(0)), hi=tuple(geometry.mesh.vertices.max(0)), wl0=wl.start, dwl=wl.step, time0=time.start, dtime=time.step)
    scene.margin, scene.shadow_scale = margin, scale
    fences, planes = np.pad(fences, ((0, 0), (0, 1), (0, 0))), np.pad(planes, ((0, 0), (0, 1)))
    scene.zone_lo, scene.zone_hi, scene.reach, scene.flat = zone
    for cell, (walls, faces, here) in zip(scene.cell, cells):
        cell.here = here
        for a in range(3):
            cell.low[a], cell.high[a] = walls[a]; cell.lo[a], cell.hi[a] = walls[a] + [margin, -margin]
            cell.void_lo[a], cell.void_hi[a] = max(cell.lo[a], lo[a]), min(cell.hi[a], hi[a])
        for wall, (b, f, out) in zip(cell.side, faces):
            first, count = ints(s.boxes[b, 6:18]).reshape(6, 2)[f]
            t = ints(s.box_tris[first:first + count])
            inner, outer, surface = t[:, 10:13].T
            there = np.unique(inner + outer - here)  # one of the two is `here`
            wall.triangle, wall.surface, wall.there, wall.box, wall.face, wall.out = int(t[0, 9]), int(surface[0]) if len(set(surface)) == 1 else -2, int(there[0]) if len(there) == 1 else -1, b, f, out
    for field, a in ((scene.box, boxes), (scene.side, side), (scene.shadows, frames), (scene.fence, fences), (scene.fence_plane, planes)):
        C.memmove(C.addressof(field), np.ascontiguousarray(a).ctypes.data, a.nbytes)

    shifts, reemits = bool((np.asarray(u.model) == 2).any()), int(np.diff(m.component_offsets).max(initial=0)) > 0
    defines = dict(NW=wl.count, NT=time.count, NBOX=len(boxes), NWIRES=len(s.wires), TOP_NODES=s.tlas_node_count, STACK=stack, HAS_SHELL=int((ints(s.instances[:, 19]) >= 0).any()), NCELL=len(cells), OPEN_AXES=axes, FENCED=fenced, NFENCE=fences.shape[1] - 1, SAME_FENCES=int((fences[0, :, :8] == fences[1, :, :8]).all()),
                   SAME_AXES=sum(1 << a for a in range(3) if all((w[a] == cells[0][0][a]).all() for w, *_ in cells)), GRID=GRID, COUNT=bits, INSTANCES=len(s.instances), SOURCES=len(sources), ROWS=len(rows), MEDIA=len(m.names), SURFACES=u.count, SPEEDS=int(np.isfinite(speed).any()), HAS_WLS=int(shifts), HAS_REEMIT=int(reemits),
                   # what ptxas fuses in TriChroma's kernel, by its variant
                   FUSE_TIME=int(reemits), FUSE_REEMIT_WL=0, FUSE_REEMIT_TIME=1, FUSE_WLS_WL=1)
    return scene, arrays, defines


def outermost(geometry):
    """The numbers (first, end) of the triangles of a closed, convex solid that everything else is inside of, or None. Every ray from inside of it meets a surface."""
    v, t, solid = geometry.mesh.vertices - geometry.mesh.vertices.mean(0, dtype=float), geometry.mesh.triangles, geometry.solid_id
    hull = ConvexHull(v).volume
    for s in np.unique(solid[np.isin(t, np.flatnonzero((v == v.min(0)).any(1))).any(1)]):
        own = np.flatnonzero(solid == s)
        x = v[t[own]]
        corner = np.unique(x.reshape(-1, 3), axis=0, return_inverse=True)[1].reshape(-1, 3)
        edges = np.sort(np.concatenate([corner[:, [0, 1]], corner[:, [1, 2]], corner[:, [2, 0]]]), 1)
        closed = (np.unique(edges, axis=0, return_counts=True)[1] % 2 == 0).all()
        volume = (x[:, 0] * np.cross(x[:, 1], x[:, 2])).sum() / 6  # normals outwards; only a solid that fills the convex hull of all has the hull's volume
        if closed and abs(volume / hull - 1) < 1e-6: return int(own[0]), int(own[-1]) + 1


def inside_out(geometry):
    """The solids whose triangles wind the wrong way round, as in a mirrored placement: their surfaces name the medium inside as the one outside.
    A closed solid has a volume, and so a sign of it, however thin it is. An open one, a sheet, has a volume by its curvature and by rounding: only a large one tells."""
    x, solid = geometry.mesh.vertices[geometry.mesh.triangles].astype(float), geometry.solid_id
    per_solid = lambda w: np.bincount(solid, w)
    x -= np.column_stack([per_solid(x[:, :, a].mean(1)) / np.maximum(per_solid(None), 1) for a in range(3)])[solid, None]
    n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]) / 2
    area, sums = per_solid(np.linalg.norm(n, axis=1)), [per_solid(n[:, a]) for a in range(3)]  # of the normals: 0 for a closed solid
    closed = np.linalg.norm(sums, axis=0) < 1e-5 * area
    return np.flatnonzero(per_solid((x[:, 0] * np.cross(x[:, 1], x[:, 2])).sum(1)) / 6 < np.where(closed, -1e-9, -1e-4) * area**1.5)
