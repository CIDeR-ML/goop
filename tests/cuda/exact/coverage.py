"""Which branches of the physics and the geometry do photons reach? TriChroma's own rounds, one step at a time, every step classified."""
import torch

from chroma.triton.engine.api import TERMINAL, DevicePhotons

M = 0xFFFFFFFF
NEVER = {"Rayleigh: polar angle 0": "needs a uniform below 2^-24, which TriChroma's generator does not give"}


def uniforms(ids, seed, key, block):
    """TriChroma's uniforms4: Philox-4x32-10(seed; id, id >> 32, key, block)."""
    c0, c1, c2, c3, k0, k1 = ids & M, ids >> 32 & M, key.long(), torch.full_like(ids, block), seed, 0
    for _ in range(10):
        a, b = c0 * 0xD2511F53, c2 * 0xCD9E8D57
        c0, c1, c2, c3 = b >> 32 & M ^ c1 ^ k0, b & M, a >> 32 & M ^ c3 ^ k1, a & M
        k0, k1 = k0 + 0x9E3779B9 & M, k1 + 0xBB67AE85 & M
    return [((c >> 9).double() + 0.5) * 2.0**-23 for c in (c0, c1, c2, c3)]


def lookup(engine, table, row, wavelength):
    x = torch.nan_to_num((wavelength.double() - engine.wl_start) / engine.wl_step).clamp(0, engine.nw - 1)
    j = x.long().clamp(max=engine.nw - 2)
    t = table.view(-1, engine.nw)
    a, b = t[row.long(), j].double(), t[row.long(), j + 1].double()
    return a + (x - j) * (b - a)


def coverage(engine, photons, first=0, max_steps=1000):
    """{branch: number of steps that took it}"""
    pos, d, pol, wavelength, t, flags, last = (x.clone() for x in photons)
    n = len(pos)
    ids = torch.arange(first, first + n, device="cuda")
    p = DevicePhotons(pos=pos, dir=d, pol=pol, wavelengths=wavelength, t=t, flags=flags, last_hit_triangles=last, ids=ids, weights=torch.ones(n, device="cuda"),
                      evidx=torch.zeros(n, dtype=torch.int32, device="cuda"))
    count = {}

    def add(**masks):
        for name, m in masks.items():
            name = name.replace("__", ": ").replace("_", " ")
            count[name] = count.get(name, 0) + int(m.sum())

    ws = engine._buffers(n)
    steps, cursor, norm, renorm = torch.zeros(n, dtype=torch.int32, device="cuda"), ids.int(), torch.full((n,), -1, dtype=torch.int32, device="cuda"), torch.zeros(1, dtype=torch.int32, device="cuda")
    live = torch.nonzero((flags & torch.tensor(TERMINAL - 2**32, device="cuda")) == 0).flatten().int()
    add(input__already_ended=torch.tensor(n - len(live)))
    ws["last_wire"][:n] = -1
    ws["bulk"][0][:len(live)], cur, alive = live, 0, len(live)
    ws["bulk_count"][0].fill_(alive)
    solids = len(engine.solid_offsets) - 1
    box, mirrored, enclosing = (torch.zeros(solids, dtype=torch.bool, device="cuda") for _ in range(3))
    box[list(engine.scene.box_solids)] = True
    solid = engine.instances[:, 16].contiguous().view(torch.int32).long()
    mirrored[solid[engine.instances[:, 12] < 0]] = True
    enclosing[solid[engine.instances[:, 19].contiguous().view(torch.int32) >= 0]] = True
    dot = lambda a, b: (a.double() * b.double()).sum(1)
    while alive:
        row = ws["bulk"][cur][:alive].long()
        d, pol, wl, step, wire, id = p.dir[row], p.pol[row], p.wavelengths[row], steps[row], ws["last_wire"][row], ids[row]
        p.flags[row] = 0
        ws["bulk_count"][1 - cur].zero_()
        engine._boundary_round(ws["bulk"][cur], ws["bulk_count"][cur], alive, n, p, steps, cursor, norm, renorm, ws["bulk"][1 - cur], ws["bulk_count"][1 - cur], max_steps, False)
        d, pol = d / d.norm(dim=1)[:, None], pol / pol.norm(dim=1)[:, None]
        f, after = p.flags[row], p.last_hit_triangles[row]
        dist, tri, normal, (inner, outer, s) = ws["hit_t"][:alive], ws["hit_tri"][:alive], ws["hit_n"][:alive], ws["hit_codes"][:alive].unbind(1)
        bit = lambda b: (f & b) != 0
        nan = f < 0
        met = ~nan & (tri != -1)
        cos = -dot(normal, d)
        inc, oth = torch.where(cos > 0, outer, inner), torch.where(cos > 0, inner, outer)
        inc, oth = torch.where(met, inc, 0), torch.where(met, oth, 0)
        alen, slen = lookup(engine, engine.absorption, inc, wl), lookup(engine, engine.scattering, inc, wl)
        bulk = met & (bit(2) | bit(16) | bit(512))
        add(NaN=nan, leaves_the_world=~nan & (tri == -1), bulk__absorbed=met & bit(2), bulk__Rayleigh=met & bit(16), bulk__re_emitted=met & bit(512), bulk__absorption_length_0=bulk & (alen == 0),
            bulk__scattering_length_0=bulk & (slen == 0), wavelength__below_the_table=met & (wl < engine.wl_start), wavelength__above_the_table=met & (wl > engine.wl_start + (engine.nw - 1) * engine.wl_step),
            wavelength__last_entry=met & (wl == engine.wl_start + (engine.nw - 1) * engine.wl_step), last_step=(steps[row] >= max_steps) & ~(f & 15).bool() & ~nan)
        add(**{"Rayleigh__polarization_along_z": met & bit(16) & ((1 - pol[:, 2].double() ** 2).clamp(min=0).sqrt() < 1e-5)})
        if engine.has_reemit:
            first_component = engine.comp_offsets[inc.long()]
            many = engine.comp_offsets[inc.long() + 1] - first_component
            u = uniforms(id, engine.seed, step, 4)
            safe = first_component.clamp(max=len(engine.comp_abs) - 1)
            absorbed = met & (many > 0) & (bit(2) | bit(512))
            one = u[0] < alen / lookup(engine, engine.comp_abs, safe, wl)
            add(re_emission__first_component=absorbed & one, re_emission__another_component=absorbed & ~one, re_emission__fails=absorbed & bit(2))
        # geometry
        on = met & (after == tri) & ~bulk
        is_wire, mesh = on & (tri == -2), on & (tri >= 0)
        of = engine.triangle_solid(tri.clamp(min=0))
        add(triangle__of_a_box=mesh & box[of], triangle__of_a_mesh=mesh & ~box[of], triangle__of_a_mirrored_mesh=mesh & ~box[of] & mirrored[of], triangle__of_an_enclosing_mesh=mesh & ~box[of] & enclosing[of],
            triangle__from_inside=mesh & (cos <= 0), triangle__from_outside=mesh & (cos > 0), triangle__box_face_at_distance_0=mesh & box[of] & (dist == 0), triangle__normal_incidence=mesh & (cos.abs() == 1),
            triangle__zero_normal=mesh & (dot(normal, normal) == 0), distance__below_a_micron=on & (dist < 1e-3), distance__above_100_m=on & (dist > 1e5))
        if engine.n_wires:
            r = engine.wires[:engine.n_wires]
            wire_hit = ws["hit_wire"][:alive]
            w = r[torch.where(is_wire, wire_hit >> 20, 0).long()]
            du, dn = dot(d, w[:, 3:6]).abs(), dot(d, w[:, 9:12]).abs()
            add(wire__from_outside=is_wire & (cos > 0), wire__from_inside=is_wire & (cos <= 0), wire__from_its_surface=is_wire & (dist == 1e-4), wire__skipped_after_leaving_it=~nan & (wire >= 0),
                wire__ray_across=is_wire & (du < 1e-7), wire__ray_in_the_plane=is_wire & (dn <= 1e-7), wire__tangent=is_wire & (cos.abs() < 1e-2),
                wire__absorbed=is_wire & bit(8), wire__diffuse=is_wire & bit(32), wire__mirror=is_wire & bit(64), wire__passed=is_wire & ~(bit(8) | bit(32) | bit(64) | bit(128)), wire__re_emitted=is_wire & bit(128))
        # surfaces
        q = s.clamp(min=0)
        absorb, detect, diffuse, specular = (lookup(engine, x, q, wl) for x in (engine.s_absorb, engine.s_detect, engine.s_diffuse, engine.s_specular))
        u = uniforms(id, engine.seed, step, 1)
        default, wls = on & (s >= 0) & (engine.s_model[q.long()] == 0), on & (s >= 0) & (engine.s_model[q.long()] == 2)
        mirror = default & ~(bit(4) | bit(8) | bit(32)) & (u[0] < absorb + detect + diffuse + specular)
        through = default & ~(bit(4) | bit(8) | bit(32)) & ~mirror
        add(no_surface=on & (s < 0), default_surface__absorbed=default & bit(8), default_surface__detected=default & bit(4), default_surface__diffuse=default & bit(32), default_surface__mirror=mirror, default_surface__passed=through)
        if engine.has_wls:
            add(shifter__absorbed=wls & bit(8), shifter__re_emitted=wls & bit(128), shifter__diffuse=wls & bit(32), shifter__passed=wls & bit(256), shifter__mirror=wls & ~(bit(8) | bit(128) | bit(32) | bit(256)))
        for k in range(3):
            a = uniforms(id, engine.seed, step, 8 + k)
            z, phi = 2 * a[1] - 1, 2 * torch.pi * a[0]
            c = torch.stack([(1 - z * z).sqrt() * phi.cos(), (1 - z * z).sqrt() * phi.sin(), z], 1)
            again = (again if k else on & bit(32)) & (a[2] >= dot(c, normal).abs())
            add(**{f"diffuse__{('first', 'second', 'third')[k]}_direction_rejected": again})
        # Fresnel
        go = on & (s < 0) | through | (wls & bit(256))
        n1, n2 = lookup(engine, engine.rindex, inc, wl), lookup(engine, engine.rindex, oth, wl)
        total = (n1 / n2) ** 2 * (1 - cos**2) > 1
        side = torch.linalg.cross(d.double(), normal.double())
        length = side.norm(dim=1)
        s_part = dot(torch.where((length < 1e-6)[:, None], pol.double(), side / length[:, None]), pol) ** 2
        add(Fresnel__total_reflection=go & total, Fresnel__reflected=go & ~total & bit(64), Fresnel__refracted=go & ~bit(64) & (n1 != n2), Fresnel__same_index=go & (n1 == n2),
            Fresnel__s=go & (u[2] < s_part), Fresnel__p=go & (u[2] >= s_part), Fresnel__normal_incidence=go & (length < 1e-6), Fresnel__grazing=go & (cos.abs() < 1e-3))
        cur, alive = 1 - cur, int(ws["bulk_count"][1 - cur].item())
    return count
