"""goop_cuda/optics.py: tables, window, pixel plane, line, refusals. Needs chroma-lar, no GPU."""
import copy
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests/cuda")]
import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import curve_fit
from chroma.geometry import Surface, vacuum
from chroma.triton.engine import scene
from goop_cuda import optics

scene.standard_wavelengths = optics.WAVELENGTHS  # TriChroma's engine takes no other grid
CONFIG = dict(wire="detector_config_reflect_reflect3wires", pixel="detector_config_pixel")


def build(readout, **parts):
    from chroma_lar.geometry import build_detector_from_config
    return build_detector_from_config(CONFIG[readout], flatten=True, **parts)


def named(items): return {x.name: x for x in items if x is not None}


def constants():
    from chroma_lar.geometry.pmt import split_pmt_profile
    import scenes
    at = lambda table, wl: float(np.interp(wl, *table.T))
    for readout in CONFIG:
        today = build(readout); before = copy.deepcopy((today.unique_materials, today.unique_surfaces)); index = today.surface_index.copy()
        d = optics.physical(today)
        for old, new in zip(before[0] + before[1], today.unique_materials + today.unique_surfaces):
            assert old is new is None or all(np.array_equal(v, vars(new)[k]) for k, v in vars(old).items() if isinstance(v, np.ndarray)), "the given detector has changed"
        assert np.array_equal(index, today.surface_index) and np.array_equal(d.mesh.vertices, today.mesh.vertices) and np.array_equal(d.mesh.triangles, today.mesh.triangles)
        for k in ("material1_index", "material2_index"):  # the same materials at every triangle, the same surfaces but for the windows
            assert [d.unique_materials[i].name for i in getattr(d, k)[::97]] == [today.unique_materials[i].name for i in getattr(today, k)[::97]]
        name = lambda g: np.array([getattr(s, "name", "-") for s in g.unique_surfaces] + ["-"])[g.surface_index]
        window = name(d) == "tpb_window"
        assert (name(d)[~window] == name(today)[~window]).all() and (name(today)[window] == "-").all()
        # chroma-lar's own rule for a coated window: higher than the photocathode's edge
        n_pmt, pmt = d.num_channels(), next(s for s in today.solids if len(s.mesh.triangles) > 1000)
        bare = np.array([s is None for s in pmt.surface])
        rule = bare & (pmt.mesh.get_triangle_centers()[:, 1] > split_pmt_profile()[1] * 4.38 / 8)
        solid = today.solid_id[window]
        assert window.sum() == n_pmt * rule.sum() and all(np.array_equal(window[today.solid_id == i], rule) for i in np.unique(solid)) and len(np.unique(solid)) == n_pmt

        m, s = named(d.unique_materials), named(d.unique_surfaces)
        argon, steel = m["liquid_argon"], s["polished_steel"]
        print(f"{readout}: {n_pmt} windows of {rule.sum()} triangles;  at 128 / 425 nm")
        for label, table in (("argon index", argon.refractive_index), ("argon scattering mm", argon.scattering_length), ("argon absorption mm", argon.absorption_length), ("argon speed mm/ns", argon.group_velocity), ("glass absorption mm", m["glass"].absorption_length),
                             ("glass speed", m["glass"].group_velocity), ("steel", steel.reflect_specular), *((k, v) for x in ("averaged_pixel",) if x in s for k, v in (("plane specular", s[x].reflect_specular), ("plane diffuse", s[x].reflect_diffuse))), ("window absorbs", s["tpb_window"].absorb), ("window reflects", s["tpb_window"].reflect_diffuse)):
            print(f"    {label:20s} {at(table, 128):12.5g} {at(table, 425):12.5g}")
            assert at(table, 425) == at(table, 425.5) == at(table, 426), "not flat where the blue photons are"
        assert all(w["surface"] is steel and w["material_outer"] is argon for w in d.wireplanes) and len(d.wireplanes) == (6 if readout == "wire" else 0)
        if "averaged_pixel" in s:  # chroma-lar's formula with the same shares of the area
            from chroma_lar.geometry.pixelplane import compute_averaged_pixel_surface
            made = {}
            for k in ("gold", "copper", "FR-4"):
                made[k] = x = Surface(k); spec, diff = optics.SURFACES[k]
                for f, v in dict(reflect_specular=spec, reflect_diffuse=diff, absorb=1 - spec - diff).items(): x.set(f, v, optics.WAVELENGTHS)
            import yaml, chroma_lar
            pads = yaml.safe_load(open(pathlib.Path(chroma_lar.__file__).parent / "config/detector_config_pixel.yaml"))["pixel"]
            truth = compute_averaged_pixel_surface(made["gold"], made["FR-4"], pads["pad_size"], pads["chamfer_radius"], pads["pitch"], shield_surface=made["copper"])
            worst = max(abs(getattr(truth, f)[:, 1] - getattr(s["averaged_pixel"], f)[:, 1]).max() for f in ("reflect_specular", "reflect_diffuse", "absorb"))
            print(f"    pixel plane against chroma-lar's own average: largest difference {worst:.1e}")
            assert worst < 1e-5
        compiled = scene.compile_scene(d)
        assert compiled.optics.wavelength_grid.count == len(optics.WAVELENGTHS)
        refused("twice", optics.physical, d)
    odd = copy.copy(today); odd.solids = [copy.copy(x) for x in today.solids]
    odd.solids[0].surface = np.array([Surface("velvet")] * len(odd.solids[0].surface), object); refused("an unknown surface", optics.physical, odd)
    refused("unknown materials", optics.physical, scenes.blobs().detector)

    # The formula behind the speed: SBND's table of the index, Babicz's measured speed, and the 1 nm grid against the formula itself
    e, n = np.array(optics._E), np.array(optics._INDEX); use = optics.HC / e > 122
    v = optics.group_velocity(128.0); fine = np.linspace(optics.SHORTEST, 650, 200_001)
    off = np.abs(np.interp(fine, *argon.group_velocity.T) / optics.group_velocity(fine) - 1); away = np.abs(fine - optics.BLUE - 1) > 1.01
    print(f"index: formula against SBND's table above 122 nm: largest difference {np.abs(optics.index(optics.HC / e) - n)[use].max():.4f};  speed at 128 nm {v:.2f} mm/ns, measured 134.0 +- 1.4;  1 nm grid against the formula {off[away].max():.1e} of the speed")
    assert np.abs(optics.index(optics.HC / e) - n)[use].max() < 0.002 and abs(v - 134.0) < 1.4 and off[away].max() < 2e-3

    # Babicz's 7.46 +- 0.08 ns/m is where the arrival times of argon's whole line are densest: the middle of the shortest interval with a fifth of the light
    def densest(line, factor=1.0): s = np.sort(1e3 / factor / np.interp(line, *argon.group_velocity.T)); n = len(s) // 5; i = (s[n:] - s[:-n]).argmin(); return (s[i] + s[i + n]) / 2
    median = np.median(1e3 / np.interp(optics.LINE, *argon.group_velocity.T)); right, wrong = densest(optics.LINE), dict(fitted_to_the_median=densest(optics.LINE, median / 7.46), SBND_line=densest(optics.LINE_SBND))
    print(f"speed: the light of the line arrives most densely at {right:.3f} ns/m, measured 7.46 +- 0.08 (median {median:.3f});  wrong on purpose: " + ", ".join(f"{k} {v:.3f}" for k, v in wrong.items()))
    assert abs(right - 7.46) < 0.08 and all(abs(v - 7.46) > 0.24 for v in wrong.values())

    # The lines: 4096 wavelengths against the exact integral of each spectrum
    top = optics.HC / optics.SHORTEST
    for name, table, drawn in (("Heindl's, the default", optics._MEASURED, optics.LINE), ("SBND's code", optics._LINE, optics.LINE_SBND)):
        knots = np.unique(np.concatenate([[x for x in table[0] if x < top], [top], optics.HC / np.sort(drawn)[::-1].astype(float)]))
        y = np.interp(knots, *table); cdf = np.concatenate([[0], np.cumsum((y[1:] + y[:-1]) / 2 * np.diff(knots))]); whole = trapezoid(table[1], table[0])
        ranks = np.sort(np.interp(optics.HC / drawn.astype(float), knots, cdf / cdf[-1])); worst = np.abs(ranks * 4096 - np.arange(4096) - 0.5).max()
        slow = trapezoid(np.interp(x := np.linspace(table[0][0], top, 400_001), *table) / optics.group_velocity(optics.HC / x), x) / cdf[-1]
        print(f"line, {name}: {drawn.min():.2f} to {drawn.max():.2f} nm, mean {drawn.mean(dtype=float):.2f}, median {np.median(drawn):.2f}; {1 - cdf[-1] / whole:.4f} of it is below {optics.SHORTEST:.0f} nm and left out; "
              f"each of the 4096 is off its place by at most {worst:.3f} of 1/4096;  mean delay per length {np.mean(1 / optics.group_velocity(drawn.astype(float))):.6f} ns/mm, exact {slow:.6f}")
        assert worst < 0.1 and drawn.min() >= optics.SHORTEST and abs(np.mean(1 / optics.group_velocity(drawn.astype(float))) / slow - 1) < 1e-4
    # Heindl's table against the paper's own two numbers, 126.8 and 7.8 nm
    nm = optics._NM_LINE[::-1]
    (_, middle, sigma, _), _ = curve_fit(lambda x, a, m, s, b: a * np.exp(-((x - m) / s) ** 2 / 2) + b, nm, optics._POWER, (9000, 127, 3, 0))
    print(f"line: a Gaussian through the table has its middle at {middle:.2f} nm and a full width of {2.3548 * sigma:.2f} nm")
    assert abs(middle - 126.8) < 0.2 and abs(2.3548 * sigma - 7.8) < 0.2
    print("constants: PASSED")


def refused(what, f, *x):
    try: f(*x)
    except ValueError as error: print(f"    refused, {what}: {error}")
    else: raise AssertionError(f"{what} was accepted")


if __name__ == "__main__":
    constants()
