"""The optical constants of the physical mode, an option that is off by default (docs/PHYSICAL.md): every number and its source.

    detector = optics.physical(detector)   # any flattened Chroma detector with chroma-lar's names of materials and surfaces -> a copy with these constants
    wavelength = optics.LINE[k]            # argon's light: k uniform in 0 .. 4095
    n = photons * optics.SOURCE_FACTOR     # mean number to trace, in place of photons * 0.12

nm, mm, ns."""
import copy

import numpy as np
from chroma.geometry import Surface
from scipy.spatial import cKDTree

C, HC = 299.792458, 1239.84198  # mm/ns, eV nm
WAVELENGTHS = np.arange(60, 1000, 1, dtype=np.float32)  # the grid of all tables, for the transport too: Chroma's 5 nm are too coarse for argon near 118 nm
BLUE = 425.0  # what the coating emits, SBND detector paper (arXiv 2610.11782) section 7.1. Chroma draws from a table, so photons get BLUE to BLUE + 1 ...
_AT = np.where(WAVELENGTHS == BLUE + 1, BLUE, WAVELENGTHS).astype(float)  # ... and every table is flat there: all blue photons have the same constants
_EV = HC / _AT

# Argon at 90 K. LArSoft, lardataalg/DetectorInfo/larproperties.fcl: RIndex*, RayleighSpectrum (both from Babicz et al., arXiv 2002.09346), AbsLength*
_E = [1.18626, 1.68626, 2.18626, 2.68626, 3.18626, 3.68626, 4.18626, 4.68626, 5.18626, 5.68626, 6.18626, 6.68626, 7.18626, 7.68626, 8.18626, 8.68626, 9.18626, 9.68626, 10.1863, 10.6863, 11.1863]
_INDEX = [1.24664, 1.2205, 1.22694, 1.22932, 1.23124, 1.23322, 1.23545, 1.23806, 1.24116, 1.24489, 1.24942, 1.25499, 1.26197, 1.2709, 1.28263, 1.29865, 1.32169, 1.35747, 1.42039, 1.56011, 2.16626]
_RAYLEIGH = [1200800, 390747, 128633, 54969.1, 27191.8, 14853.7, 8716.9, 5397.42, 3481.37, 2316.51, 1577.63, 1092.02, 763.045, 534.232, 371.335, 252.942, 165.38, 99.9003, 51.2653, 17.495, 0.964341]  # cm
_ABSORPTION = [8, 9], [8000, 2000]  # cm
# Its scintillation line. The measurement: Heindl et al., EPL 91 (2010) 62002 (arXiv 1511.07718), figure 1, liquid argon at 85 K: light power per nm at 116, 117 ... 147 nm, read from the
# figure's vector graphics and averaged over 1 nm. Peak 126.8 nm, width 7.8 nm. Beyond 147 nm: xenon that was in their argon, and 0.06% of the light.
_POWER = [546, 588, 632, 1020, 1350, 2010, 3020, 4420, 6150, 7650, 8600, 9040, 8270, 6970, 5550, 4180, 3060, 2130, 1460, 1030, 731, 515, 364, 252, 171, 113, 74.7, 46.9, 30.5, 19.5, 13.3, 10.5]
_NM_LINE = np.arange(116, 148)[::-1]
_MEASURED = HC / _NM_LINE, np.array(_POWER)[::-1] * _NM_LINE**3.0  # photons per eV: one factor of the wavelength for photons instead of power, two for eV instead of nm
# SBND's code: the same file as above, FastScint* = SlowScint* (J. Chem. Phys. 91 (1989) 1469), photons per eV. 17.7 nm wide
_LINE = [7.2, 7.9, 8.3, 8.6, 8.9, 9.1, 9.3, 9.6, 9.7, 9.8, 10, 10.2, 10.3, 10.6, 11, 11.6, 11.9], [0, .04, .12, .27, .44, .62, .80, .91, .92, .85, .70, .50, .31, .13, .04, .01, 0]
SHORTEST = 118.0  # nm: the line is cut there; below, neither the line nor argon's index is measured
# Reflectivities. SBND, sbndcode opticalproperties_sbnd.fcl: ReflectiveSurface* of STEEL_STAINLESS_Fe7Cr2Ni and G10
_ES = [1.77, 2.0675, 2.481, 2.819, 2.953, 3.1807, 3.54, 4.135, 4.962, 5.39, 7., 15.]
_STEEL = [0.66, 0.64, 0.62, 0.60, 0.59, 0.57, 0.53, 0.47, 0.39, 0.36, 0.27, 0.25]
_G10 = [0.393, 0.405, 0.404, 0.352, 0.323, 0.243, 0.127, 0.065, 0.068, 0.068, 0.0, 0.0]
# Metals at normal incidence from n and k (refractiveindex.info): 128 nm Werner et al. 2009, from 190 nm Johnson and Christy 1972
_NM = [128, 190, 225, 250, 275, 300, 325, 350, 375, 400, 425, 450, 475, 500, 525, 550, 600]
_GOLD = [.24141, .226, .296, .345, .385, .386, .388, .385, .398, .407, .408, .408, .407, .475, .666, .792, .910]
_COPPER = [.22624, .331, .401, .374, .334, .346, .382, .406, .436, .469, .510, .538, .558, .578, .595, .624, .821]
# The PMT window's coating (TPB): it absorbs everything below 390 nm and nothing above 400 nm (the onset of its excitation is "around 410 nm", Francini et al., arXiv 1304.6117).
# 70% of blue light pass (SBND light paper, arXiv 2406.07514 section 4); that the rest is reflected diffusely, not absorbed, is our choice.
_COATED, THROUGH = np.interp(_AT, [390, 400], [1, 0]), 0.70

QE = 0.12          # photoelectrons per 128 nm photon at normal incidence on the middle of a coated window: Bonesini et al., arXiv 1807.07123 section 6.4 (0.11 to 0.15)
SEEN = 0.4782      # of these photons are detected in the transport, within 10 mm of the middle of a window, statistical error 0.0001. Depends on the constants of argon, glass and window and on the PMT's shape
SOURCE_FACTOR = QE / SEEN
# Relative standard deviation of one photoelectron's charge, `jitter` of waveform.py: SBND light paper, figure 4, from the statistics of the first dynode; the ten gains there give 0.222.
# Measured on the same type of PMT: 0.35 +- 0.03 at 300 K, 0.46 +- 0.11 at 87 K (ICARUS, arXiv 1807.08577 section 5.2)
CHARGE_SPREAD = 0.22


def index(wl):
    """Argon's refractive index, eq. 6.2 and 6.4 of Babicz et al., from which _INDEX was made; the group velocity needs its slope."""
    x = 0.334 + 0.100 * wl**2 / (wl**2 - 106.6**2) + 0.008 * wl**2 / (wl**2 - 908.3**2)
    return np.sqrt(1 + 3 * x / (3 - x))


def group_velocity(wl):
    """Of light in argon; constant beyond 111 and 700 nm, where the formula runs into its resonances and we have no light.
    Babicz et al. measured 7.46 +- 0.08 ns/m where the pulses of argon's whole line reach half their height, and fitted the formula as if that were light of 128 nm. With LINE that is right:
    its arrival times are densest at 7.46 ns/m, and their method applied to it gives 7.4 to 7.7. Its median, 7.79, is not what they measured."""
    wl, h = np.clip(wl, 111.0, 700.0), 1e-3
    return C / (index(wl) - wl * (index(wl + h) - index(wl - h)) / (2 * h))


def emission(line, count=4096):
    """`count` equally likely wavelengths: the middles, in probability, of equal parts of a line above SHORTEST."""
    e = np.linspace(line[0][0], HC / SHORTEST, 200_001)
    y = np.interp(e, *line)
    below = np.concatenate([[0], np.cumsum(y[1:] + y[:-1])])
    return (HC / np.interp((np.arange(count) + 0.5) / count, below / below[-1], e)).astype(np.float32)


LINE, LINE_SBND = emission(_MEASURED), emission(_LINE)

# What changes, by the names that chroma-lar gives. {} and None: known, and kept as it is.
MATERIALS = dict(
    liquid_argon=dict(refractive_index=np.interp(_EV, _E, _INDEX), scattering_length=10 * np.interp(_EV, _E, _RAYLEIGH), absorption_length=10 * np.interp(_EV, *_ABSORPTION)),
    glass=dict(absorption_length=np.interp(_AT, [280, 300, 350, 420], [1e-4, 1, 1e3, 1.5e3])),  # opaque to VUV: the table in chroma-lar's glass.py; from 420 nm its value of today
    vacuum={}, steel={})
_none = np.zeros(len(_AT))
SURFACES = {  # specular, diffuse; the rest is absorbed
    "polished_steel": (np.interp(_EV, _ES, _STEEL), _none), "gold": (np.interp(_AT, _NM, _GOLD), _none), "copper": (np.interp(_AT, _NM, _COPPER), _none), "FR-4": (_none, np.interp(_EV, _ES, _G10)),
    "averaged_pixel": "a mixture of gold, copper and FR-4", "perfect_pmt_photocathode": None, "glossy_surface": None, "reflect00": None}


def _material(old):
    if old.name not in MATERIALS: raise ValueError(f"no physical constants for the material {old.name!r}")
    new = copy.copy(old)
    for name, values in MATERIALS[old.name].items(): new.set(name, values, WAVELENGTHS)
    # The speed of light in it: measured in argon; elsewhere (1.6 mm of glass, the inside of a PMT, never steel) c/n
    n = np.interp(WAVELENGTHS, *old.refractive_index.T)
    new.set("group_velocity", group_velocity(_AT) if old.name == "liquid_argon" else C / n, WAVELENGTHS)
    return new


def _shares(surface):
    """Of gold, copper and FR-4 in chroma-lar's averaged pixel plane, from its reflectivities, which are the mean of these."""
    specular, diffuse = (np.unique(getattr(surface, k)[:, 1]) for k in ("reflect_specular", "reflect_diffuse"))
    if len(specular) != 1 or len(diffuse) != 1: raise ValueError(f"{surface.name!r} is not chroma-lar's: it depends on the wavelength")
    shares = np.linalg.solve([[1, 1, 1], [0.24141, 0.22624, 0], [0, 0, 0.05]], [1, specular[0], diffuse[0]])  # surfaces.py: gold, copper, fr4
    if shares.min() < -1e-4: raise ValueError(f"{surface.name!r} is not a mixture of chroma-lar's gold, copper and FR-4: {shares}")
    return shares


def _surface(old):
    if old is None: return None
    if old.name not in SURFACES: raise ValueError(f"no physical constants for the surface {old.name!r}")
    if SURFACES[old.name] is None: return old
    if old.name == "averaged_pixel": specular, diffuse = (sum(s * SURFACES[k][i] for s, k in zip(_shares(old), ("gold", "copper", "FR-4"))) for i in (0, 1))
    else: specular, diffuse = SURFACES[old.name]
    new = copy.copy(old)
    for name, values in dict(reflect_specular=specular, reflect_diffuse=diffuse, absorb=1 - specular - diffuse).items(): new.set(name, values, WAVELENGTHS)
    return new


def coated_window():
    """Chroma's wavelength-shifting surface: every absorbed photon comes out again, isotropic over the full sphere and blue."""
    s = Surface("tpb_window", model=2)
    for name, values in dict(absorb=_COATED, reemit=np.ones(len(_AT)), reflect_diffuse=(1 - _COATED) * (1 - THROUGH), reemission_cdf=WAVELENGTHS > BLUE).items(): s.set(name, values, WAVELENGTHS)
    return s


def _in_front(solid):
    """The bare triangles between glass and argon whose nearest neighbour inside the glass is photocathode: the window of a PMT."""
    bare = np.array([s is None and {a.name, b.name} == {"glass", "liquid_argon"} for s, a, b in zip(solid.surface, solid.material1, solid.material2)])
    cathode = np.array([s is not None and s.detect[:, 1].max() > 0 for s in solid.surface])
    if not cathode.any(): return cathode
    if not bare.any(): raise ValueError("a photocathode without a bare glass window to coat")
    middle, window = solid.mesh.get_triangle_centers(), bare.copy()
    window[bare] = cathode[~bare][cKDTree(middle[~bare]).query(middle[bare])[1]]
    return window


def physical(detector):
    """A copy of a flattened Chroma detector with the constants above and coated PMT windows; the geometry and `detector` stay as they are.
    ValueError for a material or surface that is not known here. `wavelengths` of the copy is the grid that its tables need."""
    new = {}
    def swap(x, make):  # one new object for each old one
        if id(x) not in new: new[id(x)] = make(x)
        return new[id(x)]
    coat = coated_window()
    def coated(old):
        solid, window = copy.copy(old), _in_front(old)
        solid.material1, solid.material2 = (np.array([swap(m, _material) for m in x], object) for x in (old.material1, old.material2))
        solid.surface = np.array([coat if w else swap(s, _surface) for w, s in zip(window, old.surface)], object)
        solid.unique_materials, solid.unique_surfaces = list({*solid.material1, *solid.material2}), list({*solid.surface})
        return solid
    d = copy.copy(detector)
    d.solids = [swap(s, coated) for s in detector.solids]
    d.detector_material = swap(detector.detector_material, _material)
    d.wireplanes = [w | dict(surface=swap(w["surface"], _surface), material_inner=swap(w["material_inner"], _material), material_outer=swap(w["material_outer"], _material)) for w in getattr(detector, "wireplanes", None) or []]
    d.wavelengths = WAVELENGTHS
    d.__dict__.pop("mesh", None)  # or flatten does nothing
    d.flatten()
    return d
