"""goop_cuda/waveform.py against GOOP's own code for the same photoelectrons, delays and charges.
usage: test_waveform.py                             random cases and the delays' distributions
       test_waveform.py choices                     the choice of the memory for the samples, alone"""
import pathlib
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from goop.config import build_delay_chain, load_run_config
from goop.kernels import RLCKernel, SERKernel
from goop.waveform import SlicedWaveform
from goop_cuda import build, waveform
from goop_cuda.waveform import FRAC, BLOCK, SCINTILLATION, SHIFTER, Delays, Pulse, draw, waveforms

DEV, C, LENGTH = "cuda", 162, 10_000
torch.manual_seed(1)


def left(edge):
    """SERKernel in float64, before its normalisation: minus the integral of the pulse from `edge` to infinity."""
    k = SERKernel()
    tau = torch.tensor([k.tau_r_ns, k.tau_f_ns, k.tau_o_ns], dtype=torch.float64)
    b = -(tau[1] - tau[0]) / (tau[2] - tau[0])
    return -((torch.stack([-1 - b, torch.ones(()), b]) * tau) * torch.exp(-edge[..., None].cpu() / tau)).sum(-1)


def exact_kernel():
    h = left(torch.arange(LENGTH * 10 + 1, dtype=torch.float64) / 10).diff() * 10
    return (h * SERKernel().kernel_adc_peak / h.abs().max()).to(DEV)


def continuous_times():
    """The default, without GOOP's 0.1 ns grid, against the pulse's average over each tick, photoelectron by photoelectron."""
    t, flight, channel, group, n_groups, weight = event_at(2000, 3000.0)
    m = waveforms(t, flight, channel, group, n_groups, C, delays=None, weight=weight).cpu()
    h = left(torch.arange(LENGTH * 10 + 1, dtype=torch.float64) / 10).diff() * 10
    y, edge = torch.zeros(len(m.adc), dtype=torch.float64), m.t0_ns.double() + torch.arange(len(m.adc) + 1)
    for x, w in zip(t.tolist(), weight.tolist()):
        y += w * left((edge - x).clamp(min=0)).diff()
    d = (m.adc.int() - (y * -25 / h.abs().max() + 29490).float().round().clamp(0, 32767).int()).abs()
    print(f"continuous times: 2000 PE, {len(d)} samples, largest difference {d.max()} ADC, unequal {(d > 0).double().mean():.1e}")
    assert d.max() <= 1 and (d > 0).double().mean() < 1e-3


def to_the_cpu():
    """to_cpu, which copies the first samples while the GPU makes the last, and .cpu() against torch's plain copy. What the caller keeps must stay as it was, also when the NUMA node is chosen anew."""
    kept, nodes = [], set()
    for k in range(48):
        torch.manual_seed(k)
        n = (1, 700, 20_000, 1_000_000)[k % 4]
        t, flight, *_, weight = event_at(n, 1e5)
        x = t, flight, torch.randint(C, (n,), device=DEV).int(), torch.randint(4, (n,), device=DEV), 4, C
        w = waveforms(*x, delays=None, weight=weight)
        if k % 10 == 9: waveform._host["late"] = float("inf")
        kept.append(([v.cpu() for v in w], w.cpu(), waveforms(*x, delays=None, weight=weight, to_cpu=(to_cpu := waveform.ToCPU()))))
        to_cpu.wait()
        nodes.add(waveform._host["node"])
        kept = kept[-7:]
        for truth, *copies in kept:
            for c in copies: assert all(torch.equal(a, b) and a.dtype == b.dtype for a, b in zip(truth, c)), k
    print(f"to the CPU: 48 events of up to {max(len(truth[0]) for truth, *_ in kept):,d} samples as on the GPU, the last seven kept; NUMA nodes chosen: {sorted(nodes)}")


def limits():
    t, zero = torch.zeros(1, device=DEV).double(), torch.zeros(1, device=DEV)
    none = waveforms(t[:0], zero[:0], zero[:0].int(), zero[:0].long(), 3, C).cpu().split()
    assert len(none) == 3 and all(len(m["adc"]) == len(m["t0_ns"]) == 0 and m["offsets"].tolist() == [0] and len(m["pe_counts"]) == C for m in none)
    for bad in ((t, C, 0), (t, 0, -1), (t, 0, 1), (torch.tensor([float("nan")], device=DEV).double(), 0, 0)):
        try:
            waveforms(bad[0], zero, zero.int() + bad[1], zero.long() + bad[2], 1, C)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def goop(t, channel, weight, kernel, pedestal, n_bits):
    """One interaction the way GOOP's simulator does it; float64 times and a float64 kernel make the pulse sums exact; the
    digitization stays in float32, whose steps of 0.002 ADC at the pedestal decide many a rounding."""
    w = SlicedWaveform.from_photons(t.clone(), channel.long(), 0.1, C, kernel_extent_ns=len(kernel) * 0.1, t0_snap_ns=1.0, weights=weight)
    w.adc = w.adc.to(kernel.dtype)
    w = w.convolve(kernel, 1.0).downsample(10)
    w.adc = w.adc.float()
    return w.digitize(pedestal, n_bits)


def compare(name, t, flight, channel, group, n_groups, weight, kernel, pulse=Pulse(), scale=1):
    """scale > 1: with a pulse that much larger, for differences below one ADC count (samples beyond 32,768 / scale ADC saturate)."""
    digits = (29490.0, 15) if scale == 1 else (32768.0, 16)
    pulse, kernel = pulse._replace(peak=pulse.peak * scale) if isinstance(pulse, Pulse) else pulse * scale, kernel * scale
    # delays and jitter are in t and weight; whole units of 2^-16 ns, so that both see the same number
    t = ((t.double() + flight) * 65536).round() / 65536
    mine = waveforms(t, torch.zeros_like(flight), channel, group, n_groups, C, delays=None, weight=weight, pulse=pulse, fine_ticks=10, pedestal=digits[0], n_bits=digits[1]).cpu().split()
    samples = off = worst = chunks = 0
    for g, m in enumerate(mine):
        s = group == g
        ref = goop(t[s], channel[s], weight[s], kernel, *digits)
        for field in ("offsets", "t0_ns", "pmt_id"):
            a, b = m[field], getattr(ref, field).cpu()
            assert a.dtype == b.dtype and torch.equal(a, b), f"{name}: {field} of interaction {g} differs"
        assert torch.equal(m["pe_counts"], torch.bincount(channel[s].long(), minlength=C).cpu())
        d = (m["adc"].to(DEV).int() - ref.adc.int()).abs()
        samples, chunks = samples + d.numel(), chunks + ref.n_chunks
        if d.numel():
            off, worst = off + int((d > 0).sum()), max(worst, int(d.max()))
    print(f"{name:42s} {len(t):9,d} PE {len(mine):3d} interactions {chunks:5d} chunks {samples:11,d} samples: largest difference {worst / scale:.3g} ADC, unequal {off / max(samples, 1):.1e}", flush=True)
    return worst, off / max(samples, 1)


def event(n, n_groups, spread, seed=0):
    """Interactions of very different brightness, channels too; a third of the light in a few late clusters."""
    torch.manual_seed(seed)
    pick = lambda k: torch.multinomial(torch.rand(k, device=DEV) ** 4 + 1e-4, n, replacement=True)
    group, channel = pick(n_groups), pick(C)
    start, late = torch.rand(n_groups, device=DEV).double() * spread, torch.rand(n_groups, 4, device=DEV).double() * spread
    t = start[group] + torch.where(torch.rand(n, device=DEV) < 0.33, late[group, torch.randint(4, (n,), device=DEV)], 0.0)
    t += build_delay_chain(load_run_config(f"{ROOT}/production/configs/doraemon_wire.yml")).sample(n, DEV)
    return t, torch.rand(n, device=DEV) * 200, channel.int(), group, n_groups, torch.normal(1.0, 0.1, (n,), device=DEV)


def small(t, channel=None, group=None, n_groups=1):
    t = torch.tensor(t, device=DEV, dtype=torch.float64)
    zero = torch.zeros(len(t), device=DEV)
    return t, zero, zero.int() if channel is None else torch.tensor(channel, device=DEV), zero.long() if group is None else torch.tensor(group, device=DEV), n_groups, zero + 1


def random_cases():
    k = exact_kernel()
    e = 2.0**-16
    limit = [0.5 + LENGTH + x for x in (0.5 - e, 0.5, 0.5 + e, 1 - e, 1, 1 + e, 1.5, 1.5 + e, 2, 2 + e, 3)]
    ok = [compare("one photoelectron", *small([12.34]), k), compare("on a tick, first and last fine bin", *small([5.0, 7.0, 7.1 + e, 7.9 + e], [0, 1, 2, 3]), k),
          compare("empty interactions", *small([3.3, 5.5], [4, 4], [1, 3], 5), k), compare("two far clusters", *small([-3.7, 1.2, 2.9e6 + 0.3, 2.9e6 + 8]), k)]
    ok += [compare(f"gap of the limit {x - 0.5 - LENGTH - 1:+.6f} ns", *small([0.5, x, x + 3]), k) for x in limit]
    ok += [compare("saturation: 20,000 PE in 30 ns", *event_at(20_000, 30.0), k)]
    ok += [compare("random event, 1 us", *event(1_000_000, 8, 1e3, 1), k), compare("random event, 100 us", *event(1_000_000, 8, 1e5, 2), k),
           compare("random event, 3 ms", *event(1_800_000, 20, 3e6, 3), k)]
    assert max(w for w, _ in ok) <= 1 and max(f for _, f in ok) < 1e-2
    # before rounding
    for scale in (30, 1000):
        compare(f"20,000 PE in 30 ns, in 1/{scale} ADC", *event_at(20_000, 30.0), k, scale=scale)
        compare(f"random event, 1 us, in 1/{scale} ADC", *event(1_000_000, 8, 1e3, 1), k, scale=scale)
    # what the reference itself loses in float32
    f32 = SERKernel(tick_ns=0.1, duration_ns=LENGTH, device=torch.device(DEV))()
    print(f"GOOP's float32 kernel against float64: largest difference {(f32 - k).abs().max():.2e} ADC per PE and fine bin, sum {f32.sum() - k.sum():+.2e}")
    compare("the same, GOOP with float32 kernel and FFT", *event(1_800_000, 20, 3e6, 3), f32)
    rlc = -25 * RLCKernel(tick_ns=0.1, device=torch.device(DEV))()
    for name, pulse in (("kernel array: SERKernel", k), ("kernel array: RLCKernel", rlc)):
        x = event(1_000_000, 8, 1e5, 2)
        assert compare(name, *x, pulse.double(), pulse.float())[0] <= 1


def event_at(n, width):
    t = torch.rand(n, device=DEV).double() * width
    return t, torch.zeros(n, device=DEV), torch.zeros(n, device=DEV).int(), torch.zeros(n, device=DEV).long(), 1, torch.normal(1.0, 0.1, (n,), device=DEV)


def ks(a, b):
    """Two-sample Kolmogorov-Smirnov distance times sqrt(n m / (n + m)); above 1.95 has probability 0.001."""
    x = torch.cat([a, b]).sort()
    step = torch.where(x.indices < len(a), 1.0 / len(a), -1.0 / len(b)).double().cumsum(0)
    step = step[torch.cat([x.values.diff() > 0, x.values.new_ones(1, dtype=torch.bool)])]
    return (step.abs().max() * (len(a) * len(b) / (len(a) + len(b))) ** 0.5).item()


def distributions(n=10_000_000):
    chain = build_delay_chain(load_run_config(f"{ROOT}/production/configs/doraemon_wire.yml"))
    none = ((1.0, 1e-9),)
    whole = Delays()
    cases = {"scintillation": (whole._replace(shifter=none, tts_fwhm=0.0), chain.delays[0]), "shifter": (whole._replace(scintillation=none, tts_fwhm=0.0), chain.delays[1]),
             "transit time": (Delays(none, none), chain.delays[2]), "all": (whole, chain.sample)}
    for i, (name, (mine, theirs)) in enumerate(cases.items()):
        a, w = draw(n, 2**40 + i, mine)
        b = theirs(n, DEV)
        d = ks(a, b)
        print(f"{name:14s} KS {d:.2f}   mean {a.double().mean():.4f} {b.double().mean():.4f}   std {a.double().std():.3f} {b.double().std():.3f}   max {a.max():.0f} {b.max():.0f}")
        assert d < 1.95
    d = ks(w, torch.normal(1.0, 0.1, (n,), device=DEV))
    print(f"{'charge':14s} KS {d:.2f}   correlation with the delay {torch.corrcoef(torch.stack([a, w]))[0, 1]:.1e}")
    assert d < 1.95
    x = event(1_000_000, 8, 1e5)[:5]
    a, b, c = (waveforms(*x, C, seed=s).adc for s in (5, 5, 6))
    assert torch.equal(a, b) and not torch.equal(a[:1_000_000], c[:1_000_000])


def mixed(n=64_000_000):
    """`fast` and `stages` per photoelectron, all combinations in one shuffled list: the delays of each against the exact distribution, a sum of two exponentials and a Gaussian."""
    law, cdf = Delays(), lambda x: torch.special.ndtr(x)
    sigma = law.tts_fwhm / 2.35482
    late = lambda t, tau: cdf(t / sigma) - torch.exp(sigma**2 / 2 / tau**2 - t / tau + torch.special.log_ndtr(t / sigma - sigma / tau))  # one exponential and the Gaussian: P(delay < t)
    def exact(t, first, stage):
        one, two = zip((first, 1 - first), (tau for _, tau in law.scintillation)), law.shifter
        if stage == 0: return cdf(t / sigma)
        if stage != 3: return sum(f * late(t, tau) for f, tau in (one if stage == SCINTILLATION else two))
        return sum(f * g * (a * late(t, a) - b * late(t, b)) / (a - b) for f, a in one for g, b in two)
    values = torch.tensor([0.23, 0.27, 0.29, 0.56], device=DEV)
    kind = torch.randint(16, (n,), device=DEV, dtype=torch.uint8)
    fast, stages = values[(kind // 4).long()], kind % 4
    def worst(f, s):
        delay, charge = draw(n, 77, fast=f, stages=s)
        d = []
        for k in range(16):
            t = delay[kind == k].double().sort().values
            F, i = exact(t, values[k // 4].double(), k % 4), torch.arange(len(t) + 1, device=DEV).double() / len(t)
            d.append(max((F - i[:-1]).max(), (i[1:] - F).max()).item() * len(t) ** 0.5)
        return max(d), charge
    d, charge = worst(fast, stages)
    print(f"mixed inputs: 16 kinds of {n / 16:.2g} photoelectrons, largest KS {d:.2f} (above 2.35 with probability 0.0005 in 16)")
    assert d < 2.35
    plain = draw(n, 77)
    assert torch.equal(charge, plain[1]) and all(torch.equal(a, b) for a, b in zip(plain, draw(n, 77, fast=0 * fast + 0.3, stages=0 * stages + 3)))
    print("the charges are those of a draw without the arrays; with fast = 0.3 and all stages the delays are too, bit for bit")
    made = {"fast 0.30 for all": lambda: worst(None, stages), "fast larger by 0.002": lambda: worst(fast + 0.002, stages), "shifter delay for all": lambda: worst(fast, stages | SHIFTER), "stages exchanged": lambda: worst(fast, stages // 2 | stages % 2 * 2)}
    text, good = (ROOT / "goop_cuda/csrc/waveform.cu").read_text(), waveform._lib
    old = "d.tau[0], a.x, a.y)"
    assert text.count(old) == 1
    path = pathlib.Path(tempfile.mkdtemp()) / "wrong.cu"; path.write_text(text.replace(old, "d.tau[0], a.y, a.y)"))
    lib = build.load(path, defines=(f"FRAC={FRAC}", f"BLOCK={BLOCK}"))
    def one_word():
        waveform._lib = lambda: lib
        try: return worst(fast, stages)
        finally: waveform._lib = good
    for name, f in (made | {"one random word for the choice and the time": one_word}).items():
        d = f()[0]
        print(f"    made wrong, {name}: KS {d:.1f}")
        assert d > 2.35, name
    for bad in (dict(fast=fast[1:]), dict(fast=fast.double()), dict(stages=stages.int()), dict(fast=fast, delays=Delays(scintillation=((1.0, 6.0),)))):
        try: draw(n, 77, **bad)
        except ValueError: continue
        raise AssertionError(f"accepted {bad}")


def choices():
    """Copies that stay slow whatever is chosen, as when the files' writer and other jobs load every NUMA node: the choices of a node must not take longer than the copies lose."""
    seconds, lost, choose = [], 0.0, waveform._choose_node
    def timed():
        began = time.perf_counter(); choose(); seconds.append(time.perf_counter() - began)
        waveform._host["rate"] = 1e15
    waveform._choose_node = timed
    waveform._host.update(late=float("inf"), spent=0.0)
    x = torch.zeros(1 << 26, dtype=torch.uint8, device=DEV)
    for _ in range(600):
        to_cpu = waveform.ToCPU(); to_cpu.send(x)
        began = time.perf_counter(); to_cpu.wait(); lost += time.perf_counter() - began
    waveform._choose_node, waveform._host["late"] = choose, float("inf")
    print(f"600 slow copies lost {lost:.1f} s; {len(seconds)} choices of the memory took {sum(seconds):.1f} s, {sum(seconds[1:]):.1f} s without the first")
    assert sum(seconds[1:]) <= lost, "more time for choosing than there was to gain"


if __name__ == "__main__":
    print(torch.cuda.get_device_name(0))
    if sys.argv[1:2] == ["choices"]: choices()
    else:
        limits()
        to_the_cpu()
        choices()
        continuous_times()
        random_cases()
        distributions()
        mixed()
