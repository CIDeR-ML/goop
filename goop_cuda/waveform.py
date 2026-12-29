"""Photoelectrons -> digitized waveforms on the GPU: what GOOP's production makes per interaction (SlicedWaveform.from_photons, convolve,
downsample, digitize at 10 fine bins per 1 ns tick), without the fine grid and the FFT.

The pulse is a sum of three exponentials and a sample is the pulse's average over 1 ns, so three numbers per chunk carry everything that
earlier photoelectrons do to later samples. All chunks lie end to end in one array of ticks that is cut into blocks. The state at a block's
start comes from the sums of the blocks before it, within the pulse's length; so all blocks run at once, and since a chunk ends no earlier
than the last pulse in it, no chunk reaches into the next one."""
import ctypes
import functools
import glob
import math
import pathlib
import platform
import time
from typing import NamedTuple

import torch

from . import build

FRAC = 16    # times are integers in units of 2^-16 ns = 15 fs
BLOCK = 64   # ticks
SCINTILLATION, SHIFTER = 1, 2  # the stages of a photoelectron's delay
FINE = 10    # GOOP's fine bins per tick; the length of a PMT's last chunk depends on them
# What differs from GOOP, see "Switches" in README.md; without all four the same torch seed gives GOOP's output bit for bit.
#   own_draws      delays and charges from Philox in one kernel, instead of torch's generators
#   float64_times  chunks and bins from times in units of 2^-16 ns, instead of float32
#   no_grid        times not floored to 0.1 ns
#   recursion      exact recursion for the three exponentials, instead of an FFT with a sampled float32 kernel
CHANGES = "own_draws", "float64_times", "no_grid", "recursion"


class Pulse(NamedTuple):
    """GOOP's SERKernel. `peak` is the ADC value of the largest average over one fine bin."""
    rise: float = 0.796
    fall: float = 10.951
    overshoot: float = 651.44
    peak: float = -25.0
    length: int = 10_000  # ns


class Delays(NamedTuple):
    """Mixtures of at most four exponentials as (fraction, time constant in ns), and the FWHM of the transit time."""
    scintillation: tuple = ((0.3, 6.0), (0.7, 1300.0))
    shifter: tuple = ((0.6, 5.0), (0.3, 49.0), (0.08, 3550.0), (0.02, 309.0))
    tts_fwhm: float = 2.4


class Waveforms(NamedTuple):
    """Chunk k is adc[offsets[k]:offsets[k + 1]]; group g has the chunks chunks[g]:chunks[g + 1], ordered by PMT and time."""
    adc: torch.Tensor        # uint16
    offsets: torch.Tensor    # int64
    t0_ns: torch.Tensor      # float32
    pmt_id: torch.Tensor     # int64
    chunks: torch.Tensor     # int64
    pe_counts: torch.Tensor  # int64 [group, channel]

    def cpu(self):
        """In pinned memory, which torch keeps for the next event once these tensors are gone."""
        to_cpu = ToCPU()
        host = Waveforms(*map(to_cpu.send, self))
        to_cpu.wait()
        return host

    def split(self):
        """GOOP's fields for each group, as views."""
        cut, at = self.chunks.tolist(), self.offsets[self.chunks]
        chunks, samples = self.chunks.diff().tolist(), at.diff().tolist()
        return [dict(adc=adc, offsets=self.offsets[a:b + 1] - start, t0_ns=t0, pmt_id=pmt, pe_counts=pe) for a, b, start, adc, t0, pmt, pe
                in zip(cut, cut[1:], at.tolist(), self.adc.split(samples), self.t0_ns.split(chunks), self.pmt_id.split(chunks), self.pe_counts)]


# The NUMA node whose memory takes the samples on the CPU. `rate`: bytes per second when the node was chosen; `late`: the seconds by which the copies since then took longer than at that rate; `spent`: on all choices.
_host = dict(node=None, rate=math.inf, late=math.inf, spent=0.0)


def _prefer(node):
    """This thread's new memory, pinned memory too, comes from this NUMA node; None: from where the system wants. If the system refuses, only the speed changes."""
    mask = ctypes.c_ulong(1 << node if node is not None else 0)
    ctypes.CDLL(None).syscall({"x86_64": 238, "aarch64": 237}[platform.machine()], int(node is not None), ctypes.byref(mask), ctypes.c_ulong(64))  # set_mempolicy(MPOL_PREFERRED or MPOL_DEFAULT)


@torch.no_grad()
def _choose_node(size=1 << 24, repeats=3):
    """Finds the NUMA node into whose memory the GPU copies fastest now. It need not be the GPU's own: other jobs on the computer can keep a node's memory so busy that a copy takes
    two to ten times as long."""
    start = time.perf_counter()
    torch._C._host_emptyCache()  # memory that torch has pinned before would come back, wherever it is
    x, seconds, stream = torch.empty(size, dtype=torch.uint8, device="cuda"), {}, torch.cuda.current_stream()
    stream.synchronize()
    for node in [int(p.rsplit("node", 1)[1]) for p in glob.glob("/sys/devices/system/node/node[0-9]*")] or [None]:  # None: a system that names no nodes
        _prefer(node)
        host = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        for k in range(repeats + 1):  # the first is not counted
            began = time.perf_counter()
            host.copy_(x, non_blocking=True)
            stream.synchronize()
            if k: seconds[node] = seconds.get(node, 0) + time.perf_counter() - began
        del host
        torch._C._host_emptyCache()
    node = min(seconds, key=seconds.get)
    _prefer(node)
    for k in range(24, 29): torch.empty(1 << k, dtype=torch.uint8, pin_memory=True)  # Taking a block costs 0.5 to 0.8 ms per MB, once: torch keeps one for each power of two. So here and not in the middle of an event.
    _prefer(None)
    _host.update(node=node, rate=size * repeats / seconds[node], late=0.0, spent=_host["spent"] + time.perf_counter() - start)


_side = functools.cache(torch.cuda.Stream)


class ToCPU:
    """Copies to pinned memory on the chosen node, in a stream of their own: while the first samples travel, the GPU makes the next ones. What `send` returns is complete after `wait`."""

    def __init__(self):
        if _host["late"] > _host["spent"]: _choose_node()  # A choice takes 0.5 to 1.5 s and may not help: other jobs, and the writer of the files, load every node. So each needs more reason than the last
        self.stream, self.bytes, self.begin, self.end = _side(), 0, *(torch.cuda.Event(enable_timing=True) for _ in range(2))
        self.keep = []  # the GPU's side of the copies under way

    def room(self, shape, dtype):
        _prefer(_host["node"])
        x = torch.empty(shape, dtype=dtype, pin_memory=True)
        _prefer(None)
        return x

    def send(self, x, to=None):
        """-> x on the CPU, as it is when the GPU has done what it was given until now."""
        to = self.room(x.shape, x.dtype) if to is None else to
        self.stream.wait_stream(torch.cuda.current_stream())
        if not self.bytes: self.begin.record(self.stream)
        with torch.cuda.stream(self.stream): to.copy_(x, non_blocking=True)
        self.bytes += x.nbytes
        self.keep.append(x)
        return to

    def wait(self):
        if not self.keep: return
        self.end.record(self.stream)
        self.stream.synchronize()
        self.keep.clear()
        _host["late"] = max(0.0, _host["late"] + self.begin.elapsed_time(self.end) / 1e3 - 1.3 * self.bytes / _host["rate"] - 2e-4)


@functools.cache
def _lib():
    return build.load(pathlib.Path(__file__).parent / "csrc/waveform.cu", defines=(f"FRAC={FRAC}", f"BLOCK={BLOCK}"))


def _call(name, *args):
    """Tensors go as pointers, Python integers as 64 bits, everything else as it is."""
    error = getattr(_lib(), name)(*(build.ptr(a) if torch.is_tensor(a) else ctypes.c_int64(a) if isinstance(a, int) else a for a in args))
    if error:
        raise RuntimeError(f"{name}: CUDA error {error}")


def _floats(*x):
    return (ctypes.c_float * len(x))(*x)


@functools.cache
def _pulse_constants(pulse, pedestal, n_bits):
    tau = (pulse.rise, pulse.fall, pulse.overshoot)
    b = -(pulse.fall - pulse.rise) / (pulse.overshoot - pulse.rise)
    amp = [c * x for c, x in zip((-(1 + b), 1.0, b), tau)]
    edge = torch.arange(pulse.length * FINE + 1, dtype=torch.float64) / FINE
    fine = -sum(a * torch.exp(-edge / x) for a, x in zip(amp, tau)).diff() * FINE
    scale = pulse.peak / fine.abs().max().item()
    return _floats(*(scale * a for a in amp), *(1 / x for x in tau), *(-math.expm1(-1 / x) for x in tau), *(math.exp(-BLOCK / x) for x in tau),
                   pedestal, (1 << n_bits) - 1)


def draw(n, seed, delays=Delays(), jitter=0.1, device="cuda", fast=None, stages=None):
    """Each photoelectron's delay in ns and charge. Per photoelectron, if given: `fast` (float32), the fraction of the first of the two scintillation times in place of the one
    in `delays`; `stages` (uint8), which delays it has besides the transit time: SCINTILLATION + SHIFTER. Neither changes the random words, so without them the bits are the same."""
    for x, kind in ((fast, torch.float32), (stages, torch.uint8)):
        if x is not None and (x.shape != (n,) or x.dtype != kind):
            raise ValueError(f"`fast` is float32 and `stages` uint8, one per photoelectron, not {tuple(x.shape)} {x.dtype}")
    if fast is not None and len(delays.scintillation) != 2:
        raise ValueError("a fraction per photoelectron needs a scintillation mixture of two parts")
    mixtures = [[*m, *[(0.0, 0.0)] * (4 - len(m))] for m in (delays.scintillation, delays.shifter)]
    cdf = [sum(f for f, _ in m[:k + 1]) if k + 1 < len(raw) else 2.0 for m, raw in zip(mixtures, delays) for k in range(4)]
    delay, weight = torch.empty(2, n, device=device)
    _call("draw", n, seed, _floats(*cdf, *(tau for m in mixtures for _, tau in m), delays.tts_fwhm / 2.35482, jitter), fast, stages, delay, weight)
    return delay, weight


def goop_draw(n, delays=Delays(), jitter=0.1, device="cuda"):
    """`draw` with the calls of GOOP's delays.py and simulator.py in their order, from torch's global generator."""
    exponential = lambda m, rate: torch.empty(m, device=device).exponential_(rate)
    (fraction, fast), (_, slow) = delays.scintillation
    scintillation, first = torch.empty(n, device=device), torch.rand(n, device=device) < fraction
    for mask, tau in ((first, fast), (~first, slow)):
        scintillation[mask] = exponential(int(mask.sum()), 1.0 / tau)
    fractions, taus = (torch.tensor(x, device=device) for x in zip(*delays.shifter))
    shifter, kind = torch.empty(n, device=device), torch.multinomial(fractions, n or 1, replacement=True)[:n]  # it refuses n = 0
    for k, tau in enumerate(taus):
        mask = kind == k
        shifter[mask] = exponential(int(mask.sum()), float((1.0 / tau).item()))
    transit = torch.normal(mean=0.0, std=delays.tts_fwhm / 2.35482, size=(n,), device=device)
    return scintillation + shifter + transit, torch.normal(1.0, jitter, (n,), device=device)


def sort(key, value, bits):
    """By the key's lowest `bits` bits; `value` may be None."""
    size, out = ctypes.c_size_t(), (torch.empty_like(key), None if value is None else torch.empty_like(value))
    args = (ctypes.byref(size), key, out[0], value, out[1], len(key), bits)
    _call("sort_pairs", None, *args)
    _call("sort_pairs", torch.empty(size.value, dtype=torch.uint8, device=key.device), *args)
    return out


def _chunks(time, bits, line, lines, weight, length):
    """Sorts by `line` (interaction and PMT) and time, 0 <= time < 2^bits; each photoelectron's place in the output, and the chunks, on the CPU: they are few."""
    key, weight = sort(line << bits | time, weight, bits + (len(lines) - 1).bit_length())
    line, time = key >> bits, key & (1 << bits) - 1
    # GOOP's chunks: a gap longer than the pulse + 1 ns starts a new one; the one before it then ends 1 to 2 ns after its last pulse.
    # Only a PMT's last chunk ends with its last pulse, to the fine bin.
    first = torch.nonzero((time.diff() > (length + 1) << FRAC) | (line.diff() != 0)).flatten() + 1
    cut = torch.cat([first.new_zeros(1), first, first.new_full((1,), len(key))])
    cut, start, end = torch.stack([cut, *(torch.nn.functional.pad(x, (0, 1)) for x in (key[cut[:-1]], key[cut[1:] - 1]))]).cpu()
    chunk_line, start, end = start[:-1] >> bits, start[:-1] & (1 << bits) - 1, end[:-1] & (1 << bits) - 1
    t0 = start >> FRAC
    size = length + ((end - (t0 << FRAC)) * FINE >> FRAC).add(FINE - 1) // FINE
    cut_short = t0[1:] - t0[:-1] - (start[1:] - end[:-1] >> FRAC) + length + 1
    size[:-1] = torch.where(chunk_line.diff() == 0, cut_short, size[:-1])
    offsets = torch.cat([size.new_zeros(1), size.cumsum(0)])
    shift, count = torch.stack([offsets[:-1] - t0, cut.diff()]).to(key.device)
    position = time + (torch.repeat_interleave(shift, count, output_size=len(key)) << FRAC)
    return position, weight, offsets, t0, chunk_line, torch.searchsorted(key, lines << bits).diff()


def _goop_chunks(time, line, weight, length):
    """GOOP's from_photons with its float32 arithmetic, all PMTs at once: positions in whole fine bins, and the chunks."""
    time, order = time.sort(stable=True)
    line, o = line[order].sort(stable=True)
    time, weight = time[o], weight[order][o]
    gap, new, zero = time.diff(), line.diff() != 0, line.new_zeros(1)
    head = torch.cat([zero, new.nonzero().flatten() + 1])
    count = torch.cat([head, zero + len(time)]).diff()
    spread = lambda x: torch.repeat_interleave(x, count, output_size=len(time))
    dead = torch.cat([zero.double(), torch.where(new, 0, ((gap - length).floor() - 1).clamp(min=0)).double().cumsum(0)])
    dead, start = (dead - spread(dead[head])).float(), time[head].floor()  # whole ns, exact below 2^24
    fine = ((time - dead - spread(start)) / 0.1).long()
    fine = torch.minimum(fine, spread(fine[head + count - 1]))
    first = torch.cat([zero, (new | (gap > length + 1)).nonzero().flatten() + 1])
    last = torch.cat([first[1:], zero + len(time)]) - 1
    tick, chunk_line = torch.where(torch.isin(first, head), 0, fine[first] // FINE), line[first]
    size = length + (fine[last] - tick * FINE + FINE - 1) // FINE
    size[:-1] = torch.where(chunk_line.diff() == 0, tick.diff(), size[:-1])
    offsets = torch.cat([zero, size.cumsum(0)])
    fine += torch.repeat_interleave((offsets[:-1] - tick) * FINE, last - first + 1, output_size=len(time))
    position = (fine // FINE << FRAC) + ((fine % FINE << FRAC) + FINE - 1) // FINE
    return position, line, weight, offsets, spread(start)[first] + tick.float() + dead[first], chunk_line


def _goop_convolve(position, weight, offsets, chunk_line, pulse, pedestal, n_bits):
    """GOOP's convolve, downsample and digitize: per chunk one FFT over fine bins, of a power of 2 long, with the pulse sampled in float32."""
    device, bins = position.device, pulse.length * FINE
    integral = lambda tau, a, b: tau * (torch.exp(-a / tau) - torch.exp(-b / tau))
    rise, fall, overshoot = (torch.tensor(x, device=device) for x in pulse[:3])
    edge = torch.arange(bins, device=device, dtype=torch.float32)
    edge = edge * (1 / FINE), (edge + 1) * (1 / FINE)
    fast = integral(rise, *edge)
    kernel = (integral(fall, *edge) - fast - (pulse.fall - pulse.rise) / (pulse.overshoot - pulse.rise) * (integral(overshoot, *edge) - fast)) / (1 / FINE)
    kernel *= pulse.peak / kernel.abs().amax()

    size, total = offsets.diff(), int(offsets[-1])
    fine = (position >> FRAC) * FINE + ((position & ((1 << FRAC) - 1)) * FINE >> FRAC)
    signal = torch.zeros(total * FINE, device=device).scatter_add_(0, fine, weight)
    used = size * FINE
    end = torch.cat([chunk_line.diff() != 0, chunk_line.new_ones(1, dtype=torch.bool)])  # a PMT's last chunk: the pulse's tail is not in `signal`
    used[end] = (fine[torch.searchsorted(position, offsets[1:] << FRAC) - 1] - offsets[:-1] * FINE + 1)[end]
    made = torch.where(end, used + bins - 1, used)
    n_fft = torch.tensor([1 << math.ceil(math.log2(n + bins - 1)) for n in used.tolist()], device=device)
    adc = torch.empty(total, device=device)
    for n in n_fft.unique().tolist():
        spectrum, column = torch.fft.rfft(kernel, n=n), torch.arange(-(-n // FINE) * FINE, device=device)
        for rows in (n_fft == n).nonzero().flatten().split(max(1, (1 << 25) // n)):
            x = signal[(offsets[rows, None] * FINE + column[:n]).clamp_(max=len(signal) - 1)] * (column[:n] < used[rows, None])
            y = torch.nn.functional.pad(torch.fft.irfft(torch.fft.rfft(x) * spectrum, n=n), (0, -n % FINE)) * (column < made[rows, None])
            y = y.reshape(-1, FINE).mean(dim=1).view(len(rows), -1)
            ticks = column[:y.shape[1]]
            keep = ticks < size[rows, None]
            adc[(offsets[rows, None] + ticks)[keep]] = y[keep]
    return adc.add_(pedestal).round_().clamp_(0, (1 << n_bits) - 1).to(torch.uint16)


def _convolve(position, weight, kernel, total, pedestal, n_bits):
    """Overlap-add with one coarse kernel per fine bin of the tick in which a photoelectron can lie."""
    length = len(kernel) // FINE
    size = 1 << max(16, (4 * length).bit_length())
    hop, n_blocks, batch = size - length, -(-total // (size - length)), (1 << 26) // (FINE * size) or 1
    pad = torch.nn.functional.pad
    spectrum = torch.fft.rfft(torch.stack([pad(kernel, (k, FINE - k)).view(-1, FINE).mean(1) for k in range(FINE)]), n=size)
    tick, fine = position >> FRAC, ((position & ((1 << FRAC) - 1)) * FINE) >> FRAC
    index = (tick // hop * FINE + fine) * size + tick % hop
    edges = torch.arange(0, n_blocks + batch, batch, device=tick.device)
    cut = torch.searchsorted(tick, edges * hop).tolist()
    adc = torch.empty(n_blocks * hop, dtype=torch.uint16, device=tick.device)
    tail = torch.zeros(1, length, device=tick.device)
    for k, (a, b) in enumerate(zip(cut, cut[1:])):
        rows = min(batch, n_blocks - k * batch)
        x = torch.zeros(rows * FINE * size, device=tick.device).index_add_(0, index[a:b] - k * batch * FINE * size, weight[a:b])
        y = torch.fft.irfft((torch.fft.rfft(x.view(rows, FINE, size)) * spectrum).sum(1), n=size)
        tails = torch.cat([tail, y[:, hop:]])
        y[:, :length] += tails[:-1]
        tail = tails[-1:]
        adc[k * batch * hop:][:rows * hop] = (y[:, :hop].flatten() + pedestal).round_().clamp_(0, (1 << n_bits) - 1).to(torch.uint16)
    return adc[:total]


def duration(pulse):
    """The pulse's length in ns."""
    return pulse.length if isinstance(pulse, Pulse) else len(pulse) // FINE


@torch.no_grad()
def waveforms(t, flight, channel, group, n_groups, n_channels, seed=0, delays=Delays(), jitter=0.1, weight=None, pulse=Pulse(),
              pedestal=29490.0, n_bits=15, fine_ticks=0, changes=CHANGES, to_cpu=None):
    """`t` (float64, the step's time) + `flight` (float32) in ns, `channel` and `group` (interaction, 0 <= group < n_groups) of each photoelectron.
    `delays` are added, None for none; its charge is Gaussian(1, jitter), or `weight`.
    `pulse`: a Pulse, or any pulse in ADC as its averages over bins of 0.1 ns (GOOP's kernels at tick_ns=0.1), a whole number of ns long.
    `fine_ticks=10` floors times to GOOP's 0.1 ns grid, as leaving out "no_grid" does; a pulse given as an array always does.
    `to_cpu`: a ToCPU. Then the result is on the CPU, but its samples and pe_counts are complete only after to_cpu.wait().
    `changes`: which of CHANGES are on. Without own_draws, torch's global generator makes the delays and charges, and `seed` is not used."""
    n, device = len(flight), flight.device
    changes = set(changes) - ({"no_grid"} if fine_ticks else set())
    if changes - set(CHANGES) or "no_grid" in changes and not {"float64_times", "recursion"} <= changes:
        raise ValueError(f"changes {sorted(changes)}: known are {CHANGES}, and no_grid needs float64_times and recursion")
    fine_ticks = 0 if "no_grid" in changes else FINE
    length = duration(pulse)
    if n == 0:
        none = functools.partial(torch.zeros, device=device, dtype=torch.long)
        out = Waveforms(none(0).to(torch.uint16), none(1), none(0).float(), none(0), none(n_groups + 1), none(n_groups, n_channels))
        return out.cpu() if to_cpu else out
    delay = 0
    if delays is not None or weight is None:
        delay, charge = draw(n, seed, delays or Delays(), jitter, device) if "own_draws" in changes else goop_draw(n, delays or Delays(), jitter, device)
        delay, weight = 0 if delays is None else delay, charge if weight is None else weight
    time = ((t.double() + flight + delay) * (1 << FRAC)).round()
    low, high, *index = map(int, torch.stack([*time.aminmax(), *channel.aminmax(), *group.aminmax()]).tolist())
    low, n_lines = low >> FRAC << FRAC, n_groups * n_channels
    bits = (high - low).bit_length()
    if min(index) < 0 or index[1] >= n_channels or index[3] >= n_groups or bits + n_lines.bit_length() > 63:
        raise ValueError(f"channel {index[:2]} of {n_channels}, group {index[2:]} of {n_groups}, or times {low / 2**FRAC}..{high / 2**FRAC} ns out of range")
    line, lines = group.long() * n_channels + channel, torch.arange(n_lines + 1, device=device)

    if "float64_times" not in changes:
        position, line, weight, offsets, t0, chunk_line = _goop_chunks((t.double() + flight + delay).float(), line, weight, length)
        counts = torch.bincount(line, minlength=n_lines)
    else:
        position, weight, offsets, t0, chunk_line, counts = _chunks(time.long() - low, bits, line, lines, weight, length)
        t0 = (t0 + (low >> FRAC)).float()
    total, host = int(offsets[-1]), None

    if isinstance(pulse, Pulse) and "recursion" not in changes:
        adc = _goop_convolve(position, weight, offsets.to(device), chunk_line.to(device), pulse, pedestal, n_bits)
    elif isinstance(pulse, Pulse):
        n_blocks = -(-total // BLOCK)
        begins = torch.searchsorted(position, torch.arange(n_blocks + 1, device=device) * BLOCK << FRAC, out_int32=True)
        adc, sums = torch.empty(n_blocks * BLOCK, dtype=torch.uint16, device=device), torch.empty(n_blocks, 3, device=device)
        args = begins, position, weight, _pulse_constants(pulse, pedestal, n_bits), fine_ticks, sums
        _call("sums", n_blocks, *args)
        if to_cpu: host = to_cpu.room(adc.shape, adc.dtype)
        cuts = [0, n_blocks // 16, n_blocks * 5 // 16, n_blocks] if to_cpu else [0, n_blocks]  # while a part is copied, the GPU makes the next, which takes a quarter of the time per sample
        for a, b in zip(cuts, cuts[1:]):
            _call("response", a, b, (length - 1) // BLOCK, *args, adc)
            if to_cpu: to_cpu.send(adc[a * BLOCK:b * BLOCK], host[a * BLOCK:b * BLOCK])
        adc = adc[:total]
    else:
        adc = _convolve(position, weight, pulse, total, pedestal, n_bits)
    offsets, t0, chunk_line = offsets.cpu(), t0.cpu(), chunk_line.cpu()
    chunks = offsets, t0, chunk_line % n_channels, torch.searchsorted(chunk_line, torch.arange(n_groups + 1) * n_channels)
    counts = counts.view(n_groups, n_channels)
    if not to_cpu: return Waveforms(adc, *(x.to(device) for x in chunks), counts)
    if host is None: host = to_cpu.send(adc)
    return Waveforms(host[:total], *chunks, to_cpu.send(counts))
