"""goop_cuda/csrc/noise.h once more, in Python's integers, as goop_cuda/docs/FILES.md defines it. Only the table is the header's."""
import pathlib
import re

HEADER = pathlib.Path(__file__).resolve().parents[2] / "goop_cuda/csrc/noise.h"
TABLE = [[int(v, 16) for v in row] for row in re.findall(r"\{(0x\w+), (0x\w+), (0x\w+), (0x\w+)\}", HEADER.read_text())]
B = 2**32


def philox(c, seed):
    """Philox4x32-10: Salmon et al. 2011, figure 2 and table 2."""
    k = [seed % B, seed // B]
    for _ in range(10):
        p, q = 0xD2511F53 * c[0], 0xCD9E8D57 * c[2]
        c = [q // B ^ c[1] ^ k[0], q % B, p // B ^ c[3] ^ k[1], p % B]
        k = [(k[0] + 0x9E3779B9) % B, (k[1] + 0xBB67AE85) % B]
    return c


def value(w, u, octave):
    """The Gaussian number of a word w whose size has the probability (u | 1) / 2^(32 + octave)."""
    u |= 1
    zeros = 32 - u.bit_length()
    u <<= zeros  # 8 <= u / 2^28 < 16 is the eighth
    c = TABLE[8 * (octave + zeros) + u // 2**28 - 8]
    s = B - 1 - (u * 16) % B
    x = (c[0] + s * (c[1] + s * (c[2] + s * c[3] // B) // B) // B + 16) // 32
    return -x if w % 2 else x


def noise(seed, event, pmt, tick):
    """In units of 2^-24 standard deviations."""
    block, i = divmod(tick, 4)
    block %= 2**64
    counter = [block % B, block // B, event, 2**31 + 2 * pmt]
    w = philox(counter, seed)[i]
    return value(w, philox(counter[:3] + [counter[3] + 1], seed)[i], 14) if w < 2**18 else value(w, w, 0)
