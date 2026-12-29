// Lossless coder for digitized waveforms, and views of them with noise; __init__.py says how both are used and docs/FILES.md how the file is laid out.
//
// A Kalman filter follows the three exponentials that a pulse leaves behind and predicts each sample. The rounded prediction's residual goes
// into a range coder (rANS) with a fixed probability table per context: the variance of the prediction, its fraction and the recent rate of
// photoelectrons. Runs of 16 samples that the free decay gives exactly cost one flag. The decoder repeats every step of the filter, so all of
// it is in integers (compile with -fwrapv); any uint16 samples come back, a poor model only makes them larger.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>
#include "../csrc/noise.h"
typedef int64_t i64; typedef uint64_t u64; typedef uint32_t u32; typedef uint16_t u16; typedef uint8_t u8;

constexpr int RUN = 16, PROB = 12, SLOTS = 1 << PROB, SYMBOLS = 81, ESCAPE = 80;               // residuals -16..15, then 2 bins per octave and sign, then any
constexpr int XQ = 14, DQ = 28, PQ = 20, KQ = 16;                           // fraction bits of samples, decays, variances, gains and ratios
constexpr int NS = 112, NL = 16, NF = 16, CONTEXTS = NS * NL * NF + 2 * 64;  // variance x rate x fraction, then the flags' previous flag x slow rate

struct Filter { i64 decay[3][RUN + 1], cov_decay[2][6], jump[6], jump_y[3], jump_var, noise, slack, pedestal, top, rate_decay[2], bin; struct { i64 used, at, x[3], slope[3], var[6]; } one[64]; };  // make_filter fills it
struct Model { Filter f; const u8* map; u16 freq[256][SYMBOLS], cum[256][SYMBOLS]; std::vector<u8> symbol; };                          // symbol: per table and slot

static inline int lg(u64 v) { return 63 - __builtin_clzll(v | 1); }
static inline i64 shift(i64 v, int q) { return (v + ((i64)1 << (q - 1))) >> q; }

static inline int token(int r) { int a = abs(r), l = lg(a); return r >= -16 && r < 16 ? r < 0 ? -2 * r - 1 : 2 * r : 32 + 4 * (l - 4) + 2 * (a >> (l - 1) & 1) + (r < 0); }

// Writes with `ops` set, reads without: one compiled filter serves both, so that the reader's cannot differ from the writer's.
struct Coder {
    const Model& m; u16* y; u32* ops;                   // y: the samples; ops: cum << 16 | freq, because the filter runs forwards and rANS backwards
    const u8 *p = nullptr, *end = nullptr; u32 x = 0;  // reads zeros past the end, so that damaged bytes cannot lead outside

    void put(int c, int s) { *ops++ = (u32)m.cum[c][s] << 16 | m.freq[c][s]; }
    void put_raw(u32 v, int n) { if (n > 8) put_raw(v >> 8, n - 8), n = 8, v &= 255; *ops++ = v << (16 + PROB - n) | 1u << (PROB - n); }
    u32 word() { if (end - p < 2) { p = end + 1; return 0; } u16 w; memcpy(&w, p, 2); p += 2; return w; }
    void take(u32 f, u32 rest) { x = f * (x >> PROB) + rest; if (x < 1u << 16) x = x << 16 | word(); }
    int get(int c) { u32 slot = x & (SLOTS - 1); int s = m.symbol[(size_t)c << PROB | slot]; take(m.freq[c][s], slot - m.cum[c][s]); return s; }
    u32 get_raw(int n) { if (n > 8) { u32 h = get_raw(n - 8); return h << 8 | get_raw(8); } u32 slot = x & (SLOTS - 1); take(1u << (PROB - n), slot & ((1 << (PROB - n)) - 1)); return slot >> (PROB - n); }

    bool flag(int context, const u16* run, int n) {
        bool same;
        if (ops) put(m.map[context], same = !memcmp(run, y, 2 * n));
        else if ((same = get(m.map[context]))) memcpy(y, run, 2 * n);
        if (same) y += n;
        return same;
    }
    int sample(int context, int guess) {
        int c = m.map[context];
        if (ops) {
            int r = *y - guess, s = token(r), l = (s - 32) / 4 + 4;
            if (!m.freq[c][s]) put(c, ESCAPE), put_raw(*y, 16);
            else if (put(c, s), s >= 32) put_raw(abs(r) & ((1 << (l - 1)) - 1), l - 1);
        } else {
            int s = get(c), l = (s - 32) / 4 + 4;
            if (s < 32) *y = guess + (s & 1 ? -(s + 1) / 2 : s / 2);
            else if (s == ESCAPE) *y = get_raw(16);
            else { int a = (2 | (s >> 1 & 1)) << (l - 1) | get_raw(l - 1); *y = guess + (s & 1 ? -a : a); }
        }
        return *y++;
    }
};
// x / f = x of[f] >> 44, exact for f <= SLOTS and x < f << 20, which rans() keeps to: of[f] f - 2^44 < f, so the error is below f / 2^24 <= 1 / f, and nothing reaches 2^64.
static const struct Inverse { u64 of[SLOTS + 1]; Inverse() { for (u64 f = 1; f <= SLOTS; f++) of[f] = (((u64)1 << 44) + f - 1) / f; } } INVERSE;
// To out, backwards from end; the number of bytes, or -1 if they do not fit or do not give the ops back.
static i64 rans(const u32* ops, const u32* last, u16* out, u16* end) {
    u32 x = 1u << 16; u16* p = end;
    for (const u32* o = last; o-- > ops;) { u32 f = *o & 0xffff, c = *o >> 16; if (x >> (32 - PROB) >= f) { if (p == out) return -1; *--p = (u16)x; x >>= 16; } u32 q = (u32)(x * INVERSE.of[f] >> 44); x = (q << PROB) + (x - q * f) + c; }
    if (p - out < 2) return -1;
    *--p = (u16)x; *--p = (u16)(x >> 16); i64 bytes = (end - p) * 2; memmove(out, p, bytes);
    end = out + bytes / 2; x = (u32)out[0] << 16 | out[1]; p = out + 2; bool good = true;
    for (const u32* o = ops; o < last && good; o++) { u32 f = *o & 0xffff, rest = (x & (SLOTS - 1)) - (*o >> 16); good = rest < f; x = f * (x >> PROB) + rest; if (x < 1u << 16) { if (p == end) return -1; x = x << 16 | *p++; } }
    return good && p == end && x == 1u << 16 ? bytes : -1;
}
// Of the samples themselves, in 16 lanes; one changed sample always changes it.
static u32 hash(const u16* y, i64 n) {
    u32 h[16] = {}, sum = (u32)n; i64 i = 0;
    for (; i + 16 <= n; i += 16) for (int j = 0; j < 16; j++) h[j] = h[j] * 0x9E3779B1u + y[i + j];
    for (; i < n; i++) h[i % 16] = h[i % 16] * 0x9E3779B1u + y[i];
    for (u32 v : h) sum = (sum ^ sum >> 15) * 0x85EBCA77u + v;
    return sum;
}

struct Counter {  // for training
    i64* hist; const u16* y;
    bool flag(int context, const u16* run, int n) { bool same = !memcmp(run, y, 2 * n); hist[(i64)context * SYMBOLS + same]++; if (same) y += n; return same; }
    int sample(int context, int guess) { hist[(i64)context * SYMBOLS + token(*y - guess)]++; return *y++; }
};

template <class C> static inline __attribute__((always_inline)) void chunk(const Filter& f, i64 length, C& code) {
    int x0 = 0, x1 = 0, x2 = 0, before = 0;                                          // what each exponential adds to the next sample; may wrap around
    i64 P00 = 0, P01 = 0, P02 = 0, P11 = 0, P12 = 0, P22 = 0, rate = 0, slow = 0;  // their covariance; photoelectrons per sample
    const int d0 = (int)f.decay[0][1], d1 = (int)f.decay[1][1], d2 = (int)f.decay[2][1];
    const i64 base = f.pedestal, most = f.top << XQ, bias = (i64)1 << 61, half = (i64)1 << (XQ + DQ - 1);
    for (i64 k = 0; k < length; k += RUN) {
        int n = (int)std::min<i64>(RUN, length - k), order = lg(slow); u16 run[RUN];
        i64 size = std::abs((i64)x0) + std::abs((i64)x1) + std::abs((i64)x2), low = shift(base - size, XQ), high = shift(base + size, XQ);
        if (low == high && low >= 0 && low <= f.top) std::fill_n(run, RUN, (u16)low);
        else for (int i = 0; i < RUN; i++) {
            i64 v = (i64)x0 * (int)f.decay[0][i] + (i64)x1 * (int)f.decay[1][i] + (i64)x2 * (int)f.decay[2][i] + (base << DQ) + half + bias;
            i64 w = (i64)((u64)v >> (XQ + DQ)) - (bias >> (XQ + DQ));
            run[i] = (u16)std::min(std::max(w, (i64)0), f.top);
        }
        before = code.flag(CONTEXTS - 128 + 64 * before + std::min(63, 2 * order + (int)(slow >> std::max(0, order - 1) & 1)), run, n);
        if (before) {
            const i64* q = f.cov_decay[1];
            x0 = (int)shift(x0 * f.decay[0][RUN], DQ); x1 = (int)shift(x1 * f.decay[1][RUN], DQ); x2 = (int)shift(x2 * f.decay[2][RUN], DQ);
            P00 = P00 * q[0] >> PQ; P01 = P01 * q[1] >> PQ; P02 = P02 * q[2] >> PQ; P11 = P11 * q[3] >> PQ; P12 = P12 * q[4] >> PQ; P22 = P22 * q[5] >> PQ;
            rate = rate * f.rate_decay[0] >> 16; slow = slow * f.rate_decay[1] >> 16;
            continue;
        }
        for (int i = 0; i < n; i++) {
            i64 c0 = P00 + P01 + P02, c1 = P01 + P11 + P12, c2 = P02 + P12 + P22, var = std::min(std::max(c0 + c1 + c2, (i64)0), (i64)1 << 46);  // any input: S stays positive
            i64 guess = std::min(std::max(base + x0 + x1 + x2, (i64)0), most), up = guess + (1 << (XQ - 1));
            int l = lg(var), s = std::min(std::max(4 * (l - 8) + (int)(var >> std::max(l - 2, 0) & 3), 0), NS - 1), r = std::min(std::max(lg(rate) - 5, 0), NL - 1);
            int y = code.sample((s * NL + r) * NF + (int)(up >> (XQ - 4) & 15), (int)(up >> XQ));
            i64 e = ((i64)y << XQ) - guess, a = std::abs(e), over = a - f.slack, count = 0;
            const i64* q = f.cov_decay[0];
            i64 X0 = c0 * (d0 >> 8) >> (DQ - 8), X1 = c1 * (d1 >> 8) >> (DQ - 8), X2 = c2 * (d2 >> 8) >> (DQ - 8), S = var + f.noise, jump = 0;
            x0 = (int)shift((i64)x0 * d0, DQ); x1 = (int)shift((i64)x1 * d1, DQ); x2 = (int)shift((i64)x2 * d2, DQ);
            P00 = P00 * q[0] >> PQ; P01 = P01 * q[1] >> PQ; P02 = P02 * q[2] >> PQ; P11 = P11 * q[3] >> PQ; P12 = P12 * q[4] >> PQ; P22 = P22 * q[5] >> PQ;
            if (over > 0 && over * over >> (2 * XQ - PQ) > 6 * var) {  // more than the prediction's error: new photoelectrons
                count = std::max<i64>(a * 5461 >> XQ, 1 << 16);         // a / 12 ADC
                const auto& one = f.one[(e ^ f.bin) >= 0 && var < (i64)30 << PQ ? std::min<i64>(e / f.bin, 63) : 63];
                if (one.used) {  // most likely a single one: its arrival within the tick follows from e, and so does what it leaves
                    const i64 *g = one.slope, *v = one.var, de = e - one.at;
                    x0 += (int)(one.x[0] + shift(g[0] * de, KQ)); x1 += (int)(one.x[1] + shift(g[1] * de, KQ)); x2 += (int)(one.x[2] + shift(g[2] * de, KQ));
                    P00 += v[0] + ((g[0] * g[0] >> KQ) * S - 2 * g[0] * X0 >> KQ); P01 += v[1] + ((g[0] * g[1] >> KQ) * S - g[0] * X1 - g[1] * X0 >> KQ);
                    P02 += v[2] + ((g[0] * g[2] >> KQ) * S - g[0] * X2 - g[2] * X0 >> KQ); P11 += v[3] + ((g[1] * g[1] >> KQ) * S - 2 * g[1] * X1 >> KQ);
                    P12 += v[4] + ((g[1] * g[2] >> KQ) * S - g[1] * X2 - g[2] * X1 >> KQ); P22 += v[5] + ((g[2] * g[2] >> KQ) * S - 2 * g[2] * X2 >> KQ);
                    rate += (count - rate) >> 4; slow += (count - slow) >> 9;
                    continue;
                }
                jump = std::min(std::max(e * e >> (2 * XQ - PQ), f.jump_var), (i64)1 << (16 + PQ)); S += jump;
                X0 += jump * f.jump_y[0] >> KQ; X1 += jump * f.jump_y[1] >> KQ; X2 += jump * f.jump_y[2] >> KQ;
                P00 += jump * f.jump[0] >> KQ; P01 += jump * f.jump[1] >> KQ; P02 += jump * f.jump[2] >> KQ;
                P11 += jump * f.jump[3] >> KQ; P12 += jump * f.jump[4] >> KQ; P22 += jump * f.jump[5] >> KQ;
            }
            int order = lg(S) - 17; i64 inverse = ((i64)1 << 56) / ((S << 10) >> order);  // one division: S scaled to 28 bits
            i64 K0 = shift(((X0 << 10) >> order) * inverse, 56 - KQ), K1 = shift(((X1 << 10) >> order) * inverse, 56 - KQ), K2 = shift(((X2 << 10) >> order) * inverse, 56 - KQ);
            x0 += (int)shift(K0 * e, KQ); x1 += (int)shift(K1 * e, KQ); x2 += (int)shift(K2 * e, KQ);
            P00 -= X0 * K0 >> KQ; P01 -= X0 * K1 >> KQ; P02 -= X0 * K2 >> KQ; P11 -= X1 * K1 >> KQ; P12 -= X1 * K2 >> KQ; P22 -= X2 * K2 >> KQ;
            rate += (count - rate) >> 4; slow += (count - slow) >> 9;
        }
    }
}

// Unit u: the chunks units[u]..units[u + 1], coded on their own. `size`: how long each takes; the longest come first, so that no thread is left alone with one at the end.
template <class S, class F> static void parallel(i64 n, int threads, S&& size, F&& work) {
    std::vector<i64> order(n); for (i64 u = 0; u < n; u++) order[u] = u;
    std::stable_sort(order.begin(), order.end(), [&](i64 a, i64 b) { return size(a) > size(b); });
    std::atomic<i64> next{0}; std::vector<std::thread> pool;
    auto loop = [&] { for (i64 i; (i = next++) < n;) work(order[i]); };
    for (int t = 1; t < std::min<i64>(threads, n); t++) pool.emplace_back(loop);
    loop(); for (auto& t : pool) t.join();
}
template <class C> static __attribute__((noinline)) void unit(const Filter& f, const i64* offsets, i64 a, i64 b, C& c) { for (i64 k = a; k < b; k++) chunk(f, offsets[k + 1] - offsets[k], c); }

extern "C" {
i64 filter_size() { return sizeof(Filter) / sizeof(i64); }
void* model_new(const i64* filter, const u8* map, const u16* freq, i64 tables) {  // null if the constants cannot be right
    const Filter& f = *(const Filter*)filter;
    if (f.noise < 1 << 17 || f.noise >> 50 || !f.bin) return nullptr;  // `chunk` divides by S, scaled, and by bin: a damaged file must not stop the process
    Model* m = new Model; m->f = f; m->map = map; m->symbol.resize((size_t)tables << PROB);
    for (i64 t = 0; t < tables; t++) for (int s = 0, c = 0; s < SYMBOLS; s++) { int n = freq[t * SYMBOLS + s]; m->freq[t][s] = n; m->cum[t][s] = c; std::fill_n(&m->symbol[(size_t)t << PROB | c], n, s); c += n; }
    return m;
}
void model_delete(void* m) { delete (Model*)m; }
void count(const i64* filter, const u16* y, const i64* offsets, const i64* units, i64 n, i64 threads, i64* hist) {  // hist [threads, CONTEXTS, SYMBOLS]
    std::atomic<int> id{0}; std::atomic<i64> next{0};
    parallel(threads, threads, [](i64) { return 0; }, [&](i64 t) { for (i64 u; (u = next++) < n;) { Counter c{hist + t * CONTEXTS * SYMBOLS, y + offsets[units[u]]}; unit(*(const Filter*)filter, offsets, units[u], units[u + 1], c); } });
}
// Writes unit u's bytes at out[2 * offsets[units[u]]]. Checks that they give every coding step back; if not, or if that takes more room, stores the
// samples themselves, which `bytes` marks as negative.
void encode(const void* model, const u16* y, const i64* offsets, const i64* units, i64 n, i64 threads, u16* out, i64* bytes, u32* sums) {
    const Model& m = *(const Model*)model;
    parallel(n, threads, [&](i64 u) { return offsets[units[u + 1]] - offsets[units[u]]; }, [&](i64 u) {
        i64 a = offsets[units[u]], size = offsets[units[u + 1]] - a; sums[u] = hash(y + a, size); if (!size) { bytes[u] = 0; return; }
        std::unique_ptr<u32[]> ops(new u32[5 * size]);  // a sample takes at most a symbol, two raw parts and a flag
        Coder c{m, const_cast<u16*>(y) + a, ops.get()}; unit(m.f, offsets, units[u], units[u + 1], c);
        bytes[u] = rans(ops.get(), c.ops, out + a, out + a + size);
        if (bytes[u] < 0) memcpy(out + a, y + a, 2 * size), bytes[u] = -2 * size;
    });
}
// `at`: where each unit's bytes start in `in`. The number of units whose samples do not have the hash that the writer took.
i64 decode(const void* model, const u8* in, const i64* at, const i64* bytes, const u32* sums, const i64* offsets, const i64* units, i64 n, i64 threads, u16* y) {
    const Model& m = *(const Model*)model; std::atomic<i64> bad{0};
    parallel(n, threads, [&](i64 u) { return std::abs(bytes[u]); }, [&](i64 u) {
        i64 a = offsets[units[u]];
        if (bytes[u] <= 0) memcpy(y + a, in + at[u], -bytes[u]);
        else { Coder c{m, y + a, nullptr, in + at[u], in + at[u] + bytes[u]}; c.x = c.word() << 16; c.x |= c.word(); unit(m.f, offsets, units[u], units[u + 1], c); }
        bad += hash(y + a, offsets[units[u + 1]] - a) != sums[u];
    });
    return bad;
}
// Output chunk c, `offsets[c + 1] - offsets[c]` ticks from start[c] on, is the sum of the input chunks parts[c] .. ends[c] - 1 where they overlap with it, about the
// pedestal, plus noise, clipped once. Input chunk p has the ticks begin[p] .. end[p] - 1 and its samples at in[at[p]]; those of one PMT are in the order of begin.
// The noise of a tick is round(sigma x / 2^40), sigma in 2^-16 ADC and x from noise.h: it depends on nothing that differs between two views.
void view(const u16* in, const i64* at, const i64* begin, const i64* end, const i64* parts, const i64* ends, const i64* start, const i64* pmt, const i64* offsets, i64 n,
          i64 pedestal, i64 top, i64 sigma, u64 seed, i64 event, i64 threads, u16* out) {
    parallel(n, threads, [&](i64 c) { return offsets[c + 1] - offsets[c]; }, [&](i64 c) {
        constexpr int BLOCK = 4096; int y[BLOCK], x[BLOCK];
        for (i64 k = offsets[c], t = start[c]; k < offsets[c + 1]; k += BLOCK, t += BLOCK) {
            int m = (int)std::min<i64>(BLOCK, offsets[c + 1] - k); std::fill_n(y, m, (int)pedestal);
            for (i64 p = parts[c]; p < ends[c] && begin[p] < t + m; p++) {
                i64 a = std::max(begin[p], t), size = std::min(end[p], t + m) - a; const u16* v = in + at[p] + (a - begin[p]); int* to = y + (a - t);
                for (i64 i = 0; i < size; i++) to[i] += v[i] - (int)pedestal;
            }
            if (sigma) {
                noise_fill(seed, (u32)event, (u32)pmt[c], t, m, x);
                for (int i = 0; i < m; i++) y[i] += (int)((sigma * x[i] + ((i64)1 << 39)) >> 40);
            }
            for (int i = 0; i < m; i++) out[k + i] = (u16)std::min(std::max(y[i], 0), (int)top);
        }
    });
}
}
