#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""The inner loops of LSFG 4's kernels (l4_hvx.h) as scheduled HVX code: l4_asm.h. Each block makes 32 pixels of every output.

  python3 dsp/kernels/gen/gen_l4_asm.py > dsp/kernels/l4_asm.h     (--stats: packets only)
  python3 dsp/kernels/gen/gen_l4_asm.py --search 240 near_1_00     looks for a shorter schedule, for so many seconds a block, and
                                                                   records it in l4_schedules.txt, from where the first command takes it

Convolutions: 36 taps x 16 outputs take 576 vrmpy, so 288 packets, plus the scaling; the compiler took 730 packets for
that (with an earlier scaling), these blocks about 310. With all outputs in one block the 16 sums stay in registers and
each input vector is loaded (and aligned) once. Matching: 32 neighbours mostly move alike, so their patches are read with plain
loads from one window a little larger than a patch, and each pixel picks its own place there. (Gathers would do for any motion,
but on the V73 of a Snapdragon 8 Gen 2, with four threads at it, a gather takes 14 cycles at best and brings 32 pixels of one plane.)
The assembler checks every packet, tests/test_l4_kernels.cpp the bytes.
"""
from __future__ import annotations

import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hvx_sched as hs  # noqa: E402
from hvx_sched import Block, Half, Ptr, Rev, S  # noqa: E402


class LBlock(Block):
    # ---- scalars and addresses
    def word(self, base, off):
        return self.memw(base, off)

    def pointer(self, table, k, x):              # table[k] + x
        r = self.memw(table, 4 * k)
        return self.op("salu", f"{r} = add({r},{x})", [r], [r])

    def plus(self, base, by):                    # base: an operand's text or an S; by: an immediate or an operand
        r = S(self._id("s"), "s")
        return self.op("salu", f"{r} = add({base},{by})", [r], [base] if isinstance(base, S) else [])

    def at(self, base, imm=0, d=None, after=None):
        d = d or self.v()
        return self.op("vld", f"{d} = vmem({base}+#{imm})", [d], ([base] if isinstance(base, S) else []) + ([after] if after else []))

    def put(self, base, imm, x, mem=None):
        self.op("vst", f"vmem({base}+#{imm}) = {x}", [mem] if mem else [], ([base] if isinstance(base, S) else []) + [x])

    def put_new(self, base, imm, x):             # what the last instruction has made: in its packet if there is room
        made = self.ops[-1]
        self.put(base, imm, x)
        self.ops[-1].newof = made

    def with_load(self, base, imm, use):         # use(vector), an instruction that reads it from memory: in one packet if there is room
        x = self.at(base, imm)
        load = self.ops[-1]
        r = use(x)
        self.ops[-1].tmpof = load
        return r

    # ---- vectors
    def macc(self, acc, a, r):                   # acc.w += a.ub x r.b, four at a time
        self.op("m1", f"{acc}.w += vrmpy({a}.ub,{r}.b)", [acc], [acc, a, *([r] if hasattr(r, "units") else [])], acc=acc)

    def dacc(self, acc, a, r):                   # acc.w += a.h x r.b, two at a time
        self.op("m1", f"{acc}.w += vdmpy({a}.h,{r}.b)", [acc], [acc, a, *([r] if hasattr(r, "units") else [])], acc=acc)

    def absdiff(self, a, b):
        return self.a2(".ub = vabsdiff({a}.ub,{b}.ub)", a, b, None, "m1")

    def sums(self, a, r, acc=None):              # unsigned bytes x r.ub
        if acc is None:
            d = self.v()
            return self.op("m1", f"{d}.uw = vrmpy({a}.ub,{r}.ub)", [d], [a])
        self.op("m1", f"{acc}.uw += vrmpy({a}.ub,{r}.ub)", [acc], [acc, a], acc=acc)
        return acc

    def narrow(self, p, r, d=None):              # a pair of halfwords, rounded and shifted, to bytes
        d = d or self.v()
        return self.op("sh", f"{d}.ub = vasr({p.hi}.h,{p.lo}.h,{r}):rnd:sat", [d], [p.hi, p.lo])

    def sat_ub(self, a, b):
        return self.a2(".ub = vsat({a}.h,{b}.h)", a, b)


def weights(g, off, J):
    """J words at %[w] + off: two at a time where that is possible."""
    if J % 2:
        return [g.word("%[w]", off + 4 * j) for j in range(J)]
    out = []
    for j in range(0, J, 2):
        d = g.memd("%[w]", off + 4 * j)
        out += [Half(d, 0), Half(d, 1)]
    return out


class Wide:
    """The table of make_wide (l4_spec.h): two vectors an output; %[t] points at its ninth."""
    def __init__(self, g):
        self.g, self.second = g, None

    def get(self, k, d=None):
        if k < 16:
            return self.g.at("%[t]", k - 8, d)
        if self.second is None:
            self.second = self.g.plus("%[t]", "#2048")
        return self.g.at(self.second, k - 24, d)


def sums_of(g, wide, J):
    """The sums of J outputs, their bias in them: 0 and 2 of each four a pair of registers, 1 and 3 another. -> sums, pairs"""
    pairs = {o: g.pair() for o in range(J) if not o & 2}
    acc = [(pairs[j & ~2].hi if j & 2 else pairs[j].lo) for j in range(J)]
    for j in range(J):
        wide.get(2 * j, acc[j])
    return acc, pairs


def to_bytes(g, blocks, wide, J, up=False, fresh=False):
    """The sums scaled as Scaling in l4_spec.h says and stored: four outputs a vector, the vectors %[ps] apart. blocks: the pairs of sums of
    several blocks beside each other. fresh: a store shares its packet with what it stores, if there is room."""
    out, one = "%[o]", g.splat("%[one1]")
    for o in range(0, J, 4):
        if o:
            out = g.plus(out, "%[ps]")
        h = [[] for _ in blocks]
        for j in (o, o + 1):
            q = S = None
            for pairs, x in zip(blocks, h):
                if j >= J:
                    x.append(g.zero())
                    continue
                p = pairs[j]
                if j + 2 >= J:
                    g.op("alu", f"{p.hi} = vxor({p.hi},{p.hi})", [p.hi], [])
                if up:
                    g.asl_w(p.lo, "%[two]", p.lo)
                    g.asl_w(p.hi, "%[two]", p.hi)
                q = q or wide.get(2 * j + 1)
                t = g.or_(g.asrv_wuh_sat(p, q), one)
                S = S or wide.get(2 * j + 5)
                x.append(g.mulhi_uh(t, S))
        for b, x in enumerate(h):
            (g.put_new if fresh else g.put)(out, b, g.sat_ub(x[1], x[0]))


def conv(J, planes, s2=False, fold=False, extra=0, add=False, sums=False):
    g = LBlock()
    wide = Wide(g)
    acc, pairs = sums_of(g, wide, J) if J > 2 else ([wide.get(2 * j) for j in range(J)], None)
    if sums:                                     # 428: what the menu state gives
        p = "%[s]"
        for j in range(J):
            if j:
                p = g.plus(p, "%[ss]")
            g.add_w(acc[j], g.at(p), acc[j])
    tap, k = 0, 0

    def use(x):
        nonlocal tap
        w = weights(g, 4 * J * tap, J)
        for j in range(J):
            g.macc(acc[j], x, w[j])
        tap += 1

    for dy in range(3):
        for pl in range(planes):
            p = g.pointer("%[pp]", k, "%[x]")
            k += 1
            before, here = g.at(p, -1), g.at(p, 0)
            if s2:                               # the odd pixels' plane, then the even ones'
                e = g.pointer("%[pp]", k, "%[x]")
                k += 1
                use(g.lalign(here, before, "#4"))
                use(g.at(e, 0))
                use(here)
            else:
                use(g.lalign(here, before, "#4"))
                use(here)
                use(g.align(g.at(p, 1), here, "#4"))
    for _ in range((3 if fold else 0) + extra):
        use(g.at(g.pointer("%[pp]", k, "%[x]")))
        k += 1
    if J > 2:
        if add:                                  # 418: its own pass's first output, weighted
            mask = g.splat("%[mask]")
            for o in range(0, J, 4):
                a = g.at("%[a]" if not o else g.plus("%[a]", "%[aps]"))
                k = weights(g, 4 * J * tap + 2 * o, 2)
                g.mpyacc_uhr(pairs[o], g.and_(a, mask), k[0])
                g.mpyacc_uhr(pairs[o + 1], g.lsr_uh(a, "r6"), k[1])
        to_bytes(g, [pairs], wide, J, up=J == 8 and not s2)
    else:
        r = g.mul_hh_rnd(g.asr_wh_sat(acc[1] if J == 2 else g.zero(), acc[0], "r7"), wide.get(1))
        if add:
            r = g.adds_h(r, g.at("%[a]"))
        g.put("%[o]", 0, r)
    return g


def narrow(J, planes, add=False):
    """64 pixels of one or two outputs: so few sums leave the multipliers waiting for weights and loads, which two vectors share."""
    g = LBlock()
    wide = Wide(g)
    acc = [[wide.get(2 * j) for j in range(J)] for _ in range(2)]
    tap, w = 0, {}

    def weight(k):                               # words of %[w], two a load
        if k not in w:
            d = g.memd("%[w]", 4 * (k & ~1))
            w[k & ~1], w[k | 1] = Half(d, 0), Half(d, 1)
        return w[k]
    for k in range(3 * planes):
        p = g.pointer("%[pp]", k, "%[x]")
        v = [g.at(p, n) for n in range(-1, 3)]
        for dx in range(3):
            for n in range(2):
                x = v[n + 1] if dx == 1 else g.lalign(v[n + 1], v[n], "#4") if dx == 0 else g.align(v[n + 2], v[n + 1], "#4")
                for j in range(J):
                    g.macc(acc[n][j], x, weight(tap * J + j))
            tap += 1
    for n in range(2):
        r = g.mul_hh_rnd(g.asr_wh_sat(acc[n][1] if J == 2 else g.zero(), acc[n][0], "r7"), wide.get(1))
        if add:
            r = g.adds_h(r, g.at("%[a]", n))
        g.put("%[o]", n, r)
    return g


def weigh(g, wide, pairs, J, blocks=1):
    """The weighted sums of the cells, two cells a vector of halfwords; pairs: functions that give those vectors, for each block one."""
    acc, sums = zip(*(sums_of(g, wide, J) for _ in range(blocks)))
    for k, pair in enumerate(pairs):
        g.mark()
        h = [pair(b) for b in range(blocks)]
        w = weights(g, 4 * J * k, J)
        for b in range(blocks):
            for j in range(J):
                g.dacc(acc[b][j], h[b], w[j])
    g.mark()
    to_bytes(g, sums, wide, J, fresh=True)


ALIGN = {8: "r0", 12: "r1", 16: "r2", 20: "r3", 24: "r4", 28: "r6", 32: "r7"}      # valign takes its amount from r0 to r7


def half(pair, k):
    return pair.hi if k & 1 else pair.lo


class Fetch:
    """32 pixels' patches by gathers, to %[set]: [g][row][column], pixel k's out of plane g ^ (k & 3); the fixed image's planes at %[f] are
    mixed in the same way. %[mix]: hvx::Mix. %[sp]: hvx::Spot; %[own]: the first pixel's place; %[origin]: place (0, 0), and none is beyond
    %[reach]. A gather takes 5 cycles at best and 14 with four threads at it, but no thread has to wait for it: while one plane's patches are
    fetched, the block works on those of the plane before."""
    def __init__(self, g, P):
        self.g, self.P, self.p, self.to = g, P, Ptr("%[origin]"), Ptr("%[set]")
        lane = g.at("%[mix]", 0)
        self.at = g.dmpy_hr(g.add_h(g.at("%[sp]", 0), g.add_h(lane, g.splat("%[own]"))), "%[pitch]")
        zero, fp, f = g.zero(), "%[f]", []
        odd, two = g.below_zero(g.at("%[mix]", 5), zero), g.below_zero(g.at("%[mix]", 6), zero)
        for pl in range(4):
            if pl:
                fp = g.plus(fp, "%[fps]")
            f.append(g.at(fp))
        ab, ba, cd, dc = g.mux(odd, f[1], f[0]), g.mux(odd, f[0], f[1]), g.mux(odd, f[3], f[2]), g.mux(odd, f[2], f[3])
        self.mixed = [hs.Mem() for _ in range(4)]
        for pl, (x, y) in enumerate(((cd, ab), (dc, ba), (ab, cd), (ba, dc))):
            g.put("%[mix]", pl - 4, g.mux(two, x, y), self.mixed[pl])
        self.patch = self.gathers(0)

    def gathers(self, pl):
        g, P, made = self.g, self.P, []
        first = g.with_load("%[mix]", 1 + pl, lambda x: g.add_w(self.at, x))
        for k in range(P * P):
            by = "#4" if k % P < P - 1 else "%[next]" if k < P * P - 1 else "%[back]"
            made.append(hs.Mem())
            g.op("gather", f"vtmp.w = vgather({self.p},m0,{first}.w).w; vmem({self.to}++#1) = vtmp.new; {self.p} = add({self.p},{by})",
                 [self.p, self.to, made[-1]], [self.p, self.to, first], n=3)
        return made

    def fixed(self, pl):
        return self.g.at("%[mix]", pl - 4, None, self.mixed[pl])

    def plane(self, pl):                         # what has been fetched of it, and the instructions that fetch the next one
        patch, begin = self.patch, len(self.g.ops)
        self.patch = self.gathers(pl + 1) if pl < 3 else None
        meanwhile = self.g.ops[begin:]
        del self.g.ops[begin:]
        return patch, meanwhile


def diffs(r, window, late=False):
    """One search: 32 pixels' differences from %[f] (its planes %[fps] apart). r = 1: to %[h] the nine sums, over all channels.
    r = 2: the 25 sums do not fit the registers, so the differences go there, [row][plane][column], and weigh_2 adds them.
    %[sp]: hvx::Spot: 128 - u, u, 128 - v, v; how far each pixel's place is from its own, in columns (low half) and rows (high half).
    window: (dx, dy): the patches come out of a window of the image, dx (0, 1 or 3) columns and dy (0 or 1) rows larger than a patch;
    %[p] walks through it, plane after plane, and %[corner] is how far its first pixel is from the first pixel's own place. A row of it is
    two loads, and the columns are aligned out of them. None: the pixels lie too far apart for that, and gathers fetch the patches (Fetch).
    late: each pixel's row is chosen after the interpolation across, which is more work for fewer registers.

    vmpa takes a cell's two values from a register pair, and a value belongs to two cells. No value is copied for that: the next one takes
    the place of the older one in the pair, so every other cell has its two the other way round, and takes the weights the same way."""
    N, P = 2 * r + 1, 2 * r + 2
    g = LBlock()
    wx, wy = g.pair(), g.pair()
    for i, d in enumerate((wx.lo, wx.hi, wy.lo, wy.hi)):
        g.at("%[sp]", i - 4, d)
    dx, dy = window or (0, 0)
    q = {}                                       # true where a pixel's place is a column, two columns, a row further on
    if dx or dy:
        z, more = g.zero(), g.sub_h(g.at("%[sp]", 0), g.splat("%[corner]"))
        for k, on in enumerate((dx > 0, dx > 1, dy > 0)):
            if on:                               # one bit of it to the sign
                q[k] = g.below_zero(g.asl_w(more, ("%[s31]", "%[s30]", "%[s15]")[k]), z)
    p, fp, sad = Ptr("%[p]"), "%[f]", {}
    fetch = None if window else Fetch(g, P)
    for pl in range(4):
        g.mark()
        begin = len(g.ops)
        if fetch:
            patch, meanwhile = fetch.plane(pl)
        elif pl:
            fp = g.plus(fp, "%[fps]")
            g.step(p, "%[pl]")
        f = g.at(fp) if window else fetch.fixed(pl)
        base, to = {}, {}

        def gathered(j):                         # row j of the patches: a function that puts a column into a register
            def pixel(i, d):
                k = (pl * P + j) * P + i
                if k // 16 not in base:
                    base[k // 16] = g.plus("%[q]", f"#{k // 16 * 2048 + 1024}")
                return g.at(base[k // 16], k % 16 - 8, d, patch[j * P + i])
            return pixel

        def loaded(j):                           # the same, of the window, with each pixel's own column
            first, second = g.loadu_mod(p, "#1"), g.loadu_mod(p, "m1")
            raw, two = {0: first}, {}

            def column(i, d=None):
                if i not in raw:
                    raw[i] = g.align(second, first, "#4" if i == 1 else ALIGN[4 * i], d)
                return raw[i]

            def by_two(i):
                if dx == 1:
                    return column(i)
                if i not in two:
                    x, y = column(i), column(i + 2)
                    two[i] = g.mux(q[1], y, x)
                return two[i]

            def pixel(i, d=None):
                if dx:
                    x, y = by_two(i), by_two(i + 1)
                    return g.mux(q[0], y, x, d)
                return column(i, d) if i or d is None else g.mov(first, d)
            return pixel
        col = [g.pair() for _ in range(N)]       # each column's last two rows, interpolated across

        def down(j, c):                          # the cell of rows j - 1 and j
            x = g.narrow(g.mpa_ub(col[c], wy if j & 1 else Rev(wy)), "r5")
            if r == 1:
                sad[j - 1, c] = g.sums(g.absdiff(x, f), "%[one]", sad.get((j - 1, c)))
                return
            if j not in to:
                to[j] = g.plus("%[h]", f"#{((j - 1) * 4 + pl) * N * 128}")
            g.put_new(to[j], c, g.absdiff(x, f))

        def across(pixel, use):                  # a row's cells across: use(column, its two values, their weights)
            two = g.pair()
            for i in range(P):
                pixel(i, half(two, i))
                if i:
                    use(i - 1, g.mpa_ub(two, wx if i & 1 else Rev(wx)))

        def cells(j, pixel):                     # row j of the patches, and with the row before down
            def use(c, x):
                g.narrow(x, "r5", half(col[c], j))
                if j:
                    down(j, c)
            across(pixel, use)
        above = {}
        for j in range(P + dy):
            pixel = loaded(j) if window else gathered(j)
            if not dy:
                cells(j, pixel)
            elif late:                           # each pixel's own row, chosen after the interpolation across
                def use(c, x):
                    x = g.narrow(x, "r5")
                    if j:
                        g.mux(q[2], x, above[c], half(col[c], j - 1))
                    above[c] = x
                    if j > 1:
                        down(j - 1, c)
                across(pixel, use)
            elif not j:                          # or before
                above = {i: pixel(i) for i in range(P)}
            else:
                def chosen(i, d):
                    x = pixel(i)
                    g.mux(q[2], x, above[i], d)
                    above[i] = x
                cells(j - 1, chosen)
        if fetch:
            g.ops[begin:] = hs.merge(g.ops[begin:], meanwhile).ops
            for k, o in enumerate(g.ops):
                o.idx = k
    g.mark()
    for k, x in enumerate(sad.values()):
        g.put("%[h]" if k < 8 else g.plus("%[h]", "#1024"), k % 8, x)
    if window:
        g.own = {"down": '"r"(rs - 128)', "pl": f'"r"(ps - {P + dy} * rs)'}
    else:
        g.own = {"next": f'"r"(rs - {4 * (P - 1)})', "back": f'"r"(-{P - 1} * rs - {4 * (P - 1)})'}
    return g


def locate():
    """hvx::locate for two blocks of 32 pixels: their motion at %[fl], two hvx::Spot to %[to] (5 vectors each), their boxes to %[box],
    two words each. A block's smallest step and the largest one's complement are looked for together, in the even and the odd words."""
    g = LBlock()
    zero, low7, one28, none, corner = g.zero(), g.splat("%[low7]"), g.splat("%[one28]"), g.splat("%[none]"), g.splat("%[corner]")
    lane = g.at("%[lane]")
    odd, second = g.below_zero(g.asl_w(lane, "%[s31]"), zero), g.below_zero(g.asl_w(lane, "%[s30]"), zero)
    by4, by8, by16, by32 = (g.splat(f"%[x{k}]") for k in (4, 8, 16, 32))

    def with_neighbour(x, by):
        return g.min_h(x, g.delta(x, by))
    t = []
    for n in range(2):
        def out(k, x):
            g.put("%[to]", 5 * n + k - 5, x)
        p = g.avg_h_rnd(g.at("%[fl]", n), zero)
        b = g.and_(p, low7)
        b = g.she_b(b, b)
        u, v = g.she_h(b, b), g.sho_h(b, b)
        out(0, g.a2(".b = vsub({a}.b,{b}.b)", one28, u))
        out(1, u)
        out(2, g.a2(".b = vsub({a}.b,{b}.b)", one28, v))
        out(3, v)
        own = g.add_h(lane, g.splat(f"%[own{n}]"))
        step = g.sub_h(g.min_h(g.max_h(g.adds_h(own, g.asr_h(p, "r5")), zero), corner), own)
        out(4, step)
        inside = g.first(f"%[left{n}]")
        lo, hi = g.mux(inside, step, none), g.mux(inside, g.not_(step), none)
        t.append(with_neighbour(g.mux(odd, with_neighbour(hi, by4), with_neighbour(lo, by4)), by8))
    both = with_neighbour(with_neighbour(g.mux(second, t[1], t[0]), by16), by32)
    g.put("%[box]", 0, g.min_h(both, g.ror(both, "%[r64]")))
    return g


def weigh_1(searches, J, blocks=1):
    """%[h]: nine sums a search and block, the blocks beside each other."""
    g = LBlock()
    cells, base = 9 * searches, {}

    def cell(c):                                 # its place
        if c // 16 not in base:
            base[c // 16] = g.plus("%[h]", f"#{c // 16 * 2048 + 1024}")
        return base[c // 16], c % 16 - 8

    def pair(k, b):
        at = [cell(((c // 9) * blocks + b) * 9 + c % 9) for c in range(2 * k, min(2 * k + 2, cells))]
        x = g.at(*at[0])
        return g.with_load(*at[1], lambda y: g.she_h(y, x)) if at[1:] else g.she_h(g.zero(), x)
    weigh(g, Wide(g), [partial(pair, k) for k in range((cells + 1) // 2)], J, blocks)
    return g


def weigh_plain():
    """405, where every output takes one of the nine sums at %[h]: make_plain in l4_spec.h. %[w]: its K; %[t]: its C, each beside a vector not
    used here."""
    g = LBlock()
    wide, one, out, base = Wide(g), g.splat("%[one1]"), "%[o]", g.plus("%[h]", "#1024")
    k = [Half(d, n) for d in (g.memd("%[w]", 8 * i) for i in range(8)) for n in range(2)]
    h = []
    for i, o in enumerate((0, 1, 4, 5, 8)):
        x = g.at("%[h]", o) if o < 8 else g.at(base)
        if o < 8:
            x = g.with_load("%[h]", o + 2, lambda y: g.she_h(y, x))
        x = g.subs_uh(g.asl_h(x, "%[four]"), g.splat(k[3 * i + 1]))
        t = g.pair()
        wide.get(2 * o, t.lo)
        if o < 8:
            wide.get(2 * o + 4, t.hi)
        else:
            g.op("alu", f"{t.hi} = vxor({t.hi},{t.hi})", [t.hi], [])
        g.mpyacc_uhr(t, x, k[3 * i])
        h.append(g.mulhi_uh(g.or_(g.sho_h(t.hi, t.lo), one), g.splat(k[3 * i + 2])))
    h.append(g.zero())
    for o in range(0, 6, 2):
        if o:
            out = g.plus(out, "%[ps]")
        g.put_new(out, 0, g.sat_ub(h[o + 1], h[o]))
    return g


def weigh_2(J):
    N = 5
    g = LBlock()

    def total(c):
        j, i = divmod(c, N)
        t = None
        for half in range(2):
            b = g.plus("%[h]", f"#{(j * 4 + 2 * half) * N * 128 + 512}")
            for pl in range(2):
                t = g.with_load(b, pl * N + i - 4, lambda x: g.sums(x, "%[one]", t))
        return t

    # vdmpy multiplies the even words by its scalar's first two bytes and the odd words by the other two. So one accumulator sums output
    # c for the even pixels and output c + 1 for the odd ones, a second one, from the pixels changed in pairs, the other way round: each
    # weight is loaded once, not twice beside itself, and few packets need both memory slots, which costs a cycle when four threads run.
    wide = Wide(g)
    by4, apart = wide.get(J + 1), wide.get(J)
    pairs = [[g.pair() for _ in range(2)] for c in range(0, J, 4)]
    acc = [[wide.get(c // 2, half(p, c // 2)) for p in pairs[c // 4]] for c in range(0, J, 2)]
    for k in range(13):
        g.mark()
        a = total(2 * k)
        h = g.she_h(total(2 * k + 1) if 2 * k + 1 < N * N else g.zero(), a)
        two = h, g.delta(h, by4)
        w = weights(g, 2 * J * k, J // 2)
        for sums, x in zip(acc, w):
            for n in range(2):
                g.dacc(sums[n], two[n], x)
    g.mark()
    out, one = "%[o]", g.splat("%[one1]")
    for c, both in enumerate(pairs):
        if c:
            out = g.plus(out, "%[ps]")
        q, S = wide.get(J // 2 + c), wide.get(J // 2 + J // 4 + c)
        x, y = (g.mulhi_uh(g.or_(g.asrv_wuh_sat(p, q), one), S) for p in both)
        g.put_new(out, 0, g.delta(g.sat_ub(y, x), apart))
    return g


def still(J=8, planes=2):
    """427: %[b0..2]: the rows above, here and below of the frame before; %[n]: this frame's."""
    g = LBlock()
    wide = Wide(g)
    now = ["%[n]"]
    for _ in range(planes - 1):
        now.append(g.plus(now[-1], "%[sps]"))
    now = [g.at(p) for p in now]
    sad = []
    for dy in range(3):
        cell = [None] * 3
        p = f"%[b{dy}]"
        for pl in range(planes):
            if pl:
                p = g.plus(p, "%[sps]")
            a, b, c = g.at(p, -1), g.at(p, 0), g.at(p, 1)
            for i, x in enumerate((g.lalign(b, a, "#4"), b, g.align(c, b, "#4"))):
                cell[i] = g.sums(g.absdiff(x, now[pl]), "%[one]", cell[i])
        sad += cell
    sad.append(g.zero())
    weigh(g, wide, [lambda _, k=k: g.she_h(sad[2 * k + 1], sad[2 * k]) for k in range(5)], J)
    return g


IN = {
    "pp": ("const uint8_t* const* pp", '"r"(pp)'), "x": ("int x", '"r"(x)'), "w": ("const int32_t* w", '"r"(w)'),
    "t": ("const uint8_t* wide", '"r"(wide + 1024)'), "o": ("uint8_t* out", '"r"(out)'), "ps": ("int ps", '"r"(ps)'),
    "a": ("const uint8_t* add", '"r"(add)'), "aps": ("int addps", '"r"(addps)'), "mask": ("", '"r"(0x00FF00FF)'),
    "one1": ("", '"r"(0x00010001)'), "two": ("", '"r"(2)'), "four": ("", '"r"(4)'),
    "s": ("const int32_t* sums", '"r"(sums)'), "ss": ("int step", '"r"(4 * step)'),
    "q": ("const void* q", '"r"(q)'), "sp": ("const void* spot", '"r"((const uint8_t*)spot + 512)'), "h": ("void* h", '"r"(h)'),
    "f": ("const uint8_t* f", '"r"(f)'), "fps": ("int fps", '"r"(fps)'), "one": ("", '"r"(0x01010101)'),
    "s31": ("", '"r"(31)'), "s30": ("", '"r"(30)'), "s15": ("", '"r"(15)'),
    "fl": ("const uint8_t* flow", '"r"(flow)'), "to": ("void* spots", '"r"((uint8_t*)spots + 640)'), "box": ("void* boxes", '"r"(boxes)'),
    "lane": ("const void* lane", '"r"(lane)'),
    "own0": ("int own0", '"r"(own0)'), "own1": ("int own1", '"r"(own1)'), "corner": ("int corner", '"r"(corner)'),
    "left0": ("int left0", '"r"(left0)'), "left1": ("int left1", '"r"(left1)'), "r64": ("", '"r"(64)'),
    "low7": ("", '"r"(0x007F007F)'), "one28": ("", '"r"(0x80808080)'), "none": ("", '"r"(0x7FFF7FFF)'),
    "x32": ("", '"r"(0x20202020)'), "x16": ("", '"r"(0x10101010)'), "x8": ("", '"r"(0x08080808)'), "x4": ("", '"r"(0x04040404)'),
    "p": ("const uint8_t* from, int ps, int rs", '"r"(from)'), "down": ("", None), "pl": ("", None),
    "origin": ("const uint8_t* origin, int rs", '"r"(origin)'), "set": ("void* set", '"r"(set)'), "mix": ("void* mix", '"r"(mix)'),
    "own": ("int own", '"r"(own)'), "pitch": ("", '"r"(4 | rs << 16)'),
    "reach": ("int reach", '"r"(reach)'), "next": ("", None), "back": ("", None),
    "end": ("", '"r"(end)'),
    "b0": ("const uint8_t* b0", '"r"(b0)'), "b1": ("const uint8_t* b1", '"r"(b1)'), "b2": ("const uint8_t* b2", '"r"(b2)'),
    "n": ("const uint8_t* now", '"r"(now)'), "sps": ("int sps", '"r"(sps)'),
}


def write(job_way):
    """One of the ways to write a block: (packets, lines, schedule, operands of its own), or None without registers for it."""
    (name, makes, _, (sregs, dregs)), way = job_way
    g = makes[way]()
    own = getattr(g, "own", {})
    if name in FOUND:
        r = hs.recorded(g, *FOUND[name], sregs=sregs, dregs=dregs)
        if r:
            return (*r, "found by --search", own)
        print(f"{name}: not the block its schedule was found for; run --search", file=sys.stderr)
    try:
        r = hs.best(g, windows=(24, 36, 50, 70, 100, 140), limits=(32, 31, 30, 29, 28, 27, 26), spare=int(len(dregs) > 3),
                    sregs=sregs, dregs=dregs)
    except SystemExit:
        return None
    return (*r, own)


def emit(job, ways):
    name, _, ins, (sregs, dregs) = job
    ways = [w for w in ways if w]
    if not ways:
        raise SystemExit(f"{name}: no schedule could be given registers; run --search")
    found = min(ways, key=lambda w: len(w[1]))   # the shortest
    packets, lines, how, own = found
    text = "\n".join(lines)
    amounts = {r: a for a, r in ALIGN.items() if re.search(rf"valign\([^)]*,{r}\)", text)}
    # what the block finds in fixed registers: the modifiers of %[p], the amounts of shifts and alignments
    pre = [[f"{m} = %[{k}]"] for m, k in (("m0", "reach"), ("m1", "down")) if re.search(rf"\b{m}\b", text)]
    fixed = [f"{r} = #{a}" for r, a in amounts.items()] + (["r5 = #7"] if "r5)" in text else [])
    if "r7" not in amounts and "r7)" in text:
        fixed.append("r7 = %[R]")
    if "r6" not in amounts and "r6)" in text:
        fixed.append("r6 = #8")
    pre += [fixed[k:k + 4] for k in range(0, len(fixed), 4)]
    all_text = text + "\n".join(x for p in pre for x in p)
    used = [k for k in ins if f"%[{k}]" in all_text]
    par = [IN[k][0] for k in ins if IN[k][0]] + (["int R"] if "%[R]" in all_text else [])
    clob = [f"v{i}" for i in range(32)] + [f"r{i}" for i in sorted({5, 6, 7, *(int(r[1:]) for r in amounts), *sregs, *dregs, *(d + 1 for d in dregs)})] + [p[0][:2] for p in pre if p[0][0] == "m"] + [f"q{k}" for k in range(4) if re.search(rf"\bq{k}\b", text)] + ["memory"]
    loop = []
    if "x" in ins:                               # a convolution goes on to the row's end by itself
        step = 256 if name.endswith("_64") else 128
        on = [f"%[{k}] = add(%[{k}],#{step})" for k in ("a", "s", "x", "o") if k in used]
        par, used, all_text = par + ["int end"], used + ["end"], all_text + "%[end]"
        clob.insert(-1, "p0")
        loop = ["{ " + "; ".join(on[:-2]) + " }"] * (len(on) > 2) + ["{ p0 = cmp.gt(%[end],%[x]); if (p0.new) jump:t 1b; " + "; ".join(on[-2:]) + " }"]
    body = [f'"{{ {"; ".join(p)} }}\\n"' for p in pre] + ['"1:\\n"'] * bool(loop) + [f'"{x}\\n"' for x in lines + loop]
    n = sum(o.n for p in packets for o in p)
    # what the block steps, while it still reads the others: in registers of their own (&), even if one of those starts with the same value
    changed = [k for k in used if k in ("p", "origin", "set") or loop and k in ("a", "s", "x", "o")]
    return name, len(lines), (
        f"// {n} instructions in {len(lines)} packets (schedule {how})\n"
        f"inline {'int' if loop else 'void'} {name}({', '.join(par)}) {{\n  __asm__ __volatile__(\n      " + "\n      ".join(body)
        + "\n      : " + ", ".join(f"[{k}] {IN[k][1].replace(chr(34) + 'r', chr(34) + '+&r')}" for k in changed)
        + "\n      : " + ", ".join([f"[{k}] {own.get(k) or IN[k][1]}" for k in used if k not in changed] + (['[R] "r"(R)'] if "%[R]" in all_text else []))
        + "\n      : " + ", ".join(f'"{c}"' for c in clob) + ");\n" + "  return x;\n" * bool(loop) + "}\n")


CONV = ["pp", "x", "w", "t", "o", "ps", "one1", "two"]
DIFF, WEIGH = ["sp", "f", "fps", "h", "one"], ["h", "w", "t", "o", "ps", "one", "one1"]
FEW = ((8, 9, 10, 11, 12, 13), (14, 16, 18))     # single registers, pairs
MORE = ((8, 9, 10, 11), (12, 14, 16, 18, 20, 22))
ONES = ((8, 9, 10, 11, 12, 13, 14), ())
# The windows of diffs. r = 2: a smaller window takes a larger one's block. With a block of its own for each of the six, 411 was 38 KB of code,
# most of it cold when its turn came, and took 3 % longer (measured, V73).
WINDOWS = [(1, dx, dy) for dy in (0, 1) for dx in (0, 1, 3)] + [(2, 1, 0), (2, 1, 1), (2, 3, 1)]
JOBS = [
    ("conv_1s_8", [partial(conv, 8, 1, s2=True)], CONV, FEW),                                 # 416
    ("conv_2_8", [partial(conv, 8, 2)], CONV, FEW),                                           # 417, 424, 425, 429, 430
    ("conv_2_8_add", [partial(conv, 8, 2, add=True)], CONV + ["a", "aps", "mask"], FEW),      # 418
    ("conv_2s_8", [partial(conv, 8, 2, s2=True)], CONV, FEW),                                 # 423
    ("conv_2s_8_sums", [partial(conv, 8, 2, s2=True, sums=True)], CONV + ["s", "ss"], FEW),   # 428
    ("conv_2s_16", [partial(conv, 16, 2, s2=True)], CONV, FEW),                               # 419
    ("conv_2s1_16", [partial(conv, 16, 2, s2=True, fold=True)], CONV, FEW),                   # 406
    ("conv_4_16", [partial(conv, 16, 4)], CONV, FEW),                                         # 407 - 409, 413, 414, 421
    ("conv_4x_16", [partial(conv, 16, 4, extra=2)], CONV, FEW),                               # 420
    ("conv_4s_16", [partial(conv, 16, 4, s2=True)], CONV, FEW),                               # 412
    ("conv_4_2_add", [partial(conv, 2, 4, add=True)], CONV + ["a"], FEW),                     # 410, 415
    ("conv_2_2_add", [partial(conv, 2, 2, add=True)], CONV + ["a"], FEW),                     # 426
    ("conv_4_2", [partial(conv, 2, 4)], CONV, FEW),                                           # the coarsest level's
    ("conv_2_2", [partial(conv, 2, 2)], CONV, FEW),
    ("conv_2_1", [partial(conv, 1, 2)], CONV, FEW),                                           # 431
    ("conv_4_2_add_64", [partial(narrow, 2, 4, add=True)], CONV + ["a"], FEW),                # the same, 64 pixels
    ("conv_2_2_add_64", [partial(narrow, 2, 2, add=True)], CONV + ["a"], FEW),
    ("conv_4_2_64", [partial(narrow, 2, 4)], CONV, FEW),
    ("conv_2_2_64", [partial(narrow, 2, 2)], CONV, FEW),
    ("conv_2_1_64", [partial(narrow, 1, 2)], CONV, FEW),
    *((f"apart_{r}", [partial(diffs, r, None)], ["origin", "set", "q"] + DIFF + ["mix", "own", "pitch", "reach", "next", "back"], ONES) for r in (1, 2)),
    *((f"near_{r}_{dx}{dy}", [partial(diffs, r, (dx, dy), (r, dy) == (2, 1))], ["p"] + DIFF + ["corner", "down", "pl", "s31", "s30", "s15"], ONES)
      for r, dx, dy in WINDOWS),
    ("locate_2", [locate], ["fl", "to", "box", "lane", "own0", "own1", "corner", "left0", "left1", "r64", "low7", "one28", "none", "s31", "s30",
                            "x32", "x16", "x8", "x4"], ((), ())),
    ("weigh_plain", [weigh_plain], WEIGH + ["four"], MORE),                                              # 405
    ("weigh_9_9", [partial(weigh_1, 1, 9)], WEIGH, MORE),                                     # and with any other weights
    ("weigh_18_8", [partial(weigh_1, 2, 8)], WEIGH, MORE),                                    # 422
    ("weigh_18_8_2", [partial(weigh_1, 2, 8, 2)], WEIGH, MORE),                               # two blocks of it
    ("weigh_25_16", [partial(weigh_2, 16)], WEIGH, MORE),                                     # 411
    ("still_427", [still], ["b0", "b1", "b2", "n", "sps", "w", "t", "o", "ps", "one", "one1"], FEW),
]


# Schedules found by hvx_search.cpp: a line with a block's name and how its registers are given, then each instruction's packet.
RECORD = Path(__file__).with_name("l4_schedules.txt")


def read_record():
    found = {}
    for line in RECORD.read_text().splitlines() if RECORD.exists() else ():
        if line[0] not in " #":
            name, apart = line.split()
            found[name] = ([], int(apart))
        elif line[0] == " ":
            found[name][0].extend(map(int, line.split()))
    return found


FOUND = read_record()


def search(seconds, names):
    """Looks for shorter schedules of these blocks, each for so many seconds, and keeps what is better than the recorded one."""
    with TemporaryDirectory() as tmp:
        subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-o", f"{tmp}/search", RECORD.with_name("hvx_search.cpp")], check=True)

        def one(job):
            name, makes, _, (sregs, dregs) = job
            g = makes[0]()
            old = FOUND.get(name) if hs.recorded(g, *FOUND.get(name, ([], 0)), sregs=sregs, dregs=dregs) else None
            r = subprocess.run([f"{tmp}/search", str(seconds)], input=hs.problem(g, len(sregs), len(dregs), old and old[0]),
                               capture_output=True, text=True)
            print(name, r.stderr.strip(), file=sys.stderr)
            if not r.returncode:
                apart, *at = map(int, r.stdout.split())
                if not old or max(at) < max(old[0]):
                    FOUND[name] = (at, apart)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(one, [j for j in JOBS if j[0] in names]))
    out = ["# Written by gen_l4_asm.py --search: a block, how its registers are given, each instruction's packet"]
    for name in (j[0] for j in JOBS if j[0] in FOUND):
        at, apart = FOUND[name]
        out += [f"{name} {apart}"] + [" " + " ".join(map(str, at[k:k + 32])) for k in range(0, len(at), 32)]
    RECORD.write_text("\n".join(out) + "\n")


def main():
    if "--search" in sys.argv:
        k = sys.argv.index("--search")
        return search(float(sys.argv[k + 1]), sys.argv[k + 2:])
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    jobs = [j for j in JOBS if not only or j[0] in only]
    tasks = [(j, w) for j in jobs for w in range(len(j[1]))]
    with ProcessPoolExecutor() as pool:
        ways = list(pool.map(write, tasks))
    done = [emit(j, [r for (k, _), r in zip(tasks, ways) if k is j]) for j in jobs]
    if "--stats" in sys.argv:
        for name, n, _ in done:
            print(f"  {name:18s} {n:4d} packets")
        return
    print("// SPDX-License-Identifier: GPL-3.0-or-later\n// Generated by kernels/gen/gen_l4_asm.py -- do not edit; regenerate.\n#pragma once\n#include <stdint.h>\n"
          "namespace l4 {\nnamespace block {\n" + "\n".join(t for _, _, t in done) + "}  // namespace block\n}  // namespace l4")


if __name__ == "__main__":
    main()
