#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""The inner loops of LSFG 4's kernels (l4_hvx.h) as scheduled HVX code: l4_asm.h. Each block makes 32 pixels of every output.

  python3 dsp/kernels/gen/gen_l4_asm.py > dsp/kernels/l4_asm.h     (--stats: packets only)

Convolutions: 36 taps x 16 outputs take 576 vrmpy, so 288 packets, plus two double multiplies an output for the exact scaling;
the compiler took 730 packets for that, these blocks about 330. With all outputs in one block the 16 sums stay in registers and
each input vector is loaded (and aligned) once. Matching: 32 neighbours mostly move alike, so their patches are read with plain
loads from one window a little larger than a patch, and each pixel picks its own place there. (Gathers would do for any motion,
but on the V73 of a Snapdragon 8 Gen 2, with four threads at it, one gather of 32 neighbours takes 40 cycles, a load and a store 7.)
The assembler checks every packet, tests/test_l4_kernels.cpp the bytes.
"""
from __future__ import annotations

import re
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hvx_sched as hs  # noqa: E402
from hvx_sched import Block, Half, Mem, Pair, Ptr, S  # noqa: E402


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
    """The table of splats: bias and multiplier of every output; %[t] points at its ninth vector."""
    def __init__(self, g):
        self.g, self.second = g, None

    def get(self, k, d=None):
        if k < 16:
            return self.g.at("%[t]", k - 8, d)
        if self.second is None:
            self.second = self.g.plus("%[t]", "#2048")
        return self.g.at(self.second, k - 24, d)


def to_bytes(g, acc, wide, J, add=None):
    """The sums scaled (r7: the shift), limited and stored: four outputs a vector, the vectors %[ps] apart."""
    out = "%[o]"
    mask = None
    for o in range(0, J, 4):
        if o:
            out = g.plus(out, "%[ps]")
        h = [g.mulhi32(acc[o + j], wide.get(2 * (o + j) + 1)) if o + j < J else None for j in range(4)]
        if any(x is None for x in h):
            z = g.zero()
            h = [z if x is None else x for x in h]
        x, y = g.asr_wh_rnd_sat(h[2], h[0], "r7"), g.asr_wh_rnd_sat(h[3], h[1], "r7")
        if add:
            a = g.at("%[a]" if not o else g.plus("%[a]", "%[aps]"))
            if mask is None:
                mask = g.splat("%[mask]")
            x, y = g.adds_h(x, g.and_(a, mask)), g.adds_h(y, g.lsr_uh(a, "r6"))
        g.put(out, 0, g.sat_ub(y, x))


def conv(J, planes, s2=False, fold=False, extra=0, add=False, sums=False):
    g = LBlock()
    wide = Wide(g)
    acc = [wide.get(2 * j) for j in range(J)]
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
        to_bytes(g, acc, wide, J, add)
    else:
        h = [g.mulhi32(acc[j], wide.get(2 * j + 1)) for j in range(J)]
        r = g.asr_wh_rnd_sat(h[1] if J == 2 else g.zero(), h[0], "r7")
        if add:
            r = g.adds_h(r, g.at("%[a]"))
        g.put("%[o]", 0, r)
    return g


def weigh(g, wide, pairs, J):
    """The weighted sums of the cells, two cells a vector of halfwords; pairs: functions that give those vectors."""
    acc = [wide.get(2 * j) for j in range(J)]
    for k, pair in enumerate(pairs):
        h = pair()
        w = weights(g, 4 * J * k, J)
        for j in range(J):
            g.dacc(acc[j], h, w[j])
    to_bytes(g, acc, wide, J)


def from_memory(g, P, plane):
    """The patches as gathers left them: %[q], [plane][row][column]."""
    base = {}

    def patch(j, i, d):
        k = (plane * P + j) * P + i
        b = k // 16
        if b not in base:
            base[b] = g.plus("%[q]", f"#{b * 2048 + 1024}")
        return g.at(base[b], k % 16 - 8, d)
    return patch


ALIGN = {8: "r0", 12: "r1", 16: "r2", 20: "r3", 24: "r4", 28: "r6", 32: "r7"}      # valign takes its amount from r0 to r7


class Window:
    """One plane's patches from a window of the image, dx (0, 1 or 3) columns and dy (0 or 1) rows larger than a patch. %[p] walks
    through it, plane after plane. q: predicates, true where a pixel's place is a column, two columns, a row further on.
    vectors: a row is two loads and the columns are aligned out of them; otherwise every column is a load, which takes both
    memory slots of its packet."""
    def __init__(self, g, P, dx, dy, q, plane, vectors):
        self.g, self.P, self.dx, self.dy, self.q, self.vectors = g, P, dx, dy, q, vectors
        self.p, self.columns, self.at = Ptr("%[p]"), P + dx, (0, 0)
        self.raw, self.two = {}, {}
        if plane:
            g.step(self.p, "%[pl]")

    def back(self):                              # from a row's last load to the next row's first
        return 128 if self.vectors else 4 * (self.columns - 1)

    def pixel(self, j, i, d=None):               # what is read: strictly row by row, column by column
        while (j, i) not in self.raw:
            y, x = self.at
            to = d if (y, x) == (j, i) else None
            if self.vectors:
                if x == 0:
                    self.raw[y, 0] = self.g.loadu_mod(self.p, "#1", to)
                    self.second = self.g.loadu_mod(self.p, "m1")
                else:
                    self.raw[y, x] = self.g.align(self.second, self.raw[y, 0], "#4" if x == 1 else ALIGN[4 * x], to)
            else:
                self.raw[y, x] = self.g.loadu_mod(self.p, "m1" if x == self.columns - 1 else "m0", to)
            self.at = (y, x + 1) if x + 1 < self.columns else (y + 1, 0)
        return self.raw[j, i]

    def across(self, j, i, d=None):              # with the pixel's column
        if not self.dx:
            return self.pixel(j, i, d)

        def two(k):
            if self.dx == 1:
                return self.pixel(j, k)
            if (j, k) not in self.two:
                a = self.pixel(j, k)
                self.two[j, k] = self.g.mux(self.q[1], self.pixel(j, k + 2), a)
            return self.two[j, k]
        a = two(i)
        return self.g.mux(self.q[0], two(i + 1), a, d)

    def __call__(self, j, i, d):
        if self.dx:
            return self.across(j, i, d)
        if (j, i) in self.raw:
            return self.g.mov(self.raw[j, i], d)
        return self.pixel(j, i, d)


def across_and_down(g, P, patch, wx, wy, use, twice, down=None):
    """One plane of one search: every cell's interpolated value, to use(j, i, value). patch(j, i, d): a pixel of the patches, to d.
    A cell needs its two pixels in a register pair, so the inner pixels are needed twice: fetched again (cell by cell or two cells
    by two), or copied. down: a predicate, true for the pixels that are a row further on: there are P + 1 rows then, and each pixel
    picks its rows after the interpolation across, which leaves less to pick and to keep than doing it before."""
    N = P - 1

    def across(j, to):                           # says each cell's number as soon as it is written
        if twice == "cells":
            for i in range(N):
                q = g.pair()
                patch(j, i, q.lo)
                patch(j, i + 1, q.hi)
                g.narrow(g.mpa_ub(q, wx), "r5", to[i])
                yield i
            return
        two = []
        for i in range(0, P, 2):
            two.append(g.pair())
            patch(j, i, two[-1].lo)
            patch(j, i + 1, two[-1].hi)
            if i:                                # the cell between this pair and the one before
                m = g.pair()
                if twice:
                    patch(j, i - 1, m.lo)
                    patch(j, i, m.hi)
                else:
                    g.mov(two[-2].hi, m.lo)
                    g.mov(two[-1].lo, m.hi)
                g.narrow(g.mpa_ub(m, wx), "r5", to[i - 1])
                yield i - 1
            g.narrow(g.mpa_ub(two[-1], wx), "r5", to[i])
            yield i
    if down is not None:
        rows = [[g.v() for _ in range(N)] for _ in range(P + 1)]
        for j in range(P + 1):
            for i in across(j, rows[j]):
                if j > 1:
                    c = g.pair()
                    g.mux(down, rows[j - 1][i], rows[j - 2][i], c.lo)
                    g.mux(down, rows[j][i], rows[j - 1][i], c.hi)
                    use(j - 2, i, g.narrow(g.mpa_ub(c, wy), "r5"))
        return
    col = [g.pair() for _ in range(N)]
    for _ in across(0, [c.lo for c in col]):
        pass
    for j in range(N):
        for i in across(j + 1, [c.hi for c in col]):
            c = col[i]
            if j + 1 < N:
                col[i] = g.pair()
                g.mov(c.hi, col[i].lo)
            use(j, i, g.narrow(g.mpa_ub(c, wy), "r5"))


def diffs(r, window, twice, vectors=False):
    """One search: 32 pixels' differences from %[f] (its planes %[fps] apart). r = 1: to %[h] the nine sums, over all channels.
    r = 2: the 25 sums do not fit the registers, so the differences go there, [row][plane][column], and weigh_2 adds them.
    %[sp]: hvx::Spot: 128 - u, u, 128 - v, v; how far each pixel's place is from its own, in columns (low half) and rows (high half);
    %[corner]: the same for the window's first. window: (dx, dy) of Window, or None for patches in memory."""
    N, P = 2 * r + 1, 2 * r + 2
    g = LBlock()
    wx, wy = g.pair(), g.pair()
    for i, d in enumerate((wx.lo, wx.hi, wy.lo, wy.hi)):
        g.at("%[sp]", i - 4, d)
    if window:
        dx, dy = window
        q, need = {}, [k for k, on in enumerate((dx > 0, dx > 1, dy > 0)) if on]
        if need:
            z, more = g.zero(), g.sub_h(g.at("%[sp]", 0), g.splat("%[corner]"))
            for k in need:                       # one bit of it to the sign
                q[k] = g.below_zero(g.asl_w(more, ("%[s31]", "%[s30]", "%[s15]")[k]), z)
    fp, sad = "%[f]", {}
    for pl in range(4):
        if pl:
            fp = g.plus(fp, "%[fps]")
        f = g.at(fp)
        to = {}

        def use(j, i, x):
            d = g.absdiff(x, f)
            if r == 1:
                sad[j, i] = g.sums(d, "%[one]", sad.get((j, i)))
                if pl == 3:
                    k = j * N + i
                    g.put("%[h]" if k < 8 else g.plus("%[h]", "#1024"), k % 8, sad[j, i])
            else:
                if j not in to:
                    to[j] = g.plus("%[h]", f"#{(j * 4 + pl) * N * 128}")
                g.put(to[j], i, d)
        patch = Window(g, P, dx, dy, q, pl, vectors) if window else from_memory(g, P, pl)
        if window:
            g.own = {"down": f'"r"(rs - {patch.back()})', "pl": f'"r"(ps - {P + dy} * rs)'}
        across_and_down(g, P, patch, wx, wy, use, twice, q[2] if window and dy else None)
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


def gathers(r):
    """32 pixels' patches by gathers, to %[set]: [g][row][column], pixel k's out of plane g ^ (k & 3), and to %[mixed] the four planes
    of %[f] mixed in the same way. %[sp]: hvx::Spot; %[own]: the first pixel's place; %[origin]: place (0, 0), and none is beyond %[reach]."""
    P = 2 * r + 2
    g = LBlock()
    zero, lane = g.zero(), g.at("%[lane]")
    odd, two = g.below_zero(g.asl_w(lane, "%[s31]"), zero), g.below_zero(g.asl_w(lane, "%[s30]"), zero)
    at = g.dmpy_hr(g.add_h(g.at("%[sp]", 0), g.add_h(lane, g.splat("%[own]"))), "%[pitch]")
    at = g.dmpy_hr(g.and_(lane, g.splat("%[three]")), "%[ps]", at)
    one = g.mux(odd, g.splat("%[less]"), g.splat("%[ps]"))          # from plane k & 3 to the one beside it, to the one two further
    other = g.mux(two, g.splat("%[less2]"), g.splat("%[ps2]"))
    f, fp = [], "%[f]"
    for pl in range(4):
        if pl:
            fp = g.plus(fp, "%[fps]")
        f.append(g.at(fp))
    ab, ba, cd, dc = g.mux(odd, f[1], f[0]), g.mux(odd, f[0], f[1]), g.mux(odd, f[3], f[2]), g.mux(odd, f[2], f[3])
    for pl, (x, y) in enumerate(((cd, ab), (dc, ba), (ab, cd), (ba, dc))):
        g.put("%[mixed]", pl, g.mux(two, x, y))
    p, to = Ptr("%[origin]"), Ptr("%[set]")
    first = [at, g.add_w(at, one), g.add_w(at, other)]
    first.append(g.add_w(first[1], other))
    for pl in range(4):
        for j in range(P):
            for i in range(P):
                by = "#4" if i < P - 1 else "%[next]" if j < P - 1 else "%[back]"
                g.op("gather", f"vtmp.w = vgather({p},m0,{first[pl]}.w).w; vmem({to}++#1) = vtmp.new; {p} = add({p},{by})", [p, to], [p, to, first[pl]], n=3)
    g.own = {"next": f'"r"(rs - {4 * (P - 1)})', "back": f'"r"(-{P - 1} * rs - {4 * (P - 1)})'}
    return g


def weigh_1(searches, J):
    """%[h]: nine sums a search."""
    g = LBlock()
    cells = 9 * searches
    second = []

    def cell(c):
        if c < 8:
            return g.at("%[h]", c)
        if not second:
            second.append(g.plus("%[h]", "#2048"))
        return g.at(second[0], c - 16)
    weigh(g, Wide(g), [lambda k=k: g.she_h(cell(2 * k + 1) if 2 * k + 1 < cells else g.zero(), cell(2 * k)) for k in range((cells + 1) // 2)], J)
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
                t = g.sums(g.at(b, pl * N + i - 4), "%[one]", t)
        return t

    def pair(k):
        a = total(2 * k)
        return g.she_h(total(2 * k + 1) if 2 * k + 1 < N * N else g.zero(), a)
    weigh(g, Wide(g), [lambda k=k: pair(k) for k in range(13)], J)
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
    weigh(g, wide, [lambda k=k: g.she_h(sad[2 * k + 1], sad[2 * k]) for k in range(5)], J)
    return g


IN = {
    "pp": ("const uint8_t* const* pp", '"r"(pp)'), "x": ("int x", '"r"(x)'), "w": ("const int32_t* w", '"r"(w)'),
    "t": ("const uint8_t* wide", '"r"(wide + 1024)'), "o": ("uint8_t* out", '"r"(out)'), "ps": ("int ps", '"r"(ps)'),
    "a": ("const uint8_t* add", '"r"(add)'), "aps": ("int addps", '"r"(addps)'), "mask": ("", '"r"(0x00FF00FF)'),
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
    "p": ("const uint8_t* from, int ps, int rs", '"+r"(from)'), "four": ("", '"r"(4)'), "down": ("", None), "pl": ("", None),
    "origin": ("const uint8_t* origin, int rs", '"+r"(origin)'), "set": ("void* set", '"+r"(set)'), "mixed": ("void* mixed", '"r"(mixed)'),
    "own": ("int own", '"r"(own)'), "pitch": ("", '"r"(4 | rs << 16)'), "three": ("", '"r"(3)'), "less": ("", '"r"(-ps)'), "ps2": ("", '"r"(2 * ps)'),
    "less2": ("", '"r"(-2 * ps)'), "reach": ("int reach", '"r"(reach)'), "next": ("", None), "back": ("", None),
    "b0": ("const uint8_t* b0", '"r"(b0)'), "b1": ("const uint8_t* b1", '"r"(b1)'), "b2": ("const uint8_t* b2", '"r"(b2)'),
    "n": ("const uint8_t* now", '"r"(now)'), "sps": ("int sps", '"r"(sps)'),
}


def changed(k):                                  # an operand that the block steps
    return (IN[k][1] or "").startswith('"+')


def write(job_way):
    """One of the ways to write a block: (packets, lines, schedule, operands of its own), or None without registers for it."""
    (name, makes, _, (sregs, dregs)), way = job_way
    g = makes[way]()
    near = name.startswith("near")               # many registers live for long: a short look ahead packs those best
    try:
        r = hs.best(g, windows=(12, 14, 16, 18, 20, 22, 24, 28, 32, 36) if near else (24, 36, 50, 70, 100, 140), limits=(32, 31, 30, 29, 28, 27, 26),
                    spare=int(len(dregs) > 3), sregs=sregs, dregs=dregs, aparts=(0, 4, 8, 12, 20, 40) if near else (0,))
    except SystemExit:
        return None
    return (*r, getattr(g, "own", {}))


def emit(job, ways):
    name, _, ins, (sregs, dregs) = job
    ways = [w for w in ways if w]
    if not ways:
        raise SystemExit(f"{name}: no schedule could be given registers")
    found = min(ways, key=lambda w: len(w[1]))   # the shortest
    packets, lines, how, own = found
    text = "\n".join(lines)
    amounts = {r: a for a, r in ALIGN.items() if re.search(rf"valign\([^)]*,{r}\)", text)}
    # what the block finds in fixed registers: the modifiers of %[p], the amounts of shifts and alignments
    pre = [[f"{m} = %[{k}]"] for m, k in (("m0", "four"), ("m1", "down")) if f"++{m})" in text]
    if "m0," in text:
        pre.append(["m0 = %[reach]"])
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
    body = [f'"{{ {"; ".join(p)} }}\\n"' for p in pre] + [f'"{x}\\n"' for x in lines]
    n = sum(o.n for p in packets for o in p)
    return name, len(lines), (
        f"// {n} instructions in {len(lines)} packets (schedule {how})\n"
        f"inline void {name}({', '.join(par)}) {{\n  __asm__ __volatile__(\n      " + "\n      ".join(body)
        + "\n      : " + ", ".join(f"[{k}] {IN[k][1]}" for k in used if changed(k))
        + "\n      : " + ", ".join([f"[{k}] {own.get(k) or IN[k][1]}" for k in used if not changed(k)] + (['[R] "r"(R)'] if "%[R]" in all_text else []))
        + "\n      : " + ", ".join(f'"{c}"' for c in clob) + ");\n}\n")


CONV = ["pp", "x", "w", "t", "o", "ps"]
DIFF, WEIGH = ["sp", "f", "fps", "h", "one"], ["h", "w", "t", "o", "ps", "one"]
FEW = ((8, 9, 10, 11, 12, 13), (14, 16, 18))     # single registers, pairs
MORE = ((8, 9, 10, 11), (12, 14, 16, 18, 20, 22))
ONES = ((8, 9, 10, 11, 12, 13, 14), ())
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
    *((f"diffs_{r}", [partial(diffs, r, None, t) for t in (False, True, "cells")], ["q"] + DIFF, ONES) for r in (1, 2)),
    *((f"near_{r}_{dx}{dy}", [partial(diffs, r, (dx, dy), t, v) for t in (False, True, "cells") for v in (False, True)],
       ["p"] + DIFF + ["corner", "four", "down", "pl", "s31", "s30", "s15"], ONES)
      for r in (1, 2) for dy in (0, 1) for dx in (0, 1, 3)),
    ("locate_2", [locate], ["fl", "to", "box", "lane", "own0", "own1", "corner", "left0", "left1", "r64", "low7", "one28", "none", "s31", "s30",
                            "x32", "x16", "x8", "x4"], ((), ())),
    *((f"gathers_{r}", [partial(gathers, r)], ["origin", "set", "sp", "lane", "own", "f", "fps", "mixed", "ps", "reach", "pitch", "three", "less", "ps2",
                                                    "less2", "s31", "s30", "next", "back"], ((8, 9, 10), ())) for r in (1, 2)),
    ("weigh_9_9", [partial(weigh_1, 1, 9)], WEIGH, MORE),                                     # 405
    ("weigh_18_8", [partial(weigh_1, 2, 8)], WEIGH, MORE),                                    # 422
    ("weigh_25_16", [partial(weigh_2, 16)], WEIGH, MORE),                                     # 411
    ("still_427", [still], ["b0", "b1", "b2", "n", "sps", "w", "t", "o", "ps", "one"], FEW),
]


def main():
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
