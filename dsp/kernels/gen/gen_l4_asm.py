#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""The inner loops of LSFG 4's kernels (l4_hvx.h) as scheduled HVX code: l4_asm.h. Each block makes 32 pixels of every output.

  python3 dsp/kernels/gen/gen_l4_asm.py > dsp/kernels/l4_asm.h     (--stats: packets only)

Convolutions: 36 taps x 16 outputs take 576 vrmpy, so 288 packets, plus two double multiplies an output for the exact scaling;
the compiler took 730 packets for that, these blocks about 330. With all outputs in one block the 16 sums stay in registers and
each input vector is loaded (and aligned) once. Matching: the gathers of the next 32 pixels are issued between the arithmetic of
these, so that nobody waits for them. The assembler checks every packet, tests/test_l4_kernels.cpp the bytes.
"""
from __future__ import annotations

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


def across_and_down(g, P, plane, wx, wy, use, twice):
    """One plane of one search: every cell's interpolated value, to use(j, i, value). %[q]: the patches, [plane][row][column].
    A cell needs its two pixels in a register pair, so the inner pixels are needed twice: loaded again (cell by cell or two cells
    by two), or copied."""
    N, base = P - 1, {}

    def patch(j, i, d):
        k = (plane * P + j) * P + i
        b = k // 16
        if b not in base:
            base[b] = g.plus("%[q]", f"#{b * 2048 + 1024}")
        return g.at(base[b], k % 16 - 8, d)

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


def with_gathers(g, P, on):
    """The next block's patches; %[b]: where each plane's and row's gathers start; %[sn]: the offsets; %[to]: where they go."""
    if not on:
        return g
    b = LBlock()
    to = Ptr("%[to]")
    off = b.at("%[sn]")
    for k in range(4 * P):
        p = b.memw("%[b]", 4 * k)
        for i in range(P):
            if i:
                b.op("salu", f"{p} = add({p},#4)", [p], [p])
            b.gather_to(p, "m0", off, to)
    return hs.merge(g.ops, b.ops)


def diffs(r, gathers, twice):
    """One search: 32 pixels' differences from %[f] (its planes %[fps] apart). r = 1: to %[h] the nine sums, over all channels.
    r = 2: the 25 sums do not fit the registers, so the differences go there, [row][plane][column], and weigh_2 adds them.
    %[sp]: 128 - u, u, 128 - v, v."""
    N, P = 2 * r + 1, 2 * r + 2
    g = LBlock()
    wx, wy = g.pair(), g.pair()
    for i, d in enumerate((wx.lo, wx.hi, wy.lo, wy.hi)):
        g.at("%[sp]", i - 4, d)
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
        across_and_down(g, P, pl, wx, wy, use, twice)
    return with_gathers(g, P, gathers)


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
    "b": ("const uint32_t* bases", '"r"(bases)'), "sn": ("const void* offsets", '"r"(offsets)'),
    "b0": ("const uint8_t* b0", '"r"(b0)'), "b1": ("const uint8_t* b1", '"r"(b1)'), "b2": ("const uint8_t* b2", '"r"(b2)'),
    "n": ("const uint8_t* now", '"r"(now)'), "sps": ("int sps", '"r"(sps)'),
}


def emit(job):
    name, makes, ins, spread, (sregs, dregs) = job
    found = None
    for make in makes:                           # the shortest of the ways to write it
        g = make()
        try:
            r = hs.best(g, windows=(24, 36, 50, 70, 100, 140), limits=(32, 31, 30, 29, 28, 27, 26), spread=spread, spare=int(len(dregs) > 3), sregs=sregs, dregs=dregs)
        except SystemExit:
            continue
        if found is None or len(r[1]) < len(found[1]):
            found = r
    if found is None:
        raise SystemExit(f"{name}: no schedule could be given registers")
    packets, lines, how = found
    text = "\n".join(lines)
    used = [k for k in ins if f"%[{k}]" in text]
    par = [IN[k][0] for k in ins if IN[k][0]] + (["int R"] if '"r7' in text or "r7)" in text else []) + (["void* to", "int region"] if "%[to]" in text else [])
    pre = (["r7 = %[R]"] if "r7)" in text else []) + (["r5 = #7"] if "r5)" in text else []) + (["r6 = #8"] if "r6)" in text else []) + (["m0 = %[region]"] if "%[to]" in text else [])
    clob = [f"v{i}" for i in range(32)] + [f"r{i}" for i in sorted({5, 6, 7, *sregs, *dregs, *(d + 1 for d in dregs)})] + (["m0"] if "%[to]" in text else []) + ["memory"]
    body = [f'"{{ {"; ".join(pre)} }}\\n"'] + [f'"{x}\\n"' for x in lines]
    n = sum(o.n for p in packets for o in p)
    return name, len(lines), (
        f"// {n} instructions in {len(lines)} packets (schedule {how})\n"
        f"inline void {name}({', '.join(par)}) {{\n  __asm__ __volatile__(\n      " + "\n      ".join(body)
        + "\n      : " + ('[to] "+r"(to)' if "%[to]" in text else "")
        + "\n      : " + ", ".join([f"[{k}] {IN[k][1]}" for k in used] + (['[R] "r"(R)'] if "r7)" in text else []) + (['[region] "r"(region)'] if "%[to]" in text else []))
        + "\n      : " + ", ".join(f'"{c}"' for c in clob) + ");\n}\n")


CONV = ["pp", "x", "w", "t", "o", "ps"]
DIFF, WEIGH = ["q", "sp", "f", "fps", "h", "one"], ["h", "w", "t", "o", "ps", "one"]
FEW = ((8, 9, 10, 11, 12, 13), (14, 16, 18))     # single registers, pairs
MORE = ((8, 9, 10, 11), (12, 14, 16, 18, 20, 22))
ONES = ((8, 9, 10, 11, 12, 13, 14), ())
JOBS = [
    ("conv_1s_8", [partial(conv, 8, 1, s2=True)], CONV, 0, FEW),                                 # 416
    ("conv_2_8", [partial(conv, 8, 2)], CONV, 0, FEW),                                           # 417, 424, 425, 429, 430
    ("conv_2_8_add", [partial(conv, 8, 2, add=True)], CONV + ["a", "aps", "mask"], 0, FEW),      # 418
    ("conv_2s_8", [partial(conv, 8, 2, s2=True)], CONV, 0, FEW),                                 # 423
    ("conv_2s_8_sums", [partial(conv, 8, 2, s2=True, sums=True)], CONV + ["s", "ss"], 0, FEW),   # 428
    ("conv_2s_16", [partial(conv, 16, 2, s2=True)], CONV, 0, FEW),                               # 419
    ("conv_2s1_16", [partial(conv, 16, 2, s2=True, fold=True)], CONV, 0, FEW),                   # 406
    ("conv_4_16", [partial(conv, 16, 4)], CONV, 0, FEW),                                         # 407 - 409, 413, 414, 421
    ("conv_4x_16", [partial(conv, 16, 4, extra=2)], CONV, 0, FEW),                               # 420
    ("conv_4s_16", [partial(conv, 16, 4, s2=True)], CONV, 0, FEW),                               # 412
    ("conv_4_2_add", [partial(conv, 2, 4, add=True)], CONV + ["a"], 0, FEW),                     # 410, 415
    ("conv_2_2_add", [partial(conv, 2, 2, add=True)], CONV + ["a"], 0, FEW),                     # 426
    ("conv_4_2", [partial(conv, 2, 4)], CONV, 0, FEW),                                           # the coarsest level's
    ("conv_2_2", [partial(conv, 2, 2)], CONV, 0, FEW),
    ("conv_2_1", [partial(conv, 1, 2)], CONV, 0, FEW),                                           # 431
    ("diffs_1", [partial(diffs, 1, False, t) for t in (False, True, "cells")], DIFF, 0, ONES),
    ("diffs_2", [partial(diffs, 2, False, t) for t in (False, True, "cells")], DIFF, 0, ONES),
    ("diffs_1_next", [partial(diffs, 1, True, t) for t in (False, True, "cells")], DIFF + ["b", "sn"], 2, ONES),
    ("diffs_2_next", [partial(diffs, 2, True, t) for t in (False, True, "cells")], DIFF + ["b", "sn"], 2, ONES),
    ("weigh_9_9", [partial(weigh_1, 1, 9)], WEIGH, 0, MORE),                                     # 405
    ("weigh_18_8", [partial(weigh_1, 2, 8)], WEIGH, 0, MORE),                                    # 422
    ("weigh_25_16", [partial(weigh_2, 16)], WEIGH, 0, MORE),                                     # 411
    ("still_427", [still], ["b0", "b1", "b2", "n", "sps", "w", "t", "o", "ps", "one"], 0, FEW),
]


def main():
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    jobs = [j for j in JOBS if not only or j[0] in only]
    with ProcessPoolExecutor(12) as pool:
        done = list(pool.map(emit, jobs))
    if "--stats" in sys.argv:
        for name, n, _ in done:
            print(f"  {name:18s} {n:4d} packets")
        return
    print("// SPDX-License-Identifier: GPL-3.0-or-later\n// Generated by kernels/gen/gen_l4_asm.py -- do not edit; regenerate.\n#pragma once\n#include <stdint.h>\n"
          "namespace l4 {\nnamespace block {\n" + "\n".join(t for _, _, t in done) + "}  // namespace block\n}  // namespace l4")


if __name__ == "__main__":
    main()
