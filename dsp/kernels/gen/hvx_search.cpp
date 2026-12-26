// SPDX-License-Identifier: GPL-3.0-or-later
// Looks for a short schedule of a straight-line block of HVX code: hvx_search <seconds>, the block on stdin as hvx_sched.problem writes it.
// Prints how the registers are given and each instruction's packet, or fails if no schedule could be given registers.
//
// hvx_sched.best takes the instructions in one fixed order of priority, by how much depends on them. Here every instruction has a priority
// of its own, simulated annealing changes them, and each try is a whole schedule: with a window over the priorities and a limit for the
// registers in use, both changed as well. A few thousand tries a second; in a minute or two the matching's blocks lose 5 to 20 % of their
// packets.
// The packet model is hvx_sched's. Of two schedules as long, the one with fewer packets that use both memory slots is better: such a packet
// costs a cycle more when four threads run (measured on a Snapdragon 8 Gen 2).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>
using std::vector;

struct Op {
  int n, use[7];                                                   // units, multipliers, shifter, permuter, memory slots, loads, stores
  int vldu, apart, newof, tmpof, tmpfor = -1, npred, tag;          // apart: 1 and 2 do not share a packet
  vector<std::pair<int, int>> succ;                                // (instruction, packets in between)
  vector<int> regs, writes;                                        // what gets a register
};
struct Reg { int kind, size; vector<int> ops; };                   // kind: vector, predicate, scalar, scalar pair
struct Way { vector<float> prio; vector<char> fuse; float look; int limit; };   // fuse: the load is taken along (.tmp)
struct Plan { vector<int> at; int len, bad, apart; double cost; };
static int N, K, most_of[4];
static vector<Op> op;
static vector<Reg> reg;

static uint64_t state = 88172645463325252ull;
static uint64_t rnd() { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return state; }
static double unif() { return (double)(rnd() >> 11) * 0x1p-53; }

// One list schedule, packet by packet, always the ready instruction with the smallest priority that fits.
static bool schedule(const Way& w, Plan& p) {
  static vector<int> order, rank, missing, from, left_of;
  static vector<char> live;
  static vector<uint64_t> ready;                                   // by rank
  if (order.empty()) for (int i = 0; i < N; i++) order.push_back(i);
  long moved = 0;                                                  // (it is nearly sorted already)
  for (int i = 1; i < N && moved < 20l * N; i++) {
    const int o = order[i]; int j = i;
    for (; j && w.prio[order[j - 1]] > w.prio[o]; j--) order[j] = order[j - 1];
    order[j] = o; moved += i - j;
  }
  if (moved >= 20l * N) std::sort(order.begin(), order.end(), [&](int a, int b) { return w.prio[a] < w.prio[b]; });
  rank.resize(N); for (int i = 0; i < N; i++) rank[order[i]] = i;
  missing.resize(N); from.assign(N, 0); live.assign(K, 0); left_of.resize(K); ready.assign(N / 64 + 1, 0); p.at.assign(N, -1);
  for (int i = 0; i < N; i++) missing[i] = op[i].npred;
  for (int k = 0; k < K; k++) left_of[k] = (int)reg[k].ops.size();
  auto fused = [&](int o) { return op[o].tmpof >= 0 && w.fuse[o]; };
  auto look_at = [&](int o) {                                      // ready if nothing is missing, or only the load that comes along
    if (op[o].tmpfor >= 0 && w.fuse[op[o].tmpfor]) o = op[o].tmpfor;
    const bool is = fused(o) ? missing[o] == 1 && !missing[op[o].tmpof] && p.at[op[o].tmpof] < 0 : !missing[o];
    if (is) ready[rank[o] >> 6] |= 1ull << (rank[o] & 63);
  };
  for (int i = 0; i < N; i++) if (missing[i] < 2) look_at(i);
  int count[4] = {}, left = N, t = 0, idle = 0, first = 0, both = 0; double sum = 0;
  for (; left; t++) {
    while (p.at[order[first]] >= 0) first++;
    const int oldest = order[first]; const float far = w.prio[oldest] + w.look;
    int use[7] = {}, n = 0, freed[4] = {}, kinds = 0; bool unaligned = false;
    for (int pass = 0, more = 1; pass < 2 && more; pass++) {       // twice: registers may have become free, and stores ready
      bool end = false; more = 0;
      for (size_t word = first >> 6; word < ready.size() && !end; word++) for (uint64_t bits = ready[word]; bits; bits &= bits - 1) {
        const int o = order[word * 64 + __builtin_ctzll(bits)]; const Op& x = op[o];
        if (w.prio[o] > far || n == 4) { end = true; break; }
        const int load = fused(o) ? x.tmpof : -1, along = load >= 0, size = x.n + along;
        const int units = x.use[0] - (x.newof >= 0 && p.at[x.newof] == t);
        if (from[o] > t || (along && from[load] > t) || n + size > ((x.vldu || unaligned) ? 3 : 4)) continue;
        if (use[0] + units > 4 || use[1] + x.use[1] > 2 || use[2] + x.use[2] > 1 || use[3] + x.use[3] > 1) continue;
        if ((kinds | x.apart) == 3 || use[4] + x.use[4] + along > 2 || use[5] + x.use[5] + along > 1 || use[6] + x.use[6] > 1) continue;
        int fresh[4] = {}; bool fits = true;
        for (int k : x.writes) if (!live[k]) fresh[reg[k].kind] += reg[k].size;
        for (int c = 0; c < 4; c++) fits &= !fresh[c] || o == oldest || count[c] + fresh[c] - freed[c] <= (c ? most_of[c] : w.limit);
        if (!fits) continue;
        use[0] += units; for (int i = 1; i < 7; i++) use[i] += x.use[i];
        use[4] += along; use[5] += along; n += size; unaligned |= x.vldu; kinds |= x.apart;
        ready[word] &= ~(bits & -bits);
        auto place = [&](int i) {
          p.at[i] = t; sum += t; left--;
          for (int k : op[i].regs) if (!--left_of[k] && live[k]) { freed[reg[k].kind] += reg[k].size; more = 1; }
        };
        if (along) place(load);
        for (int k : x.writes) if (!live[k]) { live[k] = 1; count[reg[k].kind] += reg[k].size; }
        place(o);
        for (const auto& s : x.succ) {
          from[s.first] = std::max(from[s.first], t + s.second);
          if (--missing[s.first] < 2) { look_at(s.first); more |= !s.second; }
        }
      }
    }
    for (int c = 0; c < 4; c++) count[c] -= freed[c];
    both += use[4] > 1 && !unaligned;
    idle = n ? 0 : idle + 1;
    if (idle > 16 || t > 4 * N) return false;                      // everything waits for a register
  }
  p.len = t; p.cost = t + 0.35 * both + 0.05 * sum / N;            // the last: work done early leaves room later
  return true;
}

// Registers for a schedule, as hvx_sched.allocate gives them. -> how many could not get one
static int allocate(const vector<int>& at, int apart) {
  static vector<int> first, last, writer, order; static vector<char> none;
  first.assign(K, 1 << 30); last.assign(K, 0); writer.resize(K); none.assign(K, 0); order.resize(K);
  for (int o = 0; o < N; o++) {
    if (op[o].tmpof >= 0 && at[op[o].tmpof] == at[o]) none[op[op[o].tmpof].writes[0]] = 1;
    for (int k : op[o].writes) if (at[o] < first[k]) { first[k] = at[o]; writer[k] = o; }
    for (int k : op[o].regs) last[k] = std::max(last[k], at[o]);
  }
  for (int k = 0; k < K; k++) order[k] = k;
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return first[a] != first[b] ? first[a] < first[b] : reg[a].size != reg[b].size ? reg[a].size > reg[b].size : writer[a] < writer[b]; });
  int busy[32], other[4][32], bad = 0;
  std::fill(busy, busy + 32, -1); for (auto& r : other) std::fill(r, r + 32, -1);
  for (int k : order) {
    if (none[k]) continue;
    const int f = first[k], l = std::max(last[k], f + 1), kind = reg[k].kind; int c = -1;
    if (kind) {
      int* const b = other[kind];
      for (int i = 0; i < most_of[kind]; i++) if (b[i] <= f && (c < 0 || b[i] < b[c])) c = i;
      if (c < 0) bad++; else b[c] = l;
    } else if (reg[k].size == 2) {
      auto until = [&](int r) { return std::max(busy[r], busy[r + 1]); };
      for (int r = 0; r < 32; r += 2) if (until(r) <= f && (c < 0 || (!apart && until(r) >= until(c)))) c = r;
      if (c < 0) bad++; else busy[c] = busy[c + 1] = l;
    } else {
      auto better = [&](int r) { const bool a = busy[r ^ 1] > f, b = busy[c ^ 1] > f; return a != b ? a : busy[r] > busy[c]; };
      for (int r = 0; r < 32; r++) if (busy[r] <= f && (c < 0 || (apart && l - f > apart) || better(r))) c = r;
      if (c < 0) bad++; else busy[c] = l;
    }
  }
  return bad;
}
static void registers(Plan& p, int guess) {                        // the way that fails least; a register too many counts 1.5 packets
  p.apart = guess; p.bad = allocate(p.at, guess);
  for (int a : {0, 4, 8, 12, 20, 40}) if (p.bad && a != guess) {
    const int bad = allocate(p.at, a);
    if (bad < p.bad) { p.bad = bad; p.apart = a; }
  }
  p.cost += 1.5 * p.bad;
}

static bool read_block(vector<int>& given) {
  auto get = [] { int x; if (scanf("%d", &x) != 1) exit(2); return x; };
  N = get(); K = get(); most_of[1] = 4; most_of[2] = get(); most_of[3] = get();
  const bool begun = get();
  op.resize(N); reg.resize(K);
  for (Reg& r : reg) { r.kind = get(); r.size = get(); }
  for (int i = 0; i < N; i++) {
    Op& o = op[i];
    o.n = get(); for (int& u : o.use) u = get();
    o.vldu = get(); o.apart = get(); o.tag = get(); o.npred = get();
    for (int k = 0; k < o.npred; k++) { const int p = get(); op[p].succ.push_back({i, get()}); }
    for (int k = get(); k; k--) { const int r = get(); o.regs.push_back(r); reg[r].ops.push_back(i); if (get()) o.writes.push_back(r); }
    o.newof = get(); o.tmpof = get();
    if (o.tmpof >= 0) op[o.tmpof].tmpfor = i;
  }
  if (begun) for (int i = 0; i < N; i++) given.push_back(get());
  return begun;
}

int main(int argc, char** argv) {
  const double seconds = argc > 1 ? atof(argv[1]) : 60;
  vector<int> given;
  const bool begun = read_block(given);
  vector<double> height(N, 0); double top = 0;
  for (int i = N - 1; i >= 0; i--) {
    for (const auto& s : op[i].succ) height[i] = std::max(height[i], height[s.first] + s.second);
    top = std::max(top, height[i]);
  }
  vector<int> loads; vector<vector<int>> alike(N + 1);             // what takes a load along; what is at the same place of each part
  for (int i = 0; i < N; i++) { if (op[i].tmpof >= 0) loads.push_back(i); if (op[i].tag >= 0) alike[op[i].tag].push_back(i); }
  Way way, best_way; Plan plan, best; best.cost = 1e9; best.bad = 1 << 30;
  way.prio.resize(N); way.fuse.assign(N, 1);
  auto keep = [&] {                                                // a schedule with registers for all comes before any without
    if (!plan.bad != !best.bad ? !plan.bad : plan.cost < best.cost) { best = plan; best_way = way; }
  };
  auto begin = [&](double a) {                                     // program order, or the schedule given; a: how much an early need counts
    for (int i = 0; i < N; i++) way.prio[i] = begun ? given[i] : i - a * (height[i] - top * (1 - (double)i / N));
    if (begun) for (int i : loads) way.fuse[i] = given[i] == given[op[i].tmpof];
    for (int limit : {32, 31, 30, 29, 28, 26}) for (int look : {1, 2, 3, 4, 6, 8, 12, 16, 20, 25, 32, 45, 70, 120}) {
      way.limit = limit; way.look = (float)look;
      if (schedule(way, plan)) { registers(plan, 0); keep(); }
    }
  };
  for (double a : {0.0, 0.2, 0.5, 1.0, 2.0}) begin(a);
  const int before = best.len;
  if (best.bad == 1 << 30) { fprintf(stderr, "no schedule\n"); return 1; }
  way = best_way;
  Way next; double cost = best.cost, T = 0; int apart = best.apart; long tries = 0;
  const double hot = begun ? 0.3 : 0.7;
  const auto t0 = std::chrono::steady_clock::now();
  for (;; tries++) {
    if (tries % 64 == 0) {
      const double part = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / seconds;
      if (part >= 1) break;
      T = hot * pow(0.05, part);
    }
    next = way;
    if (rnd() % 16 == 0) next.look *= 0.8 + 0.45 * unif();
    if (rnd() % 32 == 0) next.limit = std::min(32, std::max(24, next.limit + (rnd() & 1 ? 1 : -1)));
    if (!loads.empty() && rnd() % 4 == 0) next.fuse[loads[rnd() % loads.size()]] ^= 1;
    for (int m = 1 + (rnd() % 3 == 0) + (rnd() % 6 == 0); m; m--) {
      const int i = (int)(rnd() % N);
      const double what = unif(), span = unif() < 0.5 ? 6 : unif() < 0.7 ? 20 : 60, by = (unif() * 2 - 1) * span * (begun ? 0.2 : 1);
      if (what < 0.5 && op[i].tag >= 0) for (int j : alike[op[i].tag]) next.prio[j] += by;
      else if (what < 0.8) next.prio[i] += by;
      else if (what < 0.9) { next.prio[i] += by; for (const auto& s : op[i].succ) next.prio[s.first] += by; }
      else std::swap(next.prio[i], next.prio[std::min<int>(N - 1, i + (int)(rnd() % 12))]);
    }
    const double most = cost - T * log(unif() + 1e-300);
    if (!schedule(next, plan) || plan.cost > most) continue;
    registers(plan, apart);
    if (plan.cost > most) continue;
    std::swap(way, next); cost = plan.cost; apart = plan.apart;
    keep();
  }
  fprintf(stderr, "%d packets, at first %d; %ld tries%s", best.len, before, tries, best.bad ? "; without registers for all" : "");
  if (best.bad) return 1;
  printf("%d", best.apart);
  for (int t : best.at) printf(" %d", t);
  printf("\n");
}
