// Nonogram solver for make.fun bounty nonogram-solver-01-run-20261202.
//
// Architecture (single file, standard library only):
//   1. Exact line solver — forward/backward DP over block placements gives, for any
//      row or column, every cell forced by all completions consistent with the
//      current partial grid. Run over dirty lines to a fixpoint, this is the
//      propagation engine everything else builds on.
//   2. Probing — tentatively fix an open cell both ways, propagate, and keep any
//      deduction both trials agree on (plus the surviving value when one trial
//      contradicts). Probe deduction counts double as branch scores.
//   3. Belief-propagation decimation — a line-factor BP estimates per-cell
//      marginals; the most confident cells are fixed in small batches, each batch
//      checked by propagation, with batch backtracking and bias repair when an
//      endgame proves the decimation wrong.
//   4. Endgames — probing fixpoint, BP-guided DPLL, then an incremental CDCL SAT
//      solver over a pruned automaton encoding. Cells fixed after encoding enter
//      as assumptions, so learnt clauses survive across endgames and resumes.
//   5. Fallback portfolio — alternating line re-optimisation (local search),
//      WalkSAT-style flips, large-neighbourhood search, and a restart DPLL that
//      branches on whole line patterns of the most constrained line.
//
// Determinism: every budget is a work count (line solves, SAT conflicts, BP
// sweeps), never a clock reading, and every tie breaks by index. The only clock
// use is an optional debug timestamp. Two runs on the same input therefore emit
// byte-identical solutions on any machine speed.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Cell states in the partial grid.
const UNK = 0, FIL = 1, EMP = 2;
// Debug-only epoch for NONO_DEBUG timing prints; search never reads the clock.
const START = Date.now();

// Work accounting. One unit roughly tracks a fixed slice of CPU work so budgets
// stay meaningful across machines: a line DP costs W_LINE, a SAT conflict is
// charged W_SAT_CONFLICT (measured ratio on the build VM), and so on. The batch
// caps at the bottom of the file are calibrated from these rates.
const W_LINE = 30;
const W_PRESS = 200;
const W_REOPT = 100;
const W_SAT_CONFLICT = 300;
const W_LCG_CONFLICT = 60;

// Luby restart sequence 1,1,2,1,1,2,4,... shared by every restarting search.
function lubySeq(i: number): number {
  let idx = i;
  for (;;) {
    let k = 1;
    while ((1 << k) - 1 < idx + 1) k++;
    if (idx + 1 === (1 << k) - 1) return 1 << (k - 1);
    idx = idx - ((1 << (k - 1)) - 1);
  }
}

// ---------- puzzle parsing ----------
interface Puzzle { W: number; H: number; rows: number[][]; cols: number[][] }
function readPuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [W, H] = lines[0]!.trim().split(/\s+/).map(Number) as [number, number];
  const parseClue = (s: string): number[] => {
    const a = s.trim().split(/\s+/).filter(x => x.length > 0).map(Number);
    return a.length === 1 && a[0] === 0 ? [] : a;
  };
  const rows: number[][] = [], cols: number[][] = [];
  for (let y = 0; y < H; y++) rows.push(parseClue(lines[1 + y] ?? '0'));
  for (let x = 0; x < W; x++) cols.push(parseClue(lines[1 + H + x] ?? '0'));
  return { W, H, rows, cols };
}

// ---------- solver ----------
// Line ids: rows 0..H-1, columns H..H+W-1. Cell index i = y*W + x.
class Solver {
  W: number; H: number;
  grid: Int8Array;
  rowClues: Int32Array[]; colClues: Int32Array[];
  rowUnk: Int32Array; colUnk: Int32Array;
  unk: number;
  // trail of assigned cells (undo = truncate), dirty-line queue for propagation
  trail: Int32Array; trailLen = 0;
  queue: Int32Array; qHead = 0; qTail = 0; qCount = 0; inQ: Uint8Array;
  work = 0; budget = Infinity;
  workEnd = Infinity;
  attemptWorkEnd = Infinity;
  conflictLine = -1;
  // line DP scratch (max line 70, max blocks 36)
  line = new Int8Array(72); out = new Int8Array(72);
  emptyPref = new Int32Array(73); fillPref = new Int32Array(73);
  fwdOk = new Uint8Array(37 * 72); bwdOk = new Uint8Array(37 * 73);
  canEmpty = new Uint8Array(72); coverDiff = new Int32Array(73);
  waysFwd = new Float64Array(37 * 72); waysBwd = new Float64Array(37 * 73);
  probeA = new Int32Array(4900); probeB = new Int32Array(4900);
  // probing dependency stamps + branch scores (per search node)
  lineVersion: Int32Array; probeStampRow: Int32Array; probeStampCol: Int32Array;
  probeScoreF: Int32Array; probeScoreE: Int32Array; inTrial = false;
  // stamp-based probe-merge set (avoids a Map allocation per probed cell)
  mergeStamp: Int32Array; mergeVal: Int8Array; mergeGen = 0;
  // exact line-solve memo (per line id): last input line + forced output
  lineCacheIn: Int8Array[] = []; lineCacheOut: Int8Array[] = [];
  lineCacheOk = new Uint8Array(0); lineCacheValid = new Uint8Array(0);
  // local-search state
  lsGrid: Int8Array; colCost: Int32Array; rowCost: Int32Array;
  fromColF: Float64Array; fromColE: Float64Array;   // pressures from columns
  fromRowF: Float64Array; fromRowE: Float64Array;   // pressures from rows
  phase: Int8Array; lsBest: Int8Array; lsBestCost = Infinity;
  rngState = 1;
  dpFwd = new Float64Array(72 * 128); dpBwd = new Float64Array(72 * 128);
  reoptDP = new Float64Array(37 * 72); reoptChoice = new Int16Array(37 * 72);
  fillWeightPref = new Float64Array(73);
  offScratch = new Int32Array(40);
  tabuUntil: Int32Array;
  patBuf = new Int8Array(72);
  // belief-propagation state
  rowMsg: Float64Array; colMsg: Float64Array;
  bpPF = new Float64Array(256);
  bpDamp = 0.5; bpThresh = 4;
  bpNodeCap = 3000;
  bpBatch = 64;
  bpBatchSize = 24;
  bpDirty = false;
  bpIters0 = 30;
  bpItersN = 6;
  bpEndgameUnk = 1600;
  bpProbeEvery = 0;
  bpEndgameNodeCap = 1500;
  bpMaxBacktracks = 24;
  bpSaved: { attempt: number; batchStack: { mark: number; cells: number[] }[]; bias: Float64Array; gamma: number; backtracks: number; stats: any } | null = null;
  rootMark0 = 0;
  bpStats: any = { decRounds: 0, backtracks: 0, endgames: 0, bpSweeps: 0, fixed: 0 };
  bpReinf: Float64Array | null = null;
  bpBelief: Float64Array | null = null;
  lineStateOff: Int32Array[] = [];
  lineStateMin: Int32Array[] = [];
  lineStateMax: Int32Array[] = [];
  linePosStates: Int32Array[][] = [];
  lineStateJ: Int32Array[] = [];
  lineStateR: Int32Array[] = [];
  lineTrOff: Int32Array[] = [];
  lineTrS: Int32Array[] = [];
  lineTrF: Int32Array[] = [];
  lineTrE: Int32Array[] = [];
  // SAT / endgame configuration (tuned defaults; flags kept for experiments)
  satSeqCounter = false;
  satRestartBase = 2000;
  satCellsOnly = false;
  satNoAlo = false;
  satTargetPhases = false;
  satVarDecay = 1.05;
  satPrune = true;
  satPhaseMsg = false;
  satUnsat = false;
  satEndgameCap = 80000;
  satMinLen = 40;
  satReduceAt = 20000;
  probeRoundsMax = 6;
  bpUseLcg = false;
  bpUseEg = false;
  bpUseDfs2 = false;
  satInc: Cdcl | null = null;
  attemptRootGrid: Int8Array | null = null;
  satIncEncodeGrid: Int8Array | null = null;
  satIncEncodeCells: number[] = []; // [idx, val, idx, val, ...] fixed at encode time
  satIncRootEncode = false; // true: encode once from attempt-root grid (valid all attempt, weaker pruning)
  // LCG (CDCL over cells with line-DP reasons) state
  lcgShortReasons = true;
  lcgStats: any = {};
  critFwd = new Uint8Array(73 * 160);
  critBwd = new Uint8Array(73 * 160);
  keepMark = new Uint8Array(72);
  // pattern-branching DPLL state
  waysMemo: Float64Array; waysMemoVer: Int32Array;
  activity: Float64Array; varInc = 1;
  nodes = 0; nodeLimit = Infinity; restartIdx = 0; seed = 1;
  dfs2ProbeK = 48;

  constructor(p: Puzzle) {
    this.W = p.W; this.H = p.H;
    this.grid = new Int8Array(p.W * p.H);
    this.rowClues = p.rows.map(r => Int32Array.from(r));
    this.colClues = p.cols.map(c => Int32Array.from(c));
    this.rowUnk = new Int32Array(p.H).fill(p.W);
    this.colUnk = new Int32Array(p.W).fill(p.H);
    this.unk = p.W * p.H;
    this.trail = new Int32Array(p.W * p.H);
    this.queue = new Int32Array(p.W + p.H);
    this.inQ = new Uint8Array(p.W + p.H);
    this.lineVersion = new Int32Array(p.W + p.H);
    this.probeStampRow = new Int32Array(p.W * p.H).fill(-1);
    this.probeStampCol = new Int32Array(p.W * p.H).fill(-1);
    this.probeScoreF = new Int32Array(p.W * p.H).fill(-1);
    this.probeScoreE = new Int32Array(p.W * p.H).fill(-1);
    this.mergeStamp = new Int32Array(p.W * p.H);
    this.mergeVal = new Int8Array(p.W * p.H);
    this.waysMemo = new Float64Array(p.W + p.H);
    this.waysMemoVer = new Int32Array(p.W + p.H).fill(-1);
    this.activity = new Float64Array(p.W * p.H);
    this.lsGrid = new Int8Array(p.W * p.H);
    this.colCost = new Int32Array(p.W);
    this.rowCost = new Int32Array(p.H);
    this.fromColF = new Float64Array(p.W * p.H);
    this.fromColE = new Float64Array(p.W * p.H);
    this.fromRowF = new Float64Array(p.W * p.H);
    this.fromRowE = new Float64Array(p.W * p.H);
    this.phase = new Int8Array(p.W * p.H);
    this.lsBest = new Int8Array(p.W * p.H);
    this.tabuUntil = new Int32Array(p.W + p.H);
    this.rowMsg = new Float64Array(p.W * p.H);
    this.colMsg = new Float64Array(p.W * p.H);
    for (let id = 0; id < p.W + p.H; id++) {
      this.lineCacheIn.push(new Int8Array(72));
      this.lineCacheOut.push(new Int8Array(72));
    }
    this.lineCacheOk = new Uint8Array(p.W + p.H);
    this.lineCacheValid = new Uint8Array(p.W + p.H);
  }

  clueOf(id: number): Int32Array { return id < this.H ? this.rowClues[id]! : this.colClues[id - this.H]!; }
  lineUnk(id: number): number { return id < this.H ? this.rowUnk[id]! : this.colUnk[id - this.H]!; }

  loadLine(id: number): number {
    const { W, H, grid } = this;
    if (id < H) { for (let x = 0; x < W; x++) this.line[x] = grid[id * W + x]!; return W; }
    const x = id - H;
    for (let y = 0; y < H; y++) this.line[y] = grid[y * W + x]!;
    return H;
  }

  // Prefix counts of EMP / FIL cells in this.line[0..L); shared by both line DPs.
  buildPrefixes(L: number) {
    const line = this.line, emptyPref = this.emptyPref, fillPref = this.fillPref;
    emptyPref[0] = 0; fillPref[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i]! + (line[i] === EMP ? 1 : 0);
      fillPref[i + 1] = fillPref[i]! + (line[i] === FIL ? 1 : 0);
    }
  }

  // Memoised exact line solve for line id; this.line[0..L) must be loaded. Fills this.out.
  solveLineMemo(id: number, L: number, clue: Int32Array): boolean {
    const cachedIn = this.lineCacheIn[id]!;
    if (this.lineCacheValid[id] === 1) {
      let same = true;
      for (let i = 0; i < L; i++) if (cachedIn[i] !== this.line[i]) { same = false; break; }
      if (same) {
        const cachedOut = this.lineCacheOut[id]!;
        for (let i = 0; i < L; i++) this.out[i] = cachedOut[i]!;
        return this.lineCacheOk[id] === 1;
      }
    }
    const ok = this.solveLine(L, clue);
    for (let i = 0; i < L; i++) { cachedIn[i] = this.line[i]!; this.lineCacheOut[id]![i] = this.out[i]!; }
    this.lineCacheOk[id] = ok ? 1 : 0;
    this.lineCacheValid[id] = 1;
    return ok;
  }

  // Exact line solve: fills this.out[0..L) with forced values (UNK if free).
  // False = no placement of the clue blocks is consistent with this.line.
  // Forward DP fwdOk[j][i]: first j blocks fit in line[0..i). Backward DP
  // bwdOk[j][i]: blocks j.. fit in line[i..L). A cell can be empty iff some
  // split point joins a forward and a backward state around it; it can be
  // filled iff some feasible block placement covers it (difference array).
  solveLine(L: number, clue: Int32Array): boolean {
    const line = this.line, out = this.out, emptyPref = this.emptyPref, fillPref = this.fillPref;
    const fwdOk = this.fwdOk, bwdOk = this.bwdOk, canEmpty = this.canEmpty, coverDiff = this.coverDiff;
    const k = clue.length, W1 = L + 1, W2 = L + 2;
    this.buildPrefixes(L);
    for (let i = 0; i <= L; i++) fwdOk[i] = fillPref[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) fwdOk[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!, base = j * W1, prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwdOk[base + i - 1] === 1 && line[i - 1] !== FIL;
        const s = i - len;
        if (!ok && s >= 0 && emptyPref[i]! - emptyPref[s]! === 0) {
          ok = j === 1 ? fwdOk[s] === 1 : s >= 1 && line[s - 1] !== FIL && fwdOk[prev + s - 1] === 1;
        }
        fwdOk[base + i] = ok ? 1 : 0;
      }
    }
    if (fwdOk[k * W1 + L] !== 1) return false;
    const kb = k * W2;
    const fillTotal = fillPref[L]!;
    for (let i = 0; i <= L; i++) bwdOk[kb + i] = fillTotal - fillPref[i]! === 0 ? 1 : 0;
    for (let j = 0; j < k; j++) bwdOk[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!, base = j * W2, next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FIL && bwdOk[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && emptyPref[e]! - emptyPref[i]! === 0) {
          ok = j === k - 1 ? bwdOk[kb + e] === 1 : e < L && line[e] !== FIL && bwdOk[next + e + 1] === 1;
        }
        bwdOk[base + i] = ok ? 1 : 0;
      }
    }
    for (let c = 0; c < L; c++) {
      if (line[c] === FIL) { canEmpty[c] = 0; continue; }
      let ce = 0;
      for (let j = 0; j <= k; j++) if (fwdOk[j * W1 + c] === 1 && bwdOk[j * W2 + c + 1] === 1) { ce = 1; break; }
      canEmpty[c] = ce;
    }
    coverDiff.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (emptyPref[s + len]! - emptyPref[s]! !== 0) continue;
        const left = j === 0 ? fwdOk[s] === 1 : s >= 1 && line[s - 1] !== FIL && fwdOk[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwdOk[kb + e] === 1 : e < L && line[e] !== FIL && bwdOk[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        coverDiff[s]++; coverDiff[e]--;
      }
    }
    let cover = 0;
    for (let c = 0; c < L; c++) {
      cover += coverDiff[c]!;
      const canFill = cover > 0, canVoid = canEmpty[c] === 1;
      if (!canFill && !canVoid) return false;
      out[c] = canFill && canVoid ? UNK : canFill ? FIL : EMP;
    }
    return true;
  }

  // Counting DP on current this.line: fills waysFwd/waysBwd (saturated counts of
  // placements) and returns the total number of completions. cellWays() below
  // reads these tables, so call countDP first for the same line.
  countDP(L: number, clue: Int32Array): number {
    const line = this.line, emptyPref = this.emptyPref, fillPref = this.fillPref, waysFwd = this.waysFwd, waysBwd = this.waysBwd;
    const k = clue.length, W1 = L + 1, W2 = L + 2, CAP = 1e15;
    this.buildPrefixes(L);
    const noE = (a: number, b: number) => emptyPref[b]! - emptyPref[a]! === 0;
    const noF = (a: number, b: number) => fillPref[b]! - fillPref[a]! === 0;
    for (let i = 0; i <= L; i++) waysFwd[i] = noF(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) waysFwd[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!, base = j * W1, prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FIL ? waysFwd[base + i - 1]! : 0;
        const s = i - len;
        if (s >= 0 && noE(s, i)) v += j === 1 ? waysFwd[s]! : s >= 1 && line[s - 1] !== FIL ? waysFwd[prev + s - 1]! : 0;
        waysFwd[base + i] = v > CAP ? CAP : v;
      }
    }
    const kb = k * W2;
    for (let i = 0; i <= L; i++) waysBwd[kb + i] = noF(i, L) ? 1 : 0;
    for (let j = 0; j < k; j++) waysBwd[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!, base = j * W2, next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let v = line[i] !== FIL ? waysBwd[base + i + 1]! : 0;
        const e = i + len;
        if (e <= L && noE(i, e)) v += j === k - 1 ? waysBwd[kb + e]! : e < L && line[e] !== FIL ? waysBwd[next + e + 1]! : 0;
        waysBwd[base + i] = v > CAP ? CAP : v;
      }
    }
    return waysFwd[k * W1 + L]!;
  }

  // [fillWays, emptyWays] for cell c of the line last counted by countDP.
  cellWays(L: number, clue: Int32Array, c: number): [number, number] {
    const line = this.line, emptyPref = this.emptyPref, waysFwd = this.waysFwd, waysBwd = this.waysBwd;
    const k = clue.length, W1 = L + 1, W2 = L + 2, kb = k * W2;
    const noE = (a: number, b: number) => emptyPref[b]! - emptyPref[a]! === 0;
    let emptyWays = 0, fillWays = 0;
    if (line[c] !== FIL) for (let j = 0; j <= k; j++) emptyWays += waysFwd[j * W1 + c]! * waysBwd[j * W2 + c + 1]!;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = Math.max(0, c - len + 1); s <= c && s + len <= L; s++) {
        if (!noE(s, s + len)) continue;
        const left = j === 0 ? waysFwd[s]! : s >= 1 && line[s - 1] !== FIL ? waysFwd[j * W1 + s - 1]! : 0;
        if (left === 0) continue;
        const e = s + len;
        const right = j === k - 1 ? waysBwd[kb + e]! : e < L && line[e] !== FIL ? waysBwd[(j + 1) * W2 + e + 1]! : 0;
        fillWays += left * right;
      }
    }
    return [fillWays, emptyWays];
  }

  // Memoised completion count for a line (invalidated by lineVersion bumps).
  lineWays(id: number): number {
    if (this.waysMemoVer[id] === this.lineVersion[id]) return this.waysMemo[id]!;
    const L = this.loadLine(id);
    const w = this.countDP(L, this.clueOf(id));
    this.waysMemo[id] = w; this.waysMemoVer[id] = this.lineVersion[id]!;
    return w;
  }

  // ---- propagation over dirty lines ----
  enqueue(id: number) {
    if (!this.inQ[id]) { this.inQ[id] = 1; this.queue[this.qTail] = id; this.qTail = (this.qTail + 1) % this.queue.length; this.qCount++; }
  }
  setCell(i: number, v: number) {
    this.grid[i] = v; this.trail[this.trailLen++] = i; this.unk--;
    const y = (i / this.W) | 0, x = i % this.W;
    this.rowUnk[y]--; this.colUnk[x]--;
    if (!this.inTrial) { this.lineVersion[y]++; this.lineVersion[this.H + x]++; }
    this.enqueue(y); this.enqueue(this.H + x);
  }
  undo(to: number) {
    while (this.trailLen > to) {
      const i = this.trail[--this.trailLen]!;
      this.grid[i] = UNK; this.unk++;
      const y = (i / this.W) | 0, x = i % this.W;
      this.rowUnk[y]++; this.colUnk[x]++;
      this.lineVersion[y]++; this.lineVersion[this.H + x]++;
    }
    this.qHead = 0; this.qTail = 0; this.qCount = 0; this.inQ.fill(0);
  }

  // Propagate queued lines. Returns 1 ok, 0 contradiction, -1 budget exhausted,
  // 2 inconclusive (solve limit hit; trial use only, queue cleared by undo).
  propagate(limit = Infinity): number {
    const { W, H, grid } = this;
    let solves = 0;
    while (this.qCount > 0) {
      const id = this.queue[this.qHead]!;
      this.qHead = (this.qHead + 1) % this.queue.length;
      this.qCount--;
      this.inQ[id] = 0;
      this.work += W_LINE;
      if (this.work > this.budget) return -1;
      if (++solves > limit) return 2;
      if (id < H) {
        const y = id;
        if (this.rowUnk[y] === 0) continue;
        for (let x = 0; x < W; x++) this.line[x] = grid[y * W + x]!;
        if (!this.solveLineMemo(id, W, this.rowClues[y]!)) { this.conflictLine = id; return 0; }
        for (let x = 0; x < W; x++) {
          const v = this.out[x]!;
          if (v !== UNK && grid[y * W + x] === UNK) this.setCell(y * W + x, v);
        }
      } else {
        const x = id - H;
        if (this.colUnk[x] === 0) continue;
        for (let y = 0; y < H; y++) this.line[y] = grid[y * W + x]!;
        if (!this.solveLineMemo(id, H, this.colClues[x]!)) { this.conflictLine = id; return 0; }
        for (let y = 0; y < H; y++) {
          const v = this.out[y]!;
          if (v !== UNK && grid[y * W + x] === UNK) this.setCell(y * W + x, v);
        }
      }
    }
    return 1;
  }

  // One probing round over open cells whose lines changed since their last
  // probe (dependency stamps make re-probing unchanged cells unnecessary).
  // Records per-cell trial deduction counts for branch scoring.
  // Returns 1 ok/no progress, 2 progress, 0 contradiction, -1 budget.
  probeRound(maxCells: number): number {
    const { W, H, grid } = this;
    const cand: number[] = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNK) continue;
      const y = (i / W) | 0, x = i % W;
      if (this.probeStampRow[i] === this.lineVersion[y] && this.probeStampCol[i] === this.lineVersion[H + x]) continue;
      cand.push(i);
    }
    cand.sort((a, b) => {
      const ka = Math.min(this.rowUnk[(a / W) | 0]!, this.colUnk[a % W]!);
      const kb = Math.min(this.rowUnk[(b / W) | 0]!, this.colUnk[b % W]!);
      return ka - kb || a - b;
    });
    let progressed = false;
    let tried = 0;
    for (const cell of cand) {
      if (grid[cell] !== UNK) continue;
      if (tried >= maxCells) break;
      if ((tried & 63) === 0 && this.work > this.workEnd) return -1;
      tried++;
      const cy = (cell / W) | 0, cx = cell % W;
      this.probeStampRow[cell] = this.lineVersion[cy]!; this.probeStampCol[cell] = this.lineVersion[H + cx]!;
      const base = this.trailLen;
      // trial FIL (depth-limited: contradictions surface within a few line solves;
      // an inconclusive trial (r===2) only forfeits the merge step, never soundness)
      this.inTrial = true;
      this.setCell(cell, FIL);
      let r = this.propagate(100000);
      if (r === -1) { this.inTrial = false; this.undo(base); return -1; }
      if (r === 1 && this.unk === 0) { this.inTrial = false; return 1; }
      const aOk = r !== 0;
      const aExact = r === 1;
      const aLen = this.trailLen - base;
      for (let t = 0; t < aLen; t++) { const i = this.trail[base + t]!; this.probeA[t] = i * 4 + grid[i]!; }
      this.undo(base);
      // trial EMP
      this.setCell(cell, EMP);
      r = this.propagate(100000);
      if (r === -1) { this.inTrial = false; this.undo(base); return -1; }
      if (r === 1 && this.unk === 0) { this.inTrial = false; return 1; }
      const bOk = r !== 0;
      const bExact = r === 1;
      const bLen = this.trailLen - base;
      for (let t = 0; t < bLen; t++) { const i = this.trail[base + t]!; this.probeB[t] = i * 4 + grid[i]!; }
      this.undo(base);
      this.inTrial = false;
      this.probeScoreF[cell] = aOk ? aLen : -2;
      this.probeScoreE[cell] = bOk ? bLen : -2;
      if (!aOk && !bOk) return 0;
      if (!aOk || !bOk) {
        this.setCell(cell, aOk ? FIL : EMP);
        r = this.propagate();
        if (r !== 1) return r === 0 ? 0 : -1;
        progressed = true;
        if (this.unk === 0) return 1;
        continue;
      }
      if (!aExact || !bExact) continue; // merge needs exact deduction sets from both sides
      // merge common deductions via the stamp set (no per-cell allocation)
      const gen = ++this.mergeGen;
      for (let t = 0; t < bLen; t++) {
        const i = (this.probeB[t]! / 4) | 0;
        this.mergeStamp[i] = gen;
        this.mergeVal[i] = this.probeB[t]! % 4;
      }
      let merged = false;
      for (let t = 0; t < aLen; t++) {
        const i = (this.probeA[t]! / 4) | 0, v = this.probeA[t]! % 4;
        if (this.mergeStamp[i] === gen && this.mergeVal[i] === v && grid[i] === UNK) { this.setCell(i, v); merged = true; }
      }
      if (merged) {
        r = this.propagate();
        if (r !== 1) return r === 0 ? 0 : -1;
        progressed = true;
        if (this.unk === 0) return 1;
      }
    }
    return progressed ? 2 : 1;
  }

  // Branch cell: highest probe score S = min(nF,nE) + 1.85*ln(1+|nF-nE|);
  // fallback: open cell minimising (min(rowUnk,colUnk), rowUnk+colUnk, index).
  branchCell(): number {
    const { W, grid } = this;
    let best = -1, bestS = -1;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNK) continue;
      const nf = this.probeScoreF[i]!, ne = this.probeScoreE[i]!;
      if (nf < 0 || ne < 0) continue;
      const s = Math.min(nf, ne) + 1.85 * Math.log(1 + Math.abs(nf - ne));
      if (s > bestS) { bestS = s; best = i; }
    }
    if (best >= 0) return best;
    let bestKey = Infinity;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNK) continue;
      const ru = this.rowUnk[(i / W) | 0]!, cu = this.colUnk[i % W]!;
      const key = Math.min(ru, cu) * 1000 + ru + cu;
      if (key < bestKey) { bestKey = key; best = i; }
    }
    return best;
  }

  // ---- local search: alternating row/column re-optimisation against exact line pressures ----
  rand(): number {
    let s = this.rngState;
    s ^= s << 13; s ^= s >>> 17; s ^= s << 5; s >>>= 0;
    this.rngState = s;
    return s / 4294967296;
  }

  // Line min-flip DP for line id over the automaton states (block j, run r):
  // fills pressures (fromRow* for rows, fromCol* for columns) giving, per cell,
  // the cheapest line completion cost with that cell filled / empty, and returns
  // the line cost (min flips to satisfy the clue given current lsGrid cells).
  linePress(id: number): number {
    const { W, H } = this;
    const isRow = id < H;
    const L = isRow ? W : H;
    const clue = isRow ? this.rowClues[id]! : this.colClues[id - H]!;
    const k = clue.length;
    const F = this.dpFwd, B = this.dpBwd, S = 128;
    const off = this.offScratch;
    off[0] = 0;
    for (let j = 0; j < k; j++) off[j + 1] = off[j]! + clue[j]! + 1;
    const nStates = off[k]! + 1;
    const INF = 1e9;
    const cellAt = (i: number) => isRow ? this.lsGrid[id * W + i]! : this.lsGrid[i * W + (id - H)]!;
    for (let i = 0; i <= L; i++) for (let s = 0; s < nStates; s++) { F[i * S + s] = INF; B[i * S + s] = INF; }
    F[off[0]!] = 0;
    for (let i = 0; i < L; i++) {
      const cell = cellAt(i);
      const cF = cell === FIL ? 0 : 1, cE = cell === EMP ? 0 : 1;
      for (let j = 0; j <= k; j++) {
        const len = j < k ? clue[j]! : 0;
        for (let r = 0; r <= len; r++) {
          const cur = F[i * S + off[j]! + r]!;
          if (cur >= INF) continue;
          if (r === 0) {
            const v = cur + cE;
            if (v < F[(i + 1) * S + off[j]!]) F[(i + 1) * S + off[j]!] = v;
            if (j < k) { const v2 = cur + cF; if (v2 < F[(i + 1) * S + off[j]! + 1]) F[(i + 1) * S + off[j]! + 1] = v2; }
          } else if (r < len) {
            const v = cur + cF;
            if (v < F[(i + 1) * S + off[j]! + r + 1]) F[(i + 1) * S + off[j]! + r + 1] = v;
          } else {
            const v = cur + cE;
            if (v < F[(i + 1) * S + off[j + 1]!]) F[(i + 1) * S + off[j + 1]!] = v;
          }
        }
      }
    }
    const acc = (s: number) => s === off[k]! || (k > 0 && s === off[k - 1]! + clue[k - 1]!);
    let cost = INF;
    for (let s = 0; s < nStates; s++) if (acc(s)) cost = Math.min(cost, F[L * S + s]!);
    for (let s = 0; s < nStates; s++) B[L * S + s] = acc(s) ? 0 : INF;
    for (let i = L - 1; i >= 0; i--) {
      const cell = cellAt(i);
      const cF = cell === FIL ? 0 : 1, cE = cell === EMP ? 0 : 1;
      for (let j = 0; j <= k; j++) {
        const len = j < k ? clue[j]! : 0;
        for (let r = 0; r <= len; r++) {
          let best = INF;
          if (r === 0) {
            best = Math.min(best, cE + B[(i + 1) * S + off[j]!]!);
            if (j < k) best = Math.min(best, cF + B[(i + 1) * S + off[j]! + 1]!);
          } else if (r < len) {
            best = Math.min(best, cF + B[(i + 1) * S + off[j]! + r + 1]!);
          } else {
            best = Math.min(best, cE + B[(i + 1) * S + off[j + 1]!]!);
          }
          B[i * S + off[j]! + r] = best;
        }
      }
    }
    const pF = isRow ? this.fromRowF : this.fromColF;
    const pE = isRow ? this.fromRowE : this.fromColE;
    for (let i = 0; i < L; i++) {
      const cell = cellAt(i);
      const cF = cell === FIL ? 0 : 1, cE = cell === EMP ? 0 : 1;
      let bestF = INF, bestE = INF;
      for (let j = 0; j <= k; j++) {
        const len = j < k ? clue[j]! : 0;
        for (let r = 0; r <= len; r++) {
          const f = F[i * S + off[j]! + r]!;
          if (f >= INF) continue;
          if (r === 0) {
            bestE = Math.min(bestE, f + cE + B[(i + 1) * S + off[j]!]!);
            if (j < k) bestF = Math.min(bestF, f + cF + B[(i + 1) * S + off[j]! + 1]!);
          } else if (r < len) {
            bestF = Math.min(bestF, f + cF + B[(i + 1) * S + off[j]! + r + 1]!);
          } else {
            bestE = Math.min(bestE, f + cE + B[(i + 1) * S + off[j + 1]!]!);
          }
        }
      }
      const idx = isRow ? id * W + i : i * W + (id - H);
      pF[idx] = bestF; pE[idx] = bestE;
    }
    this.work += W_PRESS;
    return cost >= INF ? 9999 : cost;
  }

  // Re-optimise line id: pattern minimising the sum of crossing pressures.
  // Rows read column pressures, columns read row pressures. An optional flip
  // bonus forces the pattern to flip flipCell. Writes patBuf.
  lineReopt(id: number, flipCell: number, noise: number): void {
    const { W, H } = this;
    const isRow = id < H;
    const L = isRow ? W : H;
    const clue = isRow ? this.rowClues[id]! : this.colClues[id - H]!;
    const k = clue.length, W1 = L + 1;
    const dp = this.reoptDP, ch = this.reoptChoice, wPre = this.fillWeightPref;
    const pF = isRow ? this.fromColF : this.fromRowF;
    const pE = isRow ? this.fromColE : this.fromRowE;
    // flip bonus applies to the value opposite the current cell
    const flipIsFil = flipCell >= 0 && this.lsGrid[flipCell] === EMP;
    const WF = (c: number) => { const idx = isRow ? id * W + c : c * W + (id - H); return pF[idx]! - (idx === flipCell && flipIsFil ? 1000 : 0); };
    const WE = (c: number) => { const idx = isRow ? id * W + c : c * W + (id - H); return pE[idx]! - (idx === flipCell && !flipIsFil ? 1000 : 0); };
    wPre[0] = 0;
    for (let c = 0; c < L; c++) wPre[c + 1] = wPre[c]! + WF(c);
    const INF = 1e18;
    dp[0] = 0;
    for (let i = 1; i <= L; i++) dp[i] = dp[i - 1]! + WE(i - 1);
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!, base = j * W1, prev = (j - 1) * W1;
      dp[base] = INF;
      for (let i = 1; i <= L; i++) {
        let best = dp[base + i - 1]! + WE(i - 1);
        let choice = -1;
        const s = i - len;
        if (s >= 0) {
          const blockCost = wPre[i]! - wPre[s]!;
          const before = j === 1 ? dp[s]! : s >= 1 ? dp[prev + s - 1]! + WE(s - 1) : INF;
          const v = before + blockCost + (noise > 0 ? noise * this.rand() : 0);
          if (v < best) { best = v; choice = s; }
        }
        dp[base + i] = best; ch[base + i] = choice;
      }
    }
    for (let c = 0; c < L; c++) this.patBuf[c] = EMP;
    let i = L;
    for (let j = k; j >= 1; j--) {
      const base = j * W1;
      while (i > 0 && ch[base + i] === -1) i--;
      const s = ch[base + i]!;
      const len = clue[j - 1]!;
      for (let c = s; c < s + len; c++) this.patBuf[c] = FIL;
      i = j === 1 ? s : s - 1;
    }
    this.work += W_REOPT;
  }

  // Exact delta of applying patBuf to line id (pressures current). Also returns
  // changed crossing line ids via out array.
  evalDelta(id: number, changedOut: number[]): number {
    const { W, H } = this;
    const isRow = id < H;
    const L = isRow ? W : H;
    let delta = -(isRow ? this.rowCost[id]! : this.colCost[id - H]!); // line becomes valid
    changedOut.length = 0;
    for (let c = 0; c < L; c++) {
      const idx = isRow ? id * W + c : c * W + (id - H);
      if (this.lsGrid[idx] === this.patBuf[c]) continue;
      const crossId = isRow ? H + c : c;
      const pF = isRow ? this.fromColF : this.fromRowF;
      const pE = isRow ? this.fromColE : this.fromRowE;
      const newCost = this.patBuf[c] === FIL ? pF[idx]! : pE[idx]!;
      delta += newCost - (isRow ? this.colCost[c]! : this.rowCost[c]!);
      changedOut.push(crossId);
    }
    return delta;
  }

  applyLine(id: number, changed: number[]): void {
    const { W, H } = this;
    const isRow = id < H;
    const L = isRow ? W : H;
    for (let c = 0; c < L; c++) {
      const idx = isRow ? id * W + c : c * W + (id - H);
      this.lsGrid[idx] = this.patBuf[c]!;
    }
    if (isRow) this.rowCost[id] = 0; else this.colCost[id - H] = 0;
    this.linePress(id); // refresh own pressures
    for (const crossId of changed) {
      const c = this.linePress(crossId);
      if (crossId < H) this.rowCost[crossId] = c; else this.colCost[crossId - H] = c;
    }
  }

  localSearch(maxWork: number): boolean {
    const { W, H } = this;
    this.rngState = (this.seed ^ 0x85ebca6b) >>> 0;
    this.tabuUntil.fill(0);
    const workStart = this.work;
    const changed: number[] = [];
    let moveNo = 0;
    const initGrid = (noise: number) => {
      this.lsGrid.fill(EMP);
      for (let id = 0; id < W + H; id++) { const c = this.linePress(id); if (id < H) this.rowCost[id] = c; else this.colCost[id - H] = c; }
      for (let pass = 0; pass < 2; pass++) {
        for (let y = 0; y < H; y++) { this.lineReopt(y, -1, noise); this.evalDelta(y, changed); this.applyLine(y, changed); }
        for (let x = 0; x < W; x++) { this.lineReopt(H + x, -1, noise); this.evalDelta(H + x, changed); this.applyLine(H + x, changed); }
      }
    };
    const totalCost = () => { let t = 0; for (let y = 0; y < H; y++) t += this.rowCost[y]!; for (let x = 0; x < W; x++) t += this.colCost[x]!; return t; };
    initGrid(0);
    let total = totalCost();
    this.lsBest.set(this.lsGrid); this.lsBestCost = total;
    if (total === 0) return this.lsVerify();
    let sinceImprove = 0;
    while (this.work - workStart < maxWork) {
      if ((moveNo & 255) === 0 && this.work > this.workEnd) break;
      moveNo++;
      // pick a violated line (row or column), biased to higher cost
      let vid = -1;
      for (let t = 0; t < 12; t++) {
        const id = (this.rand() * (W + H)) | 0;
        const c = id < H ? this.rowCost[id]! : this.colCost[id - H]!;
        if (c > 0) { vid = id; break; }
      }
      if (vid < 0) { for (let id = 0; id < W + H; id++) { const c = id < H ? this.rowCost[id]! : this.colCost[id - H]!; if (c > 0) { vid = id; break; } } }
      if (vid < 0) return this.lsVerify();
      const vIsRow = vid < H;
      const vL = vIsRow ? W : H;
      // candidate crossing lines: those where flipping the shared cell is pressure-preferred
      let bestId = -1, bestDelta = Infinity, bestPat: Int8Array | null = null;
      const candIds: number[] = [];
      for (let c = 0; c < vL; c++) {
        const idx = vIsRow ? vid * W + c : c * W + (vid - H);
        const cell = this.lsGrid[idx]!;
        const pF = vIsRow ? this.fromRowF : this.fromColF;
        const pE = vIsRow ? this.fromRowE : this.fromColE;
        const prefOther = cell === FIL ? pE[idx]! < pF[idx]! : pF[idx]! < pE[idx]!;
        if (prefOther) candIds.push(vIsRow ? H + c : c);
      }
      if (candIds.length === 0) { sinceImprove++; continue; }
      // evaluate up to 10 candidates (PRNG order)
      for (let t = 0; t < Math.min(10, candIds.length); t++) {
        const ci = (this.rand() * candIds.length) | 0;
        const crossId = candIds[ci]!;
        const flipCell = vIsRow ? vid * W + (crossId - H) : crossId * W + (vid - H);
        this.lineReopt(crossId, flipCell, 0);
        const delta = this.evalDelta(crossId, changed);
        const tabu = this.tabuUntil[crossId]! > moveNo && total + delta >= this.lsBestCost;
        if (!tabu && delta < bestDelta) { bestDelta = delta; bestId = crossId; bestPat = this.patBuf.slice(0, crossId < H ? W : H); }
      }
      if (bestId < 0) { sinceImprove++; continue; }
      const walk = this.rand() < 0.12;
      if (bestDelta <= 0 || walk) {
        this.patBuf.set(bestPat!);
        this.evalDelta(bestId, changed);
        this.applyLine(bestId, changed);
        total += bestDelta;
        this.tabuUntil[bestId] = moveNo + 8 + ((this.rand() * 8) | 0);
        if (total < this.lsBestCost) { this.lsBestCost = total; this.lsBest.set(this.lsGrid); sinceImprove = 0; }
        else sinceImprove++;
        if (total === 0) return this.lsVerify();
      } else sinceImprove++;
      if (sinceImprove > 4000) {
        // restart: fresh noisy init, keep global best
        initGrid(1.5);
        total = totalCost();
        if (total < this.lsBestCost) { this.lsBestCost = total; this.lsBest.set(this.lsGrid); }
        sinceImprove = 0;
      }
    }
    return false;
  }

  lsVerify(): boolean {
    const save = this.grid.slice();
    this.grid.set(this.lsGrid);
    const ok = this.verify();
    if (!ok) this.grid.set(save);
    return ok;
  }

  // WalkSAT/min-conflicts on cells: flip delta is exact via line pressures
  // (O(1) eval, two linePress recomputes per flip). Starts from lsBest.
  walksat(maxWork: number): boolean {
    const { W, H } = this;
    const workStart = this.work;
    this.lsGrid.set(this.lsBest);
    let total = 0;
    for (let id = 0; id < W + H; id++) { const c = this.linePress(id); if (id < H) this.rowCost[id] = c; else this.colCost[id - H] = c; total += c; }
    if (total === 0) return this.lsVerify();
    let sinceImprove = 0, kicks = 0;
    const viol: number[] = [];
    const rebuildViol = () => {
      viol.length = 0;
      for (let id = 0; id < W + H; id++) { const c = id < H ? this.rowCost[id]! : this.colCost[id - H]!; if (c > 0) viol.push(id); }
    };
    rebuildViol();
    while (this.work - workStart < maxWork) {
      if ((sinceImprove & 511) === 0 && this.work > this.workEnd) break;
      if (viol.length === 0) return this.lsVerify();
      const vid = viol[(this.rand() * viol.length) | 0]!;
      const vIsRow = vid < H;
      const vL = vIsRow ? W : H;
      // choose cell: min flip delta (exact via pressures), random with prob 0.25
      let bestCell = -1, bestDelta = Infinity;
      const randomPick = this.rand() < 0.25;
      const startC = (this.rand() * vL) | 0;
      for (let t = 0; t < vL; t++) {
        const c = (startC + t) % vL;
        const idx = vIsRow ? vid * W + c : c * W + (vid - H);
        const y = (idx / W) | 0, x = idx % W;
        const cur = this.lsGrid[idx]!;
        const newRow = cur === FIL ? this.fromRowE[idx]! : this.fromRowF[idx]!;
        const newCol = cur === FIL ? this.fromColE[idx]! : this.fromColF[idx]!;
        const delta = (newRow - this.rowCost[y]!) + (newCol - this.colCost[x]!);
        if (randomPick) { bestCell = idx; break; }
        if (delta < bestDelta) { bestDelta = delta; bestCell = idx; if (delta < -2) break; }
      }
      const idx = bestCell;
      const y = (idx / W) | 0, x = idx % W;
      this.lsGrid[idx] = this.lsGrid[idx] === FIL ? EMP : FIL;
      const oldRow = this.rowCost[y]!, oldCol = this.colCost[x]!;
      this.rowCost[y] = this.linePress(y);
      this.colCost[x] = this.linePress(H + x);
      total += (this.rowCost[y]! - oldRow) + (this.colCost[x]! - oldCol);
      // maintain violated list (rebuild when the two lines' status may have changed)
      rebuildViol();
      if (total < this.lsBestCost) { this.lsBestCost = total; this.lsBest.set(this.lsGrid); sinceImprove = 0; }
      else sinceImprove++;
      if (total === 0) return this.lsVerify();
      if (sinceImprove > 20000) {
        kicks++;
        this.lsGrid.set(this.lsBest);
        total = 0;
        for (let id = 0; id < W + H; id++) { const c = this.linePress(id); if (id < H) this.rowCost[id] = c; else this.colCost[id - H] = c; total += c; }
        // kick: flip random cells in violated lines
        rebuildViol();
        for (let kk = 0; kk < 40 && viol.length > 0; kk++) {
          const lid = viol[(this.rand() * viol.length) | 0]!;
          const c = (this.rand() * (lid < H ? W : H)) | 0;
          const ci = lid < H ? lid * W + c : c * W + (lid - H);
          this.lsGrid[ci] = this.lsGrid[ci] === FIL ? EMP : FIL;
        }
        total = 0;
        for (let id = 0; id < W + H; id++) { const c = this.linePress(id); if (id < H) this.rowCost[id] = c; else this.colCost[id - H] = c; total += c; }
        rebuildViol();
        sinceImprove = 0;
        if (kicks > 40) break;
      }
    }
    return false;
  }

  // ---- belief propagation decimation ----
  // Precompute per-line automaton tables: state (j, r) = j blocks done, current
  // run length r; feasible position window per state; flat transition lists.
  buildLineStates() {
    const { W, H } = this;
    for (let id = 0; id < W + H; id++) {
      const clue = this.clueOf(id);
      const k = clue.length, L = id < H ? W : H;
      const off = new Int32Array(k + 2);
      for (let j = 0; j < k; j++) off[j + 1] = off[j]! + clue[j]! + 1;
      const nStates = off[k]! + 1;
      const mn = new Int32Array(nStates), mx = new Int32Array(nStates);
      for (let j = 0; j <= k; j++) {
        const len = j < k ? clue[j]! : 0;
        for (let r = 0; r <= len; r++) {
          let a = 0;
          for (let t = 0; t < j; t++) a += clue[t]! + 1;
          a += r;
          let need = (j < k && r < len) ? len - r : 0;
          for (let t = j + 1; t < k; t++) need += clue[t]! + 1;
          mn[off[j]! + r] = a;
          mx[off[j]! + r] = L - need;
        }
      }
      this.lineStateOff.push(off);
      this.lineStateMin.push(mn);
      this.lineStateMax.push(mx);
      const posStates: Int32Array[] = [];
      for (let i = 0; i <= L; i++) {
        const list: number[] = [];
        for (let s = 0; s < nStates; s++) if (mn[s]! <= i && i <= mx[s]!) list.push(s);
        posStates.push(Int32Array.from(list));
      }
      this.linePosStates.push(posStates);
      const sJ = new Int32Array(nStates), sR = new Int32Array(nStates);
      for (let j = 0; j <= k; j++) {
        const len = j < k ? clue[j]! : 0;
        for (let r = 0; r <= len; r++) { sJ[off[j]! + r] = j; sR[off[j]! + r] = r; }
      }
      this.lineStateJ.push(sJ);
      this.lineStateR.push(sR);
      // flat transition tables: for position i, entries [trOff[i], trOff[i+1]) give
      // state s, next-state on FIL (trF, -1 = none), next-state on EMP (trE, -1 = none)
      const trOff = new Int32Array(L + 2);
      const trS: number[] = [], trF: number[] = [], trE: number[] = [];
      for (let i = 0; i <= L; i++) {
        trOff[i] = trS.length;
        for (const s of posStates[i]!) {
          const j = sJ[s]!, r = sR[s]!;
          trS.push(s);
          trF.push(j < k && r < clue[j]! ? s + 1 : -1);
          trE.push(r === 0 ? s : r === clue[j]! ? off[j + 1]! : -1);
        }
      }
      trOff[L + 1] = trS.length;
      this.lineTrOff.push(trOff);
      this.lineTrS.push(Int32Array.from(trS));
      this.lineTrF.push(Int32Array.from(trF));
      this.lineTrE.push(Int32Array.from(trE));
    }
  }

  // One BP line update: recompute extrinsic messages from line id to its cells
  // via forward/backward passes over the automaton. Returns max message move,
  // or -1 when the line has zero probability mass (contradiction).
  // If changedOut given, pushes positions whose message moved > 0.01.
  bpLine(id: number, changedOut?: number[]): number {
    const { W, H } = this;
    const isRow = id < H;
    const L = isRow ? W : H;
    const clue = this.clueOf(id);
    const k = clue.length;
    const off = this.lineStateOff[id]!;
    const trOff = this.lineTrOff[id]!, trS = this.lineTrS[id]!, trF = this.lineTrF[id]!, trE = this.lineTrE[id]!;
    const F = this.dpFwd, B = this.dpBwd, S = 128;
    const pFs = this.bpPF;
    for (let i = 0; i < L; i++) {
      const idx = isRow ? id * W + i : i * W + (id - H);
      const g = this.grid[idx]!;
      if (g === FIL) pFs[i] = 1 - 1e-13;
      else if (g === EMP) pFs[i] = 1e-13;
      else {
        const m = (isRow ? this.colMsg[idx]! : this.rowMsg[idx]!) + (this.bpReinf ? this.bpReinf[idx]! : 0);
        pFs[i] = 1 / (1 + Math.exp(-m));
      }
    }
    // Clear only reachable scratch: states listed at each position plus their
    // transition targets at the next position. Every F/B entry read below is
    // one of those, so stale values elsewhere (dpFwd/dpBwd are shared with
    // linePress) can never leak in — but the clearing cost drops from
    // O(L * nStates) to O(reachable states), the common case being far fewer.
    for (let i = 0; i <= L; i++) {
      const e0 = trOff[i]!, e1 = trOff[i + 1]!;
      for (let e = e0; e < e1; e++) { F[i * S + trS[e]!] = 0; B[i * S + trS[e]!] = 0; }
      if (i < L) for (let e = e0; e < e1; e++) {
        const nf = trF[e]!, ne = trE[e]!;
        if (nf >= 0) { F[(i + 1) * S + nf] = 0; B[(i + 1) * S + nf] = 0; }
        if (ne >= 0) { F[(i + 1) * S + ne] = 0; B[(i + 1) * S + ne] = 0; }
      }
    }
    F[off[0]!] = 1;
    for (let i = 0; i < L; i++) {
      const pF = pFs[i]!, pE = 1 - pF;
      const b0 = i * S, b1 = (i + 1) * S;
      const e0 = trOff[i]!, e1 = trOff[i + 1]!;
      for (let e = e0; e < e1; e++) {
        const fv = F[b0 + trS[e]!]!;
        if (fv === 0) continue;
        const nf = trF[e]!, ne = trE[e]!;
        if (nf >= 0) F[b1 + nf] += fv * pF;
        if (ne >= 0) F[b1 + ne] += fv * pE;
      }
      let sum = 0;
      const f0 = trOff[i + 1]!, f1 = trOff[i + 2]!;
      for (let e = f0; e < f1; e++) sum += F[b1 + trS[e]!]!;
      if (sum === 0) return -1;
      const inv = 1 / sum;
      for (let e = f0; e < f1; e++) F[b1 + trS[e]!] *= inv;
    }
    B[L * S + off[k]!] = 1;
    if (k > 0) B[L * S + off[k - 1]! + clue[k - 1]!] = 1;
    for (let i = L - 1; i >= 0; i--) {
      const pF = pFs[i]!, pE = 1 - pF;
      const b0 = i * S, b1 = (i + 1) * S;
      const e0 = trOff[i]!, e1 = trOff[i + 1]!;
      let sum = 0;
      for (let e = e0; e < e1; e++) {
        const nf = trF[e]!, ne = trE[e]!;
        let v = 0;
        if (nf >= 0) v += pF * B[b1 + nf]!;
        if (ne >= 0) v += pE * B[b1 + ne]!;
        B[b0 + trS[e]!] = v;
        sum += v;
      }
      if (sum === 0) return -1;
      const inv = 1 / sum;
      for (let e = e0; e < e1; e++) B[b0 + trS[e]!] *= inv;
    }
    // extrinsic messages
    let maxDelta = 0;
    const outMsg = isRow ? this.rowMsg : this.colMsg;
    for (let i = 0; i < L; i++) {
      const idx = isRow ? id * W + i : i * W + (id - H);
      if (this.grid[idx] !== UNK) continue;
      const pF = pFs[i]!, pE = 1 - pF;
      const b0 = i * S, b1 = (i + 1) * S;
      const e0 = trOff[i]!, e1 = trOff[i + 1]!;
      let numF = 0, numE = 0;
      for (let e = e0; e < e1; e++) {
        const fv = F[b0 + trS[e]!]!;
        if (fv === 0) continue;
        const nf = trF[e]!, ne = trE[e]!;
        if (nf >= 0) numF += fv * pF * B[b1 + nf]!;
        if (ne >= 0) numE += fv * pE * B[b1 + ne]!;
      }
      let ext: number;
      if (numF <= 0) ext = -20;
      else if (numE <= 0) ext = 20;
      else ext = Math.log(numF / numE) - Math.log(pF / pE);
      if (ext > 20) ext = 20; else if (ext < -20) ext = -20;
      const old = outMsg[idx]!;
      const nv = old * (1 - this.bpDamp) + ext * this.bpDamp;
      outMsg[idx] = nv;
      const d = Math.abs(nv - old);
      if (d > maxDelta) maxDelta = d;
      if (changedOut && d > 0.01) changedOut.push(i);
    }
    this.work += L;
    return maxDelta;
  }

  // Run BP iterations only (no decimation), store beliefs for CDCL guidance.
  bpBeliefs(): boolean {
    const { W, H } = this;
    if (this.lineStateOff.length === 0) this.buildLineStates();
    this.rowMsg.fill(0); this.colMsg.fill(0);
    this.bpDamp = 0.5;
    for (let it = 0; it < 120; it++) {
      let maxD = 0;
      for (let id = 0; id < W + H; id++) {
        const d = this.bpLine(id);
        if (d < 0) return false;
        if (d > maxD) maxD = d;
      }
      if (maxD < 0.003) break;
      if (this.work > this.workEnd - 2000) break;
    }
    this.bpBelief = new Float64Array(W * H);
    for (let i = 0; i < W * H; i++) {
      const g = this.grid[i]!;
      this.bpBelief[i] = g === FIL ? 30 : g === EMP ? -30 : this.rowMsg[i]! + this.colMsg[i]!;
    }
    return true;
  }

  // BP-guided DPLL: branch on most-biased open cell, refresh BP beliefs periodically.
  bpDpll(seed = 0, priority: number[] | null = null): boolean {
    const { W, H } = this;
    const frames: { cell: number; stage: number; mark: number; v: number }[] = [];
    let nodes = 0;
    const refresh = () => {
      for (let it = 0; it < 10; it++) {
        let maxD = 0;
        for (let id = 0; id < W + H; id++) {
          const d = this.bpLine(id);
          if (d < 0) return false;
          if (d > maxD) maxD = d;
        }
        if (maxD < 0.01) break;
      }
      return true;
    };
    if (!refresh()) return false;
    const pickCell = (): number => {
      if (priority) {
        while (priority.length > 0 && this.grid[priority[priority.length - 1]!] !== UNK) priority.pop();
        if (priority.length > 0) return priority.pop()!;
      }
      let bestV = -1;
      for (let i = 0; i < this.grid.length; i++) {
        if (this.grid[i] !== UNK) continue;
        const v = Math.abs(this.rowMsg[i]! + this.colMsg[i]!);
        if (v > bestV) bestV = v;
      }
      if (bestV < 0) return -1;
      if (seed === 0) {
        for (let i = 0; i < this.grid.length; i++) {
          if (this.grid[i] === UNK && Math.abs(this.rowMsg[i]! + this.colMsg[i]!) === bestV) return i;
        }
        return -1;
      }
      // seeded choice among near-tie candidates
      const cand: number[] = [];
      for (let i = 0; i < this.grid.length; i++) {
        if (this.grid[i] === UNK && Math.abs(this.rowMsg[i]! + this.colMsg[i]!) >= bestV - 1.5) cand.push(i);
      }
      let h = (seed * 2654435761 + nodes * 40503) >>> 0;
      h ^= h >> 13; h = (h * 0x5bd1e995) >>> 0; h ^= h >> 15;
      return cand[h % cand.length]!;
    };
    for (;;) {
      if (this.unk === 0) return this.verify();
      if (nodes > this.bpNodeCap) return false;
      if (this.work > this.attemptWorkEnd) return false;
      const cell = pickCell();
      if (cell < 0) return this.verify();
      const v = this.rowMsg[cell]! + this.colMsg[cell]! > 0 ? FIL : EMP;
      frames.push({ cell, stage: 0, mark: this.trailLen, v });
      this.setCell(cell, v);
      let r = this.propagate();
      nodes++;
      if (nodes % 120 === 0) { if (!refresh()) r = 0; }
      while (r !== 1) {
        // backtrack
        let advanced = false;
        while (frames.length > 0) {
          const f = frames[frames.length - 1]!;
          this.undo(f.mark);
          if (f.stage === 0) {
            f.stage = 1;
            this.setCell(f.cell, f.v === FIL ? EMP : FIL);
            r = this.propagate();
            nodes++;
            if (r === 1) { advanced = true; break; }
            if (r === -1) return false;
          } else {
            frames.pop();
          }
        }
        if (!advanced) return false;
        if (this.work > this.attemptWorkEnd) return false;
      }
      if (r === -1) return false;
    }
  }

  // BP decimation with batch backtracking. Each attempt uses a different
  // (damping, threshold, reinforcement) triple. State can be saved mid-attempt
  // (bpSaved) and resumed with a larger budget in phase 2.
  bpSolve(attempt = 0, resume = false): boolean {
    const { W, H } = this;
    if (this.lineStateOff.length === 0) this.buildLineStates();
    const PARAMS: [number, number, boolean][] = [
      [0.5, 4, false], [0.3, 3, false], [0.65, 6, false],
      [0.2, 8, false], [0.5, 12, false], [0.4, 5, true], [0.5, 6, true],
    ];
    const [damp, thresh, reinfMode] = PARAMS[attempt % PARAMS.length]!;
    this.bpDamp = damp;
    this.bpThresh = thresh;
    this.bpBatch = this.bpBatchSize;
    const reinf = new Float64Array(W * H);
    this.bpReinf = reinfMode ? reinf : null;
    let gamma = 0.005;
    let bias = new Float64Array(W * H);
    let batchStack: { mark: number; cells: number[] }[] = [];
    let backtracks = 0;
    if (resume && this.bpSaved && this.bpSaved.attempt === attempt) {
      batchStack = this.bpSaved.batchStack;
      bias = this.bpSaved.bias;
      gamma = this.bpSaved.gamma;
      backtracks = this.bpSaved.backtracks;
      this.bpStats = this.bpSaved.stats;
    } else {
      this.rowMsg.fill(0); this.colMsg.fill(0);
      this.bpStats = { decRounds: 0, backtracks: 0, endgames: 0, bpSweeps: 0, fixed: 0 };
      this.attemptRootGrid = this.grid.slice();
      this.satInc = null;
    }
    const saveState = () => {
      this.bpSaved = { attempt, batchStack, bias, gamma, backtracks, stats: this.bpStats };
    };
    for (let decRound = 0; decRound < 400; decRound++) {
      this.bpStats.decRounds = decRound;
      if (this.work > this.attemptWorkEnd || this.work > this.budget) { saveState(); return false; }
      // BP iterations: full sweeps, or dirty-line updates when bpDirty is set
      const maxRounds = decRound === 0 ? this.bpIters0 : this.bpItersN;
      if (!this.bpDirty) {
        for (let it = 0; it < maxRounds; it++) {
          this.bpStats.bpSweeps++;
          let maxD = 0;
          for (let id = 0; id < W + H; id++) {
            const d = this.bpLine(id);
            if (d < 0) return false;
            if (d > maxD) maxD = d;
          }
          if (this.bpReinf) {
            for (let i = 0; i < W * H; i++) if (this.grid[i] === UNK) reinf[i] += gamma * (this.rowMsg[i]! + this.colMsg[i]!);
            gamma = Math.min(0.12, gamma * 1.15);
          }
          if (maxD < 0.005 && !this.bpReinf) break;
        }
      } else {
      const dirty = new Uint8Array(W + H).fill(1);
      const changed: number[] = [];
      for (let round = 0; round < maxRounds; round++) {
        this.bpStats.bpSweeps++;
        let anyDirty = false;
        for (let id = 0; id < W + H; id++) {
          if (!dirty[id]) continue;
          anyDirty = true;
          dirty[id] = 0;
          changed.length = 0;
          const d = this.bpLine(id, this.bpReinf ? undefined : changed);
          if (d < 0) return false;
          for (const pos of changed) dirty[id < H ? H + pos : pos] = 1;
        }
        if (this.bpReinf) {
          for (let i = 0; i < W * H; i++) if (this.grid[i] === UNK) reinf[i] += gamma * (this.rowMsg[i]! + this.colMsg[i]!);
          gamma = Math.min(0.12, gamma * 1.15);
          dirty.fill(1);
        }
        if (!anyDirty) break;
      }
      }
      if (this.unk === 0) return this.verify();
      if (this.bpProbeEvery > 0 && decRound > 0 && decRound % this.bpProbeEvery === 0 && this.unk > this.bpEndgameUnk) {
        const pr = this.probeRound(256);
        if (pr === 0) return false;
        if (this.unk === 0) return this.verify();
        if (this.work > this.attemptWorkEnd) { saveState(); return false; }
      }
      if (this.unk <= Math.max(900, this.bpEndgameUnk - 500 * (this.bpStats.endgames ?? 0))) {
        this.bpStats.endgames++;
        const egWork0 = this.work;
        // probing (sound) then BP-guided DPLL; stamps persist across endgames
        // (lineVersion comparison makes reuse sound) to avoid re-probing unchanged lines
        let probeContra = false;
        let probeRoundsUsed = 0;
        for (let round = 0; round < this.probeRoundsMax; round++) {
          probeRoundsUsed = round + 1;
          const pr = this.probeRound(100000);
          if (pr === 0) { probeContra = true; break; }
          if (pr === -1 || pr === 1) break;
          if (this.unk === 0) return this.verify();
          if (this.work > this.attemptWorkEnd) { saveState(); return false; }
        }
        this.bpStats.probeRounds = probeRoundsUsed;
        this.bpStats.probeWork = this.work - egWork0;
        this.bpStats.unkAfterProbe = this.unk;
        if (this.unk === 0) return this.verify();
        if (!probeContra) {
          const endMark = this.trailLen;
          const dpllWork0 = this.work;
          this.bpNodeCap = this.bpEndgameNodeCap;
          const dpllOk = this.bpDpll();
          this.bpNodeCap = 3000;
          this.bpStats.dpllWork = this.work - dpllWork0;
          this.bpStats.dpllOk = dpllOk;
          if (dpllOk) return true;
          this.undo(endMark);
          if (this.bpUseEg) {
            const egWork0 = this.work;
            const savedWE = this.workEnd;
            this.workEnd = this.work + Math.max(1000000, (this.attemptWorkEnd - this.work) * 0.6);
            this.budget = Math.max(this.budget, this.workEnd);
            const egOk = this.egSearch();
            this.workEnd = savedWE;
            this.bpStats.egWork = this.work - egWork0;
            if (egOk) return true;
            this.undo(endMark);
          }
          if (this.bpUseLcg) {
            const lcgWork0 = this.work;
            const savedWE = this.workEnd;
            this.workEnd = this.attemptWorkEnd;
            const lcgOk = this.lcgSolve(1000000);
            this.workEnd = savedWE;
            this.bpStats.lcgWork = this.work - lcgWork0;
            this.bpStats.lcg = this.lcgStats;
            if (lcgOk) return true;
            this.undo(endMark);
          }
          if (this.bpUseDfs2) {
            const dfsWork0 = this.work;
            const savedWorkEnd = this.workEnd;
            this.workEnd = this.attemptWorkEnd;
            let dfsRes = -1;
            for (let ri = 0; ; ri++) {
              this.nodes = 0;
              this.nodeLimit = lubySeq(ri) * 1500;
              this.restartIdx = ri + 1;
              dfsRes = this.dfs2();
              if (dfsRes === 1) break;
              this.undo(endMark);
              if (dfsRes !== -1) break;
              if (this.work > this.attemptWorkEnd) break;
            }
            this.workEnd = savedWorkEnd;
            this.bpStats.dfs2Work = this.work - dfsWork0;
            this.bpStats.dfs2Res = dfsRes;
            this.bpStats.dfs2Nodes = this.nodes;
            if (dfsRes === 1) return true;
            this.undo(endMark);
          }
          const satWork0 = this.work;
          const capConf = Math.min(this.satEndgameCap, Math.max(25000, ((this.attemptWorkEnd - this.work) / 300) | 0));
          if (capConf > 0 && this.satSolveInc(capConf, 25000)) { this.bpStats.satWork = this.work - satWork0; this.bpStats.satConflicts = (this as any).lastSat?.conflicts; return true; }
          this.bpStats.satWork = this.work - satWork0;
          this.bpStats.satConflicts = (this as any).lastSat?.conflicts;
          this.undo(endMark);
        }
        // endgame failed: targeted repair on proven UNSAT, else backtrack last batch
        if (this.satUnsat && batchStack.length > 0) {
          let worst = -1, worstOpp = 2, worstBatch = -1, worstLogOdds = 0;
          for (let bi = 0; bi < batchStack.length; bi++) {
            for (const i of batchStack[bi]!.cells) {
              if (this.grid[i] === UNK) continue;
              const y = (i / W) | 0, x = i % W;
              const saved = this.grid[i]!;
              this.grid[i] = UNK;
              const Lr = this.loadLine(y);
              this.countDP(Lr, this.clueOf(y));
              const [fwR, ewR] = this.cellWays(Lr, this.clueOf(y), x);
              const Lc = this.loadLine(H + x);
              this.countDP(Lc, this.clueOf(H + x));
              const [fwC, ewC] = this.cellWays(Lc, this.clueOf(H + x), y);
              this.grid[i] = saved;
              const logOdds = Math.log((fwR + 1) / (ewR + 1)) + Math.log((fwC + 1) / (ewC + 1));
              const opp = saved === FIL ? -logOdds : logOdds;
              if (opp > worstOpp) { worstOpp = opp; worst = i; worstBatch = bi; worstLogOdds = logOdds; }
            }
          }
          this.work += 5000;
          if (worst >= 0) {
            if (backtracks >= this.bpMaxBacktracks) return false;
            backtracks++;
            this.bpStats.backtracks = backtracks;
            this.bpStats.repairs = (this.bpStats.repairs ?? 0) + 1;
            const mark = batchStack[worstBatch]!.mark;
            batchStack.length = worstBatch;
            this.undo(mark);
            bias[worst] += Math.sign(worstLogOdds || 1) * 12;
            continue;
          }
        }
        if (batchStack.length === 0 || backtracks >= this.bpMaxBacktracks) return false;
        backtracks++;
        this.bpStats.backtracks = backtracks;
        const pops = (this.bpStats.satConflicts !== undefined && this.bpStats.satConflicts < 8000 && batchStack.length > 2) ? 2 : 1;
        for (let pi = 0; pi < pops && batchStack.length > 0; pi++) {
          const last = batchStack.pop()!;
          this.undo(last.mark);
          for (const i of last.cells) {
            const belief = this.rowMsg[i]! + this.colMsg[i]! + bias[i]!;
            bias[i] -= Math.sign(belief || 1) * 6;
          }
        }
        continue;
      }
      // decimation batch: most biased open cells, small batches with per-cell flip repair
      const cand: number[] = [];
      for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNK) cand.push(i);
      cand.sort((a, b) => Math.abs(this.rowMsg[b]! + this.colMsg[b]! + bias[b]!) - Math.abs(this.rowMsg[a]! + this.colMsg[a]! + bias[a]!));
      const batchCap = this.bpBatch;
      let batchSize = 0;
      while (batchSize < cand.length && batchSize < batchCap && Math.abs(this.rowMsg[cand[batchSize]!]! + this.colMsg[cand[batchSize]!]! + bias[cand[batchSize]!]!) >= this.bpThresh) batchSize++;
      if (batchSize < 8) batchSize = Math.min(8, cand.length);
      const batchCells = cand.slice(0, batchSize);
      const mark = this.trailLen;
      const placedCells: number[] = [];
      let placed = true;
      for (const i of batchCells) {
        if (this.grid[i] !== UNK) continue;
        const v = this.rowMsg[i]! + this.colMsg[i]! + bias[i]! > 0 ? FIL : EMP;
        const cellMark = this.trailLen;
        this.setCell(i, v);
        let r = this.propagate();
        if (r === 0) {
          // contradiction proves the opposite value
          this.undo(cellMark);
          this.setCell(i, v === FIL ? EMP : FIL);
          r = this.propagate();
          if (r !== 1) { placed = false; break; }
          bias[i] -= Math.sign(v === FIL ? 1 : -1) * 6;
        } else if (r === -1) return false;
        placedCells.push(i);
      }
      if (placed) { batchStack.push({ mark, cells: placedCells }); this.bpStats.fixed += placedCells.length; }
      else {
        this.undo(mark);
        if (batchStack.length === 0 || backtracks >= this.bpMaxBacktracks) return false;
        backtracks++;
        this.bpStats.backtracks = backtracks;
        const last = batchStack.pop()!;
        this.undo(last.mark);
        for (const i of last.cells) {
          const belief = this.rowMsg[i]! + this.colMsg[i]! + bias[i]!;
          bias[i] -= Math.sign(belief || 1) * 4;
        }
      }
      if (this.unk === 0) return this.verify();
    }
    return false;
  }

  // ---- CDCL SAT over a pruned automaton encoding (hard regime) ----
  // Incremental SAT: one Cdcl encoded from the grid at first use (pruned
  // encoding); cells fixed since then are passed as assumptions, so learnt
  // clauses accumulate across endgames and phase-2 resumes. If a backtrack
  // removes encode-time cells, the encoding is rebuilt from the current grid.
  satSolveInc(maxConflicts: number, minConf = 0): boolean {
    maxConflicts = Math.min(maxConflicts, Math.max(minConf, ((this.workEnd - this.work) / W_SAT_CONFLICT) | 0));
    if (maxConflicts <= 0) return false;
    if (this.satInc && !this.satIncRootEncode) {
      // encoding valid only while current grid still contains every encode-time cell
      for (let t = 0; t < this.satIncEncodeCells.length; t += 2) {
        if (this.grid[this.satIncEncodeCells[t]!] !== this.satIncEncodeCells[t + 1]) { this.satInc = null; break; }
      }
    }
    if (!this.satInc) {
      if (this.satIncRootEncode) {
        if (!this.attemptRootGrid) this.attemptRootGrid = this.grid.slice();
        this.satIncEncodeGrid = this.attemptRootGrid;
        const savedGrid = this.grid;
        this.grid = this.attemptRootGrid;
        this.satInc = this.buildSat();
        this.grid = savedGrid;
      } else {
        this.satIncEncodeGrid = this.grid.slice();
        this.satIncEncodeCells = [];
        for (let i = 0; i < this.W * this.H; i++) if (this.grid[i] !== UNK) this.satIncEncodeCells.push(i, this.grid[i]!);
        this.satInc = this.buildSat();
      }
      if (!this.satInc.initUnits()) { this.satUnsat = true; return false; }
    }
    const sat = this.satInc;
    const enc = this.satIncEncodeGrid!;
    const assumptions: number[] = [];
    for (let i = 0; i < this.W * this.H; i++) {
      const g = this.grid[i]!;
      if (g !== UNK && enc[i] === UNK) assumptions.push(i * 2 + (g === EMP ? 1 : 0));
    }
    const conf0 = sat.conflicts;
    const res = sat.solveInc(maxConflicts, assumptions);
    (this as any).lastSat = sat;
    this.satUnsat = sat.unsat;
    this.bpStats.satStats = sat.stats;
    this.work += (sat.conflicts - conf0) * W_SAT_CONFLICT;
    if (!res) return false;
    for (let i = 0; i < this.W * this.H; i++) this.grid[i] = sat.value(i) ? FIL : EMP;
    return this.verify();
  }

  // Automaton encoding per line: one variable per (position, state) pair that
  // is reachable under the current grid (pruned encoding), exactly-one state
  // per position, and transition clauses tying states to cell variables.
  buildSat(): Cdcl {
    const { W, H } = this;
    const nCells = W * H;
    let nVars = nCells;
    const clauses: number[][] = [];
    const phaseOnes: number[] = [];
    const lit = (v: number, neg: boolean) => v * 2 + (neg ? 1 : 0);
    const addClause = (c: number[]) => { clauses.push(c); };
    const encodeLine = (L: number, clue: Int32Array, cellVar: (pos: number) => number) => {
      const k = clue.length;
      if (k === 0) {
        for (let i = 0; i < L; i++) addClause([lit(cellVar(i), true)]);
        return;
      }
      // states: index by (j, r): j blocks done, r current run length (0..len_j); plus accept handling
      const off: number[] = [0];
      for (let j = 0; j < k; j++) off.push(off[j]! + clue[j]! + 1);
      const nStates = off[k]! + 1; // last state (k,0)
      const sid = (j: number, r: number) => off[j]! + r;
      // reachable range per state: min/max position
      const minPos = new Int32Array(nStates), maxPos = new Int32Array(nStates);
      for (let j = 0; j <= k; j++) {
        const len = j < k ? clue[j]! : 0;
        for (let r = 0; r <= len; r++) {
          let mn = 0;
          for (let t = 0; t < j; t++) mn += clue[t]! + 1;
          mn += r;
          let need = (j < k && r < len) ? len - r : 0;
          for (let t = j + 1; t < k; t++) need += clue[t]! + 1;
          minPos[sid(j, r)] = mn;
          maxPos[sid(j, r)] = L - need;
        }
      }
      // state vars per position (optionally pruned to states feasible under current grid)
      const stVar: Int32Array[] = [];
      let feasF: Uint8Array | null = null, feasB: Uint8Array | null = null;
      if (this.satPrune) {
        feasF = new Uint8Array((L + 1) * nStates);
        feasB = new Uint8Array((L + 1) * nStates);
        feasF[sid(0, 0)] = 1;
        for (let i = 0; i < L; i++) {
          const gv = this.grid[cellVar(i)]!;
          for (let j = 0; j <= k; j++) {
            const len = j < k ? clue[j]! : 0;
            for (let r = 0; r <= len; r++) {
              if (!feasF[i * nStates + sid(j, r)]) continue;
              if (gv !== EMP && j < k && r < len) feasF[(i + 1) * nStates + sid(j, r + 1)] = 1;
              if (gv !== FIL) {
                if (r === 0) feasF[(i + 1) * nStates + sid(j, 0)] = 1;
                else if (r === len) feasF[(i + 1) * nStates + sid(j + 1, 0)] = 1;
              }
            }
          }
        }
        feasB[L * nStates + sid(k, 0)] = 1;
        if (k > 0) feasB[L * nStates + sid(k - 1, clue[k - 1]!)] = 1;
        for (let i = L - 1; i >= 0; i--) {
          const gv = this.grid[cellVar(i)]!;
          for (let j = 0; j <= k; j++) {
            const len = j < k ? clue[j]! : 0;
            for (let r = 0; r <= len; r++) {
              let ok = 0;
              if (gv !== EMP && j < k && r < len && feasB[(i + 1) * nStates + sid(j, r + 1)]) ok = 1;
              if (gv !== FIL) {
                if (r === 0 && feasB[(i + 1) * nStates + sid(j, 0)]) ok = 1;
                else if (r === len && feasB[(i + 1) * nStates + sid(j + 1, 0)]) ok = 1;
              }
              feasB[i * nStates + sid(j, r)] = ok;
            }
          }
        }
      }
      for (let i = 0; i <= L; i++) {
        const arr = new Int32Array(nStates).fill(-1);
        for (let s = 0; s < nStates; s++) {
          if (minPos[s]! <= i && i <= maxPos[s]! && (!feasF || (feasF[i * nStates + s] && feasB![i * nStates + s]))) arr[s] = nVars++;
        }
        stVar.push(arr);
      }
      const nextF = (j: number, r: number): number => { // state after FIL
        if (j >= k) return -1;
        return r < clue[j]! ? sid(j, r + 1) : -1;
      };
      const nextE = (j: number, r: number): number => { // state after EMP
        if (r === 0) return sid(j, 0);
        return r === clue[j]! ? sid(j + 1, 0) : -1;
      };
      // initial state
      addClause([lit(stVar[0]![sid(0, 0)]!, false)]);
      // LS path phases: walk lsBest cells through the automaton
      {
        let j = 0, r = 0;
        for (let i = 0; i <= L; i++) {
          const sv = stVar[i]![sid(j, r)]!;
          if (sv >= 0) phaseOnes.push(sv);
          if (i === L) break;
          const cv = cellVar(i);
          const cell = this.satPhaseMsg ? ((this.rowMsg[cv]! + this.colMsg[cv]!) > 0 ? FIL : EMP) : this.lsBest[cv]!;
          if (cell === FIL) { if (j < k && r < clue[j]!) r++; else break; }
          else { if (r === 0) { /* stay */ } else if (r === clue[j]!) { j++; r = 0; } else break; }
        }
      }
      // accepting: state (k,0) or (k-1,len) at L (only vars that exist)
      {
        const accVars: number[] = [];
        const a1 = stVar[L]![sid(k, 0)]!;
        if (a1 >= 0) accVars.push(lit(a1, false));
        if (k > 0) { const a2 = stVar[L]![sid(k - 1, clue[k - 1]!)]!; if (a2 >= 0) accVars.push(lit(a2, false)); }
        if (accVars.length > 0) addClause(accVars);
      }
      for (let i = 0; i <= L; i++) {
        // at most one state per position
        const reach: number[] = [];
        for (let s = 0; s < nStates; s++) if (stVar[i]![s]! >= 0) reach.push(stVar[i]![s]!);
        if (this.satSeqCounter && reach.length > 2) {
          // sequential counter AMO
          const n = reach.length;
          const sv: number[] = [];
          for (let j = 0; j < n - 1; j++) sv.push(nVars++);
          addClause([lit(reach[0]!, true), lit(sv[0]!, false)]);
          addClause([lit(reach[n - 1]!, true), lit(sv[n - 2]!, true)]);
          for (let j = 1; j < n - 1; j++) {
            addClause([lit(reach[j]!, true), lit(sv[j]!, false)]);
            addClause([lit(sv[j - 1]!, true), lit(sv[j]!, false)]);
            addClause([lit(reach[j]!, true), lit(sv[j - 1]!, true)]);
          }
        } else {
          for (let a = 0; a < reach.length; a++) for (let b = a + 1; b < reach.length; b++) addClause([lit(reach[a]!, true), lit(reach[b]!, true)]);
        }
        if (!this.satNoAlo) addClause(reach.map(v => lit(v, false)));
        if (i === L) break;
        // transitions
        for (let j = 0; j <= k; j++) {
          const len = j < k ? clue[j]! : 0;
          for (let r = 0; r <= len; r++) {
            const s = sid(j, r);
            const sv = stVar[i]![s]!;
            if (sv < 0) continue;
            const nf = nextF(j, r), ne = nextE(j, r);
            const cv = cellVar(i);
            if (nf >= 0 && stVar[i + 1]![nf]! >= 0) addClause([lit(sv, true), lit(cv, true), lit(stVar[i + 1]![nf]!, false)]);
            else addClause([lit(sv, true), lit(cv, true)]);
            if (ne >= 0 && stVar[i + 1]![ne]! >= 0) addClause([lit(sv, true), lit(cv, false), lit(stVar[i + 1]![ne]!, false)]);
            else addClause([lit(sv, true), lit(cv, false)]);
          }
        }
      }
    };
    for (let y = 0; y < H; y++) encodeLine(W, this.rowClues[y]!, p => y * W + p);
    for (let x = 0; x < W; x++) encodeLine(H, this.colClues[x]!, p => p * W + x);
    for (let i = 0; i < nCells; i++) {
      if (this.grid[i] === FIL) addClause([lit(i, false)]);
      else if (this.grid[i] === EMP) addClause([lit(i, true)]);
    }
    const sat = new Cdcl(nVars, clauses, nCells);
    sat.restartBase = this.satRestartBase;
    sat.cellsOnly = this.satCellsOnly;
    sat.useTargetPhases = this.satTargetPhases;
    sat.varDecay = this.satVarDecay;
    sat.minLen = this.satMinLen;
    sat.reduceAt = this.satReduceAt;
    this.bpStats.satVars = nVars;
    this.bpStats.satClauses = clauses.length;
    for (let i = 0; i < nCells; i++) sat.phase[i] = this.satPhaseMsg ? ((this.rowMsg[i]! + this.colMsg[i]!) > 0 ? 1 : 0) : (this.lsBest[i] === FIL ? 1 : 0);
    for (const v of phaseOnes) sat.phase[v] = 1;
    // BP beliefs (if computed) override phase and seed activity
    if (this.bpBelief) {
      for (let i = 0; i < nCells; i++) {
        const b = this.bpBelief[i]!;
        sat.phase[i] = b > 0 ? 1 : 0;
        sat.activity[i] = Math.abs(b) * 100;
      }
      // rebuild cell heap with new activities
      sat.heap.length = 0;
      for (let v = 0; v < nCells; v++) { sat.heapPos[v] = -1; if (sat.assign[v] === 0) sat.heapPush(v); }
    }
    return sat;
  }

  // ---- LCG: CDCL over cells with exact line-DP propagation + short reasons ----
  // Critical assigned positions of a line: relaxing that single assignment
  // (with flipPos forced to flipVal) makes the line feasible. Returns null
  // if line+flip is already feasible.
  lineCritical(id: number, assign: Int8Array, flipPos: number, flipVal: number): number[] | null {
    const { W, H } = this;
    if (this.lineStateOff.length === 0) this.buildLineStates();
    const isRow = id < H;
    const L = isRow ? W : H;
    const clue = this.clueOf(id);
    const k = clue.length;
    const line = this.line;
    for (let i = 0; i < L; i++) {
      const idx = isRow ? id * W + i : i * W + (id - H);
      const a = assign[idx]!;
      line[i] = i === flipPos ? flipVal : a === 1 ? FIL : a === -1 ? EMP : UNK;
    }
    const off = this.lineStateOff[id]!;
    const posStates = this.linePosStates[id]!;
    const sJ = this.lineStateJ[id]!, sR = this.lineStateR[id]!;
    const nStates = off[k]! + 1;
    const F = this.critFwd, B = this.critBwd;
    F.fill(0, 0, (L + 1) * nStates);
    B.fill(0, 0, (L + 1) * nStates);
    F[off[0]!] = 1;
    for (let i = 0; i < L; i++) {
      const v = line[i]!;
      for (const s of posStates[i]!) {
        if (!F[i * nStates + s]) continue;
        const j = sJ[s]!, r = sR[s]!;
        if (v !== EMP && j < k && r < clue[j]!) F[(i + 1) * nStates + s + 1] = 1;
        if (v !== FIL) {
          if (r === 0) F[(i + 1) * nStates + s] = 1;
          else if (r === clue[j]!) F[(i + 1) * nStates + off[j + 1]!] = 1;
        }
      }
    }
    const acc = (s: number) => s === off[k]! || (k > 0 && s === off[k - 1]! + clue[k - 1]!);
    let feasible = false;
    for (const s of posStates[L]!) if (acc(s) && F[L * nStates + s]) feasible = true;
    if (feasible) return null;
    for (const s of posStates[L]!) B[L * nStates + s] = acc(s) ? 1 : 0;
    for (let i = L - 1; i >= 0; i--) {
      const v = line[i]!;
      for (const s of posStates[i]!) {
        const j = sJ[s]!, r = sR[s]!;
        let ok = 0;
        if (v !== EMP && j < k && r < clue[j]! && B[(i + 1) * nStates + s + 1]) ok = 1;
        if (v !== FIL) {
          if (r === 0 && B[(i + 1) * nStates + s]) ok = 1;
          else if (r === clue[j]! && B[(i + 1) * nStates + off[j + 1]!]) ok = 1;
        }
        B[i * nStates + s] = ok;
      }
    }
    const crit: number[] = [];
    for (let p = 0; p < L; p++) {
      if (p === flipPos) continue;
      const idx = isRow ? id * W + p : p * W + (id - H);
      const a = assign[idx]!;
      if (a === 0) continue;
      let bridge = false;
      for (const s of posStates[p]!) {
        if (!F[p * nStates + s]) continue;
        const j = sJ[s]!, r = sR[s]!;
        if (a === -1) {
          if (j < k && r < clue[j]! && B[(p + 1) * nStates + s + 1]) bridge = true;
        } else {
          if (r === 0 && B[(p + 1) * nStates + s]) bridge = true;
          else if (r === clue[j]! && B[(p + 1) * nStates + off[j + 1]!]) bridge = true;
        }
        if (bridge) break;
      }
      if (bridge) crit.push(p);
    }
    return crit;
  }

  // Verify a candidate reason set: line with only those assignments (+flip) is infeasible.
  lineInfeasibleWith(id: number, assign: Int8Array, keepPos: number[], flipPos: number, flipVal: number): boolean {
    const { W, H } = this;
    const isRow = id < H;
    const L = isRow ? W : H;
    this.keepMark.fill(0);
    for (const p of keepPos) this.keepMark[p] = 1;
    for (let i = 0; i < L; i++) {
      const idx = isRow ? id * W + i : i * W + (id - H);
      const a = assign[idx]!;
      this.line[i] = i === flipPos ? flipVal : this.keepMark[i] ? (a === 1 ? FIL : EMP) : UNK;
    }
    return !this.solveLine(L, this.clueOf(id));
  }

  lcgSolve(maxConflicts: number): boolean {
    const { W, H } = this;
    const nCells = W * H;
    const assign = new Int8Array(nCells); // 1 FIL, -1 EMP, 0 unassigned
    const level = new Int32Array(nCells);
    const trailPos = new Int32Array(nCells).fill(-1);
    const reasonLine = new Int32Array(nCells).fill(-1);
    const reasonClause = new Int32Array(nCells).fill(-1);
    const activity = new Float64Array(nCells);
    const phase = new Int8Array(nCells);
    const trail: number[] = [];
    const trailLim: number[] = [];
    const trailHash: number[] = [];
    const reasonCache: (number[] | null)[] = new Array(nCells).fill(null);
    const reasonCacheHash = new Float64Array(nCells).fill(-1);
    let qhead = 0;
    const clauses: number[][] = [];
    const lbdArr: number[] = [];
    const watches: number[][] = Array.from({ length: nCells * 2 }, () => []);
    const seen = new Uint8Array(nCells);
    let varInc = 1;
    let conflicts = 0;
    let learntCount = 0;
    const lit = (v: number, neg: boolean) => v * 2 + (neg ? 1 : 0);
    const litVal = (l: number): number => {
      const a = assign[l >> 1]!;
      if (a === 0) return 0;
      return (a === 1) === ((l & 1) === 0) ? 1 : -1;
    };
    const decLevel = () => trailLim.length;
    // VSIDS heap
    const heap: number[] = [];
    const heapPos = new Int32Array(nCells).fill(-1);
    const heapLess = (a: number, b: number) => activity[a]! !== activity[b]! ? activity[a]! > activity[b]! : a < b;
    const heapUp = (i: number) => {
      const v = heap[i]!;
      while (i > 0) { const p = (i - 1) >> 1; if (!heapLess(v, heap[p]!)) break; heap[i] = heap[p]!; heapPos[heap[i]!] = i; i = p; }
      heap[i] = v; heapPos[v] = i;
    };
    const heapPush = (v: number) => { heapPos[v] = heap.length; heap.push(v); heapUp(heap.length - 1); };
    const heapDown = (i: number) => {
      const n = heap.length, v = heap[i]!;
      for (;;) {
        let c = 2 * i + 1;
        if (c >= n) break;
        if (c + 1 < n && heapLess(heap[c + 1]!, heap[c]!)) c++;
        if (!heapLess(heap[c]!, v)) break;
        heap[i] = heap[c]!; heapPos[heap[i]!] = i; i = c;
      }
      heap[i] = v; heapPos[v] = i;
    };
    const heapPop = (): number => {
      const top = heap[0]!, last = heap.pop()!;
      heapPos[top] = -1;
      if (heap.length > 0) { heap[0] = last; heapPos[last] = 0; heapDown(0); }
      return top;
    };
    const bump = (v: number) => {
      activity[v] += varInc;
      if (activity[v]! > 1e100) { for (let i = 0; i < nCells; i++) activity[i] *= 1e-100; varInc *= 1e-100; }
      const p = heapPos[v]!;
      if (p >= 0) heapUp(p);
    };
    // line queue
    const lq: number[] = [];
    const inLq = new Uint8Array(W + H);
    const enqueueLine = (id: number) => { if (!inLq[id]) { inLq[id] = 1; lq.push(id); } };
    const assignLit = (l: number, rLine: number, rClause: number): boolean => {
      const v = l >> 1;
      const val = (l & 1) === 0 ? 1 : -1;
      if (assign[v] !== 0) return assign[v] === val;
      assign[v] = val;
      level[v] = decLevel();
      reasonLine[v] = rLine;
      reasonClause[v] = rClause;
      trailPos[v] = trail.length;
      const prevH = trail.length > 0 ? trailHash[trail.length - 1]! : 2166136261;
      trailHash.push((Math.imul(prevH ^ (l + 1), 16777619) >>> 0) * 4294967296 + (Math.imul(prevH ^ (l * 40503 + 7), 2654435761) >>> 0));
      trail.push(l);
      enqueueLine((v / W) | 0);
      enqueueLine(H + (v % W));
      return true;
    };
    const lineConflictClause = (id: number): number[] => {
      const isRow = id < H;
      const L = isRow ? W : H;
      const assigned: number[] = [];
      for (let i = 0; i < L; i++) {
        const idx = isRow ? id * W + i : i * W + (id - H);
        if (assign[idx] !== 0) assigned.push(i);
      }
      const crit = this.lcgShortReasons ? this.lineCritical(id, assign, -1, 0) : null;
      let keep = assigned;
      if (crit !== null && crit.length > 0 && crit.length < assigned.length) {
        if (this.lineInfeasibleWith(id, assign, crit, -1, 0)) keep = crit;
      }
      return keep.map(p => {
        const idx = isRow ? id * W + p : p * W + (id - H);
        return lit(idx, assign[idx] === 1);
      });
    };
    const reasonOf = (v: number): number[] => {
      if (reasonClause[v]! >= 0) return clauses[reasonClause[v]!]!;
      const h = trailHash[trailPos[v]!]!;
      if (reasonCache[v] !== null && reasonCacheHash[v] === h) return reasonCache[v]!;
      const clause = reasonOfUncached(v);
      reasonCache[v] = clause;
      reasonCacheHash[v] = h;
      return clause;
    };
    const reasonOfUncached = (v: number): number[] => {
      const id = reasonLine[v]!;
      const isRow = id < H;
      const L = isRow ? W : H;
      const vPos = isRow ? v % W : (v / W) | 0;
      const flipVal = assign[v] === 1 ? EMP : FIL;
      const assigned: number[] = [];
      for (let i = 0; i < L; i++) {
        if (i === vPos) continue;
        const idx = isRow ? id * W + i : i * W + (id - H);
        if (assign[idx] !== 0 && trailPos[idx]! < trailPos[v]!) assigned.push(i);
      }
      const crit = this.lcgShortReasons ? this.lineCritical(id, assign, vPos, flipVal) : null;
      let keep = assigned;
      if (crit !== null && crit.length > 0 && crit.length < assigned.length) {
        const critBefore = crit.filter(p => {
          const idx = isRow ? id * W + p : p * W + (id - H);
          return trailPos[idx]! < trailPos[v]!;
        });
        if (critBefore.length > 0 && this.lineInfeasibleWith(id, assign, critBefore, vPos, flipVal)) keep = critBefore;
      }
      const clause = [lit(v, assign[v] === -1)];
      for (const p of keep) {
        const idx = isRow ? id * W + p : p * W + (id - H);
        clause.push(lit(idx, assign[idx] === 1));
      }
      return clause;
    };
    const propagateAll = (): number[] | null => {
      for (;;) {
        // learnt-clause watches
        while (qhead < trail.length) {
          const p = trail[qhead++]!;
          const ws = watches[p]!;
          let i = 0;
          while (i < ws.length) {
            const ci = ws[i]!;
            const blocker = ws[i + 1]!;
            if (litVal(blocker) === 1) { i += 2; continue; }
            const c = clauses[ci]!;
            if (c[0] === (p ^ 1)) { c[0] = c[1]!; c[1] = p ^ 1; }
            const first = c[0]!;
            ws[i + 1] = first;
            if (litVal(first) === 1) { i += 2; continue; }
            let found = false;
            for (let k = 2; k < c.length; k++) {
              if (litVal(c[k]!) !== -1) {
                const tmp = c[1]!; c[1] = c[k]!; c[k] = tmp;
                watches[c[1]! ^ 1]!.push(ci, first);
                found = true;
                break;
              }
            }
            if (found) {
              ws[i] = ws[ws.length - 2]!;
              ws[i + 1] = ws[ws.length - 1]!;
              ws.length -= 2;
              continue;
            }
            i += 2;
            if (litVal(first) === -1) { qhead = trail.length; return c.slice(); }
            if (!assignLit(first, -1, ci)) { qhead = trail.length; return c.slice(); }
          }
        }
        // lines
        let progressed = false;
        while (lq.length > 0) {
          const id = lq.pop()!;
          inLq[id] = 0;
          const isRow = id < H;
          const L = isRow ? W : H;
          let anyUnk = false;
          for (let i = 0; i < L; i++) {
            const idx = isRow ? id * W + i : i * W + (id - H);
            const a = assign[idx]!;
            this.line[i] = a === 1 ? FIL : a === -1 ? EMP : UNK;
            if (a === 0) anyUnk = true;
          }
          this.work += W_LINE;
          if (!this.solveLine(L, this.clueOf(id))) return lineConflictClause(id);
          if (!anyUnk) continue;
          for (let i = 0; i < L; i++) {
            const out = this.out[i]!;
            if (out === UNK) continue;
            const idx = isRow ? id * W + i : i * W + (id - H);
            if (assign[idx] === 0) {
              assignLit(lit(idx, out === EMP), id, -1);
              progressed = true;
            }
          }
        }
        if (!progressed && qhead >= trail.length) return null;
      }
    };
    const cancelUntil = (lvl: number) => {
      if (decLevel() <= lvl) return;
      const target = trailLim[lvl]!;
      for (let i = trail.length - 1; i >= target; i--) {
        const v = trail[i]! >> 1;
        phase[v] = assign[v] === 1 ? 1 : 0;
        assign[v] = 0;
        reasonLine[v] = -1;
        reasonClause[v] = -1;
        trailPos[v] = -1;
        if (heapPos[v] === -1) heapPush(v);
      }
      trail.length = target;
      trailHash.length = target;
      qhead = target;
      trailLim.length = lvl;
      lq.length = 0;
      inLq.fill(0);
      // trail prefix was already at line-fixpoint when built; no line re-solve needed.
    };
    const analyze = (confl: number[]): { learnt: number[]; backLevel: number; lbd: number } => {
      const learnt: number[] = [0];
      let pathC = 0;
      let p = -1;
      let idx = trail.length - 1;
      let lbdCount = 0;
      const levelSeen = new Set<number>();
      let c = confl;
      do {
        for (let j = p === -1 ? 0 : 1; j < c.length; j++) {
          const q = c[j]!;
          const v = q >> 1;
          if (!seen[v] && level[v]! > 0) {
            bump(v);
            seen[v] = 1;
            if (level[v]! >= decLevel()) pathC++;
            else {
              learnt.push(q);
              if (!levelSeen.has(level[v]!)) { levelSeen.add(level[v]!); lbdCount++; }
            }
          }
        }
        while (idx >= 0 && !seen[trail[idx]! >> 1]) idx--;
        p = trail[idx]!;
        idx--;
        seen[p >> 1] = 0;
        pathC--;
        if (pathC > 0) c = reasonOf(p >> 1);
      } while (pathC > 0);
      learnt[0] = p ^ 1;
      for (let j = 1; j < learnt.length; j++) seen[learnt[j]! >> 1] = 0;
      let backLevel = 0;
      if (learnt.length > 1) {
        let maxI = 1;
        for (let j = 2; j < learnt.length; j++) if (level[learnt[j]! >> 1]! > level[learnt[maxI]! >> 1]!) maxI = j;
        const tmp = learnt[1]!; learnt[1] = learnt[maxI]!; learnt[maxI] = tmp;
        backLevel = level[learnt[1]! >> 1]!;
      }
      return { learnt, backLevel, lbd: lbdCount + 1 };
    };
    const reduceDb = () => {
      const cand: number[] = [];
      for (let ci = 0; ci < clauses.length; ci++) if (clauses[ci]!.length > 0) cand.push(ci);
      cand.sort((a, b) => lbdArr[b]! - lbdArr[a]!);
      const remove = new Set(cand.slice(0, cand.length >> 1).filter(ci => lbdArr[ci]! > 3));
      if (remove.size === 0) return;
      for (let i = 0; i < trail.length; i++) { const rc = reasonClause[trail[i]! >> 1]!; if (rc >= 0) remove.delete(rc); }
      for (let l = 0; l < watches.length; l++) {
        const ws = watches[l]!;
        let w = 0;
        for (let i = 0; i < ws.length; i += 2) if (!remove.has(ws[i]!)) { ws[w] = ws[i]!; ws[w + 1] = ws[i + 1]!; w += 2; }
        ws.length = w;
      }
      for (const ci of remove) clauses[ci] = [];
      learntCount -= remove.size;
    };
    // init: units from grid, phases from BP beliefs / lsBest
    for (let i = 0; i < nCells; i++) {
      phase[i] = this.bpBelief ? (this.bpBelief[i]! > 0 ? 1 : 0) : this.lsBest[i] === FIL ? 1 : 0;
      if (this.bpBelief) activity[i] = Math.abs(this.bpBelief[i]!) * 10;
      heapPush(i);
    }
    for (let i = 0; i < nCells; i++) {
      if (this.grid[i] === FIL) assignLit(lit(i, false), -2, -1);
      else if (this.grid[i] === EMP) assignLit(lit(i, true), -2, -1);
    }
    let confl = propagateAll();
    if (confl) { this.lcgStats = { conflicts: 0, unsat0: true }; return false; }
    let restartIdx = 0;
    let conflictsAtRestart = 0;
    for (;;) {
      confl = propagateAll();
      if (confl) {
        conflicts++;
        this.work += W_LCG_CONFLICT;
        if (decLevel() === 0) { this.lcgStats = { conflicts, unsat0: true }; return false; }
        const { learnt, backLevel, lbd } = analyze(confl);
        cancelUntil(backLevel);
        const ci = clauses.length;
        clauses.push(learnt);
        lbdArr.push(lbd);
        learntCount++;
        if (learnt.length >= 2) {
          watches[learnt[0]! ^ 1]!.push(ci, learnt[1]!);
          watches[learnt[1]! ^ 1]!.push(ci, learnt[0]!);
        }
        assignLit(learnt[0]!, -1, ci);
        varInc *= 1.05;
        if (conflicts - conflictsAtRestart >= lubySeq(restartIdx) * 100) {
          cancelUntil(0);
          restartIdx++;
          conflictsAtRestart = conflicts;
          if (learntCount > 15000) reduceDb();
        }
        if (conflicts >= maxConflicts) { this.lcgStats = { conflicts, learntCount }; return false; }
        if (this.work > this.workEnd) { this.lcgStats = { conflicts, learntCount, timeout: true }; return false; }
      } else {
        let v = -1;
        while (heap.length > 0) {
          const t = heapPop();
          if (assign[t] === 0) { v = t; break; }
        }
        if (v === -1) {
          for (let i = 0; i < nCells; i++) this.grid[i] = assign[i] === 1 ? FIL : EMP;
          this.lcgStats = { conflicts, learntCount };
          return this.verify();
        }
        trailLim.push(trail.length);
        assignLit(lit(v, phase[v] === 0), -1, -1);
      }
    }
  }

  // Probing-guided DPLL with restarts + activity (endgame search).
  egSearch(): boolean {
    const rootMark = this.trailLen;
    let totalNodes = 0;
    for (let restart = 0; ; restart++) {
      this.restartIdx = restart + 1;
      const nodeLimit = lubySeq(restart) * 250;
      let nodes = 0;
      const frames: { cell: number; stage: number; mark: number; v: number }[] = [];
      let r = this.propagate();
      let dead = false;
      while (!dead) {
        if (r === 1 && this.unk === 0) return this.verify();
        if (r === 1) {
          if (this.work > this.workEnd) { this.undo(rootMark); return false; }
          // limited probing at this node
          const mark = this.trailLen;
          const pr = this.probeRound(64);
          if (pr === 0) { r = 0; }
          else if (pr === -1) { this.undo(rootMark); return false; }
          else if (this.unk === 0) return this.verify();
          else {
            if (nodes >= nodeLimit) { this.undo(rootMark); dead = true; break; }
            const cell = this.branchCell();
            if (cell < 0) return this.verify();
            nodes++;
            totalNodes++;
            let v = this.probeScoreF[cell]! >= this.probeScoreE[cell]! ? FIL : EMP;
            if (this.bpBelief) v = this.bpBelief[cell]! > 0 ? FIL : EMP;
            if (restart > 0 && this.hashFlip(cell)) v = v === FIL ? EMP : FIL;
            frames.push({ cell, stage: 0, mark: this.trailLen, v });
            this.setCell(cell, v);
            r = this.propagate();
            continue;
          }
        }
        if (r === -1) { this.undo(rootMark); return false; }
        // conflict: bump activity, backtrack
        if (this.conflictLine >= 0) this.bumpActivity(this.conflictLine);
        let advanced = false;
        while (frames.length > 0) {
          const f = frames[frames.length - 1]!;
          this.undo(f.mark);
          if (f.stage === 0) {
            f.stage = 1;
            this.activity[f.cell] += this.varInc;
            this.setCell(f.cell, f.v === FIL ? EMP : FIL);
            r = this.propagate();
            if (r === 1) { advanced = true; break; }
            if (r === -1) { this.undo(rootMark); return false; }
            if (this.conflictLine >= 0) this.bumpActivity(this.conflictLine);
          } else {
            frames.pop();
          }
        }
        if (!advanced) { this.undo(rootMark); this.bpStats.egNodes = totalNodes; return false; }
      }
      this.bpStats.egNodes = totalNodes;
      if (this.work > this.workEnd) return false;
    }
  }

  // ---- restart DPLL with line-candidate branching + VSIDS-like activity ----
  bumpActivity(id: number) {
    const { W, H } = this;
    const inc = this.varInc;
    if (id < H) { for (let x = 0; x < W; x++) this.activity[id * W + x] += inc; }
    else { const x = id - H; for (let y = 0; y < H; y++) this.activity[y * W + x] += inc; }
    this.varInc *= 1.05;
    if (this.varInc > 1e100) { for (let i = 0; i < this.activity.length; i++) this.activity[i] *= 1e-100; this.varInc *= 1e-100; }
  }

  hashFlip(cell: number): boolean {
    let h = (this.seed ^ (cell * 2654435761) ^ (this.restartIdx * 40503)) >>> 0;
    h ^= h << 13; h ^= h >>> 17; h ^= h << 5; h >>>= 0;
    return h % 100 < 12;
  }

  // Enumerate all completions of a line (null when more than 2048).
  enumPatterns(id: number): Int8Array[] | null {
    const L = this.loadLine(id);
    const clue = this.clueOf(id);
    if (!this.solveLine(L, clue)) return [];
    const line = this.line, bwdOk = this.bwdOk, emptyPref = this.emptyPref, fillPref = this.fillPref;
    const k = clue.length, W2 = L + 2, kb = k * W2;
    const noE = (a: number, b: number) => emptyPref[b]! - emptyPref[a]! === 0;
    const noF = (a: number, b: number) => fillPref[b]! - fillPref[a]! === 0;
    const pats: Int8Array[] = [];
    const pat = new Int8Array(L).fill(EMP);
    const rec = (j: number, pos: number): boolean => {
      if (pats.length > 2048) return false;
      if (j === k) {
        if (!noF(pos, L)) return true;
        pats.push(pat.slice());
        return pats.length <= 2048;
      }
      const len = clue[j]!;
      for (let s = pos; s + len <= L; s++) {
        if (!noF(pos, s)) break;
        if (!noE(s, s + len)) continue;
        const e = s + len;
        const feas = j === k - 1 ? bwdOk[kb + e] === 1 : e < L && line[e] !== FIL && bwdOk[(j + 1) * W2 + e + 1] === 1;
        if (!feas) continue;
        for (let i = s; i < e; i++) pat[i] = FIL;
        if (!rec(j + 1, e + 1)) return false;
        for (let i = s; i < e; i++) pat[i] = EMP;
      }
      return true;
    };
    if (!rec(0, 0) || pats.length > 2048) return null;
    return pats;
  }

  applyPattern(id: number, pat: Int8Array) {
    const { W, H, grid } = this;
    if (id < H) { for (let x = 0; x < W; x++) if (grid[id * W + x] === UNK) this.setCell(id * W + x, pat[x]!); }
    else { const x = id - H; for (let y = 0; y < H; y++) if (grid[y * W + x] === UNK) this.setCell(y * W + x, pat[y]!); }
  }

  // Returns: 1 solved, 0 fail, -1 restart, -2 budget/time out.
  dfs2(): number {
    if (this.unk === 0) return this.verify() ? 1 : 0;
    if (this.work > this.budget) return -2;
    if ((this.nodes & 15) === 0 && this.work > this.workEnd) return -2;
    if (++this.nodes > this.nodeLimit) return -1;
    if (this.unk <= 1400) {
      const mark = this.trailLen;
      for (let round = 0; round < 3; round++) {
        const r = this.probeRound(this.dfs2ProbeK);
        if (r === 0) { this.undo(mark); return 0; }
        if (r === -1) { this.undo(mark); return -2; }
        if (this.unk === 0) return this.verify() ? 1 : 0;
        if (r === 1) break;
      }
      const res = this.branch2();
      if (res !== 1) this.undo(mark);
      return res;
    }
    return this.branch2();
  }

  branch2(): number {
    const { W, H } = this;
    let bestId = -1, bestWays = Infinity;
    for (let id = 0; id < W + H; id++) {
      if (this.lineUnk(id) === 0) continue;
      const w = this.lineWays(id);
      if (w < bestWays) { bestWays = w; bestId = id; }
    }
    if (bestId < 0) return this.verify() ? 1 : 0;
    if (bestWays <= 1) {
      const pats = this.enumPatterns(bestId);
      if (pats && pats.length === 1) {
        const mark = this.trailLen;
        this.applyPattern(bestId, pats[0]!);
        const r = this.propagate();
        if (r === 1) { const res = this.dfs2(); if (res === 1) return 1; this.undo(mark); return res; }
        this.undo(mark);
        return r === -1 ? -2 : 0;
      }
    }
    if (bestWays <= 2048) {
      const pats = this.enumPatterns(bestId);
      if (pats !== null && pats.length > 0) {
        const L = this.loadLine(bestId);
        const logF = new Float64Array(L), logE = new Float64Array(L);
        for (let c = 0; c < L; c++) {
          const crossId = bestId < H ? H + c : c;
          const crossPos = bestId < H ? bestId : bestId - H;
          const CL = this.loadLine(crossId);
          this.countDP(CL, this.clueOf(crossId));
          const [fw, ew] = this.cellWays(CL, this.clueOf(crossId), crossPos);
          logF[c] = Math.log((fw + 1) / (fw + ew + 2));
          logE[c] = Math.log((ew + 1) / (fw + ew + 2));
        }
        const scored = pats.map(p => {
          let s = 0;
          for (let c = 0; c < L; c++) {
            s += p[c] === FIL ? logF[c]! : logE[c]!;
            const cell = bestId < H ? bestId * W + c : c * W + (bestId - H);
            if (this.phase[cell] !== UNK && this.phase[cell] === p[c]) s += 1.5;
          }
          return { p, s };
        });
        scored.sort((a, b) => b.s - a.s);
        let patCount = 0;
        for (const { p } of scored) {
          if ((++patCount & 31) === 0 && this.work > this.workEnd) return -2;
          const mark = this.trailLen;
          this.applyPattern(bestId, p);
          const r = this.propagate();
          if (r === 1) {
            const res = this.dfs2();
            if (res === 1) return 1;
            this.undo(mark);
            if (res !== 0) return res;
          } else {
            this.undo(mark);
            if (r === -1) return -2;
            if (this.conflictLine >= 0) this.bumpActivity(this.conflictLine);
          }
          if (this.nodes > this.nodeLimit) return -1;
          if (this.work > this.budget) return -2;
        }
        return 0;
      }
    }
    const L = this.loadLine(bestId);
    this.countDP(L, this.clueOf(bestId));
    let bestCell = -1, bestScore = Infinity, bestFirst = FIL;
    for (let c = 0; c < L; c++) {
      if (this.line[c] !== UNK) continue;
      const cell = bestId < H ? bestId * W + c : c * W + (bestId - H);
      const [fw, ew] = this.cellWays(L, this.clueOf(bestId), c);
      const tot = fw + ew;
      const skew = tot > 0 ? Math.abs(fw - ew) / tot : 0;
      const score = skew - 0.05 * Math.log1p(this.activity[cell]!);
      if (score < bestScore) { bestScore = score; bestCell = cell; bestFirst = fw >= ew ? FIL : EMP; }
    }
    if (bestCell < 0) return 0;
    if (this.phase[bestCell] !== UNK) bestFirst = this.phase[bestCell]!;
    if (this.restartIdx > 0 && this.hashFlip(bestCell)) bestFirst = bestFirst === FIL ? EMP : FIL;
    const second = bestFirst === FIL ? EMP : FIL;
    for (const v of [bestFirst, second]) {
      const mark = this.trailLen;
      this.setCell(bestCell, v);
      const r = this.propagate();
      if (r === 1) {
        const res = this.dfs2();
        if (res === 1) return 1;
        this.undo(mark);
        if (res !== 0) return res;
      } else {
        this.undo(mark);
        if (r === -1) return -2;
        if (this.conflictLine >= 0) this.bumpActivity(this.conflictLine);
        this.activity[bestCell] += this.varInc;
      }
      if (this.nodes > this.nodeLimit) return -1;
      if (this.work > this.budget) return -2;
    }
    return 0;
  }

  verify(): boolean {
    const { W, H, grid } = this;
    const clueOk = (get: (i: number) => number, L: number, clue: Int32Array): boolean => {
      let run = 0, j = 0;
      for (let i = 0; i < L; i++) {
        if (get(i) === FIL) run++;
        else if (run > 0) { if (clue[j++] !== run) return false; run = 0; }
      }
      if (run > 0 && clue[j++] !== run) return false;
      return j === clue.length;
    };
    for (let y = 0; y < H; y++) if (!clueOk(i => grid[y * W + i]!, W, this.rowClues[y]!)) return false;
    for (let x = 0; x < W; x++) if (!clueOk(i => grid[i * W + x]!, H, this.colClues[x]!)) return false;
    return true;
  }

  // Large-neighbourhood search: pin every cell outside a growing set of
  // violated lines to the local-search best, then solve the freed subgrid.
  lns(rootMark: number): boolean {
    const { W, H } = this;
    const sel = new Uint8Array(W + H);
    this.lsGrid.set(this.lsBest);
    const viol: number[] = [];
    for (let id = 0; id < W + H; id++) { const c = this.linePress(id); if (c > 0) viol.push(id); }
    for (const id of viol) sel[id] = 1;
    let growRounds = 0;
    while (this.work <= this.budget) {
      this.undo(rootMark);
      let conflict = false;
      if (process.env.NONO_DEBUG) console.error('LNS iter', growRounds, 'selLines', sel.reduce((a, b) => a + b, 0), 'work', this.work, 't', Date.now() - START);
      for (let i = 0; i < this.grid.length; i++) {
        if (this.grid[i] !== UNK) continue;
        const y = (i / W) | 0, x = i % W;
        if (sel[y] || sel[H + x]) continue;
        this.setCell(i, this.lsBest[i]!);
      }
      const r = this.propagate();
      if (r === 0) conflict = true;
      else if (r === -1) return false;
      else {
        if (this.unk === 0) return this.verify();
        this.nodes = 0;
        this.nodeLimit = 2500;
        this.restartIdx = 1;
        const res = this.dfs2();
        if (res === 1) return true;
        if (res === -2) return false;
        if (res === 0) conflict = true;
      }
      growRounds++;
      let added = 0;
      for (let id = 0; id < W + H && added < 12; id++) {
        if (sel[id]) continue;
        let crosses = false;
        if (id < H) { for (let x = 0; x < W; x++) if (sel[H + x] && this.grid[id * W + x] === UNK) { crosses = true; break; } }
        else { const x = id - H; for (let y = 0; y < H; y++) if (sel[y] && this.grid[y * W + x] === UNK) { crosses = true; break; } }
        if (crosses && this.rand() < 0.5) { sel[id] = 1; added++; }
      }
      if (added === 0) {
        for (let t = 0; t < 8; t++) { const id = (this.rand() * (W + H)) | 0; if (!sel[id]) { sel[id] = 1; added++; } }
      }
      if (growRounds % 4 === 0) {
        this.undo(rootMark);
        this.lsGrid.set(this.lsBest);
        const before = this.lsBestCost;
        this.localSearch(Math.floor(this.budget * 0.08));
        if (this.lsBestCost < before) {
          this.lsGrid.set(this.lsBest);
          sel.fill(0);
          for (let id = 0; id < W + H; id++) { const c = this.linePress(id); if (c > 0) sel[id] = 1; }
        }
        this.phase.set(this.lsBest);
      }
      if (growRounds > 60) break;
    }
    this.undo(rootMark);
    return false;
  }

  // ---- top-level solve pipeline ----
  solve(budget: number): boolean {
    this.budget = budget; this.work = 0;
    let h = 2166136261 >>> 0;
    const mix = (n: number) => { h ^= n + 0x9e3779b9; h = Math.imul(h, 16777619) >>> 0; };
    mix(this.W); mix(this.H);
    for (const c of this.rowClues) { mix(c.length); for (const v of c) mix(v); }
    for (const c of this.colClues) { mix(c.length); for (const v of c) mix(v); }
    this.seed = h;
    for (let y = 0; y < this.H; y++) this.enqueue(y);
    for (let x = 0; x < this.W; x++) this.enqueue(this.H + x);
    const r = this.propagate();
    if (r !== 1) return false;
    if (this.unk === 0) return this.verify();
    let rootMark0 = this.trailLen;
    // Probing-first for mid-unk puzzles (probing fixpoint is decisive there); BP portfolio for large unk.
    if (this.unk > 900 && this.unk <= 2600) {
      const probeCap0 = Math.floor(budget * 0.55);
      this.probeStampRow.fill(-1); this.probeStampCol.fill(-1);
      for (let round = 0; round < 24 && this.work <= probeCap0; round++) {
        const pr = this.probeRound(100000);
        if (pr === 0) return false;
        if (pr === -1) break;
        if (this.unk === 0) return this.verify();
        if (pr === 1) break;
      }
      if (this.unk === 0) return this.verify();
      // keep probed state as the BP root (probing deductions are sound; re-decimating
      // from scratch would waste the probing work)
      if (this.unk > 900) rootMark0 = this.trailLen;
      // unk <= 900: keep probed state, fall through to probing + DPLL below
    }
    if (this.unk > 900) {
      if (process.env.NONO_DEBUG) console.error('phase BP start work', this.work, 't', Date.now() - START);
      this.rootMark0 = rootMark0;
      for (let attempt = 0; attempt < 3; attempt++) {
        const remaining = this.budget - this.work;
        if (remaining < 400000) break;
        if (attempt > 0 && this.work > this.budget * 0.75) break;
        this.attemptWorkEnd = this.budget;
        this.bpSaved = null;
        if (this.bpSolve(attempt)) return true;
        if (this.bpSaved) return false; // budget-exhausted mid-BP: preserve state for resume
        this.undo(rootMark0);
      }
    }
    return this.solveTail(budget);
  }

  solveResume(budget: number): boolean {
    this.budget = budget; this.work = 0; this.workEnd = budget;
    if (this.bpSaved) {
      const att = this.bpSaved.attempt;
      this.attemptWorkEnd = budget;
      if (this.bpSolve(att, true)) return true;
      if (this.bpSaved && this.bpSaved.attempt === att && this.work >= budget * 0.98) return false;
      this.undo(this.rootMark0);
      this.bpSaved = null;
      for (let attempt = att + 1; attempt < 3; attempt++) {
        if (this.budget - this.work < 400000) break;
        this.attemptWorkEnd = budget;
        if (this.bpSolve(attempt)) return true;
        if (this.bpSaved) return false;
        this.undo(this.rootMark0);
      }
    }
    return this.solveTail(budget);
  }

  solveTail(budget: number): boolean {
    const probeCap = Math.floor(budget * 0.3);
    this.probeStampRow.fill(-1); this.probeStampCol.fill(-1);
    for (let round = 0; round < 24 && this.work <= probeCap; round++) {
      const pr = this.probeRound(100000);
      if (pr === 0) return false;
      if (pr === -1) break;
      if (this.unk === 0) return this.verify();
      if (pr === 1) break;
    }
    if (this.unk === 0) return this.verify();
    const rootMark = this.trailLen;
    if (this.unk > 900) {
      const lsBudget = Math.floor((budget - this.work) * 0.25);
      if (process.env.NONO_DEBUG) console.error('phase LS start work', this.work, 't', Date.now() - START);
      if (this.localSearch(lsBudget)) return true;
      this.phase.set(this.lsBest);
      if (process.env.NONO_DEBUG) console.error('phase WS start work', this.work, 'bestCost', this.lsBestCost, 't', Date.now() - START);
      if (this.walksat(Math.floor((budget - this.work) * 0.5))) return true;
      this.phase.set(this.lsBest);
      if (process.env.NONO_DEBUG) console.error('phase SAT start work', this.work, 'bestCost', this.lsBestCost, 't', Date.now() - START);
      if (this.satSolveInc(400000)) return true;
      if (process.env.NONO_DEBUG) console.error('phase LNS start work', this.work, 't', Date.now() - START);
      if (this.lns(rootMark)) return true;
      if (process.env.NONO_DEBUG) console.error('phase DPLL start work', this.work, 't', Date.now() - START);
    }
    for (this.restartIdx = 0; ; this.restartIdx++) {
      this.nodes = 0;
      this.nodeLimit = lubySeq(this.restartIdx) * 400;
      const res = this.dfs2();
      if (res === 1) return true;
      if (res === 0) return false;
      if (res === -2) return false;
      this.undo(rootMark);
      if (this.work > this.budget) return false;
      if (this.work > this.workEnd) return false;
    }
  }
}

// CDCL SAT solver: watched literals (binary clauses on a dedicated list),
// 1UIP learning with clause minimisation, VSIDS with separate cell/aux heaps,
// LBD-based restarts plus a Luby backstop, phase saving.
// Literals: var*2 + (neg?1:0). Deterministic (ties by var index).
class Cdcl {
  nVars: number;
  clauses: number[][];       // clause store (learned appended)
  learnt: boolean[] = [];
  lbd: Int32Array;
  watches: number[][];       // per literal: clause indices watching it (watch on literal's negation list convention below)
  binW: number[][] = [];     // per literal p (true): [impliedLit, clauseIdx, ...] for binary clauses (¬p ∨ implied)
  assign: Int8Array;         // 0 unassigned, 1 true, -1 false (per var)
  level: Int32Array;
  reason: Int32Array;
  activity: Float64Array;
  phase: Int8Array;
  trail: number[] = [];
  trailLim: number[] = [];
  qhead = 0;
  varInc = 1;
  conflicts = 0;
  stats = { props: 0, watchVisits: 0, bumps: 0, decisions: 0 };
  heap: number[] = [];
  heapAux: number[] = [];
  heapPos: Int32Array;
  nCells = 0;
  seen: Uint8Array;
  learntCount = 0;
  unsat = false;
  restartBase = 2000;
  cellsOnly = false;
  varDecay = 1.05;
  minLen = 40;
  reduceAt = 20000;
  useTargetPhases = false;
  targetPhase: Int8Array | null = null;
  bestTrail = 0;
  levelStamp: Int32Array;
  clauseStamp: Int32Array;
  stampGen = 0;
  scratchStack: number[] = [];
  scratchVisited: number[] = [];

  constructor(nVars: number, clauses: number[][], nCells = 0) {
    this.nVars = nVars;
    this.nCells = nCells;
    this.clauses = clauses;
    this.lbd = new Int32Array(clauses.length + 100000);
    this.watches = Array.from({ length: nVars * 2 }, () => []);
    this.binW = Array.from({ length: nVars * 2 }, () => []);
    this.assign = new Int8Array(nVars);
    this.level = new Int32Array(nVars);
    this.reason = new Int32Array(nVars).fill(-1);
    this.activity = new Float64Array(nVars);
    this.phase = new Int8Array(nVars);
    this.heapPos = new Int32Array(nVars).fill(-1);
    this.seen = new Uint8Array(nVars);
    this.levelStamp = new Int32Array(nVars + 1024);
    this.clauseStamp = new Int32Array(nVars);
    for (let ci = 0; ci < clauses.length; ci++) {
      const c = clauses[ci]!;
      this.learnt.push(false);
      if (c.length === 2) {
        this.binW[c[0]! ^ 1]!.push(c[1]!, ci);
        this.binW[c[1]! ^ 1]!.push(c[0]!, ci);
      } else if (c.length > 2) {
        this.watches[c[0]! ^ 1]!.push(ci, c[1]!);
        this.watches[c[1]! ^ 1]!.push(ci, c[0]!);
      }
    }
    for (let v = 0; v < nVars; v++) this.heapPush(v);
  }

  value(v: number): boolean { return this.assign[v] === 1; }
  litVal(l: number): number { // 1 true, -1 false, 0 unassigned
    const a = this.assign[l >> 1]!;
    if (a === 0) return 0;
    return (a === 1) === ((l & 1) === 0) ? 1 : -1;
  }
  decisionLevel(): number { return this.trailLim.length; }

  heapLess(a: number, b: number): boolean {
    const d = this.activity[a]! - this.activity[b]!;
    return d !== 0 ? d > 0 : a < b;
  }
  heapPush(v: number) {
    const h = v < this.nCells ? this.heap : this.heapAux;
    this.heapPos[v] = h.length;
    h.push(v);
    this.heapUp(h, h.length - 1);
  }
  heapUp(h: number[], i: number) {
    const v = h[i]!;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!this.heapLess(v, h[p]!)) break;
      h[i] = h[p]!; this.heapPos[h[i]!] = i;
      i = p;
    }
    h[i] = v; this.heapPos[v] = i;
  }
  heapDown(h: number[], i: number) {
    const n = h.length;
    const v = h[i]!;
    for (;;) {
      let c = 2 * i + 1;
      if (c >= n) break;
      if (c + 1 < n && this.heapLess(h[c + 1]!, h[c]!)) c++;
      if (!this.heapLess(h[c]!, v)) break;
      h[i] = h[c]!; this.heapPos[h[i]!] = i;
      i = c;
    }
    h[i] = v; this.heapPos[v] = i;
  }
  heapPopMax(h: number[]): number {
    const top = h[0]!;
    const last = h.pop()!;
    this.heapPos[top] = -1;
    if (h.length > 0) { h[0] = last; this.heapPos[last] = 0; this.heapDown(h, 0); }
    return top;
  }
  bumpVar(v: number) {
    this.stats.bumps++;
    this.activity[v] += this.varInc;
    if (this.activity[v]! > 1e100) {
      for (let i = 0; i < this.nVars; i++) this.activity[i] *= 1e-100;
      this.varInc *= 1e-100;
    }
    const p = this.heapPos[v]!;
    if (p >= 0) this.heapUp(v < this.nCells ? this.heap : this.heapAux, p);
  }

  enqueue(l: number, reasonClause: number): boolean {
    const v = this.litVal(l);
    if (v !== 0) return v === 1;
    const varId = l >> 1;
    this.assign[varId] = (l & 1) === 0 ? 1 : -1;
    this.level[varId] = this.decisionLevel();
    this.reason[varId] = reasonClause;
    this.trail.push(l);
    return true;
  }

  propagate(): number { // returns conflict clause idx or -1
    const assign = this.assign;
    while (this.qhead < this.trail.length) {
      const p = this.trail[this.qhead++]!; // literal that became true
      this.stats.props++;
      // binary clauses (¬p ∨ q)
      const bw = this.binW[p]!;
      for (let i = 0; i < bw.length; i += 2) {
        const q = bw[i]!;
        const av = assign[q >> 1]!;
        const v = av === 0 ? 0 : ((av === 1) === ((q & 1) === 0) ? 1 : -1);
        if (v === 1) continue;
        const ci = bw[i + 1]!;
        const c = this.clauses[ci]!;
        if (c[0] !== q) { c[0] = q; c[1] = p ^ 1; }
        if (v === -1) {
          this.qhead = this.trail.length;
          return ci;
        }
        if (!this.enqueue(q, ci)) {
          this.qhead = this.trail.length;
          return ci;
        }
      }
      const ws = this.watches[p]!;
      let i = 0;
      while (i < ws.length) {
        this.stats.watchVisits++;
        const ci = ws[i]!;
        const blocker = ws[i + 1]!;
        const bv = assign[blocker >> 1]!;
        if (bv !== 0 && (bv === 1) === ((blocker & 1) === 0)) { i += 2; continue; }
        const c = this.clauses[ci]!;
        if (c[0] === (p ^ 1)) { c[0] = c[1]!; c[1] = p ^ 1; }
        const first = c[0]!;
        ws[i + 1] = first;
        const fv = assign[first >> 1]!;
        if (fv !== 0 && (fv === 1) === ((first & 1) === 0)) { i += 2; continue; }
        let found = false;
        for (let k = 2; k < c.length; k++) {
          const lk = c[k]!;
          const kv = assign[lk >> 1]!;
          if (kv === 0 || (kv === 1) === ((lk & 1) === 0)) {
            const tmp = c[1]!; c[1] = lk; c[k] = tmp;
            this.watches[lk ^ 1]!.push(ci, first);
            found = true;
            break;
          }
        }
        if (found) {
          ws[i] = ws[ws.length - 2]!;
          ws[i + 1] = ws[ws.length - 1]!;
          ws.length -= 2;
          continue;
        }
        i += 2;
        if (fv !== 0) { // first is false
          this.qhead = this.trail.length;
          return ci;
        }
        if (!this.enqueue(first, ci)) {
          this.qhead = this.trail.length;
          return ci;
        }
      }
    }
    return -1;
  }

  cancelUntil(level: number) {
    if (this.decisionLevel() <= level) return;
    const target = this.trailLim[level]!;
    for (let i = this.trail.length - 1; i >= target; i--) {
      const l = this.trail[i]!;
      const v = l >> 1;
      this.phase[v] = this.assign[v] === 1 ? 1 : 0;
      this.assign[v] = 0;
      this.reason[v] = -1;
      if (this.heapPos[v] === -1) this.heapPush(v);
    }
    this.trail.length = target;
    this.qhead = target;
    this.trailLim.length = level;
  }

  analyze(confl: number): { learnt: number[]; backLevel: number; lbd: number } {
    const learnt: number[] = [0];
    let pathC = 0;
    let p = -1;
    let idx = this.trail.length - 1;
    let lbdCount = 0;
    const gen = ++this.stampGen;
    let ci = confl;
    do {
      const c = this.clauses[ci]!;
      for (let j = p === -1 ? 0 : 1; j < c.length; j++) {
        const q = c[j]!;
        const v = q >> 1;
        if (!this.seen[v] && this.level[v]! > 0) {
          this.bumpVar(v);
          this.seen[v] = 1;
          if (this.level[v]! >= this.decisionLevel()) pathC++;
          else {
            learnt.push(q);
            const lv = this.level[v]!;
            if (this.levelStamp[lv] !== gen) { this.levelStamp[lv] = gen; lbdCount++; }
          }
        }
      }
      while (idx >= 0 && !this.seen[this.trail[idx]! >> 1]) idx--;
      p = this.trail[idx]!;
      idx--;
      this.seen[p >> 1] = 0;
      pathC--;
      ci = this.reason[p >> 1]!;
    } while (pathC > 0);
    learnt[0] = p ^ 1;
    for (let j = 1; j < learnt.length; j++) this.seen[learnt[j]! >> 1] = 0;
    // clause minimization (self-subsuming): drop literals whose reasons are covered by the clause
    if (learnt.length > 2 && learnt.length <= this.minLen) {
      const cgen = ++this.stampGen;
      for (let j = 1; j < learnt.length; j++) this.clauseStamp[learnt[j]! >> 1] = cgen;
      const minimized: number[] = [learnt[0]!];
      for (let j = 1; j < learnt.length; j++) {
        const l = learnt[j]!;
        if (!this.litRedundant(l, cgen)) minimized.push(l);
      }
      learnt.length = 0;
      for (const l of minimized) learnt.push(l);
    }
    let backLevel = 0;
    if (learnt.length > 1) {
      let maxI = 1;
      for (let j = 2; j < learnt.length; j++) if (this.level[learnt[j]! >> 1]! > this.level[learnt[maxI]! >> 1]!) maxI = j;
      const tmp = learnt[1]!; learnt[1] = learnt[maxI]!; learnt[maxI] = tmp;
      backLevel = this.level[learnt[1]! >> 1]!;
    }
    return { learnt, backLevel, lbd: lbdCount + 1 };
  }

  litRedundant(l: number, cgen: number): boolean {
    // literal l (false under trail) is redundant if its reason clause's other literals are
    // all in the learnt clause or themselves redundant (bounded search via seen stamps)
    const stack = this.scratchStack;
    const visited = this.scratchVisited;
    stack.length = 0;
    visited.length = 0;
    stack.push(l);
    while (stack.length > 0) {
      const q = stack.pop()!;
      const v = q >> 1;
      const rc = this.reason[v]!;
      if (rc < 0) { for (const u of visited) this.seen[u] = 0; return false; }
      const c = this.clauses[rc]!;
      for (let j = 1; j < c.length; j++) {
        const lit2 = c[j]!;
        const v2 = lit2 >> 1;
        if (this.seen[v2]) continue;
        if (this.level[v2] === 0) continue;
        if (this.clauseStamp[v2] === cgen) continue;
        this.seen[v2] = 1;
        visited.push(v2);
        stack.push(lit2);
        if (visited.length > 200) { for (const u of visited) this.seen[u] = 0; return false; }
      }
    }
    for (const u of visited) this.seen[u] = 0;
    return true;
  }

  pickVar(): number {
    if (this.cellsOnly) {
      while (this.heap.length > 0 && this.assign[this.heap[0]!] !== 0) this.heapPopMax(this.heap);
      return this.heap.length > 0 ? this.heapPopMax(this.heap) : -1;
    }
    // merged: highest activity among cell-heap top and aux-heap top (VSIDS decides)
    let best = -1;
    while (this.heap.length > 0 && this.assign[this.heap[0]!] !== 0) this.heapPopMax(this.heap);
    while (this.heapAux.length > 0 && this.assign[this.heapAux[0]!] !== 0) this.heapPopMax(this.heapAux);
    const a = this.heap.length > 0 ? this.heap[0]! : -1;
    const b = this.heapAux.length > 0 ? this.heapAux[0]! : -1;
    if (a >= 0 && b >= 0) best = this.heapLess(a, b) ? this.heapPopMax(this.heap) : this.heapPopMax(this.heapAux);
    else if (a >= 0) best = this.heapPopMax(this.heap);
    else if (b >= 0) best = this.heapPopMax(this.heapAux);
    return best;
  }

  reduceDb() {
    // remove half of learnt clauses with worst LBD (keep LBD<=2 and reasons of current trail)
    const cand: number[] = [];
    for (let ci = 0; ci < this.clauses.length; ci++) if (this.learnt[ci]) cand.push(ci);
    cand.sort((a, b) => this.lbd[b]! - this.lbd[a]!);
    const remove = new Set(cand.slice(0, cand.length >> 1).filter(ci => this.lbd[ci]! > 2));
    if (remove.size === 0) return;
    const inTrailReason = new Set<number>();
    for (const l of this.trail) { const r = this.reason[l >> 1]!; if (r >= 0) inTrailReason.add(r); }
    for (const ci of remove) if (inTrailReason.has(ci)) remove.delete(ci);
    for (let l = 0; l < this.watches.length; l++) {
      const ws = this.watches[l]!;
      let w = 0;
      for (let i = 0; i < ws.length; i += 2) if (!remove.has(ws[i]!)) { ws[w] = ws[i]!; ws[w + 1] = ws[i + 1]!; w += 2; }
      ws.length = w;
    }
    for (let l = 0; l < this.binW.length; l++) {
      const bw = this.binW[l]!;
      let w = 0;
      for (let i = 0; i < bw.length; i += 2) if (!remove.has(bw[i + 1]!)) { bw[w] = bw[i]!; bw[w + 1] = bw[i + 1]!; w += 2; }
      bw.length = w;
    }
    for (const ci of remove) { this.clauses[ci] = []; this.learnt[ci] = false; }
    this.learntCount -= remove.size;
  }

  solve(maxConflicts: number, timeUp: () => boolean): boolean {
    // unit clauses
    for (let ci = 0; ci < this.clauses.length; ci++) {
      const c = this.clauses[ci]!;
      if (c.length === 1) {
        if (!this.enqueue(c[0]!, ci)) return false;
      } else if (c.length === 0) return false;
    }
    let confl = this.propagate();
    if (confl !== -1) { this.unsat = true; return false; }
    return this.search(maxConflicts, timeUp, []);
  }

  // Incremental solve under assumptions (learnt clauses/activities persist across calls).
  // Returns false with this.unsat=true iff the encoding is UNSAT under the assumptions;
  // false with unsat=false iff the conflict budget ran out.
  initUnits(): boolean {
    for (let ci = 0; ci < this.clauses.length; ci++) {
      const c = this.clauses[ci]!;
      if (c.length === 1) {
        if (!this.enqueue(c[0]!, ci)) { this.unsat = true; return false; }
      } else if (c.length === 0) { this.unsat = true; return false; }
    }
    const confl = this.propagate();
    if (confl !== -1) { this.unsat = true; return false; }
    return true;
  }

  solveInc(budget: number, assumptions: number[]): boolean {
    this.unsat = false;
    this.cancelUntil(0);
    const confl = this.propagate();
    if (confl !== -1) { this.unsat = true; return false; }
    return this.search(this.conflicts + budget, () => false, assumptions);
  }

  search(maxConflicts: number, timeUp: () => boolean, assumptions: number[]): boolean {
    let confl = -1;
    let restartIdx = 0;
    let conflictsAtRestart = 0;
    let lbdSumGlobal = 0, lbdCountGlobal = 0;
    const lbdRing = new Int32Array(100);
    let lbdRingPos = 0, lbdRingCount = 0, lbdRingSum = 0;
    for (;;) {
      confl = this.propagate();
      if (confl !== -1) {
        this.conflicts++;
        if (this.decisionLevel() === 0) { this.unsat = true; return false; }
        const { learnt, backLevel, lbd } = this.analyze(confl);
        this.cancelUntil(backLevel);
        const ci = this.clauses.length;
        this.clauses.push(learnt);
        this.learnt.push(true);
        this.lbd[ci] = lbd;
        this.learntCount++;
        if (learnt.length === 2) {
          this.binW[learnt[0]! ^ 1]!.push(learnt[1]!, ci);
          this.binW[learnt[1]! ^ 1]!.push(learnt[0]!, ci);
        } else if (learnt.length > 2) {
          this.watches[learnt[0]! ^ 1]!.push(ci, learnt[1]!);
          this.watches[learnt[1]! ^ 1]!.push(ci, learnt[0]!);
        }
        this.enqueue(learnt[0]!, ci);
        this.varInc *= this.varDecay;
        lbdSumGlobal += lbd; lbdCountGlobal++;
        if (lbdRingCount < 100) { lbdRing[lbdRingPos] = lbd; lbdRingSum += lbd; lbdRingCount++; }
        else { lbdRingSum += lbd - lbdRing[lbdRingPos]!; lbdRing[lbdRingPos] = lbd; }
        lbdRingPos = (lbdRingPos + 1) % 100;
        const sinceRestart = this.conflicts - conflictsAtRestart;
        let doRestart = false;
        if (sinceRestart >= 100 && lbdRingCount >= 100) {
          const avgRecent = lbdRingSum / 100;
          const avgGlobal = lbdSumGlobal / lbdCountGlobal;
          if (avgRecent > avgGlobal * 1.15) doRestart = true;
        }
        if (sinceRestart >= lubySeq(restartIdx) * this.restartBase) doRestart = true;
        if (doRestart) {
          this.cancelUntil(0);
          if (this.useTargetPhases && this.targetPhase) this.phase.set(this.targetPhase);
          restartIdx++;
          conflictsAtRestart = this.conflicts;
          lbdRingPos = 0; lbdRingCount = 0; lbdRingSum = 0;
          if (this.learntCount > this.reduceAt) this.reduceDb();
        }
        if (this.conflicts >= maxConflicts) return false;
        if ((this.conflicts & 1023) === 0 && timeUp()) return false;
      } else {
        if (this.useTargetPhases && this.trail.length > this.bestTrail) {
          this.bestTrail = this.trail.length;
          if (!this.targetPhase) this.targetPhase = new Int8Array(this.nVars);
          for (const l of this.trail) this.targetPhase[l >> 1] = this.assign[l >> 1] === 1 ? 1 : 0;
        }
        const dl = this.decisionLevel();
        if (dl < assumptions.length) {
          const litA = assumptions[dl]!;
          const val = this.litVal(litA);
          if (val === -1) { this.unsat = true; return false; }
          this.trailLim.push(this.trail.length);
          if (val === 0) this.enqueue(litA, -1);
          continue;
        }
        const v = this.pickVar();
        if (v === -1) return true;
        this.trailLim.push(this.trail.length);
        this.enqueue(v * 2 + (this.phase[v] === 1 ? 0 : 1), -1);
      }
    }
  }
}

// Work budgets per size band, calibrated on the build VM (~360-540k work/s):
// the total cap targets a ~40s worst batch inside the 60s grading wall, with
// margin for a slower machine. Phase 1 gives each puzzle a band cap; phase 2
// redistributes whatever the total cap has left to the unsolved puzzles.
function bandOf(area: number): number { return area <= 900 ? 0 : area <= 2500 ? 1 : 2; }
const PHASE1 = [150000, 5000000, 7000000];
const PHASE1_TOTAL = 26000000;
const TOTAL_WORK_CAP = 36000000;

function solveAll(puzzles: Puzzle[]): { grids: Int8Array[]; solved: boolean[] } {
  const solvers = puzzles.map(p => new Solver(p));
  // easy bands first (cheap guaranteed points), hard band with the remaining budget
  const order = puzzles.map((p, i) => i).sort((a, b) => puzzles[a]!.W * puzzles[a]!.H - puzzles[b]!.W * puzzles[b]!.H || a - b);
  const solved = new Array(puzzles.length).fill(false);
  // Deterministic work budgets throughout; no clock is consulted.
  let totalWork = 0;
  const runOne = (i: number, cap: number, resume = false) => {
    const s = solvers[i]!;
    if (resume && s.bpSaved) {
      solved[i] = s.solveResume(cap);
    } else {
      s.undo(0); s.work = 0;
      s.workEnd = cap;
      solved[i] = s.solve(cap);
    }
    totalWork += s.work;
  };
  for (const i of order) {
    if (totalWork > PHASE1_TOTAL) break;
    runOne(i, PHASE1[bandOf(puzzles[i]!.W * puzzles[i]!.H)]!);
  }
  const rest = order.filter(i => !solved[i]);
  // phase 2a: easy/mid bands first, caps grow beyond phase-1 caps with the remainder
  const restEasy = rest.filter(i => bandOf(puzzles[i]!.W * puzzles[i]!.H) < 2);
  for (let ei = 0; ei < restEasy.length; ei++) {
    const i = restEasy[ei]!;
    const remaining = TOTAL_WORK_CAP - totalWork;
    if (remaining < 300000) break;
    const grow = Math.floor(remaining / (restEasy.length - ei + 2));
    runOne(i, Math.min(8000000, PHASE1[bandOf(puzzles[i]!.W * puzzles[i]!.H)]! + grow), true);
  }
  // phase 2b: hard band splits the remainder. Fresh puzzles (never ran / no saved state)
  // go first by ascending area: they often solve cheaply via DPLL endgames, while a
  // SAT-bound resumable puzzle can absorb any amount of budget without converting.
  const restHard = rest.filter(i => !solved[i] && bandOf(puzzles[i]!.W * puzzles[i]!.H) === 2)
    .sort((a, b) => {
      const sa = solvers[a]!, sb = solvers[b]!;
      const fa = sa.bpSaved ? 1 : 0, fb = sb.bpSaved ? 1 : 0;
      if (fa !== fb) return fa - fb;
      if (fa === 0) return puzzles[a]!.W * puzzles[a]!.H - puzzles[b]!.W * puzzles[b]!.H || a - b;
      return (sa.bpStats.unkAfterProbe ?? 99999) - (sb.bpStats.unkAfterProbe ?? 99999) || a - b;
    });
  // Per-puzzle share of the remaining cap: at least an equal split, front-loaded
  // toward a full phase-1-sized attempt while still reserving 3M work for each
  // puzzle still waiting, and never more than 16M for a single puzzle.
  const hardShare = (remaining: number, left: number): number => {
    const shareEq = Math.floor(remaining / left);
    return Math.min(16000000, Math.max(shareEq, Math.min(7000000, remaining - 3000000 * (left - 1))));
  };
  for (let ri = 0; ri < restHard.length; ri++) {
    const remaining = TOTAL_WORK_CAP - totalWork;
    if (remaining < 600000) break;
    runOne(restHard[ri]!, hardShare(remaining, restHard.length - ri), true);
  }
  return { grids: solvers.map(s => s.grid), solved };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const rows: string[] = [];
  for (let y = 0; y < p.H; y++) {
    let s = '';
    for (let x = 0; x < p.W; x++) s += grid[y * p.W + x] === FIL ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const invokedDirectly = process.argv[1] !== undefined && import.meta.url === new URL('file://' + process.argv[1]).href;
if (invokedDirectly) {
  const ids = readdirSync(I).sort();
  const puzzles = ids.map(id => readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')));
  const { grids, solved } = solveAll(puzzles);
  ids.forEach((id, i) => {
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puzzles[i]!, grids[i]!));
  });
  if (process.env.NONO_DEBUG) console.error('solved:', solved.map(s => s ? 1 : 0).join(''));
  if (process.env.NONO_CPUTIME) { const cu = process.cpuUsage(); console.error('CPUTIME', cu.user + cu.system); }
}
export { Solver, readPuzzle, solveAll, gridText };
