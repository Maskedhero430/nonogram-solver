// Nonogram solver v3: DP line propagation + one-round DP-count marginals
// (cell branching, most-confident first) + probing in the endgame.
// Deterministic: no clock, no environment, no randomness. Budgets are
// node/trial counts only. Node 22, built-ins only, erasable TS syntax.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0;
const F = 1;
const E = 2;

// ---------- scratch (single-threaded; reused across calls) ----------
const MAXL = 70;
const fwdS = new Uint8Array(72 * 71);
const bwdS = new Uint8Array(72 * 72);
const emptyS = new Int32Array(MAXL + 1);
const filledS = new Int32Array(MAXL + 1);
const canEmptyS = new Uint8Array(MAXL);
const fillMarkS = new Int32Array(MAXL + 1);
const rowBufS = new Int8Array(MAXL);
const rowOutS = new Int8Array(MAXL);
const colBufS = new Int8Array(MAXL);
const colOutS = new Int8Array(MAXL);
// float DP counting scratch for marginals
const fF = new Float64Array(72 * 71);
const fB = new Float64Array(72 * 72);
const fFill = new Float64Array(MAXL);
const mPrefF = new Float64Array(MAXL + 1);
const mPrefE = new Float64Array(MAXL + 1);

// ---------- line solver (DP over placements) ----------
function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  fwdS.fill(0);
  bwdS.fill(0);
  emptyS[0] = 0;
  filledS[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyS[i + 1] = emptyS[i]! + (line[i] === E ? 1 : 0);
    filledS[i + 1] = filledS[i]! + (line[i] === F ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyS[b]! - emptyS[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filledS[b]! - filledS[a]! === 0;
  const fwd = fwdS;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * 71;
    const prev = (j - 1) * 71;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== F;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== F && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * 71 + L] !== 1) return false;
  const bwd = bwdS;
  for (let i = 0; i <= L; i++) bwd[k * 72 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * 72;
    const next = (j + 1) * 72;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== F && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * 72 + e] === 1;
        else ok = e < L && line[e] !== F && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    canEmptyS[c] = 0;
    if (line[c] === F) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * 71 + c] === 1 && bwd[j * 72 + c + 1] === 1) {
        canEmptyS[c] = 1;
        break;
      }
    }
  }
  for (let i = 0; i <= L; i++) fillMarkS[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== F && fwd[j * 71 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * 72 + e] === 1 : e < L && line[e] !== F && bwd[(j + 1) * 72 + e + 1] === 1;
      if (!right) continue;
      fillMarkS[s] = fillMarkS[s]! + 1;
      fillMarkS[e] = fillMarkS[e]! - 1;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMarkS[c]!;
    const f = run > 0;
    const e = canEmptyS[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? U : f ? F : E;
  }
  return true;
}

// Per-cell fill probability of a line, from DP placement counts.
// Writes probabilities into out (length L). Returns false if no placement fits.
function lineMarginals(line: Int8Array, clue: number[], out: Float64Array): boolean {
  const L = line.length;
  const k = clue.length;
  fF.fill(0);
  fB.fill(0);
  mPrefF[0] = 0;
  mPrefE[0] = 0;
  for (let i = 0; i < L; i++) {
    mPrefF[i + 1] = mPrefF[i]! + (line[i] === F ? 1 : 0);
    mPrefE[i + 1] = mPrefE[i]! + (line[i] === E ? 1 : 0);
  }
  const noF = (a: number, b: number): boolean => mPrefF[b]! - mPrefF[a]! === 0;
  const noE = (a: number, b: number): boolean => mPrefE[b]! - mPrefE[a]! === 0;
  const fwd = fF;
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * 71;
    const prev = (j - 1) * 71;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== F ? fwd[base + i - 1]! : 0;
      const s = i - len;
      if (s >= 0 && noE(s, i)) {
        if (j === 1) v += fwd[s]!;
        else if (s >= 1 && line[s - 1] !== F) v += fwd[prev + s - 1]!;
      }
      fwd[base + i] = v;
    }
  }
  const total = fwd[k * 71 + L]!;
  if (total === 0) return false;
  const bwd = fB;
  for (let i = 0; i <= L; i++) bwd[k * 72 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * 72;
    const next = (j + 1) * 72;
    for (let i = L - 1; i >= 0; i--) {
      let v = line[i] !== F ? bwd[base + i + 1]! : 0;
      const e = i + len;
      if (e <= L && noE(i, e)) {
        if (j === k - 1) v += bwd[k * 72 + e]!;
        else if (e < L && line[e] !== F) v += bwd[next + e + 1]!;
      }
      bwd[base + i] = v;
    }
  }
  for (let c = 0; c < L; c++) fFill[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? fwd[s]! : s >= 1 && line[s - 1] !== F ? fwd[j * 71 + s - 1]! : 0;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * 72 + e]! : e < L && line[e] !== F ? bwd[(j + 1) * 72 + e + 1]! : 0;
      if (!right) continue;
      const w = left * right;
      for (let c = s; c < e; c++) fFill[c] = fFill[c]! + w;
    }
  }
  for (let c = 0; c < L; c++) out[c] = fFill[c]! / total;
  return true;
}

// ---------- puzzle ----------
interface Puzzle {
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + H).map(clue);
  const cols = lines.slice(1 + H, 1 + H + W).map(clue);
  return { W: W!, H: H!, rows, cols };
}

function verify(p: Puzzle, g: Int8Array): boolean {
  const clueOf = (cells: number[]): number[] => {
    const out: number[] = [];
    let r = 0;
    for (const c of cells) {
      if (c === F) r++;
      else if (r > 0) {
        out.push(r);
        r = 0;
      }
    }
    if (r > 0) out.push(r);
    return out;
  };
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.H; y++) {
    const row: number[] = [];
    for (let x = 0; x < p.W; x++) row.push(g[y * p.W + x]!);
    if (!same(clueOf(row), p.rows[y]!)) return false;
  }
  for (let x = 0; x < p.W; x++) {
    const col: number[] = [];
    for (let y = 0; y < p.H; y++) col.push(g[y * p.W + x]!);
    if (!same(clueOf(col), p.cols[x]!)) return false;
  }
  return true;
}

function propagate(p: Puzzle, g: Int8Array, dr: Uint8Array | null, dc: Uint8Array | null): number {
  const { W, H, rows, cols } = p;
  const rowDirty = dr ?? new Uint8Array(H).fill(1);
  const colDirty = dc ?? new Uint8Array(W).fill(1);
  const rowBuf = rowBufS;
  const rowOut = rowOutS;
  const colBuf = colBufS;
  const colOut = colOutS;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = g[y * W + x]!;
        if (rowBuf[x] === U) unk++;
      }
      if (unk === 0) continue;
      if (!solveLine(rowBuf.subarray(0, W), rows[y]!, rowOut.subarray(0, W))) return 2;
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          g[y * W + x] = rowOut[x]!;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = g[y * W + x]!;
        if (colBuf[y] === U) unk++;
      }
      if (unk === 0) continue;
      if (!solveLine(colBuf.subarray(0, H), cols[x]!, colOut.subarray(0, H))) return 2;
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          g[y * W + x] = colOut[y]!;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < g.length; i++) if (g[i] === U) return 1;
  return verify(p, g) ? 0 : 2;
}

// ---------- probing (endgame only) ----------
function trial(p: Puzzle, g: Int8Array, cell: number, v: number): { status: number; grid: Int8Array } {
  const g2 = g.slice();
  g2[cell] = v;
  const dr = new Uint8Array(p.H);
  const dc = new Uint8Array(p.W);
  dr[(cell / p.W) | 0] = 1;
  dc[cell % p.W] = 1;
  const st = propagate(p, g2, dr, dc);
  return { status: st, grid: g2 };
}

let trials = 0;
let trialBudget = 0;

function probe(p: Puzzle, g: Int8Array): number {
  let st = propagate(p, g, null, null);
  if (st !== 1) return st;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < g.length; cell++) {
      if (g[cell] !== U) continue;
      if (trials >= trialBudget) return 1;
      const a = trial(p, g, cell, F);
      trials++;
      if (a.status === 0) {
        g.set(a.grid);
        return 0;
      }
      if (trials >= trialBudget) return 1;
      const b = trial(p, g, cell, E);
      trials++;
      if (b.status === 0) {
        g.set(b.grid);
        return 0;
      }
      if (a.status === 2 && b.status === 2) return 2;
      let changed = false;
      if (a.status === 2) {
        g.set(b.grid);
        changed = true;
      } else if (b.status === 2) {
        g.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < g.length; i++) {
          if (g[i] === U && a.grid[i] !== U && a.grid[i] === b.grid[i]) {
            g[i] = a.grid[i]!;
            changed = true;
          }
        }
        if (changed) {
          st = propagate(p, g, null, null);
          if (st !== 1) return st;
        }
      }
      if (changed) moved = true;
    }
  }
  return 1;
}

// ---------- marginal-guided branching ----------
const margRow = new Float64Array(MAXL * MAXL);
const margCol = new Float64Array(MAXL * MAXL);
const lineTmp = new Int8Array(MAXL);
const probTmp = new Float64Array(MAXL);

function pickCell(p: Puzzle, g: Int8Array): { cell: number; val: number } {
  const { W, H } = p;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) lineTmp[x] = g[y * W + x]!;
    if (!lineMarginals(lineTmp.subarray(0, W), p.rows[y]!, probTmp.subarray(0, W))) return { cell: -1, val: F };
    for (let x = 0; x < W; x++) margRow[y * W + x] = probTmp[x]!;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) lineTmp[y] = g[y * W + x]!;
    if (!lineMarginals(lineTmp.subarray(0, H), p.cols[x]!, probTmp.subarray(0, H))) return { cell: -1, val: F };
    for (let y = 0; y < H; y++) margCol[y * W + x] = probTmp[y]!;
  }
  let bestCell = -1;
  let bestConf = -1;
  let bestVal = F;
  for (let i = 0; i < g.length; i++) {
    if (g[i] !== U) continue;
    const a = margRow[i]!;
    const b = margCol[i]!;
    const aa = a < 1e-9 ? 1e-9 : a > 1 - 1e-9 ? 1 - 1e-9 : a;
    const bb = b < 1e-9 ? 1e-9 : b > 1 - 1e-9 ? 1 - 1e-9 : b;
    const num = aa * bb;
    const pp = num / (num + (1 - aa) * (1 - bb));
    const conf = pp > 0.5 ? pp - 0.5 : 0.5 - pp;
    if (conf > bestConf) {
      bestConf = conf;
      bestCell = i;
      bestVal = pp >= 0.5 ? F : E;
    }
  }
  return { cell: bestCell, val: bestVal };
}

// Cheap branching: first unknown cell of the line with fewest unknowns;
// value from that single line's marginal (one DP call).
function pickCellCheap(p: Puzzle, g: Int8Array): { cell: number; val: number } {
  const { W, H } = p;
  let bestCell = -1;
  let bestCount = Infinity;
  let bestIsRow = true;
  let bestIdx = 0;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) if (g[y * W + x] === U) {
      n++;
      if (first < 0) first = x;
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      bestCell = y * W + first;
      bestIsRow = true;
      bestIdx = y;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) if (g[y * W + x] === U) {
      n++;
      if (first < 0) first = y;
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      bestCell = first * W + x;
      bestIsRow = false;
      bestIdx = x;
    }
  }
  if (bestCell < 0) return { cell: -1, val: F };
  const pos = bestIsRow ? bestCell % W : (bestCell / W) | 0;
  const len = bestIsRow ? W : H;
  const clue = bestIsRow ? p.rows[bestIdx]! : p.cols[bestIdx]!;
  for (let i = 0; i < len; i++) lineTmp[i] = bestIsRow ? g[bestIdx * W + i]! : g[i * W + bestIdx]!;
  let val = F;
  if (lineMarginals(lineTmp.subarray(0, len), clue, probTmp.subarray(0, len))) {
    val = probTmp[pos]! >= 0.5 ? F : E;
  }
  return { cell: bestCell, val };
}

// ---------- DFS ----------
let nodes = 0;
let aborted = false;
const NODE_LIMIT = 3000;
const TRIAL_BUDGET = 300000;

function dfs(p: Puzzle, g: Int8Array, depth: number, changed: number): Int8Array | null {
  if (aborted) return null;
  nodes++;
  if (nodes > NODE_LIMIT) {
    aborted = true;
    return null;
  }
  let st: number;
  if (changed < 0) {
    st = propagate(p, g, null, null);
  } else {
    const dr = new Uint8Array(p.H);
    const dc = new Uint8Array(p.W);
    dr[(changed / p.W) | 0] = 1;
    dc[changed % p.W] = 1;
    st = propagate(p, g, dr, dc);
  }
  if (st === 2) return null;
  if (st === 0) return g;
  let unk = 0;
  for (let i = 0; i < g.length; i++) if (g[i] === U) unk++;
  if (depth === 0 || unk <= 600) {
    st = probe(p, g);
    if (st === 2) return null;
    if (st === 0) return g;
    unk = 0;
    for (let i = 0; i < g.length; i++) if (g[i] === U) unk++;
  }
  const pick = unk <= 1500 ? pickCell(p, g) : pickCellCheap(p, g);
  const { cell, val } = pick;
  if (cell < 0) return null;
  for (const v of [val, val === F ? E : F]) {
    const g2 = g.slice();
    g2[cell] = v;
    const r = dfs(p, g2, depth + 1, cell);
    if (r !== null) return r;
    if (aborted) return null;
  }
  return null;
}

function solvePuzzle(p: Puzzle): Int8Array {
  nodes = 0;
  aborted = false;
  trials = 0;
  trialBudget = TRIAL_BUDGET;
  const g0 = new Int8Array(p.W * p.H);
  const sol = dfs(p, g0, 0, -1);
  if (sol !== null) return sol;
  const g = new Int8Array(p.W * p.H);
  propagate(p, g, null, null);
  return g;
}

// ---------- driver ----------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const sol = solvePuzzle(p);
  const lines: string[] = [];
  for (let y = 0; y < p.H; y++) {
    let row = '';
    for (let x = 0; x < p.W; x++) row += sol[y * p.W + x] === F ? '#' : '.';
    lines.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
}
