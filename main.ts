// Nonogram solver VARIANT 1 (Proposal 1): Loopy BP + Violated-Line LNS + FP1 probe
// + guided DFS. Built from submission/main.ts in my own session; do NOT submit
// directly — this is a test variant. Deterministic: every budget is counted in work units (line solves);
// the clock is never read and no randomness is used, so two runs write identical
// bytes.
//   node main.ts            (reads /input, writes /output)
//   MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the directories (local runs).
//   NG_DEBUG=1 prints per-puzzle work/time to stderr (never affects solutions).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Puzzle = { w: number; h: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { w, h, rows: lines.slice(1, 1 + h).map(clue), cols: lines.slice(1 + h, 1 + h + w).map(clue) };
}

/** Scratch buffers for the line DP, sized to the puzzle's longest line / most blocks. */
type WS = {
  emp: Int32Array; fil: Int32Array;
  fwd: Uint8Array; bwd: Uint8Array;
  canE: Uint8Array; fill: Int32Array;
  rowBuf: Int8Array; rowOut: Int8Array; colBuf: Int8Array; colOut: Int8Array;
  pref: Float64Array; fwdF: Float64Array; bwdF: Float64Array; fillLog: Float64Array;
  lineBuf: Int8Array; llrBuf: Float64Array; outLlr: Float64Array; outForced: Int8Array;
};

function makeWS(maxL: number, maxK: number): WS {
  return {
    emp: new Int32Array(maxL + 1),
    fil: new Int32Array(maxL + 1),
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
    canE: new Uint8Array(maxL),
    fill: new Int32Array(maxL + 1),
    rowBuf: new Int8Array(maxL),
    rowOut: new Int8Array(maxL),
    colBuf: new Int8Array(maxL),
    colOut: new Int8Array(maxL),
    pref: new Float64Array(maxL + 1),
    fwdF: new Float64Array((maxK + 1) * (maxL + 1)),
    bwdF: new Float64Array((maxK + 1) * (maxL + 2)),
    fillLog: new Float64Array(maxL),
    lineBuf: new Int8Array(maxL),
    llrBuf: new Float64Array(maxL),
    outLlr: new Float64Array(maxL),
    outForced: new Int8Array(maxL),
  };
}

/**
 * Solve one line exactly: `line` holds 0/1/2 (unknown/filled/empty) against `clue`.
 * Writes every cell all consistent arrangements agree on into `out` (unknown where
 * they disagree). Returns false when no arrangement fits (contradiction).
 * Forward/backward DP over block placements; O(k * L).
 */
function solveLine(ws: WS, line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  const { emp, fil, fwd, bwd, canE, fill } = ws;
  emp[0] = 0;
  fil[0] = 0;
  for (let i = 0; i < L; i++) {
    emp[i + 1] = emp[i] + (line[i] === EMPTY ? 1 : 0);
    fil[i + 1] = fil[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmp = (a: number, b: number): boolean => emp[b] - emp[a] === 0;
  const noFil = (a: number, b: number): boolean => fil[b] - fil[a] === 0;
  const W1 = L + 1;
  const W2 = L + 2;
  fwd.fill(0, 0, (k + 1) * W1);
  bwd.fill(0, 0, (k + 1) * W2);
  // fwd[j*W1+i]: first j blocks fit in the first i cells.
  for (let i = 0; i <= L; i++) fwd[i] = noFil(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmp(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  // bwd[j*W2+i]: blocks j..k-1 fit in cells [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFil(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmp(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  // canEmpty[c]: some arrangement leaves cell c empty.
  for (let c = 0; c < L; c++) {
    canE[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canE[c] = 1;
        break;
      }
    }
  }
  // fill[s]++/fill[e]-- over every feasible placement of every block: a cell
  // covered by at least one placement is filled in some arrangement.
  for (let i = 0; i <= L; i++) fill[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmp(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fill[s]++;
      fill[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fill[c];
    const f = run > 0;
    const e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

type Work = { n: number; budget: number; over: boolean };

/** Does a line (read from `grid` at offset/stride) match `clue` exactly? */
function lineMatches(grid: Int8Array, off: number, stride: number, len: number, clue: number[]): boolean {
  let bi = 0;
  let runLen = 0;
  for (let i = 0; i < len; i++) {
    const v = grid[off + i * stride];
    if (v === FILLED) {
      runLen++;
    } else if (runLen > 0) {
      if (bi >= clue.length || clue[bi] !== runLen) return false;
      bi++;
      runLen = 0;
    }
  }
  if (runLen > 0) {
    if (bi >= clue.length || clue[bi] !== runLen) return false;
    bi++;
  }
  return bi === clue.length;
}

function verify(puz: Puzzle, grid: Int8Array): boolean {
  const { w: W, h: H } = puz;
  for (let y = 0; y < H; y++) if (!lineMatches(grid, y * W, 1, W, puz.rows[y])) return false;
  for (let x = 0; x < W; x++) if (!lineMatches(grid, x, W, H, puz.cols[x])) return false;
  return true;
}

/**
 * Line solving to a fixed point on `grid` (changed in place). Returns
 * 'solved' | 'stuck' | 'contradiction'. Counts each line solve in work.n and
 * stops (as 'stuck', with work.over set) when work.n passes work.budget.
 * When seedRow/seedCol are given (>= 0), only that row and column start dirty
 * (a trial changed one cell); otherwise every line starts dirty.
 */
function propagate(
  puz: Puzzle,
  grid: Int8Array,
  ws: WS,
  work: Work,
  seedRow = -1,
  seedCol = -1,
): string {
  const { w: W, h: H } = puz;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  if (seedRow < 0) {
    rowDirty.fill(1);
    colDirty.fill(1);
  } else {
    rowDirty[seedRow] = 1;
    colDirty[seedCol] = 1;
  }
  const { rowBuf, rowOut, colBuf, colOut } = ws;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unk++;
      }
      if (unk === 0) {
        if (!lineMatches(grid, y * W, 1, W, puz.rows[y])) return 'contradiction';
        continue;
      }
      if (++work.n > work.budget) {
        work.over = true;
        return 'stuck';
      }
      // Slice to the true line length: a row is W long, a column H long;
      // passing the whole (maxL-long) buffer would make solveLine read a
      // stale extra cell and mis-solve whenever W != H.
      if (!solveLine(ws, rowBuf.subarray(0, W), puz.rows[y], rowOut.subarray(0, W))) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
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
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unk++;
      }
      if (unk === 0) {
        if (!lineMatches(grid, x, W, H, puz.cols[x])) return 'contradiction';
        continue;
      }
      if (++work.n > work.budget) {
        work.over = true;
        return 'stuck';
      }
      if (!solveLine(ws, colBuf.subarray(0, H), puz.cols[x], colOut.subarray(0, H))) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puz, grid) ? 'solved' : 'contradiction';
}


const NEG_INF = -1e30;

function logAdd(a: number, b: number): number {
  if (a <= NEG_INF * 0.5) return b;
  if (b <= NEG_INF * 0.5) return a;
  if (a > b) {
    const d = b - a;
    return d < -36 ? a : a + Math.log1p(Math.exp(d));
  }
  const d = a - b;
  return d < -36 ? b : b + Math.log1p(Math.exp(d));
}

function countUnknown(grid: Int8Array): number {
  let u = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) u++;
  return u;
}

function bpLine(
  line: Int8Array,
  llrIn: Float64Array,
  clue: number[],
  outLlr: Float64Array,
  outForced: Int8Array,
  ws: WS,
): boolean {
  const L = line.length, k = clue.length;
  const { emp, fil, pref, fwdF: fwd, bwdF: bwd, fillLog } = ws;
  emp[0] = 0; fil[0] = 0; pref[0] = 0;
  for (let i = 0; i < L; i++) {
    emp[i + 1] = emp[i] + (line[i] === EMPTY ? 1 : 0);
    fil[i + 1] = fil[i] + (line[i] === FILLED ? 1 : 0);
    pref[i + 1] = pref[i] + (line[i] === UNKNOWN ? llrIn[i] : 0);
  }
  const W1 = L + 1, W2 = L + 2;
  fwd.fill(NEG_INF, 0, (k + 1) * W1);
  bwd.fill(NEG_INF, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) if (fil[i] === 0) fwd[i] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], rOff = j * W1, pOff = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let val = NEG_INF;
      if (line[i - 1] !== FILLED && fwd[rOff + i - 1] > NEG_INF * 0.5) val = fwd[rOff + i - 1];
      const s = i - len;
      if (s >= 0 && emp[i] === emp[s]) {
        let prev = NEG_INF;
        if (j === 1) prev = fwd[s];
        else if (s >= 1 && line[s - 1] !== FILLED) prev = fwd[pOff + s - 1];
        if (prev > NEG_INF * 0.5) val = logAdd(val, prev + (pref[i] - pref[s]));
      }
      fwd[rOff + i] = val;
    }
  }
  if (fwd[k * W1 + L] <= NEG_INF * 0.5) return false;
  for (let i = 0; i <= L; i++) if (fil[L] === fil[i]) bwd[k * W2 + i] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], rOff = j * W2, nOff = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let val = NEG_INF;
      if (line[i] !== FILLED && bwd[rOff + i + 1] > NEG_INF * 0.5) val = bwd[rOff + i + 1];
      const e = i + len;
      if (e <= L && emp[e] === emp[i]) {
        let next = NEG_INF;
        if (j === k - 1) next = bwd[k * W2 + e];
        else if (e < L && line[e] !== FILLED) next = bwd[nOff + e + 1];
        if (next > NEG_INF * 0.5) val = logAdd(val, next + (pref[e] - pref[i]));
      }
      bwd[rOff + i] = val;
    }
  }
  fillLog.fill(NEG_INF, 0, L);
  for (let j = 0; j < k; j++) {
    const len = clue[j], pOff = j * W1, nOff = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (emp[s + len] !== emp[s]) continue;
      const left = j === 0 ? fwd[s] : (s >= 1 && line[s - 1] !== FILLED ? fwd[pOff + s - 1] : NEG_INF);
      if (left <= NEG_INF * 0.5) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] : (e < L && line[e] !== FILLED ? bwd[nOff + e + 1] : NEG_INF);
      if (right <= NEG_INF * 0.5) continue;
      const w = left + right + (pref[e] - pref[s]);
      for (let c = s; c < e; c++) fillLog[c] = logAdd(fillLog[c], w);
    }
  }
  for (let c = 0; c < L; c++) {
    let empLog = NEG_INF;
    if (line[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        const a = fwd[j * W1 + c], b = bwd[j * W2 + c + 1];
        if (a > NEG_INF * 0.5 && b > NEG_INF * 0.5) empLog = logAdd(empLog, a + b);
      }
    }
    const fLog = fillLog[c];
    const canF = fLog > NEG_INF * 0.5, canE = empLog > NEG_INF * 0.5;
    if (!canF && !canE) return false;
    if (!canE) { outForced[c] = FILLED; outLlr[c] = 12; }
    else if (!canF) { outForced[c] = EMPTY; outLlr[c] = -12; }
    else {
      outForced[c] = UNKNOWN;
      let ext = (fLog - empLog) - llrIn[c];
      if (ext > 10) ext = 10;
      if (ext < -10) ext = -10;
      outLlr[c] = ext;
    }
  }
  return true;
}

function runBP(
  puz: Puzzle, grid: Int8Array, ws: WS, work: Work,
  maxIters: number, damp: number,
  msgR2C: Float64Array, msgC2R: Float64Array, reinforceRate = 0,
): 'solved' | 'stuck' | 'contradiction' | 'over' {
  const { w: W, h: H } = puz;
  const hard = new Int8Array(W * H);
  const bias = reinforceRate > 0 ? new Float64Array(W * H) : null;
  for (let iter = 1; iter <= maxIters; iter++) {
    let anyUnk = false, maxDelta = 0;
    const gamma = bias ? Math.min(0.45, reinforceRate * iter) : 0;
    for (let y = 0; y < H; y++) {
      let unk = 0;
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        ws.lineBuf[x] = grid[idx];
        ws.llrBuf[x] = msgC2R[idx] + (bias ? bias[idx] : 0);
        if (ws.lineBuf[x] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      anyUnk = true;
      if (++work.n > work.budget) { work.over = true; return 'over'; }
      if (!bpLine(ws.lineBuf.subarray(0, W), ws.llrBuf.subarray(0, W), puz.rows[y], ws.outLlr.subarray(0, W), ws.outForced.subarray(0, W), ws)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        if (ws.outForced[x] !== UNKNOWN) grid[idx] = ws.outForced[x];
        const nv = damp * ws.outLlr[x] + (1 - damp) * msgR2C[idx];
        const d = Math.abs(nv - msgR2C[idx]);
        if (d > maxDelta) maxDelta = d;
        msgR2C[idx] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) {
        const idx = y * W + x;
        ws.lineBuf[y] = grid[idx];
        ws.llrBuf[y] = msgR2C[idx] + (bias ? bias[idx] : 0);
        if (ws.lineBuf[y] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      anyUnk = true;
      if (++work.n > work.budget) { work.over = true; return 'over'; }
      if (!bpLine(ws.lineBuf.subarray(0, H), ws.llrBuf.subarray(0, H), puz.cols[x], ws.outLlr.subarray(0, H), ws.outForced.subarray(0, H), ws)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        const idx = y * W + x;
        if (ws.outForced[y] !== UNKNOWN) grid[idx] = ws.outForced[y];
        const nv = damp * ws.outLlr[y] + (1 - damp) * msgC2R[idx];
        const d = Math.abs(nv - msgC2R[idx]);
        if (d > maxDelta) maxDelta = d;
        msgC2R[idx] = nv;
      }
    }
    if (!anyUnk) return verify(puz, grid) ? 'solved' : 'contradiction';
    for (let i = 0; i < W * H; i++) {
      const p = msgR2C[i] + msgC2R[i];
      if (bias && grid[i] === UNKNOWN) bias[i] = Math.max(-6, Math.min(6, gamma * p));
      hard[i] = grid[i] !== UNKNOWN ? grid[i] : (p >= 0 ? FILLED : EMPTY);
    }
    if (verify(puz, hard)) { grid.set(hard); return 'solved'; }
    if (iter >= 12 && !bias && maxDelta < 1e-3) break;
  }
  return 'stuck';
}

function probeFP1(
  puz: Puzzle, grid: Int8Array, ws: WS, work: Work, post: Float64Array | null,
): { status: string; bestCell: number } {
  const { w: W } = puz;
  const r = propagate(puz, grid, ws, work);
  if (r !== 'stuck' || work.over) return { status: r, bestCell: -1 };
  let bestCell = -1;
  for (let moved = true; moved && !work.over; ) {
    moved = false; bestCell = -1;
    let bestScore = -1, baseUnk = countUnknown(grid);
    for (let cell = 0; cell < grid.length; cell++) {
      if (work.over) return { status: 'stuck', bestCell };
      if (grid[cell] !== UNKNOWN) continue;
      const y = (cell / W) | 0, x = cell % W;
      const gA = grid.slice(); gA[cell] = FILLED;
      const sA = propagate(puz, gA, ws, work, y, x);
      if (work.over) return { status: 'stuck', bestCell };
      if (sA === 'solved') { grid.set(gA); return { status: 'solved', bestCell: -1 }; }
      const gB = grid.slice(); gB[cell] = EMPTY;
      const sB = propagate(puz, gB, ws, work, y, x);
      if (work.over) return { status: 'stuck', bestCell };
      if (sB === 'solved') { grid.set(gB); return { status: 'solved', bestCell: -1 }; }
      if (sA === 'contradiction' && sB === 'contradiction') return { status: 'contradiction', bestCell: -1 };
      if (sA === 'contradiction') { grid.set(gB); moved = true; baseUnk = countUnknown(grid); }
      else if (sB === 'contradiction') { grid.set(gA); moved = true; baseUnk = countUnknown(grid); }
      else {
        let changed = false, unkA = 0, unkB = 0;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN) {
            if (gA[i] === UNKNOWN) unkA++;
            if (gB[i] === UNKNOWN) unkB++;
            if (gA[i] !== UNKNOWN && gA[i] === gB[i]) { grid[i] = gA[i]; changed = true; }
          }
        }
        if (changed) {
          const s = propagate(puz, grid, ws, work);
          if (s !== 'stuck' || work.over) return { status: s, bestCell: -1 };
          moved = true; baseUnk = countUnknown(grid);
        } else {
          const gainA = baseUnk - unkA, gainB = baseUnk - unkB;
          const sc = (gainA * gainB + gainA + gainB) * 10 + (post ? Math.min(5, Math.abs(post[cell])) : 0);
          if (sc > bestScore) { bestScore = sc; bestCell = cell; }
        }
      }
    }
  }
  return { status: 'stuck', bestCell };
}

function dfsGuided(
  puz: Puzzle, grid: Int8Array, ws: WS, work: Work, post: Float64Array | null, depth: number,
): Int8Array | null {
  if (work.over) return null;
  const st = propagate(puz, grid, ws, work);
  if (work.over || st === 'contradiction') return null;
  if (st === 'solved') return grid;
  const { w: W, h: H } = puz;
  let bestCell = -1;
  if (depth <= 2 && countUnknown(grid) <= 400) {
    const pr = probeFP1(puz, grid, ws, work, post);
    if (work.over || pr.status === 'contradiction') return null;
    if (pr.status === 'solved') return grid;
    bestCell = pr.bestCell;
  }
  if (bestCell < 0) {
    const rowUnk = new Int32Array(H), colUnk = new Int32Array(W);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) { rowUnk[y]++; colUnk[x]++; }
    }
    let bestScore = -1e9;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      if (grid[idx] !== UNKNOWN) continue;
      const sc = -Math.min(rowUnk[y], colUnk[x]) * 10 + (post ? Math.abs(post[idx]) : 0);
      if (sc > bestScore) { bestScore = sc; bestCell = idx; }
    }
  }
  if (bestCell < 0) return null;
  const firstVal = post && post[bestCell] < 0 ? EMPTY : FILLED;
  const secondVal = firstVal === FILLED ? EMPTY : FILLED;
  for (const v of [firstVal, secondVal]) {
    if (work.over) return null;
    const g2 = grid.slice();
    g2[bestCell] = v;
    const res = dfsGuided(puz, g2, ws, work, post, depth + 1);
    if (res) return res;
  }
  return null;
}

function tryViolatedLineRelax(
  puz: Puzzle, baseGrid: Int8Array, msgR2C: Float64Array, msgC2R: Float64Array,
  ws: WS, work: Work, dfsBudget: number,
): Int8Array | null {
  const { w: W, h: H } = puz;
  const post = new Float64Array(W * H), hard = new Int8Array(W * H);
  for (let i = 0; i < W * H; i++) {
    post[i] = msgR2C[i] + msgC2R[i];
    hard[i] = baseGrid[i] !== UNKNOWN ? baseGrid[i] : (post[i] >= 0 ? FILLED : EMPTY);
  }
  const badRow = new Uint8Array(H), badCol = new Uint8Array(W);
  let nBad = 0;
  for (let y = 0; y < H; y++) if (!lineMatches(hard, y * W, 1, W, puz.rows[y])) { badRow[y] = 1; nBad++; }
  for (let x = 0; x < W; x++) if (!lineMatches(hard, x, W, H, puz.cols[x])) { badCol[x] = 1; nBad++; }
  if (nBad === 0) return hard;

  const modes = [
    { union: false, thresh: 8.0 },
    { union: true, thresh: 6.0 },
    { union: true, thresh: 10.0 },
  ];
  for (const m of modes) {
    if (work.over) return null;
    const g = baseGrid.slice();
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      if (g[idx] !== UNKNOWN) continue;
      const inBad = m.union ? (badRow[y] || badCol[x]) : (badRow[y] && badCol[x]);
      if (inBad) continue;
      if (msgR2C[idx] * msgC2R[idx] > 0 && Math.abs(post[idx]) >= m.thresh) g[idx] = hard[idx];
    }
    const pst = propagate(puz, g, ws, work);
    if (pst === 'solved') return g;
    if (pst === 'contradiction' || work.over) continue;

    let unk = countUnknown(g);
    if (unk > 450) {
      const subR = new Float64Array(W * H), subC = new Float64Array(W * H);
      const bst = runBP(puz, g, ws, work, 25, 0.5, subR, subC, 0);
      if (bst === 'solved') return g;
      if (bst === 'contradiction' || bst === 'over') continue;
      for (let i = 0; i < W * H; i++) {
        if (g[i] === UNKNOWN && subR[i] * subC[i] > 0 && Math.abs(subR[i] + subC[i]) >= 8.0) {
          g[i] = (subR[i] + subC[i]) >= 0 ? FILLED : EMPTY;
        }
      }
      const pst2 = propagate(puz, g, ws, work);
      if (pst2 === 'solved') return g;
      if (pst2 === 'contradiction' || work.over) continue;
      unk = countUnknown(g);
    }
    if (unk <= 450) {
      const subWork: Work = { n: 0, budget: Math.min(dfsBudget, work.budget - work.n), over: false };
      const res = dfsGuided(puz, g, ws, subWork, post, 0);
      work.n += subWork.n;
      if (work.n > work.budget) work.over = true;
      if (res) return res;
    }
  }
  return null;
}

function solvePuzzle(puz: Puzzle, budget: number): { grid: Int8Array; solved: boolean; work: number } {
  const { w: W, h: H } = puz;
  const maxL = Math.max(W, H);
  let maxK = 1;
  for (const c of [...puz.rows, ...puz.cols]) if (c.length > maxK) maxK = c.length;
  const ws = makeWS(maxL, maxK);
  const work: Work = { n: 0, budget, over: false };
  const grid = new Int8Array(W * H);

  const st = propagate(puz, grid, ws, work);
  if (st === 'solved') return { grid, solved: true, work: work.n };

  if (countUnknown(grid) <= 80) {
    const res = dfsGuided(puz, grid.slice(), ws, work, null, 0);
    if (res && verify(puz, res)) return { grid: res, solved: true, work: work.n };
  }

  const configs = [
    { damp: 0.50, iters: 70, reinforce: 0,     dfsBudget: 25000, initSeed: 0 },
    { damp: 0.45, iters: 75, reinforce: 0.008, dfsBudget: 25000, initSeed: 0 },
    { damp: 0.40, iters: 80, reinforce: 0.006, dfsBudget: 25000, initSeed: 1 },
    { damp: 0.35, iters: 85, reinforce: 0.005, dfsBudget: 25000, initSeed: 2 },
  ];
  for (const cfg of configs) {
    if (work.over) break;
    const g = grid.slice();
    const msgR2C = new Float64Array(W * H), msgC2R = new Float64Array(W * H);
    if (cfg.initSeed) {
      let s = (cfg.initSeed * 0x9E3779B9) >>> 0;
      for (let i = 0; i < W * H; i++) {
        s = (Math.imul(s ^ (s >>> 15), 0x85EBCA6B) + 0xC2B2AE35) >>> 0;
        msgR2C[i] = (s & 1) ? 0.12 : -0.12;
      }
    }
    const bst = runBP(puz, g, ws, work, cfg.iters, cfg.damp, msgR2C, msgC2R, cfg.reinforce);
    if (bst === 'solved' && verify(puz, g)) return { grid: g, solved: true, work: work.n };
    if (bst === 'contradiction' || bst === 'over') continue;
    const res = tryViolatedLineRelax(puz, g, msgR2C, msgC2R, ws, work, cfg.dfsBudget);
    if (res && verify(puz, res)) return { grid: res, solved: true, work: work.n };
  }

  if (!work.over) {
    const res = dfsGuided(puz, grid.slice(), ws, work, null, 0);
    if (res && verify(puz, res)) return { grid: res, solved: true, work: work.n };
  }
  return { grid, solved: false, work: work.n };
}

function gridText(puz: Puzzle, grid: Int8Array): string {
  const rows: string[] = [];
  for (let y = 0; y < puz.h; y++) {
    let s = '';
    for (let x = 0; x < puz.w; x++) s += grid[y * puz.w + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// Work budget per puzzle, scaled by area. Calibrated so the whole set stays
// well inside the 60 s wall; the budget is in line solves, never the clock,
// so two runs agree byte for byte.
// Small/medium puzzles get area*100 (i005 needs ~76k work to solve). The big
// 60-70 puzzles are not cracked by probing or line branching at any affordable
// budget (the kit's own reference search fails them at 100k work), so they get
// a small fail-fast budget instead of burning the wall.
function budgetFor(puz: Puzzle): number {
  const area = puz.w * puz.h;
  if (area > 2500) return 160000;
  return Math.min(200000, Math.max(30000, area * 100));
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = process.env.NG_DEBUG === '1';
for (const id of readdirSync(I).sort()) {
  const t0 = Date.now();
  const puz = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const budget = budgetFor(puz);
  const { grid, solved, work } = solvePuzzle(puz, budget);
  if (DEBUG) {
    console.error(`${id} ${puz.w}x${puz.h} budget=${budget} work=${work} solved=${solved} ms=${Date.now() - t0}`);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puz, grid));
}
