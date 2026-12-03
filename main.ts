// Nonogram solver: DP line propagation + probing + depth-first search with line
// branching. Deterministic: every budget is counted in work units (line solves);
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
      if (unk === 0) continue;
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
      if (unk === 0) continue;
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

/**
 * Probing on `grid` (changed in place): propagate, then try every unknown cell
 * both ways; a value that contradicts is ruled out (the other is set), and the
 * cells both trials agree on are set. Repeats until a full pass moves nothing.
 * Returns 'solved' | 'stuck' | 'contradiction'.
 */
function probe(puz: Puzzle, grid: Int8Array, ws: WS, work: Work): string {
  const { w: W } = puz;
  let r = propagate(puz, grid, ws, work);
  if (r !== 'stuck' || work.over) return r;
  for (let moved = true; moved && !work.over; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (work.over) return 'stuck';
      if (grid[cell] !== UNKNOWN) continue;
      const y = (cell / W) | 0;
      const x = cell % W;
      const gA = grid.slice();
      gA[cell] = FILLED;
      const sA = propagate(puz, gA, ws, work, y, x);
      if (work.over) return 'stuck';
      if (sA === 'solved') {
        grid.set(gA);
        return 'solved';
      }
      const gB = grid.slice();
      gB[cell] = EMPTY;
      const sB = propagate(puz, gB, ws, work, y, x);
      if (work.over) return 'stuck';
      if (sB === 'solved' && sA === 'contradiction') {
        grid.set(gB);
        return 'solved';
      }
      if (sA === 'contradiction' && sB === 'contradiction') return 'contradiction';
      let changed = false;
      if (sA === 'contradiction') {
        grid.set(gB);
        changed = true;
      } else if (sB === 'contradiction') {
        grid.set(gA);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
            grid[i] = gA[i];
            changed = true;
          }
        }
        if (changed) {
          const s = propagate(puz, grid, ws, work);
          if (work.over) return 'stuck';
          if (s !== 'stuck') return s;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

/**
 * Enumerate the placements of one line consistent with its clue, up to `cap`.
 * A placement is a Uint8Array of 0/1 (empty/filled) for the line. Returns the
 * placements, or null when there are more than `cap` (too many to branch on).
 */
function enumPlacements(line: Int8Array, clue: number[], cap: number): Uint8Array[] | null {
  const L = line.length;
  const k = clue.length;
  const minS = new Int32Array(k);
  const maxS = new Int32Array(k);
  let acc = 0;
  for (let j = 0; j < k; j++) {
    minS[j] = acc;
    acc += clue[j] + 1;
  }
  acc = 0;
  for (let j = k - 1; j >= 0; j--) {
    maxS[j] = L - acc - clue[j];
    acc += clue[j] + 1;
  }
  const filPre = new Int32Array(L + 1);
  const empPre = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    filPre[i + 1] = filPre[i] + (line[i] === FILLED ? 1 : 0);
    empPre[i + 1] = empPre[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noEmp = (a: number, b: number): boolean => empPre[b] - empPre[a] === 0;
  const noFil = (a: number, b: number): boolean => filPre[b] - filPre[a] === 0;
  const out: Uint8Array[] = [];
  const cur = new Uint8Array(L);
  let over = false;
  const rec = (j: number, pos: number): void => {
    if (over) return;
    if (out.length > cap) {
      over = true;
      return;
    }
    if (j === k) {
      if (!noFil(pos, L)) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    for (let s = Math.max(pos, minS[j]); s <= maxS[j]; s++) {
      if (!noEmp(s, s + len)) continue;
      if (!noFil(pos, s)) continue;
      if (j > 0 && line[s - 1] === FILLED) continue;
      for (let c = s; c < s + len; c++) cur[c] = 1;
      rec(j + 1, s + len + 1);
      for (let c = s; c < s + len; c++) cur[c] = 0;
      if (over) return;
    }
  };
  rec(0, 0);
  return over ? null : out;
}

const BRANCH_CAP = 32;

/** The line (row or column) with the fewest unknown cells. */
function pickLine(puz: Puzzle, grid: Int8Array): { isRow: boolean; idx: number; unk: number } | null {
  const { w: W, h: H } = puz;
  let best: { isRow: boolean; idx: number; unk: number } | null = null;
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && (!best || n < best.unk)) best = { isRow: true, idx: y, unk: n };
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && (!best || n < best.unk)) best = { isRow: false, idx: x, unk: n };
  }
  return best;
}

/** Depth-first search: propagate, probe at shallow depth, then branch. */
function dfs(puz: Puzzle, grid: Int8Array, ws: WS, work: Work, depth: number): Int8Array | null {
  if (work.over) return null;
  let status = propagate(puz, grid, ws, work);
  if (DEBUG && depth === 0) {
    let unk = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unk++;
    console.error(`  [dfs d0] after propagate: ${status} unknown=${unk} work=${work.n}`);
  }
  if (work.over) return null;
  if (status === 'contradiction') return null;
  if (status === 'solved') return grid;
  // Probe at shallow depth: it cracks puzzles propagation alone cannot.
  if (depth <= 2) {
    status = probe(puz, grid, ws, work);
    if (DEBUG && depth === 0) {
      let unk = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unk++;
      console.error(`  [dfs d0] after probe: ${status} unknown=${unk} work=${work.n}`);
    }
    if (work.over) return null;
    if (status === 'contradiction') return null;
    if (status === 'solved') return grid;
  }
  const { w: W, h: H } = puz;
  // Line branching on the most constrained lines first.
  const tried = new Set<string>();
  for (let attempt = 0; attempt < 6; attempt++) {
    const pick = pickLine(puz, grid);
    if (!pick) return null;
    const key = (pick.isRow ? 'r' : 'c') + pick.idx;
    if (tried.has(key)) break;
    tried.add(key);
    const line = new Int8Array(pick.isRow ? W : H);
    if (pick.isRow) for (let x = 0; x < W; x++) line[x] = grid[pick.idx * W + x];
    else for (let y = 0; y < H; y++) line[y] = grid[y * W + pick.idx];
    const clue = pick.isRow ? puz.rows[pick.idx] : puz.cols[pick.idx];
    const placements = enumPlacements(line, clue, BRANCH_CAP);
    work.n += 1;
    if (work.n > work.budget) {
      work.over = true;
      return null;
    }
    if (!placements || placements.length < 2) continue;
    for (const pl of placements) {
      if (work.over) return null;
      const g2 = grid.slice();
      if (pick.isRow) {
        for (let x = 0; x < W; x++) g2[pick.idx * W + x] = pl[x] ? FILLED : EMPTY;
      } else {
        for (let y = 0; y < H; y++) g2[y * W + pick.idx] = pl[y] ? FILLED : EMPTY;
      }
      const r = dfs(puz, g2, ws, work, depth + 1);
      if (r) return r;
    }
    // All placements of this line failed (not budget): try the next most
    // constrained line instead of giving up the whole node.
    continue;
  }
  // Fallback: single-cell branch on the first unknown cell of the most
  // constrained line (FILLED first, then EMPTY).
  const pick = pickLine(puz, grid);
  if (!pick) return null;
  let cell = -1;
  if (pick.isRow) {
    for (let x = 0; x < W; x++) if (grid[pick.idx * W + x] === UNKNOWN) {
      cell = pick.idx * W + x;
      break;
    }
  } else {
    for (let y = 0; y < H; y++) if (grid[y * W + pick.idx] === UNKNOWN) {
      cell = y * W + pick.idx;
      break;
    }
  }
  if (cell < 0) return null;
  for (const v of [FILLED, EMPTY]) {
    if (work.over) return null;
    const g2 = grid.slice();
    g2[cell] = v;
    const r = dfs(puz, g2, ws, work, depth + 1);
    if (r) return r;
  }
  return null;
}

function solvePuzzle(puz: Puzzle, budget: number): { grid: Int8Array; solved: boolean; work: number } {
  const maxL = Math.max(puz.w, puz.h);
  let maxK = 0;
  for (const c of [...puz.rows, ...puz.cols]) if (c.length > maxK) maxK = c.length;
  const ws = makeWS(maxL, Math.max(maxK, 1));
  const work: Work = { n: 0, budget, over: false };
  const grid = new Int8Array(puz.w * puz.h);
  const solved = dfs(puz, grid, ws, work, 0);
  return { grid: solved ?? grid, solved: solved !== null, work: work.n };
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
  if (area > 2500) return 20000;
  return Math.min(200000, Math.max(20000, area * 100));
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
