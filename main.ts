// Nonogram solver: exact line DP to a fixed point, full probing, then
// depth-first search branching on the most constrained line. Deterministic:
// fixed scan order, work counted in line solves, never the clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2;
const S = 71; // max line length 70 + 1
const sFwd = new Uint8Array(36 * S), sBwd = new Uint8Array(36 * S);
const sEPre = new Int32Array(S), sFPre = new Int32Array(S);
const sCanE = new Uint8Array(70), sFill = new Int32Array(S);

// Solve one line exactly: write into out the cells every placement of the
// blocks consistent with `line` agrees on; return false on contradiction.
function solveLine(line, clue, out) {
  const L = line.length, k = clue.length, W = S;
  const ePre = sEPre, fPre = sFPre;
  for (let i = 0; i < L; i++) {
    ePre[i + 1] = ePre[i] + (line[i] === E ? 1 : 0);
    fPre[i + 1] = fPre[i] + (line[i] === F ? 1 : 0);
  }
  const noE = (a, b) => ePre[b] - ePre[a] === 0;
  const noF = (a, b) => fPre[b] - fPre[a] === 0;
  const fwd = sFwd;
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W + i - 1] === 1 && line[i - 1] !== F;
      const s = i - len;
      if (!ok && s >= 0 && noE(s, i)) {
        ok = j === 1 ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== F && fwd[(j - 1) * W + s - 1] === 1;
      }
      fwd[j * W + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W + L] !== 1) return false;
  const bwd = sBwd;
  for (let i = 0; i <= L; i++) bwd[k * W + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== F && bwd[j * W + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noE(i, e)) {
        ok = j === k - 1 ? bwd[k * W + e] === 1
          : e < L && line[e] !== F && bwd[(j + 1) * W + e + 1] === 1;
      }
      bwd[j * W + i] = ok ? 1 : 0;
    }
  }
  const canE = sCanE, fill = sFill;
  for (let i = 0; i <= L; i++) fill[i] = 0;
  for (let c = 0; c < L; c++) canE[c] = 0;
  for (let c = 0; c < L; c++) {
    if (line[c] === F) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) { canE[c] = 1; break; }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== F && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W + e] === 1
        : e < L && line[e] !== F && bwd[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      fill[s]++; fill[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fill[c];
    const f = run > 0, e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? U : f ? F : E;
  }
  return true;
}

function makeSolver(W, H, rows, cols, budget) {
  const work = { n: 0, max: budget };
  const over = () => work.n > work.max;
  const rowBuf = new Int8Array(W), rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H), colOut = new Int8Array(H);
  // Line-solve grid in place to a fixed point. 'solved' | 'stuck' | 'contradiction'
  function lineSolve(grid, dr, dc) {
    const rD = dr || new Uint8Array(H).fill(1);
    const cD = dc || new Uint8Array(W).fill(1);
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rD[y]) continue;
        rD[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === U) unk++; }
        if (!unk) continue;
        if (++work.n > work.max) return 'stuck';
        if (!solveLine(rowBuf, rows[y], rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x]; cD[x] = 1; more = true;
        }
      }
      for (let x = 0; x < W; x++) {
        if (!cD[x]) continue;
        cD[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === U) unk++; }
        if (!unk) continue;
        if (++work.n > work.max) return 'stuck';
        if (!solveLine(colBuf, cols[x], colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y]; rD[y] = 1; more = true;
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === U) return 'stuck';
    // Full lines are skipped above, so a full grid is solved only if every
    // line still fits its clue.
    for (let y = 0; y < H; y++) {
      const got = [];
      let run = 0;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === F) run++;
        else if (run > 0) { got.push(run); run = 0; }
      }
      if (run > 0) got.push(run);
      if (got.length !== rows[y].length || got.some((v, i) => v !== rows[y][i])) return 'contradiction';
    }
    for (let x = 0; x < W; x++) {
      const got = [];
      let run = 0;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === F) run++;
        else if (run > 0) { got.push(run); run = 0; }
      }
      if (run > 0) got.push(run);
      if (got.length !== cols[x].length || got.some((v, i) => v !== cols[x][i])) return 'contradiction';
    }
    return 'solved';
  }
  // Trial: set one cell, line-solve the copy from its dirty lines.
  function trial(grid, cell, v) {
    const g = grid.slice();
    g[cell] = v;
    const dr = new Uint8Array(H), dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1; dc[cell % W] = 1;
    return { g, st: lineSolve(g, dr, dc) };
  }
  // Full probing: every unknown cell tried both ways until a pass moves nothing.
  function probe(grid) {
    let st = lineSolve(grid);
    if (st !== 'stuck' || over()) return st;
    for (let moved = true; moved;) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== U || over()) continue;
        const a = trial(grid, cell, F);
        if (a.st === 'solved') { grid.set(a.g); return 'solved'; }
        const b = trial(grid, cell, E);
        if (b.st === 'solved' && a.st === 'contradiction') { grid.set(b.g); return 'solved'; }
        if (a.st === 'contradiction' && b.st === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.st === 'contradiction') { grid.set(b.g); changed = true; }
        else if (b.st === 'contradiction') { grid.set(a.g); changed = true; }
        else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === U && a.g[i] !== U && a.g[i] === b.g[i]) { grid[i] = a.g[i]; changed = true; }
          }
          if (changed) {
            st = lineSolve(grid);
            if (st !== 'stuck') return st;
          }
        }
        if (changed) moved = true;
        if (over()) return 'stuck';
      }
    }
    return 'stuck';
  }
  // Branch cell: first unknown cell of the line with fewest unknowns.
  function branchCell(grid) {
    let best = -1, bestN = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0, first = -1;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestN) { bestN = n; best = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0, first = -1;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestN) { bestN = n; best = first; }
    }
    return best;
  }
  function search(grid) {
    const st = probe(grid);
    if (st !== 'stuck' || over()) return st === 'solved';
    const cell = branchCell(grid);
    for (const v of [F, E]) {
      const g = grid.slice();
      g[cell] = v;
      if (search(g)) { grid.set(g); return true; }
      if (over()) return false;
    }
    return false;
  }
  return { search, work };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const lines = readFileSync(join(I, id, 'puzzle.txt'), 'utf8').trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + H).map(clue);
  const cols = lines.slice(1 + H, 1 + H + W).map(clue);
  // Work budget scales with puzzle area; deterministic, never the clock.
  const budget = 20000 + 12 * W * H;
  const { search } = makeSolver(W, H, rows, cols, budget);
  const grid = new Int8Array(W * H);
  search(grid);
  const out = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === F ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
