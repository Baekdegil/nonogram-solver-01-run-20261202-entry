// Nonogram solver v2: exact line DP to a fixed point, then depth-first search
// branching on the unsolved line with the fewest feasible placements.
// Deterministic: fixed scan order, work counted in line solves, never the clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2;
const S = 71; // max line length 70 + 1
const sFwd = new Uint8Array(36 * S), sBwd = new Uint8Array(36 * S);
const sEPre = new Int32Array(S), sFPre = new Int32Array(S);
const sCanE = new Uint8Array(70), sFill = new Int32Array(S);
const sCnt = new Int32Array(36 * S);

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
  for (let j = 1; j <= k; j++) fwd[j * W] = 0; // no blocks fit in 0 cells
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
  for (let j = 0; j < k; j++) bwd[j * W + L] = 0; // blocks left fit nowhere past the end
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

// Number of placements of clue consistent with line, capped at cap+1.
function countPlacements(line, clue, cap) {
  const L = line.length, k = clue.length;
  const ePre = sEPre, fPre = sFPre;
  for (let i = 0; i < L; i++) {
    ePre[i + 1] = ePre[i] + (line[i] === E ? 1 : 0);
    fPre[i + 1] = fPre[i] + (line[i] === F ? 1 : 0);
  }
  const noE = (a, b) => ePre[b] - ePre[a] === 0;
  const f = sCnt;
  for (let i = 0; i <= L; i++) f[i] = fPre[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * S, prev = (j - 1) * S;
    f[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== F ? f[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noE(s, i)) {
        v += j === 1 ? f[s] : (s >= 1 && line[s - 1] !== F ? f[prev + s - 1] : 0);
      }
      f[base + i] = v > cap ? cap + 1 : v;
    }
  }
  return f[k * S + L];
}

// Enumerate every placement of clue consistent with line (at most cap).
// Each placement is an Int8Array of F/E over the line.
function enumPlacements(line, clue, out, cap) {
  const L = line.length, k = clue.length;
  const cur = new Int8Array(L).fill(E);
  (function rec(j, pos) {
    if (out.length >= cap) return;
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === F) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    for (let s = pos; s + len <= L; s++) {
      let bad = false;
      for (let i = pos; i < s; i++) if (line[i] === F) { bad = true; break; }
      if (bad) break;
      for (let i = s; i < s + len; i++) if (line[i] === E) { bad = true; break; }
      if (bad) continue;
      if (j < k - 1 && line[s + len] === F) continue;
      for (let i = s; i < s + len; i++) cur[i] = F;
      rec(j + 1, j === k - 1 ? s + len : s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = E;
      if (out.length >= cap) return;
    }
  })(0, 0);
}

const THRESH = 64; // max placements for line branching
const PROBE_MAX = 8192; // probe only tight lines

function makeSolver(W, H, rows, cols, budget) {
  const work = { n: 0, max: budget };
  const over = () => work.n > work.max;
  const rowBuf = new Int8Array(W), rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H), colOut = new Int8Array(H);
  const sRowU = new Int32Array(70), sColU = new Int32Array(70);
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
  // Pick the branch line: fewest placements among near-min-unknown lines.
  // Returns {row, col, c} for line branching, or {cell} for cell fallback.
  function pickLine(grid) {
    let minU = Infinity, fCell = -1;
    for (let y = 0; y < H; y++) {
      let n = 0, first = -1;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
      sRowU[y] = n;
      if (n > 0 && n < minU) { minU = n; fCell = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0, first = -1;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
      sColU[x] = n;
      if (n > 0 && n < minU) { minU = n; fCell = first; }
    }
    if (minU === Infinity) return null;
    let best = null, bestC = Infinity;
    const lim = minU + 10;
    for (let y = 0; y < H && bestC > 2; y++) {
      const n = sRowU[y];
      if (!n || n > lim) continue;
      for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
      if (over()) return null;
      work.n++;
      const c = countPlacements(rowBuf, rows[y], THRESH);
      if (c < bestC) { bestC = c; best = { row: y, col: -1, c }; }
    }
    for (let x = 0; x < W && bestC > 2; x++) {
      const n = sColU[x];
      if (!n || n > lim) continue;
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
      if (over()) return null;
      work.n++;
      const c = countPlacements(colBuf, cols[x], THRESH);
      if (c < bestC) { bestC = c; best = { row: -1, col: x, c }; }
    }
    if (best && bestC <= THRESH) return best;
    return { row: -1, col: -1, c: Infinity, cell: fCell };
  }
  // Trial: set one cell, line-solve the copy from its dirty lines.
  function trial(grid, cell, v) {
    const g = grid.slice();
    g[cell] = v;
    const dr = new Uint8Array(H), dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1; dc[cell % W] = 1;
    return { g, st: lineSolve(g, dr, dc) };
  }
  // Probe the branch line's unknown cells, one pass, both values each.
  // Returns 'solved' | 'contradiction' | 'changed' | 'stuck'.
  function probeLine(grid, pick) {
    const cells = [];
    if (pick.row >= 0) {
      for (let x = 0; x < W; x++) if (grid[pick.row * W + x] === U) cells.push(pick.row * W + x);
    } else {
      for (let y = 0; y < H; y++) if (grid[y * W + pick.col] === U) cells.push(y * W + pick.col);
    }
    let changed = false;
    for (const cell of cells) {
      if (grid[cell] !== U || over()) continue;
      const a = trial(grid, cell, F);
      if (a.st === 'solved') { grid.set(a.g); return 'solved'; }
      const b = trial(grid, cell, E);
      if (b.st === 'solved' && a.st === 'contradiction') { grid.set(b.g); return 'solved'; }
      if (a.st === 'contradiction' && b.st === 'contradiction') return 'contradiction';
      if (a.st === 'contradiction') { grid.set(b.g); changed = true; }
      else if (b.st === 'contradiction') { grid.set(a.g); changed = true; }
      else {
        let any = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === U && a.g[i] !== U && a.g[i] === b.g[i]) { grid[i] = a.g[i]; any = true; }
        }
        if (any) {
          changed = true;
          const st = lineSolve(grid);
          if (st === 'solved') return 'solved';
          if (st === 'contradiction') return 'contradiction';
          if (over()) return 'stuck';
        }
      }
      if (over()) return 'stuck';
    }
    return changed ? 'changed' : 'stuck';
  }
  function search(grid, dr, dc, depth) {
    const st = lineSolve(grid, dr, dc);
    if (st !== 'stuck' || over()) return st === 'solved';
    const pick = pickLine(grid);
    if (!pick || over()) return false;
    if (pick.c <= PROBE_MAX) {
      const pr = probeLine(grid, pick);
      if (pr === 'solved') return true;
      if (pr === 'contradiction') return false;
      if (pr === 'changed') {
          return search(grid, undefined, undefined, depth);
      }
      if (over()) return false;
    }
    if (pick.c <= THRESH) {
      const line = pick.row >= 0 ? rowBuf : colBuf;
      const clue = pick.row >= 0 ? rows[pick.row] : cols[pick.col];
      const L = pick.row >= 0 ? W : H;
      if (pick.row >= 0) for (let x = 0; x < W; x++) line[x] = grid[pick.row * W + x];
      else for (let y = 0; y < H; y++) line[y] = grid[y * W + pick.col];
      const pls = [];
      enumPlacements(line, clue, pls, pick.c);
      for (const p of pls) {
        const g = grid.slice();
        if (pick.row >= 0) {
          const ndc = new Uint8Array(W), ndr = new Uint8Array(H);
          for (let x = 0; x < W; x++) if (g[pick.row * W + x] !== p[x]) { g[pick.row * W + x] = p[x]; ndc[x] = 1; }
          if (search(g, ndr, ndc, depth + 1)) { grid.set(g); return true; }
        } else {
          const ndr = new Uint8Array(H), ndc = new Uint8Array(W);
          for (let y = 0; y < H; y++) if (g[y * W + pick.col] !== p[y]) { g[y * W + pick.col] = p[y]; ndr[y] = 1; }
          if (search(g, ndr, ndc, depth + 1)) { grid.set(g); return true; }
        }
        if (over()) return false;
      }
      return false;
    }
    const cell = pick.cell;
    for (const v of [F, E]) {
      const g = grid.slice();
      g[cell] = v;
      const dr2 = new Uint8Array(H), dc2 = new Uint8Array(W);
      dr2[(cell / W) | 0] = 1; dc2[cell % W] = 1;
      if (search(g, dr2, dc2, depth + 1)) { grid.set(g); return true; }
      if (over()) return false;
    }
    return false;
  }
  return { search: (g) => search(g, undefined, undefined, 0), work };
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
