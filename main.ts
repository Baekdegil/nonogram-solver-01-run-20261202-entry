// Nonogram solver v4: exact line DP to a fixed point, sum-product belief
// propagation (loopy BP over line factors) to decimate the most confident
// cells, backtracking on contradiction, then depth-first search (line
// placement branching + probing) on what is left. Deterministic: fixed
// scan order, work counted in line solves, never the clock.
// v4 vs v3: (a) after a single-cell fix or flip only its row+column are
// re-solved (the grid is at a line-solve fixpoint when a cell is fixed);
// (b) decimation is capped per stage so the DFS endgame always gets a
// work slice instead of decimation eating the whole budget; (c) BP
// messages are damped (0.5 old + 0.5 new) and sweeps stop earlier
// (min 3, maxD < 0.2), which settles beliefs faster and cheaper.
// Decimation still fixes one cell per BP run: batching several cells per
// BP run was tried and rejected — stale beliefs caused hundreds of
// contradictions (practice i005: 427) and BP work rose instead of
// falling. Lowering the confidence threshold in later stages was also
// tried and rejected — 0.95/0.90 beliefs on the flat-BP puzzles are
// mostly wrong (freshA i010: 164 contradictions, still unsolved).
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
  for (let j = 1; j <= k; j++) fwd[j * W] = 0;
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
  for (let j = 0; j < k; j++) bwd[j * W + L] = 0;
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

// Weighted forward-backward: P(cell filled) under clue, weights w0/w1 per cell.
// Scratch buffers reused; F[j][0] and B[j][L] are zeroed (they are not
// written by the recurrences and would otherwise carry stale values).
const mF = new Float64Array(36 * 71), mB = new Float64Array(36 * 71);
const mW1Pre = new Float64Array(72), mZ1 = new Int32Array(72);
const mP1 = new Float64Array(71);
function lineMarginalsProb(clue, L, w0, w1) {
  const k = clue.length, Wd = L + 1;
  mW1Pre[0] = 1; mZ1[0] = 0;
  for (let i = 0; i < L; i++) { mW1Pre[i + 1] = mW1Pre[i] * w1[i]; mZ1[i + 1] = mZ1[i] + (w1[i] === 0 ? 1 : 0); }
  const blockW = (a, b) => (mZ1[b] - mZ1[a] > 0 ? 0 : mW1Pre[b] / mW1Pre[a]);
  const F = mF, B = mB;
  let prod = 1;
  for (let i = 0; i <= L; i++) { F[i] = prod; prod *= w0[i]; }
  for (let j = 1; j <= k; j++) F[j * Wd] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * Wd, pv = (j - 1) * Wd;
    for (let i = 1; i <= L; i++) {
      let v = F[base + i - 1] * w0[i - 1];
      const s = i - len;
      if (s >= 0) {
        const pre = s === 0 ? (j === 1 ? 1 : 0) : F[pv + s - 1] * w0[s - 1];
        v += pre * blockW(s, i);
      }
      F[base + i] = v;
    }
  }
  const total = F[k * Wd + L];
  if (!(total > 0) || !isFinite(total)) return null;
  prod = 1;
  for (let i = L; i >= 0; i--) { B[k * Wd + i] = prod; if (i > 0) prod *= w0[i - 1]; }
  for (let j = 0; j < k; j++) B[j * Wd + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * Wd, nx = (j + 1) * Wd;
    for (let i = L - 1; i >= 0; i--) {
      let v = B[base + i + 1] * w0[i];
      const e = i + len;
      if (e <= L) {
        const suf = e === L ? B[nx + L] : B[nx + e + 1] * w0[e];
        v += blockW(i, e) * suf;
      }
      B[base + i] = v;
    }
  }
  for (let i = 0; i < L; i++) {
    let pe = 0;
    for (let j = 0; j <= k; j++) pe += F[j * Wd + i] * w0[i] * B[j * Wd + i + 1];
    mP1[i] = 1 - pe / total;
  }
  return mP1;
}
const clamp = (v, lo, hi) => v < lo ? lo : v > hi ? hi : v;
const sig = (l) => 1 / (1 + Math.exp(-clamp(l, -30, 30)));
const logit = (q) => Math.log(clamp(q, 1e-9, 1 - 1e-9) / (1 - clamp(q, 1e-9, 1 - 1e-9)));

const THRESH = 64;
const PROBE_MAX = 8192;

function makeSolver(W, H, rows, cols, budget) {
  const work = { n: 0, max: budget };
  const over = () => work.n > work.max;
  const rowBuf = new Int8Array(W), rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H), colOut = new Int8Array(H);
  const sRowU = new Int32Array(70), sColU = new Int32Array(70);
  const mW0 = new Float64Array(71), mW1 = new Float64Array(71);
  const lr = new Float64Array(W * H), lc = new Float64Array(W * H);
  const bpPrev = new Float64Array(W * H);
  const stack = []; // decimation decisions {cell, v, flipped, snap}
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
  function trial(grid, cell, v) {
    const g = grid.slice();
    g[cell] = v;
    const dr = new Uint8Array(H), dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1; dc[cell % W] = 1;
    return { g, st: lineSolve(g, dr, dc) };
  }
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
      if (pr === 'changed') return search(grid, undefined, undefined, depth);
      if (over()) return false;
    }
    if (pick.c <= THRESH) {
      const line = pick.row >= 0 ? rowBuf : colBuf;
      const clue = pick.row >= 0 ? rows[pick.row] : cols[pick.col];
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
  // Loopy sum-product BP: messages lr/lc are log-odds per cell from the row
  // and column factors. Sweeps run until the beliefs settle (max 30).
  // Returns the most confident unknown cells (up to k, |q-0.5| desc, cell
  // index breaks ties), each with q > 0.99 or q < 0.01, or an empty list.
  function bpTop(grid, k) {
    const N = W * H;
    for (let sw = 0; sw < 30; sw++) {
      const prev = bpPrev;
      for (let i = 0; i < N; i++) prev[i] = lr[i] + lc[i];
      for (let y = 0; y < H; y++) {
        let hasU = false;
        for (let x = 0; x < W; x++) if (grid[y * W + x] === U) { hasU = true; break; }
        if (!hasU) continue;
        for (let x = 0; x < W; x++) {
          const c = y * W + x;
          if (grid[c] === F) { mW0[x] = 0; mW1[x] = 1; }
          else if (grid[c] === E) { mW0[x] = 1; mW1[x] = 0; }
          else { const q = sig(lc[c]); mW0[x] = 1 - q; mW1[x] = q; }
        }
        if (++work.n > work.max) return null;
        const p1 = lineMarginalsProb(rows[y], W, mW0, mW1);
        if (!p1) continue;
        for (let x = 0; x < W; x++) {
          const c = y * W + x;
          if (grid[c] !== U) continue;
          // Damped update (0.5 old + 0.5 new): loopy BP oscillates
          // undamped on the big puzzles, which stalls beliefs and churns
          // contradictions; damping settles them faster and cheaper.
          lr[c] = clamp(0.5 * lr[c] + 0.5 * (logit(p1[x]) - lc[c]), -8, 8);
        }
      }
      for (let x = 0; x < W; x++) {
        let hasU = false;
        for (let y = 0; y < H; y++) if (grid[y * W + x] === U) { hasU = true; break; }
        if (!hasU) continue;
        for (let y = 0; y < H; y++) {
          const c = y * W + x;
          if (grid[c] === F) { mW0[y] = 0; mW1[y] = 1; }
          else if (grid[c] === E) { mW0[y] = 1; mW1[y] = 0; }
          else { const q = sig(lr[c]); mW0[y] = 1 - q; mW1[y] = q; }
        }
        if (++work.n > work.max) return null;
        const p1 = lineMarginalsProb(cols[x], H, mW0, mW1);
        if (!p1) continue;
        for (let y = 0; y < H; y++) {
          const c = y * W + x;
          if (grid[c] !== U) continue;
          lc[c] = clamp(0.5 * lc[c] + 0.5 * (logit(p1[y]) - lr[c]), -8, 8);
        }
      }
      let maxD = 0;
      for (let i = 0; i < N; i++) {
        if (grid[i] !== U) continue;
        const d = Math.abs((lr[i] + lc[i]) - prev[i]);
        if (d > maxD) maxD = d;
      }
      // Warm-started beliefs usually settle in 2-3 sweeps; stopping early
      // (was: at least 5 sweeps, maxD < 0.1) halves BP cost. Picks are
      // verified by line solving and backtracked, so a slightly noisier
      // belief only costs a little work, never correctness.
      if (sw >= 2 && maxD < 0.2) break;
    }
    const top = [];
    for (let i = 0; i < N; i++) {
      if (grid[i] !== U) continue;
      const q = sig(lr[i] + lc[i]);
      if (q > 0.99 || q < 0.01) top.push({ cell: i, v: q > 0.5 ? F : E, q });
    }
    top.sort((a, b) => Math.abs(b.q - 0.5) - Math.abs(a.q - 0.5) || a.cell - b.cell);
    return top.slice(0, k);
  }
  function countUnk(grid) {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === U) n++;
    return n;
  }
  // Re-solve after one cell changed: only its row and column can change,
  // because the grid is at a line-solve fixpoint when a cell is fixed.
  const dR = new Uint8Array(70), dC = new Uint8Array(70);
  function lineSolveCell(grid, cell) {
    dR.fill(0); dC.fill(0);
    dR[(cell / W) | 0] = 1; dC[cell % W] = 1;
    return lineSolve(grid, dR, dC);
  }
  // Decimate the most confident cell at a time, backtracking on
  // contradiction, until the grid is solved, no cell is confident, the
  // unknown count falls to `stopUnk`, or the decimation work cap is hit.
  function decimate(grid, stopUnk, capFrac) {
    const cap = work.max * capFrac;
    let st = lineSolve(grid);
    let batch = null, bi = 0;
    while (st === 'stuck' && !over() && work.n <= cap) {
      if (countUnk(grid) <= stopUnk) return st;
      if (!batch || bi >= batch.length) {
        batch = bpTop(grid, 1);
        bi = 0;
        if (!batch.length) return st;
      }
      const pick = batch[bi++];
      if (grid[pick.cell] !== U) continue; // propagation already decided it
      stack.push({ cell: pick.cell, v: pick.v, flipped: false, snap: grid.slice() });
      grid[pick.cell] = pick.v;
      st = lineSolveCell(grid, pick.cell);
      let hadContra = false;
      while (st === 'contradiction' && stack.length > 0) {
        hadContra = true;
        let d = null;
        while (stack.length > 0) { const t = stack.pop(); if (!t.flipped) { d = t; break; } }
        if (!d) break;
        grid.set(d.snap);
        const ov = d.v === F ? E : F;
        stack.push({ cell: d.cell, v: ov, flipped: true, snap: d.snap });
        grid[d.cell] = ov;
        st = lineSolveCell(grid, d.cell);
      }
      if (st === 'contradiction') return st;
      if (hadContra) batch = null;
      if (st === 'solved') return st;
    }
    return st;
  }
  // Bounded endgame attempt: run the DFS with a sub-budget, then restore.
  function trySearch(sub) {
    const saveMax = work.max;
    work.max = Math.min(work.max, work.n + sub);
    const ok = search(gridRef, undefined, undefined, 0);
    work.max = saveMax;
    return ok;
  }
  let gridRef = null;
  return {
    solve(grid) {
      gridRef = grid;
      // Staged: decimate part-way, try the endgame, decimate further, retry.
      // A shallow decimation can already let the search finish (and avoids
      // the late, unreliable beliefs); a deep one is tried if it must.
      // Each stage's decimation is capped so the endgame keeps a slice.
      const stages = [
        [1200, 60000, 0.6],
        [500, 60000, 0.8],
        [0, 1000000000, 0.95],
      ];
      for (const [stopUnk, sub, capFrac] of stages) {
        const st = decimate(grid, stopUnk, capFrac);
        if (st === 'solved') return true;
        if (st === 'contradiction') return false;
        if (st === 'stuck' && !over()) {
          if (trySearch(sub)) return true;
        }
        if (over()) return false;
      }
      return false;
    },
    work,
  };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const lines = readFileSync(join(I, id, 'puzzle.txt'), 'utf8').trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + H).map(clue);
  const cols = lines.slice(1 + H, 1 + H + W).map(clue);
  // Work budget per puzzle, scaled 0.7x: solved puzzles use at most ~53%
  // of the unscaled budget across practice + 3 fresh sets, while failing
  // ones burn 100% — the cut buys ~30% wall headroom against the 60s
  // set cap (hardest fresh set: 59s -> 40s) with identical per-instance
  // results on all 4 sets. Budgeting by work, never the clock.
  const budget = Math.floor((60000 + 200 * W * H) * 0.7);
  const { solve } = makeSolver(W, H, rows, cols, budget);
  const grid = new Int8Array(W * H);
  solve(grid);
  const out = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === F ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
