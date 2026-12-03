import type { Cell, Dir, PathRoute, TrialType } from './types.js';

export const N = 6;
export const DIRS: Record<Dir, Cell> = {
  U: [-1, 0],
  D: [1, 0],
  L: [0, -1],
  R: [0, 1],
};

export const key = (r: number, c: number): number => r * N + c;
export const kc = (p: Cell): number => key(p[0], p[1]);
export const inB = (r: number, c: number): boolean => r >= 0 && c >= 0 && r < N && c < N;
export const same = (a: Cell, b: Cell): boolean => a[0] === b[0] && a[1] === b[1];

export const rnd = (n: number): number => Math.floor(Math.random() * n);

export function shuffle<T>(a: T[]): T[] {
  for (let i = a.length - 1; i > 0; i--) {
    const j = rnd(i + 1);
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

export function cellsFrom(s: Cell, d: string): Cell[] {
  const p: Cell[] = [s.slice() as Cell];
  for (const ch of d) {
    const q = p[p.length - 1];
    const step = DIRS[ch as Dir];
    p.push([q[0] + step[0], q[1] + step[1]]);
  }
  return p;
}

export function dirsOf(p: Cell[]): string {
  let s = '';
  for (let i = 1; i < p.length; i++) {
    const dr = p[i][0] - p[i - 1][0];
    const dc = p[i][1] - p[i - 1][1];
    s += dr < 0 ? 'U' : dr > 0 ? 'D' : dc < 0 ? 'L' : 'R';
  }
  return s;
}

export function turns(d: string): number {
  let t = 0;
  for (let i = 1; i < d.length; i++) if (d[i] !== d[i - 1]) t++;
  return t;
}

/** Complexity = number of turns (direction changes). */
export const complexity = (d: string): number => turns(d);

export function randPath(L: number): PathRoute | null {
  const s: Cell = [rnd(N), rnd(N)];
  const v = 'UD'[rnd(2)] as Dir;
  const h = 'LR'[rnd(2)] as Dir;
  const st = Math.random();
  let cur: Dir = Math.random() < 0.5 ? v : h;
  let d = '';
  for (let i = 0; i < L; i++) {
    if (i > 0 && Math.random() > st) cur = cur === v ? h : v;
    d += cur;
  }
  const c = cellsFrom(s, d);
  if (c.some((p) => !inB(...p))) return null;
  return { start: s, dirs: d, cells: c, len: L, turns: turns(d), cx: complexity(d) };
}

export type PathPool = Record<string, PathRoute[]>;

export function buildPool(minLen: number, maxLen: number): { pool: PathPool; keys: string[] } {
  const pool: PathPool = {};
  for (let i = 0; i < 40000; i++) {
    const L = minLen + rnd(maxLen - minLen + 1);
    const p = randPath(L);
    if (!p) continue;
    const k = `${p.len}-${p.cx}`;
    (pool[k] ??= []).push(p);
  }
  return { pool, keys: Object.keys(pool) };
}

export function pickPath(pool: PathPool, keys: string[]): PathRoute {
  const g = pool[keys[rnd(keys.length)]];
  return g[rnd(g.length)];
}

/** Routes may not share or touch squares. */
export function apart(a: PathRoute, b: PathRoute): boolean {
  const A = new Set(a.cells.map(kc));
  return b.cells.every(([r, c]) => {
    if (A.has(key(r, c))) return false;
    return Object.values(DIRS).every(([dr, dc]) => {
      const nk = key(r + dr, c + dc);
      return !A.has(nk) || !inB(r + dr, c + dc);
    });
  });
}

/** Tradeoff: longer route is ≥2 moves longer and ≥2 turns simpler. */
export function isConflict(a: PathRoute, b: PathRoute): boolean {
  const [L, S] = a.len > b.len ? [a, b] : [b, a];
  return L.len - S.len >= 2 && S.cx - L.cx >= 2;
}

/**
 * Aligned (non-conflict / "random"): one route is strictly shorter and simpler;
 * the other is longer and more complex. No length/complexity tradeoff.
 */
export function isAligned(a: PathRoute, b: PathRoute): boolean {
  if (a.len === b.len || a.cx === b.cx) return false;
  const aShorter = a.len < b.len;
  const aSimpler = a.cx < b.cx;
  return aShorter === aSimpler;
}

export function genPair(
  type: TrialType,
  pool: PathPool,
  keys: string[],
): [PathRoute, PathRoute] | null {
  for (let i = 0; i < 30000; i++) {
    const a = pickPath(pool, keys);
    const b = pickPath(pool, keys);
    if (!apart(a, b)) continue;
    const ok =
      type === 'conflict' ? isConflict(a, b) : isAligned(a, b);
    if (!ok) continue;
    return [a, b];
  }
  return null;
}
