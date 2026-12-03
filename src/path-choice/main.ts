import {
  N,
  DIRS,
  buildPool,
  dirsOf,
  genPair,
  isConflict,
  kc,
  key,
  rnd,
  same,
  shuffle,
  inB,
} from './paths.js';
import {
  PRIVACY_NOTICE_SHORT,
  PRIVACY_POLICY_BODY,
  PRIVACY_POLICY_TITLE,
} from './privacy.js';
import {
  beaconSave,
  buildSessionPayload,
  isValidTsn,
  persistSession,
} from './session-save.js';
import type {
  Cell,
  Dir,
  PathRoute,
  SessionConfig,
  TrialRow,
  TrialType,
} from './types.js';

const TASK_VERSION = 'path-choice-v1';
const SEED = 'path-choice-v1';
const CFG_IDS = [
  'nTrials',
  'conflictPct',
  'minLen',
  'maxLen',
  'flashMs',
  'reward',
  'moveCost',
  'showScore',
  'dl0',
  'dl1',
] as const;

const $ = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing #${id}`);
  return el as T;
};

const board = $('board');
board.style.setProperty('--n', String(N));
board.innerHTML = Array.from(
  { length: N * N },
  (_, k) => `<div class="c" data-k="${k}" role="gridcell"></div>`,
).join('');
const cellEls = [...board.children] as HTMLElement[];

interface TrialState {
  type: TrialType;
  idx: number;
  paths: [PathRoute, PathRoute];
  user: Cell[];
  actions: string[];
  undos: number;
  invalid: number;
  picks: { p: string; t: number }[];
  chosen: number | null;
  target: number;
  state: 'idle' | 'flash' | 'pick' | 'move' | 'done';
  deadline: number;
  t0: number;
}

let CFG: SessionConfig = {
  pid: 'anon',
  nTrials: 30,
  conflictPct: 50,
  minLen: 3,
  maxLen: 9,
  flashMs: 3000,
  reward: 10,
  moveCost: 0,
  showScore: 'on',
  dl0: 0,
  dl1: 0,
};
let pool: ReturnType<typeof buildPool> = { pool: {}, keys: [] };
let Q: TrialType[] = [];
let qi = 0;
let S: TrialState | null = null;
let data: TrialRow[] = [];
let timers: number[] = [];
let raf = 0;
let score = 0;
let privacyAcknowledged = false;
let clientSessionId =
  typeof crypto !== 'undefined' && 'randomUUID' in crypto
    ? crypto.randomUUID()
    : `sess-${Date.now()}-${Math.random().toString(16).slice(2)}`;
let saveInFlight: Promise<void> | null = null;

$('privacyNotice').textContent = PRIVACY_NOTICE_SHORT;
$('privacyTitle').textContent = PRIVACY_POLICY_TITLE;
$('privacyBody').textContent = PRIVACY_POLICY_BODY;

function fmt(x: number): number {
  return Math.round(x * 10) / 10;
}

function setScore(): void {
  const pts = $('pts');
  pts.textContent = `${fmt(score)} pts`;
  pts.classList.toggle('hide', CFG.showScore === 'off');
}

function setSaveStatus(message: string, kind: 'ok' | 'err' | '' = ''): void {
  for (const id of ['save-status', 'end-save-status'] as const) {
    const el = document.getElementById(id);
    if (!el) continue;
    el.textContent = message;
    el.classList.remove('ok', 'err');
    if (kind) el.classList.add(kind);
  }
}

function render(): void {
  if (!S) return;
  const P = S.paths || [];
  const flash = S.state === 'flash';
  const pathSet = new Set(flash ? P.flatMap((p) => p.cells.map(kc)) : []);
  const starts = new Set(P.map((p) => kc(p.start)));
  const ends = new Set(flash ? P.map((p) => kc(p.cells.at(-1)!)) : []);
  const trail = new Set(S.user.map(kc));
  const me = S.user.length ? kc(S.user.at(-1)!) : -1;
  cellEls.forEach((el, k) => {
    const cl = ['c'];
    if (pathSet.has(k)) cl.push('p');
    if (starts.has(k) && S!.state !== 'done') {
      cl.push('s');
      if (S!.state === 'pick') cl.push('pick');
    }
    if (ends.has(k)) cl.push('x');
    if (k === me) cl.push('me');
    else if (trail.has(k)) cl.push('t');
    el.className = cl.join(' ');
  });
}

function bar(ms: number): void {
  cancelAnimationFrame(raf);
  const b = $('bar');
  const t0 = performance.now();
  if (!(ms > 0)) {
    b.style.width = '0';
    return;
  }
  const step = (): void => {
    const f = Math.min(1, (performance.now() - t0) / ms);
    b.style.width = `${100 - f * 100}%`;
    if (f < 1) raf = requestAnimationFrame(step);
  };
  step();
}

const later = (fn: () => void, ms: number): void => {
  timers.push(window.setTimeout(fn, ms));
};

function clearT(): void {
  timers.forEach(clearTimeout);
  timers = [];
  cancelAnimationFrame(raf);
}

function ov(big: string, t: string, p: string, btn: string, fn: () => void): void {
  $('ovBig').textContent = big;
  $('ovBig').classList.toggle('hide', !big);
  $('ovT').textContent = t;
  $('ovP').textContent = p;
  $('ovB').textContent = btn;
  $('ov').classList.add('on');
  $('ovB').onclick = () => {
    $('ov').classList.remove('on');
    fn();
  };
  $('ovB').focus({ preventScroll: true });
}

function readCfg(): void {
  const v = (id: string) => ($(id as 'pid') as HTMLInputElement).value;
  const n = (id: string) => Math.max(0, +v(id) || 0);
  let minLen = Math.min(9, Math.max(2, n('minLen') || 3));
  let maxLen = Math.min(10, Math.max(3, n('maxLen') || 9));
  if (maxLen < minLen) [minLen, maxLen] = [maxLen, minLen];
  CFG = {
    pid: v('pid').trim() || 'anon',
    nTrials: n('nTrials') || 30,
    conflictPct: Math.min(100, n('conflictPct')),
    minLen,
    maxLen,
    flashMs: n('flashMs') || 3000,
    reward: n('reward'),
    moveCost: n('moveCost'),
    showScore: (v('showScore') as 'on' | 'off') || 'on',
    dl0: n('dl0'),
    dl1: n('dl1'),
  };
  try {
    localStorage.setItem(
      'pct-cfg',
      JSON.stringify(Object.fromEntries(CFG_IDS.map((i) => [i, v(i)]))),
    );
  } catch {
    /* ignore */
  }
}

try {
  const c = JSON.parse(localStorage.getItem('pct-cfg') || 'null') as Record<
    string,
    string
  > | null;
  if (c) for (const id of CFG_IDS) if (c[id] != null) ($(id) as HTMLInputElement).value = c[id];
} catch {
  /* ignore */
}

$('reward').oninput = () => {
  $('ptsTxt').textContent = ($('reward') as HTMLInputElement).value || '0';
};
$('ptsTxt').textContent = ($('reward') as HTMLInputElement).value;

function updateStartEnabled(): void {
  const ack = ($('privacyAck') as HTMLInputElement).checked;
  privacyAcknowledged = ack;
  ($('startBtn') as HTMLButtonElement).disabled = !ack;
}

$('privacyAck').addEventListener('change', updateStartEnabled);
updateStartEnabled();

function openPrivacy(e?: Event): void {
  e?.preventDefault();
  $('privacyModal').classList.add('on');
  $('privacyClose').focus();
}
function closePrivacy(): void {
  $('privacyModal').classList.remove('on');
}
$('privacyLink').addEventListener('click', openPrivacy);
$('privacyClose').addEventListener('click', closePrivacy);
$('privacyModal').addEventListener('click', (e) => {
  if (e.target === $('privacyModal')) closePrivacy();
});

function currentPayload(completed: boolean) {
  return buildSessionPayload({
    clientSessionId,
    seed: SEED,
    participantIndex: CFG.pid,
    phase: 'session',
    completed,
    score: fmt(score),
    taskVersion: TASK_VERSION,
    config: CFG,
    trials: data,
    moves: [],
    analysis: completed
      ? {
          total_points: fmt(score),
          exact_routes: data.filter((d) => d.exact).length,
          chose_simpler_rate: rateBool(data, 'chose_simpler'),
          chose_shorter_rate: rateBool(data, 'chose_shorter'),
        }
      : null,
    privacyAcknowledged,
  });
}

function rateBool(rows: TrialRow[], field: 'chose_simpler' | 'chose_shorter'): number | null {
  const v = rows.filter((d) => d[field] !== '');
  if (!v.length) return null;
  return v.filter((d) => d[field] === true).length / v.length;
}

async function save(completed: boolean): Promise<void> {
  const payload = currentPayload(completed);
  const run = () => persistSession(payload, setSaveStatus);
  saveInFlight = (saveInFlight ?? Promise.resolve()).then(run, run);
  await saveInFlight;
}

function start(): void {
  const err = $('intake-error');
  err.textContent = '';
  if (!($('privacyAck') as HTMLInputElement).checked) {
    err.textContent = 'Acknowledge the privacy notice before starting.';
    return;
  }
  readCfg();
  if (!isValidTsn(CFG.pid)) {
    err.textContent = 'Participant TSN must be exactly 9 digits.';
    return;
  }
  pool = buildPool(CFG.minLen, CFG.maxLen);
  data = [];
  score = 0;
  qi = 0;
  clientSessionId =
    typeof crypto !== 'undefined' && 'randomUUID' in crypto
      ? crypto.randomUUID()
      : `sess-${Date.now()}`;
  setScore();
  const nc = Math.round((CFG.nTrials * CFG.conflictPct) / 100);
  Q = shuffle(
    Array.from({ length: CFG.nTrials }, (_, i) =>
      i < nc ? ('conflict' as const) : ('random' as const),
    ),
  );
  $('intro').classList.add('hide');
  $('end').classList.add('hide');
  $('game').classList.remove('hide');
  S = {
    type: 'random',
    idx: 0,
    paths: [
      { start: [0, 0], dirs: '', cells: [[0, 0]], len: 0, turns: 0, cx: 0 },
      { start: [0, 0], dirs: '', cells: [[0, 0]], len: 0, turns: 0, cx: 0 },
    ],
    user: [],
    actions: [],
    undos: 0,
    invalid: 0,
    picks: [],
    chosen: null,
    target: 0,
    state: 'idle',
    deadline: 0,
    t0: 0,
  };
  render();
  $('chip').textContent = 'Ready';
  $('msg').textContent = '';
  bar(0);
  ov(
    '',
    'Ready?',
    'Two routes will flash on the board. When it clears, tap the start of one route and walk it to its end.',
    'Begin',
    next,
  );
}

function next(): void {
  clearT();
  if (qi >= Q.length) {
    void finishSession();
    return;
  }
  const type = Q[qi++];
  const pair = genPair(type, pool.pool, pool.keys);
  if (!pair) {
    console.warn('No pair found for', type);
    next();
    return;
  }
  S = {
    type,
    idx: qi,
    paths: pair,
    user: [],
    actions: [],
    undos: 0,
    invalid: 0,
    picks: [],
    chosen: null,
    target: rnd(2),
    state: 'flash',
    deadline: 0,
    t0: 0,
  };
  S.deadline =
    CFG.dl0 > 0
      ? Math.round(
          Q.length > 1
            ? CFG.dl0 + ((CFG.dl1 - CFG.dl0) * (qi - 1)) / (Q.length - 1)
            : CFG.dl0,
        )
      : 0;
  $('chip').textContent = `Trial ${qi}/${Q.length}`;
  $('msg').textContent = 'Look at both routes';
  render();
  bar(CFG.flashMs);
  later(() => {
    if (!S) return;
    S.state = 'pick';
    S.t0 = performance.now();
    $('msg').textContent = 'Tap a start to choose';
    render();
    if (S.deadline > 0) {
      bar(S.deadline);
      later(() => end('timeout'), S.deadline);
    } else bar(0);
  }, CFG.flashMs);
}

function shake(): void {
  if (!S) return;
  S.invalid++;
  board.classList.remove('shake');
  void board.offsetWidth;
  board.classList.add('shake');
}

function log(a: string): void {
  if (!S) return;
  S.actions.push(`${a}@${Math.round(performance.now() - S.t0)}`);
}

const lbl = (i: number): string => 'AB'[i];

function pick(i: number): void {
  if (!S) return;
  S.chosen = i;
  S.picks.push({ p: lbl(i), t: Math.round(performance.now() - S.t0) });
  S.user = [S.paths[i].start.slice() as Cell];
  S.state = 'move';
  log(`P${lbl(i)}`);
  $('msg').textContent = 'Walk your route to its end';
  render();
}

function back(): void {
  if (!S || S.state !== 'move') return;
  if (S.user.length < 2) {
    S.user = [];
    S.chosen = null;
    S.state = 'pick';
    S.undos++;
    log('B');
    $('msg').textContent = 'Tap a start to choose';
    render();
    return;
  }
  S.user.pop();
  S.undos++;
  log('B');
  render();
}

function move(ch: Dir): void {
  if (!S) return;
  if (S.state === 'pick') return shake();
  if (S.state !== 'move') return;
  const cur = S.user.at(-1)!;
  const step = DIRS[ch];
  const nx: Cell = [cur[0] + step[0], cur[1] + step[1]];
  const prev = S.user.at(-2);
  if (prev && same(prev, nx)) return back();
  const occ = new Set(S.user.map(kc));
  if (!inB(...nx) || occ.has(kc(nx))) return shake();
  S.user.push(nx);
  log(ch);
  render();
  if (S.paths.some((p) => same(p.cells.at(-1)!, nx))) end('reached');
}

function end(outcome: 'reached' | 'timeout' | 'gave-up'): void {
  if (!S || (S.state !== 'move' && S.state !== 'pick')) return;
  S.state = 'done';
  clearT();
  bar(0);
  const [A, B] = S.paths;
  const ud = dirsOf(S.user);
  const ch = S.chosen;
  const cp = ch == null ? null : S.paths[ch];
  const cmp = (x: number, y: number) => (x < y ? 'A' : y < x ? 'B' : 'equal');
  const shorter = cmp(A.len, B.len);
  const simpler = cmp(A.cx, B.cx);
  const T = S.paths[S.target];
  const O = S.paths[1 - S.target];
  const tg = lbl(S.target);
  const exact = !!cp && outcome === 'reached' && ud === cp.dirs;
  const earned = exact ? Math.max(0, CFG.reward - CFG.moveCost * cp!.len) : 0;
  score += earned;
  const sq = (p: PathRoute) => p.start.join(',');
  const chosenL = ch == null ? 'none' : lbl(ch);
  const r: TrialRow = {
    participant: CFG.pid,
    trial: S.idx,
    trial_type: S.type,
    conflict: isConflict(A, B),
    flash_ms: CFG.flashMs,
    deadline_ms: S.deadline || '',
    a_start: sq(A),
    a_dirs: A.dirs,
    a_len: A.len,
    a_complexity: A.cx,
    b_start: sq(B),
    b_dirs: B.dirs,
    b_len: B.len,
    b_complexity: B.cx,
    shorter,
    simpler,
    target: tg,
    target_length: T.len < O.len ? 'shorter' : T.len > O.len ? 'longer' : 'same',
    target_complexity:
      T.cx < O.cx ? 'simpler' : T.cx > O.cx ? 'more complex' : 'same',
    initial_choice: S.picks[0]?.p || 'none',
    choice: chosenL,
    chose_shorter: shorter === 'equal' || ch == null ? '' : chosenL === shorter,
    chose_simpler: simpler === 'equal' || ch == null ? '' : chosenL === simpler,
    chose_target: ch == null ? '' : chosenL === tg,
    user_dirs: ud,
    outcome,
    exact,
    points: fmt(earned),
    total_points: fmt(score),
    pick_rt: S.picks[0]?.t ?? '',
    total_rt: S.actions.length ? +S.actions.at(-1)!.split('@')[1] : '',
    switches: Math.max(0, S.picks.length - 1),
    undos: S.undos,
    invalid_presses: S.invalid,
    actions: S.actions.join(' '),
    timestamp: new Date().toISOString(),
  };
  data.push(r);
  setScore();
  void save(qi >= Q.length);
  const t =
    exact
      ? 'Route complete'
      : outcome === 'timeout'
        ? "Time's up"
        : outcome === 'gave-up'
          ? 'Trial skipped'
          : 'Off the route';
  const p = exact
    ? 'You walked the route exactly.'
    : outcome === 'reached'
      ? 'You reached an end, but not along the route you picked.'
      : 'No points this trial.';
  const last = qi >= Q.length;
  later(
    () =>
      CFG.showScore === 'on'
        ? ov(`+${fmt(earned)}`, t, p, last ? 'Finish' : 'Next trial', next)
        : ov(
            '',
            'Trial complete',
            `${qi} of ${Q.length} done.`,
            last ? 'Finish' : 'Next trial',
            next,
          ),
    250,
  );
}

function pct(a: number, b: number): string {
  return b ? `${Math.round((100 * a) / b)}%` : '–';
}

async function finishSession(): Promise<void> {
  S = null;
  $('game').classList.add('hide');
  $('end').classList.remove('hide');
  const pl = (n: number, w: string) => `${n} ${w}${n === 1 ? '' : 's'}`;
  const ex = data.filter((d) => d.exact).length;
  $('endSub').textContent = `Participant ${CFG.pid} · ${pl(data.length, 'trial')} · ${pl(fmt(score), 'point')} · ${pl(ex, 'route')} walked exactly`;
  const rate = (x: TrialRow[], f: 'chose_simpler' | 'chose_shorter' | 'chose_target') => {
    const v = x.filter((d) => d[f] !== '');
    return `${pct(v.filter((d) => d[f]).length, v.length)}<span class="small"> of ${v.length}</span>`;
  };
  const row = (name: string, x: TrialRow[]) =>
    `<tr><td>${name}</td><td class="n">${x.length}</td><td class="n">${rate(x, 'chose_simpler')}</td><td class="n">${rate(x, 'chose_shorter')}</td><td class="n">${pct(x.filter((d) => d.exact).length, x.length)}</td><td class="n">${x.filter((d) => d.outcome === 'timeout').length}</td></tr>`;
  $('tType').innerHTML =
    row('All trials', data) +
    row('Conflict (longer route is simpler)', data.filter((d) => d.conflict)) +
    row('Other pairs', data.filter((d) => !d.conflict));
  const trow = (name: string, x: TrialRow[]) =>
    `<tr><td>${name}</td><td class="n">${x.length}</td><td class="n">${rate(x, 'chose_target')}</td></tr>`;
  const by = (f: keyof TrialRow, v: string) => data.filter((d) => d[f] === v);
  $('tTarget').innerHTML =
    trow('All trials', data) +
    trow('Target was simpler', by('target_complexity', 'simpler')) +
    trow('Target was more complex', by('target_complexity', 'more complex')) +
    trow('Target was equally complex', by('target_complexity', 'same')) +
    trow('Target was shorter', by('target_length', 'shorter')) +
    trow('Target was longer', by('target_length', 'longer')) +
    trow('Target was the same length', by('target_length', 'same'));
  ($('out') as HTMLTextAreaElement).value = toCsv();
  await save(true);
}

function toCsv(): string {
  if (!data.length) return '';
  const cols = Object.keys(data[0]) as (keyof TrialRow)[];
  const q = (v: unknown) => {
    const s = String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [cols.join(','), ...data.map((r) => cols.map((c) => q(r[c])).join(','))].join(
    '\n',
  );
}

async function copy(txt: string): Promise<void> {
  try {
    await navigator.clipboard.writeText(txt);
    $('cpMsg').textContent = 'Copied.';
  } catch {
    const out = $('out') as HTMLTextAreaElement;
    out.value = txt;
    out.select();
    $('cpMsg').textContent = 'Select-all and copy from the box below.';
  }
}

$('startBtn').onclick = start;
$('again').onclick = () => {
  $('end').classList.add('hide');
  $('intro').classList.remove('hide');
  ($('privacyAck') as HTMLInputElement).checked = false;
  updateStartEnabled();
};
$('cpCsv').onclick = () => void copy(toCsv());
$('cpJson').onclick = () => void copy(JSON.stringify(data, null, 1));
document.querySelectorAll('.pad button[data-d]').forEach((b) => {
  (b as HTMLButtonElement).onclick = () => move((b as HTMLButtonElement).dataset.d as Dir);
});
$('backBtn').onclick = back;
$('doneBtn').onclick = () => end('gave-up');
board.addEventListener('click', (e) => {
  const el = (e.target as HTMLElement).closest('.c') as HTMLElement | null;
  if (!el || !S) return;
  const k = +el.dataset.k!;
  const r = Math.floor(k / N);
  const c = k % N;
  if (S.state === 'pick') {
    const i = S.paths.findIndex((p) => kc(p.start) === k);
    if (i >= 0) pick(i);
    else shake();
    return;
  }
  if (S.state !== 'move') return;
  const cur = S.user.at(-1)!;
  const dr = r - cur[0];
  const dc = c - cur[1];
  if (Math.abs(dr) + Math.abs(dc) !== 1) return;
  move(dr < 0 ? 'U' : dr > 0 ? 'D' : dc < 0 ? 'L' : 'R');
});

const KM: Record<string, Dir> = {
  ArrowUp: 'U',
  ArrowDown: 'D',
  ArrowLeft: 'L',
  ArrowRight: 'R',
  w: 'U',
  s: 'D',
  a: 'L',
  d: 'R',
  W: 'U',
  S: 'D',
  A: 'L',
  D: 'R',
};
const BK = new Set(['Backspace', 'z', 'Z']);
document.addEventListener('keydown', (e) => {
  if ($('privacyModal').classList.contains('on')) {
    if (e.key === 'Escape') {
      e.preventDefault();
      closePrivacy();
    }
    return;
  }
  if ($('game').classList.contains('hide')) return;
  if ($('ov').classList.contains('on')) {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      $('ovB').click();
    }
    return;
  }
  if (KM[e.key]) {
    e.preventDefault();
    move(KM[e.key]);
  } else if (BK.has(e.key)) {
    e.preventDefault();
    back();
  }
});

window.addEventListener('pagehide', () => {
  if (!data.length) return;
  beaconSave(currentPayload(qi >= Q.length && Q.length > 0));
});

// silence unused key import for tree-shaking clarity in strict builds
void key;
