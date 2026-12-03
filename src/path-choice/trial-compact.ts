/**
 * Compact trial rows for DB/export. Drop fields that are session-level or
 * recoverable from starts/dirs/choice/actions.
 */
import type { CompactTrial, Outcome, TrialRow, TrialType } from './types.js';

export type { CompactTrial };

function turns(dirs: string): number {
  let n = 0;
  for (let i = 1; i < dirs.length; i++) if (dirs[i] !== dirs[i - 1]) n++;
  return n;
}

function complexity(dirs: string): number {
  return turns(dirs);
}

function cmp(x: number, y: number): string {
  return x < y ? 'A' : y < x ? 'B' : 'equal';
}

function userDirsFromActions(actions: string): string {
  if (!actions) return '';
  return actions
    .split(/\s+/)
    .filter((tok) => /^[UDLR]@/.test(tok))
    .map((tok) => tok[0])
    .join('');
}

function pickRtFromActions(actions: string): number | '' {
  const m = /\bP[AB]@(\d+)/.exec(actions);
  return m ? +m[1] : '';
}

function totalRtFromActions(actions: string): number | '' {
  const parts = actions.trim().split(/\s+/).filter(Boolean);
  if (!parts.length) return '';
  const last = parts.at(-1)!;
  const at = last.indexOf('@');
  return at >= 0 ? +last.slice(at + 1) : '';
}

/** Slim trial for storage / network. */
export function compactTrial(row: TrialRow): CompactTrial {
  const out: CompactTrial = {
    trial: row.trial,
    trial_type: row.trial_type,
    a_start: row.a_start,
    a_dirs: row.a_dirs,
    b_start: row.b_start,
    b_dirs: row.b_dirs,
    target: row.target,
    choice: row.choice,
    outcome: row.outcome,
    actions: row.actions,
    timestamp: row.timestamp,
  };
  if (row.initial_choice && row.initial_choice !== row.choice) {
    out.initial_choice = row.initial_choice;
  }
  if (row.undos) out.undos = row.undos;
  if (row.invalid_presses) out.invalid_presses = row.invalid_presses;
  if (row.switches) out.switches = row.switches;
  if (typeof row.deadline_ms === 'number' && row.deadline_ms > 0) {
    out.deadline_ms = row.deadline_ms;
  }
  return out;
}

export interface ExpandOpts {
  participant?: string;
  flashMs?: number;
  reward?: number;
  moveCost?: number;
  /** Running total before this trial (for total_points). */
  priorPoints?: number;
}

/** Expand compact or legacy rows into the full analysis shape. */
export function expandTrial(
  raw: CompactTrial | TrialRow | Record<string, unknown>,
  opts: ExpandOpts = {},
): TrialRow {
  const flashMs = opts.flashMs ?? 2750;
  const reward = opts.reward ?? 10;
  const moveCost = opts.moveCost ?? 0;
  const prior = opts.priorPoints ?? 0;

  // Legacy full row: already has derived fields.
  if ('a_complexity' in raw && 'points' in raw && 'chose_simpler' in raw) {
    return raw as TrialRow;
  }

  const aDirs = String(raw.a_dirs ?? '');
  const bDirs = String(raw.b_dirs ?? '');
  const aLen = aDirs.length;
  const bLen = bDirs.length;
  const aCx = complexity(aDirs);
  const bCx = complexity(bDirs);
  const shorter = cmp(aLen, bLen);
  const simpler = cmp(aCx, bCx);
  const choice = String(raw.choice ?? 'none');
  const target = String(raw.target ?? 'A');
  const actions = String(raw.actions ?? '');
  const userDirs = userDirsFromActions(actions);
  const outcome = (raw.outcome as Outcome) || 'gave-up';
  const chosenDirs =
    choice === 'A' ? aDirs : choice === 'B' ? bDirs : '';
  const exact = !!chosenDirs && outcome === 'reached' && userDirs === chosenDirs;
  const points = exact
    ? Math.max(0, reward - moveCost * chosenDirs.length)
    : 0;
  const tLen = target === 'A' ? aLen : bLen;
  const oLen = target === 'A' ? bLen : aLen;
  const tCx = target === 'A' ? aCx : bCx;
  const oCx = target === 'A' ? bCx : aCx;

  return {
    participant: opts.participant ?? '',
    trial: Number(raw.trial) || 0,
    trial_type: (raw.trial_type as TrialType) || 'random',
    conflict: raw.trial_type === 'conflict',
    flash_ms: flashMs,
    deadline_ms:
      typeof raw.deadline_ms === 'number' && raw.deadline_ms > 0
        ? raw.deadline_ms
        : '',
    a_start: String(raw.a_start ?? ''),
    a_dirs: aDirs,
    a_len: aLen,
    a_complexity: aCx,
    b_start: String(raw.b_start ?? ''),
    b_dirs: bDirs,
    b_len: bLen,
    b_complexity: bCx,
    shorter,
    simpler,
    target,
    target_length: tLen < oLen ? 'shorter' : tLen > oLen ? 'longer' : 'same',
    target_complexity:
      tCx < oCx ? 'simpler' : tCx > oCx ? 'more complex' : 'same',
    initial_choice: String(
      raw.initial_choice ?? (choice === 'none' ? 'none' : choice),
    ),
    choice,
    chose_shorter: shorter === 'equal' || choice === 'none' ? '' : choice === shorter,
    chose_simpler: simpler === 'equal' || choice === 'none' ? '' : choice === simpler,
    chose_target: choice === 'none' ? '' : choice === target,
    user_dirs: userDirs,
    outcome,
    exact,
    points,
    total_points: prior + points,
    pick_rt: pickRtFromActions(actions),
    total_rt: totalRtFromActions(actions),
    switches: Number(raw.switches ?? 0),
    undos: Number(raw.undos ?? 0),
    invalid_presses: Number(raw.invalid_presses ?? 0),
    actions,
    timestamp: String(raw.timestamp ?? ''),
  };
}

export function expandTrials(
  trials: Array<CompactTrial | TrialRow | Record<string, unknown>>,
  opts: ExpandOpts = {},
): TrialRow[] {
  let prior = 0;
  const out: TrialRow[] = [];
  for (const raw of trials) {
    const row = expandTrial(raw, { ...opts, priorPoints: prior });
    prior = row.total_points;
    out.push(row);
  }
  return out;
}
