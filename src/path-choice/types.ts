/** Shared types for the path-choice task. */

export type Dir = 'U' | 'D' | 'L' | 'R';
export type TrialType = 'conflict' | 'random';
export type Outcome = 'reached' | 'timeout' | 'gave-up';
export type Cell = [number, number];

export interface PathRoute {
  start: Cell;
  dirs: string;
  cells: Cell[];
  len: number;
  turns: number;
  cx: number;
}

export interface SessionConfig {
  pid: string;
  nTrials: number;
  conflictPct: number;
  minLen: number;
  maxLen: number;
  flashMs: number;
  /** ms of blank board after flash before pick. */
  postFlashDelayMs: number;
  reward: number;
  moveCost: number;
  showScore: 'on' | 'off';
  dl0: number;
  dl1: number;
}

export interface TrialRow {
  participant: string;
  trial: number;
  trial_type: TrialType;
  conflict: boolean;
  flash_ms: number;
  deadline_ms: number | '';
  a_start: string;
  a_dirs: string;
  a_len: number;
  a_complexity: number;
  b_start: string;
  b_dirs: string;
  b_len: number;
  b_complexity: number;
  shorter: string;
  simpler: string;
  target: string;
  target_length: string;
  target_complexity: string;
  initial_choice: string;
  choice: string;
  chose_shorter: boolean | '';
  chose_simpler: boolean | '';
  chose_target: boolean | '';
  user_dirs: string;
  outcome: Outcome;
  exact: boolean;
  points: number;
  total_points: number;
  pick_rt: number | '';
  total_rt: number | '';
  switches: number;
  undos: number;
  invalid_presses: number;
  actions: string;
  timestamp: string;
}

/** Compact trial persisted to Neon / Data exports (derived fields omitted). */
export interface CompactTrial {
  trial: number;
  trial_type: TrialType;
  a_start: string;
  a_dirs: string;
  b_start: string;
  b_dirs: string;
  target: string;
  choice: string;
  outcome: Outcome;
  actions: string;
  timestamp: string;
  initial_choice?: string;
  undos?: number;
  invalid_presses?: number;
  switches?: number;
  deadline_ms?: number;
}

/** Stored trial may be compact (DB) or full (in-memory / legacy). */
export type StoredTrial = TrialRow | CompactTrial;

export interface SessionPayload {
  clientSessionId: string;
  seed: string;
  participantIndex: string;
  phase: 'session';
  completed: boolean;
  score: number;
  taskVersion: string;
  /** Session knobs without repeating participant id. */
  config: Omit<SessionConfig, 'pid'> & { pid?: string };
  trials: StoredTrial[];
  analysis: Record<string, unknown> | null;
  privacyAcknowledged: boolean;
}
