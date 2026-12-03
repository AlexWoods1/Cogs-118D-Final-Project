/**
 * Pull path-choice (and legacy) sessions from Neon into Data/.
 *
 * Usage:
 *   node scripts/export-sessions.mjs          # completed sessions
 *   node scripts/export-sessions.mjs --all    # every row
 *   node scripts/export-sessions.mjs 200178425
 *
 * Requires DATABASE_URL (e.g. via .env.local from `vercel env pull`).
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { neon } from '@neondatabase/serverless';

function loadEnvFile(path) {
  if (!existsSync(path)) return;
  for (const line of readFileSync(path, 'utf8').split(/\r?\n/)) {
    if (!line || line.startsWith('#')) continue;
    const eq = line.indexOf('=');
    if (eq <= 0) continue;
    const key = line.slice(0, eq).trim();
    let value = line.slice(eq + 1).trim();
    if (
      (value.startsWith('"') && value.endsWith('"')) ||
      (value.startsWith("'") && value.endsWith("'"))
    ) {
      value = value.slice(1, -1);
    }
    if (!(key in process.env)) process.env[key] = value;
  }
}

loadEnvFile(resolve('.env.local'));

if (!process.env.DATABASE_URL) {
  console.error('DATABASE_URL missing. Run: vercel env pull .env.local --yes');
  process.exit(1);
}

const sql = neon(process.env.DATABASE_URL);
const args = process.argv.slice(2);
const includeAll = args.includes('--all');
const targets = args.filter((arg) => arg !== '--all');
const rows =
  targets.length > 0
    ? await sql`
        SELECT participant_index, seed, phase, completed, trial_count, score, task_version, updated_at, payload
        FROM pilot_sessions
        WHERE participant_index = ANY(${targets})
        ORDER BY updated_at DESC
      `
    : includeAll
      ? await sql`
          SELECT participant_index, seed, phase, completed, trial_count, score, task_version, updated_at, payload
          FROM pilot_sessions
          ORDER BY updated_at DESC
        `
      : await sql`
          SELECT participant_index, seed, phase, completed, trial_count, score, task_version, updated_at, payload
          FROM pilot_sessions
          WHERE completed = TRUE
          ORDER BY updated_at DESC
        `;

mkdirSync('Data', { recursive: true });

for (const row of rows) {
  const payload =
    row.payload && typeof row.payload === 'object' ? row.payload : {};
  const score =
    row.score != null
      ? Number(row.score)
      : Number(payload.score ?? payload.total_points ?? 0);
  const taskVersion = row.task_version || payload.taskVersion || 'unknown';
  const out = {
    participant_index: row.participant_index,
    seed: row.seed,
    phase: row.phase,
    completed: row.completed,
    trial_count: row.trial_count,
    score,
    task_version: taskVersion,
    updated_at: row.updated_at,
    ...payload,
    score,
    taskVersion: payload.taskVersion || taskVersion,
  };
  const prefix =
    String(taskVersion).startsWith('path-choice') || payload.a_complexity != null
      ? 'path-choice'
      : 'maze-pilot';
  // Prefer seed from row; path-choice uses path-choice-v1.
  const path = `Data/${prefix}-log-${row.seed}-${row.participant_index}.json`;
  writeFileSync(path, JSON.stringify(out, null, 2));
  const trials = Array.isArray(out.trials) ? out.trials : [];
  console.log(`=== TSN ${row.participant_index} ===`);
  console.log(
    `updated ${row.updated_at} · task ${taskVersion} · score ${score} · trials ${trials.length}`,
  );
  if (out.analysis) {
    console.log('analysis', JSON.stringify(out.analysis, null, 2));
  }
  if (trials.length && trials[0] && 'points' in trials[0]) {
    console.log(
      'scores',
      JSON.stringify(
        trials.map((t) => ({
          trial: t.trial,
          type: t.trial_type,
          choice: t.choice,
          exact: t.exact,
          points: t.points,
          total: t.total_points,
        })),
        null,
        2,
      ),
    );
  }
  console.log('wrote', path);
}

console.log(`exported ${rows.length} session(s)`);
