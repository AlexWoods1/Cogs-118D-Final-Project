import type { SessionPayload } from './types.js';

const PARTICIPANT_RE = /^\d{9}$/;

export function isValidTsn(value: string): boolean {
  return PARTICIPANT_RE.test(value.trim());
}

export function buildSessionPayload(partial: SessionPayload): SessionPayload {
  return {
    ...partial,
    phase: 'session',
    moves: Array.isArray(partial.moves) ? partial.moves : [],
  };
}

export async function persistSession(
  payload: SessionPayload,
  setStatus: (message: string, kind?: 'ok' | 'err' | '') => void,
): Promise<void> {
  if (typeof window === 'undefined') return;
  if (window.location.protocol === 'file:') {
    setStatus('This page is offline, so the session cannot be saved.', 'err');
    return;
  }
  if (!isValidTsn(payload.participantIndex)) {
    setStatus('Participant TSN must be exactly 9 digits to save.', 'err');
    return;
  }
  setStatus(
    payload.completed
      ? 'Saving completed session…'
      : `Saving trial ${payload.trials.length}…`,
    '',
  );
  try {
    const response = await fetch('/api/sessions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!response.ok) {
      let detail = `HTTP ${response.status}`;
      try {
        const errBody = (await response.json()) as { error?: string };
        if (errBody?.error) detail = errBody.error;
      } catch {
        /* ignore */
      }
      throw new Error(detail);
    }
    setStatus(
      payload.completed
        ? 'Saved to database.'
        : `Saved trial ${payload.trials.length}.`,
      'ok',
    );
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    setStatus(`Autosave failed: ${reason}.`, 'err');
  }
}

export function beaconSave(payload: SessionPayload): void {
  if (typeof window === 'undefined') return;
  if (window.location.protocol === 'file:') return;
  const body = JSON.stringify(payload);
  if (body.length > 60_000) return;
  try {
    navigator.sendBeacon('/api/sessions', new Blob([body], { type: 'application/json' }));
  } catch {
    /* best-effort */
  }
}
