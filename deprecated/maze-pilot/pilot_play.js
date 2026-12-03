/** @typedef {[number, number]} Cell */
/** @typedef {[Cell, Cell]} Edge */
/** @typedef {'learned' | 'novel' | 'mixed' | 'incomplete'} RouteChoice */
/** @typedef {'learned' | 'novel' | 'dead_end'} FirstStep */
/**
 * @typedef {{
 *   label: string,
 *   stage: 'practice' | 'test',
 *   path_color: 'green' | 'yellow' | 'red',
 *   mirrored: boolean,
 *   guidance: 'flash',
 *   display_ms: number,
 *   card_title: string | null,
 *   card_body: string | null,
 *   learned_route: Cell[],
 *   novel_route: Cell[] | null,
 *   edges: Edge[]
 * }} PlayTrial
 */
/**
 * @typedef {{
 *   seed: string,
 *   participantIndex: string,
 *   phase: string,
 *   width: number,
 *   height: number,
 *   start: Cell,
 *   goal: Cell,
 *   trials: PlayTrial[],
 *   schedulesByIndex: Record<string, PlayTrial[]>
 * }} PlayData
 */

/**
 * @param {string} id
 * @returns {HTMLElement}
 */
function byId(id) {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Missing element ${id}`);
  return element;
}

const data = /** @type {PlayData} */ (JSON.parse(byId('data').textContent ?? ''));
const instructions = byId('instructions');
const play = byId('play');
const card = byId('card');
const boardWrap = byId('board-wrap');
const canvas = /** @type {HTMLCanvasElement} */ (byId('board'));
const startButton = /** @type {HTMLButtonElement} */ (byId('start'));
const restartButton = /** @type {HTMLButtonElement} */ (byId('restart'));
const cardContinue = /** @type {HTMLButtonElement} */ (byId('card-continue'));
const tsnInput = /** @type {HTMLInputElement} */ (byId('participant-tsn'));
const intakeError = byId('intake-error');
const saveStatus = byId('save-status');
const palette = getComputedStyle(document.documentElement);

let sessionStarted = false;
let cardPending = false;
let clientSessionId =
  typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
    ? crypto.randomUUID()
    : `local-${Date.now()}-${Math.random().toString(16).slice(2)}`;
/** @type {Promise<void> | null} */
let saveInFlight = null;
let trialIndex = 0;
let trialAttempt = 0;
let moveIndex = 0;
/** @type {Cell} */
let position = [...data.start];
/** @type {Cell[]} */
let path = [[...data.start]];
/** @type {Set<string>} */
let openEdges = new Set();
let trialDone = false;
let showingFlash = false;
/** @type {number | null} */
let flashTimer = null;
/** @type {number | null} */
let advanceTimer = null;
/** @type {number | null} */
let responseTimer = null;
/** @type {number | null} */
let responseFrame = null;
let timedOut = false;
const RESPONSE_MS = 10000;
/** @type {RouteChoice | null} */
let routeChoice = null;
/** @type {FirstStep | null} */
let firstStep = null;
/** @type {Record<string, unknown>[]} */
const logs = [];
/** @type {Record<string, unknown>[]} */
const moveRows = [];

/**
 * @param {string} name
 * @returns {string}
 */
function color(name) {
  return palette.getPropertyValue(name).trim();
}

/**
 * @param {Cell} first
 * @param {Cell} second
 * @returns {string}
 */
function edgeKey(first, second) {
  return [String(first), String(second)].sort().join('|');
}

/**
 * @param {Cell} cell
 * @returns {Cell}
 */
function center([x, y]) {
  return [x + 0.5, y + 0.5];
}

/** @returns {PlayTrial} */
function currentTrial() {
  const trial = data.trials[trialIndex];
  if (!trial) throw new Error('No current trial');
  return trial;
}

/**
 * @param {Cell[]} walked
 * @returns {Cell[]}
 */
function stripBacktracks(walked) {
  /** @type {Cell[]} */
  const kept = [];
  for (const cell of walked) {
    if (kept.length >= 2 && String(kept[kept.length - 2]) === String(cell)) kept.pop();
    else kept.push(cell);
  }
  return kept;
}

/**
 * @param {Cell[]} left
 * @param {Cell[] | null | undefined} right
 * @returns {boolean}
 */
function sameRoute(left, right) {
  if (!right || left.length !== right.length) return false;
  return left.every((cell, index) => String(cell) === String(right[index]));
}

/**
 * @param {Cell[]} walked
 * @param {PlayTrial} trial
 * @returns {RouteChoice}
 */
function classifyRoute(walked, trial) {
  const stripped = stripBacktracks(walked);
  const goal = data.goal;
  if (!stripped.length || String(stripped[stripped.length - 1]) !== String(goal)) {
    return 'incomplete';
  }
  if (sameRoute(stripped, trial.learned_route)) return 'learned';
  if (sameRoute(stripped, trial.novel_route)) return 'novel';
  return 'mixed';
}

/**
 * @param {Cell} step
 * @param {PlayTrial} trial
 * @returns {FirstStep}
 */
function classifyFirstStep(step, trial) {
  if (String(step) === String(trial.learned_route[1])) return 'learned';
  if (trial.novel_route && String(step) === String(trial.novel_route[1])) return 'novel';
  return 'dead_end';
}

/** @param {PlayTrial} trial */
function loadOpenEdges(trial) {
  openEdges = new Set(trial.edges.map(([first, second]) => edgeKey(first, second)));
}

/**
 * @param {Cell} first
 * @param {Cell} second
 * @returns {boolean}
 */
function canMove(first, second) {
  return openEdges.has(edgeKey(first, second));
}

/**
 * @param {CanvasRenderingContext2D} ctx
 * @param {Cell[]} points
 * @param {string} ink
 * @param {number} width
 */
function stroke(ctx, points, ink, width) {
  if (points.length < 2) return;
  ctx.beginPath();
  ctx.moveTo(points[0][0], points[0][1]);
  for (const point of points.slice(1)) ctx.lineTo(point[0], point[1]);
  ctx.strokeStyle = ink;
  ctx.lineWidth = width;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.stroke();
}

/**
 * @param {CanvasRenderingContext2D} ctx
 * @param {Cell} point
 * @param {number} radius
 * @param {string} fill
 * @param {string} ink
 */
function disk(ctx, point, radius, fill, ink) {
  ctx.beginPath();
  ctx.arc(point[0], point[1], radius, 0, Math.PI * 2);
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.lineWidth = 0.06;
  ctx.strokeStyle = ink;
  ctx.stroke();
}

/**
 * @param {CanvasRenderingContext2D} ctx
 * @param {Cell} cell
 * @param {string} fill
 */
function fillCell(ctx, cell, fill) {
  const pad = 0.08;
  ctx.fillStyle = fill;
  ctx.beginPath();
  ctx.roundRect(cell[0] + pad, cell[1] + pad, 1 - pad * 2, 1 - pad * 2, 0.16);
  ctx.fill();
}

/** @param {CanvasRenderingContext2D} ctx */
function drawBoard(ctx) {
  const trial = currentTrial();
  ctx.fillStyle = color('--wall');
  ctx.fillRect(0, 0, data.width, data.height);
  for (let y = 0; y < data.height; y += 1) {
    for (let x = 0; x < data.width; x += 1) fillCell(ctx, [x, y], '#1c2c3a');
  }
  if (!showingFlash) return;
  const ink = color(`--${trial.path_color}`);
  for (const cell of trial.learned_route) fillCell(ctx, cell, ink);
  for (const cell of trial.novel_route ?? []) fillCell(ctx, cell, color('--novel'));
}

/**
 * @param {CanvasRenderingContext2D} ctx
 * @param {Cell} cell
 * @param {string} label
 */
function drawEndpoint(ctx, cell, label) {
  const point = center(cell);
  const isStart = label === 'S';
  disk(ctx, point, 0.28, isStart ? '#24455d' : '#fff', '#24455d');
  ctx.fillStyle = isStart ? '#fff' : '#24455d';
  ctx.font = '700 0.36px system-ui';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, point[0], point[1]);
}

function redraw() {
  if (cardPending) return;
  const bounds = canvas.getBoundingClientRect();
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(bounds.width * scale);
  canvas.height = Math.round(bounds.height * scale);
  const ctx = canvas.getContext('2d');
  const size = Math.min(
    (canvas.width - 12 * scale) / data.width,
    (canvas.height - 12 * scale) / data.height,
  );
  if (!ctx || size <= 0) return;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = color('--wall');
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.translate((canvas.width - data.width * size) / 2, (canvas.height - data.height * size) / 2);
  ctx.scale(size, size);
  drawBoard(ctx);
  drawEndpoint(ctx, data.start, 'S');
  drawEndpoint(ctx, data.goal, 'G');
  disk(ctx, center(position), 0.2, color('--player'), '#6b2e10');
}

function updateHud() {
  const trial = currentTrial();
  byId('trial-meta').textContent = `Trial ${trialIndex + 1} of ${data.trials.length}`;
  if (cardPending) {
    byId('status').textContent = 'Read the card, then continue.';
  } else if (trialDone) {
    const more = trialIndex + 1 < data.trials.length;
    byId('status').textContent = timedOut
      ? (more ? "Time's up." : 'Session complete.')
      : (more ? 'Goal reached.' : 'Session complete.');
  } else if (showingFlash) {
    byId('status').textContent =
      trial.stage === 'practice'
        ? `Study the ${trial.path_color} path`
        : 'Look at both routes';
  } else if (trial.stage === 'practice') {
    byId('status').textContent = `Walk the ${trial.path_color} path`;
  } else {
    byId('status').textContent = 'Go to the finish';
  }
}

/**
 * @param {Record<string, unknown>} fields
 */
function recordMove(fields) {
  const trial = currentTrial();
  moveIndex += 1;
  moveRows.push({
    seed: data.seed,
    participantIndex: data.participantIndex,
    phase: data.phase,
    trialIndex,
    trialAttempt,
    label: trial.label,
    stage: trial.stage,
    pathColor: trial.path_color,
    guidance: trial.guidance,
    moveIndex,
    event: 'move',
    fromX: fields.fromX,
    fromY: fields.fromY,
    toX: fields.toX ?? null,
    toY: fields.toY ?? null,
    dx: fields.dx ?? null,
    dy: fields.dy ?? null,
    legal: fields.legal,
    routeChoice,
    firstStep,
    reachedGoal: trialDone,
  });
}

/**
 * @param {boolean} reachedGoal
 */
function closeTrial(reachedGoal) {
  clearResponseClock();
  const trial = currentTrial();
  trialDone = true;
  timedOut = !reachedGoal;
  routeChoice = classifyRoute(path, trial);
  logs.push({
    trialIndex,
    label: trial.label,
    stage: trial.stage,
    path_color: trial.path_color,
    guidance: trial.guidance,
    learned_route: trial.learned_route,
    novel_route: trial.novel_route,
    edges: trial.edges,
    routeChoice,
    firstStep,
    path: path.map((cell) => [...cell]),
    reachedGoal,
  });
  updateHud();
  void persistSession();
  const finishedIndex = trialIndex;
  if (trialIndex + 1 >= data.trials.length) {
    renderReport();
    return;
  }
  advanceTimer = window.setTimeout(() => {
    advanceTimer = null;
    if (trialIndex !== finishedIndex || !trialDone) return;
    goNext();
  }, 800);
}

function finishTrial() {
  closeTrial(true);
}

function expireTrial() {
  if (!sessionStarted || cardPending || showingFlash || trialDone) return;
  paintClock(0);
  closeTrial(false);
}

function clearAdvance() {
  if (advanceTimer !== null) {
    window.clearTimeout(advanceTimer);
    advanceTimer = null;
  }
}

function clearResponseClock() {
  if (responseTimer !== null) {
    window.clearTimeout(responseTimer);
    responseTimer = null;
  }
  if (responseFrame !== null) {
    window.cancelAnimationFrame(responseFrame);
    responseFrame = null;
  }
}

/** @param {number} secondsLeft */
function paintClock(secondsLeft) {
  const value = byId('clock-value');
  value.textContent = String(Math.max(0, secondsLeft));
  value.classList.toggle('low', secondsLeft > 0 && secondsLeft <= 3);
}

function holdClock() {
  clearResponseClock();
  paintClock(10);
  byId('clock-caption').textContent = 'This trial';
}

function startResponseClock() {
  clearResponseClock();
  const deadline = performance.now() + RESPONSE_MS;
  const tick = () => {
    if (trialDone) return;
    const leftMs = deadline - performance.now();
    if (leftMs <= 0) {
      paintClock(0);
      return;
    }
    paintClock(Math.ceil(leftMs / 1000));
    responseFrame = window.requestAnimationFrame(tick);
  };
  tick();
  responseTimer = window.setTimeout(() => {
    responseTimer = null;
    expireTrial();
  }, RESPONSE_MS);
}

function clearFlash() {
  if (flashTimer !== null) {
    window.clearTimeout(flashTimer);
    flashTimer = null;
  }
  showingFlash = false;
  const bar = byId('flash-bar');
  const fill = byId('flash-bar-fill');
  bar.hidden = true;
  fill.style.transition = 'none';
  fill.style.width = '0';
  holdClock();
}

function startFlash() {
  const trial = currentTrial();
  const ms = trial.display_ms || (trial.stage === 'practice' ? 4000 : 3000);
  showingFlash = true;
  const bar = byId('flash-bar');
  const fill = byId('flash-bar-fill');
  bar.hidden = false;
  fill.style.transition = 'none';
  fill.style.width = '100%';
  window.requestAnimationFrame(() => {
    fill.style.transition = `width ${ms}ms linear`;
    fill.style.width = '0%';
  });
  updateHud();
  redraw();
  flashTimer = window.setTimeout(() => {
    flashTimer = null;
    showingFlash = false;
    bar.hidden = true;
    startResponseClock();
    updateHud();
    redraw();
    canvas.focus();
  }, ms);
}

function undoMove() {
  if (!sessionStarted || cardPending || showingFlash || trialDone || path.length < 2) return;
  const current = path[path.length - 1];
  const previous = path[path.length - 2];
  path.pop();
  position = [...previous];
  recordMove({
    fromX: current[0],
    fromY: current[1],
    toX: previous[0],
    toY: previous[1],
    dx: previous[0] - current[0],
    dy: previous[1] - current[1],
    legal: true,
  });
  redraw();
  updateHud();
}

/**
 * @param {number} dx
 * @param {number} dy
 */
function tryMove(dx, dy) {
  if (!sessionStarted || cardPending || showingFlash || trialDone) return;
  const trial = currentTrial();
  const next = /** @type {Cell} */ ([position[0] + dx, position[1] + dy]);
  const previous = path.length >= 2 ? path[path.length - 2] : null;
  if (previous && previous[0] === next[0] && previous[1] === next[1]) {
    undoMove();
    return;
  }
  const onBoard = next[0] >= 0 && next[1] >= 0 && next[0] < data.width && next[1] < data.height;
  const revisited = path.some((cell) => cell[0] === next[0] && cell[1] === next[1]);
  const legal = onBoard && canMove(position, next) && !revisited;
  if (!legal) {
    recordMove({
      fromX: position[0],
      fromY: position[1],
      toX: next[0],
      toY: next[1],
      dx,
      dy,
      legal: false,
    });
    byId('status').textContent = onBoard ? 'That square is already used.' : 'That way is off the board.';
    return;
  }
  position = next;
  path.push([...next]);
  if (!firstStep) firstStep = classifyFirstStep(next, trial);
  const reached = next[0] === data.goal[0] && next[1] === data.goal[1];
  if (reached) trialDone = true;
  routeChoice = reached ? classifyRoute(path, trial) : null;
  recordMove({
    fromX: position[0] - dx,
    fromY: position[1] - dy,
    toX: next[0],
    toY: next[1],
    dx,
    dy,
    legal: true,
  });
  redraw();
  if (reached) finishTrial();
  else updateHud();
}

function showCard(trial) {
  cardPending = true;
  byId('card-title').textContent = trial.card_title ?? '';
  byId('card-body').textContent = trial.card_body ?? '';
  card.hidden = false;
  boardWrap.hidden = true;
  updateHud();
}

function beginTrial() {
  const trial = currentTrial();
  trialAttempt += 1;
  moveIndex = 0;
  position = [...data.start];
  path = [[...data.start]];
  trialDone = false;
  timedOut = false;
  routeChoice = null;
  firstStep = null;
  loadOpenEdges(trial);
  clearAdvance();
  clearFlash();
  if (trial.card_title) showCard(trial);
  else {
    cardPending = false;
    card.hidden = true;
    boardWrap.hidden = false;
    startFlash();
    canvas.focus();
  }
}

function dismissCard() {
  if (!cardPending) return;
  cardPending = false;
  card.hidden = true;
  boardWrap.hidden = false;
  startFlash();
  canvas.focus();
}

function goNext() {
  if (!sessionStarted || cardPending || !trialDone || trialIndex + 1 >= data.trials.length) return;
  trialIndex += 1;
  beginTrial();
}

function restartTrial() {
  if (!sessionStarted || cardPending) return;
  beginTrial();
}

function applyParticipantTsn() {
  intakeError.textContent = '';
  const raw = tsnInput.value.trim();
  if (!/^\d{9}$/.test(raw)) {
    intakeError.textContent =
      raw === '' ? 'Enter your Participant TSN to begin.' : 'Participant TSN must be a 9-digit number.';
    tsnInput.focus();
    return false;
  }
  const keys = Object.keys(data.schedulesByIndex).sort((a, b) => Number(a) - Number(b));
  if (keys.length === 0) {
    intakeError.textContent = 'No schedules are embedded in this export.';
    return false;
  }
  const slot = keys[Number(BigInt(raw) % BigInt(keys.length))];
  const schedule = data.schedulesByIndex[slot];
  if (!schedule || schedule.length === 0) {
    intakeError.textContent = `No schedule for counterbalance slot ${slot}.`;
    return false;
  }
  data.participantIndex = raw;
  data.trials = schedule;
  return true;
}

function startSession() {
  if (sessionStarted) return;
  if (!applyParticipantTsn()) return;
  sessionStarted = true;
  tsnInput.disabled = true;
  instructions.hidden = true;
  play.hidden = false;
  beginTrial();
}

function renderReport() {
  const report = byId('report');
  if (logs.length < data.trials.length) {
    report.classList.remove('visible');
    return;
  }
  report.textContent = 'Session complete.';
  report.classList.add('visible');
}

function buildSessionPayload() {
  const completed = logs.length >= data.trials.length && data.trials.length > 0;
  return {
    seed: data.seed,
    participantIndex: data.participantIndex,
    phase: data.phase,
    clientSessionId,
    completed,
    trials: logs,
    moves: moveRows,
    analysis: completed ? { routeChoices: logs.map((row) => row.routeChoice) } : null,
  };
}

/**
 * @param {string} message
 * @param {'ok' | 'err' | ''} kind
 */
function setSaveStatus(message, kind = '') {
  saveStatus.textContent = message;
  saveStatus.classList.remove('ok', 'err');
  if (kind) saveStatus.classList.add(kind);
}

async function persistSession() {
  if (!sessionStarted || logs.length === 0) return;
  if (window.location.protocol === 'file:') {
    setSaveStatus('This page is offline, so the session cannot be saved.', 'err');
    return;
  }
  const payload = buildSessionPayload();
  setSaveStatus(payload.completed ? 'Saving completed session…' : `Saving trial ${logs.length}…`, '');
  const run = async () => {
    try {
      const response = await fetch('/api/sessions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!response.ok) {
        let detail = `HTTP ${response.status}`;
        try {
          const errBody = /** @type {{ error?: string }} */ (await response.json());
          if (errBody && typeof errBody.error === 'string') detail = errBody.error;
        } catch {
          /* ignore non-JSON bodies */
        }
        throw new Error(detail);
      }
      setSaveStatus(
        payload.completed ? 'Saved to database.' : `Saved trial ${logs.length} of ${data.trials.length}.`,
        'ok',
      );
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      setSaveStatus(`Autosave failed: ${reason}.`, 'err');
    }
  };
  saveInFlight = (saveInFlight ?? Promise.resolve()).then(run, run);
  await saveInFlight;
}

/** @param {KeyboardEvent} event */
function onKey(event) {
  if (!sessionStarted) return;
  if (event.key === 'Backspace' || event.key === 'z' || event.key === 'Z') {
    event.preventDefault();
    undoMove();
    return;
  }
  const key = event.key.toLowerCase();
  /** @type {Record<string, [number, number]>} */
  const steps = {
    arrowup: [0, -1],
    w: [0, -1],
    arrowdown: [0, 1],
    s: [0, 1],
    arrowleft: [-1, 0],
    a: [-1, 0],
    arrowright: [1, 0],
    d: [1, 0],
  };
  const step = steps[key];
  if (!step) return;
  event.preventDefault();
  tryMove(step[0], step[1]);
}

startButton.addEventListener('click', startSession);
restartButton.addEventListener('click', restartTrial);
cardContinue.addEventListener('click', dismissCard);
tsnInput.addEventListener('keydown', (event) => {
  if (event.key !== 'Enter') return;
  event.preventDefault();
  startSession();
});
window.addEventListener('keydown', onKey);
window.addEventListener('pagehide', () => {
  if (!sessionStarted || logs.length === 0) return;
  if (window.location.protocol === 'file:') return;
  const body = JSON.stringify(buildSessionPayload());
  if (body.length > 60_000) return;
  try {
    navigator.sendBeacon('/api/sessions', new Blob([body], { type: 'application/json' }));
  } catch {
    /* best-effort only */
  }
});
new ResizeObserver(() => {
  if (sessionStarted && !cardPending) redraw();
}).observe(canvas);
