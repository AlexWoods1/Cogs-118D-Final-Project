/** @typedef {[number, number]} Cell */
/** @typedef {[Cell, Cell]} Edge */
/**
 * @typedef {{
 *   label: string,
 *   stage: string,
 *   path_color: 'green' | 'yellow' | 'red',
 *   guidance: 'flash',
 *   learned_route: Cell[],
 *   novel_route: Cell[] | null,
 *   edges: Edge[]
 * }} Trial
 */
/**
 * @typedef {{
 *   seed: string,
 *   participantIndex: string,
 *   width: number,
 *   height: number,
 *   start: Cell,
 *   goal: Cell,
 *   trials: Trial[]
 * }} PreviewData
 */

/**
 * @param {string} id
 * @returns {HTMLElement}
 */
function byId(id) {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Missing preview element ${id}`);
  return element;
}

const data = /** @type {PreviewData} */ (JSON.parse(byId('data').textContent ?? ''));
const selection = /** @type {HTMLSelectElement} */ (byId('trial'));
const participant = /** @type {HTMLCanvasElement} */ (byId('participant'));
const answer = /** @type {HTMLCanvasElement} */ (byId('answer'));
const palette = getComputedStyle(document.documentElement);

/** @param {string} name @returns {string} */
function color(name) {
  return palette.getPropertyValue(name).trim();
}

/** @param {Cell} cell @returns {Cell} */
function center([x, y]) {
  return [x + 0.5, y + 0.5];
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
 * @param {Cell} cell
 * @param {string} label
 */
function endpoint(ctx, cell, label) {
  const [x, y] = center(cell);
  ctx.beginPath();
  ctx.arc(x, y, 0.28, 0, Math.PI * 2);
  ctx.fillStyle = label === 'S' ? '#24455d' : '#fff';
  ctx.fill();
  ctx.lineWidth = 0.05;
  ctx.strokeStyle = '#24455d';
  ctx.stroke();
  ctx.fillStyle = label === 'S' ? '#fff' : '#24455d';
  ctx.font = '700 0.36px system-ui';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, x, y);
}

/**
 * @param {HTMLCanvasElement} canvas
 * @param {Trial} trial
 * @param {boolean} showAnswer
 */
function draw(canvas, trial, showAnswer) {
  const bounds = canvas.getBoundingClientRect();
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(bounds.width * scale);
  canvas.height = Math.round(bounds.height * scale);
  const ctx = canvas.getContext('2d');
  const size = Math.min(
    (canvas.width - 8 * scale) / data.width,
    (canvas.height - 8 * scale) / data.height,
  );
  if (!ctx || size <= 0) return;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = color('--wall');
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.translate((canvas.width - data.width * size) / 2, (canvas.height - data.height * size) / 2);
  ctx.scale(size, size);
  const pad = 0.08;
  for (let y = 0; y < data.height; y += 1) {
    for (let x = 0; x < data.width; x += 1) {
      ctx.fillStyle = '#1c2c3a';
      ctx.beginPath();
      ctx.roundRect(x + pad, y + pad, 1 - pad * 2, 1 - pad * 2, 0.16);
      ctx.fill();
    }
  }
  const paint = color(`--${trial.path_color}`);
  const paintCells = (cells, ink) => {
    for (const cell of cells) {
      ctx.fillStyle = ink;
      ctx.beginPath();
      ctx.roundRect(cell[0] + pad, cell[1] + pad, 1 - pad * 2, 1 - pad * 2, 0.16);
      ctx.fill();
    }
  };
  paintCells(trial.learned_route, paint);
  if (trial.novel_route) paintCells(trial.novel_route, color('--novel'));
  endpoint(ctx, data.start, 'S');
  endpoint(ctx, data.goal, 'G');
}

function render() {
  const trial = data.trials[Number(selection.value)];
  if (!trial) return;
  byId('trial-summary').textContent =
    `${trial.label} · ${trial.stage} · ${trial.path_color} · guidance ${trial.guidance}`;
  draw(participant, trial, false);
  draw(answer, trial, true);
}

byId('session').textContent =
  `Seed ${data.seed} · Slot ${data.participantIndex} · ${data.trials.length} trials`;
data.trials.forEach((trial, index) => {
  const option = document.createElement('option');
  option.value = String(index);
  option.textContent = trial.label;
  selection.append(option);
});
selection.addEventListener('change', render);
new ResizeObserver(render).observe(participant);
render();
