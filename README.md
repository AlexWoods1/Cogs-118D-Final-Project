# Cogs-118D-Final-Project

Seeded green/red path maze. Each cell is a position, and movement between
adjacent cells requires an open edge. A trial shows one route, green or red.
The two routes never appear together.

```sh
uv sync --locked --dev
uv run python -m maze_pilot.maze_trials --seed 42 --participant-index 0
```

Source lives under [`maze_pilot/`](maze_pilot/). Task rules are in
[`TRIAL_DESIGN.md`](TRIAL_DESIGN.md).

The default command emits one session: five practice repeats of green, yellow,
and red, then five test trials of each color. Each path flashes, then the
board goes dark. Practice flashes one learned route. Test flashes that route
plus a new blue route. Participant index modulo 6 selects the color order.

Coordinates are zero-based pairs `[column, row]` measured from the top left.
The board is 6 by 6. Start is `[0, 5]` and the goal is `[5, 0]`. The routes
are the Path Memory Task paths: green `UUUUURRRRR`, yellow `RRUUURRRUU`, red
`RUURURRURU`. `novel_route` is null in practice.

## Maze preview

Generate and open the local preview. Both panels show the flash: the learned
route in its color and, on test trials, the new route in blue.

```sh
uv run python -m maze_pilot.maze_viz --seed 42 --participant-index 0
```

Open `build/maze-preview.html` in a browser. The trial selector covers that
seed and participant index. The preview works offline. Use `--output` to save
it to a different path.

## Playable session

Export an offline participant session. A path flashes, then the board goes
dark. Each trial then has 10 seconds, shown beside the board. Arrow keys or
WASD move. Backspace undoes a step. The next trial starts at the finish or
when the timer hits zero. Restart repeats the current trial.

```sh
uv run python -m maze_pilot.pilot_play --seed 42 --participant-index 0
uv run python -m maze_pilot.pilot_play --seed 42 --participant-count 1 --max-trials 4
```

Open `build/maze-pilot.html` in a browser. Enter **Participant TSN** on the
start form; it must be exactly nine digits. The schedule uses `TSN % 6` over
the embedded color orders. The raw TSN is what gets saved in the database.
The page does not offer a JSON or CSV download.

Analyze a saved log from the CLI:

```sh
uv run python -m maze_pilot.pilot_play --analyze path/to/maze-pilot-log.json
```

Use `--max-trials` to cap the exported schedule. Use `--participant-count 1`
for a quick local export. The default count is 6, which rebuilds every color order.

## Deploy (Vercel + Neon)

Live app: [https://cogs-118d-maze-pilot.vercel.app](https://cogs-118d-maze-pilot.vercel.app)

After each completed trial the browser POSTs the session log to `/api/sessions`,
which upserts into Neon Postgres (`pilot_sessions`) keyed by Participant TSN
(`participant_index`). A new session with an existing TSN replaces the prior
row. Downloads remain available as a backup. Rebuild the static export before
redeploying:

```sh
npm install
npm run build
vercel --prod
```

List saved sessions (requires `SESSIONS_ADMIN_TOKEN`):

```sh
curl -H "Authorization: Bearer $SESSIONS_ADMIN_TOKEN" \
  https://cogs-118d-maze-pilot.vercel.app/api/sessions
```

`POST /api/sessions` accepts same-origin browser saves only (CORS allowlist),
validates TSN/phase/size, and stores a whitelisted payload. Phase must be
`session`. Set `SESSIONS_ALLOWED_ORIGIN` if the production
host differs from the Vercel default. Keep `SESSIONS_ADMIN_TOKEN` long and
random; never commit `.env.local`.

## Session data and analysis

Export Neon rows to local JSON (gitignored under `Data/`):

```sh
node scripts/export-sessions.mjs          # completed sessions
node scripts/export-sessions.mjs --all    # every row
```

Score control information, plot paths, and build the cohort summary. New logs
must include `edges`, `learned_route`, `path_color`, and `routeChoice`. Logs
from the earlier beacon task do not.

```sh
uv run --with matplotlib python Analysis/computational_complexity.py --log Data/maze-pilot-log-42-<TSN>.json
uv run --with matplotlib python Data/_plot_trials.py --log Data/maze-pilot-log-42-<TSN>.json
uv run --with matplotlib python Analysis/pilot_cohort.py
```

### Path information complexity \(C^\pi\)

Policy complexity of a deterministic path (nats, natural log):

\[
C^\pi(\mathrm{path})=\sum_s p(s)\,\log\frac{p(a\mid s)}{p(a)}
\]

Implementation (`Analysis/ttest_info_complexity.py`): along the path’s \(T\)
decision states, \(p(s)=1/T\), \(p(a\mid s)=1\) for the taken step, and
\(p(a)\) is that path’s action marginal. For every 10-step up/right route with
five ups and five rights (green, yellow, red, and current novel routes) this
is \(\ln 2 \approx 0.693\) nats.

Paired one-sided t-test of \(C(\mathrm{learned}) > C(\mathrm{random/novel})\)
on usable test trials:

```sh
uv run python Analysis/ttest_info_complexity.py
```

Latest recompute (55 pairs): mean \(C_\mathrm{learned}=0.766\), mean
\(C_\mathrm{random}=0.814\), \(t(54)=-3.44\), one-sided \(p=0.999\). Do **not**
reject \(H_0\) at \(\alpha=0.05\). Under this metric there are no
target \(>\) comparison pairs: 45 ties at \(\ln 2\), and 10 older non–up/right
logs where comparison \(>\) target.

Figures:

```sh
uv run --with matplotlib python Analysis/plot_p_learned_vs_complexity.py
uv run --with matplotlib python Analysis/plot_p_vs_complexity.py
```

- [`Results/p-learned-vs-complexity.jpg`](Results/p-learned-vs-complexity.jpg) — p(learned) vs target-path \(C^\pi\) (nats)
- [`Results/p-target-vs-comparison-actions-by-complexity.jpg`](Results/p-target-vs-comparison-actions-by-complexity.jpg) — p(target) by relative \(C^\pi\) and comparison-path actions

Write-up: [`Results/INITIAL_RESULTS.md`](Results/INITIAL_RESULTS.md).

## Testing

```sh
uv run black --check .
uv run pytest
```

Run mutation tests locally. On Windows, use the spawn-based shim (set `PYTHONUTF8=1`
if mutant generation hits a console encoding error):

```sh
uv run --locked --group mutation python tools/mutmut_windows.py run
uv run --locked --group mutation python tools/mutmut_windows.py results
```

On Linux or macOS you can use `mutmut run` directly.
