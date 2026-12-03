# Path-choice maze (COGS 118D)

Two routes flash on a 6×6 board. The participant taps one start and walks that
route from memory. Exact routes earn points.

Live task source: [`src/path-choice/`](src/path-choice/) (TypeScript).  
Changelog / run notes: [`UPDATE.md`](UPDATE.md).

```sh
uv sync --locked --dev
npm install
npm run build
```

Open `public/index.html` via a local static server (or Vercel). Participants
must acknowledge the privacy notice before Start. Participant TSN is exactly
nine digits.

## Deploy (Vercel + Neon)

Live app: [https://cogs-118d-maze-pilot.vercel.app](https://cogs-118d-maze-pilot.vercel.app)

After each trial the browser POSTs to `/api/sessions`, which upserts Neon
`pilot_sessions` (includes **score** and **task_version**). Rebuild before
redeploying:

```sh
npm install
npm run build
vercel --prod
```

Apply schema (adds `score` / `task_version` columns safely):

```sh
npm run db:schema
```

## Session data and analysis

Export Neon rows to local JSON (gitignored under `Data/`):

```sh
node scripts/export-sessions.mjs          # completed sessions
node scripts/export-sessions.mjs --all    # every row
# same: npm run export:sessions
```

Cohort table with **score** and simpler/shorter rates:

```sh
uv run python Analysis/path_choice_cohort.py
```

Pilot complexity figures (chosen vs unchosen means, choice rates, Δ length):

```sh
uv run python Analysis/path_choice_complexity_plots.py
```

Primary outputs land in `Results/` (`*-mean-complexity.png`, `*-rates.png`,
`*-offered.png`).

## Legacy maze pilot

Retired green/red path-maze code, tests, notebooks, and figures live under
[`deprecated/`](deprecated/). The slim [`maze_pilot/`](maze_pilot/) package only
exposes path-choice analysis helpers (`path_choice.py`).

## Testing

```sh
uv run black --check .
uv run pytest
```
