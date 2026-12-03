# What’s new

The live task is the **path-choice** paradigm (TypeScript under `src/path-choice/`).
Two routes flash on a 6×6 board; the participant picks one start and walks that
route from memory. Exact routes earn points.

## For participants and run staff

**Participant IDs are a 9-digit TSN.** Shorter or longer codes are rejected at
the start form and on the server.

**Privacy acknowledgment** is required before Start.

**Timing (current):** route flash **2.75 s**, then **1.0 s** blank before starts
are tappable.

**Trial mix:** 30 trials, ~50% conflict (shorter+more complex vs longer+simpler)
and ~50% aligned (shorter+simpler vs longer+more complex). Lengths 3–9 moves.

**Sessions autosave** to Neon after each finished trial (`score`,
`task_version`, compact trial JSON). Export with:

```sh
npm run export:sessions
# or: node scripts/export-sessions.mjs --all
```

**Live app:** [cogs-118d-maze-pilot.vercel.app](https://cogs-118d-maze-pilot.vercel.app)

## For analysis

Policy complexity uses Lai & Gershman \(C^\pi = I(S;A)\) (egocentric / allocentric)
via `notebook/helper` and `Analysis/path_choice_complexity_plots.py`. Primary
figures: mean chosen vs unchosen complexity, choice rates, and Δ length map.

Retired green/red maze pilot code lives under [`deprecated/`](deprecated/).
