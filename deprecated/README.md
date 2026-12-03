# Deprecated artifacts

Retired green/red path-maze pilot:

- `maze_pilot/` — layouts, trial schedules, viz, and playable HTML/JS
- `Analysis/` — maze-only cohort and complexity scripts
- `tests/` — maze/pilot_play unit tests (not in default `pytest`)
- `notebook/` — older maze notebooks
- `Results/`, `Data/_plot_trials.py`, `TRIAL_DESIGN.md`, `html/path-choice-task.html`

The live task is TypeScript under `src/path-choice/` (`npm run build` → `public/`).
Active analysis helpers stay in top-level `maze_pilot/path_choice.py` and
`Analysis/path_choice_cohort.py`.

To run legacy tests:

```sh
uv run pytest deprecated/tests
```

Keep these files for history; do not wire them back into the default deploy.
