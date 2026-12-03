# What’s new

The reflected-maze beacon pilot is retired. The live task is one continuous green/red path session.

## For participants and run staff

**Participant IDs are still a 9-digit TSN.** Shorter or longer codes are rejected at the start form and on the server. The schedule is `TSN % 16`. The raw TSN is what gets stored.

**One session, not separate pilot and test exports.** Practice flashes green, yellow, and red five times each (1, 3, and 7 turns, all 10 moves). Test flashes the learned path beside a new blue path, then the board goes dark. There is no beacon, no fog, and no first-move deadline.

**Sessions still autosave** to Neon after each finished trial. JSON and CSV downloads remain the backup. The API accepts phase `session` only.

**Live app:** [cogs-118d-maze-pilot.vercel.app](https://cogs-118d-maze-pilot.vercel.app)

Task rules: [`TRIAL_DESIGN.md`](TRIAL_DESIGN.md).

## For analysis

Choice models stay in the Lai & Gershman family. They now score **test** route choices.

| Field | Role |
| --- | --- |
| `path_color` | State: `green` or `red` |
| `routeChoice` | `learned`, `novel`, `mixed`, or `incomplete` |
| Model action | `learned`, `novel`, `other` (`mixed` maps to `other`) |
| Reward | 1 only when the choice is `learned` |

Practice rows and `incomplete` trials are skipped. Logs from the beacon task do not have `edges`, `path_color`, or `routeChoice`, so the current analysis scripts will not score them.

`Results/INITIAL_RESULTS.md` has no path-maze numbers yet. Retired beacon figures were removed. Re-export and refit after a new session is saved.

## Where things stand

| Workstream | Status |
| --- | --- |
| Green/red maze, practice rail, test filler | Built |
| Playable page, preview, TSN counterbalance | Built |
| Notebook and Analysis pointed at route choice | Built; fits wait for a new session |
| Path-maze cohort figures | Waiting on a collected session |
