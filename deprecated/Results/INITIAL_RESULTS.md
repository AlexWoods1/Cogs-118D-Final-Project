# Path-maze results

The beacon, shortcut, and deadline pilot is retired. Do not reuse its cohort counts, RT tables, or figures. Those sessions do not have `edges`, `path_color`, or `routeChoice`, so the current analysis scripts will not score them.

## What a new session records

One continuous session. Practice flashes each colored path, then the board goes dark. Test flashes the learned path and a new blue path together.

| Measure | Values |
| --- | --- |
| `stage` | `practice` or `test` |
| `path_color` | `green` or `red` |
| `route_choice` | `learned`, `novel`, `mixed`, `incomplete` |
| `first_step` | `learned`, `novel`, `dead_end` |

Practice cannot be `novel` or `mixed`. Choice models keep test rows only and map `mixed` to `other`.

## Figures

Run the analysis commands in the README after at least one new session is saved. Figures belong here once those logs exist. Until then this file has no numeric results.
