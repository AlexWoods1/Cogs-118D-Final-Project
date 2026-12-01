# Green/red path maze — trial design

Hand this to anyone running or coding the session. It covers the study question, maze rules, schedules, and scoring.

## Study question

After practicing one colored route, do participants take that route again when the color is gone and a new corridor to the goal is also open?

Green is the short route. Red is the long route. Each trial presents exactly one of them.

## Maze geometry

- Grid: **6 × 6** cells. Coordinates are zero-based `[column, row]` from the **top left**.
- **S** (start) = `[0, 5]` (bottom left). **G** (goal) = `[5, 0]` (top right).
- The board is fully walkable. A path is a flash, not a walled corridor. After the flash the cells go dark.
- Backspace, or a step back onto the previous cell, undoes a move. A cell cannot be revisited.

## Routes

These are the Path Memory Task routes. Each is 10 moves, only up or right.

| Color | Turns | Moves from the start |
| --- | ---: | --- |
| Green | 1 | `UUUUURRRRR` |
| Yellow | 3 | `RRUUURRRUU` |
| Red | 7 | `RUURURRURU` |

## Practice

Five repeats of each color. `participant_index % 6` picks which of the six color orders comes first.

- The path flashes for **4000 ms**, then the board goes dark.
- A **10 second** timer beside the board starts when the path disappears. It resets every trial. The trial ends at the goal or at zero.
- The participant walks the route from memory.
- The first trial of a color shows a card, then the flash starts.

## Test

Five trials of each color, in a different order from practice.

- The learned path and one new path flash together for **3000 ms**. The learned path keeps its color. The new path is blue.
- Then the board goes dark and the same **10 second** per-trial timer starts. Either route may be walked. The trial ends at the goal or at zero.
- The new path is also 10 up-or-right moves. It shares no cells with the learned path except S and G, so the first step differs. It changes every trial.

## Schedule

Knobs live in [`maze_pilot/trial_config.py`](maze_pilot/trial_config.py): `PRACTICE_REPEATS = 5`, `TEST_TRIALS_PER_PATH = 5`, `STUDY_MS = 4000`, `FLASH_MS = 3000`, `PARTICIPANT_EXPORT_COUNT = 6`.

- Schedules are deterministic given `--seed` and participant index.
- The playable page collects a nine-digit TSN and selects a slot with `TSN % 6`. The raw TSN is stored.

## Scoring

Out-and-back dead-end trips are stripped before the route is classified.

| `route_choice` | Meaning |
| --- | --- |
| `learned` | Remaining walk equals the presented route |
| `novel` | Remaining walk equals the test novel route |
| `mixed` | Reached G some other way |
| `incomplete` | Did not reach G |

Practice can only be `learned` or `incomplete`. `first_step` is `learned`, `novel`, or `dead_end`.

The log stores `stage`, `path_color`, `mirrored`, `learned_route`, `novel_route`, open `edges`, the walked path, and `route_choice`. Choice models use test trials only. Actions are `learned`, `novel`, and `other` (`mixed` maps to `other`). `incomplete` is skipped. Reward is 1 only when the choice is `learned`.
