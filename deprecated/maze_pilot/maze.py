"""Flashed path-memory routes on a 6 by 6 board.

The three learned routes match the Path Memory Task: green is one turn,
yellow is three, and red is seven. Every route is ten up-or-right moves from
the bottom-left start to the top-right goal. Practice and test flash those
cells, then the board goes dark. The grid stays fully walkable.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from random import Random
from typing import Literal

type Cell = tuple[int, int]
type Edge = tuple[Cell, Cell]
type PathColor = Literal["green", "yellow", "red"]
type Stage = Literal["practice", "test"]
type RouteChoice = Literal["learned", "novel", "mixed", "incomplete"]
type FirstStep = Literal["learned", "novel", "dead_end"]

WIDTH = 6
HEIGHT = 6
START: Cell = (0, 5)
GOAL: Cell = (5, 0)
STEPS = ((-1, 0), (1, 0), (0, -1), (0, 1))
PATH_COLORS: tuple[PathColor, ...] = ("green", "yellow", "red")

_MOVE = {"U": (0, -1), "R": (1, 0), "D": (0, 1), "L": (-1, 0)}
_PATH_DIRS: dict[PathColor, str] = {
    "green": "UUUUURRRRR",
    "yellow": "RRUUURRRUU",
    "red": "RUURURRURU",
}


def edge_between(first: Cell, second: Cell) -> Edge:
    """Return the canonical representation of an undirected edge."""
    return (first, second) if first < second else (second, first)


def in_bounds(cell: Cell) -> bool:
    """Return whether the cell sits inside the grid."""
    x, y = cell
    return 0 <= x < WIDTH and 0 <= y < HEIGHT


def neighbors(cell: Cell) -> tuple[Cell, ...]:
    """Return the orthogonally adjacent in-bounds cells."""
    x, y = cell
    return tuple(nxt for dx, dy in STEPS if in_bounds(nxt := (x + dx, y + dy)))


def route_from_dirs(dirs: str) -> tuple[Cell, ...]:
    """Expand U/D/L/R letters into cells, starting at the bottom-left corner."""
    x, y = START
    cells = [(x, y)]
    for step in dirs:
        dx, dy = _MOVE[step]
        x, y = x + dx, y + dy
        cells.append((x, y))
    return tuple(cells)


def canonical_route(color: PathColor, *, mirrored: bool = False) -> tuple[Cell, ...]:
    """Return one of the three fixed routes. Mirroring is not used."""
    if mirrored:
        raise ValueError("These routes are not mirrored")
    return route_from_dirs(_PATH_DIRS[color])


def route_edges(route: Sequence[Cell]) -> frozenset[Edge]:
    """Return the open edges of a cell sequence."""
    return frozenset(edge_between(first, second) for first, second in pairwise(route))


def full_grid_edges() -> frozenset[Edge]:
    """Return every orthogonal edge on the board."""
    edges: set[Edge] = set()
    for y in range(HEIGHT):
        for x in range(WIDTH):
            if x + 1 < WIDTH:
                edges.add(edge_between((x, y), (x + 1, y)))
            if y + 1 < HEIGHT:
                edges.add(edge_between((x, y), (x, y + 1)))
    return frozenset(edges)


def turn_count(route: Sequence[Cell]) -> int:
    """Count direction changes along a route."""
    turns = 0
    for first, second, third in zip(route, route[1:], route[2:], strict=False):
        incoming = (second[0] - first[0], second[1] - first[1])
        outgoing = (third[0] - second[0], third[1] - second[1])
        if incoming != outgoing:
            turns += 1
    return turns


@dataclass(frozen=True)
class Maze:
    """One trial: a learned route, and on test a novel route, over a full grid."""

    path_color: PathColor
    stage: Stage
    open_edges: frozenset[Edge]
    learned_route: tuple[Cell, ...]
    novel_route: tuple[Cell, ...] | None
    mirrored: bool

    def neighbors(self, cell: Cell) -> tuple[Cell, ...]:
        """Return cells reachable in one legal move."""
        return tuple(other for other in neighbors(cell) if self.can_move(cell, other))

    def can_move(self, first: Cell, second: Cell) -> bool:
        """Check whether a move uses an open edge."""
        return edge_between(first, second) in self.open_edges


def _unique_cells(route: Sequence[Cell], label: str) -> None:
    if route[0] != START or route[-1] != GOAL:
        raise ValueError(f"The {label} route must run from start to goal")
    if len(set(route)) != len(route):
        raise ValueError(f"The {label} route revisits a cell")
    if any(not in_bounds(cell) for cell in route):
        raise ValueError(f"The {label} route leaves the grid")
    for first, second in pairwise(route):
        if abs(first[0] - second[0]) + abs(first[1] - second[1]) != 1:
            raise ValueError(f"The {label} route has a non-adjacent step")


def verify_templates() -> None:
    """Check the three fixed routes before any trial is built."""
    expected = {"green": 1, "yellow": 3, "red": 7}
    for color, turns in expected.items():
        route = canonical_route(color)
        _unique_cells(route, color)
        if len(route) - 1 != 10:
            raise ValueError(f"The {color} route must be 10 moves")
        if turn_count(route) != turns:
            raise ValueError(f"The {color} route has the wrong turn count")
        for first, second in pairwise(route):
            step = (second[0] - first[0], second[1] - first[1])
            if step not in ((0, -1), (1, 0)):
                raise ValueError(f"The {color} route must only move up or right")


def practice_maze(color: PathColor, *, mirrored: bool = False) -> Maze:
    """Flash one learned route. The board underneath is the full grid."""
    if mirrored:
        raise ValueError("These routes are not mirrored")
    route = canonical_route(color)
    maze = Maze(color, "practice", full_grid_edges(), route, None, False)
    verify_maze(maze)
    return maze


def _up_right_routes() -> tuple[tuple[Cell, ...], ...]:
    """Every 10-move up/right route from the start to the goal."""
    routes: list[tuple[Cell, ...]] = []
    for mask in range(1 << 10):
        if mask.bit_count() != 5:
            continue
        x, y = START
        cells = [(x, y)]
        for step in range(10):
            if mask & (1 << step):
                y -= 1
            else:
                x += 1
            if not in_bounds((x, y)):
                break
            cells.append((x, y))
        else:
            if cells[-1] == GOAL and len(set(cells)) == len(cells):
                routes.append(tuple(cells))
    return tuple(routes)


_UP_RIGHT_ROUTES = _up_right_routes()


def _sample_novel_route(rng: Random, presented: Sequence[Cell]) -> tuple[Cell, ...]:
    """Sample an up/right route that touches the learned route only at the ends."""
    blocked = set(presented[1:-1])
    learned = tuple(presented)
    options = [
        route
        for route in _UP_RIGHT_ROUTES
        if route != learned and not (set(route) & blocked)
    ]
    if not options:
        raise RuntimeError("Could not sample a novel route")
    return options[rng.randrange(len(options))]


def test_maze(
    color: PathColor,
    *,
    mirrored: bool = False,
    rng: Random,
    reserved_extra: set[tuple[Cell, ...]] | None = None,
) -> Maze:
    """Flash the learned route and one new route. Both disappear before the walk."""
    if mirrored:
        raise ValueError("These routes are not mirrored")
    presented = canonical_route(color)
    reserved = reserved_extra if reserved_extra is not None else set()
    for _ in range(30):
        novel = _sample_novel_route(rng, presented)
        if novel in reserved:
            continue
        maze = Maze(color, "test", full_grid_edges(), presented, novel, False)
        verify_maze(maze)
        reserved.add(novel)
        return maze
    raise RuntimeError(f"Could not build a {color} test maze")


def verify_maze(maze: Maze) -> None:
    """Raise if the layout breaks the flashed-path rules."""
    _unique_cells(maze.learned_route, "learned")
    if maze.open_edges != full_grid_edges():
        raise ValueError("The board must be the full grid")
    if maze.mirrored:
        raise ValueError("These routes are not mirrored")
    if maze.stage == "practice":
        if maze.novel_route is not None:
            raise ValueError("Practice cannot include a novel route")
        return
    if maze.novel_route is None:
        raise ValueError("A test maze needs a novel route")
    _unique_cells(maze.novel_route, "novel")
    shared = set(maze.novel_route) & set(maze.learned_route)
    if shared != {START, GOAL}:
        raise ValueError("The novel route shares a learned cell")
    if maze.novel_route[1] == maze.learned_route[1]:
        raise ValueError("The novel route uses the learned first step")
    if len(maze.novel_route) != len(maze.learned_route):
        raise ValueError("The novel route must be the same length as the learned route")
    for first, second in pairwise(maze.novel_route):
        step = (second[0] - first[0], second[1] - first[1])
        if step not in ((0, -1), (1, 0)):
            raise ValueError("The novel route must only move up or right")


def strip_backtracks(path: Sequence[Cell]) -> tuple[Cell, ...]:
    """Drop out-and-back steps so a wrong poke does not change the route."""
    kept: list[Cell] = []
    for cell in path:
        if len(kept) >= 2 and kept[-2] == cell:
            kept.pop()
        else:
            kept.append(cell)
    return tuple(kept)


def classify_route(
    path: Sequence[Cell],
    learned_route: Sequence[Cell],
    novel_route: Sequence[Cell] | None,
) -> RouteChoice:
    """Score a walk after reversing out-and-back steps."""
    walked = strip_backtracks(path)
    if not walked or walked[-1] != GOAL:
        return "incomplete"
    if walked == tuple(learned_route):
        return "learned"
    if novel_route is not None and walked == tuple(novel_route):
        return "novel"
    return "mixed"


def classify_first_step(
    path: Sequence[Cell],
    learned_route: Sequence[Cell],
    novel_route: Sequence[Cell] | None,
) -> FirstStep | None:
    """Classify the first cell entered from the start."""
    if len(path) < 2 or path[0] != START:
        return None
    step = path[1]
    if step == learned_route[1]:
        return "learned"
    if novel_route is not None and step == novel_route[1]:
        return "novel"
    return "dead_end"


verify_templates()
