"""Geometry checks for the flashed green, yellow, and red routes."""

from random import Random

import pytest

from maze_pilot.maze import (
    GOAL,
    START,
    canonical_route,
    classify_first_step,
    classify_route,
    practice_maze,
    strip_backtracks,
    test_maze as build_test_maze,
    turn_count,
    verify_maze,
)
from maze_pilot.maze_trials import assignment_for


def test_fixed_routes_match_the_path_memory_task() -> None:
    assert canonical_route("green")[1] == (START[0], START[1] - 1)
    assert canonical_route("yellow")[1] == (START[0] + 1, START[1])
    assert canonical_route("red")[1] == (START[0] + 1, START[1])
    assert turn_count(canonical_route("green")) == 1
    assert turn_count(canonical_route("yellow")) == 3
    assert turn_count(canonical_route("red")) == 7
    for color in ("green", "yellow", "red"):
        route = canonical_route(color)
        assert len(route) - 1 == 10
        assert route[0] == START and route[-1] == GOAL


def test_routes_are_not_mirrored() -> None:
    with pytest.raises(ValueError, match="not mirrored"):
        canonical_route("green", mirrored=True)


def test_practice_is_a_full_board_with_one_route() -> None:
    maze = practice_maze("yellow")
    assert maze.novel_route is None
    assert maze.learned_route == canonical_route("yellow")
    assert len(maze.open_edges) > len(maze.learned_route)


def test_test_maze_flashes_a_disjoint_up_right_route() -> None:
    maze = build_test_maze("green", rng=Random(1))
    assert maze.novel_route is not None
    assert maze.novel_route[1] != maze.learned_route[1]
    assert set(maze.novel_route) & set(maze.learned_route) == {START, GOAL}
    assert len(maze.novel_route) == len(maze.learned_route)
    verify_maze(maze)


def test_repeated_test_routes_differ() -> None:
    reserved: set[tuple[tuple[int, int], ...]] = set()
    routes = [
        build_test_maze("red", rng=Random(index), reserved_extra=reserved).novel_route
        for index in range(5)
    ]
    assert len(set(routes)) == 5


def test_strip_backtracks_and_route_labels() -> None:
    learned = (START, (0, 4), GOAL)
    poked = (START, (0, 4), (0, 3), (0, 4), GOAL)
    assert strip_backtracks(poked) == (START, (0, 4), GOAL)
    assert classify_route(learned, learned, None) == "learned"
    exact = canonical_route("green")
    assert classify_route(exact, exact, None) == "learned"
    novel = canonical_route("yellow")
    assert classify_first_step(novel, exact, novel) == "novel"


def test_learning_orders_cover_the_six_permutations() -> None:
    orders = {assignment_for(index).practice_order for index in range(6)}
    assert len(orders) == 6
    assert assignment_for(0).practice_order[0] == "green"
    assert assignment_for(0).test_order != assignment_for(0).practice_order
