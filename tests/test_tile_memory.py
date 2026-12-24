"""Stood-on tile memory: record, persist, and list reachable unexplored edges."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from harness.durable_memory import atomic_write_json, load_memory_file
from harness.examples.gym_agent import (
    BIT_ON_DUNGEON_WARP,
    reachable_tiles,
    unexplored_edges,
)
from tests.test_goto_collision import GridGame, _MAP_ID, _run_goto, _run_move
from tests.test_gym_agent import make_agent
from tests.test_warp_memory import WarpGame, _run_press as _run_warp_press


def _observe(agent, game: GridGame) -> str:
    with patch.object(agent, "state", side_effect=game.state):
        return agent._observation_text(game.state()["status"])


def test_visit_recording_keeps_unique_tiles_per_map() -> None:
    agent = make_agent()
    game = GridGame(5, 5, start=(1, 1))
    with patch.object(agent, "state", side_effect=game.state), patch.object(
        agent, "press", side_effect=game.press
    ), patch.object(agent, "sequence", side_effect=game.sequence):
        agent._record_tile_visit()
        agent._record_tile_visit()
        _run_move(agent, game, "RIGHT", 2)
        agent._record_tile_visit()

    assert agent._tiles[_MAP_ID] == {(1, 1), (2, 1), (3, 1)}

    other = {
        "pokemon": {"x": 4, "y": 2, "joy_ignore": 0, "walk_counter": 0},
        "status": {"game_started": True, "map_id": 99, "map_name": "other"},
    }
    with patch.object(agent, "state", return_value=other):
        agent._record_tile_visit(other["status"])
    assert agent._tiles[99] == {(4, 2)}
    assert agent._tiles[_MAP_ID] == {(1, 1), (2, 1), (3, 1)}


def test_visit_recording_skips_pregame_and_unsettled_warps() -> None:
    agent = make_agent()
    pregame = {
        "pokemon": {"x": 0, "y": 0},
        "status": {"game_started": False, "map_id": 0},
    }
    with patch.object(agent, "state", return_value=pregame):
        agent._record_tile_visit(pregame["status"])
    assert agent._tiles == {}

    fading = {
        "pokemon": {
            "x": 5,
            "y": 6,
            "joy_ignore": 0,
            "walk_counter": 0,
            "status_flags3": BIT_ON_DUNGEON_WARP,
        },
        "status": {"game_started": True, "map_id": 59},
    }
    with patch.object(agent, "state", return_value=fading):
        agent._record_tile_visit(fading["status"])
    assert agent._tiles == {}


def test_goto_records_intermediate_stood_on_tiles() -> None:
    agent = make_agent()
    game = GridGame(6, 3, start=(0, 1))
    with patch.object(agent, "state", side_effect=game.state):
        agent._record_tile_visit()
    result = _run_goto(agent, game, 4, 1)
    assert result["arrived"] is True
    assert agent._tiles[_MAP_ID] == {(0, 1), (1, 1), (2, 1), (3, 1), (4, 1)}


def test_tile_memory_round_trips_through_checkpoint_and_disk(
    monkeypatch, tmp_path: Path
) -> None:
    path = tmp_path / "pokeblue.sav.memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(path))
    first = make_agent()
    first._tiles = {59: {(5, 6), (5, 7), (6, 7)}, 60: {(1, 1)}}
    snapshot = first.serialize_history()
    assert snapshot["tiles"]["59"] == [[5, 6], [5, 7], [6, 7]]

    restored = make_agent()
    restored.restore_history(snapshot)
    assert restored._tiles == first._tiles

    first._durable_memory_applied = True
    state = {
        "rom": {"filename": "pokeblue.gb"},
        "pokemon": {"x": 5, "y": 6},
        "status": {
            "game_started": True,
            "player_name": "BLUE",
            "player_id": 42,
            "play_time": "3:10",
            "map_id": 59,
            "map_name": "Mt Moon 1f",
            "party": [],
            "badges": [],
            "money": 0,
        },
    }
    with patch.object(first, "state", return_value=state):
        first._commit_durable_memory(state["status"])

    saved = load_memory_file(path)
    assert saved is not None
    assert saved["tiles"]["59"] == [[5, 6], [5, 7], [6, 7]]

    restarted = make_agent()
    restarted._prepare_durable_memory()
    with patch.object(restarted, "state", return_value=state), patch.object(
        restarted, "emit"
    ), patch.object(restarted, "save_state", return_value={}):
        restarted._maybe_restore_durable_memory(state)
    assert restarted._tiles == first._tiles


def test_old_memory_file_without_tiles_loads(monkeypatch, tmp_path: Path) -> None:
    path = tmp_path / "pokeblue.sav.memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(path))
    atomic_write_json(
        path,
        {
            "version": 1,
            "player_name": "BLUE",
            "player_id": 42,
            "play_time": "3:10",
            "play_minutes": 190,
            "rom": "pokeblue",
            "notes": "ladders in Mt Moon",
            "walls": {"59": ["5,6,RIGHT"]},
            "world": {"59": {"name": "Mt Moon 1f"}},
            "warps": {},
            "meta": {"reached": ["get-starter"]},
            "goal": "Reach Pewter City",
        },
    )
    loaded = load_memory_file(path)
    assert loaded is not None
    assert "tiles" not in loaded

    restarted = make_agent()
    restarted._prepare_durable_memory()
    state = {
        "rom": {"filename": "pokeblue.gb"},
        "status": {
            "game_started": True,
            "player_name": "BLUE",
            "player_id": 42,
            "play_time": "3:10",
            "map_id": 59,
        },
    }
    with patch.object(restarted, "state", return_value=state), patch.object(
        restarted, "emit"
    ), patch.object(restarted, "save_state", return_value={}):
        restarted._maybe_restore_durable_memory(state)
    assert restarted._notes == "ladders in Mt Moon"
    assert restarted._tiles == {}


def test_clear_durable_fields_drops_tile_visits() -> None:
    agent = make_agent()
    agent._tiles = {59: {(1, 1)}}
    agent._clear_durable_fields()
    assert agent._tiles == {}


def test_unexplored_edges_on_a_small_open_grid() -> None:
    reachable = reachable_tiles((0, 1), set(), bounds=(5, 3))
    visited = {(0, 1), (1, 1)}
    edges = unexplored_edges(reachable, visited, (1, 1), set(), bounds=(5, 3), cap=8)
    assert set(edges) == {(0, 0), (0, 2), (1, 0), (1, 2), (2, 1)}
    # Nearest to the player at (1,1) come first.
    assert edges[0] in {(0, 1), (1, 0), (1, 2), (2, 1)}
    assert (0, 1) not in edges  # already visited
    assert all(tile in reachable for tile in edges)


def test_unexplored_edges_omit_unreachable_pockets() -> None:
    walls = {f"2,{y},RIGHT" for y in range(3)} | {f"3,{y},LEFT" for y in range(3)}
    reachable = reachable_tiles((0, 1), walls, bounds=(5, 3))
    assert (4, 1) not in reachable
    edges = unexplored_edges(
        reachable, {(0, 1)}, (0, 1), walls, bounds=(5, 3), cap=8
    )
    assert edges
    assert all(tile[0] < 3 for tile in edges)
    assert (3, 1) not in edges
    assert (4, 1) not in edges


def test_unexplored_edges_cap_keeps_nearest_tiles() -> None:
    reachable = reachable_tiles((0, 4), set(), bounds=(9, 9))
    visited = {(0, y) for y in range(9)}
    uncapped = unexplored_edges(
        reachable, visited, (0, 4), set(), bounds=(9, 9), cap=-1
    )
    assert len(uncapped) == 9
    capped = unexplored_edges(
        reachable, visited, (0, 4), set(), bounds=(9, 9), cap=8
    )
    assert capped == [
        (1, 4),
        (1, 3),
        (1, 5),
        (1, 2),
        (1, 6),
        (1, 1),
        (1, 7),
        (1, 0),
    ]
    assert (1, 8) not in capped


def test_observation_lists_explored_counts_and_capped_edges() -> None:
    agent = make_agent()
    game = GridGame(9, 9, start=(0, 4))
    agent._tiles[_MAP_ID] = {(0, y) for y in range(9)}
    text = _observe(agent, game)
    explored = next(line for line in text.splitlines() if line.startswith("EXPLORED:"))
    edges = next(line for line in text.splitlines() if line.startswith("UNEXPLORED EDGES:"))
    reachable = reachable_tiles((0, 4), set(), bounds=(9, 9))
    assert explored == (
        f"EXPLORED: you have stood on 9 of {len(reachable)} tiles you can reach on this map"
    )
    listed = edges.removeprefix("UNEXPLORED EDGES: ").split(", ")
    assert listed == [
        "(1,4)",
        "(1,3)",
        "(1,5)",
        "(1,2)",
        "(1,6)",
        "(1,1)",
        "(1,7)",
        "(1,0)",
    ]
    assert "(1,8)" not in edges
    section = f"{explored}\n{edges}".lower()
    assert "go here" not in section
    assert "walk to" not in section


def test_observation_omits_explored_without_collision_bounds() -> None:
    agent = make_agent()
    state = {
        "rom": {"filename": "pokefirered.gba"},
        "pokemon": {"x": 6, "y": 6, "joy_ignore": 0, "walk_counter": 0},
        "status": {
            "game_started": True,
            "map_id": 1025,
            "map_name": "Pallet Town Red's House 2F",
            "party": [],
            "badges": [],
            "money": 0,
            "exits": [{"x": 6, "y": 1, "to": "Pallet Town Red's House 1F"}],
            "connections": {},
        },
    }
    with patch.object(agent, "state", return_value=state):
        text = agent._observation_text(state["status"])
    assert "EXPLORED:" not in text
    assert "UNEXPLORED EDGES:" not in text


def test_unexplored_edges_do_not_expand_through_visited_warps() -> None:
    warps = frozenset({(2, 1)})
    reachable = reachable_tiles((1, 1), set(), avoid=warps, bounds=(5, 3))
    assert (3, 1) in reachable
    visited = {(1, 1), (2, 1)}
    edges = unexplored_edges(
        reachable, visited, (1, 1), set(), bounds=(5, 3), avoid=warps, cap=-1
    )
    assert (3, 1) not in edges
    assert (2, 0) not in edges
    assert (2, 2) not in edges
    assert set(edges) == {(0, 1), (1, 0), (1, 2)}


def test_taken_ladder_source_is_recorded_and_not_listed_unexplored() -> None:
    agent = make_agent()
    game = WarpGame()
    _run_warp_press(agent, game, ["UP"])
    assert (5, 5) in agent._tiles[59]

    back = GridGame(12, 12, start=(5, 6))
    back.state = lambda: {  # type: ignore[method-assign]
        **GridGame.state(back),
        "status": {
            **GridGame.state(back)["status"],
            "map_id": 59,
            "map_name": "Mt Moon 1f",
            "exits": [{"x": 5, "y": 5, "to": "Mt Moon B1F"}],
        },
    }
    text = _observe(agent, back)
    assert "(5,5) -> Mt Moon B1F" in text and "used, leads to" in text
    edges = next(
        (line for line in text.splitlines() if line.startswith("UNEXPLORED EDGES:")),
        "",
    )
    assert "(5,5)" not in edges


def test_old_warp_memory_does_not_list_used_source_as_unexplored() -> None:
    agent = make_agent()
    agent._warps["14,5,5"] = {
        "map_id": 60,
        "x": 25,
        "y": 9,
        "name": "Mt Moon B1F",
    }
    game = GridGame(12, 12, start=(5, 6))
    game.state = lambda: {  # type: ignore[method-assign]
        **GridGame.state(game),
        "status": {
            **GridGame.state(game)["status"],
            "exits": [{"x": 5, "y": 5, "to": "Mt Moon B1F"}],
        },
    }
    agent._tiles[_MAP_ID] = {(5, 6)}
    text = _observe(agent, game)
    edges = next(
        (line for line in text.splitlines() if line.startswith("UNEXPLORED EDGES:")),
        "",
    )
    assert "(5,5)" not in edges
    explored = next(line for line in text.splitlines() if line.startswith("EXPLORED:"))
    # Current tile plus the used ladder source.
    assert "you have stood on 2 of" in explored
