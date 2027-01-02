from __future__ import annotations

import hashlib
from typing import Any
from unittest.mock import patch

from harness.actions.navigation import EVAL_MAX_DISPLAY_EXITS, MAX_DISPLAY_EXITS
from harness.actions.pathfinding import VISIBLE_CUT_TREE_RADIUS, warp_tiles
from harness.actions.registry import (
    EVAL_SYSTEM_PROMPT,
    EVAL_SYSTEM_PROMPT_BASE,
    EVAL_TOOLS,
)
from harness.config import HarnessConfig, build_run_manifest
from harness.examples.gym_agent import GymAgent
from harness.perception.events import goto_history_outcome


def _make_agent(config: HarnessConfig) -> GymAgent:
    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        return GymAgent(config=config)


def _celadon_city_status(*, gym_tree_cut: bool = False) -> dict[str, Any]:
    width, height = 50, 36
    impassable: set[tuple[int, int]] = set()

    for x in range(0, 36):
        impassable.add((x, 25))
    for y in range(25, height):
        impassable.add((35, y))
    if gym_tree_cut:
        impassable.discard((35, 32))

    for y in range(18, 23):
        impassable.add((47, y))
    for x in range(47, width):
        impassable.add((x, 18))
        impassable.add((x, 22))

    impassable.add((10, 27))

    cut_trees: list[list[int]] = [[47, 20]]
    if not gym_tree_cut:
        cut_trees.append([35, 32])

    exits = [
        {"x": 8, "y": 13, "to": "Celadon Mart 1f"},
        {"x": 10, "y": 13, "to": "Celadon Mart 1f"},
        {"x": 24, "y": 9, "to": "Celadon Mansion 1f"},
        {"x": 24, "y": 3, "to": "Celadon Mansion 1f"},
        {"x": 25, "y": 3, "to": "Celadon Mansion 1f"},
        {"x": 41, "y": 9, "to": "Celadon Pokecenter"},
        {"x": 12, "y": 27, "to": "Celadon Gym"},
        {"x": 28, "y": 19, "to": "Game Corner"},
        {"x": 39, "y": 19, "to": "Celadon Mart 5F"},
        {"x": 33, "y": 19, "to": "Game Corner Prize Room"},
        {"x": 31, "y": 23, "to": "Celadon Diner"},
        {"x": 43, "y": 27, "to": "Celadon Hotel"},
    ]

    return {
        "map_id": 6,
        "map_name": "Celadon City",
        "game_started": True,
        "control": "OVERWORLD",
        "party": [],
        "badges": ["Boulder", "Cascade", "Thunder"],
        "money": 2500,
        "exits": exits,
        "connections": {},
        "objects": [],
        "bg_objects": [{"x": 10, "y": 27, "kind": "sign"}],
        "collision": {
            "width": width,
            "height": height,
            "impassable": [list(t) for t in sorted(impassable)],
            "cut_trees": cut_trees,
            "hops": [],
            "pair_edges": [],
        },
    }


def _celadon_state(*, x: int = 6, y: int = 23, gym_tree_cut: bool = False) -> dict[str, Any]:
    return {
        "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
        "pokemon": {
            "x": x,
            "y": y,
            "facing": 0x00,
            "font_loaded": 0,
            "window_y": 0x90,
            "joy_ignore": 0,
        },
        "status": _celadon_city_status(gym_tree_cut=gym_tree_cut),
    }


def _multi_tree_chain_status(*, tree1_cut: bool = False, tree2_cut: bool = False) -> dict[str, Any]:
    impassable: list[list[int]] = []
    for y in range(8):
        if y != 3 or not tree1_cut:
            impassable.append([4, y])
        if y != 3 or not tree2_cut:
            impassable.append([8, y])
    cut_trees: list[list[int]] = []
    if not tree1_cut:
        cut_trees.append([4, 3])
    if not tree2_cut:
        cut_trees.append([8, 3])
    return {
        "map_id": 20,
        "map_name": "Tree Chain Route",
        "game_started": True,
        "control": "OVERWORLD",
        "party": [],
        "badges": [],
        "money": 1000,
        "exits": [
            {"x": 2, "y": 2, "to": "Near Cave"},
            {"x": 6, "y": 2, "to": "Mid House"},
            {"x": 10, "y": 2, "to": "Far Gym"},
        ],
        "connections": {},
        "objects": [],
        "bg_objects": [],
        "collision": {
            "width": 12,
            "height": 8,
            "impassable": impassable,
            "cut_trees": cut_trees,
            "hops": [],
            "pair_edges": [],
        },
    }


def test_celadon_12_exits_not_truncated_and_identifies_exact_gym_cut_tree() -> None:
    state = _celadon_state(x=6, y=23, gym_tree_cut=False)
    status = state["status"]
    assert len(status["exits"]) == 12

    eval_agent = _make_agent(HarnessConfig.eval_preset())
    with patch.object(eval_agent, "state", return_value=state):
        exit_lines = eval_agent._format_exits(status, 6, 23, status["exits"])
        obs = eval_agent._observation_text(status)

    assert len(exit_lines) == 12
    assert all("reachable" in line and "not reachable" not in line for line in exit_lines[:11])
    assert exit_lines[11] == (
        "(12,27) -> unknown not reachable from here "
        "(behind cuttable tree at (35,32)) not taken yet"
    )
    assert "(12,27) -> unknown not reachable from here (behind cuttable tree at (35,32))" in obs
    assert "(47,20)" not in obs
    assert "Celadon Gym" not in obs

    stream_agent = _make_agent(HarnessConfig.stream_preset())
    with patch.object(stream_agent, "state", return_value=state):
        stream_exit_lines = stream_agent._format_exits(status, 6, 23, status["exits"])
        stream_obs = stream_agent._observation_text(status)

    assert len(stream_exit_lines) == MAX_DISPLAY_EXITS
    assert "(behind cuttable tree" not in stream_obs


def test_eval_goto_behind_distant_celadon_cut_tree_reports_exact_tree_coords() -> None:
    state = _celadon_state(x=6, y=23, gym_tree_cut=False)
    eval_agent = _make_agent(HarnessConfig.eval_preset())
    with patch.object(eval_agent, "state", return_value=state):
        res_yard = eval_agent._tool_goto(5, 27)
        res_gym = eval_agent._tool_goto(12, 27)
        res_sign = eval_agent._tool_goto(10, 27)

    for tx, ty, res in [
        (5, 27, res_yard),
        (12, 27, res_gym),
        (10, 27, res_sign),
    ]:
        assert res["no_path"] is True
        assert res.get("behind_cut_tree") is True
        assert res.get("blocking_cut_tree") == {"x": 35, "y": 32}
        assert res.get("message") == (
            f"no path to ({tx},{ty}): blocked by cuttable tree at (35,32)"
        )
        assert "(47,20)" not in str(res.get("message") or "")
        assert (
            goto_history_outcome(res)
            == "no_path (blocked by cuttable tree at (35,32))"
        )

    assert (
        eval_agent._nav._target_behind_cut_tree(
            state["status"],
            6,
            6,
            23,
            12,
            27,
            warp_tiles(state["status"]),
        )
        is True
    )
    assert eval_agent._nav._blocking_cut_tree_for_target(
        state["status"],
        6,
        6,
        23,
        12,
        27,
        warp_tiles(state["status"]),
    ) == (35, 32)


def test_multi_tree_chain_reports_first_reachable_tree_not_second() -> None:
    status_both = _multi_tree_chain_status(tree1_cut=False, tree2_cut=False)
    state_both = {
        "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
        "pokemon": {"x": 1, "y": 3, "facing": 0x0C, "font_loaded": 0, "window_y": 0x90, "joy_ignore": 0},
        "status": status_both,
    }
    eval_agent = _make_agent(HarnessConfig.eval_preset())
    with patch.object(eval_agent, "state", return_value=state_both):
        obs_both = eval_agent._observation_text(status_both)
        goto_far = eval_agent._tool_goto(10, 3)
        goto_tree2 = eval_agent._tool_goto(8, 3)

    assert "(6,2) -> unknown not reachable from here (behind cuttable tree at (4,3))" in obs_both
    assert "(10,2) -> unknown not reachable from here (behind cuttable tree at (4,3))" in obs_both
    assert "(8,3)" not in obs_both

    assert goto_far["no_path"] is True
    assert goto_far.get("behind_cut_tree") is True
    assert goto_far.get("blocking_cut_tree") == {"x": 4, "y": 3}
    assert goto_far.get("message") == "no path to (10,3): blocked by cuttable tree at (4,3)"

    assert goto_tree2["no_path"] is True
    assert goto_tree2.get("behind_cut_tree") is True
    assert goto_tree2.get("blocking_cut_tree") == {"x": 4, "y": 3}

    status_second_only = _multi_tree_chain_status(tree1_cut=True, tree2_cut=False)
    state_second_only = {**state_both, "status": status_second_only}
    with patch.object(eval_agent, "state", return_value=state_second_only):
        obs_second = eval_agent._observation_text(status_second_only)
        goto_far_after = eval_agent._tool_goto(10, 3)

    assert "(6,2) -> unknown reachable" in obs_second
    assert "(10,2) -> unknown not reachable from here (behind cuttable tree at (8,3))" in obs_second
    assert goto_far_after["no_path"] is True
    assert goto_far_after.get("behind_cut_tree") is True
    assert goto_far_after.get("blocking_cut_tree") == {"x": 8, "y": 3}
    assert goto_far_after.get("message") == "no path to (10,3): blocked by cuttable tree at (8,3)"


def test_shortcut_tree_prefers_single_required_tree_and_shortest_path_tiebreak() -> None:
    impassable: set[tuple[int, int]] = set()
    for y in range(0, 6):
        impassable.add((2, y))
    impassable.discard((2, 5))
    impassable.add((2, 2))
    for y in range(0, 7):
        impassable.add((6, y))
    impassable.add((6, 2))

    status: dict[str, Any] = {
        "map_id": 21,
        "map_name": "Shortcut Test",
        "game_started": True,
        "control": "OVERWORLD",
        "party": [],
        "badges": [],
        "money": 0,
        "exits": [{"x": 8, "y": 2, "to": "Target Door"}],
        "connections": {},
        "objects": [],
        "bg_objects": [],
        "collision": {
            "width": 10,
            "height": 7,
            "impassable": [list(t) for t in sorted(impassable)],
            "cut_trees": [[2, 2], [6, 2]],
            "hops": [],
            "pair_edges": [],
        },
    }
    state = {
        "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
        "pokemon": {"x": 1, "y": 2, "facing": 0x0C, "font_loaded": 0, "window_y": 0x90, "joy_ignore": 0},
        "status": status,
    }
    eval_agent = _make_agent(HarnessConfig.eval_preset())
    with patch.object(eval_agent, "state", return_value=state):
        obs = eval_agent._observation_text(status)
        res = eval_agent._tool_goto(8, 2)

    assert "(8,2) -> unknown not reachable from here (behind cuttable tree at (6,2))" in obs
    assert res.get("blocking_cut_tree") == {"x": 6, "y": 2}

    parallel_impassable = [[4, y] for y in range(18)]
    parallel_status: dict[str, Any] = {
        **status,
        "map_id": 22,
        "exits": [{"x": 8, "y": 5, "to": "Parallel Door"}],
        "collision": {
            "width": 10,
            "height": 18,
            "impassable": parallel_impassable,
            "cut_trees": [[4, 5], [4, 15]],
            "hops": [],
            "pair_edges": [],
        },
    }
    parallel_state = {
        "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
        "pokemon": {"x": 1, "y": 5, "facing": 0x0C, "font_loaded": 0, "window_y": 0x90, "joy_ignore": 0},
        "status": parallel_status,
    }
    with patch.object(eval_agent, "state", return_value=parallel_state):
        parallel_res = eval_agent._tool_goto(8, 5)
    assert parallel_res.get("blocking_cut_tree") == {"x": 4, "y": 5}


def test_npc_block_does_not_false_positive_behind_cut_tree() -> None:
    impassable = [[4, y] for y in range(8) if y != 3]
    impassable.extend([[8, y] for y in range(8)])
    pos = [2, 3]

    def _state() -> dict[str, Any]:
        status: dict[str, Any] = {
            "map_id": 23,
            "map_name": "NPC Guard Town",
            "game_started": True,
            "control": "OVERWORLD",
            "party": [],
            "badges": [],
            "money": 0,
            "exits": [],
            "connections": {},
            "objects": [{"slot": 1, "x": 4, "y": 3, "stationary": True}],
            "bg_objects": [],
            "collision": {
                "width": 12,
                "height": 8,
                "impassable": impassable,
                "cut_trees": [[8, 3]],
                "hops": [],
                "pair_edges": [],
            },
        }
        return {
            "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
            "pokemon": {
                "x": pos[0],
                "y": pos[1],
                "facing": 0x0C,
                "font_loaded": 0,
                "window_y": 0x90,
                "joy_ignore": 0,
            },
            "status": status,
        }

    eval_agent = _make_agent(HarnessConfig.eval_preset())

    def _step(direction: str, _before_map: Any) -> bool:
        if direction == "RIGHT" and pos == [2, 3]:
            pos[0] = 3
            return True
        if direction == "RIGHT" and pos == [3, 3]:
            eval_agent._nav.record_wall(23, 3, 3, "RIGHT", _state()["status"])
            return False
        return False

    with (
        patch.object(eval_agent, "state", side_effect=_state),
        patch.object(eval_agent, "_single_step", side_effect=_step),
    ):
        res_behind_npc = eval_agent._tool_goto(6, 3)

    assert res_behind_npc["no_path"] is True
    assert "behind_cut_tree" not in res_behind_npc
    assert "blocking_cut_tree" not in res_behind_npc
    assert "blocked by cuttable tree" not in str(res_behind_npc.get("message") or "")
    assert res_behind_npc.get("blocked_by_object") == {"x": 4, "y": 3}
    assert goto_history_outcome(res_behind_npc) == "no_path"


def test_cut_tree_coordinate_fallbacks_remain_clean() -> None:
    assert (
        goto_history_outcome({"no_path": True, "behind_cut_tree": True})
        == "no_path (blocked by cuttable tree)"
    )

    state = _celadon_state(x=6, y=23, gym_tree_cut=False)
    eval_agent = _make_agent(HarnessConfig.eval_preset())
    with (
        patch.object(eval_agent, "state", return_value=state),
        patch.object(
            eval_agent._nav, "_target_cut_tree_block", return_value=(True, None)
        ),
    ):
        res = eval_agent._tool_goto(12, 27)
    assert res["no_path"] is True
    assert res.get("behind_cut_tree") is True
    assert "blocking_cut_tree" not in res
    assert res.get("message") == "no path to (12,27): blocked by cuttable tree"
    assert goto_history_outcome(res) == "no_path (blocked by cuttable tree)"

    with (
        patch.object(eval_agent, "state", return_value=state),
        patch.object(
            eval_agent._nav,
            "_cut_tree_cleared_first_trees",
            return_value={(12, 27): ((1, 10, -1, -1), None)},
        ),
    ):
        lines = eval_agent._format_exits(
            state["status"], 6, 23, state["status"]["exits"]
        )
    gym_line = next(line for line in lines if line.startswith("(12,27)"))
    assert "(behind cuttable tree)" in gym_line
    assert "at (" not in gym_line


def test_invariants_eval_prompt_tools_comparability_hash_and_stream_preset_untouched() -> None:
    cfg = HarnessConfig.eval_preset()
    manifest = build_run_manifest(
        cfg,
        resolved_model=cfg.resolved_model(),
        rom_sha256="rom-hash",
        start_state_sha256="state-hash",
        git_sha="5298bf24",
        git_dirty=False,
    )
    assert (
        hashlib.sha256(EVAL_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
        == "7fb096a283a23cbf77e9c976772d4ec5ad697046474e8d123519d8e1c5671e43"
    )
    assert (
        hashlib.sha256(EVAL_SYSTEM_PROMPT_BASE.encode("utf-8")).hexdigest()
        == "5ba754d892b8c7b735cb0c50dd9d26c92b3d24ac4170778b493f10300491fd50"
    )
    assert len(EVAL_TOOLS) == 15
    assert (
        manifest["system_prompt_sha256"]
        == "7fb096a283a23cbf77e9c976772d4ec5ad697046474e8d123519d8e1c5671e43"
    )
    assert (
        manifest["tool_schemas_sha256"]
        == "cd5e74265a62d2056c73af99469b5646c14677f849ea6982b375b661116b2b0a"
    )
    assert (
        manifest["comparability_hash"]
        == "ab2e9d6186052397aa39cc8753186e284fc034bfbf0c470843cf9d4290e4d888"
    )
    assert VISIBLE_CUT_TREE_RADIUS == 4
    assert MAX_DISPLAY_EXITS == 10
    assert EVAL_MAX_DISPLAY_EXITS == 24

    stream = HarnessConfig.stream_preset()
    assert stream.guidance_mode == "walkthrough"
    assert stream.semantic_actions is False
    assert stream.puzzle_state is False
    assert stream.free_memory_turn is False
    assert stream.factual_journal is False
    assert stream.rom_oracle_nav is True
    assert stream.strategy_prompt is True
