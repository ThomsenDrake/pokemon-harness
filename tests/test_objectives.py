"""Synthetic WRAM only. No game, network or LLM needed."""
from unittest.mock import patch

import pytest

from env.gamestate import read_game_status
from env.symbols import SymbolMap
from harness.meta import BADGE_ORDER, FRLG_MILESTONES
from harness.objectives import HM_TEACH_ROUTE, Guidance, Objective, STEPS, event_bits
from test_gamestate import _STORY_LABELS, _build_memory, _set_event
from test_gym_agent import _goto_response, _play_turn_stack, make_agent
from test_meta import make_meta


@pytest.fixture
def cerulean():
    memory = _build_memory()
    memory.update({0xD057: 0, 0xD356: 3, 0xD35E: 3, 0xD31D: 3})
    for i, item in enumerate((0xEA, 0x2A, 0xD3)):  # TM34, Helix Fossil, TM11
        memory[0xD31E + 2 * i] = item
        memory[0xD31F + 2 * i] = 1
    for event in (34, 37, 56, 119, 191, 1407):  # BEAT_MISTY, GOT_HELIX_FOSSIL
        _set_event(memory, event)
    return memory


SYMBOLS = SymbolMap(labels={
    **_STORY_LABELS, "wToggleableObjectFlags": 0xD5A6,
    "wTownVisitedFlag": 0xD70B, "wStatusFlags1": 0xD728,
})


def snapshot(memory):
    return read_game_status(SYMBOLS, lambda addr: memory.get(addr, 0))


def test_towns_and_saffron_gate_without_history(cerulean):
    cerulean.update({0xD356: 0x1F, 0xD70B: 1 << 3, 0xD728: 1 << 5})
    status = snapshot(cerulean)
    assert status["towns_visited"] == [3] and not status["saffron_open"]
    meta, *_ = make_meta()
    assert meta.objective(status, set()).progress == ()
    cerulean[0xD728] |= 1 << 6
    status = snapshot(cerulean)
    assert status["saffron_open"]
    assert meta.objective(status, set()).progress == ("gate",)
    cerulean[0xD70C] = 1 << 2  # Town 10, Saffron, in the second byte.
    status = snapshot(cerulean)
    assert status["towns_visited"] == [3, 10]
    assert make_meta()[0].objective(status, set()).key == "silph"


def test_optional_ram_failure_keeps_status_and_previous_objective(cerulean):
    def bad_read(addr):
        if addr == 0xD728:
            raise OSError("unreadable")
        return cerulean.get(addr, 0)

    meta, *_ = make_meta()
    previous = meta.objective(snapshot(cerulean), set())
    _set_event(cerulean, 1372)
    partial = read_game_status(SYMBOLS, bad_read)
    assert partial["map_id"] == 3 and partial["badges"] == ["Boulder", "Cascade"]
    assert meta.objective(partial, set()) == previous
    assert meta.objective({}, set()) == previous
    assert meta.objective(snapshot(cerulean), set()).key == "house"


def test_bad_flags_keep_hint_and_allow_action_then_recover(cerulean):
    agent = make_agent()
    status = snapshot(cerulean)
    labels = {"x": 20, "y": 27}
    live = {"status": {**status, "event_bits": "invalid"}, "pokemon": labels}
    with _play_turn_stack(agent, live, lambda *_args, **_kwargs: _goto_response()):
        for _ in range(25):
            agent._tick_objective(status, labels)
        assert agent._play_one_turn()
        agent._tool_goto.assert_called_once()
        text = next(call.args[1]["text"] for call in agent.emit.call_args_list
                    if call.args[0] == "observation")
        assert STEPS["bridge"].title in text and STEPS["bridge"].landmark in text
        assert agent._overlay_goal(live["status"]) == STEPS["bridge"].title
        assert agent._meta.guidance.objective_turns == 24
        assert any(c.args[0] == "objective_error" for c in agent.emit.call_args_list)
        agent._tick_objective({**status, "map_id": 35}, labels)
        assert agent._meta.guidance.key == "route25" and agent._meta.guidance.tier == 0


def _party_with_none_moves(status):
    party = [dict(mon) for mon in (status.get("party") or [{"slot": 1, "level": 5}])]
    party[0]["moves"] = None
    return party


@pytest.mark.parametrize("mutate", [
    lambda status: {**status, "event_bits": "invalid"},
    lambda status: {**status, "event_bits": None},
    lambda status: {**status, "party": _party_with_none_moves(status)},
])
def test_bad_objective_snapshot_keeps_turn_running(cerulean, mutate):
    agent = make_agent()
    status = snapshot(cerulean)
    labels = {"x": 20, "y": 27}
    live = {"status": mutate(status), "pokemon": labels}
    with _play_turn_stack(agent, {"status": status, "pokemon": labels}, lambda *_args, **_kwargs: _goto_response()):
        agent._tick_objective(status, labels)
        previous = agent._meta.guidance.last_objective
        hint = (agent._meta.guidance.key, agent._meta.guidance.tier, agent._meta.guidance.objective_turns)
        agent.state.side_effect = lambda: live
        agent._status.side_effect = lambda: live["status"]
        assert agent._play_one_turn()
        agent._tool_goto.assert_called_once()
        assert agent._meta.guidance.last_objective == previous
        assert (agent._meta.guidance.key, agent._meta.guidance.tier, agent._meta.guidance.objective_turns) == hint
        text = next(call.args[1]["text"] for call in agent.emit.call_args_list
                    if call.args[0] == "observation")
        assert STEPS["bridge"].title in text
        assert agent._overlay_goal(live["status"]) == STEPS["bridge"].title
        errors = [call for call in agent.emit.call_args_list if call.args[0] == "objective_error"]
        assert len(errors) == 1
        agent._tick_objective(live["status"], labels)
        assert sum(call.args[0] == "objective_error" for call in agent.emit.call_args_list) == 1


def test_select_exception_keeps_turn_running(cerulean):
    agent = make_agent()
    status = snapshot(cerulean)
    labels = {"x": 20, "y": 27}
    live = {"status": status, "pokemon": labels}
    with _play_turn_stack(agent, live, lambda *_args, **_kwargs: _goto_response()), \
            patch("harness.meta.select", side_effect=RuntimeError("bad snapshot")):
        agent._meta.guidance.last_objective = Objective("bridge", "Thunder Badge", ())
        agent._meta.guidance.key = "bridge"
        agent._meta.guidance.tier = 1
        agent._meta.guidance.objective_turns = 12
        assert agent._play_one_turn()
        agent._tool_goto.assert_called_once()
        assert agent._meta.guidance.last_objective.key == "bridge"
        assert agent._meta.guidance.tier == 1 and agent._meta.guidance.objective_turns == 12
        text = next(call.args[1]["text"] for call in agent.emit.call_args_list
                    if call.args[0] == "observation")
        assert STEPS["bridge"].title in text
        assert agent._overlay_goal(status) == STEPS["bridge"].title
        assert any(call.args[0] == "objective_error" for call in agent.emit.call_args_list)


def test_failed_selection_at_start_and_after_restore(cerulean):
    agent = make_agent()
    status = snapshot(cerulean)
    agent._meta.objective(status, set())
    agent._meta.restore({})
    with patch("harness.meta.select", side_effect=RuntimeError("bad snapshot")), \
            patch.object(agent, "state", return_value={"status": status}), patch.object(agent, "emit"):
        agent._tick_objective(status, {})
        assert STEPS["bridge"].title not in agent._observation_text(status)
        assert agent._overlay_goal(status) == "Beat the Champion"
    assert agent._overlay_goal(status) == STEPS["bridge"].title


def test_cerulean_save_and_pret_bits(cerulean):
    status = snapshot(cerulean)
    assert status["story"]["gyms_beaten"] == ["Brock", "Misty"]
    assert [item["name"] for item in status["bag"]] == ["TM34", "Helix Fossil", "TM11"]
    assert not status["cerulean_guard_gone"]
    meta, *_ = make_meta()
    meta.restore({"reached": ["thunder-badge"]})
    obj = meta.objective(status, set())
    assert obj.step.title == "Reach Route 24 over Nugget Bridge"
    assert obj.chapter == "Thunder Badge" and not obj.progress
    _set_event(cerulean, 152)
    assert meta.objective(snapshot(cerulean), set()).progress == ("rival",)
    _set_event(cerulean, 1360)
    assert meta.objective(snapshot(cerulean), set()).key == "bill"
    _set_event(cerulean, 1372)
    cerulean[0xD5A7] = 2
    status = snapshot(cerulean)
    assert status["cerulean_guard_gone"]
    assert event_bits(status) & (1 << 1372)
    assert make_meta()[0].objective(status, set()).key == "house"
    _set_event(cerulean, 2305)
    assert snapshot(cerulean)["champion"]


def test_thunder_journey_and_early_hm(cerulean):
    meta, *_ = make_meta()
    visited = set()

    def visit(location, expected):
        cerulean[0xD35E] = location
        visited.add(location)
        assert meta.objective(snapshot(cerulean), visited).key == expected

    visit(35, "route25")
    visit(36, "bill")
    visit(88, "bill")  # Going inside doesn't prove Bill handed over the ticket.
    _set_event(cerulean, 1372)
    visit(3, "house")
    visit(62, "route5")
    visit(3, "route5")
    visit(16, "route6")
    visit(119, "route6")
    visit(17, "vermilion")
    visit(5, "captain")
    visit(101, "captain")
    _set_event(cerulean, 1504)
    visited.clear()
    visit(3, "cut")
    cerulean[0xD16B + 8] = 15
    visit(3, "vermilion-gym")
    visit(92, "thunder-badge")
    cerulean[0xD356] |= 4
    visit(92, "tunnel")


@pytest.mark.parametrize("badges,location,flags,items,expected", [
    (1, 61, [], [], "fossil"),
    (1, 61, [1406], [], "cerulean"),
    (2, 3, [1344], [], "route25"),
    (2, 3, [], [0xC4], "cut"),
    (2, 3, [], [0x3F], "house"),
    (2, 3, [1372, 167], [], "route5"),
    (2, 5, [1372], [], "captain"),
    (3, 232, [], [], "lavender"),
    (4, 6, [], [0x48], "fuji"),
    (4, 4, [296], [], "snorlax"),
    (5, 10, [1935], [], "saffron-gym"),
    (6, 7, [2176], [0x04], "surf-user"),
    (6, 8, [], [0x2B], "cinnabar-gym"),
    (7, 45, [], [], "earth-badge"),
    (8, 7, [568], [], "strength"),
    (8, 108, [], [], "teeth"),
    (8, 194, [], [0xC7], "strength"),
    (8, 245, [2273], [], "bruno"),
    (8, 246, [2281], [], "agatha"),
    (8, 247, [2289], [], "lance"),
    (8, 113, [2302], [], "champion"),
    (8, 174, [2273, 2281, 2289, 2302], [], "lorelei"),
    (8, 118, [], [], "complete"),
])
def test_resume_from_ram_without_sidecar(cerulean, badges, location, flags, items, expected):
    # Replace the two-badge save with an independent event snapshot.
    for address in range(0xD747, 0xD747 + 320):
        cerulean.pop(address, None)
    cerulean.update({0xD356: (1 << badges) - 1, 0xD35E: location, 0xD31D: len(items)})
    for flag in flags:
        _set_event(cerulean, flag)
    for i, item in enumerate(items):
        cerulean[0xD31E + 2 * i] = item
    assert make_meta()[0].objective(snapshot(cerulean), set()).key == expected


@pytest.mark.parametrize("badges,location,item,species,species_name,expected", [
    (2, 3, 0xC4, 0x1C, "Blastoise", "cut-user"),
    (2, 3, 0xC4, 0xB9, "Oddish", "cut"),
    (6, 7, 0xC6, 0xB9, "Oddish", "surf-user"),
    (6, 7, 0xC6, 0x1C, "Blastoise", "surf"),
    (8, 7, 0xC7, 0xB9, "Oddish", "strength-user"),
    (8, 7, 0xC7, 0x1C, "Blastoise", "strength"),
])
def test_hm_objective_requires_compatible_party_species(
        cerulean, badges, location, item, species, species_name, expected):
    cerulean.update({
        0xD356: (1 << badges) - 1,
        0xD35E: location,
        0xD31D: 2,
        0xD31E: item,
        0xD31F: 1,
        0xD320: 0x04,
        0xD321: 1,
        0xD164: species,
        0xD16B: species,
    })
    status = snapshot(cerulean)
    assert status["party"][0]["species"] == species_name
    assert make_meta()[0].objective(status, set()).key == expected


def test_hm_observation_has_item_route_and_compatible_hint(cerulean):
    cerulean.update({0xD35E: 3, 0xD31D: 1, 0xD31E: 0xC4, 0xD31F: 1, 0xD16B: 0xB9})
    status = snapshot(cerulean)
    agent = make_agent()
    with patch.object(agent, "state", return_value={"status": status}), patch.object(agent, "emit"):
        agent._tick_objective(status, {})
        agent._meta.guidance.tier = 4
        text = agent._observation_text(status)
    assert HM_TEACH_ROUTE in text
    assert STEPS["cut"].navigation in text
    assert "Check party compatibility and PC storage for HM01." not in text


def test_out_of_order_and_league_reset():
    meta, *_ = make_meta()
    assert meta.objective({"badges": ["Boulder", "Cascade", "Rainbow"]}, set()).key == "bridge"
    status = {"badges": list(BADGE_ORDER), "map_id": 174}
    assert meta.objective(status, {245, 246, 247, 113}).key == "lorelei"
    meta.milestones = FRLG_MILESTONES
    assert meta.objective(status, set()) is None


def test_league_blackout_before_lobby_clears_round_flags(cerulean):
    meta, *_ = make_meta()
    cerulean.update({0xD356: 0xFF, 0xD35E: 41, 0xD16B + 8: 70})  # Viridian Center, Strength
    for event in (2273, 2281):
        _set_event(cerulean, event)
    history = {108, 194, 198, 9, 174, 245, 246, 247}
    assert meta.objective(snapshot(cerulean), history).key == "plateau"
    cerulean[0xD35E] = 174
    assert meta.objective(snapshot(cerulean), history).key == "lorelei"


def test_bounded_escalation_and_real_advances():
    g = Guidance()
    bridge = Objective("bridge", "Thunder Badge", ())
    for n in range(69):
        result = g.tick(bridge, 0, n, False)  # continuous new tiles
        assert result["tier"] == sum(n >= t for t in (20, 32, 48, 68))
        assert result["exploration_turns"] == 0
    progress = Objective("bridge", "Thunder Badge", (), ("rival",))
    assert g.tick(progress, 1 << 152, 68, True)["tier"] == 0
    assert g.objective_turns == 0
    for n in range(1, 61):
        assert g.tick(progress, 1 << 152, 68, False)["tier"] == sum(n >= t for t in (12, 24, 40, 60))
    assert g.tick(progress, 0, 69, False)["tier"] == 4
    transition = g.tick(Objective("route25", "Thunder Badge", ()), 0, 69, False)
    assert transition["previous"] == "bridge" and transition["tier"] == 0


def test_counter_resets_require_novelty():
    g = Guidance()
    obj = Objective("bridge", "Thunder Badge", ())
    for bits in (0, 0, 2, 0, 2):
        g.tick(obj, bits, 0, False)
    assert (g.exploration_turns, g.objective_turns) == (2, 4)
    g.interaction((3, 11))
    assert g.exploration_turns == 0
    g.tick(obj, 2, 0, False)
    g.interaction((3, 11))
    assert (g.exploration_turns, g.objective_turns) == (1, 5)


def test_press_tracks_a_new_conversation_once_even_if_npc_moves():
    agent = make_agent()
    g = agent._meta.guidance
    npc = {"x": 27, "y": 12, "slot": 11}
    labels = {"x": 27, "y": 13, "facing": 4, "font_loaded": 0, "window_y": 0x90}
    state = {"status": {"map_id": 3, "objects": [npc]}, "pokemon": labels}
    with patch.object(agent, "state", return_value=state), patch.object(agent, "sequence"), \
            patch.object(agent, "press", side_effect=lambda _: labels.update(font_loaded=1)):
        g.exploration_turns = g.objective_turns = 9
        agent._tool_press(["A"])
        assert (g.exploration_turns, g.objective_turns) == (0, 9)
        g.exploration_turns = 5
        npc["x"] += 1
        labels.update(x=28, font_loaded=0)
        agent._tool_press(["A", "A"])
        assert (g.exploration_turns, g.objective_turns) == (5, 9)


def test_gym_trace_and_pauses(cerulean):
    agent = make_agent()
    status = snapshot(cerulean)
    state = {"status": status, "pokemon": {"x": 20, "y": 27}}
    with patch.object(agent, "state", return_value=state), patch.object(agent, "emit") as emit:
        agent._tick_objective(status, state["pokemon"])
        for labels in ({"joy_ignore": 1}, {"walk_counter": 2}, {"font_loaded": 1},
                       {"status_flags5": 128}, {"sprites_enabled": 0xFF}):
            state["pokemon"] = labels
            agent._tick_objective(status, state["pokemon"])
            assert emit.call_args.args[1]["paused"]
        state["pokemon"] = {"x": 20, "y": 27}
        agent._tick_objective({**status, "battle": {"kind": "wild"}}, state["pokemon"])
        assert emit.call_args.args == ("objective", {
            "objective": "bridge", "title": STEPS["bridge"].title, "chapter": "Thunder Badge",
            "previous": None, "tier": 0, "objective_turns": 0, "exploration_turns": 0, "paused": True,
        })
        agent._tick_objective(status, state["pokemon"])
        agent._remember_tile(3, 21, 27)
        agent._tick_objective(status, state["pokemon"])
        assert emit.call_args.args[1]["exploration_turns"] == 0
        assert agent._meta.guidance.objective_turns == 2
        text = agent._observation_text(status)
        assert "CURRENT OBJECTIVE: Reach Route 24 over Nugget Bridge" in text
        assert "Route 25" not in text and "HINT:" not in text and "Lt. Surge" not in text
        assert agent._overlay_goal(status) == STEPS["bridge"].title
        assert agent._meta.guidance.objective_turns == 2
