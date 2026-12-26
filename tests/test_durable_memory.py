from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from harness.durable_memory import (
    DURABLE_KEYS,
    atomic_write_json,
    durable_payload,
    geography_mismatch_reason,
    history_from_payload,
    identity_from_status,
    live_memory_path,
    load_memory_file,
    memory_mismatch_reason,
    memory_path_from_env,
    merge_learned_warps,
)
from harness.examples.gym_agent import GymAgent


def make_agent() -> GymAgent:
    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        return GymAgent()


def _ingame_state(
    *,
    name: str = "BLUE",
    player_id: int = 42,
    play_time: str = "3:10",
    rom: str = "pokeblue.gb",
) -> dict:
    return {
        "rom": {"filename": rom},
        "pokemon": {"x": 5, "y": 6},
        "status": {
            "game_started": True,
            "player_name": name,
            "player_id": player_id,
            "play_time": play_time,
            "map_id": 1,
            "map_name": "Viridian City",
            "party": [],
            "badges": [],
            "money": 0,
        },
    }


def test_memory_path_defaults_next_to_battery_save(monkeypatch, tmp_path: Path) -> None:
    sav = tmp_path / "pokeblue.sav"
    monkeypatch.setenv("POKEMON_SAV_PATH", str(sav))
    monkeypatch.delenv("POKEMON_AGENT_MEMORY_PATH", raising=False)
    assert memory_path_from_env() == Path(str(sav) + ".memory.json")


def test_memory_path_override(monkeypatch, tmp_path: Path) -> None:
    override = tmp_path / "custom-memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(override))
    monkeypatch.setenv("POKEMON_SAV_PATH", str(tmp_path / "pokeblue.sav"))
    assert memory_path_from_env() == override


def test_durable_payload_omits_history_and_unknown_keys() -> None:
    payload = durable_payload(
        {
            "history": [{"role": "user", "content": "secret-looking"}],
            "notes": "mart is east",
            "walls": {"1": ["5,6,UP"]},
            "world": {"1": {"name": "Viridian City"}},
            "meta": {"reached": ["viridian-city"]},
            "api_key": "should-not-land",
        },
        identity=identity_from_status(
            {"player_name": "BLUE", "player_id": 42, "play_time": "3:10"},
            "pokeblue.gb",
        ),
        goal="Deliver Oak's Parcel",
    )
    assert set(payload) == set(DURABLE_KEYS)
    assert "history" not in payload
    assert "api_key" not in payload
    dumped = json.dumps(payload)
    assert "secret-looking" not in dumped
    assert "MISTRAL" not in dumped


def test_memory_round_trips_across_simulated_restart(monkeypatch, tmp_path: Path) -> None:
    path = tmp_path / "pokeblue.sav.memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(path))
    first = make_agent()
    first._notes = "Viridian Mart is the blue roof east of the center."
    first._walls = {41: {"4,5,UP"}}
    first._world = {
        1: {"name": "Viridian City", "first_turn": 4, "visits": 6, "connections": {}},
        41: {"name": "Viridian Mart", "first_turn": 5, "visits": 9, "connections": {}},
    }
    first._meta.restore({"reached": ["get-starter", "viridian-city"], "turns": 12})
    state = _ingame_state()
    first._durable_memory_applied = True
    with patch.object(first, "state", return_value=state):
        first._commit_durable_memory(state["status"])

    saved = load_memory_file(path)
    assert saved is not None
    assert saved["notes"].startswith("Viridian Mart")
    assert "history" not in saved
    assert saved["player_name"] == "BLUE"
    assert saved["player_id"] == 42

    restarted = make_agent()
    assert restarted._notes == ""
    restarted._prepare_durable_memory()
    with patch.object(restarted, "state", return_value=state), patch.object(
        restarted, "emit"
    ), patch.object(restarted, "save_state", return_value={}):
        restarted._maybe_restore_durable_memory(state)

    assert restarted._notes == first._notes
    assert restarted._walls == first._walls
    assert restarted._world[41]["name"] == "Viridian Mart"
    assert restarted._meta.state.reached == ["get-starter", "viridian-city"]
    text = None
    with patch.object(restarted, "state", return_value=state):
        text = restarted._observation_text(state["status"])
    assert "NOTES:" in text
    assert "Viridian Mart" in text
    assert "VISITED MAPS: 2 maps; nearby: Viridian City" in text
    assert "Viridian Mart" in text


def test_mismatch_ignores_memory_from_a_different_or_later_save(
    monkeypatch, tmp_path: Path
) -> None:
    path = tmp_path / "agent-memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(path))
    stale = durable_payload(
        {
            "notes": "already delivered the parcel and reached Pewter",
            "walls": {"2": ["1,1,UP"]},
            "world": {"2": {"name": "Pewter City"}},
            "meta": {"reached": ["pewter-city"]},
        },
        identity={
            "player_name": "BLUE",
            "player_id": 42,
            "play_time": "8:00",
            "play_minutes": 480,
            "rom": "pokeblue",
        },
        goal="Reach Pewter City",
    )
    atomic_write_json(path, stale)

    restarted = make_agent()
    restarted._prepare_durable_memory()
    older_save = _ingame_state(play_time="2:00")
    with patch.object(restarted, "state", return_value=older_save), patch.object(
        restarted, "emit"
    ):
        restarted._maybe_restore_durable_memory(older_save)

    assert restarted._notes == ""
    assert restarted._walls == {}
    assert restarted._world == {}
    assert restarted._meta.state.reached == []

    other_trainer = make_agent()
    other_trainer._prepare_durable_memory()
    other = _ingame_state(name="RED", player_id=99, play_time="8:30")
    with patch.object(other_trainer, "state", return_value=other), patch.object(
        other_trainer, "emit"
    ):
        other_trainer._maybe_restore_durable_memory(other)
    assert other_trainer._notes == ""


def test_mismatch_reason_detects_name_id_and_play_time() -> None:
    stored = {
        "player_name": "BLUE",
        "player_id": 42,
        "play_time": "8:00",
        "play_minutes": 480,
        "rom": "pokeblue",
    }
    assert memory_mismatch_reason(stored, {**stored, "play_minutes": 500, "play_time": "8:20"}) is None
    assert "ahead" in (memory_mismatch_reason(stored, {**stored, "play_minutes": 120, "play_time": "2:00"}) or "")
    assert "player_id" in (memory_mismatch_reason(stored, {**stored, "player_id": 7}) or "")
    assert "player_name" in (memory_mismatch_reason(stored, {**stored, "player_name": "RED"}) or "")
    assert "rom" in (memory_mismatch_reason(stored, {**stored, "rom": "pokered"}) or "")


def test_geography_mismatch_ignores_play_time_ahead_of_save() -> None:
    stored = {
        "player_name": "BLUE",
        "player_id": 42,
        "play_time": "8:00",
        "play_minutes": 480,
        "rom": "pokeblue",
    }
    current = {**stored, "play_minutes": 120, "play_time": "2:00"}
    assert "ahead" in (memory_mismatch_reason(stored, current) or "")
    assert geography_mismatch_reason(stored, current) is None
    assert "player_id" in (geography_mismatch_reason(stored, {**current, "player_id": 7}) or "")


def test_merge_learned_warps_adds_live_only_keys() -> None:
    committed = {"3,9,9": {"map_id": 230, "x": 2, "y": 0, "name": "Badge House"}}
    live = {
        **committed,
        "230,2,0": {"map_id": 3, "x": 9, "y": 9, "name": "Cerulean City"},
    }
    merged, added = merge_learned_warps(committed, live)
    assert added == 1
    assert set(merged) == {"3,9,9", "230,2,0"}


def test_unsaved_play_time_does_not_erase_save_aligned_memory(
    monkeypatch, tmp_path: Path
) -> None:
    path = tmp_path / "pokeblue.sav.memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(path))
    first = make_agent()
    first._notes = "notes from the 2:10 cartridge save"
    first._durable_memory_applied = True
    saved_state = _ingame_state(play_time="2:10")
    with patch.object(first, "state", return_value=saved_state):
        first._commit_durable_memory(saved_state["status"])

    first._notes = "walked Route 1 after the save"
    live_state = _ingame_state(play_time="2:11")
    with patch.object(first, "state", return_value=live_state):
        first._persist_durable_memory(force=True)

    committed = load_memory_file(path)
    assert committed is not None
    assert committed["play_time"] == "2:10"
    assert committed["notes"] == "notes from the 2:10 cartridge save"
    live = load_memory_file(live_memory_path(path))
    assert live is not None
    assert live["play_time"] == "2:11"
    assert live["notes"] == "walked Route 1 after the save"

    restarted = make_agent()
    restarted._prepare_durable_memory()
    with patch.object(restarted, "state", return_value=saved_state), patch.object(
        restarted, "emit"
    ), patch.object(restarted, "save_state", return_value={}):
        restarted._maybe_restore_durable_memory(saved_state)
    assert restarted._notes == "notes from the 2:10 cartridge save"


def test_checkpoint_sidecar_is_not_overwritten_by_disk_memory(
    monkeypatch, tmp_path: Path
) -> None:
    path = tmp_path / "agent-memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(path))
    later = durable_payload(
        {
            "notes": "disk snapshot from 2:20",
            "walls": {},
            "world": {},
            "meta": {"reached": ["pewter-city"]},
        },
        identity={
            "player_name": "BLUE",
            "player_id": 42,
            "play_time": "2:20",
            "play_minutes": 140,
            "rom": "pokeblue",
        },
        goal="Reach Pewter City",
    )
    atomic_write_json(path, later)

    resumed = make_agent()
    resumed.restore_history(
        {
            "history": [{"role": "user", "content": "checkpoint turn"}],
            "notes": "checkpoint note about the next route",
            "walls": {"1": ["4,5,UP"]},
            "world": {"1": {"name": "Viridian City"}},
            "meta": {"reached": ["viridian-city"]},
        }
    )
    resumed._prepare_durable_memory()
    older = _ingame_state(play_time="2:10")
    with patch.object(resumed, "state", return_value=older), patch.object(resumed, "emit"):
        resumed._maybe_restore_durable_memory(older)

    assert resumed._checkpoint_sidecar_applied is True
    assert resumed._notes == "checkpoint note about the next route"
    assert resumed._walls == {1: {"4,5,UP"}}
    assert resumed._meta.state.reached == ["viridian-city"]


def test_mismatched_rom_does_not_overwrite_battery_save_memory(
    monkeypatch, tmp_path: Path
) -> None:
    sav = tmp_path / "pokeblue.sav"
    blue_path = Path(str(sav) + ".memory.json")
    monkeypatch.setenv("POKEMON_SAV_PATH", str(sav))
    monkeypatch.delenv("POKEMON_AGENT_MEMORY_PATH", raising=False)
    monkeypatch.setattr("harness.durable_memory.STATES_DIR", tmp_path / "states")
    atomic_write_json(
        blue_path,
        durable_payload(
            {"notes": "Blue Viridian notes", "walls": {}, "world": {}, "meta": {}},
            identity={
                "player_name": "BLUE",
                "player_id": 42,
                "play_time": "3:10",
                "play_minutes": 190,
                "rom": "pokeblue",
            },
            goal="Deliver Oak's Parcel",
        ),
    )

    fire = make_agent()
    fire._notes = "Fire Red bedroom notes"
    fire._durable_memory_applied = True
    fire_state = _ingame_state(name="RED", player_id=7, rom="pokefirered.gba")
    with patch.object(fire, "state", return_value=fire_state):
        fire._commit_durable_memory(fire_state["status"])

    blue = load_memory_file(blue_path)
    assert blue is not None
    assert blue["notes"] == "Blue Viridian notes"
    fire_path = memory_path_from_env("pokefirered.gba")
    assert fire_path != blue_path
    written = load_memory_file(fire_path)
    assert written is not None
    assert written["notes"] == "Fire Red bedroom notes"


def test_durable_restore_creates_run_local_rollback_checkpoint(
    monkeypatch, tmp_path: Path
) -> None:
    path = tmp_path / "pokeblue.sav.memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(path))
    first = make_agent()
    first._notes = "Viridian Center is the rollback point"
    first._meta.restore({"reached": ["get-starter", "viridian-city"], "turns": 12})
    state = _ingame_state()
    first._durable_memory_applied = True
    with patch.object(first, "state", return_value=state):
        first._commit_durable_memory(state["status"])

    restarted = make_agent()
    restarted._prepare_durable_memory()
    with patch.object(restarted, "state", return_value=state), patch.object(
        restarted, "emit"
    ), patch.object(restarted, "save_state", return_value={}) as save_state:
        restarted._maybe_restore_durable_memory(state)

    save_state.assert_called_once_with("resume-durable-memory")
    assert restarted._meta.state.last_checkpoint == "resume-durable-memory"
    assert restarted._notes == "Viridian Center is the rollback point"


def test_play_rejoin_keeps_live_notes_ahead_of_cartridge_save(
    monkeypatch, tmp_path: Path
) -> None:
    path = tmp_path / "pokeblue.sav.memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(path))
    agent = make_agent()
    agent._notes = "notes from the 2:10 cartridge save"
    agent._durable_memory_applied = True
    saved_state = _ingame_state(play_time="2:10")
    with patch.object(agent, "state", return_value=saved_state):
        agent._commit_durable_memory(saved_state["status"])

    agent._notes = "route note recorded after the save"
    live_state = _ingame_state(play_time="2:11")
    with patch.object(agent, "state", return_value=live_state):
        agent._persist_durable_memory(force=True)
        agent._prepare_durable_memory()

    assert agent._durable_memory_applied is True
    assert agent._durable_memory_pending is None
    assert agent._notes == "route note recorded after the save"
    committed = load_memory_file(path)
    assert committed is not None
    assert committed["notes"] == "notes from the 2:10 cartridge save"


def test_rom_switch_clears_previous_game_notes_when_new_file_is_missing(
    monkeypatch, tmp_path: Path
) -> None:
    sav = tmp_path / "pokeblue.sav"
    monkeypatch.setenv("POKEMON_SAV_PATH", str(sav))
    monkeypatch.delenv("POKEMON_AGENT_MEMORY_PATH", raising=False)
    monkeypatch.setattr("harness.durable_memory.STATES_DIR", tmp_path / "states")
    agent = make_agent()
    agent._notes = "Blue Viridian notes"
    agent._walls = {1: {"4,5,UP"}}
    agent._world = {1: {"name": "Viridian City"}}
    agent._meta.restore({"reached": ["viridian-city"]})
    agent._durable_owner_rom = "pokeblue"
    agent._durable_owner_name = "BLUE"
    agent._durable_owner_id = 42
    agent._durable_live_play_minutes = 190
    agent._history = [{"role": "user", "content": "Blue turn"}]
    red_title = {
        "rom": {"filename": "pokered.gb"},
        "status": {"game_started": False, "player_name": "NINTEN"},
    }
    with patch.object(agent, "state", return_value=red_title):
        agent._prepare_durable_memory()

    assert agent._notes == ""
    assert agent._walls == {}
    assert agent._world == {}
    assert agent._meta.state.reached == []
    assert agent._history == []
    assert agent._durable_memory_pending is None


def test_history_from_payload_does_not_restore_conversation() -> None:
    restored = history_from_payload(
        {"notes": "n", "walls": {}, "world": {}, "meta": {}, "history": [{"role": "user"}]}
    )
    assert "history" not in restored
    assert restored["notes"] == "n"
