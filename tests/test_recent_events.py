"""Recent RAM events and battle-end outcomes for the Gym Agent."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

from harness.durable_memory import atomic_write_json, load_memory_file
from harness.examples.gym_agent import MAX_RECENT_EVENTS, GymAgent
from tests.test_gym_agent import make_agent


def _mon(
    *,
    nickname: str = "BLASTOISE",
    species: str = "Blastoise",
    level: int = 36,
    hp: int = 120,
    max_hp: int = 120,
    bubble_pp: int = 30,
) -> dict[str, Any]:
    return {
        "slot": 1,
        "species": species,
        "nickname": nickname,
        "level": level,
        "hp": hp,
        "max_hp": max_hp,
        "moves": [
            {"slot": 1, "name": "Bubble", "pp": bubble_pp},
            {"slot": 2, "name": "Tackle", "pp": 35},
        ],
    }


def _status(
    *,
    map_id: int = 61,
    map_name: str = "Mt Moon B1F",
    money: int = 139,
    hp: int = 120,
    bubble_pp: int = 30,
    badges: list[str] | None = None,
    battle: dict[str, Any] | None = None,
    species: str = "Blastoise",
    nickname: str = "BLASTOISE",
    level: int = 36,
    max_hp: int = 120,
) -> dict[str, Any]:
    return {
        "game_started": True,
        "player_name": "BLUE",
        "player_id": 42,
        "play_time": "3:10",
        "map_id": map_id,
        "map_name": map_name,
        "party": [
            _mon(
                nickname=nickname,
                species=species,
                level=level,
                hp=hp,
                max_hp=max_hp,
                bubble_pp=bubble_pp,
            )
        ],
        "badges": list(badges or []),
        "money": money,
        "battle": battle,
    }


def _state(status: dict[str, Any], *, x: int = 11, y: int = 19) -> dict[str, Any]:
    return {
        "rom": {"filename": "pokeblue.gb"},
        "pokemon": {"x": x, "y": y},
        "status": status,
    }


def _observe(agent: GymAgent, status: dict[str, Any], *, x: int = 11, y: int = 19) -> str:
    with patch.object(agent, "state", return_value=_state(status, x=x, y=y)), patch(
        "harness.examples.gym_agent.time.strftime", return_value="21:21"
    ):
        return agent._observation_text(status)


def test_first_observation_seeds_without_inventing_events() -> None:
    agent = make_agent()
    text = _observe(agent, _status(badges=["Boulder"]))
    assert "RECENT EVENTS:" not in text
    assert agent._recent_events == []


def test_pokecenter_heal_level_evolution_pp_and_badge_events() -> None:
    agent = make_agent()
    _observe(
        agent,
        _status(map_id=61, hp=40, bubble_pp=4, species="Wartortle", nickname="WARTORTLE", level=35),
    )
    text = _observe(
        agent,
        _status(
            map_id=68,
            map_name="Mt Moon Pokecenter",
            hp=120,
            bubble_pp=30,
            species="Blastoise",
            nickname="WARTORTLE",
            level=36,
            badges=["Boulder"],
        ),
        x=3,
        y=6,
    )
    assert "RECENT EVENTS:" in text
    assert "Party HP and PP fully restored at Mt Moon Pokecenter (map 68)." in text
    assert "Wartortle evolved into Blastoise." in text
    assert "WARTORTLE grew to Lv36." in text
    assert "Obtained Boulder badge." in text
    assert "you should" not in text.lower()


def test_pp_reaching_zero_and_faint_are_recorded() -> None:
    agent = make_agent()
    _observe(agent, _status(hp=12, bubble_pp=1))
    text = _observe(agent, _status(hp=0, bubble_pp=0))
    assert "BLASTOISE fainted at map 61 (11,19)." in text
    assert "BLASTOISE's Bubble PP reached 0." in text


def test_trainer_blackout_is_one_factual_event() -> None:
    agent = make_agent()
    _observe(
        agent,
        _status(
            hp=0,
            battle={
                "kind": "trainer",
                "enemy_species": "JrF",
                "enemy_level": 20,
                "enemy_hp": 18,
            },
        ),
    )
    text = _observe(
        agent,
        _status(map_id=15, map_name="Route 4", money=69, hp=120),
        x=11,
        y=6,
    )
    assert "RECENT EVENTS:" in text
    assert (
        "Lost trainer battle at map 61 (11,19); BLASTOISE fainted; "
        "blacked out, returned to Route 4; money 139->69."
    ) in text
    assert "escaped" not in text.lower()
    assert "Party HP and PP fully restored" not in text


def test_trainer_start_and_win_are_recorded() -> None:
    agent = make_agent()
    _observe(agent, _status(battle=None))
    started = _observe(
        agent,
        _status(
            battle={
                "kind": "trainer",
                "enemy_species": "Bug Catcher",
                "enemy_hp": 20,
            }
        ),
    )
    assert "Trainer battle started at map 61 (11,19) vs Bug Catcher." in started
    won = _observe(agent, _status(money=180, hp=90))
    assert "Won trainer battle at map 61 (11,19)." in won


def test_wild_battles_are_counted_not_listed() -> None:
    agent = make_agent()
    _observe(agent, _status())
    _observe(
        agent,
        _status(battle={"kind": "wild", "enemy_species": "Zubat", "enemy_hp": 14}),
    )
    agent._run_confirmed = True
    fled_status = _status(hp=100)
    fled_status["battle_result"] = 2
    fled = _observe(agent, fled_status)
    assert agent._wild_battles == {"won": 0, "fled": 1}
    assert "Wild battles:" not in fled
    assert "Won wild" not in fled
    _observe(
        agent,
        _status(battle={"kind": "wild", "enemy_species": "Zubat", "enemy_hp": 0}),
    )
    won = _observe(agent, _status(hp=90))
    assert agent._wild_battles == {"won": 1, "fled": 1}
    assert "Wild battles:" not in won
    assert "Won wild" not in won


def test_recent_events_are_capped() -> None:
    agent = make_agent()
    agent._recent_events = [f"12:0{i} filler {i}." for i in range(MAX_RECENT_EVENTS + 3)]
    text = _observe(agent, _status())
    event_lines = [
        line for line in text.splitlines() if line[:2].isdigit() and "filler" in line
    ]
    # The prompt keeps the last few turns; storage still holds the older fillers.
    assert len(event_lines) == 3
    assert "filler 0." not in text
    assert f"filler {MAX_RECENT_EVENTS + 2}." in text


def test_recent_events_keep_this_map_and_drop_old_other_maps() -> None:
    agent = make_agent()
    agent._recent_events = [
        "10:00 BLASTOISE fainted at map 61 (11,19).",
        "10:01 Trainer battle started at map 12 (4,5) vs Bug Catcher.",
        "10:02 Won trainer battle at map 12 (4,5).",
        "10:03 Party HP and PP fully restored at Mt Moon Pokecenter (map 68).",
        "10:04 WARTORTLE grew to Lv36.",
        "10:05 Obtained Boulder badge.",
        "10:06 BLASTOISE's Bubble PP reached 0.",
    ]
    text = _observe(agent, _status())
    assert "BLASTOISE fainted at map 61 (11,19)." in text
    assert "WARTORTLE grew to Lv36." in text
    assert "Obtained Boulder badge." in text
    assert "BLASTOISE's Bubble PP reached 0." in text
    assert "map 12" not in text
    assert "Mt Moon Pokecenter" not in text


def test_recent_events_round_trip_and_old_file_loads(monkeypatch, tmp_path: Path) -> None:
    path = tmp_path / "pokeblue.sav.memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(path))
    first = make_agent()
    first._recent_events = [
        "19:29 Party HP and PP fully restored at Mt Moon Pokecenter (map 68)."
    ]
    first._wild_battles = {"won": 2, "fled": 1}
    snapshot = first.serialize_history()
    restored = make_agent()
    restored.restore_history(snapshot)
    assert restored._recent_events == first._recent_events
    assert restored._wild_battles == first._wild_battles
    assert restored._event_prev is None

    first._durable_memory_applied = True
    state = _state(_status())
    with patch.object(first, "state", return_value=state):
        first._commit_durable_memory(state["status"])
    saved = load_memory_file(path)
    assert saved is not None
    assert saved["recent_events"] == first._recent_events
    assert saved["wild_battles"] == {"won": 2, "fled": 1}

    restarted = make_agent()
    restarted._prepare_durable_memory()
    with patch.object(restarted, "state", return_value=state), patch.object(
        restarted, "emit"
    ), patch.object(restarted, "save_state", return_value={}):
        restarted._maybe_restore_durable_memory(state)
    assert restarted._recent_events == first._recent_events
    text = _observe(restarted, _status())
    assert "19:29 Party HP and PP fully restored at Mt Moon Pokecenter (map 68)." in text

    old_path = tmp_path / "old.memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(old_path))
    atomic_write_json(
        old_path,
        {
            "version": 1,
            "player_name": "BLUE",
            "player_id": 42,
            "play_time": "3:10",
            "play_minutes": 190,
            "rom": "pokeblue",
            "notes": "ladders in Mt Moon",
            "walls": {},
            "world": {},
            "warps": {},
            "tiles": {},
            "failed_gotos": [],
            "meta": {},
            "goal": "Reach Pewter City",
        },
    )
    loaded = load_memory_file(old_path)
    assert loaded is not None
    assert "recent_events" not in loaded
    old = make_agent()
    old._prepare_durable_memory()
    with patch.object(old, "state", return_value=state), patch.object(
        old, "emit"
    ), patch.object(old, "save_state", return_value={}):
        old._maybe_restore_durable_memory(state)
    assert old._notes == "ladders in Mt Moon"
    assert old._recent_events == []
    assert old._wild_battles == {"won": 0, "fled": 0}


def test_clear_durable_fields_drops_recent_events() -> None:
    agent = make_agent()
    agent._recent_events = ["21:21 Lost trainer battle at map 61 (11,19)."]
    agent._wild_battles = {"won": 4, "fled": 2}
    agent._event_prev = {"map_id": 61}
    agent._clear_durable_fields()
    assert agent._recent_events == []
    assert agent._wild_battles == {"won": 0, "fled": 0}
    assert agent._event_prev is None


class _RunAwayGame:
    """Wild battle that ends on the first RUN confirm."""

    def __init__(self, *, blackout: bool = False, heal_after_flush: bool = False) -> None:
        self.blackout = blackout
        self.heal_after_flush = heal_after_flush
        self.in_battle = True
        self.hp = 8
        self.money = 139
        self.map_id = 61
        self.map_name = "Mt Moon B1F"
        self.x = 11
        self.y = 19
        self.flush_a = 0

    def state(self) -> dict[str, Any]:
        hp = self.hp
        money = self.money
        map_id = self.map_id
        map_name = self.map_name
        if self.heal_after_flush and not self.in_battle and self.flush_a >= 2:
            hp = 120
            money = 69
            map_id = 15
            map_name = "Route 4"
        battle = None
        if self.in_battle:
            battle = {
                "kind": "wild",
                "enemy_species": "Zubat",
                "enemy_level": 8,
                "enemy_hp": 14,
                "enemy_max_hp": 14,
                "my": {"species": "Blastoise", "hp": hp, "max_hp": 120, "moves": []},
            }
        return {
            "rom": {"filename": "pokeblue.gb"},
            "pokemon": {"x": self.x, "y": self.y},
            "status": {
                "map_id": map_id,
                "map_name": map_name,
                "money": money,
                "party": [_mon(hp=hp)],
                "battle": battle,
                "badges": [],
            },
        }

    def press(self, button: str) -> None:
        if button == "A" and self.in_battle:
            self.in_battle = False
            if self.blackout:
                self.hp = 0
            return
        if button == "A" and not self.in_battle:
            self.flush_a += 1

    def sequence(self, _steps: list) -> None:
        return None


def _run_away(game: _RunAwayGame) -> dict[str, Any]:
    agent = make_agent()
    with patch.object(agent, "state", side_effect=game.state), patch.object(
        agent, "press", side_effect=game.press
    ), patch.object(agent, "sequence", side_effect=game.sequence):
        return agent._tool_run_away()


def test_run_away_reports_escaped_only_when_party_alive() -> None:
    result = _run_away(_RunAwayGame())
    assert result["escaped"] is True
    assert result["outcome"] == "escaped"


def test_run_away_blackout_is_not_escaped() -> None:
    result = _run_away(_RunAwayGame(blackout=True))
    assert result["escaped"] is False
    assert result["outcome"] == "blackout"


def test_run_away_blackout_after_respawn_heal_is_not_escaped() -> None:
    result = _run_away(_RunAwayGame(blackout=True, heal_after_flush=True))
    assert result["escaped"] is False
    assert result["outcome"] == "blackout"


def test_run_away_still_in_battle_is_not_escaped() -> None:
    game = _RunAwayGame()

    def never_end(button: str) -> None:
        return None

    game.press = never_end  # type: ignore[method-assign]
    result = _run_away(game)
    assert result["escaped"] is False
    assert "outcome" not in result


class _BattleEndGame:
    def __init__(self, *, hp_after: int, money_after: int = 139, map_after: int = 61) -> None:
        self.hp = 20
        self.money = 139
        self.map_id = 61
        self.map_name = "Mt Moon B1F"
        self.in_battle = True
        self.hp_after = hp_after
        self.money_after = money_after
        self.map_after = map_after

    def state(self) -> dict[str, Any]:
        hp = self.hp if self.in_battle else self.hp_after
        money = self.money if self.in_battle else self.money_after
        map_id = self.map_id if self.in_battle else self.map_after
        map_name = self.map_name if self.in_battle else (
            "Route 4" if map_id == 15 else self.map_name
        )
        battle = None
        battle_result = None
        if self.in_battle:
            battle = {
                "kind": "trainer",
                "enemy_species": "JrF",
                "enemy_hp": 0 if self.hp_after == 12 else 18,
                "my": {"species": "Blastoise", "hp": self.hp, "max_hp": 120, "moves": []},
            }
        elif self.hp_after == 20 and self.money_after == self.money and self.map_after == self.map_id:
            battle_result = 1
        return {
            "rom": {"filename": "firered.gba"},
            "pokemon": {"x": 11, "y": 19, "party_count": 1},
            "status": {
                "map_id": map_id,
                "map_name": map_name,
                "money": money,
                "party": [_mon(hp=hp, max_hp=120)],
                "battle": battle,
                "battle_result": battle_result,
                "badges": [],
            },
        }

    def press(self, _button: str) -> None:
        self.in_battle = False
        if self.hp_after == 120 and self.money_after == 69:
            self.hp_after = 120

    def sequence(self, _steps: list) -> None:
        return None


def test_legacy_battle_move_reports_win_or_blackout() -> None:
    win_game = _BattleEndGame(hp_after=12)
    agent = make_agent()
    with patch.object(agent, "state", side_effect=win_game.state), patch.object(
        agent, "press", side_effect=win_game.press
    ), patch.object(agent, "sequence", side_effect=win_game.sequence):
        won = agent._tool_battle_move(1)
    assert won["battle_over"] is True
    assert won["outcome"] == "won"

    lose_game = _BattleEndGame(hp_after=20)
    agent = make_agent()
    with patch.object(agent, "state", side_effect=lose_game.state), patch.object(
        agent, "press", side_effect=lose_game.press
    ), patch.object(agent, "sequence", side_effect=lose_game.sequence):
        lost = agent._tool_battle_move(1)
    assert lost["battle_over"] is True
    assert lost["outcome"] == "ended"

    wiped = _BattleEndGame(hp_after=120, money_after=69, map_after=15)
    agent = make_agent()
    with patch.object(agent, "state", side_effect=wiped.state), patch.object(
        agent, "press", side_effect=wiped.press
    ), patch.object(agent, "sequence", side_effect=wiped.sequence):
        blackout = agent._tool_battle_move(1)
    assert blackout["outcome"] == "blackout"


def test_history_summary_shows_battle_outcome() -> None:
    agent = make_agent()
    blackout = agent._history_action_summary(
        [
            {
                "tool": "run_away",
                "args": {},
                "result": {"attempts": 1, "escaped": False, "outcome": "blackout"},
            }
        ]
    )
    won = agent._history_action_summary(
        [
            {
                "tool": "battle_move",
                "args": {"slot": 1},
                "result": {"battle_over": True, "outcome": "won"},
            }
        ]
    )
    escaped = agent._history_action_summary(
        [
            {
                "tool": "run_away",
                "args": {},
                "result": {"attempts": 1, "escaped": True, "outcome": "escaped"},
            }
        ]
    )
    assert blackout == "run_away() -> blackout"
    assert won == 'battle_move("slot":1) -> won'
    assert escaped == "run_away() -> escaped"


def test_oaks_lab_rival_loss_is_not_a_blackout_or_win() -> None:
    agent = make_agent()
    _observe(
        agent,
        _status(
            map_id=40,
            map_name="Oak's Lab",
            money=0,
            hp=5,
            battle={"kind": "trainer", "enemy_species": "Charmander", "enemy_hp": 18},
        ),
    )
    sampled = _observe(
        agent,
        _status(
            map_id=40,
            map_name="Oak's Lab",
            money=0,
            hp=0,
            battle={"kind": "trainer", "enemy_species": "Charmander", "enemy_hp": 18},
        ),
    )
    assert "fainted" in sampled
    healed = _observe(
        agent,
        _status(map_id=40, map_name="Oak's Lab", money=0, hp=20, max_hp=20),
    )
    assert "Lost trainer battle at map 40 (11,19)." in healed
    assert "blacked out" not in healed
    assert "Won trainer battle" not in healed

    missed = make_agent()
    _observe(
        missed,
        _status(
            map_id=40,
            map_name="Oak's Lab",
            money=0,
            hp=5,
            battle={"kind": "trainer", "enemy_species": "Charmander", "enemy_hp": 18},
        ),
    )
    skipped = _observe(
        missed,
        _status(map_id=40, map_name="Oak's Lab", money=0, hp=20, max_hp=20),
    )
    assert "Lost trainer battle at map 40 (11,19)." in skipped
    assert "Won trainer battle" not in skipped
    assert "blacked out" not in skipped


def test_catch_does_not_count_as_a_flee() -> None:
    agent = make_agent()
    _observe(agent, _status())
    _observe(
        agent,
        _status(battle={"kind": "wild", "enemy_species": "Pidgey", "enemy_hp": 3}),
    )
    caught = _status(hp=100)
    caught["battle_result"] = 2
    text = _observe(agent, caught)
    assert "Wild battles:" not in text
    assert agent._wild_battles == {"won": 0, "fled": 0}


def test_badge_event_is_recorded_before_checkpoint_serialize() -> None:
    agent = make_agent()
    _observe(agent, _status(badges=[]))
    awarded = _status(badges=["Boulder"])
    with patch.object(agent, "state", return_value=_state(awarded)), patch(
        "harness.examples.gym_agent.time.strftime", return_value="21:21"
    ):
        agent._record_recent_events(awarded, 11, 19)
    snapshot = agent.serialize_history()
    restored = make_agent()
    restored.restore_history(snapshot)
    text = _observe(restored, awarded)
    assert "Obtained Boulder badge." in text


class _TeleportAfterFailedRun(_RunAwayGame):
    def press(self, button: str) -> None:
        return None

    def sequence(self, steps: list) -> None:
        frames = 0
        if steps and isinstance(steps[0], dict):
            frames = int(steps[0].get("frames") or 0)
        if frames >= 180:
            self.in_battle = False


def test_failed_run_then_enemy_teleport_is_not_escaped() -> None:
    result = _run_away(_TeleportAfterFailedRun())
    assert result["escaped"] is False
    assert result["outcome"] == "ended"


class _TeleportWithStaleRunResult(_TeleportAfterFailedRun):
    def state(self) -> dict[str, Any]:
        data = super().state()
        data["status"]["battle_result"] = 2
        return data


def test_stale_battle_result_does_not_turn_teleport_into_escape() -> None:
    result = _run_away(_TeleportWithStaleRunResult())
    assert result["escaped"] is False
    assert result["outcome"] == "ended"


def test_run_confirmed_does_not_count_a_later_catch_as_fled() -> None:
    agent = make_agent()
    _observe(agent, _status())
    _observe(
        agent,
        _status(battle={"kind": "wild", "enemy_species": "Zubat", "enemy_hp": 14}),
    )
    agent._run_confirmed = True
    fled_status = _status(hp=100)
    fled_status["battle_result"] = 2
    _observe(agent, fled_status)
    assert agent._wild_battles == {"won": 0, "fled": 1}
    assert agent._run_confirmed is False
    _observe(
        agent,
        _status(battle={"kind": "wild", "enemy_species": "Pidgey", "enemy_hp": 3}),
    )
    caught = _status(hp=100)
    caught["battle_result"] = 2
    text = _observe(agent, caught)
    assert "Wild battles:" not in text
    assert agent._wild_battles == {"won": 0, "fled": 1}
