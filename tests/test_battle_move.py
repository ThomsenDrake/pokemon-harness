from __future__ import annotations

from unittest.mock import patch

from harness.examples.gym_agent import GymAgent
from tests.test_gym_agent import make_agent

# pokeblue.sym / pret pokered WRAM. The FIGHT move list is 1-based:
# MoveSelectionMenu stores wPlayerMoveListIndex+1 in wCurrentMenuItem.
W_TOP_MENU_ITEM_Y = 0xCC24
W_TOP_MENU_ITEM_X = 0xCC25
W_CURRENT_MENU_ITEM = 0xCC26
W_MAX_MENU_ITEM = 0xCC28
W_PLAYER_MOVE_LIST_INDEX = 0xCC2E
W_MOVE_MENU_TYPE = 0xCCDB
W_PLAYER_SELECTED_MOVE = 0xCCDC
W_NUM_MOVES_MINUS_ONE = 0xCD6C
W_PLAYER_MOVE_NUM = 0xCFD2
W_IS_IN_BATTLE = 0xD057
W_BATTLE_MON_MOVES = 0xD01C
W_BATTLE_MON_PP = 0xD02D

TACKLE = 33
TAIL_WHIP = 39
STRUGGLE = 165
MOVE_NAMES = {TACKLE: "Tackle", TAIL_WHIP: "Tail Whip", STRUGGLE: "Struggle"}

# pret DisplayBattleMenu / MoveSelectionMenu .regularmenu
ACTION_MENU_Y = 0x0E
ACTION_MENU_LEFT_X = 0x09
ACTION_MENU_RIGHT_X = 0x0F
MOVE_MENU_Y = 0x0C
MOVE_MENU_X = 0x05


class FakeGen1BattleMenu:
    """Gen 1 battle FIGHT/move menus driven by pret WRAM addresses.

    Recorded bytes match pokeblue.sym. Button handling follows DisplayBattleMenu,
    HandleMenuInput, MoveSelectionMenu, and SelectMenuItem — including the
    1-based move cursor and wrap from slot 1 UP onto the last move.
    """

    def __init__(
        self,
        *,
        remembered_index: int = 0,
        start: str = "action",
        open_delay_polls: int = 0,
        moves: tuple[int, int] = (TACKLE, TAIL_WHIP),
        pp: tuple[int, int] = (35, 30),
        struggle_menu_return_polls: int = 0,
    ) -> None:
        self.ram: dict[int, int] = {}
        self.moves = list(moves) + [0, 0]
        self.pp = list(pp) + [0, 0]
        self.enemy_hp = 12
        self.my_hp = 20
        self.phase = start
        self.open_delay_polls = open_delay_polls
        self._pending_open = 0
        self.presses: list[str] = []
        self.selected_move_id = 0
        self.fight_confirms = 0
        self.my_loaded = start != "intro"
        self.struggle_menu_return_polls = struggle_menu_return_polls
        self._struggle_return = 0
        self.ram[W_IS_IN_BATTLE] = 1
        self.ram[W_PLAYER_MOVE_LIST_INDEX] = remembered_index
        self.ram[W_MOVE_MENU_TYPE] = 0
        self.ram[W_NUM_MOVES_MINUS_ONE] = 1
        for offset, move_id in enumerate(self.moves):
            self.ram[W_BATTLE_MON_MOVES + offset] = move_id
            self.ram[W_BATTLE_MON_PP + offset] = self.pp[offset]
        if start == "moves":
            self._open_move_menu()
        elif start in {"text", "intro"}:
            self._show_text()
        else:
            self._open_action_menu(cursor=0, column="left")

    def _num_moves(self) -> int:
        return sum(1 for move_id in self.moves if move_id)

    def _all_pp_zero(self) -> bool:
        return all(self.pp[index] <= 0 for index, move_id in enumerate(self.moves) if move_id)

    def _write_moves(self) -> None:
        for offset, move_id in enumerate(self.moves):
            self.ram[W_BATTLE_MON_MOVES + offset] = move_id
            self.ram[W_BATTLE_MON_PP + offset] = self.pp[offset]

    def _show_text(self) -> None:
        self.phase = "text"
        self.ram[W_TOP_MENU_ITEM_Y] = 0
        self.ram[W_TOP_MENU_ITEM_X] = 0
        self.ram[W_CURRENT_MENU_ITEM] = 0
        self.ram[W_MAX_MENU_ITEM] = 0

    def _open_action_menu(self, *, cursor: int, column: str) -> None:
        self.phase = "action"
        self.ram[W_TOP_MENU_ITEM_Y] = ACTION_MENU_Y
        self.ram[W_TOP_MENU_ITEM_X] = ACTION_MENU_LEFT_X if column == "left" else ACTION_MENU_RIGHT_X
        self.ram[W_CURRENT_MENU_ITEM] = cursor
        self.ram[W_MAX_MENU_ITEM] = 1
        self._column = column

    def _open_move_menu(self) -> None:
        self.phase = "moves"
        remembered = self.ram[W_PLAYER_MOVE_LIST_INDEX]
        self.ram[W_TOP_MENU_ITEM_Y] = MOVE_MENU_Y
        self.ram[W_TOP_MENU_ITEM_X] = MOVE_MENU_X
        # pret: ld a, [wPlayerMoveListIndex] / inc a / ld [wCurrentMenuItem], a
        self.ram[W_CURRENT_MENU_ITEM] = remembered + 1
        # pret: wNumMovesMinusOne + 2
        self.ram[W_MAX_MENU_ITEM] = self._num_moves() + 1
        self.ram[W_NUM_MOVES_MINUS_ONE] = self._num_moves() - 1
        self._print_menu_item()

    def _print_menu_item(self) -> None:
        # pret PrintMenuItem: dec cursor, index wBattleMonMoves, inc cursor.
        cursor = self.ram[W_CURRENT_MENU_ITEM]
        index = cursor - 1
        if 0 <= index < self._num_moves():
            self.ram[W_PLAYER_SELECTED_MOVE] = self.moves[index]

    def _maybe_finish_open(self) -> None:
        if self._pending_open <= 0:
            return
        self._pending_open -= 1
        if self._pending_open == 0:
            self._open_move_menu()

    def _tick_open_delay(self) -> None:
        # Frames pass on wait/state reads, not on the button that started FIGHT.
        if self.phase == "opening":
            self._maybe_finish_open()
        elif self.phase == "struggle_anim" and self._struggle_return > 0:
            self._struggle_return -= 1
            if self._struggle_return == 0:
                # Opponent replied; the next action menu is ready.
                self._open_action_menu(cursor=0, column="left")

    def state(self) -> dict:
        self._tick_open_delay()
        pokemon = {
            "menu_state": self.ram.get(W_CURRENT_MENU_ITEM, 0),
            "max_menu_item": self.ram.get(W_MAX_MENU_ITEM, 0),
            "top_menu_x": self.ram.get(W_TOP_MENU_ITEM_X, 0),
            "top_menu_y": self.ram.get(W_TOP_MENU_ITEM_Y, 0),
            "player_move_list_index": self.ram.get(W_PLAYER_MOVE_LIST_INDEX, 0),
            "player_selected_move": self.ram.get(W_PLAYER_SELECTED_MOVE, 0),
            "player_move_num": self.ram.get(W_PLAYER_MOVE_NUM, 0),
            "move_menu_type": self.ram.get(W_MOVE_MENU_TYPE, 0),
            "num_moves_minus_one": self.ram.get(W_NUM_MOVES_MINUS_ONE, 0),
            "in_battle": self.ram.get(W_IS_IN_BATTLE, 0),
            "x": 4,
            "y": 5,
            "party_count": 1,
        }
        moves = [
            {"slot": index + 1, "name": MOVE_NAMES[move_id], "pp": self.pp[index]}
            for index, move_id in enumerate(self.moves)
            if move_id
        ]
        battle = None
        if self.ram[W_IS_IN_BATTLE]:
            battle = {
                "kind": "wild",
                "enemy_species": "Rattata",
                "enemy_level": 3,
                "enemy_hp": self.enemy_hp,
                "enemy_max_hp": 12,
            }
            # pret loads wBattleMon after wIsInBattle is already set.
            if self.my_loaded:
                battle["my"] = {
                    "species": "Squirtle",
                    "level": 5,
                    "hp": self.my_hp,
                    "max_hp": 20,
                    "moves": moves,
                }
        return {
            "rom": {"filename": "pokeblue.gb"},
            "pokemon": pokemon,
            "status": {
                "game_started": True,
                "battle": battle,
                "map_id": 12,
                "map_name": "Route 1",
                "party": [
                    {
                        "slot": 1,
                        "species": "Squirtle",
                        "nickname": "SQUIRTLE",
                        "level": 5,
                        "hp": self.my_hp,
                        "max_hp": 20,
                        "moves": moves,
                    }
                ],
                "badges": [],
            },
        }

    def press(self, button: str) -> None:
        self.presses.append(button)
        if self.phase == "opening":
            return
        if self.phase == "text":
            if button in {"A", "B"}:
                self.my_loaded = True
                self._open_action_menu(cursor=0, column="left")
            return
        if self.phase == "action":
            self._press_action(button)
            return
        if self.phase == "moves":
            self._press_moves(button)
            return
        if self.phase in {"anim", "struggle_anim"} and button == "A":
            self.phase = "done"
            self.ram[W_IS_IN_BATTLE] = 0

    def _press_action(self, button: str) -> None:
        cursor = self.ram[W_CURRENT_MENU_ITEM]
        if button == "UP" and cursor > 0:
            self.ram[W_CURRENT_MENU_ITEM] = cursor - 1
        elif button == "DOWN" and cursor < self.ram[W_MAX_MENU_ITEM]:
            self.ram[W_CURRENT_MENU_ITEM] = cursor + 1
        elif button == "LEFT" and self._column == "right":
            self._open_action_menu(cursor=self.ram[W_CURRENT_MENU_ITEM], column="left")
        elif button == "RIGHT" and self._column == "left":
            self._open_action_menu(cursor=self.ram[W_CURRENT_MENU_ITEM], column="right")
        elif button == "A":
            raw = self.ram[W_CURRENT_MENU_ITEM] + (2 if self._column == "right" else 0)
            # English menu swap: 1 <-> 2 so FIGHT=0, PKMN=1, ITEM=2, RUN=3.
            selected = raw
            if raw == 1:
                selected = 2
            elif raw == 2:
                selected = 1
            if selected == 0:
                self.fight_confirms += 1
                if self._all_pp_zero():
                    # pret AnyMoveToSelect: Struggle, MoveSelectionMenu returns.
                    self.ram[W_PLAYER_SELECTED_MOVE] = STRUGGLE
                    self.ram[W_PLAYER_MOVE_NUM] = STRUGGLE
                    self.selected_move_id = STRUGGLE
                    self.enemy_hp = max(0, self.enemy_hp - 2)
                    self.ram[W_TOP_MENU_ITEM_Y] = 0
                    self.ram[W_MAX_MENU_ITEM] = 0
                    if self.struggle_menu_return_polls:
                        self.phase = "struggle_anim"
                        self._struggle_return = self.struggle_menu_return_polls
                    else:
                        self.phase = "anim"
                elif self.open_delay_polls:
                    self._pending_open = self.open_delay_polls
                    self.phase = "opening"
                else:
                    self._open_move_menu()
            else:
                self.phase = "submenu"
        elif button == "B":
            return

    def _press_moves(self, button: str) -> None:
        cursor = self.ram[W_CURRENT_MENU_ITEM]
        max_item = self.ram[W_MAX_MENU_ITEM]
        last_move = self._num_moves()
        if button == "UP":
            # HandleMenuInput decrements; SelectMenuItem_CursorUp wraps 0 -> last.
            cursor = cursor - 1
            if cursor == 0:
                cursor = last_move
            self.ram[W_CURRENT_MENU_ITEM] = cursor
            self._print_menu_item()
        elif button == "DOWN":
            cursor = cursor + 1
            if cursor == max_item:
                cursor = 1
            self.ram[W_CURRENT_MENU_ITEM] = cursor
            self._print_menu_item()
        elif button == "B":
            # SelectMenuItem decrements to 0-based before saving the index.
            index = self.ram[W_CURRENT_MENU_ITEM] - 1
            self.ram[W_PLAYER_MOVE_LIST_INDEX] = index
            self.ram[W_CURRENT_MENU_ITEM] = index
            self._open_action_menu(cursor=0, column="left")
        elif button == "A":
            index = self.ram[W_CURRENT_MENU_ITEM] - 1
            self.ram[W_CURRENT_MENU_ITEM] = index
            self.ram[W_PLAYER_MOVE_LIST_INDEX] = index
            move_id = self.moves[index]
            self.ram[W_PLAYER_SELECTED_MOVE] = move_id
            self.ram[W_PLAYER_MOVE_NUM] = move_id
            self.selected_move_id = move_id
            if self.pp[index] <= 0:
                # pret SelectMenuItem .noPP: keep the highlighted id/slot and
                # reopen MoveSelectionMenu instead of committing the turn.
                self._open_move_menu()
                return
            self.pp[index] -= 1
            self._write_moves()
            if move_id == TACKLE:
                self.enemy_hp = max(0, self.enemy_hp - 4)
            self.phase = "anim"
            self.ram[W_TOP_MENU_ITEM_Y] = 0
            self.ram[W_MAX_MENU_ITEM] = 0

    def sequence(self, _steps: list) -> None:
        self._tick_open_delay()

    @property
    def selected_name(self) -> str | None:
        return MOVE_NAMES.get(self.selected_move_id)


def _run_battle_move(agent: GymAgent, game: FakeGen1BattleMenu, slot: int) -> dict:
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence", side_effect=game.sequence):
        return agent._tool_battle_move(slot)


def _legacy_zero_based_battle_move(game: FakeGen1BattleMenu, slot: int) -> None:
    """The pre-fix _tool_battle_move navigation, applied to the same RAM menu."""
    slot = max(1, min(4, int(slot)))
    for button in ("B", "UP", "LEFT"):
        game.press(button)
        game.sequence([{"type": "wait", "frames": 20}])
    game.press("A")
    game.sequence([{"type": "wait", "frames": 30}])
    cursor = game.state()["pokemon"]["menu_state"]
    target = slot - 1
    if isinstance(cursor, int) and 0 <= cursor <= 3:
        delta = target - cursor
        button = "DOWN" if delta > 0 else "UP"
        for _ in range(abs(delta)):
            game.press(button)
            game.sequence([{"type": "wait", "frames": 15}])
    game.press("A")


def test_legacy_slot_1_selects_tail_whip_when_cursor_remembers_slot_2() -> None:
    """Reproduce the live bug: remembered Tail Whip, request slot 1, get slot 2."""
    game = FakeGen1BattleMenu(remembered_index=1, start="action")
    _legacy_zero_based_battle_move(game, 1)
    assert game.ram[W_CURRENT_MENU_ITEM] in {1, 2} or game.selected_move_id == TAIL_WHIP
    assert game.selected_name == "Tail Whip"
    assert game.ram[W_PLAYER_MOVE_LIST_INDEX] == 1
    assert game.ram[W_PLAYER_SELECTED_MOVE] == TAIL_WHIP


def test_legacy_slot_1_wraps_from_tackle_onto_tail_whip() -> None:
    """Start of battle: cursor is on Tackle (1-based 1). Old target 0 presses UP and wraps."""
    game = FakeGen1BattleMenu(remembered_index=0, start="action")
    _legacy_zero_based_battle_move(game, 1)
    assert game.selected_name == "Tail Whip"


def test_move_menu_records_one_based_cursor_from_wram() -> None:
    game = FakeGen1BattleMenu(remembered_index=1, start="moves")
    pokemon = game.state()["pokemon"]
    assert pokemon["top_menu_y"] == MOVE_MENU_Y
    assert pokemon["top_menu_x"] == MOVE_MENU_X
    assert pokemon["menu_state"] == 2  # wCurrentMenuItem, 1-based slot 2
    assert pokemon["player_move_list_index"] == 1
    assert pokemon["max_menu_item"] == 3  # two moves: wNumMovesMinusOne+2
    assert pokemon["player_selected_move"] == TAIL_WHIP


def test_battle_move_slot_1_from_remembered_tail_whip_selects_tackle() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(remembered_index=1, start="action")
    result = _run_battle_move(agent, game, 1)
    assert game.selected_name == "Tackle"
    assert game.ram[W_PLAYER_SELECTED_MOVE] == TACKLE
    assert game.ram[W_PLAYER_MOVE_LIST_INDEX] == 0
    assert result.get("selected_move") == "Tackle"
    assert result.get("selected_slot") == 1
    assert result.get("used_slot") == 1
    assert "UP" in game.presses


def test_battle_move_slot_1_on_fresh_tackle_cursor_does_not_wrap() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(remembered_index=0, start="action")
    result = _run_battle_move(agent, game, 1)
    assert game.selected_name == "Tackle"
    assert result.get("selected_move") == "Tackle"
    # Already on slot 1: wrapping UP would land on Tail Whip.
    move_ups = 0
    seen_moves = False
    replay = FakeGen1BattleMenu(remembered_index=0, start="action")
    for button in game.presses:
        if replay.phase == "moves":
            seen_moves = True
            if button == "UP":
                move_ups += 1
        replay.press(button)
    assert seen_moves
    assert move_ups == 0


def test_battle_move_slot_2_selects_tail_whip() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(remembered_index=0, start="action")
    result = _run_battle_move(agent, game, 2)
    assert game.selected_name == "Tail Whip"
    assert result.get("selected_move") == "Tail Whip"
    assert result.get("selected_slot") == 2


def test_battle_move_waits_until_move_list_opens() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(remembered_index=1, start="action", open_delay_polls=3)
    result = _run_battle_move(agent, game, 1)
    assert game.selected_name == "Tackle"
    assert result.get("selected_move") == "Tackle"


def test_battle_move_advances_text_then_selects_tackle() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(remembered_index=1, start="text")
    result = _run_battle_move(agent, game, 1)
    assert game.selected_name == "Tackle"
    assert result.get("selected_move") == "Tackle"


def test_battle_move_reports_actual_move_from_wram() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(remembered_index=1, start="action")
    result = _run_battle_move(agent, game, 1)
    assert result["selected_move_id"] == TACKLE
    assert result["selected_move"] == "Tackle"
    assert result["selected_slot"] == 1


def test_battle_move_advances_intro_before_active_mon_loads() -> None:
    """wIsInBattle is set before wBattleMon; battle_move must still send input."""
    agent = make_agent()
    game = FakeGen1BattleMenu(remembered_index=0, start="intro")
    assert "my" not in (game.state()["status"]["battle"] or {})
    result = _run_battle_move(agent, game, 1)
    assert game.my_loaded
    assert game.selected_name == "Tackle"
    assert result.get("selected_move") == "Tackle"
    assert "error" not in result


def test_battle_move_zero_pp_is_not_reported_as_used() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(remembered_index=0, start="action", pp=(0, 30))
    result = _run_battle_move(agent, game, 1)
    assert result.get("error")
    assert "PP" in result["error"]
    assert game.fight_confirms == 1
    assert game.phase != "anim"
    assert game.pp[0] == 0
    assert game.enemy_hp == 12


def test_battle_move_reports_automatic_struggle() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(
        remembered_index=1,
        start="action",
        pp=(0, 0),
        struggle_menu_return_polls=4,
    )
    result = _run_battle_move(agent, game, 1)
    assert game.selected_move_id == STRUGGLE
    assert result.get("selected_move") == "Struggle"
    assert result.get("selected_move_id") == STRUGGLE
    assert result.get("selected_slot") is None
    assert result.get("struggle") is True
    assert "error" not in result
    # One FIGHT confirm: a timeout retry must not start a second Struggle turn.
    assert game.fight_confirms == 1
