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
# pret PrintText / DisplayBattleMenu. Live battles keep hWY=0 the whole fight.
TEXT_BOX_MESSAGE = 0x01
TEXT_BOX_BATTLE_MENU = 0x0B
TEXT_BOX_TWO_OPTION = 0x14
TEXT_BOX_SAFARI_BATTLE_MENU = 0x1B
WINDOW_BATTLE_Y = 0
SAFARI_MENU_LEFT_X = 0x01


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
        intro_stuck: bool = False,
        scramble_after_use: bool = False,
        linger_menu_after_use: int = 0,
        retain_menu_bytes: bool = False,
        stale_menu_polls: int = 0,
        text_during_stale: bool = False,
        enemy_hp: int = 12,
        wipe_on_use: bool = False,
        leftover_move_cursor: bool = False,
        next_prompt_after_use: str | None = None,
        anim_stuck: bool = False,
    ) -> None:
        self.ram: dict[int, int] = {}
        self.moves = list(moves) + [0, 0]
        self.pp = list(pp) + [0, 0]
        self.enemy_hp = enemy_hp
        self.enemy_max_hp = enemy_hp
        self.my_hp = 20
        self.phase = start
        self.open_delay_polls = open_delay_polls
        self._pending_open = 0
        self.presses: list[str] = []
        self.selected_move_id = 0
        self.fight_confirms = 0
        self.move_confirms = 0
        self.my_loaded = start not in {"intro", "intro_stuck", "moves_unloaded"}
        self.intro_stuck = intro_stuck or start == "intro_stuck"
        self.scramble_after_use = scramble_after_use
        self.linger_menu_after_use = linger_menu_after_use
        self.retain_menu_bytes = retain_menu_bytes
        self.stale_menu_polls = stale_menu_polls
        self.text_during_stale = text_during_stale
        self._stale_menu = 0
        self.wipe_on_use = wipe_on_use
        self.leftover_move_cursor = leftover_move_cursor or start == "moves_unloaded"
        self.next_prompt_after_use = next_prompt_after_use
        self.party_confirms = 0
        self.learn_confirms = 0
        self.safari_throws = 0
        self.yes_no_choice: int | None = None
        self.anim_stuck = anim_stuck
        self.text_box_id = TEXT_BOX_BATTLE_MENU
        self._linger_menu = 0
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
        elif start in {"text", "intro", "intro_stuck", "moves_unloaded"}:
            self._show_text()
            if self.leftover_move_cursor:
                self._write_leftover_move_menu()
        elif start == "faint_switch":
            self.my_hp = 0
            self._open_party_menu()
        elif start == "party":
            self._open_party_menu()
        elif start == "item":
            self._open_item_menu()
        elif start == "yes_no":
            self._open_yes_no()
        elif start == "learn_move":
            self._open_learn_menu()
        elif start == "safari":
            self.my_loaded = False
            self._open_safari_menu()
        elif start == "resolving":
            self.phase = "anim"
            self.anim_stuck = True
            self.text_box_id = TEXT_BOX_MESSAGE
            self.ram[W_TOP_MENU_ITEM_Y] = 0
            self.ram[W_TOP_MENU_ITEM_X] = 0
            self.ram[W_CURRENT_MENU_ITEM] = 0
            self.ram[W_MAX_MENU_ITEM] = 0
        else:
            self._open_action_menu(cursor=0, column="left")
        if leftover_move_cursor and start not in {"moves_unloaded", "intro", "intro_stuck", "text"}:
            self._write_leftover_move_menu()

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
        self.text_box_id = TEXT_BOX_MESSAGE
        self.ram[W_TOP_MENU_ITEM_Y] = 0
        self.ram[W_TOP_MENU_ITEM_X] = 0
        self.ram[W_CURRENT_MENU_ITEM] = 0
        self.ram[W_MAX_MENU_ITEM] = 0

    def _write_leftover_move_menu(self) -> None:
        # Previous battle left FIGHT-list bytes; intro text is what is actually up.
        remembered = self.ram[W_PLAYER_MOVE_LIST_INDEX]
        self.ram[W_TOP_MENU_ITEM_Y] = MOVE_MENU_Y
        self.ram[W_TOP_MENU_ITEM_X] = MOVE_MENU_X
        self.ram[W_CURRENT_MENU_ITEM] = remembered + 1
        self.ram[W_MAX_MENU_ITEM] = self._num_moves() + 1

    def _open_action_menu(self, *, cursor: int, column: str) -> None:
        self.phase = "action"
        self.text_box_id = TEXT_BOX_BATTLE_MENU
        self.ram[W_TOP_MENU_ITEM_Y] = ACTION_MENU_Y
        self.ram[W_TOP_MENU_ITEM_X] = ACTION_MENU_LEFT_X if column == "left" else ACTION_MENU_RIGHT_X
        self.ram[W_CURRENT_MENU_ITEM] = cursor
        self.ram[W_MAX_MENU_ITEM] = 1
        self._column = column

    def _open_party_menu(self) -> None:
        self.phase = "party"
        self.text_box_id = TEXT_BOX_BATTLE_MENU
        self.ram[W_TOP_MENU_ITEM_Y] = 0x01
        self.ram[W_TOP_MENU_ITEM_X] = 0x00
        self.ram[W_CURRENT_MENU_ITEM] = 0
        self.ram[W_MAX_MENU_ITEM] = 0

    def _open_item_menu(self) -> None:
        self.phase = "item"
        self.text_box_id = TEXT_BOX_BATTLE_MENU
        self.ram[W_TOP_MENU_ITEM_Y] = 0x04
        self.ram[W_TOP_MENU_ITEM_X] = 0x05
        self.ram[W_CURRENT_MENU_ITEM] = 0
        self.ram[W_MAX_MENU_ITEM] = 2

    def _open_yes_no(
        self,
        *,
        top_y: int = 0x08,
        top_x: int = 0x01,
        fainted: bool = False,
    ) -> None:
        self.phase = "yes_no"
        self.text_box_id = TEXT_BOX_TWO_OPTION
        if fainted:
            self.my_hp = 0
        self.ram[W_TOP_MENU_ITEM_Y] = top_y
        self.ram[W_TOP_MENU_ITEM_X] = top_x
        self.ram[W_CURRENT_MENU_ITEM] = 0
        self.ram[W_MAX_MENU_ITEM] = 1

    def _close_yes_no(self) -> None:
        self.phase = "text"
        self.text_box_id = TEXT_BOX_MESSAGE
        self.ram[W_TOP_MENU_ITEM_Y] = 0
        self.ram[W_TOP_MENU_ITEM_X] = 0
        self.ram[W_CURRENT_MENU_ITEM] = 0
        self.ram[W_MAX_MENU_ITEM] = 0

    def _open_safari_menu(self) -> None:
        # pret Safari DisplayBattleMenu: Y=$0e, left X=1, BALL is cursor 0.
        self.phase = "safari"
        self.text_box_id = TEXT_BOX_SAFARI_BATTLE_MENU
        self.ram[W_TOP_MENU_ITEM_Y] = ACTION_MENU_Y
        self.ram[W_TOP_MENU_ITEM_X] = SAFARI_MENU_LEFT_X
        self.ram[W_CURRENT_MENU_ITEM] = 0
        self.ram[W_MAX_MENU_ITEM] = 1
        self.safari_throws = getattr(self, "safari_throws", 0)

    def _open_learn_menu(self) -> None:
        # pret TryingToLearn: Y=8, X=5, 0-based cursor, max=wNumMovesMinusOne.
        # WhichMoveToForgetText leaves wTextBoxID at MESSAGE_BOX.
        self.phase = "learn_move"
        self.text_box_id = TEXT_BOX_MESSAGE
        self.ram[W_TOP_MENU_ITEM_Y] = 0x08
        self.ram[W_TOP_MENU_ITEM_X] = 0x05
        self.ram[W_CURRENT_MENU_ITEM] = 0
        self.ram[W_MAX_MENU_ITEM] = 3
        self.ram[W_MOVE_MENU_TYPE] = 0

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
        elif self._stale_menu > 0:
            self._stale_menu -= 1
            if self._stale_menu == 0:
                self.ram[W_TOP_MENU_ITEM_Y] = 0
                self.ram[W_MAX_MENU_ITEM] = 0
                self.ram[W_CURRENT_MENU_ITEM] = 0
                self.text_box_id = TEXT_BOX_MESSAGE
                if self.phase != "struggle_anim":
                    self.phase = "anim"
        elif self.phase == "struggle_anim" and self._struggle_return > 0:
            self._struggle_return -= 1
            if self._struggle_return == 0:
                # Opponent replied; the next action menu is ready.
                self._open_action_menu(cursor=0, column="left")
        elif self._linger_menu > 0:
            self._linger_menu -= 1
            if self._linger_menu == 0:
                self.phase = "anim"
                self.text_box_id = TEXT_BOX_MESSAGE
                self.ram[W_TOP_MENU_ITEM_Y] = 0
                self.ram[W_MAX_MENU_ITEM] = 0

    def state(self) -> dict:
        self._tick_open_delay()
        pokemon = {
            "menu_state": self.ram.get(W_CURRENT_MENU_ITEM, 0),
            "max_menu_item": self.ram.get(W_MAX_MENU_ITEM, 0),
            "top_menu_x": self.ram.get(W_TOP_MENU_ITEM_X, 0),
            "top_menu_y": self.ram.get(W_TOP_MENU_ITEM_Y, 0),
            # pret DisplayTwoOptionMenu watches A|B while HandleMenuInput waits.
            "menu_watched_keys": 0x03 if self.phase == "yes_no" else 0,
            # 0 while the box is waiting; leftover 1/2 means the choice already landed.
            "menu_exit_method": (
                0
                if self.phase == "yes_no" or self.yes_no_choice is None
                else self.yes_no_choice + 1
            ),
            "player_move_list_index": self.ram.get(W_PLAYER_MOVE_LIST_INDEX, 0),
            "player_selected_move": self.ram.get(W_PLAYER_SELECTED_MOVE, 0),
            "player_move_num": self.ram.get(W_PLAYER_MOVE_NUM, 0),
            "move_menu_type": self.ram.get(W_MOVE_MENU_TYPE, 0),
            "num_moves_minus_one": self.ram.get(W_NUM_MOVES_MINUS_ONE, 0),
            "in_battle": self.ram.get(W_IS_IN_BATTLE, 0),
            "font_loaded": 0 if self.anim_stuck else (1 if self.ram.get(W_IS_IN_BATTLE, 0) else 0),
            # pret battle start writes hWY=0 and leaves the window up until the fight ends.
            # A stuck attack animation in these tests uses the cleared-menu resolving snapshot.
            "window_y": (
                0x90
                if self.anim_stuck
                else (WINDOW_BATTLE_Y if self.ram.get(W_IS_IN_BATTLE, 0) else 0x90)
            ),
            "text_state": (
                TEXT_BOX_MESSAGE
                if self._stale_menu > 0 and self.text_during_stale
                else self.text_box_id
            ),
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
                "enemy_max_hp": self.enemy_max_hp,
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
                if self.intro_stuck:
                    return
                self.my_loaded = True
                self._open_action_menu(cursor=0, column="left")
            return
        if self.phase == "safari":
            if button == "A" and self.ram[W_CURRENT_MENU_ITEM] == 0:
                # Live Safari menu: A on BALL throws. A failed catch reopens it.
                self.safari_throws += 1
            return
        if self.phase == "yes_no":
            if button == "UP":
                self.ram[W_CURRENT_MENU_ITEM] = 0
            elif button == "DOWN":
                self.ram[W_CURRENT_MENU_ITEM] = 1
            elif button == "A":
                self.yes_no_choice = self.ram[W_CURRENT_MENU_ITEM]
                self._close_yes_no()
            elif button == "B":
                # pret DisplayTwoOptionMenu: B chooses the second item.
                self.yes_no_choice = 1
                self.ram[W_CURRENT_MENU_ITEM] = 1
                self._close_yes_no()
            return
        if self.phase in {"party", "item", "learn_move"}:
            if button == "A":
                if self.phase == "party":
                    self.party_confirms += 1
                elif self.phase == "learn_move":
                    self.learn_confirms += 1
            return
        if self.phase == "action":
            self._press_action(button)
            return
        if self.phase == "moves":
            self._press_moves(button)
            return
        if self._stale_menu > 0 and button == "A" and self.text_during_stale:
            self._stale_menu = 0
            self.ram[W_TOP_MENU_ITEM_Y] = 0
            self.ram[W_MAX_MENU_ITEM] = 0
            self.ram[W_CURRENT_MENU_ITEM] = 0
            if self.phase != "struggle_anim":
                self.phase = "anim"
            self.text_box_id = TEXT_BOX_MESSAGE
            return
        if self.phase in {"anim", "struggle_anim", "wipe"} and button == "A":
            if self.anim_stuck:
                return
            if self.phase == "wipe" or self.wipe_on_use:
                self.my_hp = 0
                self.phase = "done"
                self.ram[W_IS_IN_BATTLE] = 0
                return
            if self.next_prompt_after_use == "action":
                self._open_action_menu(cursor=0, column="left")
                return
            if self.next_prompt_after_use == "faint_switch":
                self.my_hp = 0
                self._open_party_menu()
                return
            if self.next_prompt_after_use == "learn_move":
                self._open_learn_menu()
                return
            if self.next_prompt_after_use == "yes_no":
                self._open_yes_no()
                return
            if self.next_prompt_after_use == "use_next_mon":
                self._open_yes_no(top_y=0x0A, top_x=0x0E, fainted=True)
                return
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
                    if self.retain_menu_bytes or self.stale_menu_polls:
                        # Live RAM keeps the action-menu coordinates through
                        # AnyMoveToSelect's pause.
                        self._stale_menu = self.stale_menu_polls or 3
                    else:
                        self.text_box_id = TEXT_BOX_MESSAGE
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
            self.move_confirms += 1
            if self.pp[index] <= 0:
                # pret SelectMenuItem .noPP: keep the highlighted id/slot and
                # reopen MoveSelectionMenu instead of committing the turn.
                self._open_move_menu()
                return
            self.pp[index] -= 1
            self._write_moves()
            if move_id == TACKLE:
                self.enemy_hp = max(0, self.enemy_hp - 4)
            if self.wipe_on_use:
                self.my_hp = 0
            if self.scramble_after_use:
                # Live false-failure: PP already dropped, but leftover menu
                # bytes no longer look like the FIGHT list or action menu.
                self.phase = "anim"
                self.text_box_id = TEXT_BOX_MESSAGE
                self.ram[W_TOP_MENU_ITEM_Y] = 0x03
                self.ram[W_TOP_MENU_ITEM_X] = 0x02
                self.ram[W_CURRENT_MENU_ITEM] = 7
                self.ram[W_MAX_MENU_ITEM] = 4
                return
            if self.linger_menu_after_use:
                self.phase = "linger_moves"
                self._linger_menu = self.linger_menu_after_use
                self._open_move_menu()
                return
            self.phase = "wipe" if self.wipe_on_use else "anim"
            if self.retain_menu_bytes or self.stale_menu_polls:
                # pret leaves Y/X/max in place and stores the 0-based slot.
                self._stale_menu = self.stale_menu_polls or 3
                if self.text_during_stale:
                    self.text_box_id = TEXT_BOX_MESSAGE
                return
            self.text_box_id = TEXT_BOX_MESSAGE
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


def _phase_state(
    *,
    in_battle: int = 1,
    my: dict | None = None,
    enemy_hp: int = 12,
    top_y: int = 0,
    top_x: int = 0,
    cursor: int = 0,
    max_item: int = 0,
    font_loaded: int = 0,
    window_y: int = 0x90,
    party_hp: int = 20,
    move_menu_type: int = 0,
    battle: bool = True,
    text_state: int | None = None,
    menu_watched_keys: int | None = None,
    menu_exit_method: int | None = None,
) -> dict:
    battle_obj = None
    if battle:
        battle_obj = {
            "kind": "wild",
            "enemy_species": "Rattata",
            "enemy_hp": enemy_hp,
            "enemy_max_hp": 12,
        }
        if my is not None:
            battle_obj["my"] = my
    return {
        "rom": {"filename": "pokeblue.gb"},
        "pokemon": {
            "in_battle": in_battle,
            "top_menu_y": top_y,
            "top_menu_x": top_x,
            "menu_state": cursor,
            "max_menu_item": max_item,
            "font_loaded": font_loaded,
            "window_y": window_y,
            "move_menu_type": move_menu_type,
            **({"text_state": text_state} if text_state is not None else {}),
            **(
                {"menu_watched_keys": menu_watched_keys}
                if menu_watched_keys is not None
                else {}
            ),
            **(
                {"menu_exit_method": menu_exit_method}
                if menu_exit_method is not None
                else {}
            ),
        },
        "status": {
            "battle": battle_obj,
            "party": [
                {
                    "slot": 1,
                    "species": "Squirtle",
                    "nickname": "SQUIRTLE",
                    "level": 5,
                    "hp": party_hp,
                    "max_hp": 20,
                    "moves": [{"slot": 1, "name": "Tackle", "pp": 35}],
                }
            ],
        },
    }


def test_battle_phase_detects_intro_menus_and_endings() -> None:
    agent = make_agent()
    loaded = {
        "species": "Squirtle",
        "level": 5,
        "hp": 20,
        "max_hp": 20,
        "moves": [{"slot": 1, "name": "Tackle", "pp": 35}],
    }
    assert agent._battle_phase(_phase_state(my=None)) == "intro"
    assert (
        agent._battle_phase(
            _phase_state(
                my=None,
                top_y=MOVE_MENU_Y,
                top_x=MOVE_MENU_X,
                cursor=1,
                max_item=3,
                window_y=0,
            )
        )
        == "intro"
    )
    assert (
        agent._battle_phase(
            _phase_state(
                my=loaded,
                top_y=ACTION_MENU_Y,
                top_x=ACTION_MENU_LEFT_X,
                max_item=1,
                window_y=0,
            )
        )
        == "action_menu"
    )
    assert (
        agent._battle_phase(
            _phase_state(
                my=None,
                top_y=ACTION_MENU_Y,
                top_x=SAFARI_MENU_LEFT_X,
                max_item=1,
                window_y=0,
                text_state=TEXT_BOX_SAFARI_BATTLE_MENU,
            )
        )
        == "safari_menu"
    )
    assert agent._battle_phase(_phase_state(my=loaded, font_loaded=1, window_y=0x60)) == "text"
    assert (
        agent._battle_phase(
            _phase_state(my=loaded, top_y=ACTION_MENU_Y, top_x=ACTION_MENU_LEFT_X, max_item=1)
        )
        == "action_menu"
    )
    assert (
        agent._battle_phase(
            _phase_state(
                my=loaded,
                top_y=MOVE_MENU_Y,
                top_x=MOVE_MENU_X,
                cursor=1,
                max_item=3,
            )
        )
        == "move_select"
    )
    assert agent._battle_phase(_phase_state(my=loaded, top_y=1, top_x=0, max_item=0)) == "party_menu"
    assert agent._battle_phase(_phase_state(my=loaded, top_y=4, top_x=5, max_item=2)) == "item_menu"
    fainted = {**loaded, "hp": 0}
    assert agent._battle_phase(_phase_state(my=fainted, top_y=1, top_x=0, party_hp=0)) == "faint_switch"
    assert agent._battle_phase(_phase_state(my=loaded, top_y=8, top_x=1, max_item=1)) == "yes_no"
    fainted_next = {**loaded, "hp": 0}
    assert (
        agent._battle_phase(
            _phase_state(
                my=fainted_next,
                top_y=0x0A,
                top_x=0x0E,
                max_item=1,
                party_hp=0,
                text_state=TEXT_BOX_TWO_OPTION,
                menu_watched_keys=0x03,
            )
        )
        == "yes_no"
    )
    assert (
        agent._battle_phase(
            _phase_state(
                my=loaded,
                top_y=8,
                top_x=15,
                max_item=1,
                text_state=TEXT_BOX_TWO_OPTION,
                menu_watched_keys=0x03,
            )
        )
        == "yes_no"
    )
    assert (
        agent._battle_phase(
            _phase_state(
                my=loaded,
                top_y=8,
                top_x=1,
                max_item=1,
                text_state=TEXT_BOX_MESSAGE,
            )
        )
        != "yes_no"
    )
    assert (
        agent._battle_phase(
            _phase_state(my=loaded, top_y=8, top_x=5, cursor=0, max_item=3)
        )
        == "learn_move"
    )
    assert agent._battle_phase(_phase_state(my=loaded)) == "resolving"
    wiped = {**loaded, "hp": 0}
    assert agent._battle_phase(_phase_state(my=wiped, party_hp=0)) == "text"
    assert agent._battle_phase(_phase_state(in_battle=0, battle=False, my=None)) == "ended"
    assert (
        agent._battle_phase(_phase_state(in_battle=0, battle=False, my=None, party_hp=0))
        == "blackout"
    )


def test_battle_move_none_active_mon_is_transition_not_slot_error() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(start="moves_unloaded")
    assert "my" not in (game.state()["status"]["battle"] or {})
    result = _run_battle_move(agent, game, 1)
    assert "error" not in result
    # Leftover FIGHT bytes must not stall intro or look like a slot error.
    assert game.my_loaded
    assert game.selected_name == "Tackle"
    assert result.get("selected_move") == "Tackle"
    assert game.move_confirms == 1


def test_battle_move_stuck_intro_returns_transition() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(start="intro_stuck")
    result = _run_battle_move(agent, game, 1)
    assert result.get("status") == "in_transition"
    assert result.get("phase") == "intro"
    assert "error" not in result
    assert game.selected_move_id == 0


def test_battle_move_leftover_intro_cursor_still_advances() -> None:
    """A leftover FIGHT cursor must not freeze a new encounter before wBattleMon loads."""
    agent = make_agent()
    game = FakeGen1BattleMenu(start="intro", leftover_move_cursor=True)
    assert "my" not in (game.state()["status"]["battle"] or {})
    assert game.state()["pokemon"]["top_menu_y"] == MOVE_MENU_Y
    result = _run_battle_move(agent, game, 1)
    assert "A" in game.presses
    assert game.my_loaded
    assert game.selected_name == "Tackle"
    assert result.get("selected_move") == "Tackle"
    assert "error" not in result


def test_battle_move_stuck_intro_with_leftover_cursor_returns_transition() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(start="intro_stuck", leftover_move_cursor=True)
    result = _run_battle_move(agent, game, 1)
    assert result.get("status") == "in_transition"
    assert result.get("phase") == "intro"
    assert "error" not in result
    assert game.move_confirms == 0
    assert game.selected_move_id == 0


def test_battle_move_faint_switch_does_not_choose_or_error() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(start="faint_switch")
    result = _run_battle_move(agent, game, 1)
    assert result.get("status") == "in_transition"
    assert result.get("phase") == "faint_switch"
    assert "error" not in result
    assert game.presses == []
    assert game.move_confirms == 0


def test_battle_move_pp_drop_overrides_scrambled_menu_failure() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(start="action", scramble_after_use=True)
    result = _run_battle_move(agent, game, 1)
    assert game.pp[0] == 34
    assert game.selected_name == "Tackle"
    assert "error" not in result
    assert result.get("selected_move") == "Tackle"
    assert game.move_confirms == 1
    assert game.fight_confirms == 1


def test_battle_move_does_not_double_execute_after_pp_drop() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(start="action", linger_menu_after_use=3)
    result = _run_battle_move(agent, game, 1)
    assert game.pp[0] == 34
    assert game.move_confirms == 1
    assert game.fight_confirms == 1
    assert "error" not in result
    assert result.get("selected_move") == "Tackle"


def test_battle_move_safari_menu_does_not_throw_ball() -> None:
    """Safari never loads wBattleMon; battle_move must not confirm BALL."""
    agent = make_agent()
    game = FakeGen1BattleMenu(start="safari")
    assert "my" not in (game.state()["status"]["battle"] or {})
    result = _run_battle_move(agent, game, 1)
    assert result.get("status") == "in_transition"
    assert result.get("phase") == "safari_menu"
    assert "error" not in result
    assert game.presses == []
    assert game.safari_throws == 0
    again = _run_battle_move(agent, game, 1)
    assert again.get("phase") == "safari_menu"
    assert game.safari_throws == 0


def test_battle_move_forget_list_sends_no_buttons() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(start="learn_move")
    result = _run_battle_move(agent, game, 1)
    assert result.get("status") == "in_transition"
    assert result.get("phase") == "learn_move"
    assert game.presses == []
    assert game.move_confirms == 0


def test_battle_move_slot_2_flushes_despite_stale_move_menu_bytes() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(start="action", retain_menu_bytes=True, stale_menu_polls=3)
    result = _run_battle_move(agent, game, 2)
    assert game.selected_name == "Tail Whip"
    assert game.pp[1] == 29
    assert "error" not in result
    assert result.get("selected_move") == "Tail Whip"
    assert game.move_confirms == 1
    # Flush must leave the leftover FIGHT list and finish the turn.
    assert game.phase in {"anim", "done"}


def test_battle_move_struggle_waits_out_stale_action_menu_bytes() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(
        start="action",
        pp=(0, 0),
        retain_menu_bytes=True,
        stale_menu_polls=3,
        struggle_menu_return_polls=2,
    )
    result = _run_battle_move(agent, game, 1)
    assert result.get("struggle") is True
    assert "error" not in result
    assert game.fight_confirms == 1
    # Leftover action-menu bytes must not stop the flush on the no-moves pause.
    assert game._stale_menu == 0
    assert game.phase in {"anim", "struggle_anim", "action", "done"}


def test_battle_move_advances_text_while_stale_action_menu_bytes_remain() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(
        start="action",
        retain_menu_bytes=True,
        stale_menu_polls=4,
        text_during_stale=True,
    )
    result = _run_battle_move(agent, game, 1)
    assert game.selected_name == "Tackle"
    assert game.pp[0] == 34
    assert "error" not in result
    assert "A" in game.presses
    assert game.phase in {"anim", "done"}


def test_battle_move_knockout_records_zero_enemy_hp_and_won() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(start="action", enemy_hp=4)
    result = _run_battle_move(agent, game, 1)
    assert game.enemy_hp == 0
    assert result.get("battle_over") is True
    assert result.get("outcome") == "won"
    assert "error" not in result


def test_battle_move_wipe_advances_loss_text_instead_of_stalling() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(start="action", wipe_on_use=True)
    result = _run_battle_move(agent, game, 1)
    assert game.my_hp == 0
    assert "A" in game.presses
    assert result.get("battle_over") is True
    assert result.get("outcome") == "blackout"
    # A later call after the flag clears is simply not in battle.
    again = _run_battle_move(agent, game, 1)
    assert again.get("error") == "not in battle"


def test_battle_move_visible_window_does_not_confirm_next_action_menu() -> None:
    """Live battles keep hWY=0; cleanup must stop at the next FIGHT menu."""
    agent = make_agent()
    game = FakeGen1BattleMenu(start="action", next_prompt_after_use="action")
    result = _run_battle_move(agent, game, 1)
    assert game.pp[0] == 34
    assert game.selected_name == "Tackle"
    assert "error" not in result
    assert game.fight_confirms == 1
    assert game.move_confirms == 1
    assert game.phase == "action"
    assert game.state()["pokemon"]["window_y"] == WINDOW_BATTLE_Y
    assert game.state()["pokemon"]["text_state"] == TEXT_BOX_BATTLE_MENU


def test_battle_move_visible_window_does_not_confirm_faint_switch() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(start="action", next_prompt_after_use="faint_switch")
    result = _run_battle_move(agent, game, 1)
    assert game.pp[0] == 34
    assert "error" not in result
    assert game.fight_confirms == 1
    assert game.move_confirms == 1
    assert game.party_confirms == 0
    assert game.phase == "party"
    assert result.get("my_hp") == 0


def test_battle_move_visible_window_does_not_confirm_learn_move() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(start="action", next_prompt_after_use="learn_move")
    result = _run_battle_move(agent, game, 1)
    assert game.pp[0] == 34
    assert "error" not in result
    assert game.fight_confirms == 1
    assert game.move_confirms == 1
    assert game.learn_confirms == 0
    assert game.phase == "learn_move"


def test_history_summary_shows_battle_transition() -> None:
    agent = make_agent()
    summary = agent._history_action_summary(
        [
            {
                "tool": "battle_move",
                "args": {"slot": 1},
                "result": {"status": "in_transition", "phase": "intro"},
            }
        ]
    )
    assert summary == 'battle_move("slot":1) -> in_transition(intro)'


def _run_press(agent: GymAgent, game: FakeGen1BattleMenu, buttons: list[str]) -> dict:
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence", side_effect=game.sequence):
        return agent._tool_press(buttons)


def _run_run_away(agent: GymAgent, game: FakeGen1BattleMenu) -> dict:
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence", side_effect=game.sequence):
        return agent._tool_run_away()


def test_yes_no_box_is_actionable_not_in_transition() -> None:
    """A live YES/NO prompt must not look like a battle animation stall."""
    agent = make_agent()
    game = FakeGen1BattleMenu(start="yes_no")
    assert agent._battle_phase(game.state()) == "yes_no"
    with patch.object(agent, "state", side_effect=game.state):
        observation = agent._observation_text(game.state()["status"])
    assert "MENU: yes_no" in observation
    result = _run_battle_move(agent, game, 1)
    assert result.get("status") == "yes_no"
    assert result.get("phase") == "yes_no"
    assert result.get("status") != "in_transition"
    assert "error" not in result
    assert game.presses == []
    assert game.yes_no_choice is None
    assert game.phase == "yes_no"
    again = _run_battle_move(agent, game, 1)
    assert again.get("status") == "yes_no"
    assert game.presses == []


def test_use_next_mon_yes_no_after_faint_is_actionable() -> None:
    """Wild 'Use next POKéMON?' uses pret (Y=10, X=14) while the active mon is fainted."""
    agent = make_agent()
    game = FakeGen1BattleMenu(start="yes_no")
    game._open_yes_no(top_y=0x0A, top_x=0x0E, fainted=True)
    state = game.state()
    assert state["pokemon"]["text_state"] == TEXT_BOX_TWO_OPTION
    assert state["status"]["battle"]["my"]["hp"] == 0
    assert agent._battle_phase(state) == "yes_no"
    result = _run_battle_move(agent, game, 1)
    assert result.get("status") == "yes_no"
    assert game.presses == []
    assert game.yes_no_choice is None


def test_press_can_answer_live_yes_no_box() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(start="yes_no")
    moved = _run_press(agent, game, ["DOWN"])
    assert moved.get("pressed") == ["DOWN"]
    assert game.state()["pokemon"]["menu_state"] == 1
    confirmed = _run_press(agent, game, ["A"])
    assert confirmed.get("pressed") == ["A"]
    assert confirmed.get("in_battle") is True
    assert game.yes_no_choice == 1
    assert game.phase != "yes_no"

    game_b = FakeGen1BattleMenu(start="yes_no")
    cancelled = _run_press(agent, game_b, ["B"])
    assert cancelled.get("pressed") == ["B"]
    assert game_b.yes_no_choice == 1
    assert game_b.phase != "yes_no"


def test_battle_move_stops_at_yes_no_without_answering() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(start="action", next_prompt_after_use="yes_no")
    result = _run_battle_move(agent, game, 1)
    assert game.pp[0] == 34
    assert "error" not in result
    assert game.phase == "yes_no"
    assert game.yes_no_choice is None
    follow = _run_battle_move(agent, game, 1)
    assert follow.get("status") == "yes_no"
    assert game.yes_no_choice is None


def test_post_battle_nickname_yes_no_stays_visible_and_unanswered() -> None:
    """Catch nickname YES/NO can remain after the battle flag clears."""
    agent = make_agent()
    game = FakeGen1BattleMenu(start="yes_no")
    game._open_yes_no(top_y=0x08, top_x=0x0F)
    game.ram[W_IS_IN_BATTLE] = 0
    state = game.state()
    assert state["status"]["battle"] is None
    assert agent._two_option_menu_ready(state["pokemon"]) is True
    with patch.object(agent, "state", side_effect=game.state):
        text = agent._observation_text(state["status"])
    assert "MENU: yes_no" in text
    assert "IN WILD BATTLE" not in text
    pressed = _run_press(agent, game, ["A"])
    assert pressed.get("pressed") == ["A"]
    assert game.yes_no_choice == 0


def test_resolving_animation_still_reports_in_transition() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(start="resolving")
    assert agent._battle_phase(game.state()) == "resolving"
    result = _run_battle_move(agent, game, 1)
    assert result.get("status") == "in_transition"
    assert result.get("phase") == "resolving"
    assert game.move_confirms == 0


def test_run_away_does_not_answer_yes_no() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(start="yes_no")
    result = _run_run_away(agent, game)
    assert result.get("status") == "yes_no"
    assert game.presses == []
    assert game.yes_no_choice is None


def test_closed_yes_no_bytes_are_not_a_live_prompt() -> None:
    """Declining Save leaves TWO_OPTION_MENU bytes; wMenuExitMethod marks it done."""
    agent = make_agent()
    stale = _phase_state(
        in_battle=0,
        battle=False,
        my=None,
        top_y=8,
        top_x=1,
        cursor=1,
        max_item=1,
        font_loaded=0,
        window_y=0x90,
        text_state=TEXT_BOX_TWO_OPTION,
        menu_watched_keys=0x03,
        menu_exit_method=2,
    )
    assert agent._two_option_menu_ready(stale["pokemon"]) is False
    with patch.object(agent, "state", return_value=stale):
        text = agent._observation_text(stale["status"])
    assert "MENU: yes_no" not in text

    live = _phase_state(
        in_battle=0,
        battle=False,
        my=None,
        top_y=8,
        top_x=15,
        cursor=0,
        max_item=1,
        text_state=TEXT_BOX_TWO_OPTION,
        menu_watched_keys=0x03,
        menu_exit_method=0,
    )
    assert agent._two_option_menu_ready(live["pokemon"]) is True
    with patch.object(agent, "state", return_value=live):
        live_text = agent._observation_text(live["status"])
    assert "MENU: yes_no" in live_text


def test_history_summary_shows_yes_no() -> None:
    agent = make_agent()
    summary = agent._history_action_summary(
        [
            {
                "tool": "battle_move",
                "args": {"slot": 1},
                "result": {"status": "yes_no", "phase": "yes_no"},
            }
        ]
    )
    assert summary == 'battle_move("slot":1) -> yes_no'


def test_battle_move_dismisses_trainer_no_run_dialogue_with_stale_action_menu_ram() -> None:
    agent = make_agent()
    game = FakeGen1BattleMenu(start="action")
    game.phase = "text"
    game.text_box_id = TEXT_BOX_MESSAGE
    game.ram[W_TOP_MENU_ITEM_Y] = ACTION_MENU_Y
    game.ram[W_TOP_MENU_ITEM_X] = ACTION_MENU_RIGHT_X
    game.ram[W_CURRENT_MENU_ITEM] = 1
    game.ram[W_MAX_MENU_ITEM] = 1

    orig_state = game.state

    def trainer_state() -> dict:
        snap = orig_state()
        if snap["status"].get("battle"):
            snap["status"]["battle"]["kind"] = "trainer"
        if game.phase == "text":
            snap["status"]["screen_text"] = "No! There's no / running from a / trainer battle! ▼"
        return snap

    assert agent._battle_phase(trainer_state()) == "text"

    with (
        patch.object(agent, "state", side_effect=trainer_state),
        patch.object(agent, "press", side_effect=game.press),
        patch.object(agent, "sequence", return_value={"ok": True}),
    ):
        result = agent._tool_battle_move(1)

    assert "error" not in result
    assert game.presses[0] == "A"
    assert "LEFT" not in game.presses
    assert game.selected_name == "Tackle"
    assert game.pp[0] == 34
    assert game.move_confirms == 1


def test_battle_move_backs_out_of_live_party_and_item_menus_when_text_box_is_message() -> None:
    for start_phase, menu_payload in (
        (
            "party",
            {"kind": "party", "cursor": 0, "selected": "SQUIRTLE", "items": ["SQUIRTLE", "PIDGEY"]},
        ),
        (
            "item",
            {"kind": "bag", "cursor": 0, "selected": "POTION ×3", "items": ["POTION ×3", "CANCEL"], "scroll_offset": 0},
        ),
    ):
        agent = make_agent()
        game = FakeGen1BattleMenu(start=start_phase)
        game.text_box_id = TEXT_BOX_MESSAGE
        orig_state = game.state
        orig_press = game.press

        def state_with_menu(
            _orig_state=orig_state, _game=game, _start=start_phase, _menu=menu_payload
        ) -> dict:
            snap = _orig_state()
            if _game.phase == _start:
                snap["status"]["menu"] = dict(_menu)
            return snap

        def press_backing_out(
            button: str, _orig_press=orig_press, _game=game, _start=start_phase
        ) -> None:
            if _game.phase == _start and button == "B":
                _game.presses.append(button)
                _game._open_action_menu(cursor=0, column="left")
                return
            _orig_press(button)

        with (
            patch.object(agent, "state", side_effect=state_with_menu),
            patch.object(agent, "press", side_effect=press_backing_out),
            patch.object(agent, "sequence", return_value={"ok": True}),
        ):
            result = agent._tool_battle_move(1)

        assert "error" not in result, start_phase
        assert game.presses[0] == "B", start_phase
        assert game.party_confirms == 0, start_phase
        assert game.selected_name == "Tackle", start_phase
        assert game.pp[0] == 34, start_phase
        assert game.move_confirms == 1, start_phase

    faint_agent = make_agent()
    faint_game = FakeGen1BattleMenu(start="faint_switch")
    faint_game.text_box_id = TEXT_BOX_MESSAGE
    faint_orig = faint_game.state

    def faint_state() -> dict:
        snap = faint_orig()
        snap["status"]["menu"] = {
            "kind": "party",
            "cursor": 0,
            "selected": "SQUIRTLE",
            "items": ["SQUIRTLE", "PIDGEY"],
        }
        return snap

    with (
        patch.object(faint_agent, "state", side_effect=faint_state),
        patch.object(faint_agent, "press", side_effect=faint_game.press),
        patch.object(faint_agent, "sequence", return_value={"ok": True}),
    ):
        faint_res = faint_agent._tool_battle_move(1)
    assert faint_res.get("status") == "in_transition"
    assert faint_res.get("phase") == "faint_switch"
    assert faint_game.presses == []


def test_battle_move_dismisses_dialogue_with_a_on_stale_party_or_item_wram_without_menu() -> None:
    for start_phase in ("party", "item"):
        agent = make_agent()
        game = FakeGen1BattleMenu(start=start_phase)
        game.text_box_id = TEXT_BOX_MESSAGE
        orig_state = game.state
        orig_press = game.press

        def state_without_menu(_orig_state=orig_state, _game=game, _start=start_phase) -> dict:
            snap = _orig_state()
            if _game.phase == _start:
                snap["status"]["menu"] = None
                snap["status"]["screen_text"] = "Enemy attack message! ▼"
            return snap

        def press_dismiss_dialogue(
            button: str, _orig_press=orig_press, _game=game, _start=start_phase
        ) -> None:
            if _game.phase == _start and button == "A":
                _game.presses.append(button)
                _game._open_action_menu(cursor=0, column="left")
                return
            _orig_press(button)

        with (
            patch.object(agent, "state", side_effect=state_without_menu),
            patch.object(agent, "press", side_effect=press_dismiss_dialogue),
            patch.object(agent, "sequence", return_value={"ok": True}),
        ):
            result = agent._tool_battle_move(1)

        assert "error" not in result, start_phase
        assert game.presses[0] == "A", start_phase
        assert "B" not in game.presses, start_phase
        assert game.selected_name == "Tackle", start_phase
        assert game.pp[0] == 34, start_phase
        assert game.move_confirms == 1, start_phase


