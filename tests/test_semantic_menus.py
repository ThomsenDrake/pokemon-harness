from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from env.gamestate import read_pc_box_num
from env.symbols import SymbolMap
from env.text_gen1 import (
    LIST_MENU_PRICED_ITEM,
    TILEMAP_SIZE,
    TILEMAP_WIDTH,
    classify_control,
    decode_menu_state,
    decode_tilemap,
    fly_map_destination,
)
from harness.actions import (
    EVAL_SEMANTIC_TOOLS,
    EVAL_SYSTEM_PROMPT,
    EVAL_SYSTEM_PROMPT_BASE,
    EVAL_TOOLS,
    SEMANTIC_TOOL_NAMES,
    TOOLS,
    MenuActionController,
    MenuActionEnv,
    parse_text_tool_call,
    system_prompt_for_config,
    tool_names,
    tool_schemas_for_config,
)
from harness.config import HarnessConfig, build_run_manifest
from harness.llm import LLMResponse
from harness.memory.working import FactualJournal
from harness.runtime.loop import PokemonRunner


class _FakeMenuSim:
    """Deterministic Gen 1 overworld menu state machine for unit tests."""

    def __init__(
        self,
        *,
        rom_filename: str = "pokered.gb",
        control: str = "OVERWORLD",
        in_battle: bool = False,
        party: list[dict[str, Any]] | None = None,
        bag: list[dict[str, Any]] | None = None,
        money: int = 3000,
        mart_stock: list[tuple[str, int]] | None = None,
        pc_box: list[str] | None = None,
        pc_box_full: bool = False,
        pc_box_full_immediate: bool = False,
        tm_outcome: str = "learn",
        field_move_text: str | None = None,
        field_move_reject: str | None = None,
        fly_towns: list[str] | None = None,
        use_item_no_effect: bool = False,
        at_mart: bool = False,
        at_pc: bool = False,
    ) -> None:
        self.rom_filename = rom_filename
        self.mode = "overworld" if control == "OVERWORLD" else control.lower()
        self.in_battle = in_battle
        self.party: list[dict[str, Any]] = (
            [dict(m) for m in party]
            if party is not None
            else [
                {
                    "slot": 1,
                    "species": "Charmander",
                    "nickname": "CHARMANDER",
                    "level": 10,
                    "hp": 12,
                    "max_hp": 30,
                    "moves": [{"slot": 1, "name": "Scratch", "pp": 35}],
                },
                {
                    "slot": 2,
                    "species": "Bulbasaur",
                    "nickname": "BULBASAUR",
                    "level": 10,
                    "hp": 25,
                    "max_hp": 28,
                    "moves": [{"slot": 1, "name": "Cut", "pp": 30}],
                },
            ]
        )
        self.bag: list[dict[str, Any]] = (
            [dict(i) for i in bag]
            if bag is not None
            else [
                {"id": 0x14, "name": "Potion", "quantity": 3, "key_item": False},
                {"id": 0x04, "name": "Poke Ball", "quantity": 5, "key_item": False},
                {"id": 0xC4, "name": "HM01 Cut", "quantity": 1, "key_item": True},
                {"id": 0x1E, "name": "Repel", "quantity": 2, "key_item": False},
            ]
        )
        self.money = money
        self.mart_stock: list[tuple[str, int]] = (
            list(mart_stock)
            if mart_stock is not None
            else [
                ("POKE BALL", 200),
                ("POTION", 300),
                ("ANTIDOTE", 100),
                ("PARLYZ HEAL", 200),
                ("BURN HEAL", 250),
                ("REPEL", 350),
            ]
        )
        self.pc_box: list[str] = list(pc_box) if pc_box is not None else []
        self.pc_box_full = pc_box_full
        self.pc_box_full_immediate = pc_box_full_immediate
        self.current_box = 1
        self.tm_outcome = tm_outcome
        self.field_move_text = field_move_text
        self.field_move_reject = field_move_reject
        self.fly_towns: list[str] = fly_towns if fly_towns is not None else [
            "PALLET TOWN",
            "VIRIDIAN CITY",
            "PEWTER CITY",
            "CERULEAN CITY",
        ]
        self.use_item_no_effect = use_item_no_effect
        self.at_mart = at_mart
        self.at_pc = at_pc

        self.presses: list[str] = []
        self.start_items = ["POKéDEX", "POKéMON", "ITEM", "RED", "SAVE", "OPTION", "EXIT"]
        self.cursor = 0
        self.scroll = 0
        self.screen_text: str | None = "Hello there!" if control == "DIALOGUE" else None
        self.pending_item: dict[str, Any] | None = None
        self.party_selected_slot = 0
        self.party_submenu_items: list[str] = []
        self.mart_selected: tuple[str, int] | None = None
        self.sell_selected: dict[str, Any] | None = None
        self.quantity = 1
        self.yes_no_context = ""
        self.pc_selected_idx = 0
        self.fly_idx = 0
        self.text_queue: list[tuple[str, str | None]] = []

    def _window(self, rows: list[str], page_size: int = 3) -> tuple[list[str], str]:
        visible = rows[self.scroll : self.scroll + page_size]
        sel = visible[self.cursor] if 0 <= self.cursor < len(visible) else ""
        return visible, sel

    def _move_list_cursor(self, button: str, total: int, page_size: int = 3) -> None:
        abs_idx = self.scroll + self.cursor
        if button == "DOWN" and abs_idx + 1 < total:
            if self.cursor + 1 < page_size and self.scroll + self.cursor + 1 < total:
                self.cursor += 1
            else:
                self.scroll += 1
        elif button == "UP" and abs_idx > 0:
            if self.cursor > 0:
                self.cursor -= 1
            elif self.scroll > 0:
                self.scroll -= 1

    def _bag_rows(self) -> list[str]:
        rows = []
        for entry in self.bag:
            if entry["quantity"] > 0:
                name = entry["name"].upper()
                if name.startswith("HM01"):
                    name = "HM01"
                rows.append(f"{name} ×{entry['quantity']}" if not entry.get("key_item") else name)
        rows.append("CANCEL")
        return rows

    def _mart_rows(self) -> list[str]:
        return [f"{name} ¥{price}" for name, price in self.mart_stock] + ["CANCEL"]

    def _pc_box_rows(self) -> list[str]:
        return list(self.pc_box) + ["CANCEL"]

    def _box_select_rows(self) -> list[str]:
        return [f"BOX {i}" for i in range(1, 13)]

    def _menu_snapshot(self) -> dict[str, Any] | None:
        if self.mode == "start":
            return {
                "kind": "start",
                "cursor": self.cursor,
                "selected": self.start_items[self.cursor],
                "items": list(self.start_items),
            }
        if self.mode in {"bag", "mart_sell_bag"}:
            rows = self._bag_rows()
            vis, sel = self._window(rows, page_size=3)
            return {
                "kind": "bag",
                "cursor": self.cursor,
                "selected": sel,
                "items": vis,
                "scroll_offset": self.scroll,
            }
        if self.mode == "bag_use_sub":
            items = ["USE", "TOSS"]
            return {"kind": "bag", "cursor": self.cursor, "selected": items[self.cursor], "items": items}
        if self.mode in {"party", "party_switch_target", "item_party", "pc_deposit_party", "softboiled_target"}:
            items = [f"{m['nickname']} Lv{m['level']}" for m in self.party]
            sel = items[self.cursor] if 0 <= self.cursor < len(items) else ""
            return {"kind": "party", "cursor": self.cursor, "selected": sel, "items": items}
        if self.mode == "party_sub":
            sel = self.party_submenu_items[self.cursor] if self.party_submenu_items else ""
            return {
                "kind": "party",
                "cursor": self.cursor,
                "selected": sel,
                "items": list(self.party_submenu_items),
            }
        if self.mode == "yes_no":
            items = ["YES", "NO"]
            return {"kind": "yes_no", "cursor": self.cursor, "selected": items[self.cursor], "items": items}
        if self.mode == "forget_move_list":
            items = ["TACKLE", "GROWL", "LEECH SEED", "VINE WHIP"]
            return {"kind": "move_list", "cursor": self.cursor, "selected": items[self.cursor], "items": items}
        if self.mode == "fly_map":
            town = self.fly_towns[self.fly_idx]
            return {"kind": "menu", "cursor": self.fly_idx, "selected": town, "items": [town]}
        if self.mode == "mart_top":
            items = ["BUY", "SELL", "QUIT"]
            return {"kind": "mart", "cursor": self.cursor, "selected": items[self.cursor], "items": items}
        if self.mode == "mart_buy":
            vis, sel = self._window(self._mart_rows(), page_size=3)
            return {
                "kind": "mart",
                "cursor": self.cursor,
                "selected": sel,
                "items": vis,
                "scroll_offset": self.scroll,
            }
        if self.mode in {"mart_buy_qty", "mart_sell_qty"}:
            unit = self.mart_selected[1] if self.mode == "mart_buy_qty" and self.mart_selected else 100
            price = unit * self.quantity
            label = f"×{self.quantity:02d} ¥{price}"
            return {
                "kind": "quantity",
                "cursor": 0,
                "selected": label,
                "items": [label],
                "quantity": self.quantity,
                "price": price,
            }
        if self.mode == "pc_main":
            items = ["SOMEONE'S PC", "RED'S PC", "PROF.OAK'S PC", "LOG OFF"]
            return {"kind": "pc", "cursor": self.cursor, "selected": items[self.cursor], "items": items}
        if self.mode == "pc_bills":
            items = ["WITHDRAW PKMN", "DEPOSIT PKMN", "RELEASE PKMN", "CHANGE BOX", "SEE YA!"]
            return {"kind": "pc", "cursor": self.cursor, "selected": items[self.cursor], "items": items}
        if self.mode == "pc_withdraw_list":
            vis, sel = self._window(self._pc_box_rows(), page_size=3)
            return {
                "kind": "pc",
                "cursor": self.cursor,
                "selected": sel,
                "items": vis,
                "scroll_offset": self.scroll,
            }
        if self.mode == "pc_withdraw_sub":
            items = ["WITHDRAW", "STATS", "CANCEL"]
            return {"kind": "pc", "cursor": self.cursor, "selected": items[self.cursor], "items": items}
        if self.mode == "pc_deposit_sub":
            items = ["DEPOSIT", "STATS", "CANCEL"]
            return {"kind": "pc", "cursor": self.cursor, "selected": items[self.cursor], "items": items}
        if self.mode == "pc_box_list":
            vis, sel = self._window(self._box_select_rows(), page_size=4)
            return {
                "kind": "pc",
                "cursor": self.cursor,
                "selected": sel,
                "items": vis,
                "scroll_offset": self.scroll,
            }
        return None

    def state(self) -> dict[str, Any]:
        menu = self._menu_snapshot()
        if self.in_battle:
            control = "BATTLE"
        elif menu is not None:
            control = "MENU"
        elif self.mode == "dialogue" or self.screen_text:
            control = "DIALOGUE"
        else:
            control = "OVERWORLD"
        return {
            "rom": {"filename": self.rom_filename},
            "pokemon": {
                "in_battle": 1 if self.in_battle else 0,
                "menu_state": self.cursor,
                "list_scroll_offset": self.scroll,
                "party_count": len(self.party),
            },
            "status": {
                "map_id": 42 if self.at_mart else (41 if self.at_pc else 1),
                "map_name": "Viridian Mart" if self.at_mart else ("Viridian Pokecenter" if self.at_pc else "Viridian City"),
                "control": control,
                "screen_text": self.screen_text,
                "menu": menu,
                "party": [dict(m) for m in self.party],
                "bag": [dict(i) for i in self.bag if i["quantity"] > 0],
                "money": self.money,
                "battle": {"kind": "wild"} if self.in_battle else None,
                "pc_box": self.current_box,
            },
        }

    def sequence(self, _steps: list[dict[str, Any]]) -> None:
        return None

    def _advance_text_queue(self) -> None:
        if self.text_queue:
            next_mode, next_text = self.text_queue.pop(0)
            self.mode = next_mode
            self.screen_text = next_text
            self.cursor = 0
            self.scroll = 0
            return
        self.mode = "overworld"
        self.screen_text = None

    def press(self, button: str) -> None:
        self.presses.append(button)
        if self.mode == "overworld":
            if button == "START":
                self.mode = "start"
                self.cursor = 0
                self.screen_text = None
            elif button == "A":
                if self.at_mart:
                    self.mode = "dialogue"
                    self.screen_text = "Hi there! May I help you?"
                    self.text_queue = [("mart_top", None)]
                elif self.at_pc:
                    self.mode = "dialogue"
                    self.screen_text = "RED turned on the PC."
                    self.text_queue = [("pc_main", None)]
            return

        if self.mode == "dialogue":
            if button in {"A", "B"}:
                self._advance_text_queue()
            return

        if self.mode == "start":
            if button == "DOWN":
                self.cursor = (self.cursor + 1) % len(self.start_items)
            elif button == "UP":
                self.cursor = (self.cursor - 1) % len(self.start_items)
            elif button == "B":
                self.mode = "overworld"
                self.screen_text = None
            elif button == "A":
                chosen = self.start_items[self.cursor]
                if chosen == "ITEM":
                    self.mode = "bag"
                    self.cursor = 0
                    self.scroll = 0
                elif chosen == "POKéMON":
                    self.mode = "party"
                    self.cursor = 0
            return

        if self.mode == "bag":
            rows = self._bag_rows()
            if button in {"UP", "DOWN"}:
                self._move_list_cursor(button, len(rows))
            elif button == "B":
                self.mode = "start"
                self.cursor = 2
            elif button == "A":
                abs_idx = self.scroll + self.cursor
                live = [i for i in self.bag if i["quantity"] > 0]
                if abs_idx >= len(live):
                    self.mode = "start"
                    return
                self.pending_item = live[abs_idx]
                self.mode = "bag_use_sub"
                self.cursor = 0
            return

        if self.mode == "bag_use_sub":
            if button in {"UP", "DOWN"}:
                self.cursor = 1 - self.cursor
            elif button == "B":
                self.mode = "bag"
                self.cursor = 0
            elif button == "A" and self.cursor == 0 and self.pending_item is not None:
                name = self.pending_item["name"].upper()
                if self.use_item_no_effect:
                    self.mode = "dialogue"
                    self.screen_text = "It won't have any / effect."
                    self.text_queue = [("bag", None)]
                elif name.startswith("HM01") or name.startswith("TM"):
                    self.mode = "yes_no"
                    self.yes_no_context = "tm_teach"
                    self.cursor = 0
                    self.screen_text = "Booted up a HM! / It contained CUT! / Teach CUT to a #MON?"
                elif name == "REPEL":
                    self.pending_item["quantity"] -= 1
                    self.mode = "dialogue"
                    self.screen_text = "RED used REPEL!"
                    self.text_queue = [("bag", None)]
                else:
                    self.mode = "item_party"
                    self.cursor = 0
                    self.screen_text = "Use item on which #MON?"
            return

        if self.mode == "yes_no":
            if button in {"UP", "DOWN"}:
                self.cursor = 1 - self.cursor
            elif button == "B":
                self.mode = "bag" if self.yes_no_context == "tm_teach" else "overworld"
                self.screen_text = None
            elif button == "A":
                if self.yes_no_context == "tm_teach":
                    if self.cursor == 0:
                        self.mode = "item_party"
                        self.cursor = 0
                        self.screen_text = "Teach to which #MON?"
                    else:
                        self.mode = "bag"
                        self.screen_text = None
                elif self.yes_no_context == "mart_buy":
                    if self.cursor == 0 and self.mart_selected is not None:
                        item_name, price = self.mart_selected
                        self.money -= price * self.quantity
                        norm_target = item_name.replace("é", "e").replace("É", "E").upper()
                        existing = next(
                            (
                                i
                                for i in self.bag
                                if i["name"].replace("é", "e").replace("É", "E").upper() == norm_target
                            ),
                            None,
                        )
                        if existing:
                            existing["quantity"] += self.quantity
                        else:
                            self.bag.append({"id": 0x10, "name": item_name.title(), "quantity": self.quantity, "key_item": False})
                        self.mode = "dialogue"
                        self.screen_text = "Here you are! Thank you!"
                        self.text_queue = [("mart_buy", None)]
                    else:
                        self.mode = "mart_buy"
                        self.screen_text = None
                elif self.yes_no_context == "mart_sell":
                    if self.cursor == 0 and self.sell_selected is not None:
                        self.sell_selected["quantity"] -= self.quantity
                        self.money += 100 * self.quantity
                        self.mode = "dialogue"
                        self.screen_text = "Received money!"
                        self.text_queue = [("mart_sell_bag", None)]
                    else:
                        self.mode = "mart_sell_bag"
                        self.screen_text = None
                elif self.yes_no_context == "pc_change_box":
                    if self.cursor == 0:
                        self.mode = "pc_box_list"
                        self.cursor = 0
                        self.scroll = 0
                        self.screen_text = "Choose a #MON BOX."
                    else:
                        self.mode = "pc_bills"
                        self.screen_text = None
            return

        if self.mode == "item_party":
            if button == "DOWN" and self.cursor + 1 < len(self.party):
                self.cursor += 1
            elif button == "UP" and self.cursor > 0:
                self.cursor -= 1
            elif button == "B":
                self.mode = "bag"
                self.cursor = 0
                self.scroll = 0
                self.screen_text = None
            elif button == "A" and self.pending_item is not None:
                mon = self.party[self.cursor]
                name = self.pending_item["name"].upper()
                if name.startswith("HM01") or name.startswith("TM"):
                    if self.tm_outcome == "incompatible":
                        self.mode = "dialogue"
                        self.screen_text = f"{mon['nickname']} is not / compatible with / HM01."
                        self.text_queue = [("dialogue", "It can't learn / CUT."), ("item_party", None)]
                    elif self.tm_outcome == "forget":
                        self.mode = "forget_move_list"
                        self.cursor = 0
                        self.screen_text = f"{mon['nickname']} is / trying to learn / CUT! Delete a move?"
                    else:
                        mon["moves"].append({"slot": len(mon["moves"]) + 1, "name": "Cut", "pp": 30})
                        self.mode = "dialogue"
                        self.screen_text = f"{mon['nickname']} learned CUT!"
                        self.text_queue = [("bag", None)]
                else:
                    self.pending_item["quantity"] -= 1
                    mon["hp"] = min(mon["max_hp"], mon["hp"] + 20)
                    self.mode = "dialogue"
                    self.screen_text = f"{mon['nickname']} recovered by 20!"
                    self.text_queue = [("bag", None)]
            return

        if self.mode == "party":
            if button == "DOWN" and self.cursor + 1 < len(self.party):
                self.cursor += 1
            elif button == "UP" and self.cursor > 0:
                self.cursor -= 1
            elif button == "B":
                self.mode = "start"
                self.cursor = 1
            elif button == "A":
                self.party_selected_slot = self.cursor
                mon = self.party[self.cursor]
                field_moves = [
                    m["name"].upper()
                    for m in mon.get("moves", [])
                    if m["name"].upper() in {"CUT", "SURF", "STRENGTH", "FLASH", "FLY", "DIG", "TELEPORT", "SOFTBOILED"}
                ]
                self.party_submenu_items = field_moves + ["STATS", "SWITCH", "CANCEL"]
                self.mode = "party_sub"
                self.cursor = 0
            return

        if self.mode == "party_sub":
            if button == "DOWN" and self.cursor + 1 < len(self.party_submenu_items):
                self.cursor += 1
            elif button == "UP" and self.cursor > 0:
                self.cursor -= 1
            elif button == "B":
                self.mode = "party"
                self.cursor = self.party_selected_slot
            elif button == "A":
                chosen = self.party_submenu_items[self.cursor]
                if chosen == "SWITCH":
                    self.mode = "party_switch_target"
                    self.cursor = self.party_selected_slot
                elif chosen == "FLY":
                    if self.field_move_reject:
                        self.mode = "dialogue"
                        self.screen_text = self.field_move_reject
                        self.text_queue = [("overworld", None)]
                    else:
                        self.mode = "fly_map"
                        self.fly_idx = 0
                        self.screen_text = self.fly_towns[0]
                elif chosen == "SOFTBOILED":
                    if self.field_move_reject:
                        self.mode = "dialogue"
                        self.screen_text = self.field_move_reject
                        self.text_queue = [("party", None)]
                    else:
                        self.mode = "softboiled_target"
                        self.cursor = self.party_selected_slot
                        self.screen_text = "Use on which #MON?"
                elif chosen in {"CUT", "SURF", "STRENGTH", "FLASH", "DIG", "TELEPORT"}:
                    if self.field_move_reject:
                        self.mode = "dialogue"
                        self.screen_text = self.field_move_reject
                        self.text_queue = [("party", None)]
                    else:
                        self.mode = "dialogue"
                        self.screen_text = self.field_move_text or f"{self.party[self.party_selected_slot]['nickname']} hacked away with {chosen}!"
                        self.text_queue = [("overworld", None)]
                else:
                    self.mode = "party"
            return

        if self.mode == "softboiled_target":
            if button == "DOWN" and self.cursor + 1 < len(self.party):
                self.cursor += 1
            elif button == "UP" and self.cursor > 0:
                self.cursor -= 1
            elif button == "B":
                self.mode = "party"
                self.screen_text = None
            elif button == "A":
                donor = self.party[self.party_selected_slot]
                recip = self.party[self.cursor]
                transfer = max(1, donor["max_hp"] // 5)
                donor["hp"] -= transfer
                recip["hp"] = min(recip["max_hp"], recip["hp"] + transfer)
                self.mode = "dialogue"
                self.screen_text = f"{recip['nickname']} regained health!"
                self.text_queue = [("party", None)]
            return

        if self.mode == "party_switch_target":
            if button == "DOWN" and self.cursor + 1 < len(self.party):
                self.cursor += 1
            elif button == "UP" and self.cursor > 0:
                self.cursor -= 1
            elif button == "B":
                self.mode = "party"
            elif button == "A":
                a, b = self.party_selected_slot, self.cursor
                self.party[a], self.party[b] = self.party[b], self.party[a]
                self.mode = "party"
            return

        if self.mode == "fly_map":
            if button == "DOWN":
                self.fly_idx = (self.fly_idx + 1) % len(self.fly_towns)
                self.screen_text = self.fly_towns[self.fly_idx]
            elif button == "UP":
                self.fly_idx = (self.fly_idx - 1) % len(self.fly_towns)
                self.screen_text = self.fly_towns[self.fly_idx]
            elif button == "B":
                self.mode = "overworld"
                self.screen_text = None
            elif button == "A":
                self.mode = "overworld"
                self.screen_text = None
            return

        if self.mode == "mart_top":
            if button == "DOWN":
                self.cursor = (self.cursor + 1) % 3
            elif button == "UP":
                self.cursor = (self.cursor - 1) % 3
            elif button == "B":
                self.mode = "overworld"
                self.screen_text = None
            elif button == "A":
                if self.cursor == 0:
                    self.mode = "mart_buy"
                    self.cursor = 0
                    self.scroll = 0
                elif self.cursor == 1:
                    self.mode = "mart_sell_bag"
                    self.cursor = 0
                    self.scroll = 0
                else:
                    self.mode = "overworld"
            return

        if self.mode == "mart_buy":
            rows = self._mart_rows()
            if button in {"UP", "DOWN"}:
                self._move_list_cursor(button, len(rows))
            elif button == "B":
                self.mode = "mart_top"
                self.cursor = 0
                self.scroll = 0
            elif button == "A":
                abs_idx = self.scroll + self.cursor
                if abs_idx >= len(self.mart_stock):
                    self.mode = "mart_top"
                    return
                self.mart_selected = self.mart_stock[abs_idx]
                self.quantity = 1
                self.mode = "mart_buy_qty"
            return

        if self.mode in {"mart_buy_qty", "mart_sell_qty"}:
            if button == "UP":
                self.quantity = 1 if self.quantity >= 99 else self.quantity + 1
            elif button == "DOWN":
                self.quantity = 99 if self.quantity <= 1 else self.quantity - 1
            elif button == "B":
                self.mode = "mart_buy" if self.mode == "mart_buy_qty" else "mart_sell_bag"
            elif button == "A":
                self.mode = "yes_no"
                self.cursor = 0
                if self.mart_selected and self.yes_no_context != "mart_sell" and self.sell_selected is None:
                    self.yes_no_context = "mart_buy"
                    self.screen_text = f"That will be ¥{self.mart_selected[1] * self.quantity}. OK?"
                else:
                    self.yes_no_context = "mart_sell"
                    self.screen_text = f"I can pay you ¥{100 * self.quantity}. OK?"
            return

        if self.mode == "mart_sell_bag":
            rows = self._bag_rows()
            if button in {"UP", "DOWN"}:
                self._move_list_cursor(button, len(rows))
            elif button == "B":
                self.mode = "mart_top"
                self.cursor = 1
                self.scroll = 0
            elif button == "A":
                abs_idx = self.scroll + self.cursor
                live = [i for i in self.bag if i["quantity"] > 0]
                if abs_idx >= len(live):
                    self.mode = "mart_top"
                    return
                self.sell_selected = live[abs_idx]
                self.mart_selected = None
                self.quantity = 1
                self.mode = "mart_sell_qty"
            return

        if self.mode == "pc_main":
            if button == "DOWN":
                self.cursor = (self.cursor + 1) % 4
            elif button == "UP":
                self.cursor = (self.cursor - 1) % 4
            elif button == "B":
                self.mode = "overworld"
            elif button == "A" and self.cursor == 0:
                self.mode = "dialogue"
                self.screen_text = "Accessed Someone's PC."
                self.text_queue = [("pc_bills", None)]
            return

        if self.mode == "pc_bills":
            if button == "DOWN":
                self.cursor = (self.cursor + 1) % 5
            elif button == "UP":
                self.cursor = (self.cursor - 1) % 5
            elif button == "B":
                self.mode = "pc_main"
                self.cursor = 0
            elif button == "A":
                if self.cursor == 0:
                    if not self.pc_box:
                        self.mode = "dialogue"
                        self.screen_text = "There's nothing here!"
                        self.text_queue = [("pc_bills", None)]
                    else:
                        self.mode = "pc_withdraw_list"
                        self.cursor = 0
                        self.scroll = 0
                elif self.cursor == 1:
                    if self.pc_box_full_immediate:
                        self.mode = "dialogue"
                        self.screen_text = "The #MON BOX is full! / Can't deposit any more!"
                        self.text_queue = [("pc_bills", None)]
                    else:
                        self.mode = "pc_deposit_party"
                        self.cursor = 0
                elif self.cursor == 3:
                    self.mode = "yes_no"
                    self.yes_no_context = "pc_change_box"
                    self.cursor = 0
                    self.screen_text = "When you change a #MON BOX, / data will be saved. Is that okay?"
                elif self.cursor == 4:
                    self.mode = "pc_main"
            return

        if self.mode == "pc_withdraw_list":
            rows = self._pc_box_rows()
            if button in {"UP", "DOWN"}:
                self._move_list_cursor(button, len(rows))
            elif button == "B":
                self.mode = "pc_bills"
                self.cursor = 0
                self.scroll = 0
            elif button == "A":
                abs_idx = self.scroll + self.cursor
                if abs_idx >= len(self.pc_box):
                    self.mode = "pc_bills"
                    return
                self.pc_selected_idx = abs_idx
                self.mode = "pc_withdraw_sub"
                self.cursor = 0
            return

        if self.mode == "pc_withdraw_sub":
            if button == "DOWN":
                self.cursor = (self.cursor + 1) % 3
            elif button == "UP":
                self.cursor = (self.cursor - 1) % 3
            elif button == "B":
                self.mode = "pc_withdraw_list"
            elif button == "A" and self.cursor == 0:
                mon_label = self.pc_box.pop(self.pc_selected_idx)
                species = mon_label.split()[0].title()
                self.party.append(
                    {"slot": len(self.party) + 1, "species": species, "nickname": species.upper(), "level": 5, "hp": 18, "max_hp": 18, "moves": []}
                )
                self.mode = "dialogue"
                self.screen_text = f"Got {species.upper()} out of BOX {self.current_box}!"
                self.text_queue = [("pc_bills", None)]
            return

        if self.mode == "pc_deposit_party":
            if button == "DOWN" and self.cursor + 1 < len(self.party):
                self.cursor += 1
            elif button == "UP" and self.cursor > 0:
                self.cursor -= 1
            elif button == "B":
                self.mode = "pc_bills"
            elif button == "A":
                self.pc_selected_idx = self.cursor
                self.mode = "pc_deposit_sub"
                self.cursor = 0
            return

        if self.mode == "pc_deposit_sub":
            if button == "DOWN":
                self.cursor = (self.cursor + 1) % 3
            elif button == "UP":
                self.cursor = (self.cursor - 1) % 3
            elif button == "B":
                self.mode = "pc_deposit_party"
            elif button == "A" and self.cursor == 0:
                if self.pc_box_full:
                    self.mode = "dialogue"
                    self.screen_text = "The BOX is full! Can't deposit!"
                    self.text_queue = [("pc_bills", None)]
                else:
                    mon = self.party.pop(self.pc_selected_idx)
                    self.pc_box.append(f"{mon['nickname']} Lv{mon['level']}")
                    self.mode = "dialogue"
                    self.screen_text = f"{mon['nickname']} was stored in BOX {self.current_box}!"
                    self.text_queue = [("pc_bills", None)]
            return

        if self.mode == "pc_box_list":
            rows = self._box_select_rows()
            if button in {"UP", "DOWN"}:
                self._move_list_cursor(button, len(rows), page_size=4)
            elif button == "B":
                self.mode = "pc_bills"
            elif button == "A":
                self.current_box = self.scroll + self.cursor + 1
                self.mode = "dialogue"
                self.screen_text = f"Switched to BOX {self.current_box}!"
                self.text_queue = [("pc_bills", None)]


def _make_ctrl(
    sim: _FakeMenuSim, journal: FactualJournal | None = None
) -> MenuActionController:
    return MenuActionController(
        MenuActionEnv(
            state=sim.state,
            status=lambda: sim.state()["status"],
            press=sim.press,
            sequence=sim.sequence,
            should_stop=lambda: False,
            on_screen_observed=(
                (lambda status, pokemon: journal.observe(status, pokemon, turn=1))
                if journal is not None
                else None
            ),
        )
    )


def test_use_item_potion_heals_target_and_backs_out() -> None:
    sim = _FakeMenuSim()
    res = _make_ctrl(sim).tool_use_item("Potion", target_slot=1)
    assert res["ok"] is True
    assert res["item"] == "Potion"
    assert res["target_slot"] == 1
    assert res["bag_qty_before"] == 3
    assert res["bag_qty_after"] == 2
    assert res["control"] == "OVERWORLD"
    assert sim.party[0]["hp"] == 30


def test_use_item_omitted_target_slot_backs_out_cleanly() -> None:
    sim = _FakeMenuSim()
    res = _make_ctrl(sim).tool_use_item("Potion")
    assert res["ok"] is False
    assert "target_slot is required" in res["error"]
    assert res["bag_qty_before"] == 3
    assert res["bag_qty_after"] == 3
    assert res["control"] == "OVERWORLD"


def test_use_item_hm01_happy_path_and_incompatible_with_wrapped_text() -> None:
    sim_ok = _FakeMenuSim(tm_outcome="learn")
    res_ok = _make_ctrl(sim_ok).tool_use_item("hm01", target_slot=2)
    assert res_ok["ok"] is True
    assert res_ok["control"] == "OVERWORLD"
    assert "learned CUT" in (res_ok["screen_text"] or "")

    journal = FactualJournal()
    sim_bad = _FakeMenuSim(tm_outcome="incompatible")
    res_bad = _make_ctrl(sim_bad, journal=journal).tool_use_item("HM01", target_slot=1)
    assert res_bad["ok"] is False
    assert res_bad["incompatible"] is True
    assert "not / compatible" in (res_bad["screen_text"] or "")
    assert res_bad["control"] == "OVERWORLD"
    assert any(e["kind"] == "tm_incompat" for e in journal.entries)


def test_use_item_four_move_forget_prompt_stops_immediately_with_zero_deletions() -> None:
    sim = _FakeMenuSim(tm_outcome="forget")
    res = _make_ctrl(sim).tool_use_item("HM01", target_slot=2)
    assert res["ok"] is False
    assert res["needs_move_choice"] is True
    assert "trying to learn" in (res["screen_text"] or "")
    assert res["menu"] is not None
    assert res["menu"]["kind"] == "move_list"
    assert sim.mode == "forget_move_list"


def test_use_item_no_effect_and_upfront_guards_zero_presses() -> None:
    sim_no_eff = _FakeMenuSim(use_item_no_effect=True)
    res_no_eff = _make_ctrl(sim_no_eff).tool_use_item("Potion", target_slot=1)
    assert res_no_eff["ok"] is False
    assert "won't have any / effect" in (res_no_eff["screen_text"] or "")
    assert res_no_eff["control"] == "OVERWORLD"

    for sim, kwargs in (
        (_FakeMenuSim(rom_filename="pokefirered.gba"), {"item_name": "Potion", "target_slot": 1}),
        (_FakeMenuSim(in_battle=True), {"item_name": "Potion", "target_slot": 1}),
        (_FakeMenuSim(control="DIALOGUE"), {"item_name": "Potion", "target_slot": 1}),
        (_FakeMenuSim(), {"item_name": "Master Ball", "target_slot": 1}),
        (_FakeMenuSim(), {"item_name": "Potion", "target_slot": 5}),
    ):
        res = _make_ctrl(sim).tool_use_item(**kwargs)
        assert res["ok"] is False
        assert sim.presses == []


def test_party_action_switch_swaps_slots_and_backs_out() -> None:
    sim = _FakeMenuSim()
    res = _make_ctrl(sim).tool_party_action("switch", slot=1, second_slot=2)
    assert res["ok"] is True
    assert res["action"] == "switch"
    assert res["party_order_after"] == ["Bulbasaur", "Charmander"]
    assert res["control"] == "OVERWORLD"


def test_party_action_field_move_cut_and_upfront_guards() -> None:
    sim = _FakeMenuSim()
    res = _make_ctrl(sim).tool_party_action("field_move", slot=2)
    assert res["ok"] is True
    assert res["move"] == "CUT"
    assert "hacked away with CUT" in (res["screen_text"] or "")
    assert res["control"] == "OVERWORLD"

    sim_none = _FakeMenuSim()
    res_none = _make_ctrl(sim_none).tool_party_action("field_move", slot=1)
    assert res_none["ok"] is False
    assert "no field moves" in res_none["error"]
    assert sim_none.presses == []

    multi_party = [
        {
            "slot": 1,
            "species": "Charizard",
            "nickname": "CHARIZARD",
            "level": 36,
            "hp": 90,
            "max_hp": 90,
            "moves": [
                {"slot": 1, "name": "Cut", "pp": 30},
                {"slot": 2, "name": "Fly", "pp": 15},
            ],
        }
    ]
    sim_ambig = _FakeMenuSim(party=multi_party)
    res_ambig = _make_ctrl(sim_ambig).tool_party_action("field_move", slot=1)
    assert res_ambig["ok"] is False
    assert "multiple field moves" in res_ambig["error"]
    assert "CUT" in res_ambig["error"] and "FLY" in res_ambig["error"]
    assert sim_ambig.presses == []


def test_party_action_fly_valid_vs_missing_destination() -> None:
    fly_party = [
        {
            "slot": 1,
            "species": "Pidgeotto",
            "nickname": "PIDGEOTTO",
            "level": 20,
            "hp": 50,
            "max_hp": 50,
            "moves": [{"slot": 1, "name": "Fly", "pp": 15}],
        }
    ]
    sim_ok = _FakeMenuSim(party=fly_party)
    res_ok = _make_ctrl(sim_ok).tool_party_action(
        "field_move", slot=1, move_name="FLY", fly_destination="Pewter City"
    )
    assert res_ok["ok"] is True
    assert res_ok["move"] == "FLY"
    assert res_ok["control"] == "OVERWORLD"
    assert sim_ok.fly_idx == 2

    sim_missing = _FakeMenuSim(party=fly_party)
    res_missing = _make_ctrl(sim_missing).tool_party_action(
        "field_move", slot=1, move_name="FLY", fly_destination="Cinnabar Island"
    )
    assert res_missing["ok"] is False
    assert "not found" in res_missing["error"]
    assert res_missing["control"] == "OVERWORLD"

    sim_omitted = _FakeMenuSim(party=fly_party)
    res_omitted = _make_ctrl(sim_omitted).tool_party_action(
        "field_move", slot=1, move_name="FLY"
    )
    assert res_omitted["ok"] is False
    assert "fly_destination is required" in res_omitted["error"]
    assert res_omitted["screen_text"] == "PALLET TOWN"
    assert res_omitted["control"] == "OVERWORLD"


def test_shop_list_scrolls_full_stock_and_updates_factual_journal() -> None:
    journal = FactualJournal()
    sim = _FakeMenuSim(at_mart=True)
    res = _make_ctrl(sim, journal=journal).tool_shop("list")
    assert res["ok"] is True
    assert res["action"] == "list"
    assert res["stock"] == [
        {"name": "POKE BALL", "price": 200},
        {"name": "POTION", "price": 300},
        {"name": "ANTIDOTE", "price": 100},
        {"name": "PARLYZ HEAL", "price": 200},
        {"name": "BURN HEAL", "price": 250},
        {"name": "REPEL", "price": 350},
    ]
    assert sim.mode == "mart_top"
    mart_entries = [e for e in journal.entries if e["kind"] == "mart"]
    assert len(mart_entries) == 1
    assert any("REPEL" in item for item in mart_entries[0]["items"])


def test_shop_buy_quantity_picker_unaffordable_bailout_and_sell() -> None:
    sim_buy = _FakeMenuSim(at_mart=True, money=2000)
    res_buy = _make_ctrl(sim_buy).tool_shop("buy", item_name="Poke Ball", quantity=3)
    assert res_buy["ok"] is True
    assert res_buy["quantity"] == 3
    assert res_buy["money_before"] == 2000
    assert res_buy["money_after"] == 1400
    assert res_buy["bag_qty_before"] == 5
    assert res_buy["bag_qty_after"] == 8

    sim_poor = _FakeMenuSim(at_mart=True, money=350)
    res_poor = _make_ctrl(sim_poor).tool_shop("buy", item_name="Potion", quantity=2)
    assert res_poor["ok"] is False
    assert "not enough money" in res_poor["error"]
    assert res_poor["money_before"] == 350
    assert res_poor["money_after"] == 350
    assert sim_poor.mode == "mart_top"

    sim_sell = _FakeMenuSim(at_mart=True, money=500)
    res_sell = _make_ctrl(sim_sell).tool_shop("sell", item_name="Potion", quantity=2)
    assert res_sell["ok"] is True
    assert res_sell["quantity"] == 2
    assert res_sell["money_before"] == 500
    assert res_sell["money_after"] == 700
    assert res_sell["bag_qty_before"] == 3
    assert res_sell["bag_qty_after"] == 1

    sim_short = _FakeMenuSim(at_mart=True)
    res_short = _make_ctrl(sim_short).tool_shop("sell", item_name="Potion", quantity=9)
    assert res_short["ok"] is False
    assert sim_short.presses == []

    sim_no_mart = _FakeMenuSim(at_mart=False)
    res_no_mart = _make_ctrl(sim_no_mart).tool_shop("list")
    assert res_no_mart["ok"] is False
    assert sim_no_mart.presses == ["A"]


def test_pc_pokemon_list_empty_and_duplicate_species_plus_journal() -> None:
    sim_empty = _FakeMenuSim(at_pc=True, pc_box=[])
    res_empty = _make_ctrl(sim_empty).tool_pc_pokemon("list")
    assert res_empty["ok"] is True
    assert res_empty["pokemon"] == []
    assert res_empty["empty"] is True
    assert sim_empty.mode == "pc_bills"

    journal = FactualJournal()
    box_mons = ["PIDGEY Lv5", "PIDGEY Lv5", "RATTATA Lv4", "ZUBAT Lv8"]
    sim_dups = _FakeMenuSim(at_pc=True, pc_box=box_mons)
    res_dups = _make_ctrl(sim_dups, journal=journal).tool_pc_pokemon("list")
    assert res_dups["ok"] is True
    assert res_dups["empty"] is False
    assert res_dups["pokemon"] == box_mons
    assert sim_dups.mode == "pc_bills"
    assert any(e["kind"] == "pc_box" for e in journal.entries)


def test_pc_pokemon_withdraw_deposit_change_box_and_guards() -> None:
    sim_wd = _FakeMenuSim(at_pc=True, pc_box=["PIDGEY Lv5", "ODDISH Lv12"])
    res_wd = _make_ctrl(sim_wd).tool_pc_pokemon("withdraw", slot=2)
    assert res_wd["ok"] is True
    assert res_wd["party_count_before"] == 2
    assert res_wd["party_count_after"] == 3

    full_party = [
        {"slot": i, "species": f"Mon{i}", "nickname": f"MON{i}", "level": 5, "hp": 20, "max_hp": 20, "moves": []}
        for i in range(1, 7)
    ]
    sim_full = _FakeMenuSim(at_pc=True, party=full_party, pc_box=["PIDGEY Lv5"])
    res_full = _make_ctrl(sim_full).tool_pc_pokemon("withdraw", slot=1)
    assert res_full["ok"] is False
    assert "full" in res_full["error"]
    assert sim_full.presses == []

    sim_dep = _FakeMenuSim(at_pc=True, pc_box=[])
    res_dep = _make_ctrl(sim_dep).tool_pc_pokemon("deposit", slot=2)
    assert res_dep["ok"] is True
    assert res_dep["party_count_before"] == 2
    assert res_dep["party_count_after"] == 1
    assert sim_dep.pc_box == ["BULBASAUR Lv10"]

    sim_last = _FakeMenuSim(at_pc=True, party=[full_party[0]])
    res_last = _make_ctrl(sim_last).tool_pc_pokemon("deposit", slot=1)
    assert res_last["ok"] is False
    assert "last Pokemon" in res_last["error"]
    assert sim_last.presses == []

    sim_box_full = _FakeMenuSim(at_pc=True, pc_box_full=True)
    res_box_full = _make_ctrl(sim_box_full).tool_pc_pokemon("deposit", slot=2)
    assert res_box_full["ok"] is False
    assert "full" in res_box_full["error"].lower()
    assert res_box_full["party_count_after"] == 2

    sim_cb = _FakeMenuSim(at_pc=True)
    res_cb = _make_ctrl(sim_cb).tool_pc_pokemon("change_box", box=6)
    assert res_cb["ok"] is True
    assert res_cb["box"] == 6
    assert sim_cb.current_box == 6

    sim_bad_box = _FakeMenuSim(at_pc=True)
    res_bad_box = _make_ctrl(sim_bad_box).tool_pc_pokemon("change_box", box=13)
    assert res_bad_box["ok"] is False
    assert sim_bad_box.presses == []


def test_registry_presets_manifest_text_recovery_and_same_turn_memory() -> None:
    menu_tool_names = {"use_item", "party_action", "shop", "pc_pokemon"}
    assert menu_tool_names <= SEMANTIC_TOOL_NAMES
    assert menu_tool_names <= set(tool_names(EVAL_SEMANTIC_TOOLS))

    eval_cfg = HarnessConfig.eval_preset()
    eval_no_sem_cfg = HarnessConfig.eval_preset(semantic_actions=False)
    stream_cfg = HarnessConfig.stream_preset()

    assert menu_tool_names <= set(tool_names(tool_schemas_for_config(eval_cfg)))
    assert tool_schemas_for_config(eval_cfg) == EVAL_TOOLS
    assert menu_tool_names.isdisjoint(set(tool_names(tool_schemas_for_config(eval_no_sem_cfg))))
    assert menu_tool_names.isdisjoint(set(tool_names(tool_schemas_for_config(stream_cfg))))
    assert tool_schemas_for_config(stream_cfg) == TOOLS

    for name in menu_tool_names:
        assert name in EVAL_SYSTEM_PROMPT
        assert name not in EVAL_SYSTEM_PROMPT_BASE
        assert name not in system_prompt_for_config(stream_cfg)

    m_on = build_run_manifest(eval_cfg, resolved_model="test/model")
    m_off = build_run_manifest(eval_no_sem_cfg, resolved_model="test/model")
    assert m_on["tool_schemas_sha256"] != m_off["tool_schemas_sha256"]
    assert m_on["system_prompt_sha256"] != m_off["system_prompt_sha256"]
    assert m_on["comparability_hash"] != m_off["comparability_hash"]

    assert parse_text_tool_call('use_item(target_slot=2, item_name="POTION")') == (
        "use_item",
        {"target_slot": 2, "item_name": "POTION"},
    )
    assert parse_text_tool_call('party_action(slot=1, action="field_move", move_name="CUT")') == (
        "party_action",
        {"slot": 1, "action": "field_move", "move_name": "CUT"},
    )
    assert parse_text_tool_call('shop(quantity=3, item_name="POKE BALL", action="buy")') == (
        "shop",
        {"quantity": 3, "item_name": "POKE BALL", "action": "buy"},
    )
    assert parse_text_tool_call('pc_pokemon(box=2, action="change_box")') == (
        "pc_pokemon",
        {"box": 2, "action": "change_box"},
    )

    with patch("harness.runtime.loop.LLMClient") as mock_llm_cls, patch(
        "harness.runtime.loop.provider_from_env"
    ):
        stream_runner = PokemonRunner(config=stream_cfg)
        runner = PokemonRunner(config=eval_cfg)

    for forbidden_name in menu_tool_names:
        assert "unknown tool" in stream_runner._tools.dispatch_tool(forbidden_name, {})["error"]

    cases = [
        (
            _FakeMenuSim(),
            "use_item",
            {"item_name": "Potion", "target_slot": 1},
            "Heal Charmander",
        ),
        (
            _FakeMenuSim(),
            "party_action",
            {"action": "switch", "slot": 1, "second_slot": 2},
            "Lead with Bulbasaur",
        ),
        (
            _FakeMenuSim(at_mart=True),
            "shop",
            {"action": "list"},
            "Check Mart prices",
        ),
        (
            _FakeMenuSim(at_pc=True, pc_box=["PIDGEY Lv5"]),
            "pc_pokemon",
            {"action": "list"},
            "Check PC Box 1",
        ),
    ]
    for sim_case, tool_name, tool_args, plan_text in cases:
        paired_calls = [
            SimpleNamespace(
                id="call_mem",
                function=SimpleNamespace(
                    name="update_memory",
                    arguments=json.dumps({"plan": plan_text}),
                ),
            ),
            SimpleNamespace(
                id="call_game",
                function=SimpleNamespace(
                    name=tool_name,
                    arguments=json.dumps(tool_args),
                ),
            ),
        ]
        mock_llm_cls.return_value.chat.return_value = LLMResponse(
            content="",
            reasoning=None,
            model="test-model",
            provider="test",
            usage={"prompt_tokens": 20, "completion_tokens": 12},
            latency_ms=4.0,
            cost_usd=0.001,
            attempts=1,
            finish_reason="tool_calls",
            raw_response=SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=paired_calls))]
            ),
        )
        emitted: list[tuple[str, dict[str, Any]]] = []
        with (
            patch.object(runner, "state", side_effect=sim_case.state),
            patch.object(runner, "press", side_effect=sim_case.press),
            patch.object(runner, "sequence", side_effect=sim_case.sequence),
            patch.object(runner, "screenshot_bytes", return_value=b"png"),
            patch.object(runner, "take_steering", return_value=[]),
            patch.object(runner, "emit", side_effect=lambda t, p: emitted.append((t, p))),
            patch.object(runner, "_write_overlay_status"),
        ):
            counted = runner._play_one_turn()

        assert counted is True
        assert runner._plan == plan_text
        actions = next(p for t, p in emitted if t == "actions")["tool_calls"]
        assert [a["tool"] for a in actions] == ["update_memory", tool_name]
        assert actions[1]["result"]["ok"] is True

    assert any(e["kind"] == "mart" for e in runner._factual_journal.entries)
    assert any(e["kind"] == "pc_box" for e in runner._factual_journal.entries)


def _encode_gen1_text(text: str) -> list[int]:
    out: list[int] = []
    for ch in text:
        if ch == " ":
            out.append(0x7F)
        elif "A" <= ch <= "Z":
            out.append(0x80 + (ord(ch) - ord("A")))
        elif "0" <= ch <= "9":
            out.append(0xF6 + (ord(ch) - ord("0")))
        else:
            out.append(0x7F)
    return out


def _make_fly_town_map_tiles(header_text: str, start_col: int = 3) -> list[int]:
    tiles = [0x01] * TILEMAP_SIZE
    for col in range(TILEMAP_WIDTH):
        tiles[col] = 0x7F
    encoded = _encode_gen1_text(header_text)
    for offset, byte in enumerate(encoded):
        if start_col + offset < TILEMAP_WIDTH:
            tiles[start_col + offset] = byte
    return tiles


def test_regression_1_fly_town_map_unframed_row0_decoder_and_controller() -> None:
    pokemon = {"in_battle": 0, "font_loaded": 1, "window_y": 0x90}
    pewter_tiles = _make_fly_town_map_tiles("PEWTER CITY", start_col=3)
    assert fly_map_destination(pewter_tiles, pokemon) == "PEWTER CITY"
    menu = decode_menu_state(pewter_tiles, pokemon)
    assert menu == {
        "kind": "fly_map",
        "cursor": 0,
        "selected": "PEWTER CITY",
        "items": ["PEWTER CITY"],
    }
    assert decode_tilemap(pewter_tiles, pokemon) == "PEWTER CITY"
    assert classify_control(pokemon, {}, pewter_tiles) == "MENU"

    prefixed_tiles = _make_fly_town_map_tiles("TO CERULEAN CITY", start_col=1)
    assert fly_map_destination(prefixed_tiles, pokemon) == "CERULEAN CITY"

    overworld_tiles = [0x05] * TILEMAP_SIZE
    assert fly_map_destination(overworld_tiles, {"in_battle": 0, "font_loaded": 0, "window_y": 0x90}) is None
    assert decode_menu_state(overworld_tiles, {"in_battle": 0, "font_loaded": 0, "window_y": 0x90}) is None

    fly_party = [
        {
            "slot": 1,
            "species": "Pidgeotto",
            "nickname": "PIDGEOTTO",
            "level": 20,
            "hp": 50,
            "max_hp": 50,
            "moves": [{"slot": 1, "name": "Fly", "pp": 15}],
        }
    ]

    class _TilemapFlySim(_FakeMenuSim):
        def state(self) -> dict[str, Any]:
            snap = super().state()
            if self.mode == "fly_map":
                town = self.fly_towns[self.fly_idx]
                tiles = _make_fly_town_map_tiles(town, start_col=3)
                pk = {"in_battle": 0, "font_loaded": 1, "window_y": 0x90}
                snap["pokemon"].update(pk)
                snap["status"]["menu"] = decode_menu_state(tiles, pk)
                snap["status"]["screen_text"] = decode_tilemap(tiles, pk)
                snap["status"]["control"] = classify_control(pk, snap["status"], tiles)
            return snap

    sim = _TilemapFlySim(party=fly_party)
    res = _make_ctrl(sim).tool_party_action(
        "field_move", slot=1, move_name="FLY", fly_destination="Pewter City"
    )
    assert res["ok"] is True
    assert res["move"] == "FLY"
    assert res["screen_text"] == "PEWTER CITY"
    assert sim.fly_idx == 2


def test_regression_2_softboiled_requires_second_slot_and_transfers_hp() -> None:
    soft_party = [
        {
            "slot": 1,
            "species": "Chansey",
            "nickname": "CHANSEY",
            "level": 30,
            "hp": 100,
            "max_hp": 100,
            "moves": [{"slot": 1, "name": "Softboiled", "pp": 10}],
        },
        {
            "slot": 2,
            "species": "Pikachu",
            "nickname": "PIKACHU",
            "level": 20,
            "hp": 10,
            "max_hp": 40,
            "moves": [{"slot": 1, "name": "Thunderbolt", "pp": 15}],
        },
    ]
    sim_missing = _FakeMenuSim(party=soft_party)
    res_missing = _make_ctrl(sim_missing).tool_party_action(
        "field_move", slot=1, move_name="SOFTBOILED"
    )
    assert res_missing["ok"] is False
    assert "second_slot is required" in res_missing["error"]
    assert sim_missing.presses == []

    sim_ok = _FakeMenuSim(party=soft_party)
    res_ok = _make_ctrl(sim_ok).tool_party_action(
        "field_move", slot=1, second_slot=2, move_name="SOFTBOILED"
    )
    assert res_ok["ok"] is True
    assert res_ok["move"] == "SOFTBOILED"
    assert res_ok["second_slot"] == 2
    assert res_ok["control"] == "OVERWORLD"
    assert sim_ok.party[0]["hp"] == 80
    assert sim_ok.party[1]["hp"] == 30


def test_regression_3_followup_shop_list_and_buy_after_scrolled_purchase() -> None:
    class _StickyScrollMartSim(_FakeMenuSim):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self._saved_mart_scroll = 0
            self._saved_mart_cursor = 0

        def press(self, button: str) -> None:
            if self.mode == "mart_buy" and button == "A":
                self._saved_mart_scroll = self.scroll
                self._saved_mart_cursor = self.cursor
            super().press(button)
            if self.mode == "mart_buy" and self.screen_text is None and button in {"A", "B"}:
                if self._saved_mart_scroll > 0 and self.scroll == 0 and self.cursor == 0:
                    self.scroll = self._saved_mart_scroll
                    self.cursor = self._saved_mart_cursor
                    self._saved_mart_scroll = 0
                    self._saved_mart_cursor = 0

    sim = _StickyScrollMartSim(at_mart=True, money=3000)
    ctrl = _make_ctrl(sim)

    res_buy_last = ctrl.tool_shop("buy", item_name="REPEL", quantity=1)
    assert res_buy_last["ok"] is True
    assert sim.mode == "mart_buy"
    assert sim.scroll > 0

    res_list = ctrl.tool_shop("list")
    assert res_list["ok"] is True
    assert [entry["name"] for entry in res_list["stock"]] == [
        "POKE BALL",
        "POTION",
        "ANTIDOTE",
        "PARLYZ HEAL",
        "BURN HEAL",
        "REPEL",
    ]

    res_buy_last_again = ctrl.tool_shop("buy", item_name="REPEL", quantity=1)
    assert res_buy_last_again["ok"] is True
    assert sim.scroll > 0

    res_buy_first = ctrl.tool_shop("buy", item_name="POKE BALL", quantity=1)
    assert res_buy_first["ok"] is True
    assert res_buy_first["item"] == "POKE BALL"
    assert res_buy_first["bag_qty_after"] == res_buy_first["bag_qty_before"] + 1


def test_regression_4_pc_change_box_commits_durable_memory() -> None:
    cfg = HarnessConfig.stream_preset(semantic_actions=True, durable_memory=True)
    sim = _FakeMenuSim(at_pc=True)
    with patch("harness.runtime.loop.LLMClient"), patch("harness.runtime.loop.provider_from_env"):
        runner = PokemonRunner(config=cfg)

    with (
        patch.object(runner, "state", side_effect=sim.state),
        patch.object(runner, "press", side_effect=sim.press),
        patch.object(runner, "sequence", side_effect=sim.sequence),
        patch.object(runner, "_commit_durable_memory") as mock_commit,
    ):
        res_list = runner._tool_pc_pokemon("list")
        assert res_list["ok"] is True
        assert mock_commit.call_count == 0

        res_bad = runner._tool_pc_pokemon("change_box", box=99)
        assert res_bad["ok"] is False
        assert mock_commit.call_count == 0

        res_ok = runner._tool_pc_pokemon("change_box", box=4)
        assert res_ok["ok"] is True
        assert mock_commit.call_count == 1


def test_regression_5_rejected_cut_and_teleport_return_ok_false() -> None:
    sim_cut = _FakeMenuSim(field_move_reject="There isn't anything / to CUT!")
    res_cut = _make_ctrl(sim_cut).tool_party_action("field_move", slot=2, move_name="CUT")
    assert res_cut["ok"] is False
    assert "anything" in res_cut["error"]
    assert res_cut["control"] == "OVERWORLD"

    tp_party = [
        {
            "slot": 1,
            "species": "Abra",
            "nickname": "ABRA",
            "level": 12,
            "hp": 25,
            "max_hp": 25,
            "moves": [{"slot": 1, "name": "Teleport", "pp": 20}],
        }
    ]
    sim_tp = _FakeMenuSim(
        party=tp_party,
        field_move_reject="You can't use / TELEPORT now.",
    )
    res_tp = _make_ctrl(sim_tp).tool_party_action("field_move", slot=1, move_name="TELEPORT")
    assert res_tp["ok"] is False
    assert "TELEPORT" in res_tp["error"]
    assert res_tp["control"] == "OVERWORLD"


def test_regression_6_pc_box_num_read_and_journal_attributes_box_6_not_box_1() -> None:
    syms = SymbolMap(labels={"wCurrentBoxNum": 0xD5A0})
    assert read_pc_box_num(syms, lambda _a: 0x05) == 6
    assert read_pc_box_num(syms, lambda _a: 0x85) == 6

    journal = FactualJournal()

    class _NoStatusPcBoxSim(_FakeMenuSim):
        def state(self) -> dict[str, Any]:
            snap = super().state()
            snap["status"].pop("pc_box", None)
            snap["pokemon"]["current_box_num"] = (self.current_box - 1) | 0x80
            return snap

    sim = _NoStatusPcBoxSim(at_pc=True, pc_box=["ODDISH Lv12", "BELLSPROUT Lv13"])
    ctrl = _make_ctrl(sim, journal=journal)

    res_cb = ctrl.tool_pc_pokemon("change_box", box=6)
    assert res_cb["ok"] is True
    assert sim.current_box == 6

    res_list = ctrl.tool_pc_pokemon("list")
    assert res_list["ok"] is True
    pc_entries = [e for e in journal.entries if e["kind"] == "pc_box"]
    assert len(pc_entries) == 1
    assert pc_entries[0]["box_num"] == 6
    assert pc_entries[0]["text"].startswith("PC Box 6 checked:")

    journal2 = FactualJournal()
    journal2.observe(
        {
            "game_started": True,
            "control": "MENU",
            "screen_text": "BOX No. 6",
            "menu": {"kind": "pc", "cursor": 0, "selected": "WITHDRAW PKMN", "items": ["WITHDRAW PKMN", "DEPOSIT PKMN", "CHANGE BOX"]},
        },
        turn=1,
    )
    journal2.observe(
        {
            "game_started": True,
            "control": "MENU",
            "screen_text": "BOX 1 / BOX 2 / BOX 3 / BOX 4",
            "menu": {"kind": "pc", "cursor": 0, "selected": "BOX 1", "items": ["BOX 1", "BOX 2", "BOX 3", "BOX 4"]},
        },
        turn=2,
    )
    assert journal2._active_box_num == 6


def test_regression_7_pc_deposit_immediate_box_full_before_deposit_list() -> None:
    sim = _FakeMenuSim(at_pc=True, pc_box_full_immediate=True)
    res = _make_ctrl(sim).tool_pc_pokemon("deposit", slot=2)
    assert res["ok"] is False
    assert "BOX is full" in res["error"]
    assert "BOX is full" in (res["screen_text"] or "")
    assert res["party_count_before"] == 2
    assert res["party_count_after"] == 2
    assert sim.mode == "pc_bills"


def test_regression_8_shop_list_and_buy_on_blinking_cursor_off_and_transitioning_mart() -> None:
    tile_map: dict[str, int] = {
        " ": 0x7F,
        "┌": 0x79,
        "─": 0x7A,
        "┐": 0x7B,
        "│": 0x7C,
        "└": 0x7D,
        "┘": 0x7E,
        "▼": 0xEE,
        "▶": 0xED,
        "▷": 0xEC,
        "é": 0xBA,
        "¥": 0xF0,
        "×": 0xF1,
        ".": 0xE8,
        "!": 0xE7,
        "?": 0xE6,
    }
    for idx, ch in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
        tile_map[ch] = 0x80 + idx
    for idx, ch in enumerate("abcdefghijklmnopqrstuvwxyz"):
        tile_map[ch] = 0xA0 + idx
    for idx, ch in enumerate("0123456789"):
        tile_map[ch] = 0xF6 + idx

    def encode(text: str) -> list[int]:
        return [tile_map[ch] for ch in text]

    def draw_box(tiles: list[int], top: int, left: int, bottom: int, right: int) -> None:
        width = right - left - 1
        tiles[top * TILEMAP_WIDTH + left : top * TILEMAP_WIDTH + right + 1] = (
            [0x79] + [0x7A] * width + [0x7B]
        )
        for r in range(top + 1, bottom):
            tiles[r * TILEMAP_WIDTH + left : r * TILEMAP_WIDTH + right + 1] = (
                [0x7C] + [0x7F] * width + [0x7C]
            )
        tiles[bottom * TILEMAP_WIDTH + left : bottom * TILEMAP_WIDTH + right + 1] = (
            [0x7D] + [0x7A] * width + [0x7E]
        )

    def put(tiles: list[int], row: int, col: int, vals: list[int]) -> None:
        start = row * TILEMAP_WIDTH + col
        tiles[start : start + len(vals)] = vals

    class _BlinkingMartTilemapSim(_FakeMenuSim):
        def __init__(self) -> None:
            super().__init__(at_mart=True, money=5000)
            self.mart_stock = [
                ("POKé BALL", 200),
                ("SUPER POTION", 700),
                ("ICE HEAL", 250),
                ("AWAKENING", 200),
                ("REPEL", 350),
            ]
            self.mode = "mart_top"
            self.cursor = 0
            self.buy_opening_waits = 0

        def press(self, button: str) -> None:
            was_top = self.mode == "mart_top" and button == "A" and self.cursor == 0
            super().press(button)
            if was_top and self.mode == "mart_buy":
                self.buy_opening_waits = 2

        def sequence(self, steps: list[dict[str, Any]]) -> None:
            if self.buy_opening_waits > 0:
                self.buy_opening_waits = max(0, self.buy_opening_waits - 1)
            super().sequence(steps)

        def state(self) -> dict[str, Any]:
            snap = super().state()
            if self.mode != "mart_buy":
                return snap
            tiles = [0x00] * TILEMAP_SIZE
            if self.buy_opening_waits > 0:
                draw_box(tiles, 12, 0, 17, 19)
                put(tiles, 14, 1, encode("Take your time."))
                pokemon = {
                    **snap["pokemon"],
                    "font_loaded": 1,
                    "window_y": 0x00,
                    "text_state": 0x01,
                    "top_menu_x": 1,
                    "top_menu_y": 2,
                    "menu_state": 0,
                    "max_menu_item": 2,
                    "list_menu_id": LIST_MENU_PRICED_ITEM,
                    "list_scroll_offset": 0,
                }
            else:
                draw_box(tiles, 0, 11, 2, 19)
                put(tiles, 1, 13, encode(f"¥{self.money}"))
                draw_box(tiles, 2, 4, 12, 19)
                rows = self._mart_rows()
                visible = rows[self.scroll : self.scroll + 4]
                for i, label in enumerate(visible):
                    name_row = 4 + i * 2
                    if label == "CANCEL":
                        put(tiles, name_row, 6, encode("CANCEL"))
                    else:
                        item_name, price_str = label.rsplit(" ¥", 1)
                        put(tiles, name_row, 6, encode(item_name))
                        put(tiles, name_row + 1, 14, encode(f"¥{price_str}"))
                if self.scroll + 4 < len(rows):
                    tiles[11 * TILEMAP_WIDTH + 18] = 0xEE
                draw_box(tiles, 12, 0, 17, 19)
                put(tiles, 14, 1, encode("Take your time."))
                pokemon = {
                    **snap["pokemon"],
                    "font_loaded": 1,
                    "window_y": 0x00,
                    "text_state": 0x01,
                    "top_menu_x": 5,
                    "top_menu_y": 4,
                    "menu_state": self.cursor,
                    "max_menu_item": min(3, max(0, len(visible) - 1)),
                    "list_menu_id": LIST_MENU_PRICED_ITEM,
                    "list_scroll_offset": self.scroll,
                }
            menu = decode_menu_state(tiles, pokemon)
            control = classify_control(pokemon, snap["status"], tiles)
            snap["pokemon"] = pokemon
            snap["status"]["menu"] = menu
            snap["status"]["control"] = control
            snap["status"]["screen_text"] = decode_tilemap(tiles, pokemon) or None
            return snap

    sim = _BlinkingMartTilemapSim()
    ctrl = _make_ctrl(sim)

    res_list = ctrl.tool_shop("list")
    assert res_list["ok"] is True
    assert [entry["name"] for entry in res_list["stock"]] == [
        "POKé BALL",
        "SUPER POTION",
        "ICE HEAL",
        "AWAKENING",
        "REPEL",
    ]

    res_buy = ctrl.tool_shop("buy", item_name="Poke Ball", quantity=5)
    assert res_buy["ok"] is True
    assert res_buy["quantity"] == 5
    assert res_buy["money_before"] == 5000
    assert res_buy["money_after"] == 4000
    assert res_buy["bag_qty_after"] == res_buy["bag_qty_before"] + 5


