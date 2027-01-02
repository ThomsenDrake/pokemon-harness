from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


SYMBOL_RE = re.compile(r"^(?P<bank>[0-9A-Fa-f]{2}):(?P<addr>[0-9A-Fa-f]{4})\s+(?P<label>[A-Za-z0-9_.$@]+)$")
# GBA symbols (from arm-none-eabi-nm): full 32-bit address + label.
SYMBOL_GBA_RE = re.compile(r"^(?P<addr>[0-9A-Fa-f]{8})\s+(?P<label>[A-Za-z0-9_.$@]+)$")


@dataclass(frozen=True)
class SymbolMap:
    labels: dict[str, int]
    source: str | None = None
    banks: dict[str, int] = field(default_factory=dict)

    def address(self, *names: str) -> int | None:
        for name in names:
            if name in self.labels:
                return self.labels[name]
        return None

    def bank_addr(self, *names: str) -> tuple[int, int] | None:
        for name in names:
            if name in self.labels and name in self.banks:
                return (self.banks[name], self.labels[name])
        return None

    def rom_offset(self, *names: str) -> int | None:
        pair = self.bank_addr(*names)
        if pair is None:
            return None
        bank, addr = pair
        if bank == 0 and 0 <= addr < 0x4000:
            return addr
        if 0x4000 <= addr < 0x8000:
            return bank * 0x4000 + (addr - 0x4000)
        return None


def parse_sym_file(path: Path | None) -> SymbolMap:
    if path is None or not path.exists():
        return SymbolMap(labels={}, source=None, banks={})

    labels: dict[str, int] = {}
    banks: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        match = SYMBOL_RE.match(stripped)
        if match:
            label = match.group("label")
            labels[label] = int(match.group("addr"), 16)
            banks[label] = int(match.group("bank"), 16)
            continue
        gba_match = SYMBOL_GBA_RE.match(stripped)
        if gba_match:
            labels[gba_match.group("label")] = int(gba_match.group("addr"), 16)
    return SymbolMap(labels=labels, source=str(path), banks=banks)


POKEMON_LABEL_CANDIDATES: dict[str, tuple[str, ...]] = {
    "map_id": ("wCurMap",),
    "x": ("wXCoord",),
    "y": ("wYCoord",),
    "direction": ("wPlayerMovingDirection", "wPlayerDirection", "wSpritePlayerStateData1FacingDirection"),
    # Sprite facing stays valid while idle. wPlayerMovingDirection is 0 at rest
    # and uses a different encoding ($01/$02/$04/$08) from sprite facing ($0/$4/$8/$C).
    "facing": ("wSpritePlayerStateData1FacingDirection",),
    "menu_state": ("wCurrentMenuItem", "wMenuSelection", "wMenuWatchedKeys"),
    "text_state": ("wTextBoxID", "wTextDest", "wTextDelayFrames"),
    "party_count": ("wPartyCount",),
    "joy_ignore": ("wJoyIgnore",),
    "ignore_input_counter": ("wIgnoreInputCounter",),
    "map_script": ("wCurMapScript",),
    # wStatusFlags5 bit 7 = scripted movement state (cutscenes like Oak walking
    # you to the lab). Bit 6 only disables text delay while a list menu is open.
    "status_flags5": ("wStatusFlags5",),
    # Extra pret labels used by the Gym Agent in-game save gate and START/SAVE
    # menu driver. Missing labels stay None so older .sym files still load.
    "max_menu_item": ("wMaxMenuItem",),
    "top_menu_x": ("wTopMenuItemX",),
    "top_menu_y": ("wTopMenuItemY",),
    "menu_watched_keys": ("wMenuWatchedKeys",),
    "list_scroll_offset": ("wListScrollOffset",),
    "list_menu_id": ("wListMenuID",),
    "party_menu_type": ("wPartyMenuTypeOrMessageID",),
    # pret DisplayTwoOptionMenu writes 0 while waiting, then CHOSE_FIRST_ITEM=1
    # or CHOSE_SECOND_ITEM=2. CloseTextDisplay does not clear this byte.
    "menu_exit_method": ("wMenuExitMethod",),
    "in_battle": ("wIsInBattle",),
    "font_loaded": ("wFontLoaded",),
    "walk_counter": ("wWalkCounter",),
    "sprites_enabled": ("wUpdateSpritesEnabled",),
    "heal_oam_y": ("wShadowOAMSprite33YCoord", "wShadowOAMSprite33"),
    "heal_oam_tile": ("wShadowOAMSprite33TileID",),
    "status_flags1": ("wStatusFlags1", "wd728"),
    "status_flags3": ("wStatusFlags3",),
    "status_flags4": ("wStatusFlags4",),
    "status_flags6": ("wStatusFlags6",),
    "status_flags7": ("wStatusFlags7",),
    "movement_flags": ("wMovementFlags",),
    "simulated_joypad_index": ("wSimulatedJoypadStatesIndex",),
    "window_y": ("hWY",),
    "save_file_status": ("wSaveFileStatus",),
    "current_box_num": ("wCurrentBoxNum",),
    "safari_balls": ("wNumSafariBalls",),
    # Gen 1 FIGHT move list. pret MoveSelectionMenu stores a 1-based cursor in
    # wCurrentMenuItem (wPlayerMoveListIndex+1). pokeblue.sym:
    # wCurrentMenuItem cc26, wPlayerMoveListIndex cc2e, wMaxMenuItem cc28,
    # wPlayerSelectedMove ccdc, wPlayerMoveNum cfd2, wNumMovesMinusOne cd6c.
    "player_move_list_index": ("wPlayerMoveListIndex",),
    "player_mon_number": ("wPlayerMonNumber",),
    "player_selected_move": ("wPlayerSelectedMove",),
    "player_move_num": ("wPlayerMoveNum",),
    "num_moves_minus_one": ("wNumMovesMinusOne",),
    "move_menu_type": ("wMoveMenuType",),
}


HEAL_OAM_SPRITE_INDEX = 33
OAM_ENTRY_SIZE = 4
OAM_TILE_OFFSET = 2


def read_pokemon_labels(symbols: SymbolMap, read_byte) -> dict[str, int | None]:
    values: dict[str, int | None] = {}
    for field, candidates in POKEMON_LABEL_CANDIDATES.items():
        address = symbols.address(*candidates)
        if address is None:
            values[field] = None
            continue
        try:
            values[field] = int(read_byte(address))
        except Exception:
            values[field] = None
    if values.get("heal_oam_y") is None or values.get("heal_oam_tile") is None:
        sprite33_addr = symbols.address(
            "wShadowOAMSprite33", "wShadowOAMSprite33YCoord"
        )
        if sprite33_addr is None:
            oam_base = symbols.address("wShadowOAM", "wOAMBuffer")
            if oam_base is not None:
                sprite33_addr = oam_base + HEAL_OAM_SPRITE_INDEX * OAM_ENTRY_SIZE
        if sprite33_addr is not None:
            if values.get("heal_oam_y") is None:
                try:
                    values["heal_oam_y"] = int(read_byte(sprite33_addr))
                except Exception:
                    values["heal_oam_y"] = None
            if values.get("heal_oam_tile") is None:
                try:
                    values["heal_oam_tile"] = int(
                        read_byte(sprite33_addr + OAM_TILE_OFFSET)
                    )
                except Exception:
                    values["heal_oam_tile"] = None
    return values
