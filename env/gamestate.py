"""Rich Pokemon Red/Blue game-state reader.

Builds on the .sym label map: every address is looked up by label, so this works
for any ROM built from the pret/pokered disassembly (Red, Blue) without
hardcoded addresses.
"""
from __future__ import annotations

from typing import Any, Callable

from env.pokered_names import MAP_CONNECTIONS, MAP_NAMES, MAP_WARPS, MOVE_NAMES, SPECIES_NAMES
from env.symbols import SymbolMap

ReadByte = Callable[[int], int]

PARTY_MON_SIZE = 44
NAME_LENGTH = 11
# pret ram/wram.asm: wBagItems holds BAG_ITEM_CAPACITY (item, qty) pairs + $FF.
BAG_ITEM_CAPACITY = 20
BAG_TERMINATOR = 0xFF

# pret constants/event_constants.asm bit indexes into wEventFlags.
# pokeblue.sym / pokered.sym: 00:d747 wEventFlags (320-byte flag array).
EVENT_GOT_STARTER = 0x22
EVENT_GOT_POKEDEX = 0x25
EVENT_OAK_GOT_PARCEL = 0x38
EVENT_GOT_OAKS_PARCEL = 0x39
EVENT_BEAT_BROCK = 0x77
EVENT_BEAT_MISTY = 0xBF
EVENT_BEAT_LT_SURGE = 0x167
EVENT_BEAT_ERIKA = 0x1A9
EVENT_BEAT_KOGA = 0x259
EVENT_BEAT_SABRINA = 0x361
EVENT_BEAT_BLAINE = 0x299
EVENT_BEAT_VIRIDIAN_GYM_GIOVANNI = 0x51

GYM_BEAT_EVENTS: tuple[tuple[int, str], ...] = (
    (EVENT_BEAT_BROCK, "Brock"),
    (EVENT_BEAT_MISTY, "Misty"),
    (EVENT_BEAT_LT_SURGE, "Lt. Surge"),
    (EVENT_BEAT_ERIKA, "Erika"),
    (EVENT_BEAT_KOGA, "Koga"),
    (EVENT_BEAT_SABRINA, "Sabrina"),
    (EVENT_BEAT_BLAINE, "Blaine"),
    (EVENT_BEAT_VIRIDIAN_GYM_GIOVANNI, "Giovanni"),
)

# pret constants/ram_constants.asm wStatusFlags4 bit 3.
BIT_GOT_STARTER = 3

# pret data/items/key_items.asm plus HM ids $C4-$C8. Bag is one list in Gen 1.
KEY_ITEM_NAMES: dict[int, str] = {
    0x05: "Town Map",
    0x06: "Bicycle",
    0x07: "Surfboard",
    0x08: "Safari Ball",
    0x09: "Pokedex",
    0x1F: "Old Amber",
    0x29: "Dome Fossil",
    0x2A: "Helix Fossil",
    0x2B: "Secret Key",
    0x2D: "Bike Voucher",
    0x30: "Card Key",
    0x3F: "S.S. Ticket",
    0x40: "Gold Teeth",
    0x45: "Coin Case",
    0x46: "Oak's Parcel",
    0x47: "Itemfinder",
    0x48: "Silph Scope",
    0x49: "Poke Flute",
    0x4A: "Lift Key",
    0x4C: "Old Rod",
    0x4D: "Good Rod",
    0x4E: "Super Rod",
    0xC4: "HM01 Cut",
    0xC5: "HM02 Fly",
    0xC6: "HM03 Surf",
    0xC7: "HM04 Strength",
    0xC8: "HM05 Flash",
}
OAKS_PARCEL_ITEM = 0x46
POKEDEX_ITEM = 0x09

BADGE_NAMES = (
    "Boulder",
    "Cascade",
    "Thunder",
    "Rainbow",
    "Soul",
    "Marsh",
    "Volcano",
    "Earth",
)

# pret pokered: PrepareTitleScreen zeros wStatusFlags6. SpecialEnterMap sets
# BIT_GAME_TIMER_COUNTING (bit 0) after New Game (once Oak's speech finishes)
# and after Continue. SoftReset falls through Init, which clears WRAM, then
# jumps to PrepareTitleScreen. Boot/title leave wCurMap at 0, which MAP_NAMES
# reads as Pallet Town, so map id alone cannot tell pre-game from the overworld.
# pokeblue.sym: 00:d732 wStatusFlags6.
#
# The timer bit is also saved in cartridge RAM. MainMenu's TryLoadSaveFile
# restores it before Continue is chosen, and B from that menu jumps to
# DisplayTitleScreen without clearing the flags. LoadMainData sets
# BIT_NO_PREVIOUS_MAP (wCurMapTileset bit 7) until LoadMapHeader runs on
# EnterMap, so that bit distinguishes a restored save on the menu/title from
# an overworld session. Choosing New Game with that save loaded keeps the
# timer bit: PrepareOakSpeech restores wStatusFlags6 after clearing WRAM, and
# PrepareForSpecialWarp writes the bedroom map and tileset before Oak speaks.
# LoadMapHeader has not run yet, so wCurMapHeight stays 0 until EnterMap.
# wUpdateSpritesEnabled is a sprite-update gate, not a session flag:
# BattleTransition and AnimateHealingMachine write $ff during trainer wipes
# and Pokecenter heals while the timer bit stays set. Incomplete .sym files
# that omit wCurMapTileset still use the sprite/battle labels to keep a
# save-loaded menu from looking in-game.
# pokeblue.sym: 00:d367 wCurMapTileset, 00:d368 wCurMapHeight,
# 00:cfcb wUpdateSpritesEnabled, 00:d057 wIsInBattle.
BIT_GAME_TIMER_COUNTING = 0
BIT_NO_PREVIOUS_MAP = 7  # pret constants/ram_constants.asm wCurMapTileset
BIT_BEAT_ELITE_4 = 0  # pret wElite4Flags, set when the Hall of Fame saves
SPRITES_ENABLED = 1
PREGAME_LOCATION = "title screen"
HALL_OF_FAME_MAP = 118

# Gen 1 text encoding — the subset that appears in names.
_CHARMAP: dict[int, str] = {0x50: "", 0x7F: " ", 0xBA: "é", 0xE3: "-", 0xE6: "?", 0xE7: "!", 0xE8: "."}
_CHARMAP.update({0x80 + i: chr(ord("A") + i) for i in range(26)})
_CHARMAP.update({0xA0 + i: chr(ord("a") + i) for i in range(26)})
_CHARMAP.update({0xF6 + i: str(i) for i in range(10)})


def _decode_text(read_byte: ReadByte, address: int, max_length: int) -> str:
    chars: list[str] = []
    for offset in range(max_length):
        value = read_byte(address + offset)
        if value == 0x50:  # terminator
            break
        chars.append(_CHARMAP.get(value, ""))
    return "".join(chars).strip()


def _read_u16_be(read_byte: ReadByte, address: int) -> int:
    return (read_byte(address) << 8) | read_byte(address + 1)


def _read_bcd(read_byte: ReadByte, address: int, length: int) -> int:
    total = 0
    for offset in range(length):
        value = read_byte(address + offset)
        total = total * 100 + ((value >> 4) * 10 + (value & 0x0F))
    return total


def _status_condition(status_byte: int) -> str | None:
    if status_byte & 0x07:
        return "SLP"
    if status_byte & 0x08:
        return "PSN"
    if status_byte & 0x10:
        return "BRN"
    if status_byte & 0x20:
        return "FRZ"
    if status_byte & 0x40:
        return "PAR"
    return None


def _bit_count(read_byte: ReadByte, address: int, length: int) -> int:
    return sum(bin(read_byte(address + offset)).count("1") for offset in range(length))


def event_flag_set(read_byte: ReadByte, flags_addr: int, event_id: int) -> bool:
    """True when pret event `event_id` is set in the wEventFlags bit array."""
    return bool(read_byte(flags_addr + (event_id >> 3)) & (1 << (event_id & 7)))


def read_bag_items(symbols: SymbolMap, read_byte: ReadByte) -> list[dict[str, Any]]:
    """Decode wNumBagItems / wBagItems into id, quantity, and a display name.

    pokeblue.sym: 00:d31d wNumBagItems, 00:d31e wBagItems.
    """
    count_addr = symbols.address("wNumBagItems")
    items_addr = symbols.address("wBagItems")
    if count_addr is None or items_addr is None:
        return []
    count = min(read_byte(count_addr), BAG_ITEM_CAPACITY)
    items: list[dict[str, Any]] = []
    for slot in range(count):
        item_id = read_byte(items_addr + slot * 2)
        if item_id in (0, BAG_TERMINATOR):
            break
        quantity = read_byte(items_addr + slot * 2 + 1)
        items.append(
            {
                "id": item_id,
                "quantity": quantity,
                "name": KEY_ITEM_NAMES.get(item_id, f"#{item_id:02X}"),
                "key_item": item_id in KEY_ITEM_NAMES,
            }
        )
    return items


def read_story_progress(symbols: SymbolMap, read_byte: ReadByte) -> dict[str, Any] | None:
    """Main-story flags the model cannot infer from map/party alone.

    Returns None when wEventFlags is unlabeled (Fire Red / incomplete .sym).
    """
    flags_addr = symbols.address("wEventFlags")
    if flags_addr is None:
        return None

    bag = read_bag_items(symbols, read_byte)
    bag_ids = {item["id"] for item in bag}
    got_parcel = event_flag_set(read_byte, flags_addr, EVENT_GOT_OAKS_PARCEL) or (
        OAKS_PARCEL_ITEM in bag_ids
    )
    delivered = event_flag_set(read_byte, flags_addr, EVENT_OAK_GOT_PARCEL)
    if delivered:
        parcel = "delivered"
    elif got_parcel:
        parcel = "received"
    else:
        parcel = "none"

    starter = event_flag_set(read_byte, flags_addr, EVENT_GOT_STARTER)
    flags4_addr = symbols.address("wStatusFlags4")
    if flags4_addr is not None:
        starter = starter or bool(read_byte(flags4_addr) & (1 << BIT_GOT_STARTER))

    pokedex = event_flag_set(read_byte, flags_addr, EVENT_GOT_POKEDEX) or (
        POKEDEX_ITEM in bag_ids
    )
    gyms = [
        name
        for event_id, name in GYM_BEAT_EVENTS
        if event_flag_set(read_byte, flags_addr, event_id)
    ]
    key_items = [item["name"] for item in bag if item["key_item"]]
    return {
        "got_starter": starter,
        "oaks_parcel": parcel,
        "got_pokedex": pokedex,
        "gyms_beaten": gyms,
        "key_items": key_items,
        "bag": bag,
    }


def _read_moves(read_byte: ReadByte, moves_addr: int, pp_addr: int) -> list[dict[str, Any]]:
    """Four move slots: id list + PP list (top 2 PP bits are PP-Up count)."""
    moves: list[dict[str, Any]] = []
    for slot in range(4):
        move_id = read_byte(moves_addr + slot)
        if move_id == 0:
            continue
        moves.append(
            {
                "slot": slot + 1,
                "name": MOVE_NAMES.get(move_id, f"#{move_id}"),
                "pp": read_byte(pp_addr + slot) & 0x3F,
            }
        )
    return moves


def read_game_status(symbols: SymbolMap, read_byte: ReadByte) -> dict[str, Any]:
    """Read a human-oriented status snapshot: trainer, party, badges, battle."""

    def addr(*names: str) -> int | None:
        return symbols.address(*names)

    out: dict[str, Any] = {}

    name_addr = addr("wPlayerName")
    out["player_name"] = _decode_text(read_byte, name_addr, NAME_LENGTH) if name_addr is not None else None

    id_addr = addr("wPlayerID")
    out["player_id"] = _read_u16_be(read_byte, id_addr) if id_addr is not None else None

    money_addr = addr("wPlayerMoney")
    out["money"] = _read_bcd(read_byte, money_addr, 3) if money_addr is not None else None

    map_addr = addr("wCurMap")
    map_id = read_byte(map_addr) if map_addr is not None else None
    out["map_id"] = map_id
    out["map_name"] = MAP_NAMES.get(map_id) if map_id is not None else None
    # Static map knowledge mined from the disassembly: warp tiles (doors,
    # stairs, mats) and outdoor edge connections. Gold for navigation.
    out["exits"] = [
        {
            "x": x,
            "y": y,
            "to": MAP_NAMES.get(dest, f"map {dest}") if dest is not None else "outside",
        }
        for x, y, dest in (MAP_WARPS.get(map_id) or [])
    ] if map_id is not None else []
    out["connections"] = (
        {
            direction: MAP_NAMES.get(dest, f"map {dest}")
            for direction, dest in (MAP_CONNECTIONS.get(map_id) or {}).items()
        }
        if map_id is not None
        else {}
    )

    badges_addr = addr("wObtainedBadges")
    if badges_addr is not None:
        bits = read_byte(badges_addr)
        out["badges"] = [name for index, name in enumerate(BADGE_NAMES) if bits & (1 << index)]
    else:
        out["badges"] = []

    elite_addr = addr("wElite4Flags")
    champion = map_id == HALL_OF_FAME_MAP
    if elite_addr is not None:
        champion = champion or bool(read_byte(elite_addr) & (1 << BIT_BEAT_ELITE_4))
    out["champion"] = champion

    owned_addr = addr("wPokedexOwned")
    seen_addr = addr("wPokedexSeen")
    out["pokedex_owned"] = _bit_count(read_byte, owned_addr, 19) if owned_addr is not None else None
    out["pokedex_seen"] = _bit_count(read_byte, seen_addr, 19) if seen_addr is not None else None

    hours_addr = addr("wPlayTimeHours")
    minutes_addr = addr("wPlayTimeMinutes")
    if hours_addr is not None and minutes_addr is not None:
        out["play_time"] = f"{read_byte(hours_addr)}:{read_byte(minutes_addr):02d}"
    else:
        out["play_time"] = None

    story = read_story_progress(symbols, read_byte)
    if story is not None:
        out["story"] = {
            "got_starter": story["got_starter"],
            "oaks_parcel": story["oaks_parcel"],
            "got_pokedex": story["got_pokedex"],
            "gyms_beaten": story["gyms_beaten"],
        }
        out["key_items"] = story["key_items"]
        out["bag"] = story["bag"]
    else:
        out["story"] = None
        out["key_items"] = []
        out["bag"] = []

    out["party"] = _read_party(symbols, read_byte)
    out["battle"] = _read_battle(symbols, read_byte)
    # pret: 0 win, 1 lose, 2 draw/ran. Readable after wIsInBattle clears.
    result_addr = symbols.address("wBattleResult")
    out["battle_result"] = read_byte(result_addr) if result_addr is not None else None

    started = _game_session_started(symbols, read_byte)
    out["game_started"] = started
    if started is False:
        # Keep the raw map_id for debugging; hide HUD fields that are not
        # meaningful until a session is actually running.
        out["map_name"] = PREGAME_LOCATION
        out["exits"] = []
        out["connections"] = {}
        out["badges"] = []
        out["party"] = []
        out["battle"] = None
        out["champion"] = False
        out["story"] = None
        out["key_items"] = []
        out["bag"] = []
    return out


def _game_session_started(symbols: SymbolMap, read_byte: ReadByte) -> bool | None:
    """True once a map is entered after New Game/Continue; None if unlabeled."""
    flags_addr = symbols.address("wStatusFlags6")
    if flags_addr is None:
        return None
    if not (read_byte(flags_addr) & (1 << BIT_GAME_TIMER_COUNTING)):
        return False
    # SRAM restore sets this until EnterMap; in-game wipes/heals leave it clear.
    tileset_addr = symbols.address("wCurMapTileset")
    if tileset_addr is not None:
        if read_byte(tileset_addr) & (1 << BIT_NO_PREVIOUS_MAP):
            return False
    else:
        # Without the tileset label, a restored save still has the timer bit
        # on the main menu. Sprite/battle labels keep that menu pre-game.
        sprites_addr = symbols.address("wUpdateSpritesEnabled")
        battle_addr = symbols.address("wIsInBattle")
        if sprites_addr is not None or battle_addr is not None:
            sprites_on = sprites_addr is not None and read_byte(sprites_addr) == SPRITES_ENABLED
            in_battle = battle_addr is not None and read_byte(battle_addr) != 0
            if not (sprites_on or in_battle):
                return False
    # OakSpeech writes the bedroom warp before EnterMap; the header is still 0.
    height_addr = symbols.address("wCurMapHeight")
    if height_addr is not None and read_byte(height_addr) == 0:
        return False
    return True


def _read_party(symbols: SymbolMap, read_byte: ReadByte) -> list[dict[str, Any]]:
    count_addr = symbols.address("wPartyCount")
    base_addr = symbols.address("wPartyMon1")
    if count_addr is None or base_addr is None:
        return []
    count = min(read_byte(count_addr), 6)
    nicks_addr = symbols.address("wPartyMonNicks")
    party: list[dict[str, Any]] = []
    for slot in range(count):
        mon = base_addr + slot * PARTY_MON_SIZE
        species_id = read_byte(mon)
        hp = _read_u16_be(read_byte, mon + 1)
        status_byte = read_byte(mon + 4)
        level = read_byte(mon + 33)
        max_hp = _read_u16_be(read_byte, mon + 34)
        nickname = (
            _decode_text(read_byte, nicks_addr + slot * NAME_LENGTH, NAME_LENGTH)
            if nicks_addr is not None
            else ""
        )
        species = SPECIES_NAMES.get(species_id, f"#{species_id}")
        party.append(
            {
                "slot": slot + 1,
                "species": species,
                "nickname": nickname or species,
                "level": level,
                "hp": hp,
                "max_hp": max_hp,
                "status": _status_condition(status_byte),
                "moves": _read_moves(read_byte, mon + 8, mon + 29),
            }
        )
    return party


def _read_battle(symbols: SymbolMap, read_byte: ReadByte) -> dict[str, Any] | None:
    in_battle_addr = symbols.address("wIsInBattle")
    if in_battle_addr is None:
        return None
    battle_type = read_byte(in_battle_addr)
    if battle_type == 0:
        return None

    def byte_at(label: str) -> int | None:
        address = symbols.address(label)
        return read_byte(address) if address is not None else None

    def u16_at(label: str) -> int | None:
        address = symbols.address(label)
        return _read_u16_be(read_byte, address) if address is not None else None

    enemy_species = byte_at("wEnemyMonSpecies")
    out: dict[str, Any] = {
        "kind": "trainer" if battle_type == 2 else "wild",
        "enemy_species": SPECIES_NAMES.get(enemy_species, f"#{enemy_species}") if enemy_species else None,
        "enemy_level": byte_at("wEnemyMonLevel"),
        "enemy_hp": u16_at("wEnemyMonHP"),
        "enemy_max_hp": u16_at("wEnemyMonMaxHP"),
    }
    # My active battle mon (wBattleMon mirrors the party mon while fighting).
    my_species = byte_at("wBattleMon")
    moves_addr = symbols.address("wBattleMonMoves")
    pp_addr = symbols.address("wBattleMonPP")
    if my_species:
        out["my"] = {
            "species": SPECIES_NAMES.get(my_species, f"#{my_species}"),
            "level": byte_at("wBattleMonLevel"),
            "hp": u16_at("wBattleMonHP"),
            "max_hp": u16_at("wBattleMonMaxHP"),
            "moves": (
                _read_moves(read_byte, moves_addr, pp_addr)
                if moves_addr is not None and pp_addr is not None
                else []
            ),
        }
    return out
