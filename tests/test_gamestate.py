from __future__ import annotations

from pathlib import Path

from env.gamestate import (
    MOVES_ADDRESS,
    MOVES_BANK,
    MOVE_LENGTH,
    MOVE_PP_OFFSET,
    load_move_base_pp_from_rom,
    max_pp_with_ups,
    read_game_status,
    rom_file_offset,
)
from env.symbols import SymbolMap


def _encode_text(text: str) -> list[int]:
    out: list[int] = []
    for char in text:
        if "A" <= char <= "Z":
            out.append(0x80 + ord(char) - ord("A"))
        elif "a" <= char <= "z":
            out.append(0xA0 + ord(char) - ord("a"))
        else:
            out.append(0x7F)
    out.append(0x50)  # terminator
    return out


def _build_memory() -> dict[int, int]:
    memory: dict[int, int] = {}

    def write(address: int, values: list[int]) -> None:
        for offset, value in enumerate(values):
            memory[address + offset] = value

    write(0xD158, _encode_text("RED"))            # wPlayerName
    write(0xD347, [0x01, 0x23, 0x45])             # wPlayerMoney BCD -> 12345
    memory[0xD35E] = 38                            # wCurMap -> Reds House 2F
    memory[0xD368] = 4                             # wCurMapHeight; LoadMapHeader fills this
    memory[0xD732] = 0b0000_0001                   # wStatusFlags6 BIT_GAME_TIMER_COUNTING
    memory[0xCFCB] = 1                             # wUpdateSpritesEnabled -> map entered
    memory[0xD356] = 0b0000_0011                   # wObtainedBadges -> Boulder, Cascade
    write(0xD2F7, [0b0000_0111] + [0] * 18)        # wPokedexOwned -> 3
    write(0xD30A, [0b1111_1111] + [0] * 18)        # wPokedexSeen -> 8
    memory[0xDA41] = 2                             # wPlayTimeHours
    memory[0xDA43] = 7                             # wPlayTimeMinutes

    memory[0xD163] = 1                             # wPartyCount
    mon = 0xD16B                                   # wPartyMon1
    memory[mon] = 0xB0                             # species: Charmander (internal $B0)
    memory[mon + 1], memory[mon + 2] = 0, 17       # HP = 17
    memory[mon + 4] = 0x08                         # status: PSN
    memory[mon + 8] = 33                           # move 1: Tackle
    memory[mon + 9] = 45                           # move 2: Growl
    memory[mon + 29] = 35                          # pp 1
    memory[mon + 30] = (1 << 6) | 40               # pp 2 with one PP-Up bit set
    memory[mon + 33] = 9                           # level
    memory[mon + 34], memory[mon + 35] = 0, 27     # max HP = 27
    write(0xD2B5, _encode_text("FLAME"))           # wPartyMonNicks slot 1

    memory[0xD057] = 1                             # wIsInBattle -> wild
    memory[0xCF0B] = 0                             # wBattleResult -> win (unused until battle ends)
    memory[0xCFE5] = 0xA5                          # wEnemyMonSpecies
    memory[0xCFF3] = 5                             # wEnemyMonLevel
    memory[0xCFE6], memory[0xCFE7] = 0, 11         # wEnemyMonHP = 11
    memory[0xCFF4], memory[0xCFF5] = 0, 16         # wEnemyMonMaxHP = 16

    memory[0xD014] = 0xB0                          # wBattleMon species: Charmander
    memory[0xD015], memory[0xD016] = 0, 17         # wBattleMonHP
    memory[0xD01C] = 10                            # wBattleMonMoves: Scratch
    memory[0xD022] = 9                             # wBattleMonLevel
    memory[0xD023], memory[0xD024] = 0, 27         # wBattleMonMaxHP
    memory[0xD02D] = 30                            # wBattleMonPP slot 1

    return memory


_LABELS = {
    "wPlayerName": 0xD158,
    "wPlayerMoney": 0xD347,
    "wCurMap": 0xD35E,
    "wCurMapTileset": 0xD367,
    "wCurMapHeight": 0xD368,
    "wStatusFlags6": 0xD732,
    "wUpdateSpritesEnabled": 0xCFCB,
    "wObtainedBadges": 0xD356,
    "wElite4Flags": 0xD734,
    "wPokedexOwned": 0xD2F7,
    "wPokedexSeen": 0xD30A,
    "wPlayTimeHours": 0xDA41,
    "wPlayTimeMinutes": 0xDA43,
    "wPartyCount": 0xD163,
    "wPartyMon1": 0xD16B,
    "wPartyMonNicks": 0xD2B5,
    "wIsInBattle": 0xD057,
    "wBattleResult": 0xCF0B,
    "wEnemyMonSpecies": 0xCFE5,
    "wEnemyMonLevel": 0xCFF3,
    "wEnemyMonHP": 0xCFE6,
    "wEnemyMonMaxHP": 0xCFF4,
    "wBattleMon": 0xD014,
    "wBattleMonHP": 0xD015,
    "wBattleMonMoves": 0xD01C,
    "wBattleMonLevel": 0xD022,
    "wBattleMonMaxHP": 0xD023,
    "wBattleMonPP": 0xD02D,
}


def test_read_game_status_full_snapshot() -> None:
    memory = _build_memory()
    symbols = SymbolMap(labels=dict(_LABELS))

    status = read_game_status(symbols, lambda address: memory.get(address, 0))

    assert status["player_name"] == "RED"
    assert status["money"] == 12345
    assert status["game_started"] is True
    assert status["map_id"] == 38
    assert status["map_name"] == "Reds House 2F"
    assert status["badges"] == ["Boulder", "Cascade"]
    assert status["champion"] is False
    assert status["pokedex_owned"] == 3
    assert status["pokedex_seen"] == 8
    assert status["play_time"] == "2:07"

    assert len(status["party"]) == 1
    mon = status["party"][0]
    assert mon["species"] == "Charmander"
    assert mon["nickname"] == "FLAME"
    assert mon["level"] == 9
    assert mon["hp"] == 17
    assert mon["max_hp"] == 27
    assert mon["status"] == "PSN"
    assert mon["moves"] == [
        {"slot": 1, "name": "Tackle", "pp": 35},
        {"slot": 2, "name": "Growl", "pp": 40},
    ]

    battle = status["battle"]
    assert battle is not None
    assert battle["kind"] == "wild"
    assert battle["enemy_level"] == 5
    assert battle["enemy_hp"] == 11
    assert battle["enemy_max_hp"] == 16
    assert battle["my"]["species"] == "Charmander"
    assert battle["my"]["hp"] == 17
    assert battle["my"]["moves"] == [{"slot": 1, "name": "Scratch", "pp": 30}]
    assert status["battle_result"] == 0


def test_read_game_status_no_party_no_battle() -> None:
    symbols = SymbolMap(labels=dict(_LABELS))
    memory = {0xD732: 0b0000_0001, 0xCFCB: 1, 0xD368: 4}  # in-game, empty party
    status = read_game_status(symbols, lambda address: memory.get(address, 0))
    assert status["game_started"] is True
    assert status["party"] == []
    assert status["battle"] is None
    assert status["badges"] == []
    assert status["money"] == 0
    assert status["map_id"] == 0
    assert status["map_name"] == "Pallet Town"


def test_read_game_status_pregame_hides_pallet_town_and_garbage() -> None:
    """Boot/title RAM has wCurMap=0 (Pallet Town) while the timer bit is clear."""
    symbols = SymbolMap(labels=dict(_LABELS))
    memory = _build_memory()
    memory[0xD35E] = 0  # wCurMap -> Pallet Town if trusted blindly
    memory[0xD732] = 0  # wStatusFlags6: BIT_GAME_TIMER_COUNTING clear
    # Leave party/badge bytes populated so a pre-game read cannot leak them.
    status = read_game_status(symbols, lambda address: memory.get(address, 0))
    assert status["game_started"] is False
    assert status["map_id"] == 0
    assert status["map_name"] == "title screen"
    assert status["party"] == []
    assert status["badges"] == []
    assert status["champion"] is False
    assert status["battle"] is None
    assert status["exits"] == []
    assert status["connections"] == {}
    assert status["story"] is None
    assert status["key_items"] == []
    assert status["bag"] == []


def test_read_game_status_in_game_keeps_real_location() -> None:
    symbols = SymbolMap(labels=dict(_LABELS))
    memory = _build_memory()
    memory[0xD732] = 0b0000_0001
    status = read_game_status(symbols, lambda address: memory.get(address, 0))
    assert status["game_started"] is True
    assert status["map_name"] == "Reds House 2F"
    assert status["badges"] == ["Boulder", "Cascade"]
    assert len(status["party"]) == 1
    assert status["party"][0]["species"] == "Charmander"


def test_read_game_status_save_loaded_menu_stays_pregame() -> None:
    """MainMenu restores the timer bit from SRAM before Continue is chosen.

    pret LoadMainData also sets BIT_NO_PREVIOUS_MAP on wCurMapTileset; that bit
    stays set until LoadMapHeader runs on EnterMap.
    """
    symbols = SymbolMap(labels=dict(_LABELS))
    memory = _build_memory()
    memory[0xD732] = 0b0000_0001
    memory[0xD367] = 1 << 7  # BIT_NO_PREVIOUS_MAP after save load
    memory[0xCFCB] = 0xFF  # sprites disabled on the menu
    memory[0xD057] = 0
    status = read_game_status(symbols, lambda address: memory.get(address, 0))
    assert status["game_started"] is False
    assert status["map_name"] == "title screen"
    assert status["party"] == []
    assert status["badges"] == []


def test_read_game_status_champion_from_elite4_flag_or_hall_of_fame() -> None:
    symbols = SymbolMap(labels=dict(_LABELS))
    memory = _build_memory()
    memory[0xD734] = 0b0000_0001  # wElite4Flags BIT_UNUSED_BEAT_ELITE_4
    status = read_game_status(symbols, lambda address: memory.get(address, 0))
    assert status["champion"] is True

    memory = _build_memory()
    memory[0xD35E] = 118  # Hall Of Fame
    status = read_game_status(symbols, lambda address: memory.get(address, 0))
    assert status["champion"] is True


# pokeblue.sym addresses used by the recorded-RAM fixtures below.
_STORY_LABELS = {
    **_LABELS,
    "wPlayerID": 0xD359,
    "wEventFlags": 0xD747,
    "wNumBagItems": 0xD31D,
    "wBagItems": 0xD31E,
    "wStatusFlags4": 0xD72E,
}


def _set_event(memory: dict[int, int], event_id: int) -> None:
    address = 0xD747 + (event_id >> 3)
    memory[address] = memory.get(address, 0) | (1 << (event_id & 7))


def test_event_flags_and_bag_decode_from_recorded_ram() -> None:
    """pret event bits and bag pairs from a Viridian-mart-era WRAM snapshot."""
    memory = _build_memory()
    memory[0xD359], memory[0xD35A] = 0x12, 0x34  # wPlayerID
    _set_event(memory, 0x22)  # EVENT_GOT_STARTER
    _set_event(memory, 0x39)  # EVENT_GOT_OAKS_PARCEL
    memory[0xD31D] = 2
    memory[0xD31E] = 0x14  # POTION
    memory[0xD31F] = 3
    memory[0xD320] = 0x46  # OAKS_PARCEL
    memory[0xD321] = 1
    memory[0xD322] = 0xFF

    symbols = SymbolMap(labels=dict(_STORY_LABELS))
    status = read_game_status(symbols, lambda address: memory.get(address, 0))

    assert status["player_id"] == 0x1234
    assert status["story"] == {
        "got_starter": True,
        "oaks_parcel": "received",
        "got_pokedex": False,
        "gyms_beaten": [],
    }
    assert status["key_items"] == ["Oak's Parcel"]
    assert status["bag_readable"] is True
    assert status["bag"] == [
        {"id": 0x14, "quantity": 3, "name": "Potion", "key_item": False},
        {"id": 0x46, "quantity": 1, "name": "Oak's Parcel", "key_item": True},
    ]


def test_delivered_parcel_and_pokedex_and_brock_from_event_flags() -> None:
    memory = _build_memory()
    _set_event(memory, 0x22)  # EVENT_GOT_STARTER
    _set_event(memory, 0x38)  # EVENT_OAK_GOT_PARCEL
    _set_event(memory, 0x25)  # EVENT_GOT_POKEDEX
    _set_event(memory, 0x77)  # EVENT_BEAT_BROCK
    memory[0xD31D] = 1
    memory[0xD31E] = 0x09  # POKEDEX
    memory[0xD31F] = 1
    memory[0xD320] = 0xFF

    symbols = SymbolMap(labels=dict(_STORY_LABELS))
    status = read_game_status(symbols, lambda address: memory.get(address, 0))

    assert status["story"]["oaks_parcel"] == "delivered"
    assert status["story"]["got_pokedex"] is True
    assert status["story"]["gyms_beaten"] == ["Brock"]
    assert status["key_items"] == ["Pokedex"]


def test_got_starter_bit_on_status_flags4() -> None:
    memory = _build_memory()
    memory[0xD72E] = 1 << 3  # BIT_GOT_STARTER
    symbols = SymbolMap(labels=dict(_STORY_LABELS))
    status = read_game_status(symbols, lambda address: memory.get(address, 0))
    assert status["story"]["got_starter"] is True
    assert status["story"]["oaks_parcel"] == "none"


def test_read_game_status_battle_keeps_location_with_sprites_disabled() -> None:
    symbols = SymbolMap(labels=dict(_LABELS))
    memory = _build_memory()
    memory[0xCFCB] = 0xFF  # battles hide overworld sprites
    status = read_game_status(symbols, lambda address: memory.get(address, 0))
    assert status["game_started"] is True
    assert status["map_name"] == "Reds House 2F"
    assert status["battle"] is not None


def _in_game_status(memory: dict[int, int]) -> dict:
    symbols = SymbolMap(labels=dict(_LABELS))
    return read_game_status(symbols, lambda address: memory.get(address, 0))


def test_read_game_status_battle_transition_stays_in_game() -> None:
    """Trainer wipe: BattleTransition writes $ff before wIsInBattle is set."""
    memory = _build_memory()
    memory[0xD057] = 0
    memory[0xCFCB] = 0xFF
    memory[0xD732] = 0b0000_0001
    status = _in_game_status(memory)
    assert status["game_started"] is True
    assert status["map_name"] == "Reds House 2F"
    assert status["party"][0]["species"] == "Charmander"
    assert status["badges"] == ["Boulder", "Cascade"]
    assert status["battle"] is None


def test_read_game_status_heal_animation_stays_in_game() -> None:
    """Pokecenter heal: AnimateHealingMachine writes $ff with no battle flagged."""
    memory = _build_memory()
    memory[0xD35E] = 41  # Viridian Pokecenter
    memory[0xD057] = 0
    memory[0xCFCB] = 0xFF
    memory[0xD732] = 0b0000_0001
    status = _in_game_status(memory)
    assert status["game_started"] is True
    assert status["map_name"] == "Viridian Pokecenter"
    assert status["party"][0]["species"] == "Charmander"
    assert status["badges"] == ["Boulder", "Cascade"]
    assert status["battle"] is None


def test_read_game_status_title_screen_timer_clear() -> None:
    """Fresh boot title: PrepareTitleScreen zeros wStatusFlags6."""
    memory = _build_memory()
    memory[0xD35E] = 0
    memory[0xD732] = 0
    memory[0xCFCB] = 0xFF
    memory[0xD057] = 0
    status = _in_game_status(memory)
    assert status["game_started"] is False
    assert status["map_name"] == "title screen"
    assert status["party"] == []
    assert status["badges"] == []


def test_read_game_status_post_reset_is_title_screen() -> None:
    """Soft reset re-runs Init (WRAM cleared) then PrepareTitleScreen."""
    memory = {address: 0 for address in _build_memory()}
    status = _in_game_status(memory)
    assert status["game_started"] is False
    assert status["map_id"] == 0
    assert status["map_name"] == "title screen"
    assert status["party"] == []
    assert status["badges"] == []
    assert status["battle"] is None


def test_read_game_status_title_after_menu_back_stays_pregame() -> None:
    """B from the main menu jumps to DisplayTitleScreen without clearing flags."""
    memory = _build_memory()
    memory[0xD732] = 0b0000_0001  # timer restored from SRAM
    memory[0xD367] = 1 << 7  # BIT_NO_PREVIOUS_MAP still set
    memory[0xCFCB] = 0xFF
    memory[0xD057] = 0
    status = _in_game_status(memory)
    assert status["game_started"] is False
    assert status["map_name"] == "title screen"
    assert status["party"] == []


def test_read_game_status_oak_speech_stays_pregame() -> None:
    """Oak's speech runs before SpecialEnterMap sets the timer bit."""
    memory = _build_memory()
    memory[0xD35E] = 0
    memory[0xD368] = 0  # LoadMapHeader has not run
    memory[0xD732] = 0
    memory[0xCFCB] = 1  # OakSpeech enables sprites before EnterMap
    memory[0xD057] = 0
    memory[0xD163] = 0
    status = _in_game_status(memory)
    assert status["game_started"] is False
    assert status["map_name"] == "title screen"
    assert status["party"] == []


def test_read_game_status_oak_speech_with_loaded_save_stays_pregame() -> None:
    """New Game keeps a restored save's timer bit through Oak's speech.

    pret PrepareOakSpeech restores wStatusFlags6 after clearing WRAM, then
    PrepareForSpecialWarp writes REDS_HOUSE_2F and a tileset without
    BIT_NO_PREVIOUS_MAP. LoadMapHeader has not filled wCurMapHeight yet.
    """
    memory = _build_memory()
    memory[0xD35E] = 38  # bedroom warp written before the speech
    memory[0xD367] = 4  # REDS_HOUSE_2 tileset, previous-map bit clear
    memory[0xD368] = 0
    memory[0xD732] = 0b0000_0001  # timer restored from the loaded save
    memory[0xCFCB] = 1
    memory[0xD057] = 0
    memory[0xD163] = 0
    status = _in_game_status(memory)
    assert status["game_started"] is False
    assert status["map_name"] == "title screen"
    assert status["exits"] == []
    assert status["party"] == []
    assert status["badges"] == []


def test_read_game_status_save_menu_without_tileset_label_stays_pregame() -> None:
    """Incomplete .sym: timer restored, tileset unlabeled, sprites disabled."""
    labels = dict(_LABELS)
    del labels["wCurMapTileset"]
    symbols = SymbolMap(labels=labels)
    memory = _build_memory()
    memory[0xD732] = 0b0000_0001
    memory[0xD367] = 1 << 7
    memory[0xCFCB] = 0xFF
    memory[0xD057] = 0
    status = read_game_status(symbols, lambda address: memory.get(address, 0))
    assert status["game_started"] is False
    assert status["map_name"] == "title screen"
    assert status["party"] == []
    assert status["badges"] == []


def _write_moves_rom(path: Path, base_pp: dict[int, int]) -> Path:
    """Minimal ROM with a Moves table at bank 0x0E, 0x4000."""
    start = rom_file_offset(MOVES_BANK, MOVES_ADDRESS)
    data = bytearray(start + 165 * MOVE_LENGTH)
    for move_id, pp in base_pp.items():
        data[start + (move_id - 1) * MOVE_LENGTH + MOVE_PP_OFFSET] = pp
    path.write_bytes(data)
    return path


def test_load_move_base_pp_from_rom_reads_moves_table(tmp_path: Path) -> None:
    rom = _write_moves_rom(tmp_path / "pokeblue.gb", {33: 35, 45: 40, 10: 35})
    table = load_move_base_pp_from_rom(rom)
    assert table[33] == 35
    assert table[45] == 40
    assert table[10] == 35
    assert table[1] == 0


def test_load_move_base_pp_from_short_rom_is_empty(tmp_path: Path) -> None:
    rom = tmp_path / "pokered.gbc"
    rom.write_bytes(b"\x00" * 0x200)
    assert load_move_base_pp_from_rom(rom) == {}


def test_max_pp_with_zero_to_three_pp_ups() -> None:
    assert max_pp_with_ups(35, 0) == 35
    assert max_pp_with_ups(35, 1) == 42
    assert max_pp_with_ups(35, 2) == 49
    assert max_pp_with_ups(35, 3) == 56
    # pret AddBonusPP caps the per-Up bonus at 7, so Growl (40) gains 7 not 8.
    assert max_pp_with_ups(40, 1) == 47
    assert max_pp_with_ups(40, 3) == 61
    assert max_pp_with_ups(35, 4) == 56


def test_party_moves_include_max_pp_from_rom_and_omit_empty_slots(tmp_path: Path) -> None:
    rom = _write_moves_rom(tmp_path / "pokeblue.gb", {33: 35, 45: 40})
    table = load_move_base_pp_from_rom(rom)
    memory = _build_memory()
    symbols = SymbolMap(labels=dict(_LABELS))
    read = lambda address: memory.get(address, 0)

    memory[0xD16B + 29] = 35  # Tackle, 0 PP Ups
    memory[0xD16B + 30] = 40  # Growl, 0 PP Ups
    status = read_game_status(symbols, read, move_base_pp=table)
    assert status["party"][0]["moves"] == [
        {"slot": 1, "name": "Tackle", "pp": 35, "max_pp": 35},
        {"slot": 2, "name": "Growl", "pp": 40, "max_pp": 40},
    ]
    assert [move["slot"] for move in status["party"][0]["moves"]] == [1, 2]

    for ups, expected in ((1, 42), (2, 49), (3, 56)):
        memory[0xD16B + 29] = (ups << 6) | 35
        status = read_game_status(symbols, read, move_base_pp=table)
        tackle = status["party"][0]["moves"][0]
        assert tackle["pp"] == 35
        assert tackle["max_pp"] == expected

    memory[0xD16B + 9] = 0  # empty slot 2
    memory[0xD16B + 10] = 45  # Growl in slot 3
    memory[0xD16B + 30] = 0
    memory[0xD16B + 31] = (2 << 6) | 40
    status = read_game_status(symbols, read, move_base_pp=table)
    assert status["party"][0]["moves"] == [
        {"slot": 1, "name": "Tackle", "pp": 35, "max_pp": 56},
        {"slot": 3, "name": "Growl", "pp": 40, "max_pp": 54},
    ]


def test_battle_moves_include_max_pp_from_rom(tmp_path: Path) -> None:
    rom = _write_moves_rom(tmp_path / "pokeblue.gb", {10: 35})
    table = load_move_base_pp_from_rom(rom)
    memory = _build_memory()
    memory[0xD02D] = (1 << 6) | 30  # Scratch with one PP Up
    symbols = SymbolMap(labels=dict(_LABELS))
    status = read_game_status(
        symbols, lambda address: memory.get(address, 0), move_base_pp=table
    )
    assert status["battle"]["my"]["moves"] == [
        {"slot": 1, "name": "Scratch", "pp": 30, "max_pp": 42},
    ]


def test_pc_item_count_from_box_label() -> None:
    memory = _build_memory()
    memory[0xD53A] = 4
    labels = {**_STORY_LABELS, "wNumBoxItems": 0xD53A}
    symbols = SymbolMap(labels=labels)
    status = read_game_status(symbols, lambda address: memory.get(address, 0))
    assert status["pc_item_count"] == 4


def test_empty_bag_is_readable_when_labels_exist() -> None:
    memory = _build_memory()
    memory[0xD31D] = 0
    memory[0xD31E] = 0xFF
    symbols = SymbolMap(labels=dict(_STORY_LABELS))
    status = read_game_status(symbols, lambda address: memory.get(address, 0))
    assert status["bag_readable"] is True
    assert status["bag"] == []


def test_bag_decodes_without_event_flags_label() -> None:
    """Missing wEventFlags must not hide a readable bag."""
    memory = _build_memory()
    memory[0xD31D] = 1
    memory[0xD31E] = 0x14  # POTION
    memory[0xD31F] = 3
    memory[0xD320] = 0xFF
    labels = dict(_STORY_LABELS)
    del labels["wEventFlags"]
    symbols = SymbolMap(labels=labels)
    status = read_game_status(symbols, lambda address: memory.get(address, 0))
    assert status["story"] is None
    assert status["bag_readable"] is True
    assert status["bag"] == [
        {"id": 0x14, "quantity": 3, "name": "Potion", "key_item": False},
    ]


def test_missing_bag_labels_are_not_an_empty_bag() -> None:
    symbols = SymbolMap(labels=dict(_LABELS))
    status = read_game_status(symbols, lambda address: _build_memory().get(address, 0))
    assert status["game_started"] is True
    assert status["bag_readable"] is False
    assert status["bag"] == []
