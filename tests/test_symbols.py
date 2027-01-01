from __future__ import annotations

from pathlib import Path

from env.symbols import parse_sym_file, read_pokemon_labels


def test_symbol_parser_reads_pokemon_labels(fake_sym: Path) -> None:
    symbols = parse_sym_file(fake_sym)
    values = {
        0xD35E: 1,
        0xD361: 6,
        0xD362: 3,
        0xD163: 0,
    }

    labels = read_pokemon_labels(symbols, lambda address: values[address])

    assert labels["map_id"] == 1
    assert labels["y"] == 6
    assert labels["x"] == 3
    assert labels["party_count"] == 0


def test_symbol_parser_reads_gen1_battle_move_labels(tmp_path: Path) -> None:
    # Addresses from pret pokeblue.sym.
    sym = tmp_path / "pokeblue.sym"
    sym.write_text(
        "\n".join(
            [
                "00:CC26 wCurrentMenuItem",
                "00:CC28 wMaxMenuItem",
                "00:CC2E wPlayerMoveListIndex",
                "00:CCDC wPlayerSelectedMove",
                "00:CFD2 wPlayerMoveNum",
                "00:CD6C wNumMovesMinusOne",
                "00:CCDB wMoveMenuType",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    symbols = parse_sym_file(sym)
    memory = {
        0xCC26: 2,  # 1-based cursor on slot 2 (Tail Whip)
        0xCC28: 3,
        0xCC2E: 1,
        0xCCDC: 39,
        0xCFD2: 39,
        0xCD6C: 1,
        0xCCDB: 0,
    }
    labels = read_pokemon_labels(symbols, lambda address: memory.get(address, 0))
    assert labels["menu_state"] == 2
    assert labels["max_menu_item"] == 3
    assert labels["player_move_list_index"] == 1
    assert labels["player_selected_move"] == 39
    assert labels["player_move_num"] == 39
    assert labels["num_moves_minus_one"] == 1
    assert labels["move_menu_type"] == 0


def test_symbol_parser_reads_idle_sprite_facing(tmp_path: Path) -> None:
    # Idle wPlayerMovingDirection is 0 even when the sprite faces right.
    sym = tmp_path / "pokeblue.sym"
    sym.write_text(
        "\n".join(
            [
                "00:D528 wPlayerMovingDirection",
                "00:C109 wSpritePlayerStateData1FacingDirection",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    symbols = parse_sym_file(sym)
    memory = {0xD528: 0, 0xC109: 0x0C}
    labels = read_pokemon_labels(symbols, lambda address: memory.get(address, 0))
    assert labels["direction"] == 0
    assert labels["facing"] == 0x0C


def test_symbol_parser_reads_healing_machine_oam_direct_and_fallback(tmp_path: Path) -> None:
    direct_sym = tmp_path / "pokeblue.sym"
    direct_sym.write_text(
        "\n".join(
            [
                "00:C384 wShadowOAMSprite33YCoord",
                "00:C386 wShadowOAMSprite33TileID",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    direct_labels = read_pokemon_labels(
        parse_sym_file(direct_sym),
        lambda address: {0xC384: 0x34, 0xC386: 0x7C}.get(address, 0),
    )
    assert direct_labels["heal_oam_y"] == 0x34
    assert direct_labels["heal_oam_tile"] == 0x7C

    base_sym = tmp_path / "legacy.sym"
    base_sym.write_text("00:C300 wShadowOAM\n", encoding="utf-8")
    base_labels = read_pokemon_labels(
        parse_sym_file(base_sym),
        lambda address: {0xC300 + 33 * 4: 0x34, 0xC300 + 33 * 4 + 2: 0x7C}.get(
            address, 0
        ),
    )
    assert base_labels["heal_oam_y"] == 0x34
    assert base_labels["heal_oam_tile"] == 0x7C

