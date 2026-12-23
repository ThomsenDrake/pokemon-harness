from __future__ import annotations

from pathlib import Path

import pytest

from env.paths import resolve_sym_path


def test_resolve_sym_path_prefers_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rom = tmp_path / "custom.gb"
    rom.touch()
    sym = tmp_path / "labels.sym"
    sym.write_text("10:0000 wPartyCount\n", encoding="utf-8")
    monkeypatch.setenv("POKEMON_SYM_PATH", str(sym))
    assert resolve_sym_path(rom, None) == sym


def test_resolve_sym_path_explicit_over_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rom = tmp_path / "custom.gb"
    rom.touch()
    env_sym = tmp_path / "env.sym"
    env_sym.touch()
    explicit = tmp_path / "api.sym"
    explicit.touch()
    monkeypatch.setenv("POKEMON_SYM_PATH", str(env_sym))
    assert resolve_sym_path(rom, str(explicit)) == explicit