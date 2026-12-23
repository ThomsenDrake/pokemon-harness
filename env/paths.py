from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROMS_DIR = PROJECT_ROOT / "roms"
RUNS_DIR = PROJECT_ROOT / "runs"
STATES_DIR = PROJECT_ROOT / "states"


ROM_SUFFIXES = (".gb", ".gbc", ".gba")


def list_rom_files() -> list[Path]:
    if not ROMS_DIR.exists():
        return []
    return sorted(
        path for path in ROMS_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in ROM_SUFFIXES
    )


def default_rom_path() -> Path | None:
    env_rom = os.environ.get("POKEMON_ROM_PATH", "").strip()
    if env_rom:
        candidate = Path(env_rom)
        if candidate.is_file():
            return candidate
    # Fire Red is the preferred default game; fall back to the Gen 1 ROMs.
    for name in ("pokefirered.gba", "pokered.gbc", "pokeblue.gbc", "BLUEMONS.GB"):
        candidate = ROMS_DIR / name
        if candidate.exists():
            return candidate
    return None


def default_symbol_path(rom_path: Path) -> Path | None:
    candidates = [
        rom_path.with_suffix(".sym"),
        ROMS_DIR / f"{rom_path.stem}.sym",
        ROMS_DIR / f"{rom_path.name}.sym",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def resolve_sym_path(rom_path: Path, explicit: str | None = None) -> Path | None:
    """Resolve the .sym label file for RAM reads (badges, party, map names).

    Priority: API/request path → ``POKEMON_SYM_PATH`` → ``default_symbol_path``.
    """
    if explicit:
        path = Path(explicit)
        return path if path.is_file() else None
    env_sym = os.environ.get("POKEMON_SYM_PATH", "").strip()
    if env_sym:
        path = Path(env_sym)
        if path.is_file():
            return path
    return default_symbol_path(rom_path)

