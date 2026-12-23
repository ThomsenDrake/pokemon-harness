from __future__ import annotations

import os
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROMS_DIR = PROJECT_ROOT / "roms"
RUNS_DIR = PROJECT_ROOT / "runs"
STATES_DIR = PROJECT_ROOT / "states"


ROM_SUFFIXES = (".gb", ".gbc", ".gba")

# Stable ids for the ROM catalog (UI + headless play).
CONFIGURED_ROM_ID = "@configured"
LOCAL_ROM_ID_PREFIX = "local:"


def configured_rom_path() -> Path | None:
    env_rom = os.environ.get("POKEMON_ROM_PATH", "").strip()
    if not env_rom:
        return None
    candidate = Path(env_rom)
    return candidate if candidate.is_file() else None


def configured_sym_path() -> Path | None:
    env_sym = os.environ.get("POKEMON_SYM_PATH", "").strip()
    if not env_sym:
        return None
    candidate = Path(env_sym)
    return candidate if candidate.is_file() else None


def list_rom_files() -> list[Path]:
    if not ROMS_DIR.exists():
        return []
    return sorted(
        path for path in ROMS_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in ROM_SUFFIXES
    )


def _rom_entry(path: Path, *, rom_id: str, default: bool, configured: bool = False) -> dict[str, Any]:
    from env.emulator import file_sha1, rom_title

    return {
        "id": rom_id,
        "filename": path.name,
        "title": rom_title(path),
        "sha1": file_sha1(path),
        "kind": "gba" if path.suffix.lower() == ".gba" else "gb",
        "default": default,
        "configured": configured,
    }


def list_rom_catalog() -> list[dict[str, Any]]:
    """ROMs available in the launcher, including ``POKEMON_ROM_PATH`` when set."""
    default = default_rom_path()
    entries: list[dict[str, Any]] = []
    cfg = configured_rom_path()
    local_names = {p.name for p in list_rom_files()}

    if cfg is not None:
        cfg_resolved = cfg.resolve()
        duplicate_name = cfg.name in local_names
        entries.append(
            _rom_entry(
                cfg,
                rom_id=CONFIGURED_ROM_ID,
                default=default is not None and default.resolve() == cfg_resolved,
                configured=True,
            )
        )

    for path in list_rom_files():
        rom_id = path.name
        if cfg is not None and path.name == cfg.name and path.resolve() != cfg.resolve():
            rom_id = f"{LOCAL_ROM_ID_PREFIX}{path.name}"
        entries.append(
            _rom_entry(
                path,
                rom_id=rom_id,
                default=default is not None and path.resolve() == default.resolve(),
            )
        )
    return entries


def default_rom_path() -> Path | None:
    cfg = configured_rom_path()
    if cfg is not None:
        return cfg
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


def _safe_resolve(path: Path) -> Path | None:
    try:
        return path.resolve()
    except OSError:
        return None


def resolve_rom_path(selection: str | None = None) -> Path | None:
    """Resolve a launcher ROM id, bare filename, or absolute path."""
    if selection is None or selection == "":
        return default_rom_path()
    if selection == CONFIGURED_ROM_ID:
        return configured_rom_path()
    if selection.startswith(LOCAL_ROM_ID_PREFIX):
        name = selection[len(LOCAL_ROM_ID_PREFIX):]
        local = ROMS_DIR / name
        if local.is_file() and _safe_resolve(local) is not None:
            if _safe_resolve(local).parent == _safe_resolve(ROMS_DIR):
                return local
        return None
    local = ROMS_DIR / selection
    if local.is_file() and _safe_resolve(local) is not None:
        if _safe_resolve(local).parent == _safe_resolve(ROMS_DIR):
            return local
    absolute = Path(selection)
    if absolute.is_file():
        return absolute
    return None


def resolve_sym_path(rom_path: Path, explicit: str | None = None) -> Path | None:
    """Resolve the .sym label file for RAM reads (badges, party, map names).

    Priority: API/request path → ``POKEMON_SYM_PATH`` (only for the configured ROM)
    → ``default_symbol_path``.
    """
    if explicit:
        path = Path(explicit)
        return path if path.is_file() else None
    cfg_rom = configured_rom_path()
    env_sym = configured_sym_path()
    if env_sym is not None and cfg_rom is not None:
        rom_resolved = _safe_resolve(rom_path)
        cfg_resolved = _safe_resolve(cfg_rom)
        if rom_resolved is not None and cfg_resolved is not None and rom_resolved == cfg_resolved:
            return env_sym
    return default_symbol_path(rom_path)