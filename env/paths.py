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


def _safe_rom_basename(name: str) -> bool:
    return bool(name) and name not in (".", "..") and "/" not in name and "\\" not in name


def _roms_dir_entry(name: str) -> Path | None:
    """A direct child of ``roms/`` (symlinks to out-of-tree targets are allowed)."""
    if not _safe_rom_basename(name):
        return None
    candidate = ROMS_DIR / name
    if not candidate.is_file():
        return None
    if candidate.parent.resolve() != ROMS_DIR.resolve():
        return None
    return candidate


def catalog_rom_ids() -> set[str]:
    return {entry["id"] for entry in list_rom_catalog()}


def infer_rom_selection(rom_path: Path) -> str | None:
    """Best-effort catalog id for a resolved ROM path (for run metadata)."""
    resolved = _safe_resolve(rom_path)
    if resolved is None:
        return None
    cfg = configured_rom_path()
    if cfg is not None and _safe_resolve(cfg) == resolved:
        return CONFIGURED_ROM_ID
    for local in list_rom_files():
        if _safe_resolve(local) == resolved:
            if cfg is not None and local.name == cfg.name and _safe_resolve(cfg) != resolved:
                return f"{LOCAL_ROM_ID_PREFIX}{local.name}"
            return local.name
    return str(resolved)


def resolve_rom_by_sha1(sha1: str, *, filename_hint: str | None = None) -> Path | None:
    from env.emulator import file_sha1

    candidates: list[Path] = []
    cfg = configured_rom_path()
    if cfg is not None:
        candidates.append(cfg)
    candidates.extend(list_rom_files())
    if filename_hint:
        local = _roms_dir_entry(filename_hint)
        if local is not None and local not in candidates:
            candidates.append(local)
    for candidate in candidates:
        try:
            if candidate.is_file() and file_sha1(candidate) == sha1:
                return candidate
        except OSError:
            continue
    return None


def resolve_rom_for_resume(
    *,
    selection: str | None,
    path: str | None,
    sha1: str | None,
    filename: str | None,
) -> Path | None:
    """Re-resolve the ROM for checkpoint resume (configured, legacy, or local)."""
    from env.emulator import file_sha1

    if selection:
        candidate = resolve_rom_path(selection)
        if candidate is not None and (not sha1 or file_sha1(candidate) == sha1):
            return candidate
    if path:
        candidate = Path(path)
        if candidate.is_file() and (not sha1 or file_sha1(candidate) == sha1):
            return candidate
    if sha1:
        matched = resolve_rom_by_sha1(sha1, filename_hint=filename)
        if matched is not None:
            return matched
    if filename:
        return resolve_rom_path(filename)
    return resolve_rom_path(None)


def resolve_rom_path(selection: str | None = None) -> Path | None:
    """Resolve a launcher ROM id, bare filename, or absolute path."""
    if selection is None or selection == "":
        return default_rom_path()
    if selection == CONFIGURED_ROM_ID:
        return configured_rom_path()
    if selection.startswith(LOCAL_ROM_ID_PREFIX):
        return _roms_dir_entry(selection[len(LOCAL_ROM_ID_PREFIX):])
    if _roms_dir_entry(selection) is not None:
        return _roms_dir_entry(selection)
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