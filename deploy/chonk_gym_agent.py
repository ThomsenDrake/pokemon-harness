"""Headless gym-agent entry for the chonk systemd unit.

Boots the configured ROM so the game can Continue from ``POKEMON_SAV_PATH``.
Set ``POKEMON_LOAD_STATE`` (for example ``bedroom``) to load a shared start
state instead. A battery save takes precedence: loading a savestate would
replace cartridge RAM.
"""
from __future__ import annotations

import os

from harness.examples.gym_agent import GymAgent


def main() -> None:
    sav_path = os.environ.get("POKEMON_SAV_PATH", "").strip()
    raw = os.environ.get("POKEMON_LOAD_STATE", "").strip()
    load_state = None if sav_path else (raw or None)
    GymAgent(load_state=load_state).serve()


if __name__ == "__main__":
    main()
