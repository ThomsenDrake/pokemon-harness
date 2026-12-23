"""Headless gym-agent entry for the chonk systemd unit.

Boots the configured ROM so PyBoy can Continue from a battery save sitting
next to the ROM. Set ``POKEMON_LOAD_STATE`` (for example ``bedroom``) to load
a shared start state instead.
"""
from __future__ import annotations

import os

from harness.examples.gym_agent import GymAgent


def main() -> None:
    raw = os.environ.get("POKEMON_LOAD_STATE", "").strip()
    GymAgent(load_state=raw or None).serve()


if __name__ == "__main__":
    main()
