"""In-process emulator client for offline Gym Agent replay.

Talks to a local PyBoy (or a test fake). Does not open the harness HTTP API,
does not attach to a live run, and writes traces only under the eval out dir.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from env.bg_events_gen1 import read_bg_interactables
from env.collision_gen1 import read_collision_gen1
from env.emulator import Emulator, file_sha1, png_sha256, rom_title
from env.gamestate import load_move_base_pp_from_rom, read_game_status
from env.geography_gen1 import build_geography_gen1
from env.symbols import SymbolMap, read_pokemon_labels
from env.text_gen1 import attach_gen1_perception
from harness.client import _current_turn_id


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class LocalEnvClient:
    """PokemonEnvClient stand-in backed by a local emulator."""

    def __init__(
        self,
        *,
        emulator: Emulator,
        rom_path: Path,
        symbols: SymbolMap,
        out_dir: Path,
        run_id: str = "eval",
        sym_path: Path | None = None,
        trace_path: Path | None = None,
    ) -> None:
        self.emulator = emulator
        self.rom_path = rom_path
        self.symbols = symbols
        self.out_dir = out_dir
        self.run_id = run_id
        self.sym_path = sym_path
        self.speed_mode = "paused"
        self.states_dir = out_dir / "states"
        self.states_dir.mkdir(parents=True, exist_ok=True)
        self.harness_path = trace_path if trace_path is not None else out_dir / "harness.jsonl"
        self.env_path = out_dir / "env.jsonl"
        self._screen_hash_frame: int | None = None
        self._screen_hash_value: str | None = None
        self._screen_png_bytes: bytes | None = None
        self._geography: dict[str, Any] | None = None
        self._geography_built = False
        self.start_state_path: Path | None = None
        self.move_base_pp = load_move_base_pp_from_rom(rom_path) if rom_path.exists() else {}
        self.rom_metadata = {
            "path": str(rom_path),
            "filename": rom_path.name,
            "sha1": file_sha1(rom_path) if rom_path.exists() else None,
            "title": rom_title(rom_path) if rom_path.exists() else None,
            "sym_path": str(sym_path) if sym_path else None,
            "symbols_loaded": bool(symbols.labels),
        }
        # screenshot_bytes on PokemonAgent uses client.client.get; keep a stub
        # so an accidental live HTTP call cannot happen.
        self.client = _NoHttpClient()
        self.base_url = "local://eval"

    def close(self) -> None:
        return None

    def get_state(self) -> dict[str, Any]:
        return self.state_payload()

    def get_screenshot_bytes(self) -> bytes:
        return self.cached_screen_png()

    def get_screenshot(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.cached_screen_png())
        return path

    def press_button(self, button: str, frames: int = 8) -> dict[str, Any]:
        before = self.position_snapshot()
        self.emulator.press(button, frames)  # type: ignore[arg-type]
        self.invalidate_screen_cache()
        state = self.state_payload()
        after = self.position_snapshot()
        self._append_env(
            "button_press",
            {
                "button": button,
                "frames": frames,
                "before_frame": before["frame"],
                "after_frame": state["frame"],
                "before": before,
                "after": after,
                "screen_sha256": state["screen"]["sha256"],
            },
        )
        return state

    def press_sequence(self, steps: list[dict[str, Any]]) -> dict[str, Any]:
        before = self.position_snapshot()
        executed: list[dict[str, Any]] = []
        for step in steps:
            kind = step.get("type")
            frames = int(step.get("frames") or 0)
            if kind == "press":
                button = step.get("button")
                if not button:
                    raise ValueError("press steps require a button")
                self.emulator.press(button, frames)
                executed.append({"type": "press", "button": button, "frames": frames})
            else:
                self.emulator.tick(frames)
                executed.append({"type": "wait", "frames": frames})
            self.invalidate_screen_cache()
        state = self.state_payload()
        after = self.position_snapshot()
        self._append_env(
            "button_sequence",
            {
                "steps": executed,
                "before_frame": before["frame"],
                "after_frame": state["frame"],
                "before": before,
                "after": after,
                "screen_sha256": state["screen"]["sha256"],
            },
        )
        return state

    def wait(self, frames: int) -> dict[str, Any]:
        before = self.emulator.frame
        self.emulator.tick(frames)
        self.invalidate_screen_cache()
        state = self.state_payload()
        self._append_env(
            "step",
            {"frames": frames, "before_frame": before, "after_frame": state["frame"]},
        )
        return state

    def set_speed(self, mode: str) -> dict[str, Any]:
        self.speed_mode = mode
        self._append_env("speed_changed", {"mode": mode})
        return {"run_id": self.run_id, "speed_mode": mode}

    def save_state(self, name: str, agent_state: dict[str, Any] | None = None) -> dict[str, Any]:
        path = self.states_dir / f"{name}.state"
        self.emulator.save_state(path)
        sidecar_written = False
        if agent_state is not None:
            sidecar = self.states_dir / f"{name}.agent.json"
            sidecar.write_text(json.dumps(agent_state), encoding="utf-8")
            sidecar_written = True
        self._append_env(
            "state_saved",
            {
                "name": name,
                "path": str(path),
                "frame": self.emulator.frame,
                "has_agent_state": sidecar_written,
            },
        )
        return {
            "run_id": self.run_id,
            "name": name,
            "path": str(path),
            "frame": self.emulator.frame,
            "has_agent_state": sidecar_written,
        }

    def load_state(self, name: str) -> dict[str, Any]:
        path = self.states_dir / f"{name}.state"
        sidecar = self.states_dir / f"{name}.agent.json"
        if not path.exists():
            raise FileNotFoundError(f"Save state not found: {name}")
        agent_state: dict[str, Any] | None = None
        if sidecar.exists():
            try:
                loaded = json.loads(sidecar.read_text(encoding="utf-8"))
            except Exception:
                loaded = None
            agent_state = loaded if isinstance(loaded, dict) else None
        self.emulator.load_state(path)
        self.invalidate_screen_cache()
        state = self.state_payload()
        self._append_env(
            "state_loaded",
            {
                "name": name,
                "path": str(path),
                "frame": state["frame"],
                "agent_state": agent_state,
            },
        )
        state["agent_state"] = agent_state
        return state

    def emit(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        turn_id: str | None = None,
        frame: int | None = None,
        harness_id: str | None = None,
    ) -> dict[str, Any]:
        del harness_id
        event = {
            "run_id": self.run_id,
            "source": "harness",
            "type": event_type,
            "turn_id": turn_id if turn_id is not None else _current_turn_id.get(),
            "frame": self.emulator.frame if frame is None else frame,
            "timestamp": _now_iso(),
            "payload": payload,
        }
        self._append(self.harness_path, event)
        return event

    def state_payload(self) -> dict[str, Any]:
        try:
            status = read_game_status(
                self.symbols,
                self.emulator.read_memory_byte,
                move_base_pp=self.move_base_pp,
            )
        except Exception:
            status = None
        if isinstance(status, dict) and status.get("game_started") is True:
            try:
                collision = read_collision_gen1(
                    self.symbols,
                    self.emulator.read_memory_byte,
                    getattr(self.emulator, "read_rom_byte", None),
                )
            except Exception:
                collision = None
            if collision is not None:
                status["collision"] = collision
            geography = self._cached_geography()
            if geography is not None:
                status["geography"] = geography
            try:
                labels = read_pokemon_labels(self.symbols, self.emulator.read_memory_byte)
                player_x = labels.get("x")
                player_y = labels.get("y")
                status["bg_objects"] = read_bg_interactables(
                    self.symbols,
                    self.emulator.read_memory_byte,
                    getattr(self.emulator, "read_rom_byte", None),
                    player_x=player_x if isinstance(player_x, int) else None,
                    player_y=player_y if isinstance(player_y, int) else None,
                )
            except Exception:
                status["bg_objects"] = []
        pokemon = read_pokemon_labels(self.symbols, self.emulator.read_memory_byte)
        if isinstance(status, dict):
            try:
                attach_gen1_perception(
                    status,
                    pokemon,
                    self.symbols,
                    self.emulator.read_memory_byte,
                )
            except Exception:
                pass
        return {
            "run_id": self.run_id,
            "running": True,
            "frame": self.emulator.frame,
            "speed_mode": self.speed_mode,
            "timestamp": _now_iso(),
            "rom": self.rom_metadata,
            "screen": {
                "width": 160,
                "height": 144,
                "sha256": self.screen_sha256(),
            },
            "pokemon": pokemon,
            "status": status,
        }

    def position_snapshot(self) -> dict[str, Any]:
        pokemon = read_pokemon_labels(self.symbols, self.emulator.read_memory_byte)
        return {
            "frame": self.emulator.frame,
            "map_id": pokemon.get("map_id"),
            "x": pokemon.get("x"),
            "y": pokemon.get("y"),
        }

    def invalidate_screen_cache(self) -> None:
        self._screen_hash_frame = None
        self._screen_hash_value = None
        self._screen_png_bytes = None

    def cached_screen_png(self) -> bytes:
        if self._screen_hash_frame == self.emulator.frame and self._screen_png_bytes is not None:
            return self._screen_png_bytes
        png = self.emulator.screenshot_png()
        self._screen_hash_frame = self.emulator.frame
        self._screen_png_bytes = png
        self._screen_hash_value = png_sha256(png)
        return png

    def screen_sha256(self) -> str:
        if self._screen_hash_frame == self.emulator.frame and self._screen_hash_value is not None:
            return self._screen_hash_value
        self.cached_screen_png()
        assert self._screen_hash_value is not None
        return self._screen_hash_value

    def load_state_file(self, path: Path) -> None:
        self.start_state_path = path
        self.emulator.load_state(path)
        self.invalidate_screen_cache()

    def _cached_geography(self) -> dict[str, Any] | None:
        """Decode ROM geography once, matching the live backend snapshot."""
        if self._geography_built:
            return self._geography
        self._geography_built = True
        read_rom_byte = getattr(self.emulator, "read_rom_byte", None)
        if read_rom_byte is None:
            self._geography = None
            return None
        try:
            self._geography = build_geography_gen1(self.symbols, read_rom_byte)
        except Exception:
            self._geography = None
        return self._geography

    def _append_env(self, event_type: str, payload: dict[str, Any]) -> None:
        event = {
            "run_id": self.run_id,
            "source": "env",
            "type": event_type,
            "turn_id": _current_turn_id.get(),
            "frame": self.emulator.frame,
            "timestamp": _now_iso(),
            "payload": payload,
        }
        self._append(self.env_path, event)

    def _append(self, path: Path, event: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")


class _NoHttpClient:
    def get(self, *_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("offline eval client does not use HTTP")

    def post(self, *_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("offline eval client does not use HTTP")

    def close(self) -> None:
        return None
