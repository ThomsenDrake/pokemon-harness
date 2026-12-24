from __future__ import annotations

import json
from pathlib import Path

from env.frame_sink import write_stream_status
from env.stream_overlay import StatusReader, parse_stream_status
from env.stream_privacy import THINKING_TEXT, sanitize_overlay_text, sanitize_status_payload


def test_sanitizer_redacts_paths_hosts_urls_keys_and_tracebacks() -> None:
    samples = [
        "loaded /home/drake/chonk/roms/pokeblue.gb",
        "see /run/chonk/status.json",
        "open https://api.mistral.ai/v1/chat",
        "push rtmps://ingest.example/app/STREAMKEY",
        "host 203.0.113.9 failed",
        "tailnet box.tailnet-name.ts.net",
        "MISTRAL_API_KEY=sk-live-secret-value",
        "token sk-abcdefghijklmnopqrstuvwxyz",
        "Traceback (most recent call last):\n  File \"/home/drake/app.py\", line 9",
    ]
    for sample in samples:
        cleaned = sanitize_overlay_text(sample, error_fallback=THINKING_TEXT)
        assert "/home/" not in cleaned
        assert "/run/" not in cleaned
        assert "https://" not in cleaned
        assert "rtmps://" not in cleaned
        assert "203.0.113.9" not in cleaned
        assert "ts.net" not in cleaned
        assert "sk-live-secret-value" not in cleaned
        assert "sk-abcdefghijklmnopqrstuvwxyz" not in cleaned
        assert "Traceback" not in cleaned
        assert "pokeblue.gb" not in cleaned


def test_error_text_becomes_thinking_placeholder() -> None:
    assert (
        sanitize_overlay_text(
            'HTTP 401 {"error":"invalid api key"}',
            error_fallback=THINKING_TEXT,
        )
        == THINKING_TEXT
    )
    status = parse_stream_status(
        json.dumps(
            {
                "location": "Pallet Town",
                "action": "wait",
                "reasoning": "Traceback (most recent call last):\n  File \"llm.py\", line 1",
            }
        )
    )
    assert status is not None
    assert status.reasoning == THINKING_TEXT
    assert status.location == "Pallet Town"


def test_write_and_parse_drop_unknown_fields_and_secrets(tmp_path: Path) -> None:
    path = tmp_path / "status.json"
    write_stream_status(
        path,
        {
            "location": "Route 1",
            "action": "walk north",
            "reasoning": "Heading toward Viridian.",
            "api_key": "sk-should-never-land",
            "cwd": "/home/drake/chonk/app",
            "hostname": "drake-box",
        },
    )
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert "api_key" not in raw
    assert "cwd" not in raw
    assert raw["location"] == "Route 1"
    parsed = parse_stream_status(path.read_text(encoding="utf-8"))
    assert parsed is not None
    assert parsed.reasoning == "Heading toward Viridian."


def test_sanitize_status_payload_allowlists_party_fields() -> None:
    cleaned = sanitize_status_payload(
        {
            "location": "Pewter City",
            "party_hp": [
                {
                    "name": "Sparky",
                    "hp": 12,
                    "max_hp": 20,
                    "level": 9,
                    "debug_path": "/tmp/secret",
                }
            ],
            "reasoning": "Fight Brock.",
        }
    )
    assert cleaned["party_hp"][0]["name"] == "Sparky"
    assert "debug_path" not in cleaned["party_hp"][0]


def test_goal_field_is_allowlisted_and_sanitized(tmp_path: Path) -> None:
    path = tmp_path / "status.json"
    write_stream_status(
        path,
        {
            "location": "Route 1",
            "goal": "Reach Viridian City /home/drake/secret",
            "action": "walk north",
            "reasoning": "Heading to Viridian.",
            "prompt": "Leave the bedroom",
        },
    )
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert "prompt" not in raw
    assert raw["goal"].startswith("Reach Viridian City")
    assert "/home/" not in raw["goal"]
    parsed = parse_stream_status(path.read_text(encoding="utf-8"))
    assert parsed is not None
    assert parsed.goal.startswith("Reach Viridian City")
    assert "/home/" not in parsed.goal


def test_status_reader_shows_reboot_note_when_source_is_down(tmp_path: Path) -> None:
    status_path = tmp_path / "status.json"
    alive_path = tmp_path / "source_alive"
    write_stream_status(
        status_path,
        {"location": "Pallet Town", "action": "wait", "reasoning": "Leave the house."},
    )
    alive_path.write_text("0", encoding="utf-8")
    reader = StatusReader(path=status_path, alive_path=alive_path)
    status = reader.poll()
    assert status.location == "Pallet Town"
    assert status.reasoning == "chonk is rebooting"
    alive_path.write_text("1", encoding="utf-8")
    resumed = reader.poll()
    assert resumed.reasoning == "Leave the house."
