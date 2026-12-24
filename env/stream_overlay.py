"""Livestream overlay: parse status JSON, wrap text, render an RGBA HUD frame.

The compositor keeps game frames on the ffmpeg path. This module only redraws
when the status file changes; a writer thread repeats the last RGBA buffer so
the overlay FIFO never starves and never stalls the RGB24 game sink.
"""
from __future__ import annotations

import argparse
import errno
import fcntl
import json
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from env.frame_sink import GB_CGB_FPS
from env.gamestate import BADGE_NAMES
from env.stream_feeder import source_is_alive
from env.stream_privacy import REBOOT_TEXT, THINKING_TEXT, sanitize_status_payload

OUT_WIDTH = 1280
OUT_HEIGHT = 720
GAME_SRC_W = 160
GAME_SRC_H = 144

# Amber / charcoal palette. No logos.
BG = (18, 12, 8, 255)
BG_DEEP = (12, 8, 6, 255)
PANEL = (36, 22, 12, 255)
PANEL_EDGE = (232, 132, 28, 255)
AMBER = (255, 176, 48, 255)
ORANGE = (232, 104, 24, 255)
CREAM = (255, 244, 224, 255)
MUTED = (196, 164, 120, 255)
HP_GREEN = (92, 196, 72, 255)
HP_AMBER = (232, 168, 40, 255)
HP_RED = (212, 64, 48, 255)
HP_TRACK = (28, 18, 12, 255)
SLOT_EMPTY = (48, 32, 20, 255)
TRANSPARENT = (0, 0, 0, 0)

PLACEHOLDER_REASONING = "Waiting for agent status…"
PLACEHOLDER_ACTION = "—"
PLACEHOLDER_LOCATION = "Unknown"
THINKING_REASONING = THINKING_TEXT
REBOOT_REASONING = REBOOT_TEXT

_BADGE_MARK = {
    "Boulder": "Bo",
    "Cascade": "Ca",
    "Thunder": "Th",
    "Rainbow": "Ra",
    "Soul": "So",
    "Marsh": "Ma",
    "Volcano": "Vo",
    "Earth": "Ea",
}

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Bold.ttf",
    "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)


@dataclass(frozen=True)
class PartyHud:
    name: str
    hp: int
    max_hp: int
    level: int | None = None


@dataclass(frozen=True)
class StreamStatus:
    location: str
    badges: tuple[str, ...]
    party: tuple[PartyHud, ...]
    action: str
    reasoning: str
    goal: str = ""
    model: str | None = None
    placeholder: bool = False


@dataclass
class OverlayLayout:
    width: int
    height: int
    scale: int
    game_x: int
    game_y: int
    game_w: int
    game_h: int
    panel_x: int
    panel_y: int
    panel_w: int
    panel_h: int
    header_h: int
    pad_color: str = "0x120C08"


@dataclass
class StatusReader:
    """Last-good status cache. Missing or malformed files never raise."""

    path: Path | None
    alive_path: Path | None = None
    last_good: StreamStatus = field(default_factory=lambda: placeholder_status())
    last_mtime_ns: int | None = None
    last_raw: str | None = None

    def poll(self) -> StreamStatus:
        status = self._poll_status()
        if self.alive_path is not None and not source_is_alive(self.alive_path):
            return StreamStatus(
                location=status.location,
                badges=status.badges,
                party=status.party,
                action=status.action,
                reasoning=REBOOT_REASONING,
                goal=status.goal,
                model=status.model,
                placeholder=status.placeholder,
            )
        return status

    def _poll_status(self) -> StreamStatus:
        if self.path is None:
            return self.last_good
        try:
            stat = self.path.stat()
        except OSError:
            return self.last_good
        mtime_ns = getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1e9))
        if self.last_mtime_ns == mtime_ns and self.last_raw is not None:
            return self.last_good
        try:
            raw = self.path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return self.last_good
        parsed = parse_stream_status(raw)
        self.last_mtime_ns = mtime_ns
        self.last_raw = raw
        if parsed is None:
            return self.last_good
        self.last_good = parsed
        return self.last_good


def placeholder_status() -> StreamStatus:
    return StreamStatus(
        location=PLACEHOLDER_LOCATION,
        badges=(),
        party=(),
        action=PLACEHOLDER_ACTION,
        reasoning=PLACEHOLDER_REASONING,
        placeholder=True,
    )


def parse_stream_status(raw: str | bytes | None) -> StreamStatus | None:
    """Return a status object, or None if the payload is unusable."""
    if raw is None:
        return None
    if isinstance(raw, bytes):
        try:
            raw = raw.decode("utf-8")
        except UnicodeDecodeError:
            return None
    text = raw.strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    return status_from_mapping(sanitize_status_payload(payload))


def status_from_mapping(payload: dict[str, Any]) -> StreamStatus:
    location = _as_text(payload.get("location")) or PLACEHOLDER_LOCATION
    badges = _parse_badges(payload.get("badges"))
    party = _parse_party(payload.get("party_hp"))
    action = _as_text(payload.get("action")) or PLACEHOLDER_ACTION
    reasoning = _as_text(payload.get("reasoning")) or PLACEHOLDER_REASONING
    goal = _as_text(payload.get("goal"))
    model = _as_text(payload.get("model"))
    return StreamStatus(
        location=location,
        badges=badges,
        party=party,
        action=action,
        reasoning=reasoning,
        goal=goal,
        model=model or None,
        placeholder=False,
    )


def wrap_text(
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    max_width: int,
    max_lines: int,
) -> list[str]:
    """Word-wrap ``text`` to ``max_width`` pixels and cap at ``max_lines``.

    Overflow is truncated on the last line with an ellipsis. Long tokens are
    hard-broken so a single unspaced string cannot overflow the panel.
    """
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return [""]
    if max_lines < 1 or max_width < 1:
        return []

    lines: list[str] = []
    remaining = cleaned
    while remaining and len(lines) < max_lines:
        if _text_width(font, remaining) <= max_width:
            lines.append(remaining)
            remaining = ""
            break
        fit = _fit_prefix(font, remaining, max_width)
        if fit <= 0:
            fit = 1
        chunk = remaining[:fit]
        # Prefer breaking on the last space inside the fitted prefix.
        if fit < len(remaining) and " " in chunk:
            split_at = chunk.rfind(" ")
            if split_at > 0:
                chunk = chunk[:split_at]
                fit = split_at
        lines.append(chunk.rstrip())
        remaining = remaining[fit:].lstrip()

    if remaining:
        last = lines[-1] if lines else ""
        ellipsis = "…"
        candidate = last
        while candidate and _text_width(font, candidate + ellipsis) > max_width:
            candidate = candidate[:-1]
        if not candidate:
            lines[-1] = ellipsis if lines else ellipsis
        else:
            if lines:
                lines[-1] = candidate.rstrip() + ellipsis
            else:
                lines = [ellipsis]
    return lines


def layout_for(width: int = OUT_WIDTH, height: int = OUT_HEIGHT) -> OverlayLayout:
    if width == 1920 and height == 1080:
        scale = 6
        header_h = 84
        margin = 36
        gap = 28
    elif width == 1280 and height == 720:
        scale = 4
        header_h = 64
        margin = 24
        gap = 20
    else:
        raise ValueError(f"unsupported overlay size {width}x{height}; use 1280x720 or 1920x1080")
    game_w = GAME_SRC_W * scale
    game_h = GAME_SRC_H * scale
    game_x = margin
    game_y = header_h + 12
    panel_x = game_x + game_w + gap
    panel_y = game_y
    panel_w = width - panel_x - margin
    panel_h = height - panel_y - margin
    if game_y + game_h + margin > height:
        raise ValueError("game viewport does not fit the canvas")
    return OverlayLayout(
        width=width,
        height=height,
        scale=scale,
        game_x=game_x,
        game_y=game_y,
        game_w=game_w,
        game_h=game_h,
        panel_x=panel_x,
        panel_y=panel_y,
        panel_w=panel_w,
        panel_h=panel_h,
        header_h=header_h,
    )


def render_overlay(status: StreamStatus, width: int = OUT_WIDTH, height: int = OUT_HEIGHT) -> Image.Image:
    layout = layout_for(width, height)
    image = Image.new("RGBA", (width, height), BG)
    draw = ImageDraw.Draw(image)
    _draw_background(draw, layout)
    _draw_header(draw, layout)
    _punch_game_window(image, draw, layout)
    _draw_side_panel(draw, layout, status)
    return image


def overlay_rgba_bytes(status: StreamStatus, width: int = OUT_WIDTH, height: int = OUT_HEIGHT) -> bytes:
    return render_overlay(status, width, height).tobytes()


def load_font(size: int, *, bold: bool = True) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = _FONT_CANDIDATES if bold else tuple(reversed(_FONT_CANDIDATES))
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def run_overlay_writer(
    *,
    status_path: Path | None,
    fifo_path: Path,
    width: int,
    height: int,
    fps: float,
    poll_s: float = 0.1,
) -> None:
    alive_raw = os.environ.get("POKEMON_STREAM_SOURCE_ALIVE_PATH", "").strip()
    reader = StatusReader(
        path=status_path,
        alive_path=Path(alive_raw) if alive_raw else None,
    )
    layout = layout_for(width, height)
    frame_size = layout.width * layout.height * 4
    current = overlay_rgba_bytes(reader.poll(), width, height)
    buf_lock = threading.Lock()
    stop = threading.Event()

    def _handle_stop(signum: int, _frame: Any) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    def poll_loop() -> None:
        nonlocal current
        last = current
        while not stop.is_set():
            try:
                status = reader.poll()
            except Exception:
                stop.wait(poll_s)
                continue
            rendered = overlay_rgba_bytes(status, width, height)
            if rendered != last:
                with buf_lock:
                    current = rendered
                last = rendered
            stop.wait(poll_s)

    poller = threading.Thread(target=poll_loop, name="overlay-poll", daemon=True)
    poller.start()

    fd = _open_fifo_write(fifo_path, stop)
    if fd is None:
        return
    interval = 1.0 / fps
    next_at = time.perf_counter()
    try:
        while not stop.is_set():
            now = time.perf_counter()
            if now < next_at:
                time.sleep(min(next_at - now, interval))
                continue
            next_at += interval
            with buf_lock:
                packet = current
            if len(packet) != frame_size:
                continue
            if not _write_all(fd, packet, stop):
                try:
                    os.close(fd)
                except OSError:
                    pass
                fd = -1
                if stop.is_set():
                    break
                # ffmpeg/RTMP reconnect closes the reader; wait for the next one.
                reopened = _open_fifo_write(fifo_path, stop)
                if reopened is None:
                    break
                fd = reopened
                next_at = time.perf_counter()
                continue
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        stop.set()
        poller.join(timeout=1.0)


def layout_env(width: int, height: int) -> str:
    layout = layout_for(width, height)
    return "\n".join(
        [
            f"OVERLAY_W={layout.width}",
            f"OVERLAY_H={layout.height}",
            f"GAME_SCALE={layout.scale}",
            f"GAME_X={layout.game_x}",
            f"GAME_Y={layout.game_y}",
            f"GAME_W={layout.game_w}",
            f"GAME_H={layout.game_h}",
            f"PAD_COLOR={layout.pad_color}",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render livestream overlay frames")
    parser.add_argument("--status", default=os.environ.get("POKEMON_STREAM_STATUS_PATH", ""))
    parser.add_argument("--fifo", default=os.environ.get("POKEMON_STREAM_OVERLAY_FIFO", ""))
    parser.add_argument("--width", type=int, default=int(os.environ.get("POKEMON_STREAM_WIDTH", OUT_WIDTH)))
    parser.add_argument("--height", type=int, default=int(os.environ.get("POKEMON_STREAM_HEIGHT", OUT_HEIGHT)))
    parser.add_argument("--fps", type=float, default=float(os.environ.get("POKEMON_FRAME_SINK_FPS", GB_CGB_FPS)))
    parser.add_argument("--png", default="", help="Write a still overlay PNG and exit")
    parser.add_argument("--layout-env", action="store_true")
    args = parser.parse_args(argv)

    if args.layout_env:
        sys.stdout.write(layout_env(args.width, args.height) + "\n")
        return 0

    status_path = Path(args.status) if str(args.status).strip() else None
    alive_raw = os.environ.get("POKEMON_STREAM_SOURCE_ALIVE_PATH", "").strip()
    reader = StatusReader(
        path=status_path,
        alive_path=Path(alive_raw) if alive_raw else None,
    )
    status = reader.poll()

    if args.png:
        render_overlay(status, args.width, args.height).save(args.png)
        return 0

    if not args.fifo:
        parser.error("--fifo is required unless --png or --layout-env is set")
    run_overlay_writer(
        status_path=status_path,
        fifo_path=Path(args.fifo),
        width=args.width,
        height=args.height,
        fps=args.fps,
    )
    return 0


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    return ""


def _parse_badges(value: Any) -> tuple[str, ...]:
    names: list[str] = []
    if isinstance(value, str) and value.strip():
        names = [value.strip()]
    elif isinstance(value, (list, tuple)):
        for item in value:
            text = _as_text(item)
            if text:
                names.append(text)
    known = {name.lower(): name for name in BADGE_NAMES}
    ordered: list[str] = []
    seen: set[str] = set()
    for name in names:
        canon = known.get(name.lower(), name)
        key = canon.lower()
        if key in seen:
            continue
        seen.add(key)
        ordered.append(canon)
    return tuple(ordered)


def _parse_party(value: Any) -> tuple[PartyHud, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    party: list[PartyHud] = []
    for item in value[:6]:
        if not isinstance(item, dict):
            continue
        name = _as_text(item.get("name")) or "???"
        hp = _as_int(item.get("hp"), 0)
        max_hp = _as_int(item.get("max_hp"), 0)
        level_raw = item.get("level")
        level = _as_int(level_raw, 0) if level_raw is not None else None
        if level is not None and level <= 0:
            level = None
        party.append(PartyHud(name=name, hp=max(hp, 0), max_hp=max(max_hp, 0), level=level))
    return tuple(party)


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _text_width(font: ImageFont.ImageFont | ImageFont.FreeTypeFont, text: str) -> int:
    if hasattr(font, "getlength"):
        return int(font.getlength(text))
    bbox = font.getbbox(text)
    return int(bbox[2] - bbox[0])


def _fit_prefix(font: ImageFont.ImageFont | ImageFont.FreeTypeFont, text: str, max_width: int) -> int:
    if _text_width(font, text) <= max_width:
        return len(text)
    lo, hi = 1, len(text)
    best = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if _text_width(font, text[:mid]) <= max_width:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _draw_background(draw: ImageDraw.ImageDraw, layout: OverlayLayout) -> None:
    # Coarse vertical amber wash — cheap, no per-pixel Python loop.
    bands = 24
    for i in range(bands):
        y0 = int(layout.height * i / bands)
        y1 = int(layout.height * (i + 1) / bands)
        t = i / max(bands - 1, 1)
        r = int(28 - 10 * t)
        g = int(16 - 6 * t)
        b = int(10 - 4 * t)
        draw.rectangle((0, y0, layout.width, y1), fill=(r, g, b, 255))
    # Pixel-block corner ticks.
    step = 8 if layout.width == 1280 else 12
    for x in range(0, layout.width, step * 4):
        draw.rectangle((x, 0, x + step - 1, step - 1), fill=ORANGE)
        draw.rectangle((x, layout.height - step, x + step - 1, layout.height - 1), fill=ORANGE)


def _draw_header(draw: ImageDraw.ImageDraw, layout: OverlayLayout) -> None:
    draw.rectangle((0, 0, layout.width, layout.header_h), fill=(42, 22, 10, 255))
    draw.rectangle((0, layout.header_h - 6, layout.width, layout.header_h), fill=ORANGE)
    title_size = 28 if layout.width == 1280 else 40
    tag_size = 16 if layout.width == 1280 else 22
    title_font = load_font(title_size, bold=True)
    tag_font = load_font(tag_size, bold=True)
    draw.text((24, 16 if layout.width == 1280 else 22), "CHONK", font=title_font, fill=AMBER)
    tag = "powered by Mistral 5 Flash"
    tag_w = _text_width(tag_font, tag)
    draw.text(
        (layout.width - tag_w - 24, 22 if layout.width == 1280 else 32),
        tag,
        font=tag_font,
        fill=CREAM,
    )


def _punch_game_window(image: Image.Image, draw: ImageDraw.ImageDraw, layout: OverlayLayout) -> None:
    border = 6 if layout.width == 1280 else 8
    x0 = layout.game_x - border
    y0 = layout.game_y - border
    x1 = layout.game_x + layout.game_w + border - 1
    y1 = layout.game_y + layout.game_h + border - 1
    draw.rectangle((x0, y0, x1, y1), fill=PANEL_EDGE)
    # Transparent hole so ffmpeg can place the nearest-neighbor game under the HUD.
    hole = Image.new("RGBA", (layout.game_w, layout.game_h), TRANSPARENT)
    image.paste(hole, (layout.game_x, layout.game_y))


def _draw_side_panel(draw: ImageDraw.ImageDraw, layout: OverlayLayout, status: StreamStatus) -> None:
    x, y, w, h = layout.panel_x, layout.panel_y, layout.panel_w, layout.panel_h
    draw.rectangle((x, y, x + w - 1, y + h - 1), fill=PANEL, outline=PANEL_EDGE, width=4)
    pad = 16 if layout.width == 1280 else 22
    cursor = y + pad
    label_font = load_font(13 if layout.width == 1280 else 18, bold=True)
    body_font = load_font(18 if layout.width == 1280 else 26, bold=True)
    small_font = load_font(14 if layout.width == 1280 else 20, bold=False)
    thought_font = load_font(16 if layout.width == 1280 else 22, bold=False)

    draw.text((x + pad, cursor), "LOCATION", font=label_font, fill=ORANGE)
    cursor += 20 if layout.width == 1280 else 28
    loc_lines = wrap_text(status.location, body_font, w - pad * 2, 2)
    for line in loc_lines:
        draw.text((x + pad, cursor), line, font=body_font, fill=CREAM)
        cursor += 24 if layout.width == 1280 else 32

    if status.goal:
        cursor += 4
        draw.text((x + pad, cursor), "GOAL", font=label_font, fill=ORANGE)
        cursor += 20 if layout.width == 1280 else 28
        goal_lines = wrap_text(status.goal, small_font, w - pad * 2, 2)
        for line in goal_lines:
            draw.text((x + pad, cursor), line, font=small_font, fill=CREAM)
            cursor += 18 if layout.width == 1280 else 24

    cursor += 8
    draw.text((x + pad, cursor), "BADGES", font=label_font, fill=ORANGE)
    cursor += 22 if layout.width == 1280 else 30
    slot = 28 if layout.width == 1280 else 40
    gap = 8 if layout.width == 1280 else 10
    owned = {name.lower() for name in status.badges}
    for i, badge in enumerate(BADGE_NAMES):
        sx = x + pad + i * (slot + gap)
        filled = badge.lower() in owned
        draw.rectangle(
            (sx, cursor, sx + slot - 1, cursor + slot - 1),
            fill=AMBER if filled else SLOT_EMPTY,
            outline=PANEL_EDGE,
            width=2,
        )
        mark = _BADGE_MARK.get(badge, badge[:2])
        mark_font = load_font(11 if layout.width == 1280 else 16, bold=True)
        mw = _text_width(mark_font, mark)
        draw.text(
            (sx + (slot - mw) / 2, cursor + (7 if layout.width == 1280 else 10)),
            mark,
            font=mark_font,
            fill=BG_DEEP if filled else MUTED,
        )
    cursor += slot + 16

    draw.text((x + pad, cursor), "PARTY", font=label_font, fill=ORANGE)
    cursor += 20 if layout.width == 1280 else 28
    row_h = 26 if layout.width == 1280 else 36
    if not status.party:
        draw.text((x + pad, cursor), "No party yet", font=small_font, fill=MUTED)
        cursor += row_h
    else:
        for mon in status.party:
            _draw_party_row(draw, mon, x + pad, cursor, w - pad * 2, row_h, small_font)
            cursor += row_h
    cursor += 10

    # Thoughts panel fills the rest of the card.
    thoughts_top = cursor
    thoughts_bottom = y + h - pad
    draw.rectangle(
        (x + 10, thoughts_top, x + w - 11, thoughts_bottom),
        fill=BG_DEEP,
        outline=ORANGE,
        width=3,
    )
    draw.text((x + pad, thoughts_top + 10), "chonk's thoughts", font=label_font, fill=AMBER)
    text_top = thoughts_top + (32 if layout.width == 1280 else 44)
    action_h = 44 if layout.width == 1280 else 60
    text_width = w - pad * 2
    line_h = 20 if layout.width == 1280 else 28
    max_lines = max(1, (thoughts_bottom - action_h - text_top - 8) // line_h)
    thought_lines = wrap_text(status.reasoning, thought_font, text_width, max_lines)
    ty = text_top
    for line in thought_lines:
        draw.text((x + pad, ty), line, font=thought_font, fill=CREAM)
        ty += line_h

    action_y = thoughts_bottom - action_h + 6
    draw.rectangle((x + 16, action_y - 4, x + w - 17, thoughts_bottom - 8), fill=(48, 26, 12, 255))
    draw.text((x + pad, action_y), "ACTION", font=label_font, fill=ORANGE)
    action_lines = wrap_text(status.action, small_font, text_width, 1)
    draw.text((x + pad + 70, action_y - 1), action_lines[0] if action_lines else PLACEHOLDER_ACTION, font=small_font, fill=CREAM)


def _draw_party_row(
    draw: ImageDraw.ImageDraw,
    mon: PartyHud,
    x: int,
    y: int,
    width: int,
    row_h: int,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    label = mon.name
    if mon.level is not None:
        label = f"{mon.name} Lv{mon.level}"
    hp_label = f"{mon.hp}/{mon.max_hp}" if mon.max_hp else "--"
    hp_font = load_font(12, bold=False)
    hp_w = _text_width(hp_font, hp_label) + 8
    name_w = min(148, width // 2)
    name_lines = wrap_text(label, font, name_w, 1)
    draw.text((x, y + 4), name_lines[0] if name_lines else mon.name, font=font, fill=CREAM)
    bar_x = x + name_w + 8
    bar_w = max(24, width - name_w - hp_w - 8)
    bar_y = y + 7
    bar_h = 12
    draw.rectangle((bar_x, bar_y, bar_x + bar_w, bar_y + bar_h), fill=HP_TRACK, outline=PANEL_EDGE)
    ratio = 0.0 if mon.max_hp <= 0 else max(0.0, min(1.0, mon.hp / mon.max_hp))
    fill_w = int((bar_w - 2) * ratio)
    color = HP_GREEN if ratio > 0.5 else HP_AMBER if ratio > 0.2 else HP_RED
    if fill_w > 0:
        draw.rectangle((bar_x + 1, bar_y + 1, bar_x + fill_w, bar_y + bar_h - 1), fill=color)
    draw.text((bar_x + bar_w + 6, y + 4), hp_label, font=hp_font, fill=MUTED)


def _open_fifo_write(path: Path, stop: threading.Event) -> int | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    while not stop.is_set():
        try:
            fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as exc:
            if exc.errno in (errno.ENXIO, errno.ENOENT, errno.EAGAIN, errno.EWOULDBLOCK):
                stop.wait(0.05)
                continue
            raise
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        fcntl.fcntl(fd, fcntl.F_SETFL, flags & ~os.O_NONBLOCK)
        return fd
    return None


def _write_all(fd: int, data: bytes, stop: threading.Event) -> bool:
    view = memoryview(data)
    offset = 0
    while offset < len(view):
        if stop.is_set():
            return False
        try:
            wrote = os.write(fd, view[offset:])
        except BrokenPipeError:
            return False
        except OSError:
            return False
        if wrote <= 0:
            return False
        offset += wrote
    return True


if __name__ == "__main__":
    raise SystemExit(main())
