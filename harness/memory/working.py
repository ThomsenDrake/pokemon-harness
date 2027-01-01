"""Working memory for stamped notes, plan, factual journal, and human steering."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from env.text_gen1 import FACING_DELTA, facing_name
from harness.memory.diagnostics import CIRCUIT_BREAKER_PREFIX
from harness.meta import FRLG_MILESTONES
from harness.objectives import STEPS

MAX_NOTES_CHARS = 1200
MAX_ACTIVE_NOTES = 12
MAX_PLAN_CHARS = 400
MAX_JOURNAL_ENTRIES = 16
MAX_MART_ITEMS_PER_MAP = 12
DEFAULT_STEER_MAX_TURNS = 20
HUMAN_NOTE_PREFIX = "[HUMAN]"
OBJECTIVE_KEY_ORDER = tuple(STEPS)
OBJECTIVE_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "to",
        "of",
        "from",
        "in",
        "on",
        "at",
        "for",
        "with",
        "by",
        "into",
        "through",
        "past",
    }
)
OBJECTIVE_GENERIC_WORDS = frozenset(
    {
        "route",
        "city",
        "town",
        "gym",
        "pokemon",
        "badge",
        "island",
        "reach",
        "beat",
        "enter",
        "obtain",
        "teach",
        "find",
        "pass",
        "return",
        "open",
        "free",
        "rescue",
        "leave",
        "step",
        "get",
        "deliver",
        "take",
        "help",
        "party",
        "member",
        "path",
        "house",
        "outside",
        "bedroom",
        "current",
        "objective",
    }
)


def normalize_objective_text(text: str) -> str:
    blob = str(text or "").lower().replace("pokémon", "pokemon").replace("poké", "poke")
    blob = re.sub(r"[^a-z0-9]+", " ", blob)
    words = [word for word in blob.split() if word not in OBJECTIVE_STOPWORDS]
    return " ".join(words)


def objective_text_has_phrase(haystack: str, phrase: str) -> bool:
    if not haystack or not phrase:
        return False
    return f" {phrase} " in f" {haystack} "


def normalize_note_text(text: str) -> str:
    return " ".join(str(text or "").split())


def record_is_archived(item: Mapping[str, Any]) -> bool:
    return bool(item.get("archived") or item.get("source") == "human")


def record_is_legacy(item: Mapping[str, Any]) -> bool:
    if item.get("source") == "human":
        return False
    if item.get("source") == "legacy":
        return True
    return not isinstance(item.get("turn"), int) or not item.get("objective")


def record_has_stamp(item: Mapping[str, Any]) -> bool:
    return isinstance(item.get("turn"), int) and bool(item.get("objective"))


def parse_one_note_record(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    text = normalize_note_text(str(raw.get("text") or ""))
    if not text:
        return None
    turn = raw.get("turn")
    objective = raw.get("objective")
    source = raw.get("source")
    if source not in {"agent", "human", "legacy"}:
        source = "human" if text.startswith(HUMAN_NOTE_PREFIX) else "legacy"
    archived = bool(raw.get("archived")) or source == "human"
    return {
        "text": text,
        "turn": turn if isinstance(turn, int) and turn >= 0 else None,
        "objective": objective if isinstance(objective, str) and objective else None,
        "archived": archived,
        "source": source,
    }


def records_from_notes_blob(blob: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in str(blob or "").splitlines():
        text = line.strip()
        if not text or text.startswith(CIRCUIT_BREAKER_PREFIX):
            continue
        human = text.startswith(HUMAN_NOTE_PREFIX)
        records.append(
            {
                "text": text,
                "turn": None,
                "objective": None,
                "archived": human,
                "source": "human" if human else "legacy",
            }
        )
    return records


def parse_note_records(raw: Any, blob: str) -> list[dict[str, Any]]:
    parsed: list[dict[str, Any]] = []
    if isinstance(raw, list):
        for item in raw:
            record = parse_one_note_record(item)
            if record is not None:
                parsed.append(record)
    if parsed:
        return parsed
    return records_from_notes_blob(blob)


def realign_active_records(
    blob: str, previous: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    lines = [line.strip() for line in str(blob or "").splitlines() if line.strip()]
    unused = list(previous)
    aligned: list[dict[str, Any]] = []
    for line in lines:
        match_at = next(
            (i for i, item in enumerate(unused) if item.get("text") == line),
            None,
        )
        if match_at is None:
            aligned.append(
                {
                    "text": line,
                    "turn": None,
                    "objective": None,
                    "archived": False,
                    "source": "legacy",
                }
            )
            continue
        aligned.append(unused.pop(match_at))
    return aligned


def parse_steer_hint(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    text = normalize_note_text(str(raw.get("text") or ""))
    if not text:
        return None
    turn = raw.get("turn")
    objective = raw.get("objective")
    return {
        "text": text,
        "turn": turn if isinstance(turn, int) and turn >= 0 else 0,
        "objective": objective if isinstance(objective, str) else "",
        "urgent": False,
    }


def validate_note_index(
    raw: Any, count: int
) -> tuple[int | None, dict[str, Any] | None]:
    if raw is None:
        return None, {"error": "note index is required"}
    if type(raw) is not int:
        return None, {"error": "note index must be an integer"}
    index = raw
    if index < 1 or index > count:
        noun = "note" if count == 1 else "notes"
        return None, {
            "error": f"note index {index} is out of range; there are {count} {noun}"
        }
    return index, None


def normalize_plan_text(text: str) -> str:
    cleaned = normalize_note_text(text)
    if len(cleaned) > MAX_PLAN_CHARS:
        return cleaned[:MAX_PLAN_CHARS].rstrip()
    return cleaned


_TM_ITEM_RE = re.compile(r"\b((?:HM|TM)\s*0?\d{1,2})\b", re.IGNORECASE)
_TM_CONTAINED_RE = re.compile(
    r"(?i)(?:it\s+contained|teach)\s+(?:/\s*)?([A-Z][A-Z0-9 .'-]{1,15}?)(?:\s*[!?.]|\s+to\b|\s*/|$)"
)
_TM_NOT_COMPATIBLE_RE = re.compile(
    r"(?:^|/|[^\w♀♂.'-])\s*"
    r"([A-Z0-9♀♂.'-]{1,12}(?:\s+(?!is\b|not\b)[A-Z0-9♀♂.'-]{1,12})?)"
    r"\s+is\s+not\s*(?:/\s*)?compatible\s+with"
    r"(?:\s*(?:/\s*)?([A-Z0-9][A-Z0-9 .'-]{1,15}?))?"
    r"(?:\s*[!?.]|\s*/|$)",
    re.IGNORECASE,
)
_TM_CANT_LEARN_RE = re.compile(
    r"(?:^|/|[^\w♀♂.'-])\s*"
    r"([A-Z0-9♀♂.'-]{1,12}(?:\s+(?!is\b|can'?t\b|cannot\b|not\b)[A-Z0-9♀♂.'-]{1,12})?)"
    r"\s+(?:can'?t|cannot|(?:is\s+)?not\s+able\s+to|is\s+unable\s+to)\s*(?:/\s*)?learn"
    r"(?:\s*(?:/\s*)?([A-Z0-9][A-Z0-9 .'-]{1,15}?))?"
    r"(?:\s*[!?.]|\s*/|$)",
    re.IGNORECASE,
)
_PC_BOX_NUM_RE = re.compile(r"\bBOX\s*(?:No\.?\s*|#\s*)?(\d{1,2})\b", re.IGNORECASE)
_PC_BOX_PICKER_ITEM_RE = re.compile(r"^BOX\s*(?:No\.?\s*|#\s*)?\d{1,2}$", re.IGNORECASE)
_PC_NO_POKEMON_RE = re.compile(r"(?i)\bno\s+pok[eé]mon\b")
_PC_NOTHING_HERE_RE = re.compile(r"(?i)there'?s\s+nothing\s+here\b")
_PC_MON_ITEM_RE = re.compile(
    r"^([A-Z0-9♀♂.' -]{1,12}?)\s+((?::?L|LV)\s*\d+)$",
    re.IGNORECASE,
)
_PC_TOP_COMMANDS = frozenset(
    {
        "WITHDRAW PKMN",
        "DEPOSIT PKMN",
        "RELEASE PKMN",
        "CHANGE BOX",
        "SEE YA!",
        "LOG OFF",
        "CANCEL",
        "WITHDRAW",
        "DEPOSIT",
        "RELEASE",
        "WITHDRAW ITEM",
        "DEPOSIT ITEM",
        "TOSS ITEM",
    }
)
_MART_PRICE_RE = re.compile(r"^(.+?)\s+([¥₽]\s*[\d,]+)$")
_FRONT_TILE_RE = re.compile(r"\((\d+)\s*,\s*(\d+)\)")
_BLOCKED_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)this\s+tree\s+can\s+be\s*(?:/\s*)?cut\b"), "tree requires CUT"),
    (
        re.compile(
            r"(?i)(?:a\s+new\s+badge\s+(?:is\s*(?:/\s*)?)?required|needs?\s+a\s+new\s+badge|badge\s+is\s*(?:/\s*)?required)"
        ),
        "requires a new BADGE",
    ),
    (
        re.compile(r"(?i)may\s+be\s*(?:/\s*)?able\s+to\s+move\s+this"),
        "boulder requires STRENGTH",
    ),
    (
        re.compile(
            r"(?i)(?:\b(?:the\s+)?(?:gym'?s\s+)?doors?\s+(?:is|are)\s+locked\b|\bit'?s\s+locked\b|\bis\s+locked\b)"
        ),
        "door is locked",
    ),
)


def _normalize_tm_code(raw: str) -> str:
    return re.sub(r"\s+", "", raw.strip().upper())


def _clean_move_or_item(raw: str | None) -> str:
    if not raw:
        return ""
    cleaned = " ".join(raw.strip(" .!?,/").split()).upper()
    if cleaned in {"IT", "A", "THE", "THIS", "THAT"}:
        return ""
    return cleaned


def _party_member_info(
    status: Mapping[str, Any],
) -> tuple[set[str], set[str], dict[str, tuple[str, str]]]:
    species_set: set[str] = set()
    nickname_set: set[str] = set()
    lookup: dict[str, tuple[str, str]] = {}
    party = status.get("party")
    if not isinstance(party, list):
        return species_set, nickname_set, lookup
    for mon in party:
        if not isinstance(mon, Mapping):
            continue
        species = str(mon.get("species") or "").strip().upper()
        nickname = str(mon.get("nickname") or "").strip().upper()
        if species:
            species_set.add(species)
            lookup.setdefault(species, (species, nickname))
        if nickname:
            nickname_set.add(nickname)
    for mon in party:
        if not isinstance(mon, Mapping):
            continue
        species = str(mon.get("species") or "").strip().upper()
        nickname = str(mon.get("nickname") or "").strip().upper()
        if nickname:
            lookup[nickname] = (species, nickname)
    return species_set, nickname_set, lookup


def _format_pc_mon_counts(ordered_mons: list[str]) -> str:
    counts: dict[str, int] = {}
    order: list[str] = []
    for label in ordered_mons:
        if label not in counts:
            order.append(label)
            counts[label] = 0
        counts[label] += 1
    parts = [
        f"{label} x{counts[label]}" if counts[label] > 1 else label
        for label in order[:6]
    ]
    shown = ", ".join(parts)
    if len(order) > 6:
        shown += ", ..."
    return shown


def _status_party_count(
    status: Mapping[str, Any], pokemon: Mapping[str, Any] | None = None
) -> int | None:
    party = status.get("party")
    if isinstance(party, list):
        return len(party)
    if pokemon is not None:
        raw_pc = pokemon.get("party_count")
        if isinstance(raw_pc, int) and not isinstance(raw_pc, bool) and raw_pc >= 0:
            return raw_pc
    raw = status.get("party_count")
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return raw
    return None


def _status_box_num(
    status: Mapping[str, Any], pokemon: Mapping[str, Any] | None = None
) -> int | None:
    for key in ("pc_box", "current_box", "box_num"):
        raw = status.get(key)
        if isinstance(raw, int) and not isinstance(raw, bool) and 1 <= raw <= 12:
            return raw
    if isinstance(pokemon, Mapping):
        raw_cur = pokemon.get("current_box_num")
        if isinstance(raw_cur, int) and not isinstance(raw_cur, bool):
            box_num = (raw_cur & 0x7F) + 1
            if 1 <= box_num <= 12:
                return box_num
    return None


def _tile_impassable_or_occupied(
    status: Mapping[str, Any], tx: int, ty: int
) -> tuple[bool, bool]:
    """Return (collision_known, blocked_now) for tile (tx, ty)."""
    collision = status.get("collision")
    if not isinstance(collision, Mapping):
        return False, False
    width = collision.get("width")
    height = collision.get("height")
    if not (isinstance(width, int) and isinstance(height, int)):
        return False, False
    if not (0 <= tx < width and 0 <= ty < height):
        return True, True
    impassable = collision.get("impassable")
    if isinstance(impassable, list):
        for pair in impassable:
            if (
                isinstance(pair, (list, tuple))
                and len(pair) >= 2
                and pair[0] == tx
                and pair[1] == ty
            ):
                return True, True
    objects = status.get("objects")
    if isinstance(objects, list):
        for obj in objects:
            if isinstance(obj, Mapping) and obj.get("x") == tx and obj.get("y") == ty:
                return True, True
    return True, False


def _resolve_target_tile(
    status: Mapping[str, Any], pokemon: Mapping[str, Any] | None
) -> tuple[int | None, int | None]:
    in_front = status.get("in_front")
    if isinstance(in_front, str) and in_front:
        match = _FRONT_TILE_RE.search(in_front)
        if match is not None:
            return int(match.group(1)), int(match.group(2))
    px = pokemon.get("x") if isinstance(pokemon, Mapping) else status.get("x")
    py = pokemon.get("y") if isinstance(pokemon, Mapping) else status.get("y")
    if isinstance(px, int) and isinstance(py, int):
        facing_raw = status.get("facing")
        facing: str | None = (
            facing_raw.upper()
            if isinstance(facing_raw, str) and facing_raw.upper() in FACING_DELTA
            else None
        )
        if facing is None and isinstance(pokemon, Mapping):
            facing = facing_name(pokemon.get("facing"))
        if facing in FACING_DELTA:
            dx, dy = FACING_DELTA[facing]
            return px + dx, py + dy
        return px, py
    return None, None


class FactualJournal:
    """Auto-recorded objective game facts with state-based invalidation."""

    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = []
        self._active_box_num: int = 1
        self._pending_tm_item: str = ""
        self._pending_tm_move: str = ""
        self._pending_incompat_mon: str = ""
        self._last_party_selected: str = ""
        self._in_pc_session: bool = False

    def clear(self) -> None:
        self.entries = []
        self._active_box_num = 1
        self._pending_tm_item = ""
        self._pending_tm_move = ""
        self._pending_incompat_mon = ""
        self._last_party_selected = ""
        self._in_pc_session = False

    def serialize(self) -> dict[str, Any]:
        serialized_entries: list[dict[str, Any]] = []
        for item in self.entries:
            copy_item = dict(item)
            if isinstance(copy_item.get("slots"), dict):
                copy_item["slots"] = dict(copy_item["slots"])
            if isinstance(copy_item.get("items"), list):
                copy_item["items"] = list(copy_item["items"])
            if isinstance(copy_item.get("pokemon"), list):
                copy_item["pokemon"] = list(copy_item["pokemon"])
            serialized_entries.append(copy_item)
        return {
            "entries": serialized_entries,
            "active_box_num": int(self._active_box_num),
        }

    def restore(self, raw: Any) -> None:
        self.clear()
        if not isinstance(raw, Mapping):
            return
        box_num = raw.get("active_box_num")
        if isinstance(box_num, int) and not isinstance(box_num, bool) and box_num >= 1:
            self._active_box_num = box_num
        raw_entries = raw.get("entries")
        if not isinstance(raw_entries, list):
            return
        seen_keys: set[str] = set()
        for item in raw_entries:
            if not isinstance(item, Mapping):
                continue
            key = item.get("key")
            kind = item.get("kind")
            text = item.get("text")
            if not (
                isinstance(key, str)
                and key
                and isinstance(kind, str)
                and kind
                and isinstance(text, str)
                and text.strip()
            ):
                continue
            if key in seen_keys:
                continue
            seen_keys.add(key)
            cleaned: dict[str, Any] = {
                "key": key,
                "kind": kind,
                "text": normalize_note_text(text),
            }
            turn = item.get("turn")
            if isinstance(turn, int) and not isinstance(turn, bool) and turn >= 0:
                cleaned["turn"] = turn
            for str_field in ("species", "nickname", "move", "map_name"):
                val = item.get(str_field)
                if isinstance(val, str) and val:
                    cleaned[str_field] = val
            for int_field in (
                "map_id",
                "tx",
                "ty",
                "badge_count",
                "box_num",
                "party_count",
                "end_index",
            ):
                val = item.get(int_field)
                if isinstance(val, int) and not isinstance(val, bool):
                    cleaned[int_field] = val
            for bool_field in ("was_impassable", "from_pending_item"):
                val = item.get(bool_field)
                if isinstance(val, bool):
                    cleaned[bool_field] = val
            for list_field in ("items", "pokemon"):
                val = item.get(list_field)
                if isinstance(val, list):
                    cleaned[list_field] = [str(x) for x in val if isinstance(x, str) and x]
            raw_slots = item.get("slots")
            if isinstance(raw_slots, Mapping):
                cleaned_slots: dict[str, str] = {}
                for sk, sv in raw_slots.items():
                    if isinstance(sk, str) and sk.isdigit() and isinstance(sv, str) and sv.strip():
                        cleaned_slots[sk] = sv.strip()
                if cleaned_slots:
                    cleaned["slots"] = cleaned_slots
            self.entries.append(cleaned)
        self._enforce_cap()

    def _enforce_cap(self) -> None:
        while len(self.entries) > MAX_JOURNAL_ENTRIES:
            non_mart_idx = next(
                (i for i, item in enumerate(self.entries) if item.get("kind") != "mart"),
                None,
            )
            if non_mart_idx is not None:
                self.entries.pop(non_mart_idx)
            else:
                self.entries.pop(0)

    def _upsert(self, entry: dict[str, Any]) -> bool:
        key = entry["key"]
        for i, existing in enumerate(self.entries):
            if existing.get("key") == key:
                existing_cmp = {k: v for k, v in existing.items() if k != "turn"}
                new_cmp = {k: v for k, v in entry.items() if k != "turn"}
                if existing_cmp == new_cmp:
                    return False
                self.entries[i] = entry
                return True
        self.entries.append(entry)
        self._enforce_cap()
        return True

    def _invalidate(
        self, status: Mapping[str, Any], pokemon: Mapping[str, Any] | None
    ) -> bool:
        if status.get("game_started") is False:
            return False
        changed = False
        has_party_field = isinstance(status.get("party"), list)
        party_species, party_nicknames, _ = _party_member_info(status)
        party_count = _status_party_count(status, pokemon)
        explicit_box = _status_box_num(status, pokemon)
        badges = status.get("badges")
        badge_count = len(badges) if isinstance(badges, list) else None
        map_id = status.get("map_id")
        px = pokemon.get("x") if isinstance(pokemon, Mapping) else status.get("x")
        py = pokemon.get("y") if isinstance(pokemon, Mapping) else status.get("y")

        kept: list[dict[str, Any]] = []
        for entry in self.entries:
            kind = entry.get("kind")
            if kind == "tm_incompat" and has_party_field:
                species = str(entry.get("species") or "").upper()
                nickname = str(entry.get("nickname") or "").upper()
                if species:
                    if species not in party_species:
                        changed = True
                        continue
                elif (
                    nickname
                    and nickname not in party_nicknames
                    and nickname not in party_species
                ):
                    changed = True
                    continue
            elif kind == "pc_box":
                recorded_pc = entry.get("party_count")
                if (
                    party_count is not None
                    and isinstance(recorded_pc, int)
                    and party_count != recorded_pc
                ):
                    changed = True
                    continue
                recorded_box = entry.get("box_num")
                if (
                    explicit_box is not None
                    and isinstance(recorded_box, int)
                    and explicit_box != recorded_box
                ):
                    changed = True
                    continue
            elif kind == "blocked":
                recorded_badges = entry.get("badge_count")
                if (
                    badge_count is not None
                    and isinstance(recorded_badges, int)
                    and badge_count != recorded_badges
                ):
                    changed = True
                    continue
                entry_map = entry.get("map_id")
                etx = entry.get("tx")
                ety = entry.get("ty")
                if (
                    isinstance(map_id, int)
                    and entry_map == map_id
                    and isinstance(etx, int)
                    and isinstance(ety, int)
                ):
                    if px == etx and py == ety:
                        changed = True
                        continue
                    if entry.get("was_impassable"):
                        known, blocked_now = _tile_impassable_or_occupied(status, etx, ety)
                        if known and not blocked_now:
                            changed = True
                            continue
            kept.append(entry)
        if changed:
            self.entries = kept
        return changed

    def _update_transient_context(
        self,
        status: Mapping[str, Any],
        pokemon: Mapping[str, Any] | None,
        screen_text: str,
        menu: Mapping[str, Any] | None,
    ) -> int | None:
        control = str(status.get("control") or "").upper()
        in_front = str(status.get("in_front") or "").lower()
        menu_kind = str(menu.get("kind") or "").lower() if isinstance(menu, Mapping) else ""
        selected = str(menu.get("selected") or "").strip() if isinstance(menu, Mapping) else ""

        if menu_kind == "bag" and selected:
            tm_match = _TM_ITEM_RE.search(selected)
            if tm_match is not None:
                self._pending_tm_item = _normalize_tm_code(tm_match.group(1))
        elif menu_kind == "party" and selected:
            self._last_party_selected = selected.split()[0].strip().upper()
        elif control == "OVERWORLD" and not screen_text and not menu_kind:
            self._pending_tm_item = ""
            self._pending_tm_move = ""
            self._pending_incompat_mon = ""
            self._last_party_selected = ""

        if screen_text:
            tm_in_text = _TM_ITEM_RE.search(screen_text)
            if tm_in_text is not None:
                self._pending_tm_item = _normalize_tm_code(tm_in_text.group(1))
            contained = _TM_CONTAINED_RE.search(screen_text)
            if contained is not None:
                move_name = _clean_move_or_item(contained.group(1))
                if move_name:
                    self._pending_tm_move = move_name

        explicit_box = _status_box_num(status, pokemon)
        raw_menu_items = menu.get("items") if isinstance(menu, Mapping) else None
        is_box_picker = bool(
            menu_kind == "pc"
            and isinstance(raw_menu_items, list)
            and sum(
                1
                for item in raw_menu_items
                if isinstance(item, str) and _PC_BOX_PICKER_ITEM_RE.match(item.strip())
            )
            >= 2
        )
        if explicit_box is None and not is_box_picker and screen_text:
            box_txt = _PC_BOX_NUM_RE.search(screen_text)
            if box_txt is not None:
                parsed_box = int(box_txt.group(1))
                if 1 <= parsed_box <= 12:
                    explicit_box = parsed_box
        if explicit_box is not None and explicit_box >= 1:
            self._active_box_num = explicit_box

        upper_text = screen_text.upper()
        pc_now = (
            menu_kind == "pc"
            or "pc" in in_front
            or "computer" in in_front
            or any(token in upper_text for token in ("PC", "BOX", "WITHDRAW", "DEPOSIT", "RELEASE"))
        )
        if pc_now:
            self._in_pc_session = True
        elif control == "OVERWORLD" and not menu_kind and not screen_text:
            self._in_pc_session = False

        return explicit_box

    def _record_tm_incompat(
        self,
        status: Mapping[str, Any],
        screen_text: str,
        turn: int,
    ) -> bool:
        if not screen_text:
            return False
        _, _, party_lookup = _party_member_info(status)
        raw_party = status.get("party")
        party: list[Any] = raw_party if isinstance(raw_party, list) else []

        def _resolve_mon(raw_mon: str) -> tuple[str, str, str] | None:
            candidate = " ".join(raw_mon.strip().split()).upper()
            if not candidate:
                return None
            if candidate == "IT":
                if self._pending_incompat_mon:
                    candidate = self._pending_incompat_mon
                elif self._last_party_selected:
                    candidate = self._last_party_selected
                elif len(party) == 1 and isinstance(party[0], Mapping):
                    sole = str(party[0].get("nickname") or party[0].get("species") or "").strip().upper()
                    candidate = sole
                else:
                    return None
            if not candidate or candidate == "IT":
                return None
            if candidate in party_lookup:
                species, nickname = party_lookup[candidate]
                return candidate, species, nickname or candidate
            return candidate, "", candidate

        def _make_entry(
            mon_display: str,
            species: str,
            nickname: str,
            move_raw: str,
            *,
            from_pending_item: bool = False,
        ) -> dict[str, Any]:
            key_mon = species or nickname
            entry: dict[str, Any] = {
                "key": f"tm_incompat:{key_mon}:{move_raw}",
                "kind": "tm_incompat",
                "nickname": nickname,
                "move": move_raw,
                "text": f"{mon_display} cannot learn {move_raw}",
                "turn": turn,
            }
            if species:
                entry["species"] = species
            if from_pending_item:
                entry["from_pending_item"] = True
            return entry

        changed = False
        compat_match = _TM_NOT_COMPATIBLE_RE.search(screen_text)
        if compat_match is not None:
            resolved = _resolve_mon(compat_match.group(1))
            if resolved is not None:
                mon_display, species, nickname = resolved
                self._pending_incompat_mon = mon_display
                move_raw = _clean_move_or_item(compat_match.group(2))
                from_pending_item = False
                if not move_raw:
                    if self._pending_tm_move:
                        move_raw = self._pending_tm_move
                    elif self._pending_tm_item:
                        move_raw = self._pending_tm_item
                        from_pending_item = True
                if move_raw:
                    entry = _make_entry(
                        mon_display,
                        species,
                        nickname,
                        move_raw,
                        from_pending_item=from_pending_item,
                    )
                    if self._upsert(entry):
                        changed = True

        cant_match = _TM_CANT_LEARN_RE.search(screen_text)
        if cant_match is not None:
            resolved = _resolve_mon(cant_match.group(1))
            move_raw = _clean_move_or_item(cant_match.group(2))
            if not move_raw:
                move_raw = self._pending_tm_move or self._pending_tm_item
            if resolved is not None and move_raw:
                mon_display, species, nickname = resolved
                if not _TM_ITEM_RE.fullmatch(move_raw):
                    before_len = len(self.entries)
                    self.entries = [
                        item
                        for item in self.entries
                        if not (
                            item.get("kind") == "tm_incompat"
                            and (
                                (species and item.get("species") == species)
                                or (not species and item.get("nickname") == nickname)
                            )
                            and item.get("from_pending_item") is True
                        )
                    ]
                    if len(self.entries) != before_len:
                        changed = True
                entry = _make_entry(mon_display, species, nickname, move_raw)
                if self._upsert(entry):
                    changed = True

        return changed

    def _record_pc_box(
        self,
        status: Mapping[str, Any],
        pokemon: Mapping[str, Any] | None,
        screen_text: str,
        menu: Mapping[str, Any] | None,
        turn: int,
    ) -> bool:
        menu_kind = str(menu.get("kind") or "").lower() if isinstance(menu, Mapping) else ""
        raw_items = menu.get("items") if isinstance(menu, Mapping) else None
        items = (
            [str(item).strip() for item in raw_items if isinstance(item, str) and item.strip()]
            if isinstance(raw_items, list)
            else []
        )
        box_num = self._active_box_num
        party_count = _status_party_count(status, pokemon)
        upper_text = screen_text.upper()

        empty_text = bool(
            screen_text
            and (
                _PC_NO_POKEMON_RE.search(screen_text)
                or (_PC_NOTHING_HERE_RE.search(screen_text) and self._in_pc_session)
            )
        )
        raw_scroll = menu.get("scroll_offset") if isinstance(menu, Mapping) else None
        has_scroll = isinstance(raw_scroll, int) and not isinstance(raw_scroll, bool) and raw_scroll >= 0
        offset: int = raw_scroll if isinstance(raw_scroll, int) and not isinstance(raw_scroll, bool) and raw_scroll >= 0 else 0

        empty_menu = bool(
            menu_kind == "pc"
            and offset == 0
            and (not items or [item.upper() for item in items] == ["CANCEL"])
            and (
                any(tok in upper_text for tok in ("WITHDRAW", "RELEASE", "BOX", "PKMN", "POK"))
                or has_scroll
            )
        )
        if empty_text or empty_menu:
            entry: dict[str, Any] = {
                "key": f"pc_box:{box_num}",
                "kind": "pc_box",
                "box_num": box_num,
                "pokemon": [],
                "slots": {},
                "end_index": 0,
                "text": f"PC Box {box_num} checked: empty (0 Pokemon)",
                "turn": turn,
            }
            if party_count is not None:
                entry["party_count"] = party_count
            return self._upsert(entry)

        if menu_kind == "pc" and items:
            observed_slots: dict[int, str] = {}
            observed_cancel_idx: int | None = None
            for row_idx, item in enumerate(items):
                abs_idx = offset + row_idx
                upper_item = item.upper()
                if upper_item == "CANCEL":
                    observed_cancel_idx = abs_idx
                    continue
                if upper_item in _PC_TOP_COMMANDS:
                    continue
                match = _PC_MON_ITEM_RE.match(item)
                if match is not None:
                    observed_slots[abs_idx] = f"{match.group(1).strip()} {match.group(2).strip()}"

            if observed_slots or (observed_cancel_idx is not None and offset > 0):
                key = f"pc_box:{box_num}"
                existing = next((e for e in self.entries if e.get("key") == key), None)
                merged_slots: dict[int, str] = {}
                end_index: int | None = None
                if existing is not None:
                    prev_slots = existing.get("slots")
                    if isinstance(prev_slots, Mapping):
                        for sk, sv in prev_slots.items():
                            if isinstance(sk, str) and sk.isdigit() and isinstance(sv, str) and sv:
                                merged_slots[int(sk)] = sv
                    prev_end = existing.get("end_index")
                    if isinstance(prev_end, int) and not isinstance(prev_end, bool) and prev_end >= 0:
                        end_index = prev_end

                for abs_idx, label in observed_slots.items():
                    merged_slots[abs_idx] = label

                if observed_cancel_idx is not None:
                    end_index = observed_cancel_idx
                elif not has_scroll and observed_slots:
                    end_index = max(observed_slots) + 1

                if end_index is not None:
                    merged_slots = {k: v for k, v in merged_slots.items() if k < end_index}

                if not merged_slots:
                    return False

                ordered_indices = sorted(merged_slots)
                ordered_mons = [merged_slots[i] for i in ordered_indices]
                shown = _format_pc_mon_counts(ordered_mons)
                complete = (
                    end_index is not None
                    and len(merged_slots) == end_index
                    and all(i in merged_slots for i in range(end_index))
                )
                if complete and end_index is not None:
                    text = f"PC Box {box_num} checked: {end_index} Pokemon ({shown})"
                else:
                    text = f"PC Box {box_num} checked (partial, seen {len(ordered_mons)}+): {shown}"

                entry = {
                    "key": key,
                    "kind": "pc_box",
                    "box_num": box_num,
                    "pokemon": ordered_mons,
                    "slots": {str(i): merged_slots[i] for i in ordered_indices},
                    "text": text,
                    "turn": turn,
                }
                if end_index is not None:
                    entry["end_index"] = end_index
                if party_count is not None:
                    entry["party_count"] = party_count
                return self._upsert(entry)

        return False

    def _record_mart_stock(
        self,
        status: Mapping[str, Any],
        menu: Mapping[str, Any] | None,
        turn: int,
    ) -> bool:
        if not isinstance(menu, Mapping) or str(menu.get("kind") or "").lower() != "mart":
            return False
        raw_items = menu.get("items")
        if not isinstance(raw_items, list):
            return False
        priced: list[tuple[str, str]] = []
        for raw in raw_items:
            if not isinstance(raw, str):
                continue
            item = raw.strip()
            if not item or item.startswith("×"):
                continue
            match = _MART_PRICE_RE.match(item)
            if match is None:
                continue
            name = " ".join(match.group(1).split())
            price = re.sub(r"\s+", "", match.group(2))
            if not name or name.upper() in {"BUY", "SELL", "QUIT", "CANCEL"}:
                continue
            priced.append((name.upper(), f"{name} {price}"))
        if not priced:
            return False
        map_id = status.get("map_id")
        map_name = str(
            status.get("map_name")
            or (f"map {map_id}" if isinstance(map_id, int) else "Unknown")
        )
        key = f"mart:{map_id}" if isinstance(map_id, int) else f"mart:{map_name}"
        existing = next((e for e in self.entries if e.get("key") == key), None)
        merged: list[str] = []
        seen_names: set[str] = set()
        if existing is not None and isinstance(existing.get("items"), list):
            for prev in existing["items"]:
                if not isinstance(prev, str):
                    continue
                prev_match = _MART_PRICE_RE.match(prev)
                norm = prev_match.group(1).strip().upper() if prev_match else prev.upper()
                if norm not in seen_names:
                    seen_names.add(norm)
                    merged.append(prev)
        for norm, formatted in priced:
            if norm in seen_names:
                continue
            if len(merged) >= MAX_MART_ITEMS_PER_MAP:
                break
            seen_names.add(norm)
            merged.append(formatted)
        label = map_name if "mart" in map_name.lower() else f"{map_name} Mart"
        entry: dict[str, Any] = {
            "key": key,
            "kind": "mart",
            "map_name": map_name,
            "items": merged,
            "text": f"{label}: {', '.join(merged)}",
            "turn": turn,
        }
        if isinstance(map_id, int):
            entry["map_id"] = map_id
        return self._upsert(entry)

    def _record_blocked(
        self,
        status: Mapping[str, Any],
        pokemon: Mapping[str, Any] | None,
        screen_text: str,
        turn: int,
    ) -> bool:
        if not screen_text:
            return False
        reason = ""
        for pattern, label in _BLOCKED_PATTERNS:
            if pattern.search(screen_text):
                reason = label
                break
        if not reason:
            return False
        map_id = status.get("map_id")
        map_name = str(
            status.get("map_name")
            or (f"map {map_id}" if isinstance(map_id, int) else "Unknown")
        )
        tx, ty = _resolve_target_tile(status, pokemon)
        badges = status.get("badges")
        badge_count = len(badges) if isinstance(badges, list) else None
        if isinstance(tx, int) and isinstance(ty, int):
            key = f"blocked:{map_id}:{tx},{ty}"
            text = f"{map_name} ({tx},{ty}): {reason}"
            _, was_impassable = _tile_impassable_or_occupied(status, tx, ty)
        else:
            key = f"blocked:{map_id}:{reason}"
            text = f"{map_name}: {reason}"
            was_impassable = False
        entry: dict[str, Any] = {
            "key": key,
            "kind": "blocked",
            "map_name": map_name,
            "text": text,
            "was_impassable": was_impassable,
            "turn": turn,
        }
        if isinstance(map_id, int):
            entry["map_id"] = map_id
        if isinstance(tx, int) and isinstance(ty, int):
            entry["tx"] = tx
            entry["ty"] = ty
        if badge_count is not None:
            entry["badge_count"] = badge_count
        return self._upsert(entry)

    def observe(
        self,
        status: Mapping[str, Any],
        pokemon: Mapping[str, Any] | None = None,
        *,
        turn: int = 0,
    ) -> bool:
        if not isinstance(status, Mapping):
            return False
        raw_text = status.get("screen_text")
        screen_text = raw_text.strip() if isinstance(raw_text, str) else ""
        raw_menu = status.get("menu")
        menu: Mapping[str, Any] | None = raw_menu if isinstance(raw_menu, Mapping) else None

        explicit_box = self._update_transient_context(status, pokemon, screen_text, menu)
        changed = self._invalidate(status, pokemon)
        if explicit_box is not None:
            before_box = len(self.entries)
            self.entries = [
                item
                for item in self.entries
                if not (
                    item.get("kind") == "pc_box"
                    and isinstance(item.get("box_num"), int)
                    and item.get("box_num") != explicit_box
                )
            ]
            if len(self.entries) != before_box:
                changed = True

        if self._record_tm_incompat(status, screen_text, turn):
            changed = True
        if self._record_pc_box(status, pokemon, screen_text, menu, turn):
            changed = True
        if self._record_mart_stock(status, menu, turn):
            changed = True
        if self._record_blocked(status, pokemon, screen_text, turn):
            changed = True
        return changed

    def format_facts(self) -> str:
        if not self.entries:
            return ""
        lines = ["KNOWN FACTS:"]
        for entry in self.entries:
            text = str(entry.get("text") or "").strip()
            if text:
                lines.append(f"- {text}")
        return "\n".join(lines) if len(lines) > 1 else ""


@dataclass
class WorkingMemoryEnv:
    current_objective_key: Callable[[dict[str, Any] | None], str] = lambda _status=None: "goal"
    guidance_mode: Callable[[], str] = lambda: "walkthrough"
    milestone_definitions: Callable[[], Any] = lambda: None
    steer_max_turns: Callable[[], int] = lambda: DEFAULT_STEER_MAX_TURNS
    allow_human_steer: Callable[[], bool] = lambda: True
    factual_journal: Callable[[], bool] = lambda: False
    emit_safe: Callable[[str, dict[str, Any]], None] = lambda _kind, _payload: None
    on_dirty: Callable[[], None] = lambda: None
    steer_age: Callable[[dict[str, Any]], int] | None = None


class WorkingMemory:
    def __init__(self, env: WorkingMemoryEnv | None = None) -> None:
        self._env = env if env is not None else WorkingMemoryEnv()
        self.plan: str = ""
        self.notes: str = ""
        self.note_records: list[dict[str, Any]] = []
        self.notes_objective_key: str = ""
        self.last_completed_objective: str = ""
        self.steer_hint: dict[str, Any] | None = None
        self.memory_turn: int = 0
        self.factual_journal: FactualJournal = FactualJournal()

    def clear(self) -> None:
        self.plan = ""
        self.notes = ""
        self.note_records = []
        self.notes_objective_key = ""
        self.last_completed_objective = ""
        self.steer_hint = None
        self.memory_turn = 0
        self.factual_journal.clear()

    def serialize(self) -> dict[str, Any]:
        self.sync_records_from_notes()
        return {
            "plan": self.plan,
            "notes": self.notes,
            "note_records": [dict(item) for item in self.note_records],
            "notes_objective_key": self.notes_objective_key,
            "last_completed_objective": self.last_completed_objective,
            "steer_hint": dict(self.steer_hint) if self.steer_hint else None,
            "memory_turn": int(self.memory_turn or 0),
            "factual_journal": self.factual_journal.serialize(),
        }

    def restore(
        self,
        data: Mapping[str, Any],
        *,
        on_before_commit: Callable[[], None] | None = None,
    ) -> None:
        raw_plan = data.get("plan")
        self.plan = normalize_plan_text(raw_plan) if isinstance(raw_plan, str) else ""
        self.notes = str(data.get("notes") or "")
        self.note_records = parse_note_records(data.get("note_records"), self.notes)
        if on_before_commit is not None:
            on_before_commit()
        self.repair_fabricated_legacy_stamps()
        if self.note_records:
            self.commit_note_records()
        else:
            self.sync_records_from_notes()
        key = data.get("notes_objective_key")
        self.notes_objective_key = key if isinstance(key, str) else ""
        completed = data.get("last_completed_objective")
        self.last_completed_objective = completed if isinstance(completed, str) else ""
        self.steer_hint = parse_steer_hint(data.get("steer_hint"))
        memory_turn = data.get("memory_turn")
        self.memory_turn = (
            memory_turn if isinstance(memory_turn, int) and memory_turn >= 0 else 0
        )
        self.factual_journal.restore(data.get("factual_journal"))

    def record_texts(self) -> list[str]:
        return [str(item.get("text") or "") for item in self.note_records]

    def sync_records_from_notes(self) -> None:
        blob = str(self.notes or "").strip()
        committed = "\n".join(self.record_texts()).strip()
        if blob == committed:
            return
        self.note_records = records_from_notes_blob(self.notes)

    def commit_note_records(self) -> None:
        self.notes = "\n".join(self.record_texts()).strip()

    def strip_prefixed_notes(self, prefix: str) -> list[str]:
        kept: list[str] = []
        found: list[str] = []
        for line in self.notes.splitlines():
            if line.startswith(prefix):
                found.append(line)
            else:
                kept.append(line)
        if not found:
            return []
        self.notes = "\n".join(kept).strip()
        self.note_records = [
            item
            for item in self.note_records
            if not str(item.get("text") or "").startswith(prefix)
        ]
        self.sync_records_from_notes()
        self._env.on_dirty()
        return found

    def replace_active_records(self, active: list[dict[str, Any]]) -> None:
        rebuilt: list[dict[str, Any]] = []
        remaining = list(active)
        for item in self.note_records:
            if record_is_archived(item):
                rebuilt.append(item)
                continue
            if remaining:
                rebuilt.append(remaining.pop(0))
        rebuilt.extend(remaining)
        self.note_records = rebuilt

    def enforce_active_note_cap(self) -> None:
        active = [item for item in self.note_records if not record_is_archived(item)]
        blob = "\n".join(str(item.get("text") or "") for item in active)
        if len(blob) <= MAX_NOTES_CHARS:
            return
        truncated = blob[-MAX_NOTES_CHARS:]
        self.replace_active_records(realign_active_records(truncated, active))

    def active_note_records(self) -> list[dict[str, Any]]:
        self.sync_records_from_notes()
        return [item for item in self.note_records if not record_is_archived(item)]

    def archived_note_count(self) -> int:
        self.sync_records_from_notes()
        return sum(1 for item in self.note_records if record_is_archived(item))

    def note_age_label(self, record: Mapping[str, Any]) -> str:
        turn = record.get("turn")
        objective = record.get("objective")
        if not isinstance(turn, int) or not objective:
            return "(legacy, age unknown)"
        age = max(0, int(self.memory_turn or 0) - turn)
        unit = "turn" if age == 1 else "turns"
        if self._env.guidance_mode() == "none":
            return f"(turn {turn}, {age} {unit} ago)"
        return f"(turn {turn}, obj {objective}, {age} {unit} ago)"

    def note_entries(self) -> list[str]:
        return [str(item.get("text") or "") for item in self.active_note_records()]

    def format_plan(self) -> str:
        return f"PLAN: {self.plan}" if self.plan else ""

    def format_factual_journal(self) -> str:
        if not self._env.factual_journal():
            return ""
        return self.factual_journal.format_facts()

    def observe_state(
        self,
        status: Mapping[str, Any],
        pokemon: Mapping[str, Any] | None = None,
    ) -> bool:
        if not self._env.factual_journal():
            return False
        changed = self.factual_journal.observe(
            status,
            pokemon,
            turn=int(self.memory_turn or 0),
        )
        if changed:
            self._env.on_dirty()
        return changed

    def record_turn_facts(
        self,
        status: Mapping[str, Any],
        pokemon: Mapping[str, Any] | None = None,
    ) -> bool:
        return self.observe_state(status, pokemon)

    def format_notes(self) -> str:
        active = self.active_note_records()
        archived = self.archived_note_count()
        if not active and not archived:
            return ""
        lines: list[str] = []
        if active:
            numbered = "\n".join(
                f"{i}. {self.note_age_label(item)} {item['text']}"
                for i, item in enumerate(active, start=1)
            )
            lines.append("NOTES:\n" + numbered)
        if archived:
            noun = "note" if archived == 1 else "notes"
            lines.append(f"ARCHIVED NOTES: {archived} {noun}")
        return "\n".join(lines)

    def new_note_record(self, text: str) -> dict[str, Any]:
        return {
            "text": text,
            "turn": int(self.memory_turn or 0),
            "objective": self.notes_objective_key or self._env.current_objective_key(None),
            "archived": False,
            "source": "agent",
        }

    def objective_key_order(self) -> tuple[str, ...]:
        definitions = self._env.milestone_definitions()
        if definitions is FRLG_MILESTONES and definitions is not None:
            return tuple(str(item.key) for item in definitions)
        return OBJECTIVE_KEY_ORDER

    def completed_objective_keys(self, current_key: str) -> set[str]:
        order = self.objective_key_order()
        if current_key not in order:
            return set()
        return set(order[: order.index(current_key)])

    def objective_fields(self, key: str) -> tuple[str, ...]:
        step = STEPS.get(key)
        if step is not None:
            return (step.title, step.context, step.landmark, step.blocker, step.navigation)
        definitions = self._env.milestone_definitions()
        for item in definitions or []:
            if str(getattr(item, "key", "") or "") == key:
                label = str(getattr(item, "label", "") or "")
                goal = str(getattr(item, "goal", "") or "")
                return tuple(part for part in (label, goal) if part)
        return (key,)

    def objective_corpus(self, key: str) -> str:
        return normalize_objective_text(" ".join((key, *self.objective_fields(key))))

    def objective_reference_phrases(self, key: str) -> set[str]:
        phrases: set[str] = set()
        if "-" in key:
            phrases.add(normalize_objective_text(key))
            phrases.add(normalize_objective_text(key.replace("-", " ")))
        fields = self.objective_fields(key)
        title = fields[0] if fields else ""
        title_norm = normalize_objective_text(title)
        if title_norm:
            phrases.add(title_norm)
        words = title_norm.split()
        for size in range(2, len(words) + 1):
            for index in range(0, len(words) - size + 1):
                gram = words[index : index + size]
                if all(word in OBJECTIVE_GENERIC_WORDS for word in gram):
                    continue
                phrases.add(" ".join(gram))
        for raw in re.findall(r"[A-Za-z0-9]+", title):
            token = normalize_objective_text(raw)
            if (
                token
                and raw[:1].isupper()
                and token not in OBJECTIVE_GENERIC_WORDS
                and (len(token) >= 4 or any(ch.isdigit() for ch in token))
            ):
                phrases.add(token)
        return {phrase for phrase in phrases if phrase}

    def later_objective_corpus(self, current_key: str) -> str:
        order = self.objective_key_order()
        if current_key not in order:
            return self.objective_corpus(current_key) if current_key else ""
        return " ".join(
            self.objective_corpus(key) for key in order[order.index(current_key) :]
        )

    def phrase_still_needed(self, phrase: str, later_corpus: str) -> bool:
        if not later_corpus or not phrase:
            return False
        if objective_text_has_phrase(later_corpus, phrase):
            return True
        words = [
            word
            for word in phrase.split()
            if word not in OBJECTIVE_GENERIC_WORDS
            and (len(word) >= 4 or any(ch.isdigit() for ch in word))
        ]
        return bool(words) and all(
            objective_text_has_phrase(later_corpus, word) for word in words
        )

    def legacy_note_mentions_completed(
        self, text: str, completed_keys: set[str], current_key: str
    ) -> bool:
        blob = str(text or "")
        note = normalize_objective_text(blob)
        if not completed_keys:
            return False
        for key in completed_keys:
            if "-" in key and re.search(rf"\b{re.escape(key)}\b", blob, re.IGNORECASE):
                return True
        if not note:
            return False
        later_corpus = self.later_objective_corpus(current_key)
        for key in completed_keys:
            for phrase in self.objective_reference_phrases(key):
                if self.phrase_still_needed(phrase, later_corpus):
                    continue
                if objective_text_has_phrase(note, phrase):
                    return True
        return False

    def repair_fabricated_legacy_stamps(self) -> int:
        self.sync_records_from_notes()
        groups: dict[tuple[int, str], list[dict[str, Any]]] = {}
        for item in self.note_records:
            if item.get("source") == "human" or not record_has_stamp(item):
                continue
            key = (int(item["turn"]), str(item["objective"]))
            groups.setdefault(key, []).append(item)
        reverted = 0
        for item in self.note_records:
            if item.get("source") == "human":
                continue
            stamped = record_has_stamp(item)
            source = item.get("source")
            fabricated = source == "legacy" and (
                stamped
                or isinstance(item.get("turn"), int)
                or bool(item.get("objective"))
            )
            if not fabricated and stamped and source != "agent":
                siblings = groups.get((int(item["turn"]), str(item["objective"])), [])
                fabricated = len(siblings) >= 2 and all(
                    sibling.get("source") != "agent" for sibling in siblings
                )
            if not fabricated:
                continue
            item["turn"] = None
            item["objective"] = None
            item["source"] = "legacy"
            item["archived"] = False
            reverted += 1
        if reverted:
            self._env.on_dirty()
            self._env.emit_safe(
                "lifecycle",
                {"status": "notes_legacy_repaired", "count": reverted},
            )
        return reverted

    def archive_legacy_notes(
        self, objective_key: str, completed_keys: set[str]
    ) -> None:
        if not objective_key and not completed_keys:
            return
        self.repair_fabricated_legacy_stamps()
        self.sync_records_from_notes()
        archived = 0
        for item in self.note_records:
            if record_is_archived(item):
                continue
            stamped = isinstance(item.get("objective"), str) and bool(item.get("objective"))
            if stamped and item.get("source") != "legacy":
                if item.get("objective") in completed_keys:
                    item["archived"] = True
                    archived += 1
                continue
            if (
                record_is_legacy(item)
                and completed_keys
                and self.legacy_note_mentions_completed(
                    str(item.get("text") or ""), completed_keys, objective_key
                )
            ):
                item["archived"] = True
                item["source"] = "legacy"
                item["turn"] = None
                item["objective"] = None
                archived += 1
        if archived:
            self._env.on_dirty()
            self._env.emit_safe(
                "lifecycle",
                {
                    "status": "notes_archived",
                    "count": archived,
                    "objective": objective_key,
                    "reason": "legacy",
                },
            )

    def archive_notes_for_objective(self, old_key: str, new_key: str) -> int:
        self.sync_records_from_notes()
        archived = 0
        for item in self.note_records:
            if record_is_archived(item):
                continue
            objective = item.get("objective")
            if item.get("source") == "legacy" or not objective:
                continue
            if objective == old_key:
                item["archived"] = True
                archived += 1
        if archived:
            self._env.on_dirty()
            self._env.emit_safe(
                "lifecycle",
                {
                    "status": "notes_archived",
                    "count": archived,
                    "objective": old_key,
                    "next_objective": new_key,
                },
            )
        return archived

    def steer_age(self, hint: dict[str, Any]) -> int:
        created = hint.get("turn")
        if not isinstance(created, int):
            created = 0
        return max(0, int(self.memory_turn or 0) - created)

    def _effective_steer_age(self, hint: dict[str, Any]) -> int:
        if self._env.steer_age is not None:
            return self._env.steer_age(hint)
        return self.steer_age(hint)

    def expire_steer(self, reason: str) -> None:
        hint = self.steer_hint
        if hint is None:
            return
        self._env.emit_safe(
            "lifecycle",
            {
                "status": "steer_expired",
                "reason": reason,
                "age": self._effective_steer_age(hint),
                "text": str(hint.get("text") or "")[:160],
            },
        )
        self.steer_hint = None
        self._env.on_dirty()

    def accept_steer(self, messages: list[str], objective_key: str) -> None:
        if not self._env.allow_human_steer():
            return
        text = " | ".join(item.strip() for item in messages if str(item).strip())
        if not text:
            return
        if self.steer_hint is not None:
            self.expire_steer("replaced")
        self.steer_hint = {
            "text": text,
            "turn": int(self.memory_turn or 0),
            "objective": objective_key,
            "urgent": True,
        }
        self._env.on_dirty()

    def sync_memory_lifecycle(
        self,
        objective_key: str,
        status: dict[str, Any] | None = None,
        objective: Any = None,
    ) -> None:
        key = objective_key or self._env.current_objective_key(status)
        previous = self.notes_objective_key
        if previous and key and key != previous:
            self.last_completed_objective = previous
            self.archive_notes_for_objective(previous, key)
            if self.steer_hint is not None:
                self.expire_steer("objective")
        if key:
            self.notes_objective_key = key
        self.archive_legacy_notes(key, self.completed_objective_keys(key))
        hint = self.steer_hint
        if hint is None:
            return
        hint_key = str(hint.get("objective") or "")
        if hint_key and key and hint_key != key:
            self.expire_steer("objective")
            return
        if self._effective_steer_age(hint) >= self._env.steer_max_turns():
            self.expire_steer("turns")

    def format_steer_observation(self, steer: list[str] | None) -> str:
        if not self._env.allow_human_steer():
            return ""
        if steer:
            return (
                "!! HUMAN STEER (a person is watching — follow this instruction NOW, "
                "above the GOAL): " + " | ".join(steer)
            )
        hint = self.steer_hint
        if hint is None:
            return ""
        text = str(hint.get("text") or "")
        age = self._effective_steer_age(hint)
        if hint.get("urgent"):
            hint["urgent"] = False
            return (
                "!! HUMAN STEER (a person is watching — follow this instruction NOW, "
                "above the GOAL): " + text
            )
        unit = "turn" if age == 1 else "turns"
        return f"HUMAN HINT ({age} {unit} ago, human steer): {text}"

    def tool_note(self, args: dict[str, Any] | str) -> dict[str, Any]:
        if isinstance(args, str):
            args = {"text": args}
        if not isinstance(args, dict):
            args = {}
        op = str(args.get("op") or "add").strip().lower()
        if op == "append":
            op = "add"
        text = normalize_note_text(str(args.get("text") or ""))
        self.sync_records_from_notes()
        if op == "add":
            if text:
                self.note_records.append(self.new_note_record(text))
            self.enforce_active_note_cap()
            self.commit_note_records()
            self._env.on_dirty()
            return {"saved": True}
        if op not in {"replace", "delete"}:
            return {"error": f"unknown note op: {op}"}
        active = self.active_note_records()
        index, error = validate_note_index(args.get("index"), len(active))
        if error is not None or index is None:
            return error or {"error": "note index is required"}
        target = active[index - 1]
        record_at = next(
            i for i, item in enumerate(self.note_records) if item is target
        )
        if op == "replace":
            if not text:
                return {"error": "replace requires text"}
            updated = [dict(item) for item in self.note_records]
            updated[record_at] = self.new_note_record(text)
            active_joined = "\n".join(
                item["text"] for item in updated if not record_is_archived(item)
            ).strip()
            if len(active_joined) > MAX_NOTES_CHARS:
                return {
                    "error": (
                        f"replacement exceeds the {MAX_NOTES_CHARS}-character note cap"
                    )
                }
            self.note_records = updated
            self.commit_note_records()
            self._env.on_dirty()
            return {"replaced": index}
        del self.note_records[record_at]
        self.commit_note_records()
        self._env.on_dirty()
        return {"deleted": index}

    def enforce_active_note_count(self, max_active: int = MAX_ACTIVE_NOTES) -> None:
        active = [item for item in self.note_records if not record_is_archived(item)]
        if len(active) <= max_active:
            return
        self.replace_active_records(active[-max_active:])

    def tool_update_memory(
        self,
        *,
        plan: Any = None,
        note_op: Any = None,
        note_index: Any = None,
        note_text: Any = None,
    ) -> dict[str, Any]:
        if plan is not None and not isinstance(plan, str):
            return {"error": "plan must be a string"}
        if note_text is not None and not isinstance(note_text, str):
            return {"error": "note_text must be a string"}
        if note_op is not None and not isinstance(note_op, str):
            return {"error": "note_op must be a string"}

        resolved_op: str | None = None
        if isinstance(note_op, str) and note_op.strip():
            resolved_op = note_op.strip().lower()
            if resolved_op == "append":
                resolved_op = "add"
        elif note_text is not None:
            resolved_op = "add"

        if plan is None and resolved_op is None:
            return {"error": "update_memory requires plan or note_op"}

        self.sync_records_from_notes()
        note_result: dict[str, Any] | None = None
        if resolved_op is not None:
            cleaned_text = normalize_note_text(note_text or "")
            if resolved_op == "add":
                if not cleaned_text:
                    return {"error": "note_text is required for add"}
            elif resolved_op in {"replace", "delete"}:
                active = self.active_note_records()
                index, err = validate_note_index(note_index, len(active))
                if err is not None or index is None:
                    return err or {"error": "note index is required"}
                if resolved_op == "replace" and not cleaned_text:
                    return {"error": "replace requires note_text"}
                if resolved_op == "replace":
                    if len(cleaned_text) > MAX_NOTES_CHARS:
                        return {
                            "error": (
                                f"replacement note ({len(cleaned_text)} chars) exceeds the "
                                f"{MAX_NOTES_CHARS}-character note cap"
                            )
                        }
            else:
                return {"error": f"unknown note_op: {resolved_op}"}

        if plan is not None:
            self.plan = normalize_plan_text(plan)

        if resolved_op == "add":
            cleaned_text = normalize_note_text(note_text or "")
            self.note_records.append(self.new_note_record(cleaned_text))
            self.enforce_active_note_count(MAX_ACTIVE_NOTES)
            self.enforce_active_note_cap()
            self.commit_note_records()
            note_result = {"saved": True}
        elif resolved_op in {"replace", "delete"}:
            active = self.active_note_records()
            index, _ = validate_note_index(note_index, len(active))
            assert index is not None
            target = active[index - 1]
            record_at = next(
                i for i, item in enumerate(self.note_records) if item is target
            )
            if resolved_op == "replace":
                cleaned_text = normalize_note_text(note_text or "")
                other_active: list[tuple[int, int, dict[str, Any]]] = []
                active_idx = 0
                for pos, item in enumerate(self.note_records):
                    if record_is_archived(item):
                        continue
                    active_idx += 1
                    if pos != record_at:
                        other_active.append((active_idx, pos, item))
                self.note_records[record_at] = self.new_note_record(cleaned_text)
                archived_indices: list[int] = []

                def _active_joined_len() -> int:
                    return len(
                        "\n".join(
                            str(item.get("text") or "")
                            for item in self.note_records
                            if not record_is_archived(item)
                        ).strip()
                    )

                if _active_joined_len() > MAX_NOTES_CHARS:
                    other_active.sort(
                        key=lambda entry: (
                            entry[2]["turn"]
                            if isinstance(entry[2].get("turn"), int)
                            else -1,
                            entry[0],
                        )
                    )
                    for active_pos, rec_pos, _item in other_active:
                        if _active_joined_len() <= MAX_NOTES_CHARS:
                            break
                        self.note_records[rec_pos]["archived"] = True
                        archived_indices.append(active_pos)
                self.commit_note_records()
                note_result = {"replaced": index}
                if archived_indices:
                    note_result["archived_count"] = len(archived_indices)
                    note_result["archived_indices"] = archived_indices
            else:
                del self.note_records[record_at]
                self.commit_note_records()
                note_result = {"deleted": index}

        self._env.on_dirty()
        result: dict[str, Any] = {
            "updated": True,
            "plan": self.plan,
            "active_notes": len(self.active_note_records()),
        }
        if note_result is not None:
            result["note"] = note_result
        return result
