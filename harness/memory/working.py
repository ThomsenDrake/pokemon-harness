"""Working memory for stamped notes, legacy repair/archiving, and human steering."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from harness.memory.diagnostics import CIRCUIT_BREAKER_PREFIX
from harness.meta import FRLG_MILESTONES
from harness.objectives import STEPS

MAX_NOTES_CHARS = 1200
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


@dataclass
class WorkingMemoryEnv:
    current_objective_key: Callable[[dict[str, Any] | None], str] = lambda _status=None: "goal"
    guidance_mode: Callable[[], str] = lambda: "walkthrough"
    milestone_definitions: Callable[[], Any] = lambda: None
    steer_max_turns: Callable[[], int] = lambda: DEFAULT_STEER_MAX_TURNS
    allow_human_steer: Callable[[], bool] = lambda: True
    emit_safe: Callable[[str, dict[str, Any]], None] = lambda _kind, _payload: None
    on_dirty: Callable[[], None] = lambda: None
    steer_age: Callable[[dict[str, Any]], int] | None = None


class WorkingMemory:
    def __init__(self, env: WorkingMemoryEnv | None = None) -> None:
        self._env = env if env is not None else WorkingMemoryEnv()
        self.notes: str = ""
        self.note_records: list[dict[str, Any]] = []
        self.notes_objective_key: str = ""
        self.last_completed_objective: str = ""
        self.steer_hint: dict[str, Any] | None = None
        self.memory_turn: int = 0

    def clear(self) -> None:
        self.notes = ""
        self.note_records = []
        self.notes_objective_key = ""
        self.last_completed_objective = ""
        self.steer_hint = None
        self.memory_turn = 0

    def serialize(self) -> dict[str, Any]:
        self.sync_records_from_notes()
        return {
            "notes": self.notes,
            "note_records": [dict(item) for item in self.note_records],
            "notes_objective_key": self.notes_objective_key,
            "last_completed_objective": self.last_completed_objective,
            "steer_hint": dict(self.steer_hint) if self.steer_hint else None,
            "memory_turn": int(self.memory_turn or 0),
        }

    def restore(
        self,
        data: Mapping[str, Any],
        *,
        on_before_commit: Callable[[], None] | None = None,
    ) -> None:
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
