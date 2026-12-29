"""Meta-harness: read-only milestone tracking plus opt-in recovery supervision.

Splits game-aware supervision derived from RAM (via the env `status` block)
into two explicit collaborators composed behind `MetaHarness`:

- **`MilestoneTracker`** (read-only telemetry & progression): owns Gen 1 and
  FRLG milestone definitions, ordered progression & RAM catch-up, story-flag
  reconciliation, blackout detection, `stop_after_badge` detection, and
  read-only `milestone` trace event emission. Has zero checkpoint/rollback
  logic and zero LLM model-switching logic.
- **`RollbackSupervisor`** (opt-in assisted recovery & model escalation): owns
  savestate checkpoint saves, blackout/stagnation auto-rollback (gated by
  `auto_rollback`), rollback budgets, and turn-threshold model escalation
  (gated by `escalation_model`).
- **`MetaHarness`** (backward-compatible facade): composes `MilestoneTracker`
  and `RollbackSupervisor`, and gates walkthrough/chapter/none guidance via
  `guidance_mode`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterator

from harness.objectives import Guidance, Objective, select

if TYPE_CHECKING:
    from harness.config import GuidanceMode, HarnessConfig

Status = dict[str, Any]


class _UnsetType:
    pass


_UNSET = _UnsetType()


def _map_id(status: Status) -> int | None:
    return status.get("map_id")


def _party(status: Status) -> list[dict[str, Any]]:
    return status.get("party") or []


def _max_level(status: Status) -> int:
    return max((mon.get("level") or 0 for mon in _party(status)), default=0)


def _has_real_pokemon(status: Status) -> bool:
    """A genuinely owned Pokemon, not a transient party-count flicker.

    The wPartyCount byte briefly reads 1 during acquisition before the mon's
    species/level are written, so gate on a real (level >= 1) Pokemon.
    """
    return any((mon.get("level") or 0) >= 1 for mon in _party(status))


def _story(status: Status) -> dict[str, Any] | None:
    story = status.get("story")
    return story if isinstance(story, dict) else None


def _story_got_starter(status: Status) -> bool:
    story = _story(status)
    return bool(story and story.get("got_starter"))


def _starter_obtained(status: Status) -> bool:
    return _has_real_pokemon(status) or _story_got_starter(status)


def _parcel_received(status: Status) -> bool:
    story = _story(status)
    if story is not None and story.get("oaks_parcel") in ("received", "delivered"):
        return True
    if "Oak's Parcel" in (status.get("key_items") or []):
        return True
    return any(
        isinstance(item, dict) and item.get("id") == 0x46
        for item in (status.get("bag") or [])
    )


def _parcel_delivered(status: Status) -> bool | None:
    """True/False from Gen 1 story flags; None when those flags are unavailable."""
    story = _story(status)
    if story is None:
        return None
    if story.get("got_pokedex") or story.get("oaks_parcel") == "delivered":
        return True
    if "Pokedex" in (status.get("key_items") or []):
        return True
    return any(
        isinstance(item, dict) and item.get("id") == 0x09
        for item in (status.get("bag") or [])
    )


def _deliver_parcel_reached(status: Status, done: set[str]) -> bool:
    delivered = _parcel_delivered(status)
    if delivered is not None:
        return delivered
    # Fire Red / unlabeled .sym: keep the lab-entry heuristic.
    return "viridian-city" in done and _map_id(status) == 40


@dataclass(frozen=True)
class Milestone:
    key: str
    label: str
    goal: str
    check: Callable[[Status, set[str]], bool]


MILESTONES: list[Milestone] = [
    Milestone(
        "leave-bedroom",
        "Leave the bedroom",
        "You are in your bedroom upstairs. Walk to the staircase in the TOP-RIGHT corner "
        "of the room and step onto it to go downstairs.",
        lambda s, done: _map_id(s) == 37,
    ),
    Milestone(
        "exit-house",
        "Step outside",
        "You are downstairs in your house. Walk DOWN/south to the door mat at the bottom "
        "edge and step outside into Pallet Town.",
        lambda s, done: _map_id(s) == 0,
    ),
    Milestone(
        "get-starter",
        "Get a starter Pokemon",
        "Pallet Town's opening to Route 1 is a gap in the trees on the TOP edge around "
        "x=10, y=0. Walk to x=10 first (do NOT re-enter any house), then keep going UP. "
        "Professor Oak will stop you and bring you to his lab. Advance dialogue with A. "
        "In the lab, the three pokeballs sit ON the table at (6,3), (7,3), (8,3). Choose "
        "SQUIRTLE (strong against the first gym): goto(7,4) — one tile BELOW the middle "
        "ball — then move UP once to face it, and call take_starter() to pick it up "
        "(it confirms YES and declines the nickname for you — do NOT mash A). Your rival "
        "will then challenge you — fight with battle_move(1) until it ends; win or lose, "
        "the story continues.",
        lambda s, done: _starter_obtained(s),
    ),
    Milestone(
        "route-1",
        "Reach Route 1",
        "Leave Oak's lab (exit mat at the bottom), then head to Pallet Town's north "
        "opening (top edge around x=10) and walk UP onto Route 1. Fight wild Pokemon "
        "you meet with battle_move(1) for experience.",
        lambda s, done: _map_id(s) == 12,
    ),
    Milestone(
        "viridian-city",
        "Reach Viridian City",
        "Walk north through Route 1 (follow the path, hop down ledges only if they lead "
        "north) until you enter Viridian City.",
        lambda s, done: _map_id(s) == 1,
    ),
    Milestone(
        "deliver-parcel",
        "Deliver Oak's Parcel",
        "If KEY ITEMS does not list Oak's Parcel, enter the Viridian City POKE MART "
        "(blue roof, east side) so the clerk can hand it to you. While holding the "
        "parcel, go to Oak's Lab in Pallet Town (south through Route 1), stand facing "
        "Professor Oak, and press A to deliver the parcel and receive the Pokedex.",
        _deliver_parcel_reached,
    ),
    Milestone(
        "route-2",
        "Head north to Route 2",
        "Return north to Viridian City (heal at the Pokemon Center, red roof, if hurt). "
        "Then walk north out of the city onto Route 2.",
        lambda s, done: "deliver-parcel" in done and _map_id(s) in (13, 50),
    ),
    Milestone(
        "viridian-forest",
        "Enter Viridian Forest",
        "Walk north on Route 2 and through the gate building into Viridian Forest.",
        lambda s, done: _map_id(s) == 51,
    ),
    Milestone(
        "pewter-city",
        "Reach Pewter City",
        "Navigate north through Viridian Forest's winding paths (trainers will battle you "
        "— use battle_move with your strongest move; Bubble or Water Gun if you have it). "
        "Exit the north gate and continue to Pewter City.",
        lambda s, done: _map_id(s) == 2,
    ),
    Milestone(
        "ready-for-gym",
        "Train to level 10+",
        "Before the gym, make sure your lead Pokemon is at least level 10 (Squirtle learns "
        "Bubble at 8). If under-leveled, fight wild Pokemon in the grass south of Pewter "
        "City. Heal at the Pokemon Center when below half HP.",
        lambda s, done: "pewter-city" in done and _max_level(s) >= 10,
    ),
    Milestone(
        "pewter-gym",
        "Enter Pewter Gym",
        "Heal at the Pokemon Center first. The gym is the grey building in the north-west "
        "of Pewter City. Walk in.",
        lambda s, done: _map_id(s) == 54,
    ),
    Milestone(
        "boulder-badge",
        "Beat Brock — Boulder Badge",
        "Walk north past (or through) the junior trainer to Brock and talk to him to start "
        "the fight. His Geodude and Onix are Rock/Ground: water moves (Bubble/Water Gun) do "
        "4x damage. Use battle_move on your water move every turn. If a Pokemon faints, the "
        "next one is sent out automatically — keep fighting.",
        lambda s, done: "Boulder" in (s.get("badges") or []),
    ),
]


# Gen 1 badge order. Fire Red uses the same names, so one list drives both games.
BADGE_ORDER: tuple[str, ...] = (
    "Boulder",
    "Cascade",
    "Thunder",
    "Rainbow",
    "Soul",
    "Marsh",
    "Volcano",
    "Earth",
)
# Hall of Fame / Champion's Room: Gen 1 map ids, then FRLG (group << 8 | num).
_HALL_OF_FAME_MAPS = frozenset({118, 336})
_CHAMPION_ROOM_MAPS = frozenset({120, 335})
END_GOAL = "End goal: beat the Elite Four."
DEFAULT_EVAL_GOAL = "Beat the Pokemon League (8 Badges + Elite Four + Champion)"
# Badge / league goals stay coarse so the observation stays cheap.
POST_BOULDER_MILESTONES: list[Milestone] = [
    Milestone(
        "cascade-badge",
        "Cascade Badge",
        "Misty in Cerulean City, east through Mt. Moon via Route 3.",
        lambda s, done: "Cascade" in (s.get("badges") or []),
    ),
    Milestone(
        "thunder-badge",
        "Thunder Badge",
        "Lt. Surge in Vermilion City, south of Cerulean.",
        lambda s, done: "Thunder" in (s.get("badges") or []),
    ),
    Milestone(
        "rainbow-badge",
        "Rainbow Badge",
        "Erika in Celadon City.",
        lambda s, done: "Rainbow" in (s.get("badges") or []),
    ),
    Milestone(
        "soul-badge",
        "Soul Badge",
        "Koga in Fuchsia City.",
        lambda s, done: "Soul" in (s.get("badges") or []),
    ),
    Milestone(
        "marsh-badge",
        "Marsh Badge",
        "Sabrina in Saffron City.",
        lambda s, done: "Marsh" in (s.get("badges") or []),
    ),
    Milestone(
        "volcano-badge",
        "Volcano Badge",
        "Blaine on Cinnabar Island.",
        lambda s, done: "Volcano" in (s.get("badges") or []),
    ),
    Milestone(
        "earth-badge",
        "Earth Badge",
        "Giovanni in Viridian City Gym.",
        lambda s, done: "Earth" in (s.get("badges") or []),
    ),
    Milestone(
        "elite-four",
        "Elite Four",
        "Victory Road and the Elite Four at Indigo Plateau.",
        lambda s, done: _elite_four_beaten(s),
    ),
    Milestone(
        "champion",
        "Champion",
        "Beat the Champion in the Pokemon League.",
        lambda s, done: _champion_beaten(s),
    ),
]
POST_BOULDER_KEYS = frozenset(m.key for m in POST_BOULDER_MILESTONES)
MILESTONES.extend(POST_BOULDER_MILESTONES)

# Map ids that prove how far a pre-badge save has already gone. Gen 1 and Fire Red
# ids do not overlap, so one table covers both journeys. Route 22 stays with
# Viridian: it is reachable before Oak's parcel.
_HOUSE_1F_MAPS = frozenset({37, 1024})
_LEFT_HOUSE_MAPS = frozenset({0, 39, 40, 768, 1026, 1027})
_ROUTE1_MAPS = frozenset({12, 787})
_VIRIDIAN_MAPS = frozenset({1, 33, 41, 42, 43, 44, 45, 769, 809, 1280, 1281, 1282, 1283, 1284, 1285, 7168})
_ROUTE2_MAPS = frozenset({13, 46, 48, 49, 50, 788, 3840, 3841, 3842})
_FOREST_MAPS = frozenset({47, 51, 256, 3843})
_PEWTER_MAPS = frozenset({2, 52, 53, 55, 56, 57, 58, 770, 1536, 1537, 1539, 1540, 1541, 1542, 1543})
_PEWTER_GYM_MAPS = frozenset({54, 1538})
_EARLY_MAPS = (
    frozenset({38, 1025})
    | _HOUSE_1F_MAPS
    | _LEFT_HOUSE_MAPS
    | _ROUTE1_MAPS
    | _VIRIDIAN_MAPS
    | _ROUTE2_MAPS
    | _FOREST_MAPS
    | _PEWTER_MAPS
    | _PEWTER_GYM_MAPS
)
_PRE_BADGE_ORDER = (
    "leave-bedroom",
    "exit-house",
    "get-starter",
    "route-1",
    "viridian-city",
    "deliver-parcel",
    "route-2",
    "viridian-forest",
    "pewter-city",
    "ready-for-gym",
    "pewter-gym",
    "boulder-badge",
)


def _champion_beaten(status: Status) -> bool:
    if status.get("champion") is True:
        return True
    return _map_id(status) in _HALL_OF_FAME_MAPS


def _elite_four_beaten(status: Status) -> bool:
    if _champion_beaten(status):
        return True
    return _map_id(status) in _CHAMPION_ROOM_MAPS


def _owned_badges(status: Status) -> set[str]:
    """Badge bits only. Gym-defeat events fire before the badge is awarded."""
    return {str(name) for name in (status.get("badges") or [])}


def _keys_through(order: tuple[str, ...], last_key: str) -> set[str]:
    proven: set[str] = set()
    for key in order:
        proven.add(key)
        if key == last_key:
            break
    return proven


def _past_pewter(map_id: int | None) -> bool:
    """True for maps that a no-badge save can only occupy after Pewter."""
    if map_id is None or map_id in _EARLY_MAPS:
        return False
    # Gen 1 ids stay below 256. Fire Red ids for the early route are listed above;
    # later Kanto maps are 256+ and are not in _EARLY_MAPS. Link rooms are 0-4 and
    # are not past Pewter.
    if map_id < 256:
        return map_id >= 3
    return map_id >= 256


def ram_proven_milestones(status: Status) -> set[str]:
    """Milestone keys the current RAM already proves, even if the reached list is empty."""
    if not status or status.get("game_started") is False:
        return set()
    badges = _owned_badges(status)
    if badges or _champion_beaten(status):
        proven = set(_PRE_BADGE_ORDER)
        for name in BADGE_ORDER[1:]:
            if name not in badges and not _champion_beaten(status):
                break
            proven.add(f"{name.lower()}-badge")
        if _elite_four_beaten(status):
            proven.add("elite-four")
        if _champion_beaten(status):
            proven.add("champion")
        return proven

    proven: set[str] = set()
    map_id = _map_id(status)
    starter = _starter_obtained(status)
    if starter:
        proven |= _keys_through(_PRE_BADGE_ORDER, "get-starter")
    elif map_id in _HOUSE_1F_MAPS:
        proven.add("leave-bedroom")
    elif map_id in _LEFT_HOUSE_MAPS:
        proven |= _keys_through(_PRE_BADGE_ORDER, "exit-house")

    if not starter:
        return _apply_story_flags(status, proven)
    if map_id in _ROUTE1_MAPS:
        proven |= _keys_through(_PRE_BADGE_ORDER, "route-1")
    elif map_id in _VIRIDIAN_MAPS:
        proven |= _keys_through(_PRE_BADGE_ORDER, "viridian-city")
    elif map_id in _ROUTE2_MAPS:
        proven |= _keys_through(_PRE_BADGE_ORDER, "route-2")
    elif map_id in _FOREST_MAPS:
        proven |= _keys_through(_PRE_BADGE_ORDER, "viridian-forest")
    elif map_id in _PEWTER_MAPS or map_id in _PEWTER_GYM_MAPS or _past_pewter(map_id):
        proven |= _keys_through(_PRE_BADGE_ORDER, "pewter-city")
        if map_id in _PEWTER_GYM_MAPS or _past_pewter(map_id) or _max_level(status) >= 10:
            proven.add("ready-for-gym")
        if map_id in _PEWTER_GYM_MAPS or _past_pewter(map_id):
            proven.add("pewter-gym")
    elif _max_level(status) >= 10 and "pewter-city" in proven:
        proven.add("ready-for-gym")
    return _apply_story_flags(status, proven)


_PRE_BADGE_FROM_PARCEL = _PRE_BADGE_ORDER[_PRE_BADGE_ORDER.index("deliver-parcel") :]
_PRE_BADGE_FROM_STARTER = _PRE_BADGE_ORDER[_PRE_BADGE_ORDER.index("get-starter") :]


def _apply_story_flags(status: Status, proven: set[str]) -> set[str]:
    """Story flags beat map heuristics for starter / parcel / Pokédex progress."""
    if _story(status) is None:
        return proven
    delivered = bool(_parcel_delivered(status))
    if delivered:
        proven |= _keys_through(_PRE_BADGE_ORDER, "deliver-parcel")
    elif _parcel_received(status):
        proven |= _keys_through(_PRE_BADGE_ORDER, "viridian-city")
    if not delivered:
        proven -= set(_PRE_BADGE_FROM_PARCEL)
    return proven


def contradicted_reached_keys(status: Status, reached: list[str]) -> list[str]:
    """Reached keys that Gen 1 event flags / badges say are not actually done."""
    if not status or status.get("game_started") is False:
        return []
    reached_set = set(reached)
    drop: list[str] = []
    badges = _owned_badges(status)
    champion = _champion_beaten(status)
    story = _story(status)

    if story is not None and not badges and not champion:
        if not _starter_obtained(status):
            drop.extend(key for key in _PRE_BADGE_FROM_STARTER if key in reached_set)
        elif not _parcel_delivered(status):
            drop.extend(key for key in _PRE_BADGE_FROM_PARCEL if key in reached_set)

    if not champion:
        missing_earlier = False
        for name in BADGE_ORDER:
            key = f"{name.lower()}-badge"
            if name not in badges:
                missing_earlier = True
            if missing_earlier and key in reached_set and key not in drop:
                drop.append(key)
        if missing_earlier:
            for key in ("elite-four", "champion"):
                if key in reached_set and key not in drop:
                    drop.append(key)
    elif "champion" in reached_set and not champion:
        drop.append("champion")
    return drop


# Pokemon Fire Red (Gen 3) journey. Same keys/labels as MILESTONES (so the UI journey
# tracker is unchanged), but checks use FRLG map ids and the prompts avoid Gen-1-specific
# tile coordinates (the FRLG house/lab layouts differ). FRLG map id = (group << 8) | num;
# ids confirmed from env.pokefirered_names: house 1F=1024, Pallet=768, Oak's lab=1027,
# Route 1=787, Viridian=769, Route 2=788, Viridian Forest=256, Pewter=770, Pewter gym=1538.
FRLG_MILESTONES: list[Milestone] = [
    Milestone(
        "leave-bedroom", "Leave the bedroom",
        "You start in your bedroom upstairs. The staircase exit is exactly at (10,2). "
        "Call goto(10,2) to step onto it; if you arrive but the map does not change, "
        "move DOWN once to trigger the stairs.",
        lambda s, done: _map_id(s) == 1024,
    ),
    Milestone(
        "exit-house", "Step outside",
        "You are on the ground floor. The front door is at the bottom; use goto(4,8) "
        "or goto(5,8), then move DOWN once to step outside into Pallet Town.",
        lambda s, done: _map_id(s) == 768,
    ),
    Milestone(
        "get-starter", "Get a starter Pokemon",
        "If you are inside a house, leave it first: use the listed EXITS at the bottom "
        "(in your house, goto(4,8) or goto(5,8), then move DOWN). Once outside in Pallet "
        "Town, go to the north approach at (12,1), then press A through Professor Oak's "
        "scene until you are in his lab. In the lab, Squirtle is selected from the middle "
        "pokeball by standing at (9,5) and calling take_starter(). If a rival battle "
        "follows, fight with battle_move(1); win or lose, the story goes on.",
        lambda s, done: _has_real_pokemon(s),
    ),
    Milestone(
        "route-1", "Reach Route 1",
        "If you are inside Oak's lab (map 1027), leave through the bottom door: goto(6,12) "
        "or goto(7,12), then move DOWN once. If you are already outside in Pallet Town "
        "(map 768), do NOT go back to the lab or house exits. Go straight to the north "
        "approach with goto(12,1) or goto(13,1), pressing A if a town NPC text box opens, "
        "then keep moving UP onto Route 1. If a wild Pokemon appears, prefer run_away(); "
        "if escape fails, call run_away() again or use battle_move(1).",
        lambda s, done: _map_id(s) == 787,
    ),
    Milestone(
        "viridian-city", "Reach Viridian City",
        "Route 1 is S-shaped with north-blocking ledges. Use these waypoints in order: "
        "from the south entrance goto(13,32), then goto(8,27), then goto(13,27), then "
        "goto(13,21), then continue around the next ledges toward the top edge and move "
        "UP into Viridian City. If a wild Pokemon interrupts a waypoint, use run_away() "
        "until escaped, then call the same waypoint again.",
        lambda s, done: _map_id(s) == 769,
    ),
    Milestone(
        "deliver-parcel", "Deliver Oak's Parcel",
        "In Viridian City the Poke Mart clerk gives you Oak's Parcel. Walk back south "
        "through Route 1 to Pallet Town and into Oak's lab; talk to Oak to deliver it and "
        "get the Pokedex.",
        lambda s, done: "viridian-city" in done and _map_id(s) == 1027,
    ),
    Milestone(
        "route-2", "Head north to Route 2",
        "Return north to Viridian City (heal at the Pokemon Center if hurt), then walk "
        "north out of the city onto Route 2.",
        lambda s, done: "deliver-parcel" in done and _map_id(s) == 788,
    ),
    Milestone(
        "viridian-forest", "Enter Viridian Forest",
        "Go north on Route 2 and through the gate into Viridian Forest.",
        lambda s, done: _map_id(s) == 256,
    ),
    Milestone(
        "pewter-city", "Reach Pewter City",
        "Navigate north through Viridian Forest (trainers will battle you — use your "
        "strongest move) and continue to Pewter City.",
        lambda s, done: _map_id(s) == 770,
    ),
    Milestone(
        "ready-for-gym", "Train to level 10+",
        "Before the gym, get your lead Pokemon to at least level 10. Fight wild Pokemon if "
        "under-leveled; heal at the Pokemon Center below half HP.",
        lambda s, done: "pewter-city" in done and _max_level(s) >= 10,
    ),
    Milestone(
        "pewter-gym", "Enter Pewter Gym",
        "Heal first, then enter the Pewter City Gym (north-west grey building).",
        lambda s, done: _map_id(s) == 1538,
    ),
    Milestone(
        "boulder-badge", "Beat Brock — Boulder Badge",
        "Talk to Brock to start the fight. His Geodude and Onix are Rock/Ground — water "
        "moves do 4x damage. Use battle_move on your water move every turn.",
        lambda s, done: "Boulder" in (s.get("badges") or []),
    ),
]
FRLG_MILESTONES.extend(POST_BOULDER_MILESTONES)


def default_escalation_model(overworld_model: str) -> str:
    """OpenRouter keeps a stronger fallback; other providers stay on the start model."""
    explicit = os.environ.get("POKEMON_ESCALATION_MODEL", "").strip()
    if explicit:
        return explicit
    # Lazy import: meta is imported early from agents; llm reads env at call time.
    from harness.llm import llm_provider_name_from_env

    if llm_provider_name_from_env() == "openrouter":
        return "openai/gpt-5-mini"
    return overworld_model


@dataclass
class MetaConfig:
    budget_usd: float = 3.0
    overworld_model: str = field(
        default_factory=lambda: os.environ.get("POKEMON_AGENT_MODEL") or "openai/gpt-5-nano"
    )
    escalation_model: str | None = None
    escalate_after_turns: int = 30
    rollback_after_turns: int = 70
    max_rollbacks_per_milestone: int = 2
    auto_rollback: bool = True
    guidance_mode: GuidanceMode = "walkthrough"
    eval_goal: str | None = None
    stop_after_badge: int | None = None
    _resolve_default_escalation: bool = field(default=True, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.guidance_mode not in ("none", "chapter", "walkthrough"):
            raise ValueError(f"Unknown guidance_mode: {self.guidance_mode!r}")
        if self.stop_after_badge is not None and self.stop_after_badge < 1:
            raise ValueError("stop_after_badge must be >= 1")
        if self.escalation_model is None and self._resolve_default_escalation:
            object.__setattr__(
                self,
                "escalation_model",
                default_escalation_model(self.overworld_model),
            )

    @classmethod
    def from_harness_config(cls, config: HarnessConfig) -> MetaConfig:
        return cls(
            budget_usd=config.budget_usd,
            overworld_model=config.resolved_model(),
            escalation_model=config.resolved_escalation_model(),
            auto_rollback=config.auto_rollback,
            guidance_mode=config.guidance_mode,
            eval_goal=config.eval_goal,
            stop_after_badge=config.stop_after_badge,
            _resolve_default_escalation=False,
        )


def _resolve_meta_config(config: MetaConfig | HarnessConfig | None) -> MetaConfig:
    if config is None:
        return MetaConfig()
    if isinstance(config, MetaConfig):
        return config
    return MetaConfig.from_harness_config(config)


def _chapter_for_milestone(milestone: Milestone | None, status: Status) -> str:
    if milestone is None or _champion_beaten(status):
        return "League complete"
    if milestone.key in {"elite-four", "champion"}:
        return "Elite Four"
    if milestone.key in POST_BOULDER_KEYS:
        return milestone.label
    return "Boulder Badge"


@dataclass
class MetaState:
    reached: list[str] = field(default_factory=list)
    turns: int = 0
    turns_since_progress: int = 0
    rollbacks_this_milestone: int = 0
    last_checkpoint: str | None = None
    wipe_pending: bool = False
    cost_at_milestone: dict[str, float] = field(default_factory=dict)
    turn_at_milestone: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class MilestoneObservation:
    newly_reached: tuple[tuple[int, Milestone], ...] = ()
    inferred_reached: tuple[tuple[int, Milestone], ...] = ()
    progressed: bool = False
    blackout_started: bool = False
    blackout_respawned: bool = False
    wipe_pending: bool = False
    stop_after_badge_reached: bool = False
    current_milestone: Milestone | None = None


class MilestoneTracker:
    """Read-only milestone progression, blackout, and stop-after-badge telemetry."""

    def __init__(
        self,
        *,
        emit: Callable[[str, dict[str, Any]], None],
        milestones: list[Milestone] | None = None,
        stop_after_badge: int | None = None,
        state: MetaState | None = None,
    ) -> None:
        self._emit = emit
        self.definitions: list[Milestone] = milestones if milestones is not None else MILESTONES
        self.stop_after_badge = stop_after_badge
        self.state = state if state is not None else MetaState()
        self._last_status: Status = {}

    def __iter__(self) -> Iterator[Milestone]:
        return iter(self.definitions)

    def __len__(self) -> int:
        return len(self.definitions)

    def serialize(self) -> dict[str, Any]:
        s = self.state
        return {
            "reached": list(s.reached),
            "turns": s.turns,
            "cost_at_milestone": dict(s.cost_at_milestone),
            "turn_at_milestone": dict(s.turn_at_milestone),
        }

    def restore(self, data: dict[str, Any]) -> None:
        if not isinstance(data, dict):
            return
        self.state.reached = [k for k in data.get("reached", []) if isinstance(k, str)]
        self.state.turns = int(data.get("turns", 0))
        self.state.turns_since_progress = 0
        self.state.cost_at_milestone = dict(data.get("cost_at_milestone", {}))
        self.state.turn_at_milestone = dict(data.get("turn_at_milestone", {}))

    def note_status(self, status: Status) -> None:
        self._last_status = status
        self.reconcile_story_milestones(status)

    def reconcile_story_milestones(self, status: Status) -> list[str]:
        """Drop reached milestones that live event flags / badges contradict."""
        dropped = contradicted_reached_keys(status, self.state.reached)
        if not dropped:
            return []
        drop_set = set(dropped)
        self.state.reached = [key for key in self.state.reached if key not in drop_set]
        reasons: list[str] = []
        story = _story(status)
        if "get-starter" in drop_set:
            reasons.append("starter flag 0x22 is unset")
        if "deliver-parcel" in drop_set:
            reasons.append("Oak got parcel flag 0x38 is unset and the Pokedex is not held")
        if any(key.endswith("-badge") or key in {"elite-four", "champion"} for key in drop_set):
            reasons.append("badge/gym flags do not match the reached list")
        if story is None and "deliver-parcel" not in drop_set and "get-starter" not in drop_set:
            reasons.append("badge flags contradict memory")
        detail = "; ".join(reasons) if reasons else "game flags contradict memory"
        self._emit(
            "warning",
            {
                "message": (
                    f"Unmarked milestones {dropped}: {detail}. "
                    "Event flags win over restored memory."
                )
            },
        )
        return dropped

    def should_stop_after_badge(
        self,
        status: Status | None = None,
        *,
        stop_after_badge: int | None = None,
    ) -> bool:
        target = self.stop_after_badge if stop_after_badge is None else stop_after_badge
        if target is None:
            return False
        snapshot = status if status is not None else self._last_status
        if not snapshot:
            return False
        return len(_owned_badges(snapshot)) >= target or _champion_beaten(snapshot)

    def emit_milestone(
        self,
        index: int,
        milestone: Milestone,
        run_cost_usd: float,
        *,
        checkpoint: str | None = None,
    ) -> None:
        self._emit(
            "milestone",
            {
                "key": milestone.key,
                "label": milestone.label,
                "index": index,
                "total": len(self.definitions),
                "turn": self.state.turns,
                "run_cost_usd": round(run_cost_usd, 4),
                "checkpoint": checkpoint,
            },
        )

    def _record_milestone(
        self,
        index: int,
        milestone: Milestone,
        run_cost_usd: float,
        *,
        emit: bool,
    ) -> None:
        s = self.state
        s.reached.append(milestone.key)
        s.turns_since_progress = 0
        s.cost_at_milestone[milestone.key] = round(run_cost_usd, 4)
        s.turn_at_milestone[milestone.key] = s.turns
        if emit:
            self.emit_milestone(index, milestone, run_cost_usd, checkpoint=None)

    def _catch_up_from_game_state(
        self,
        status: Status,
        run_cost_usd: float,
        *,
        emit_milestones: bool,
    ) -> list[tuple[int, Milestone]]:
        proven = ram_proven_milestones(status)
        if not proven:
            return []
        done = set(self.state.reached)
        first = next((milestone for milestone in self.definitions if milestone.key not in done), None)
        if first is None or first.key not in proven:
            return []
        try:
            arriving = bool(first.check(status, done))
        except Exception:
            arriving = False
        if arriving:
            return []
        inferred: list[tuple[int, Milestone]] = []
        for index, milestone in enumerate(self.definitions):
            if milestone.key in done:
                continue
            if milestone.key not in proven:
                break
            inferred.append((index, milestone))
            done.add(milestone.key)
        for index, milestone in inferred:
            self._record_milestone(index, milestone, run_cost_usd, emit=emit_milestones)
        return inferred

    def observe(
        self,
        status: Status,
        run_cost_usd: float = 0.0,
        *,
        emit_milestones: bool = True,
        on_inferred: Callable[[list[tuple[int, Milestone]]], None] | None = None,
        on_reached: Callable[[int, Milestone], None] | None = None,
    ) -> MilestoneObservation:
        s = self.state
        self._last_status = status
        self.reconcile_story_milestones(status)
        s.turns += 1
        s.turns_since_progress += 1

        real_party = [mon for mon in _party(status) if (mon.get("level") or 0) >= 1]
        in_battle = bool(status.get("battle"))
        all_fainted = (
            bool(real_party)
            and not in_battle
            and all((mon.get("hp") or 0) == 0 for mon in real_party)
        )
        if all_fainted and not s.wipe_pending:
            s.wipe_pending = True
            self._emit("warning", {"message": "party wiped — blackout incoming"})
            return MilestoneObservation(
                blackout_started=True,
                wipe_pending=True,
                stop_after_badge_reached=self.should_stop_after_badge(status),
                current_milestone=self.current_milestone(status),
            )
        if s.wipe_pending and real_party and any((mon.get("hp") or 0) > 0 for mon in real_party):
            s.wipe_pending = False
            return MilestoneObservation(
                blackout_respawned=True,
                wipe_pending=False,
                stop_after_badge_reached=self.should_stop_after_badge(status),
                current_milestone=self.current_milestone(status),
            )
        if s.wipe_pending:
            return MilestoneObservation(
                wipe_pending=True,
                stop_after_badge_reached=self.should_stop_after_badge(status),
                current_milestone=self.current_milestone(status),
            )

        inferred = self._catch_up_from_game_state(
            status,
            run_cost_usd,
            emit_milestones=emit_milestones,
        )
        if inferred and on_inferred is not None:
            on_inferred(inferred)
        newly_reached: list[tuple[int, Milestone]] = []
        done = set(s.reached)
        for index, milestone in enumerate(self.definitions):
            if milestone.key in done:
                continue
            try:
                hit = milestone.check(status, done)
            except Exception:
                hit = False
            if not hit:
                break
            self._record_milestone(index, milestone, run_cost_usd, emit=emit_milestones)
            done.add(milestone.key)
            newly_reached.append((index, milestone))
            if on_reached is not None:
                on_reached(index, milestone)

        return MilestoneObservation(
            newly_reached=tuple(newly_reached),
            inferred_reached=tuple(inferred),
            progressed=bool(inferred or newly_reached),
            blackout_started=False,
            blackout_respawned=False,
            wipe_pending=False,
            stop_after_badge_reached=self.should_stop_after_badge(status),
            current_milestone=self.current_milestone(status),
        )

    def current_milestone(self, status: Status | None = None) -> Milestone | None:
        snapshot = status if status is not None else self._last_status
        by_key = {milestone.key: milestone for milestone in self.definitions}
        if snapshot:
            if _champion_beaten(snapshot):
                return None
            badges = _owned_badges(snapshot)
            if badges:
                for name in BADGE_ORDER:
                    if name not in badges:
                        key = f"{name.lower()}-badge"
                        if key in by_key:
                            return by_key[key]
                if _elite_four_beaten(snapshot):
                    champion = by_key.get("champion")
                    if champion is not None:
                        return champion
                elite_four = by_key.get("elite-four")
                if elite_four is not None:
                    return elite_four
        proven = ram_proven_milestones(snapshot) if snapshot else set()
        reached = list(self.state.reached)
        if snapshot:
            contradicted = set(contradicted_reached_keys(snapshot, reached))
            reached = [key for key in reached if key not in contradicted]
        done = set(reached) | proven
        for milestone in self.definitions:
            if milestone.key not in done:
                return milestone
        return None

    def journey(self) -> list[dict[str, Any]]:
        done = set(self.state.reached)
        return [
            {"key": m.key, "label": m.label, "reached": m.key in done}
            for m in self.definitions
        ]


class RollbackSupervisor:
    """Opt-in savestate checkpointing, blackout/stagnation rollback, and model escalation."""

    def __init__(
        self,
        *,
        emit: Callable[[str, dict[str, Any]], None],
        save_checkpoint: Callable[[str], Any],
        load_checkpoint: Callable[[str], Any],
        config: MetaConfig | HarnessConfig | None = None,
        state: MetaState | None = None,
    ) -> None:
        self._emit = emit
        self._save = save_checkpoint
        self._load = load_checkpoint
        self.config = _resolve_meta_config(config)
        self.state = state if state is not None else MetaState()

    def on_milestone_reached(self, index: int, milestone: Milestone) -> str | None:
        self.state.rollbacks_this_milestone = 0
        if not self.config.auto_rollback:
            return None
        saved_name = f"ms-{index:02d}-{milestone.key}"
        try:
            self._save(saved_name)
            self.state.last_checkpoint = saved_name
            return saved_name
        except Exception as exc:
            self._emit("warning", {"message": f"milestone checkpoint failed: {exc}"})
            return None

    def on_resume_milestones(self, last_index: int, last_milestone: Milestone) -> str | None:
        self.state.rollbacks_this_milestone = 0
        if not self.config.auto_rollback:
            return None
        resume_name = f"resume-{last_index:02d}-{last_milestone.key}"
        try:
            self._save(resume_name)
            self.state.last_checkpoint = resume_name
            return resume_name
        except Exception as exc:
            self._emit("warning", {"message": f"resume checkpoint failed: {exc}"})
            return None

    def on_blackout(self) -> bool:
        return self.rollback("blacked out (party wipe)")

    def maybe_recover(
        self,
        current_milestone: Milestone | None,
        *,
        turns_since_progress: int | None = None,
    ) -> bool:
        if not self.config.auto_rollback:
            return False
        if current_milestone is None or current_milestone.key in POST_BOULDER_KEYS:
            return False
        stagnant = (
            self.state.turns_since_progress
            if turns_since_progress is None
            else turns_since_progress
        )
        if stagnant >= self.config.rollback_after_turns:
            return self.rollback(f"no progress for {stagnant} turns")
        return False

    def rollback(self, reason: str) -> bool:
        s = self.state
        if not self.config.auto_rollback:
            return False
        if s.last_checkpoint is None:
            return False
        if s.rollbacks_this_milestone >= self.config.max_rollbacks_per_milestone:
            self._emit(
                "warning",
                {"message": f"{reason}, but rollback limit reached — continuing as-is"},
            )
            s.turns_since_progress = 0
            return False
        try:
            self._load(s.last_checkpoint)
        except Exception as exc:
            self._emit("warning", {"message": f"rollback failed: {exc}"})
            return False
        s.rollbacks_this_milestone += 1
        s.turns_since_progress = 0
        self._emit(
            "rollback",
            {
                "reason": reason,
                "checkpoint": s.last_checkpoint,
                "rollbacks_this_milestone": s.rollbacks_this_milestone,
            },
        )
        return True

    def model(self, *, turns_since_progress: int | None = None) -> str:
        stagnant = (
            self.state.turns_since_progress
            if turns_since_progress is None
            else turns_since_progress
        )
        if (
            self.config.escalation_model
            and stagnant >= self.config.escalate_after_turns
        ):
            return self.config.escalation_model
        return self.config.overworld_model

    def over_budget(self, run_cost_usd: float) -> bool:
        return run_cost_usd >= self.config.budget_usd


class MetaHarness:
    """Backward-compatible facade composing MilestoneTracker and RollbackSupervisor."""

    def __init__(
        self,
        *,
        emit: Callable[[str, dict[str, Any]], None],
        save_checkpoint: Callable[[str], Any],
        load_checkpoint: Callable[[str], Any],
        config: MetaConfig | HarnessConfig | None = None,
        milestones: list[Milestone] | None = None,
    ) -> None:
        self._emit = emit
        self._save = save_checkpoint
        self._load = load_checkpoint
        self.config = _resolve_meta_config(config)
        self.state = MetaState()
        self._milestones = MilestoneTracker(
            emit=self._dispatch_emit,
            milestones=milestones,
            stop_after_badge=self.config.stop_after_badge,
            state=self.state,
        )
        self._supervisor = RollbackSupervisor(
            emit=self._dispatch_emit,
            save_checkpoint=self._dispatch_save,
            load_checkpoint=self._dispatch_load,
            config=self.config,
            state=self.state,
        )
        self.guidance = Guidance()
        self._last_selected_objective: Objective | None = None

    def _dispatch_emit(self, event_type: str, payload: dict[str, Any]) -> None:
        self._emit(event_type, payload)

    def _dispatch_save(self, name: str) -> Any:
        return self._save(name)

    def _dispatch_load(self, name: str) -> Any:
        return self._load(name)

    @property
    def milestones(self) -> MilestoneTracker:
        return self._milestones

    @milestones.setter
    def milestones(self, value: MilestoneTracker | list[Milestone]) -> None:
        if isinstance(value, MilestoneTracker):
            self._milestones = value
            self.state = value.state
            self._supervisor.state = value.state
            return
        self._milestones.definitions = value

    @property
    def supervisor(self) -> RollbackSupervisor:
        return self._supervisor

    def serialize(self) -> dict[str, Any]:
        return self._milestones.serialize()

    def restore(self, data: dict[str, Any]) -> None:
        if not isinstance(data, dict):
            return
        self.guidance = Guidance()
        self._last_selected_objective = None
        self._milestones.restore(data)

    def observe(self, status: Status, run_cost_usd: float) -> dict[str, Any]:
        """Update progress; returns {'rolled_back': bool, 'over_budget': bool}."""
        def _handle_inferred(inferred: list[tuple[int, Milestone]]) -> None:
            for index, milestone in inferred:
                self._milestones.emit_milestone(
                    index, milestone, run_cost_usd, checkpoint=None
                )
            last_index, last_milestone = inferred[-1]
            self._supervisor.on_resume_milestones(last_index, last_milestone)

        def _handle_reached(index: int, milestone: Milestone) -> None:
            saved_name = self._supervisor.on_milestone_reached(index, milestone)
            self._milestones.emit_milestone(
                index, milestone, run_cost_usd, checkpoint=saved_name
            )

        obs = self._milestones.observe(
            status,
            run_cost_usd,
            emit_milestones=False,
            on_inferred=_handle_inferred,
            on_reached=_handle_reached,
        )
        over_budget = self._supervisor.over_budget(run_cost_usd)

        if obs.blackout_respawned:
            rolled = self._supervisor.on_blackout()
            return {"rolled_back": rolled, "over_budget": over_budget}

        if obs.wipe_pending:
            return {"rolled_back": False, "over_budget": over_budget}

        rolled_back = False
        if not obs.progressed:
            rolled_back = self._supervisor.maybe_recover(obs.current_milestone)

        return {
            "rolled_back": rolled_back,
            "over_budget": over_budget,
        }

    def note_status(self, status: Status) -> None:
        self._milestones.note_status(status)

    def reconcile_story_milestones(self, status: Status) -> list[str]:
        return self._milestones.reconcile_story_milestones(status)

    def current_milestone(self, status: Status | None = None) -> Milestone | None:
        return self._milestones.current_milestone(status)

    def should_stop_after_badge(self, status: Status | None = None) -> bool:
        return self._milestones.should_stop_after_badge(status)

    @property
    def last_selected_objective(self) -> Objective | None:
        return self._last_selected_objective

    def select_objective(self, status: Status, visited: set[int]) -> Objective | None:
        if self._milestones.definitions is not MILESTONES or (status or {}).get("game_started") is False:
            return None
        if not status or status.get("objective_read_error"):
            return self._last_selected_objective
        try:
            current = self._milestones.current_milestone(status)
            selected = select(status, current.key if current else "complete", visited)
        except Exception:
            return self._last_selected_objective
        self._last_selected_objective = selected
        return selected

    def objective(self, status: Status, visited: set[int]) -> Objective | None:
        if self.config.guidance_mode != "walkthrough":
            return None
        guidance = self.guidance
        guidance.error = None
        try:
            if self._milestones.definitions is not MILESTONES or (status or {}).get("game_started") is False:
                return None
            if not status:
                guidance.error = "missing_status"
                return guidance.last_objective
            if status.get("objective_read_error"):
                guidance.error = status.get("objective_read_error")
                return guidance.last_objective
            current = self._milestones.current_milestone(status)
            selected = select(status, current.key if current else "complete", visited)
            guidance.last_objective = selected
            self._last_selected_objective = selected
        except Exception as exc:
            guidance.error = type(exc).__name__
        return guidance.last_objective

    def _resolved_eval_goal(self) -> str:
        configured = (self.config.eval_goal or "").strip()
        return configured or DEFAULT_EVAL_GOAL

    def goal(self, status: Status | None = None) -> str:
        mode = self.config.guidance_mode
        if mode == "none":
            return self._resolved_eval_goal()
        milestone = self._milestones.current_milestone(status)
        snapshot = status if status is not None else self._milestones._last_status
        if mode == "chapter":
            chapter = _chapter_for_milestone(milestone, snapshot)
            if chapter == "League complete":
                return "Chapter: League complete."
            return f"Chapter: {chapter}. {END_GOAL}"
        if milestone is None:
            if _champion_beaten(snapshot):
                return f"Champion: the league is beaten. Keep exploring. {END_GOAL}"
            return f"All milestones complete! Keep exploring. {END_GOAL}"
        return f"{milestone.label}: {milestone.goal} {END_GOAL}"

    def render_guidance(
        self,
        status: Status,
        visited: set[int] | None = None,
        *,
        objective: Any = _UNSET,
    ) -> str:
        mode = self.config.guidance_mode
        if mode == "none":
            return f"GOAL: {self._resolved_eval_goal()}"
        if mode == "chapter":
            milestone = self._milestones.current_milestone(status)
            chapter = _chapter_for_milestone(milestone, status)
            return f"CAMPAIGN: Beat the Champion\nCHAPTER: {chapter}"
        if isinstance(objective, _UnsetType):
            resolved_objective: Any = self.objective(
                status, visited if visited is not None else set()
            )
        else:
            resolved_objective = objective
        if resolved_objective is None:
            goal = "Beat the Champion" if self.guidance.error else self.goal(status)
            return f"GOAL: {goal}" if goal else ""
        tier = self.guidance.tier if self.guidance.key == resolved_objective.key else 0
        return str(resolved_objective.render(tier))

    def model(self) -> str:
        return self._supervisor.model()

    def journey(self) -> list[dict[str, Any]]:
        return self._milestones.journey()
