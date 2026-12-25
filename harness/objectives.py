"""Pokemon Red/Blue guidance only. No tool calls, inputs or extra model turns."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Step:
    title: str
    context: str
    landmark: str
    blocker: str
    navigation: str


# A hint replaces the previous one. Never append the rest of a chapter.
STEPS = {
    "leave-bedroom": Step("Leave the bedroom", "Home in Pallet Town.", "Look for stairs.",
                          "The bedroom is upstairs.", "Check the northeast corner for the staircase."),
    "exit-house": Step("Step outside", "Downstairs at home.", "Look for a floor mat.",
                       "The mat marks the exit.", "Check the south wall of the house."),
    "get-starter": Step("Get a starter Pokemon", "Find Professor Oak.", "Look by the tall grass.",
                        "Oak intervenes when you try to leave town.", "Check the northern opening, then Oak's lab."),
    "route-1": Step("Reach Route 1", "Leave Pallet Town.", "Look for grass north of town.",
                    "Buildings lead indoors.", "Cross Pallet's north boundary through the gap."),
    "viridian-city": Step("Reach Viridian City", "Travel north.", "Follow Route 1.",
                          "Ledges only work one way.", "Look for the north end of Route 1."),
    "deliver-parcel": Step("Deliver Oak's Parcel", "Viridian has a delivery for Pallet.",
                           "Check the Mart and Oak's lab.", "Oak needs the parcel from the shop.",
                           "The Mart is in eastern Viridian. Oak's lab is back in Pallet."),
    "route-2": Step("Reach Route 2", "Travel beyond Viridian.", "Look past the old man.",
                    "The parcel errand opens the north road.", "Use Viridian's northern edge."),
    "viridian-forest": Step("Enter Viridian Forest", "The forest lies north.", "Look for a gatehouse.",
                            "The gate has two sides.", "Follow the west side of Route 2 through the gate."),
    "pewter-city": Step("Reach Pewter City", "Cross Viridian Forest.", "Find the far gate.",
                        "The entrance leads back to Viridian.", "Look for the northwest forest exit, then head north."),
    "pewter-gym": Step("Enter Pewter Gym", "Search Pewter City.", "Look for the Gym sign.",
                       "The museum has a different entrance.", "Explore the western part of Pewter."),
    "boulder-badge": Step("Beat Brock", "Pewter Gym.", "Find the Gym Leader.",
                          "The badge comes from Brock.", "Look beyond the junior trainer."),
    "route3": Step("Reach Route 3", "Leave Pewter.", "Look east of the Gym.",
                   "Brock's badge opens the east road.", "Cross Pewter's eastern boundary."),
    "moon": Step("Enter Mt. Moon", "Follow Route 3.", "Find the mountain Pokemon Center.",
                 "The cave starts on Route 4.", "Look east of the Center for a cave entrance."),
    "fossil": Step("Obtain a Mt. Moon fossil", "Explore the lower floors.", "Find the Super Nerd on B2F.",
                   "The fossils are objects you can interact with.",
                   "Try the northwest ladder on 1F. On B2F look for two objects beyond the Super Nerd."),
    "cerulean": Step("Reach Cerulean City", "Travel east of Mt. Moon.", "Find the far cave exit.",
                     "Different ladders lead to separate areas.", "Beyond the fossils, follow the stairs to Route 4 east."),
    "cerulean-gym": Step("Enter Cerulean Gym", "Search Cerulean City.", "Look for the pool.",
                         "The Gym has its own entrance.", "Check the buildings east of the Pokemon Center."),
    "cascade-badge": Step("Beat Misty", "Cerulean Gym.", "Find the Gym Leader by the pool.",
                          "The swimmers do not award the badge.", "Explore the far end of the pool."),
    "bridge": Step("Reach Route 24 over Nugget Bridge", "Vermilion requires a detour north.",
                   "Find the bridge north of Cerulean.", "The officer blocks the southern route until Bill is helped.",
                   "Leave Cerulean through the north opening toward the bridge, away from Route 5."),
    "route25": Step("Reach Route 25", "Continue across Nugget Bridge.", "Find the far end of the bridge.",
                    "The bridge trainers stand along the crossing.", "Follow Route 24 north, then turn east."),
    "bill": Step("Help Bill and obtain the S.S. Ticket", "Bill lives on the cape.",
                 "Find the Sea Cottage.", "Bill needs help with his cell separator.",
                 "Go to the east end of Route 25. Check the cottage's occupant and equipment."),
    "house": Step("Pass through the burgled house", "Return to Cerulean.", "Look near the police officer.",
                  "The house connects two separated parts of town.", "Find the northeast house and its rear opening."),
    "route5": Step("Reach Route 5", "Head south from Cerulean.", "Follow the path behind the burgled house.",
                   "Trees divide the city. The house connects both sides.",
                   "From the rear opening, follow Cerulean's east side to the southern boundary."),
    "route6": Step("Take the Underground Path to Route 6", "Travel under Saffron.",
                   "Look for the tunnel building on Route 5.", "The city gate and tunnel have separate entrances.",
                   "Find the small house east of the south gate and follow the tunnel south."),
    "vermilion": Step("Reach Vermilion City", "Follow Route 6.", "Look for the port city.",
                      "The north end leads to Saffron.", "Use the southern end of Route 6."),
    "captain": Step("Obtain HM01 from the S.S. Anne captain", "The ship is in Vermilion.",
                    "Find the captain's cabin.", "The ticket permits boarding. The captain needs help.",
                    "Use the southern dock, then explore the upper decks beyond the rival."),
    "cut": Step("Teach Cut to a party member", "HM01 contains Cut.", "Check HM01 in the bag.",
                "A compatible Pokemon must know the move.", "Check party compatibility and PC storage for HM01."),
    "vermilion-gym": Step("Enter Vermilion Gym", "Explore the port.", "Find the small tree by the Gym.",
                          "Cut clears small trees outside battle.", "Look in the southwest and check the tree from beside it."),
    "thunder-badge": Step("Beat Lt. Surge", "Vermilion Gym.", "Inspect the trash cans.",
                          "Two switches control the barrier.", "Look near the first switch for the other lock."),
    "tunnel": Step("Reach Rock Tunnel", "Return toward Cerulean.", "Look for Route 9.",
                   "A small tree blocks the eastern road.", "Follow Route 9 east to the Route 10 cave by the Center."),
    "lavender": Step("Reach Lavender Town", "Cross Rock Tunnel.", "Look for ladders.",
                     "The cave connects two sections of Route 10.", "Leave by the far opening and head south."),
    "celadon": Step("Reach Celadon City", "Head west of Lavender.", "Find the Route 8 Underground Path.",
                    "The tunnel bypasses Saffron.", "Take the west tunnel to Route 7 and continue west."),
    "celadon-gym": Step("Enter Celadon Gym", "Search southern Celadon.", "Find the small tree.",
                        "The Gym path requires Cut.", "Approach the southwest Gym from the south path."),
    "rainbow-badge": Step("Beat Erika", "Celadon Gym.", "Look among the plants.",
                          "Trees divide the Gym.", "Explore the central enclosure past the small trees."),
    "hideout": Step("Enter the Rocket Hideout", "Investigate Celadon.", "Check the Game Corner.",
                    "A hidden switch opens the entrance.", "Look around the poster guarded by a Rocket."),
    "scope": Step("Obtain the Silph Scope", "Search the Rocket Hideout.", "Investigate the lift.",
                  "The elevator requires the Lift Key.", "Explore B4F for the key and Giovanni's area."),
    "fuji": Step("Rescue Mr. Fuji", "Return to Lavender.", "Climb Pokemon Tower.",
                 "The Silph Scope reveals the ghost.", "Investigate the upper floors beyond the ghost."),
    "flute": Step("Obtain the Poke Flute", "Find Mr. Fuji in Lavender.", "Check the volunteer house.",
                  "Fuji rewards his rescuer.", "Look in Mr. Fuji's house after the tower rescue."),
    "snorlax": Step("Open a route past Snorlax", "Fuchsia lies south.", "Look on Route 12 or 16.",
                    "The Poke Flute wakes sleeping Pokemon.", "Look south of Lavender or west of Celadon."),
    "fuchsia": Step("Reach Fuchsia City", "Follow the coast.", "Find the southern gates.",
                    "Cycling Road requires a bicycle.", "Route 15 enters from the east, Route 18 from the west."),
    "fuchsia-gym": Step("Enter Fuchsia Gym", "Search southern Fuchsia.", "Look near the Center.",
                        "The Safari gate leads elsewhere.", "Check the southwest buildings."),
    "soul-badge": Step("Beat Koga", "Fuchsia Gym.", "Find Koga inside the maze.",
                       "Invisible barriers block some steps.", "Explore around the perimeter toward the center."),
    "saffron": Step("Reach Saffron City", "Visit a city gate.", "Check the thirsty guards.",
                    "The guards accept a vending machine drink.", "Celadon's rooftop sells drinks. Route 7 has a gate."),
    "silph": Step("Free Silph Co.", "Investigate central Saffron.", "Find the company president.",
                  "The Card Key opens locked doors.", "Search 5F for the key and the warp pads for access to 11F."),
    "saffron-gym": Step("Enter Saffron Gym", "Search northern Saffron.", "Look beside the Fighting Dojo.",
                        "Team Rocket blocks the Gym until Silph is free.", "Check the eastern of the two northern Gyms."),
    "marsh-badge": Step("Beat Sabrina", "Saffron Gym.", "Explore the warp pads.",
                        "Each pad connects particular rooms.", "Track which pads reach the central room."),
    "surf-hm": Step("Obtain HM03 in the Safari Zone", "Return to Fuchsia.", "Find the Secret House.",
                    "The Safari visit has a step limit.", "Look in the west area beyond the north area."),
    "surf": Step("Teach Surf to a party member", "HM03 contains Surf.", "Check the bag.",
                 "A compatible Pokemon must know Surf.", "Check party compatibility and PC storage for HM03."),
    "cinnabar": Step("Reach Cinnabar Island", "Cross the sea.", "Look south of Pallet Town.",
                     "Surf allows travel over water.", "Follow Route 21 south from Pallet."),
    "secret": Step("Obtain the Secret Key", "Explore Cinnabar.", "Search the Pokemon Mansion.",
                   "Statue switches change which doors open.", "Find a way down to the mansion basement."),
    "cinnabar-gym": Step("Enter Cinnabar Gym", "Find the island Gym.", "Look near the mansion.",
                         "The Secret Key unlocks the Gym.", "Check the northeast building with the key in your bag."),
    "volcano-badge": Step("Beat Blaine", "Cinnabar Gym.", "Explore the quiz rooms.",
                          "The gates separate the rooms.", "Look beyond the last quiz gate."),
    "viridian": Step("Return to Viridian City", "The last Gym is near home.", "Find Viridian north of Pallet.",
                     "The Gym opens after seven badges.", "Travel along Route 1 or south from Pewter."),
    "viridian-gym": Step("Enter Viridian Gym", "Search Viridian.", "Find the formerly locked Gym.",
                         "The seven other badges open it.", "Check the northeast building."),
    "earth-badge": Step("Beat Giovanni", "Viridian Gym.", "Find Giovanni.",
                        "Floor arrows redirect movement.", "Explore paths toward the northwest room."),
    "teeth": Step("Find the Gold Teeth", "Visit the Safari Zone.", "Search the west area.",
                  "The Warden lost them inside the park.", "Look near the Secret House in the west area."),
    "strength-hm": Step("Obtain HM04 from the Warden", "Return to Fuchsia.", "Find the Warden's house.",
                        "The Warden needs his Gold Teeth.", "Look east of the Center in southern Fuchsia."),
    "strength": Step("Teach Strength to a party member", "HM04 contains Strength.", "Check the bag.",
                     "A compatible Pokemon must know Strength.", "Check party compatibility and PC storage for HM04."),
    "road": Step("Enter Victory Road", "Travel west of Viridian.", "Find the badge gates.",
                 "Route 23 has badge checks and water.", "Go west on Route 22 and north through the gates."),
    "plateau": Step("Reach Indigo Plateau", "Cross Victory Road.", "Look for boulders and switches.",
                    "Strength moves boulders onto switches.", "Explore all three floors to find the far exit to Route 23."),
    "lorelei": Step("Beat Lorelei", "Start the League challenge.", "Find the first League room.",
                    "The League rooms are sequential.", "Head north from the Indigo Plateau lobby."),
    "bruno": Step("Beat Bruno", "Continue the League challenge.", "Find the second room.",
                  "Lorelei guards the passage.", "Use the passage beyond Lorelei."),
    "agatha": Step("Beat Agatha", "Continue the League challenge.", "Find the third room.",
                   "Bruno guards the passage.", "Use the passage beyond Bruno."),
    "lance": Step("Beat Lance", "Complete the Elite Four.", "Find the fourth room.",
                  "Agatha guards the passage.", "Follow the corridor beyond Agatha."),
    "champion": Step("Beat the Champion", "The final challenge.", "Find the Champion's room.",
                     "Lance guards the passage.", "Use the passage beyond Lance."),
    "complete": Step("Champion defeated", "Campaign complete.", "", "", ""),
}


@dataclass(frozen=True)
class Objective:
    key: str
    chapter: str
    completed: tuple[str, ...]
    progress: tuple[str, ...] = ()

    @property
    def step(self) -> Step:
        return STEPS[self.key]

    def render(self, tier: int) -> str:
        step = self.step
        lines = [
            "CAMPAIGN: Beat the Champion",
            f"CHAPTER: {self.chapter}",
            f"CURRENT OBJECTIVE: {step.title}",
            f"CONTEXT: {step.context if tier or self.key == 'complete' else 'Independent exploration.'}",
            "COMPLETED: " + (", ".join(self.completed[-3:]) or "none yet"),
        ]
        if tier >= 2 and self.key != "complete":
            hint = (step.landmark, step.blocker, step.navigation)[tier - 2]
            lines.append(f"HINT: {hint}")
        lines.append("Focus on the current objective and resume it after interruptions.")
        return "\n".join(lines)


def event_bits(status: dict[str, Any]) -> int:
    return int.from_bytes(bytes.fromhex(status.get("event_bits", "")), "little")


def select(status: dict[str, Any], milestone: str, visited: set[int]) -> Objective:
    """Recompute from this save. Visits prove travel only, never a story event.

    Numbers follow pret/pokered constants/{event,map,item}_constants.asm.
    Map groups include their interiors so Continue works without world memory.
    """
    here = status.get("map_id")
    maps = visited | {here} | set(status.get("towns_visited") or [])
    events = event_bits(status)
    bag = {item["id"] for item in status.get("bag") or [] if "id" in item}
    moves = {move.get("name") for mon in status.get("party") or [] for move in mon.get("moves", [])}
    done = list(status.get("badges") or [])
    chapter = milestone.split("-")[0].title() + " Badge"

    def flag(index: int) -> bool:
        return bool(events & (1 << index))

    def goal(key: str, **advances: bool) -> Objective:
        return Objective(key, chapter, tuple(done), tuple(k for k, value in advances.items() if value))

    def gym(key: str, room: int) -> Objective:
        return goal(milestone if room in maps else key)

    if milestone == "complete" or status.get("champion") or flag(2305):  # BEAT_CHAMPION_RIVAL
        return Objective("complete", "League complete", ("Champion",))
    if milestone == "cascade-badge":
        if maps & {3, 62, 63, 64, 65, 66, 67, 35, 36, 88} or flag(152):
            done.append("Cerulean")
            return gym("cerulean-gym", 65)
        if flag(1406) or flag(1407) or bag & {0x29, 0x2A}:  # GOT_DOME_FOSSIL / GOT_HELIX_FOSSIL
            done.append("Fossil")
            return goal("cerulean")
        if maps & {59, 60, 61} or flag(1401):
            return goal("fossil", basement=60 in maps, lower=61 in maps, nerd=flag(1401))
        return goal("moon" if maps & {14, 15, 68} else "route3")

    if milestone == "thunder-badge":
        if 92 in maps:
            return goal(milestone, first_lock=flag(353), second_lock=flag(352))
        if flag(1504) or flag(1506) or 0xC4 in bag or "Cut" in moves:  # GOT_HM01 / SS_ANNE_LEFT
            done.append("Cut" if "Cut" in moves else "HM01")
            return goal("vermilion-gym" if "Cut" in moves else "cut")
        if not (flag(1372) or 0x3F in bag):  # GOT_SS_TICKET
            if maps & {36, 88} or flag(1360) or flag(1371):
                return goal("bill", cottage=88 in maps, met=flag(1360), separator=flag(1371))
            if 35 in maps or flag(1345):
                return goal("route25", nugget=flag(1344), rocket=flag(1345))
            return goal("bridge", rival=flag(152))
        done.append("S.S. Ticket")
        if maps.intersection(range(89, 105)) or 5 in maps:
            return goal("captain", ship=bool(maps.intersection(range(95, 105))), cabin=101 in maps,
                        helped=flag(1505))
        if maps & {17, 73}:
            return goal("vermilion")
        if maps & {16, 70, 71, 72, 74, 119}:
            return goal("route6", tunnel=119 in maps, south=74 in maps)
        if 62 in maps or flag(167):  # BEAT_CERULEAN_ROCKET_THIEF
            return goal("route5", thief=flag(167))
        return goal("house", guard_gone=bool(status.get("cerulean_guard_gone")))

    if milestone == "rainbow-badge":
        if 6 in maps or maps.intersection(range(122, 141)) or flag(441):
            return gym("celadon-gym", 134)
        if maps & {4, 18, 19, 77, 80, 121} or maps.intersection(range(141, 152)):
            return goal("celadon", tunnel=121 in maps, west=18 in maps)
        if maps & {82, 232}:
            return goal("lavender", basement=232 in maps)
        return goal("tunnel", east=20 in maps, mountain=21 in maps)

    if milestone == "soul-badge":
        if 7 in maps or maps.intersection(range(152, 159)) or flag(2176):
            return gym("fuchsia-gym", 157)
        if flag(1167) or flag(1225):  # BEAT_ROUTE12_SNORLAX / BEAT_ROUTE16_SNORLAX
            return goal("fuchsia", coast=bool(maps & {24, 25, 28}), gate=bool(maps & {26, 29}))
        if flag(296) or 0x49 in bag:
            return goal("snorlax")
        if flag(1231) or flag(279):  # RESCUED_MR_FUJI / RESCUED_MR_FUJI_2
            return goal("flute")
        if 0x48 in bag or flag(271):
            return goal("fuji", tower=142 in maps, ghost=flag(271))
        if flag(441) or flag(1655) or flag(1703) or 0x4A in bag or maps.intersection(range(199, 204)):
            return goal("scope", lift=0x4A in bag, boss=flag(1703))
        return goal("hideout", arcade=135 in maps)

    if milestone == "marsh-badge":
        if flag(1935) or 178 in maps:  # BEAT_SILPH_CO_GIOVANNI
            return gym("saffron-gym", 178)
        if 10 in maps or maps.intersection(range(175, 184)) or maps.intersection(range(207, 214)) or (
            maps.intersection(range(233, 237)) or 0x30 in bag or flag(1856)
        ):
            return goal("silph", office=181 in maps, card=0x30 in bag, rival=flag(1856))
        return goal("saffron", drink=bool(bag & {0x3C, 0x3D, 0x3E}), gate=bool(status.get("saffron_open")))

    if milestone == "volcano-badge":
        if 0x2B in bag or 166 in maps:
            return gym("cinnabar-gym", 166)
        if 8 in maps or maps.intersection(range(165, 174)) or maps & {214, 215, 216}:
            return goal("secret", mansion=165 in maps, basement=216 in maps)
        if "Surf" in moves:
            return goal("cinnabar", sea=32 in maps)
        if flag(2176) or 0xC6 in bag:  # GOT_HM03
            return goal("surf")
        return goal("surf-hm", park=220 in maps, west=219 in maps, house=222 in maps)

    if milestone == "earth-badge":
        # Viridian was visited before Brock. Only a current visit or gym entry counts here.
        if 45 in maps or flag(40):
            return goal(milestone if 45 in maps else "viridian-gym")
        return goal("viridian-gym" if here in {1, 41, 42, 43, 44} else "viridian")

    if milestone in {"elite-four", "champion"}:
        chapter = "Elite Four"
        # The lobby clears this challenge's flags. Old room visits cannot prove wins.
        if here == 120 or flag(2302):
            return goal("champion")
        if here == 113 or flag(2289):
            return goal("lance")
        if here == 247 or flag(2281):
            return goal("agatha")
        if here == 246 or flag(2273):
            return goal("bruno")
        if here == 245 or maps & {9, 174}:
            return goal("lorelei")
        if maps & {108, 194, 198}:
            return goal("plateau", second=194 in maps, third=198 in maps)
        if "Strength" in moves:
            return goal("road", gate=193 in maps, checks=34 in maps)
        if flag(568) or 0xC7 in bag:
            return goal("strength")
        return goal("strength-hm" if 0x40 in bag or flag(569) else "teeth")

    chapter = "Boulder Badge"
    # Keep the old training checkpoint internal. Team preparation belongs to the player.
    if milestone == "ready-for-gym":
        milestone = "pewter-gym"
    return goal(milestone, parcel=milestone == "deliver-parcel" and 0x46 in bag)


@dataclass
class Guidance:
    """One tick per decision, independent of renders, tool retries and the overlay."""
    key: str = ""
    exploration_turns: int = 0
    objective_turns: int = 0
    tier: int = 0
    _epoch: int = -1
    _seen_bits: int = 0
    _advances: set[str] = field(default_factory=set)
    _interactions: set[tuple[Any, ...]] = field(default_factory=set)

    def interaction(self, target: tuple[Any, ...]) -> None:
        if target not in self._interactions:
            self._interactions.add(target)
            self.exploration_turns = 0

    def tick(self, objective: Objective, bits: int, epoch: int, paused: bool) -> dict[str, Any]:
        previous = self.key
        if objective.key != previous:
            self.key = objective.key
            self._advances.clear()
            self.tier = self.objective_turns = 0
        elif not paused and self.key != "complete":
            self.objective_turns += 1
        if set(objective.progress) - self._advances:
            self._advances.update(objective.progress)
            self.tier = self.objective_turns = 0

        if epoch != self._epoch or bits & ~self._seen_bits:
            self.exploration_turns = 0
        elif not paused and self.key != "complete":
            self.exploration_turns += 1
        self._epoch = epoch
        self._seen_bits |= bits

        # Exploration can buy at most eight extra decisions per threshold.
        # A newly discovered tile never takes away a hint already earned.
        age = min(self.objective_turns, max(self.exploration_turns, self.objective_turns - 8))
        self.tier = max(self.tier, sum(age >= n for n in (12, 24, 40, 60)))
        return {
            "objective": self.key, "title": objective.step.title, "chapter": objective.chapter,
            "previous": previous if previous != self.key else None, "tier": self.tier,
            "exploration_turns": self.exploration_turns, "objective_turns": self.objective_turns,
            "paused": paused,
        }
