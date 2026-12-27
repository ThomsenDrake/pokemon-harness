"""Pokemon Red/Blue guidance only. No tool calls, inputs or extra model turns."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# pret/pokered constants/event_constants.asm, bit offsets from wEventFlags.
EVENT_VIRIDIAN_GYM_OPEN = 40
EVENT_BEAT_CERULEAN_RIVAL = 152
EVENT_BEAT_CERULEAN_ROCKET_THIEF = 167
EVENT_BEAT_GHOST_MAROWAK = 271
EVENT_RESCUED_MR_FUJI_2 = 279
EVENT_GOT_POKE_FLUTE = 296
EVENT_2ND_LOCK_OPENED = 352
EVENT_1ST_LOCK_OPENED = 353
EVENT_FOUND_ROCKET_HIDEOUT = 441
EVENT_GOT_HM04 = 568
EVENT_GAVE_GOLD_TEETH = 569
EVENT_BEAT_ROUTE12_SNORLAX = 1167
EVENT_BEAT_ROUTE16_SNORLAX = 1225
EVENT_RESCUED_MR_FUJI = 1231
EVENT_GOT_NUGGET = 1344
EVENT_BEAT_ROUTE24_ROCKET = 1345
EVENT_MET_BILL = 1360
EVENT_USED_CELL_SEPARATOR_ON_BILL = 1371
EVENT_GOT_SS_TICKET = 1372
EVENT_BEAT_MT_MOON_EXIT_SUPER_NERD = 1401
EVENT_GOT_DOME_FOSSIL = 1406
EVENT_GOT_HELIX_FOSSIL = 1407
EVENT_GOT_HM01 = 1504
EVENT_RUBBED_CAPTAINS_BACK = 1505
EVENT_SS_ANNE_LEFT = 1506
EVENT_ENTERED_ROCKET_HIDEOUT = 1655
EVENT_BEAT_ROCKET_HIDEOUT_GIOVANNI = 1703
EVENT_BEAT_SILPH_CO_RIVAL = 1856
EVENT_BEAT_SILPH_CO_GIOVANNI = 1935
EVENT_GOT_HM03 = 2176
EVENT_BEAT_LORELEIS_ROOM_TRAINER_0 = 2273
EVENT_BEAT_BRUNOS_ROOM_TRAINER_0 = 2281
EVENT_BEAT_AGATHAS_ROOM_TRAINER_0 = 2289
EVENT_BEAT_LANCE = 2302

HM_COMPATIBILITY: dict[str, tuple[str, ...]] = {
    "Arbok": ("Strength",),
    "Beedrill": ("Cut",),
    "Bellsprout": ("Cut",),
    "Blastoise": ("Surf", "Strength"),
    "Bulbasaur": ("Cut",),
    "Chansey": ("Strength",),
    "Charizard": ("Cut", "Strength"),
    "Charmander": ("Cut", "Strength"),
    "Charmeleon": ("Cut", "Strength"),
    "Clefable": ("Strength",),
    "Clefairy": ("Strength",),
    "Cloyster": ("Surf",),
    "Cubone": ("Strength",),
    "Dewgong": ("Surf", "Strength"),
    "Dragonair": ("Surf",),
    "Dragonite": ("Surf", "Strength"),
    "Dratini": ("Surf",),
    "Ekans": ("Strength",),
    "Electabuzz": ("Strength",),
    "Exeggutor": ("Strength",),
    "Farfetchd": ("Cut",),
    "Gengar": ("Strength",),
    "Geodude": ("Strength",),
    "Gloom": ("Cut",),
    "Goldeen": ("Surf",),
    "Golduck": ("Surf", "Strength"),
    "Golem": ("Strength",),
    "Graveler": ("Strength",),
    "Gyarados": ("Surf", "Strength"),
    "Hitmonchan": ("Strength",),
    "Hitmonlee": ("Strength",),
    "Horsea": ("Surf",),
    "Ivysaur": ("Cut",),
    "Jigglypuff": ("Strength",),
    "Kabuto": ("Surf",),
    "Kabutops": ("Surf",),
    "Kangaskhan": ("Surf", "Strength"),
    "Kingler": ("Cut", "Surf", "Strength"),
    "Krabby": ("Cut", "Surf", "Strength"),
    "Lapras": ("Surf", "Strength"),
    "Lickitung": ("Cut", "Surf", "Strength"),
    "Machamp": ("Strength",),
    "Machoke": ("Strength",),
    "Machop": ("Strength",),
    "Magmar": ("Strength",),
    "Mankey": ("Strength",),
    "Marowak": ("Strength",),
    "Mew": ("Cut", "Surf", "Strength"),
    "Mewtwo": ("Strength",),
    "Nidoking": ("Surf", "Strength"),
    "Nidoqueen": ("Surf", "Strength"),
    "Oddish": ("Cut",),
    "Omanyte": ("Surf",),
    "Omastar": ("Surf",),
    "Onix": ("Strength",),
    "Paras": ("Cut",),
    "Parasect": ("Cut",),
    "Pinsir": ("Cut", "Strength"),
    "Poliwag": ("Surf",),
    "Poliwhirl": ("Surf", "Strength"),
    "Poliwrath": ("Surf", "Strength"),
    "Primeape": ("Strength",),
    "Psyduck": ("Surf", "Strength"),
    "Rhydon": ("Surf", "Strength"),
    "Rhyhorn": ("Strength",),
    "Sandshrew": ("Cut", "Strength"),
    "Sandslash": ("Cut", "Strength"),
    "Scyther": ("Cut",),
    "Seadra": ("Surf",),
    "Seaking": ("Surf",),
    "Seel": ("Surf", "Strength"),
    "Shellder": ("Surf",),
    "Slowbro": ("Surf", "Strength"),
    "Slowpoke": ("Surf", "Strength"),
    "Snorlax": ("Surf", "Strength"),
    "Squirtle": ("Surf", "Strength"),
    "Starmie": ("Surf",),
    "Staryu": ("Surf",),
    "Tangela": ("Cut",),
    "Tauros": ("Strength",),
    "Tentacool": ("Cut", "Surf"),
    "Tentacruel": ("Cut", "Surf"),
    "Vaporeon": ("Surf",),
    "Venusaur": ("Cut",),
    "Victreebel": ("Cut",),
    "Vileplume": ("Cut",),
    "Wartortle": ("Surf", "Strength"),
    "Weepinbell": ("Cut",),
    "Wigglytuff": ("Strength",),
}

HM_TEACH_ROUTE = (
    "Teach HMs from the ITEM menu: START -> ITEM -> select HM -> USE -> choose pokemon. "
    "The POKEMON menu has no teach option."
)
HM_TEACH_OBJECTIVES = {"cut", "cut-user", "surf", "surf-user", "strength", "strength-user"}
POKE_BALL_ITEM = 0x04
POKE_BALL_PRICE = 200
CATCH_USER_OBJECTIVES = ("cut-user", "surf-user", "strength-user")
BUY_BALL_OBJECTIVES = {f"{key}-buy-balls": key for key in CATCH_USER_OBJECTIVES}
CATCH_ROUTE = "Engage wild battles and throw a Poke Ball; do not flee."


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
                "A compatible Pokemon must know the move.", "Use HM01 from the ITEM menu on a compatible party Pokemon."),
    "cut-user-buy-balls": Step("Get a Poke Ball for Cut",
                               "HM01 is in the bag, but the party cannot learn Cut and the bag has no Poke Balls.",
                               "Cerulean and Vermilion Marts sell Poke Balls for ₽200 each.",
                               "A catch requires item 0x04 and enough money.",
                               "Check MONEY, earn ₽200 if needed, then buy one Poke Ball at Cerulean or Vermilion Mart."),
    "cut-user": Step("Find a Pokemon that can learn Cut", "HM01 is in the bag, but the party cannot learn it.",
                     "Routes 24 and 25 north of Cerulean have compatible wild Pokemon; Routes 5 and 6 are alternatives.",
                     "The current party has no Cut user.",
                     "Go north to Route 24/25 for Oddish (Red) or Bellsprout (Blue); Routes 5 and 6 also have Oddish (Red) or Bellsprout (Blue). Catch it or swap in a Cut user from the PC."),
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
    "surf-user-buy-balls": Step("Get a Poke Ball for Surf",
                                "HM03 is in the bag, but the party cannot learn Surf and the bag has no Poke Balls.",
                                "Cerulean and Vermilion Marts sell Poke Balls for ₽200 each.",
                                "A catch requires item 0x04 and enough money.",
                                "Check MONEY, earn ₽200 if needed, then buy one Poke Ball at Cerulean or Vermilion Mart."),
    "surf-user": Step("Find a Pokemon that can learn Surf", "HM03 is in the bag, but the party cannot learn it.",
                      "Route 12 has compatible fishing encounters.", "The current party has no Surf user.",
                      "Get the Super Rod on Route 12, fish there for Tentacool, Krabby, or Goldeen, or swap in a Surf user from the PC."),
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
    "strength-user-buy-balls": Step("Get a Poke Ball for Strength",
                                    "HM04 is in the bag, but the party cannot learn Strength and the bag has no Poke Balls.",
                                    "Cerulean and Vermilion Marts sell Poke Balls for ₽200 each.",
                                    "A catch requires item 0x04 and enough money.",
                                    "Check MONEY, earn ₽200 if needed, then buy one Poke Ball at Cerulean or Vermilion Mart."),
    "strength-user": Step("Find a Pokemon that can learn Strength", "HM04 is in the bag, but the party cannot learn it.",
                          "Rock Tunnel has compatible wild Pokemon.", "The current party has no Strength user.",
                          "Catch Geodude, Machop, or Onix in Rock Tunnel, or swap in a Strength user from the PC."),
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

# Maps where the current objective is carried out. Used to keep unused-exit
# labels factual while that work is still unfinished on this map.
OBJECTIVE_MAPS: dict[str, tuple[int, ...]] = {
    "leave-bedroom": (38,),
    "exit-house": (37,),
    "get-starter": (0, 40),
    "route-1": (12,),
    "viridian-city": (1,),
    "deliver-parcel": (40, 42),
    "route-2": (13,),
    "viridian-forest": (47, 50, 51),
    "pewter-city": (2,),
    "pewter-gym": (54,),
    "boulder-badge": (54,),
    "route3": (14,),
    "moon": (15, 59, 68),
    "fossil": (59, 60, 61),
    "cerulean": (3,),
    "cerulean-gym": (65,),
    "cascade-badge": (65,),
    "bridge": (35,),
    "route25": (36,),
    "bill": (88,),
    "house": (62,),
    "route5": (16,),
    "route6": (16, 17, 70, 71, 73, 74, 119),
    "vermilion": (5,),
    "captain": (5, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104),
    "vermilion-gym": (92,),
    "thunder-badge": (92,),
    "tunnel": (20, 21, 81, 82, 232),
    "lavender": (4,),
    "celadon": (6,),
    "celadon-gym": (134,),
    "rainbow-badge": (134,),
    "hideout": (135, 199, 200, 201, 202, 203),
    "scope": (199, 200, 201, 202, 203),
    "fuji": (142, 143, 144, 145, 146, 147, 148),
    "flute": (149,),
    "snorlax": (23, 27),
    "fuchsia": (7,),
    "fuchsia-gym": (157,),
    "soul-badge": (157,),
    "saffron": (10,),
    "silph": (181, 207, 208, 209, 210, 211, 212, 213, 233, 234, 235, 236),
    "saffron-gym": (178,),
    "marsh-badge": (178,),
    "surf-hm": (156, 217, 218, 219, 220, 221, 222, 223, 224, 225),
    "cinnabar": (8, 32),
    "secret": (165, 214, 215, 216),
    "cinnabar-gym": (166,),
    "volcano-badge": (166,),
    "viridian": (1,),
    "viridian-gym": (45,),
    "earth-badge": (45,),
    "teeth": (156, 217, 218, 219, 220),
    "strength-hm": (155,),
    "road": (33, 34, 193),
    "plateau": (9, 108, 174, 194, 198),
    "lorelei": (9, 174, 245),
    "bruno": (246,),
    "agatha": (247,),
    "lance": (113,),
    "champion": (120,),
}


@dataclass(frozen=True)
class Objective:
    key: str
    chapter: str
    completed: tuple[str, ...]
    progress: tuple[str, ...] = ()
    # Use the same validated snapshot for selection and exploration tracking.
    bits: int = field(default=0, repr=False, compare=False)
    maps: tuple[int, ...] = field(default=(), repr=False, compare=False)
    money: int | None = field(default=None, repr=False, compare=False)

    @property
    def step(self) -> Step:
        return STEPS[self.key]

    def hint_line(self, tier: int) -> str:
        if tier < 2 or self.key == "complete":
            return ""
        step = self.step
        hint = (step.landmark, step.blocker, step.navigation)[tier - 2]
        return f"HINT: {hint}"

    def render(self, tier: int) -> str:
        step = self.step
        lines = [
            "CAMPAIGN: Beat the Champion",
            f"CHAPTER: {self.chapter}",
            f"CURRENT OBJECTIVE: {step.title}",
            f"CONTEXT: {step.context if tier or self.key == 'complete' else 'Independent exploration.'}",
            "COMPLETED: " + (", ".join(self.completed[-3:]) or "none yet"),
        ]
        hint_line = self.hint_line(tier)
        if hint_line:
            lines.append(hint_line)
        if self.key in BUY_BALL_OBJECTIVES:
            original = BUY_BALL_OBJECTIVES[self.key]
            if self.money is not None and self.money >= POKE_BALL_PRICE:
                lines.append(
                    f"POKE BALL: Buy 1 for ₽{POKE_BALL_PRICE} at Cerulean or Vermilion Mart "
                    f"(money ₽{self.money}). Then resume {original}."
                )
            else:
                money = "unknown" if self.money is None else f"₽{self.money}"
                lines.append(
                    f"POKE BALL: Cannot buy yet: 1 costs ₽{POKE_BALL_PRICE}; money {money}. "
                    f"Earn enough first, then buy at Cerulean or Vermilion Mart. Then resume {original}."
                )
        if self.key in CATCH_USER_OBJECTIVES:
            lines.append(f"CATCH ROUTE: {CATCH_ROUTE}")
        if self.key in HM_TEACH_OBJECTIVES:
            lines.append(f"HM ROUTE: {HM_TEACH_ROUTE}")
        lines.append("Focus on the current objective and resume it after interruptions.")
        return "\n".join(lines)


def event_bits(status: dict[str, Any]) -> int:
    raw = "" if "event_bits" not in status else status["event_bits"]
    if not isinstance(raw, str):
        raise ValueError("invalid event_bits")
    try:
        return int.from_bytes(bytes.fromhex(raw), "little")
    except ValueError:
        raise ValueError("invalid event_bits") from None


def _party_move_names(status: dict[str, Any]) -> set[Any]:
    names: set[Any] = set()
    for mon in status.get("party") or []:
        mon_moves = mon.get("moves", [])
        if mon_moves is None:
            raise ValueError("invalid moves")
        names.update(move.get("name") for move in mon_moves)
    return names


def _hm_objective_key(status: dict[str, Any], move: str, key: str) -> str:
    party = status.get("party") or []
    if not party or any(not mon.get("species") for mon in party):
        return key
    if any(move in HM_COMPATIBILITY.get(mon["species"], ()) for mon in party):
        return key
    return f"{key}-user"


def select(status: dict[str, Any], milestone: str, visited: set[int]) -> Objective:
    """Recompute from this save. Visits prove travel only, never a story event.

    Numbers follow pret/pokered constants/{event,map,item}_constants.asm.
    Map groups include their interiors so Continue works without world memory.
    """
    here = status.get("map_id")
    maps = visited | {here} | set(status.get("towns_visited") or [])
    events = event_bits(status)
    bag = {item["id"] for item in status.get("bag") or [] if "id" in item}
    moves = _party_move_names(status)
    done = list(status.get("badges") or [])
    chapter = milestone.split("-")[0].title() + " Badge"
    raw_money = status.get("money")
    money = raw_money if isinstance(raw_money, int) else None

    def flag(index: int) -> bool:
        return bool(events & (1 << index))

    def goal(key: str, **advances: bool) -> Objective:
        progress = tuple(k for k, value in advances.items() if value)
        if key in CATCH_USER_OBJECTIVES and POKE_BALL_ITEM not in bag:
            key = f"{key}-buy-balls"
        return Objective(
            key, chapter, tuple(done), progress, bits=events, maps=OBJECTIVE_MAPS.get(key, ()),
            money=money if key in BUY_BALL_OBJECTIVES else None,
        )

    def gym(key: str, room: int) -> Objective:
        return goal(milestone if room in maps else key)

    if milestone == "complete" or status.get("champion"):
        return Objective("complete", "League complete", ("Champion",), bits=events)
    if milestone == "cascade-badge":
        if maps & {3, 62, 63, 64, 65, 66, 67, 35, 36, 88} or flag(EVENT_BEAT_CERULEAN_RIVAL):
            done.append("Cerulean")
            return gym("cerulean-gym", 65)
        if flag(EVENT_GOT_DOME_FOSSIL) or flag(EVENT_GOT_HELIX_FOSSIL) or bag & {0x29, 0x2A}:
            done.append("Fossil")
            return goal("cerulean")
        if maps & {59, 60, 61} or flag(EVENT_BEAT_MT_MOON_EXIT_SUPER_NERD):
            return goal("fossil", basement=60 in maps, lower=61 in maps, nerd=flag(EVENT_BEAT_MT_MOON_EXIT_SUPER_NERD))
        return goal("moon" if maps & {14, 15, 68} else "route3")

    if milestone == "thunder-badge":
        if 92 in maps:
            return goal(milestone, first_lock=flag(EVENT_1ST_LOCK_OPENED), second_lock=flag(EVENT_2ND_LOCK_OPENED))
        if flag(EVENT_GOT_HM01) or flag(EVENT_SS_ANNE_LEFT) or 0xC4 in bag or "Cut" in moves:
            done.append("Cut" if "Cut" in moves else "HM01")
            return goal("vermilion-gym" if "Cut" in moves else _hm_objective_key(status, "Cut", "cut"))
        if not (flag(EVENT_GOT_SS_TICKET) or 0x3F in bag):
            if maps & {36, 88} or flag(EVENT_MET_BILL) or flag(EVENT_USED_CELL_SEPARATOR_ON_BILL):
                return goal("bill", cottage=88 in maps, met=flag(EVENT_MET_BILL),
                            separator=flag(EVENT_USED_CELL_SEPARATOR_ON_BILL))
            if 35 in maps or flag(EVENT_GOT_NUGGET) or flag(EVENT_BEAT_ROUTE24_ROCKET):
                return goal("route25", nugget=flag(EVENT_GOT_NUGGET), rocket=flag(EVENT_BEAT_ROUTE24_ROCKET))
            return goal("bridge", rival=flag(EVENT_BEAT_CERULEAN_RIVAL))
        done.append("S.S. Ticket")
        if maps.intersection(range(89, 105)) or 5 in maps:
            return goal("captain", ship=bool(maps.intersection(range(95, 105))), cabin=101 in maps,
                        helped=flag(EVENT_RUBBED_CAPTAINS_BACK))
        if maps & {17, 73}:
            return goal("vermilion")
        if maps & {16, 70, 71, 72, 74, 119}:
            return goal("route6", tunnel=119 in maps, south=74 in maps)
        if 62 in maps or flag(EVENT_BEAT_CERULEAN_ROCKET_THIEF):
            return goal("route5", thief=flag(EVENT_BEAT_CERULEAN_ROCKET_THIEF))
        return goal("house", guard_gone=bool(status.get("cerulean_guard_gone")))

    if milestone == "rainbow-badge":
        if 6 in maps or maps.intersection(range(122, 141)) or flag(EVENT_FOUND_ROCKET_HIDEOUT):
            return gym("celadon-gym", 134)
        if maps & {4, 18, 19, 77, 80, 121} or maps.intersection(range(141, 152)):
            return goal("celadon", tunnel=121 in maps, west=18 in maps)
        if maps & {82, 232}:
            return goal("lavender", basement=232 in maps)
        return goal("tunnel", east=20 in maps, mountain=21 in maps)

    if milestone == "soul-badge":
        if 7 in maps or maps.intersection(range(152, 159)) or flag(EVENT_GOT_HM03):
            return gym("fuchsia-gym", 157)
        if flag(EVENT_BEAT_ROUTE12_SNORLAX) or flag(EVENT_BEAT_ROUTE16_SNORLAX):
            return goal("fuchsia", coast=bool(maps & {24, 25, 28}), gate=bool(maps & {26, 29}))
        if flag(EVENT_GOT_POKE_FLUTE) or 0x49 in bag:
            return goal("snorlax")
        if flag(EVENT_RESCUED_MR_FUJI) or flag(EVENT_RESCUED_MR_FUJI_2):
            return goal("flute")
        if 0x48 in bag or flag(EVENT_BEAT_GHOST_MAROWAK):
            return goal("fuji", tower=142 in maps, ghost=flag(EVENT_BEAT_GHOST_MAROWAK))
        if (flag(EVENT_FOUND_ROCKET_HIDEOUT) or flag(EVENT_ENTERED_ROCKET_HIDEOUT)
                or flag(EVENT_BEAT_ROCKET_HIDEOUT_GIOVANNI) or 0x4A in bag
                or maps.intersection(range(199, 204))):
            return goal("scope", lift=0x4A in bag, boss=flag(EVENT_BEAT_ROCKET_HIDEOUT_GIOVANNI))
        return goal("hideout", arcade=135 in maps)

    if milestone == "marsh-badge":
        if flag(EVENT_BEAT_SILPH_CO_GIOVANNI) or 178 in maps:
            return gym("saffron-gym", 178)
        saffron = 10 in maps or maps.intersection(range(175, 184))
        offices = maps.intersection(range(207, 214)) or maps.intersection(range(233, 237))
        if saffron or offices or 0x30 in bag or flag(EVENT_BEAT_SILPH_CO_RIVAL):
            return goal("silph", office=181 in maps, card=0x30 in bag, rival=flag(EVENT_BEAT_SILPH_CO_RIVAL))
        return goal("saffron", drink=bool(bag & {0x3C, 0x3D, 0x3E}), gate=bool(status.get("saffron_open")))

    if milestone == "volcano-badge":
        if 0x2B in bag or 166 in maps:
            return gym("cinnabar-gym", 166)
        if 8 in maps or maps.intersection(range(165, 174)) or maps & {214, 215, 216}:
            return goal("secret", mansion=165 in maps, basement=216 in maps)
        if "Surf" in moves:
            return goal("cinnabar", sea=32 in maps)
        if flag(EVENT_GOT_HM03) or 0xC6 in bag:
            return goal(_hm_objective_key(status, "Surf", "surf"))
        return goal("surf-hm", park=220 in maps, west=219 in maps, house=222 in maps)

    if milestone == "earth-badge":
        # Viridian was visited before Brock. Only a current visit or gym entry counts here.
        if 45 in maps or flag(EVENT_VIRIDIAN_GYM_OPEN):
            return goal(milestone if 45 in maps else "viridian-gym")
        return goal("viridian-gym" if here in {1, 41, 42, 43, 44} else "viridian")

    if milestone in {"elite-four", "champion"}:
        chapter = "Elite Four"
        # A loss leaves wins set until the lobby reloads. Only trust a round
        # flag inside its own room, never the previous challenge's map history.
        if here == 120:
            return goal("champion")
        if here == 113:
            return goal("champion" if flag(EVENT_BEAT_LANCE) else "lance")
        if here == 247:
            return goal("lance" if flag(EVENT_BEAT_AGATHAS_ROOM_TRAINER_0) else "agatha")
        if here == 246:
            return goal("agatha" if flag(EVENT_BEAT_BRUNOS_ROOM_TRAINER_0) else "bruno")
        if here == 245:
            return goal("bruno" if flag(EVENT_BEAT_LORELEIS_ROOM_TRAINER_0) else "lorelei")
        if here in {9, 174}:
            return goal("lorelei")
        if "Strength" in moves:
            if maps & {108, 194, 198, 9, 174}:
                return goal("plateau", second=194 in maps, third=198 in maps)
            return goal("road", gate=193 in maps, checks=34 in maps)
        if flag(EVENT_GOT_HM04) or 0xC7 in bag:
            return goal(_hm_objective_key(status, "Strength", "strength"))
        return goal("strength-hm" if 0x40 in bag or flag(EVENT_GAVE_GOLD_TEETH) else "teeth")

    chapter = "Boulder Badge"
    story = status.get("story") or {}
    if story.get("got_starter"):
        done.append("Starter")
    if story.get("oaks_parcel") == "delivered" or story.get("got_pokedex"):
        done.append("Parcel delivered")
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
    last_objective: Objective | None = None
    error: str | None = None
    logged_error: str | None = None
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
