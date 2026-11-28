"""
intents.py - the intent list for the F1 assistant (Milestone 3, Member 1).

THIS IS A DRAFT. Agree the intent names and the required entities with
Member 2 (Cypher templates) before anyone builds on it. Everything else in
the project (classifiers, entity checks) reads this one file, so changing an
intent here changes it everywhere.

Slot names (the entities passed to Cypher):
    driver, driver_b      driverId of the 1st / 2nd driver
    constructor           constructorId
    circuit               circuitId
    race                  raceId
    gp_name               Grand Prix name, e.g. "German Grand Prix"
    year                  one season
    year_from, year_to    a range of seasons (both ends included)
                          ("before 2020" becomes year_to = 2019)

"required" is a list. A plain string means that slot must be present.
A tuple means "at least ONE of these slots must be present".
"""

OUT_OF_SCOPE = "out_of_scope"
PODIUM_PREDICTION = "podium_prediction"

YEAR_SLOTS = ("year", "year_from", "year_to")

INTENTS = {
    "driver_performance": {
        "description": "Results of ONE driver: season points and wins, "
                       "career podiums, average finish at a circuit.",
        "required": ["driver"],
        "optional": ["year", "year_from", "year_to", "circuit", "race",
                     "constructor"],
        "example": "How many podiums did Leclerc get in 2022?",
    },
    "constructor_performance": {
        "description": "Results of ONE constructor (team): season points, "
                       "wins, reliability over a period.",
        "required": ["constructor"],
        "optional": ["year", "year_from", "year_to", "circuit"],
        "example": "How reliable was Williams between 2014 and 2021?",
    },
    "head_to_head": {
        "description": "Compare TWO drivers in the races where they drove "
                       "for the same team.",
        "required": ["driver", "driver_b"],
        "optional": ["constructor", "year", "year_from", "year_to",
                     "circuit"],
        "example": "Who finished ahead more often, Norris or Ricciardo "
                   "at McLaren?",
    },
    "race_circuit_facts": {
        "description": "Facts about a race or a circuit: winner and podium, "
                       "races held at a circuit, circuit location.",
        "required": [("race", "circuit")],
        "optional": ["year", "year_from", "year_to"],
        "example": "Who won the 2019 German Grand Prix?",
    },
    "qualifying_grid": {
        "description": "Qualifying and starting grid: pole positions, "
                       "places gained from the grid, Q3 appearances.",
        "required": [("driver", "circuit", "race", "year")],
        "optional": ["constructor", "year_from", "year_to"],
        "example": "Which driver gained the most places from the grid "
                   "at Monza in 2021?",
    },
    "pitstops_strategy": {
        "description": "Pit stops: fastest stops in a race, average stops "
                       "per driver.",
        "required": [("race", "circuit", "driver")],
        "optional": ["year", "year_from", "year_to", "constructor"],
        "example": "What was the fastest pit stop at the 2023 Qatar "
                   "Grand Prix?",
    },
    "season_history": {
        "description": "A season or a period: points leader, drivers per "
                       "season, team changes between seasons.",
        "required": [("year", "year_from", "year_to")],
        "optional": ["driver", "constructor"],
        "example": "Which drivers changed teams between 2020 and 2021?",
    },
    # The extra (10th) intent the brief asks us to add. Change it if the
    # team prefers another one.
    "driver_profile": {
        "description": "Basic facts about a driver: nationality, date of "
                       "birth, number, teams driven for, first and last season.",
        "required": ["driver"],
        "optional": [],
        "example": "What nationality is Lando Norris?",
    },
    PODIUM_PREDICTION: {
        "description": "Predict whether a driver finishes on the podium in "
                       "a race (runs the Milestone 1 model).",
        "required": ["driver"],
        "optional": ["constructor", "circuit", "race", "gp_name", "year"],
        "example": "Predict Norris at the 2024 Miami Grand Prix",
    },
    OUT_OF_SCOPE: {
        "description": "Anything the knowledge graph cannot answer: other "
                       "topics, or Formula 1 data we do not store "
                       "(lap times, weather, tyres, news).",
        "required": [],
        "optional": [],
        "example": "What is the weather like in Cairo today?",
    },
}

# Which kind of entity each slot holds (used to pick between a driver and a
# team with the same name, e.g. "Williams").
SLOT_TYPE = {
    "driver": "driver",
    "driver_b": "driver",
    "constructor": "constructor",
    "circuit": "circuit",
    "race": "gp",
    "gp_name": "gp",
}

# Words used when the assistant has to ask the user for a missing entity.
SLOT_PHRASE = {
    "driver": "driver",
    "driver_b": "second driver",
    "constructor": "team",
    "circuit": "circuit",
    "race": "Grand Prix and year (for example: the 2019 German Grand Prix)",
    "year": "season",
    "year_from": "season",
    "year_to": "season",
}


# Shorter words, used when the question lists several options.
SHORT_PHRASE = {
    "driver": "driver",
    "driver_b": "second driver",
    "constructor": "team",
    "circuit": "circuit",
    "race": "race",
    "year": "season",
    "year_from": "season",
    "year_to": "season",
}


def required_groups(intent):
    """The requirements of an intent, always as a list of tuples."""
    groups = []
    for item in INTENTS.get(intent, {}).get("required", []):
        groups.append(item if isinstance(item, tuple) else (item,))
    return groups


def allowed_slots(intent):
    """Every slot an intent can use (required and optional)."""
    info = INTENTS.get(intent)
    if not info:
        return set()
    slots = set(info.get("optional", []))
    for group in required_groups(intent):
        slots.update(group)
    return slots


def allowed_types(intent):
    """The kinds of entity (driver, constructor, ...) an intent can use."""
    return {SLOT_TYPE[s] for s in allowed_slots(intent) if s in SLOT_TYPE}


def unmet_groups(intent, entities):
    """The requirement groups that are not satisfied by these entities."""
    return [g for g in required_groups(intent)
            if not any(slot in entities for slot in g)]


def question_for_group(group):
    """A short question asking the user for the missing information."""
    if len(group) == 1:
        return f"Which {SLOT_PHRASE.get(group[0], group[0])} do you mean?"
    names = []
    for slot in group:
        short = SHORT_PHRASE.get(slot, slot)
        if short not in names:
            names.append(short)
    if len(names) == 1:
        return f"Which {names[0]} do you mean?"
    return "Which " + ", ".join(names[:-1]) + f" or {names[-1]} do you mean?"
