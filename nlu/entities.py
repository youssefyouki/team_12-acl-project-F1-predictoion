"""
entities.py - entity extraction for the F1 assistant (Milestone 3, Member 1).

Input : the user's message (plus the intent and the session cache, if known).
Output: the entities as IDs (driverId, constructorId, circuitId, raceId, year)
        and a status:
            "ok"         everything needed is there
            "missing"    a required entity is absent  -> ask the user
            "ambiguous"  a name matches several things -> ask the user

How it works, in simple words:
  1. Build a dictionary from the CSV files: every name or alias a user might
     type ("hamilton", "lewis hamilton", "redbull", "monte carlo") points to
     one or more IDs. Names are normalised first (lowercase, no accents, no
     spaces) so "Red Bull", "redbull" and "RED-BULL" are the same key.
  2. Slide a window of 1-6 words over the message, longest window first, and
     look each window up in the dictionary.
  3. If a name points to several things (e.g. "Schumacher"), try to decide:
       a) keep only what fits the intent (a "reliability" question wants a
          team, so "Williams" is the team and not the driver),
       b) keep only what was active in the season(s) in the message,
       c) keep a candidate that is far more prominent than all the others
          (Lewis Hamilton has far more races than Duncan Hamilton).
     If it is still unclear, return "ambiguous" and let the app ask.
  4. Parse years and ranges with regular expressions.
  5. Merge the new entities into the session cache (follow-ups).
"""

import os
import re
import unicodedata

import pandas as pd

try:                                    # fuzzy matching is optional
    from rapidfuzz import fuzz, process
except ImportError:                     # pragma: no cover
    fuzz = process = None

from .intents import (
    YEAR_SLOTS,
    allowed_slots,
    allowed_types,
    question_for_group,
    unmet_groups,
)

# --------------------------------------------------------------------------
# Settings you may want to tune (and explain in the report)
# --------------------------------------------------------------------------
PROMINENCE_RATIO = 5.0     # a candidate wins if it has >= 5x the entries of the next
MIN_PROMINENT_ENTRIES = 10  # ... and at least this many entries
FUZZY_CUTOFF = 88          # 0-100, how close a typo must be to count (6-letter words)
FUZZY_CUTOFF_LONG = 85     # words of 7+ letters: one wrong/swapped letter scores 85-88
FUZZY_MARGIN = 3           # two names within this many points of the best are "close"
MAX_WINDOW = 6             # longest name (in words) we look for

# Words that are also names but almost never mean the name in a question.
STOP_TOKENS = {
    "may", "march", "will", "can", "one", "who", "how", "the", "and", "for",
    "was", "are", "his", "him", "per", "not", "did", "has", "had", "its",
    # ordinary question words that are also surnames or team words
    # (e.g. the driver Paddy Driver: "Which driver gained the most places?")
    "driver", "drivers", "team", "teams", "race", "races", "best", "first",
    "last", "most", "points", "place", "places", "stop", "stops", "pole",
    "grid", "win", "wins", "won", "season", "seasons", "lap", "laps",
}

# Words removed from the END of a team name to get a short alias
# ("Haas F1 Team" -> "haas") and from the START ("Scuderia Ferrari").
CONSTRUCTOR_TRAILING = {"f1", "team", "racing", "motorsport", "motorsports",
                        "motors", "engineering", "cars", "automobiles", "gp"}
CONSTRUCTOR_LEADING = {"scuderia", "team"}

# Words removed ANYWHERE from a circuit name to get a short alias
# ("Autodromo Nazionale di Monza" -> "monza").
CIRCUIT_GENERIC = {"circuit", "autodromo", "autodrome", "nazionale",
                   "international", "grand", "prix", "de", "di", "del",
                   "della", "des", "of", "the", "gp", "racing"}

# Extra aliases, written as: alias -> a name that exists in the CSV.
# If the target is not found in your CSV the alias is skipped (see
# EntityExtractor.unresolved_aliases to check which ones).
CONSTRUCTOR_ALIASES = {
    "mercedes amg": "mercedes",
    "mercedes benz": "mercedes",
    "mercedes amg petronas": "mercedes",
    "merc": "mercedes",
    "red bull racing": "red bull",
    "scuderia ferrari": "ferrari",
    "alpha tauri": "alphatauri",
    "alfa romeo racing": "alfa romeo",
    "williams racing": "williams",
    "aston martin aramco": "aston martin",
}
CIRCUIT_ALIASES = {
    "cota": "americas",
    "barcelona": "catalunya",
    "montmelo": "catalunya",
    "gilles villeneuve": "villeneuve",
}


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def normalize(text):
    """lowercase, remove accents, keep only letters and digits, single spaces."""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def compact(text):
    """Normalised text without any space ("Red Bull" -> "redbull")."""
    return normalize(text).replace(" ", "")


def _s(value):
    return "" if pd.isna(value) else str(value)


def _strip_words(text, trailing=(), leading=(), anywhere=()):
    tokens = normalize(text).split()
    while tokens and tokens[0] in leading:
        tokens = tokens[1:]
    while tokens and tokens[-1] in trailing:
        tokens = tokens[:-1]
    tokens = [t for t in tokens if t not in anywhere]
    return " ".join(tokens)


YEAR = r"(?<!\d)(19[5-9]\d|20[0-2]\d)(?!\d)"


def parse_years(text):
    """
    Find seasons in the message.
      "in 2021"                      -> {"year": 2021}
      "between 2014 and 2021"        -> {"year_from": 2014, "year_to": 2021}
      "2014-2021"                    -> {"year_from": 2014, "year_to": 2021}
      "before 2020"                  -> {"year_to": 2019}   (strictly before)
      "after 2015"                   -> {"year_from": 2016}
      "since 2015"                   -> {"year_from": 2015}
      "until 2019" / "up to 2019"    -> {"year_to": 2019}
    """
    t = text.lower()
    out = {}

    m = (re.search(rf"\b(?:between|from)\s+{YEAR}\s*(?:and|to|until|through|-|\u2013|\u2014)\s*{YEAR}", t)
         or re.search(rf"{YEAR}\s*(?:-|\u2013|\u2014|to|through|until)\s*{YEAR}", t))
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return {"year_from": min(a, b), "year_to": max(a, b)}

    m = re.search(rf"\b(?:before|prior to|earlier than)\s+{YEAR}", t)
    if m:
        out["year_to"] = int(m.group(1)) - 1
    m = re.search(rf"\b(?:after|later than)\s+{YEAR}", t)
    if m:
        out["year_from"] = int(m.group(1)) + 1
    m = re.search(rf"\bsince\s+{YEAR}", t)
    if m:
        out["year_from"] = int(m.group(1))
    m = re.search(rf"\b(?:until|till|up to|through)\s+{YEAR}", t)
    if m:
        out["year_to"] = int(m.group(1))
    if out:
        return out

    years = sorted({int(y) for y in re.findall(YEAR, t)})
    if len(years) == 1:
        return {"year": years[0]}
    if len(years) >= 2:                        # "2020 and 2021" -> a range
        return {"year_from": years[0], "year_to": years[-1]}
    return {}


def year_set(entities):
    """All the seasons an entity dict talks about (used to disambiguate)."""
    if entities.get("year") is not None:
        return {entities["year"]}
    lo, hi = entities.get("year_from"), entities.get("year_to")
    if lo is None and hi is None:
        return set()
    return set(range(lo if lo is not None else 1950,
                     (hi if hi is not None else 2024) + 1))


def merge_entities(cache, new):
    """
    Put the entities of a new message into the session cache.
    A follow-up replaces only the slot it names:
        "And in 2020?"      keeps the driver/team, replaces the season
        "What about Norris" keeps the season, replaces the driver
    """
    merged = dict(cache or {})
    if any(k in new for k in YEAR_SLOTS):
        for k in YEAR_SLOTS:
            merged.pop(k, None)
    if "gp_name" in new or "race" in new:
        for k in ("race", "gp_name", "circuit"):
            merged.pop(k, None)
    elif "circuit" in new:
        for k in ("race", "gp_name"):
            merged.pop(k, None)
    merged.update(new)
    return merged


# --------------------------------------------------------------------------
# The extractor
# --------------------------------------------------------------------------
class EntityExtractor:
    def __init__(self, data_dir="data", prominence_ratio=PROMINENCE_RATIO,
                 min_entries=MIN_PROMINENT_ENTRIES, fuzzy=True,
                 fuzzy_cutoff=FUZZY_CUTOFF):
        self.data_dir = data_dir
        self.prominence_ratio = prominence_ratio
        self.min_entries = min_entries
        self.use_fuzzy = fuzzy and process is not None
        self.fuzzy_cutoff = fuzzy_cutoff

        self.keys = {}               # compact name -> set of (type, id)
        self.names = {}              # (type, id) -> plain name
        self.entries = {}            # (type, id) -> how many races (prominence)
        self.seasons = {}            # (type, id) -> set of seasons active
        self.span = {}               # (type, id) -> (first year, last year)
        self.gp_races = {}           # (gp name, year) -> raceId
        self.circuit_year_races = {}  # (circuitId, year) -> [raceId, ...]
        self.race_info = {}          # raceId -> (year, gp name, circuitId)
        self.unresolved_aliases = []

        self._load()
        self._fuzzy_keys = [k for k in self.keys if 6 <= len(k) <= 20]

    # ---------------------------------------------------------------- loading
    def _read(self, filename, required=True, **kwargs):
        path = os.path.join(self.data_dir, filename)
        if not os.path.exists(path):
            if required:
                raise FileNotFoundError(
                    f"{filename} not found in '{self.data_dir}'. Copy the CSV "
                    f"files of Milestone 1 into that folder.")
            return None
        return pd.read_csv(path, na_values="\\N", **kwargs)

    def _add(self, etype, text, ident):
        key = compact(text)
        if len(key) >= 3 and key not in STOP_TOKENS:
            self.keys.setdefault(key, set()).add((etype, ident))

    def _load(self):
        drivers = self._read("drivers.csv")
        constructors = self._read("constructors.csv")
        circuits = self._read("circuits.csv")
        races = self._read("races.csv")
        results = self._read("results.csv", required=False,
                             usecols=["raceId", "driverId", "constructorId"])

        # --- races ---------------------------------------------------------
        for r in races.to_dict("records"):
            rid, year, cid = int(r["raceId"]), int(r["year"]), int(r["circuitId"])
            name = _s(r["name"])
            self.race_info[rid] = (year, name, cid)
            self.gp_races.setdefault((name, year), rid)
            self.circuit_year_races.setdefault((cid, year), []).append(rid)
            self.seasons.setdefault(("circuit", cid), set()).add(year)
            self.entries[("circuit", cid)] = self.entries.get(("circuit", cid), 0) + 1
        for name in {v[1] for v in self.race_info.values()}:
            self.names[("gp", name)] = name
            self._add("gp", name, name)
            self._add("gp", normalize(name).replace("grand prix", "gp"), name)

        # --- how active is each driver / team (prominence, seasons) -----------
        if results is not None:
            joined = results.merge(races[["raceId", "year"]], on="raceId")
            for etype, col in (("driver", "driverId"), ("constructor", "constructorId")):
                for ident, grp in joined.groupby(col):
                    key = (etype, int(ident))
                    self.entries[key] = len(grp)
                    self.seasons[key] = set(int(y) for y in grp["year"])
                    self.span[key] = (int(grp["year"].min()), int(grp["year"].max()))

        # --- drivers -------------------------------------------------------------
        for r in drivers.to_dict("records"):
            did = int(r["driverId"])
            fore, sur = _s(r["forename"]), _s(r["surname"])
            self.names[("driver", did)] = f"{fore} {sur}".strip()
            self._add("driver", f"{fore} {sur}", did)
            self._add("driver", sur, did)
            self._add("driver", _s(r.get("driverRef", "")).replace("_", " "), did)
            sur_tokens = normalize(sur).split()
            if len(sur_tokens) > 1 and len(sur_tokens[-1]) >= 4:   # "de Angelis"
                self._add("driver", sur_tokens[-1], did)

        # --- constructors ------------------------------------------------------------
        by_name = {}
        for r in constructors.to_dict("records"):
            cid = int(r["constructorId"])
            name = _s(r.get("name", r.get("constructor_name", "")))
            self.names[("constructor", cid)] = name
            self._add("constructor", name, cid)
            self._add("constructor", _s(r.get("constructorRef", "")).replace("_", " "), cid)
            short = _strip_words(name, CONSTRUCTOR_TRAILING, CONSTRUCTOR_LEADING)
            self._add("constructor", short, cid)
            by_name.setdefault(compact(short), set()).add(cid)
            by_name.setdefault(compact(name), set()).add(cid)
        for alias, target in CONSTRUCTOR_ALIASES.items():
            ids = by_name.get(compact(target))
            if not ids:
                self.unresolved_aliases.append(alias)
                continue
            for cid in ids:
                self._add("constructor", alias, cid)

        # --- circuits ------------------------------------------------------------------
        per_country = {}
        for r in circuits.to_dict("records"):
            per_country.setdefault(_s(r.get("country", "")), []).append(int(r["circuitId"]))
        for r in circuits.to_dict("records"):
            cid = int(r["circuitId"])
            name = _s(r.get("name", r.get("circuit_name", "")))
            self.names[("circuit", cid)] = name
            self._add("circuit", name, cid)
            self._add("circuit", _strip_words(name, anywhere=CIRCUIT_GENERIC), cid)
            self._add("circuit", _s(r.get("circuitRef", "")).replace("_", " "), cid)
            self._add("circuit", _s(r.get("location", r.get("circuit_loc", ""))), cid)
            country = _s(r.get("country", r.get("circuit_country", "")))
            if country and len(per_country.get(country, [])) == 1:
                self._add("circuit", country, cid)
        for alias, target in CIRCUIT_ALIASES.items():
            hits = [i for (t, i) in self.keys.get(compact(target), set()) if t == "circuit"]
            if not hits:
                self.unresolved_aliases.append(alias)
                continue
            for cid in hits:
                self._add("circuit", alias, cid)

    # --------------------------------------------------------------- labelling
    def label(self, etype, ident):
        name = self.names.get((etype, ident), str(ident))
        if etype == "driver" and (etype, ident) in self.span:
            lo, hi = self.span[(etype, ident)]
            return f"{name} ({lo}\u2013{hi})" if lo != hi else f"{name} ({lo})"
        return name

    def candidate(self, etype, ident):
        return {"type": etype, "id": ident,
                "name": self.names.get((etype, ident), str(ident)),
                "label": self.label(etype, ident)}

    def describe(self, entities):
        """Human readable version of the entities (for showing the cache)."""
        out = {}
        for slot, etype in (("driver", "driver"), ("driver_b", "driver"),
                            ("constructor", "constructor"), ("circuit", "circuit")):
            if slot in entities:
                out[slot] = self.names.get((etype, entities[slot]), str(entities[slot]))
        if "race" in entities:
            year, name, _ = self.race_info.get(entities["race"], ("?", "?", None))
            out["race"] = f"{year} {name}"
        elif "gp_name" in entities:
            out["gp_name"] = entities["gp_name"]
        for slot in YEAR_SLOTS:
            if slot in entities:
                out[slot] = entities[slot]
        return out

    # ---------------------------------------------------------------- scanning
    def _scan(self, tokens):
        """Find every name in the message. Longest names first, no overlaps."""
        used = [False] * len(tokens)
        found = []
        for n in range(min(MAX_WINDOW, len(tokens)), 0, -1):
            for i in range(len(tokens) - n + 1):
                if any(used[i:i + n]):
                    continue
                key = "".join(tokens[i:i + n])
                if key in self.keys:
                    found.append({"start": i, "end": i + n, "matches": self.keys[key]})
                    for j in range(i, i + n):
                        used[j] = True

        if self.use_fuzzy:                   # typos: "hamiltn", "verstapen"
            for i, tok in enumerate(tokens):
                if used[i] or len(tok) < 6 or tok in STOP_TOKENS:
                    continue
                cutoff = self.fuzzy_cutoff if len(tok) < 7 else min(self.fuzzy_cutoff,
                                                                    FUZZY_CUTOFF_LONG)
                hits = process.extract(tok, self._fuzzy_keys, scorer=fuzz.ratio,
                                       score_cutoff=cutoff, limit=4)
                if not hits:
                    continue
                # Safeguard: when two different names are about equally close, keep
                # BOTH so the resolver reports "ambiguous" and the app asks the user
                # instead of silently picking one.
                best = hits[0][1]
                matches = set()
                for key, score, _ in hits:
                    if best - score <= FUZZY_MARGIN:
                        matches |= self.keys[key]
                found.append({"start": i, "end": i + 1, "matches": matches})
                used[i] = True

        found.sort(key=lambda m: m["start"])
        return found

    def _resolve(self, matches, years, wanted_types):
        """Decide which of the possible matches is meant (or say it is ambiguous)."""
        by_type = {}
        for etype, ident in matches:
            by_type.setdefault(etype, set()).add(ident)

        if wanted_types:                                  # a) fit the intent
            kept = {t: ids for t, ids in by_type.items() if t in wanted_types}
            if kept:
                by_type = kept
        if years:                                         # b) fit the season
            for t in list(by_type):
                active = {i for i in by_type[t] if self.seasons.get((t, i), set()) & years}
                if active:
                    by_type[t] = active

        scored = sorted(((self.entries.get((t, i), 0), t, i)
                         for t, ids in by_type.items() for i in ids), reverse=True)
        if len(scored) == 1:
            return ("resolved", scored[0][1], scored[0][2])
        top, second = scored[0][0], scored[1][0]          # c) prominence
        if top >= self.min_entries and top >= self.prominence_ratio * max(second, 1):
            return ("resolved", scored[0][1], scored[0][2])
        return ("ambiguous", [(t, i) for _, t, i in scored])

    def _assign(self, mentions, tokens, years, wanted_types):
        entities, ambiguous = {}, []

        def next_driver_slot():
            used = {k for k in ("driver", "driver_b") if k in entities}
            used |= {a["slot"] for a in ambiguous if a["slot"] in ("driver", "driver_b")}
            for slot in ("driver", "driver_b"):
                if slot not in used:
                    return slot
            return None

        for m in mentions:
            outcome = self._resolve(m["matches"], years, wanted_types)
            if outcome[0] == "resolved":
                _, etype, ident = outcome
                if etype == "driver":
                    if ident in (entities.get("driver"), entities.get("driver_b")):
                        continue
                    slot = next_driver_slot()
                    if slot:
                        entities[slot] = ident
                elif etype == "constructor":
                    entities.setdefault("constructor", ident)
                elif etype == "circuit":
                    entities.setdefault("circuit", ident)
                elif etype == "gp":
                    entities.setdefault("gp_name", ident)
            else:
                cands = outcome[1][:6]
                first_type = cands[0][0]
                slot = next_driver_slot() if first_type == "driver" else {
                    "constructor": "constructor", "circuit": "circuit",
                    "gp": "gp_name"}.get(first_type, first_type)
                if slot:
                    ambiguous.append({
                        "slot": slot,
                        "mention": " ".join(tokens[m["start"]:m["end"]]),
                        "candidates": [self.candidate(t, i) for t, i in cands],
                    })
        return entities, ambiguous

    # ------------------------------------------------------------- masking
    MASK_WORD = {"driver": "driver", "constructor": "team",
                 "circuit": "circuit", "gp": "race"}

    def mask(self, message):
        """
        Replace every name in the message by a generic word, so a classifier
        compares the WORDING of the question and not who it is about:
          "Where was Max Verstappen born?"  -> "Where was driver born?"
          "Hamilton's lap record at Monza"  -> "driver's lap record at circuit"
        Everything else (case, punctuation, years, other words) is kept
        exactly as typed, so the text stays a natural sentence.
        """
        message = str(message)
        chars, origin = [], []              # normalised chars -> original index
        for i, ch in enumerate(message):
            for c in unicodedata.normalize("NFKD", ch):
                if not unicodedata.combining(c):
                    chars.append(c.lower())
                    origin.append(i)
        norm = "".join(chars)
        toks = [(m.group(), m.start(), m.end())
                for m in re.finditer(r"[a-z0-9]+", norm)]
        spans = self._scan([t[0] for t in toks])

        out, pos = [], 0
        for m in spans:                      # _scan returns them in order
            first, last = toks[m["start"]], toks[m["end"] - 1]
            start, end = origin[first[1]], origin[last[2] - 1] + 1
            etype = max(m["matches"],
                        key=lambda te: self.entries.get(te, 0))[0]
            out.append(message[pos:start])
            out.append(self.MASK_WORD.get(etype, etype))
            pos = end
        out.append(message[pos:])
        return "".join(out)

    # --------------------------------------------------------- derived values
    def _derive_race(self, merged, intent):
        gp, year = merged.get("gp_name"), merged.get("year")
        if gp and year is not None:
            rid = self.gp_races.get((gp, year))
            if rid:
                merged["race"] = rid
            else:
                merged.pop("race", None)
        elif (merged.get("circuit") is not None and year is not None
              and "race" not in merged
              and (intent is None or "race" in allowed_slots(intent))):
            rids = self.circuit_year_races.get((merged["circuit"], year), [])
            if len(rids) == 1:
                merged["race"] = rids[0]
        if "race" in merged:
            ryear, rname, rcircuit = self.race_info[merged["race"]]
            merged.setdefault("circuit", rcircuit)
            merged.setdefault("gp_name", rname)
            if not any(k in merged for k in YEAR_SLOTS):
                merged["year"] = ryear

    # ------------------------------------------------------------ main method
    def resolve(self, message, intent=None, cache=None):
        """
        Understand the entities in one message.

        Returns a dict:
          entities       the entities to use now (cache + this message), as IDs
          new_entities   what this message itself named
          labels         the same, in words (to show the cache in the UI)
          status         "ok" | "missing" | "ambiguous"
          missing        list of unmet requirement groups
          ambiguous      list of {slot, mention, candidates}
          clarification  the question to ask the user (or None)
        """
        cache = cache or {}
        tokens = normalize(message).split()
        years_new = parse_years(message)
        context_years = year_set(years_new) or year_set(cache)
        wanted = allowed_types(intent) if intent else None

        new, ambiguous = self._assign(self._scan(tokens), tokens, context_years, wanted)
        new.update(years_new)

        merged = merge_entities(cache, new)
        self._derive_race(merged, intent)

        status, missing, clarification = "ok", [], None
        if ambiguous:
            status = "ambiguous"
            amb = ambiguous[0]
            options = ", ".join(f"{i}) {c['label']}"
                                for i, c in enumerate(amb["candidates"], 1))
            clarification = (f"I found more than one match for \"{amb['mention']}\". "
                             f"Which one do you mean: {options}?")
        elif intent:
            missing = unmet_groups(intent, merged)
            if missing:
                status = "missing"
                group = missing[0]
                if "race" in group and merged.get("gp_name"):
                    if merged.get("year") is not None:
                        clarification = (f"I could not find the {merged['gp_name']} in "
                                         f"{merged['year']}. Which year do you mean?")
                    else:
                        clarification = f"Which year of the {merged['gp_name']} do you mean?"
                else:
                    clarification = question_for_group(group)

        return {"entities": merged, "new_entities": new,
                "labels": self.describe(merged), "status": status,
                "missing": missing, "ambiguous": ambiguous,
                "clarification": clarification}

    # --------------------------------------------- answering a clarification
    def pick_candidate(self, ambiguity, reply):
        """
        The user answered "Which one do you mean?" with e.g. "Michael" or "2".
        Returns the chosen candidate, or None if the reply is not clear.
        """
        cands = ambiguity["candidates"]
        text = normalize(reply)
        if text.isdigit() and 1 <= int(text) <= len(cands):
            return cands[int(text) - 1]
        words = set(text.split())
        if not words:
            return None
        hits = [c for c in cands if words <= set(normalize(c["name"]).split())]
        return hits[0] if len(hits) == 1 else None

    def apply_choice(self, entities, ambiguity, candidate):
        """Put the user's choice into the entities (replacing the ambiguous slot)."""
        return merge_entities(entities, {ambiguity["slot"]: candidate["id"]})