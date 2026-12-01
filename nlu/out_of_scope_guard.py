"""
out_of_scope_guard.py - catch questions the F1 knowledge graph cannot answer.

The embedding classifier can score an unanswerable question as an F1 intent
because it shares words with real questions ("poem about Monaco", "stock price
of Ferrari", "team principal of Mercedes"). These keyword groups are general
vocabulary, not copies of test sentences:

  nonf1_task          writing, translating, coding, chit-chat, general knowledge
  price_money         prices, tickets, salaries, prize money, budgets
  weather             weather, temperature, rain, wind, humidity
  staff_or_contract   team principals, engineers, owners, contracts, transfers, news
  telemetry_or_laps   lap times, sectors, tyres, safety cars, speeds, fuel
  speculation         the future ("will ...", "next year", "who will win", a year
                      after the data ends) about people, teams or seasons

Speculation is NOT applied to podium-prediction questions: a message that uses
prediction vocabulary (predict, podium, chances, probability, odds, likely, top
three) keeps its normal routing, so "Who will be on the podium?" and "Predict
Norris at Miami" still reach the prediction module.

check(message) -> group name, or None when nothing matches.
"""
import re

DATA_LAST_YEAR = 2024        # the graph / CSVs end with the 2024 season

_FLAGS = re.IGNORECASE

GROUPS = [
    ("nonf1_task", re.compile(
        r"\b(write|compose|draft|generate|make up|create)\b.{0,25}"
        r"\b(poem|song|story|essay|joke|email|e-mail|letter|haiku|limerick|speech|script|"
        r"code|program|report|tweet|caption|lyrics)\b"
        r"|\btranslat\w*|\bhow do you say\b"
        r"|\b(in|into) (spanish|french|german|italian|arabic|japanese|chinese|portuguese|russian)\b"
        r"|\b(poem|joke|recipe|lyrics|horoscope|homework|equation|calculator|calculate)\b"
        r"|\b(capital of|president|prime minister|movie|film|football|soccer|basketball|"
        r"tennis|cricket|bitcoin|stock market)\b"
        r"|\b(who are you|your name|how are you)\b", _FLAGS)),
    ("price_money", re.compile(
        r"\b(stock|share) (price|value)\b|\bprices?\b|\bprize money\b|\bnet worth\b"
        r"|\bsalar(y|ies)\b|\bcosts?\b|\bbudgets?\b|\btickets?\b|\bmerch\w*|\bhotels?\b"
        r"|\bflights?\b|\bbuy\b|\bsponsor\w*|\bhow much (does|do|is|are|would|did)\b.{0,40}"
        r"\b(cost|worth|pay|earn|make)\b", _FLAGS)),
    ("weather", re.compile(
        r"\bweather\b|\btemperatures?\b|\bhow (hot|cold|warm|humid)\b|\bhumidity\b"
        r"|\brain\w*|\bwet race|\bsunny\b|\bsnow\w*|\bstorms?\b|\bwind(y| speed)\b", _FLAGS)),
    ("staff_or_contract", re.compile(
        r"\bteam principals?\b|\bprincipals?\b|\bteam boss\b|\bceo\b|\bchairman\b|\bowners?\b|\bowns\b|\bowned by\b|\bownership\b"
        r"|\b(race |chief |technical )?engineers?\b|\bmechanics?\b|\bstrategists?\b|\bstaff\b"
        r"|\bmanagers?\b|\bcontracts?\b|\btransfer(s|red)?\b|\brumou?rs?\b|\bnews\b|\blatest\b"
        r"|\bheadquarters\b|\bfactory\b|\bretire(ment)? plans?\b", _FLAGS)),
    ("telemetry_or_laps", re.compile(
        r"\blap[- ]by[- ]lap\b|\blap ?times?\b|\bfastest laps?\b|\blap records?\b|\bsector\b"
        r"|\bspeed trap\b|\btop speed\b|\btelemetry\b|\btyres?\b|\btires?\b|\bcompounds?\b"
        r"|\bsafety car\b|\bvsc\b|\bred flag\b|\bdrs\b|\bfuel\b|\bdownforce\b|\bhorsepower\b"
        r"|\bengine (spec|size)\b|\bhow fast\b|\blaps? led\b", _FLAGS)),
]

_FUTURE = re.compile(
    r"\b(next|upcoming|coming|following) (year|season|championship|campaign|race|grand prix|gp|weekend)\b"
    r"|\btomorrow\b|\bin the future\b|\bone day\b|\bsoon\b"
    r"|\bwho (will|would|'ll|is going to|are going to|is gonna)\b"
    r"|\b(will|would|going to|gonna)\b.{0,40}\b(win|retire|leave|join|sign|quit|move|crash|"
    r"become|break|return|replace|stay|continue|beat|lose)\b", _FLAGS)

_AFTER_DATA = re.compile(r"\b(20[2-9]\d|2[1-9]\d\d)\b")

# vocabulary of the podium-prediction intent: speculation is allowed there
_PREDICTION = re.compile(
    r"\bpredict\w*|\bpodium\b|\bchances?\b|\bprobabilit\w*|\bodds\b|\blikel\w*"
    r"|\btop (three|3)\b|\bscore model\b|\brun the (podium )?model\b", _FLAGS)


def _is_after_data(message):
    return any(int(y) > DATA_LAST_YEAR for y in _AFTER_DATA.findall(message))


def check(message):
    """Group name when the message cannot be answered from the graph, else None."""
    text = message or ""
    for name, rx in GROUPS:
        if rx.search(text):
            return name
    if not _PREDICTION.search(text) and (_FUTURE.search(text) or _is_after_data(text)):
        return "speculation"
    return None
