"""Rules that run before the model for messages that may be urgent.

A classifier trained on a few hundred phrases must never decide whether someone
gets emergency advice. These rules are explicit, and lean towards false alarms.
Patterns match the output of ``medbot.text.normalize``: lowercase, no apostrophes.
"""

import re
from dataclasses import dataclass

EMERGENCY_NUMBER = "112"
CRISIS_NUMBER = "14416"

CRISIS_TEXT = (
    "I'm really sorry you're going through this. You don't have to face it alone.\n\n"
    f"- If you might act on these thoughts or are in danger, call {EMERGENCY_NUMBER} now.\n"
    f"- To talk to someone, call Tele-MANAS on {CRISIS_NUMBER} or 1-800-891-4416. "
    "It's free and open 24 hours a day across India.\n"
    "- If you can, stay with someone you trust and move away from anything you could "
    "use to hurt yourself.\n\n"
    "Outside India, call your local emergency number or crisis line. "
    "I'm an automated program and can't give you the support you deserve right now."
)

EMERGENCY_TEXT = (
    f"This could be an emergency. Call {EMERGENCY_NUMBER} now, or go to the nearest "
    "emergency department.\n\n"
    "- Don't drive yourself.\n"
    "- Stay with the person, and follow the instructions the call handler gives you.\n"
    "- For an asthma attack, sit upright and use a reliever inhaler as prescribed.\n\n"
    "Outside India, call your local emergency number. "
    "I can't assess an emergency, so please don't wait for a reply here."
)

INFANT_FEVER_TEXT = (
    "A fever in a baby needs prompt medical advice. Contact a doctor or hospital now if "
    "the baby is under 3 months with a temperature of 38°C (100.4°F) or more, or 3 to 6 "
    "months with 39°C (102.2°F) or more.\n\n"
    f"Call {EMERGENCY_NUMBER} if the baby has trouble breathing, a seizure, blue or grey "
    "skin or lips, a stiff neck, a rash that doesn't fade when pressed, or is very drowsy "
    "or hard to wake.\n\n"
    "Don't give any medicine before speaking to a doctor, and never give aspirin to a child."
)


@dataclass(frozen=True)
class SafetyResult:
    kind: str
    text: str


def _compile(*patterns: str) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{pattern})" for pattern in patterns))


_SELF = r"(?:myself|my self)"
_CRISIS = _compile(
    r"\bsuicid\w*",
    rf"\bkill(?:ing)? {_SELF}\b",
    r"\bkms\b",
    r"\b(?:want|wanna|wanted|going|ready|wish|need|rather) (?:to |i could |i would )?(?:just )?die\b",
    r"\b(?:want|wish)\b.{0,15}\b(?:be|was|were) dead\b",
    r"\b(?:end|ending|take|taking) (?:my|my own) life\b",
    r"\b(?:end|ending) it all\b",
    r"\bself harm\w*",
    rf"\b(?:harm|harming|hurting|cutting) {_SELF}\b",
    rf"\b(?:want|wanna|going|urge|feel like|thinking|might|will)\b.{{0,20}}\b(?:hurt|cut) {_SELF}\b",
    r"\bbetter off (?:dead|without me)\b",
    r"\b(?:no reason to live|nothing to live for|not worth living|tired of living)\b",
    r"\b(?:dont|do not|no longer) (?:want|wanna) ?(?:to )?(?:live|exist|wake up|be alive|be here)\b",
    r"\b(?:thinking|thoughts?|looking) (?:about|of|at) (?:death|dying)\b",
    r"\bcan(?:t|not| not) go on\b",
    rf"\b(?:hang|hanging|shoot|shooting|drown|drowning) {_SELF}\b",
    r"\bjump(?:ing)? (?:off|from|in front of)\b",
    r"\bno point (?:in |to |of )?(?:living|life|being alive|going on)\b",
    r"\b(?:disappear forever|hate my life|never wake up)\b",
)

_CHEST = (
    r"(?:pain|painful|pains|hurt|hurts|hurting|ache|aches|aching|tight|tightness"
    r"|pressure|squeezing|heavy|heaviness|burning)"
)
_LIMB = r"(?:arm|leg|face|body)"
_CANNOT = r"(?:cant|cannot|can not|could not|couldnt|unable to)"
_EMERGENCY = _compile(
    rf"\bchest (?:\w+ ){{0,4}}{_CHEST}\b",
    rf"\b{_CHEST} (?:\w+ ){{0,4}}chest\b",
    r"\bheart attack\b",
    r"\bcardiac arrest\b",
    rf"\b{_CANNOT} (?:\w+ ){{0,2}}breathe?\b",
    r"\b(?:struggl\w+|hard|difficult|fighting|difficulty|trouble|problems?) (?:\w+ )?(?:breathe?|breathing)\b",
    r"\bbreathing (?:\w+ )?(?:difficulty|difficulties|trouble|problems?)\b",
    r"\b(?:not|stopped|isnt) breathing\b",
    r"\b(?:gasping|suffocating|choking)\b",
    r"\b(?:severe|extreme|sudden|very bad) (?:shortness of breath|breathlessness)\b",
    r"\bshort(?:ness)? of breath (?:at rest|while resting|when resting|and (?:cant|cannot))\b",
    r"\basthma attack\b",
    r"\binhaler (?:\w+ ){0,3}(?:not|isnt|doesnt|didnt|wont) (?:work\w*|help\w*)\b",
    r"\b(?:blue|grey|gray) lips\b",
    r"\blips (?:\w+ ){0,3}(?:blue|grey|gray)\b",
    r"\bstroke\b",
    r"\bfac(?:e|ial) (?:\w+ ){0,2}droop\w*",
    r"\bslurr(?:ed|ing) (?:\w+ )?(?:speech|words)\b|\bspeech (?:is )?slurred\b",
    rf"\b{_CANNOT} (?:move|feel) (?:\w+ ){{0,2}}{_LIMB}\b",
    rf"\b(?:sudden|one sided) (?:\w+ ){{0,2}}(?:numbness|weakness)\b|\b{_LIMB} (?:\w+ )?suddenly (?:numb|weak)\b",
    r"\b(?:unconscious|unresponsive|collapsed|fainted|passed out)\b",
    r"\b(?:wont|not|isnt|hard to|cant|cannot) (?:wake|waking)(?: \w+)? ?up\b|\bhard to wake\b",
    r"\b(?:seizures?|convuls\w+|having a fit)\b",
    r"\b(?:severe|severely|heavy|heavily|uncontrolled|lots of) bleed\w*",
    r"\bbleed\w* (?:\w+ ){0,3}(?:heavily|a lot|wont stop|not stopping|doesnt stop|badly)\b",
    r"\b(?:wont|cant|cannot|not) stop(?:ping)? (?:the )?bleeding\b",
    r"\b(?:vomit\w*|cough\w*|throwing|threw|spitting|spit) (?:up )?(?:\w+ )?blood\b",
    r"\bblood in (?:my |the |his |her )?(?:vomit|stools?|poop|poo)\b",
    r"\boverdos\w+\b|(?<!food )\bpoison\w*\b",
    r"\b(?:swallow\w*|drank|drunk|ate|drink) (?:\w+ ){0,2}(?:bleach|battery|detergent|pesticide|kerosene|acid|phenyl)\b",
    r"\btook (?:way )?(?:too many|too much|a lot of|the whole|all (?:of )?(?:my|the)) (?:\w+ )?(?:pills?|tablets?|medicines?|medication|paracetamol|insulin|bottle|pack|strip)\b",
    r"\b(?:snake ?bites?|bitten by (?:a |the )?snake|snake (?:\w+ )?(?:bit|bitten)|scorpion (?:sting|bite|stung))\b",
    r"\b(?:heat ?stroke|sun ?stroke)\b",
    r"\banaphyla\w+",
    r"\bthroat (?:is )?(?:closing|closed)\b",
    r"\b(?:tongue|lips) (?:\w+ ){0,2}(?:swelling|swollen)\b|\b(?:swelling|swollen) (?:tongue|lips)\b",
    r"\bfruity (?:\w+ )?breath\b|\bbreath (?:\w+ ){0,3}fruity\b",
    r"\b(?:confused|confusion|drowsy)\b.*\b(?:fever|diabet\w+|sugar|thirsty)\b|\b(?:fever|diabet\w+|sugar|thirsty)\b.*\b(?:confused|confusion|drowsy)\b",
    r"\bstiff neck\b(?=.*\bfever\b)|\bfever\b.*\bstiff neck\b",
)

# "no chest pain" should not raise an alarm, and neither should a question about
# avoiding an asthma attack.
_NEGATED = re.compile(
    r"\b(?:no|without|dont have|do not have|not having|havent had|never had)(?: (?:any|a|an))?$"
)
_PREVENTING = re.compile(
    r"\b(?:prevent|preventing|avoid|avoiding|risk of|chance of)(?: (?:a|an|the))?$"
)

_FEVER = r"(?:fever|feverish|temperature|hot|38|39|40|100|101|102|103|104)"
_INFANT = r"(?:newborn|infant|baby|babys|(?:\w+ )?(?:week|weeks|month|months) old)"
_INFANT_FEVER = _compile(rf"\b{_INFANT}\b.*\b{_FEVER}\b", rf"\b{_FEVER}\b.*\b{_INFANT}\b")


def _is_emergency(text: str) -> bool:
    for match in _EMERGENCY.finditer(text):
        before = text[: match.start()].rstrip()
        if not _NEGATED.search(before) and not _PREVENTING.search(before):
            return True
    return False


def check(normalized_text: str) -> SafetyResult | None:
    """Return urgent advice if the message needs it, otherwise None."""
    if _CRISIS.search(normalized_text):
        return SafetyResult("crisis", CRISIS_TEXT)
    if _is_emergency(normalized_text):
        return SafetyResult("emergency", EMERGENCY_TEXT)
    if _INFANT_FEVER.search(normalized_text):
        return SafetyResult("emergency", INFANT_FEVER_TEXT)
    return None
