"""Looks up conditions by name in the NHS, WHO and NIH content under ``data/``."""

import difflib
import gzip
import json
import re
from dataclasses import dataclass, field

from medbot.paths import CONDITIONS_PATH, LIBRARY_PATH
from medbot.text import normalize

# Lower ranks are plainer and more reliable. Our own summaries rank below zero.
CURATED = -1
PLAIN_LANGUAGE = 0
# MedlinePlus Genetics and GARD. For a common condition, these answer "what causes it"
# with a gene, so they are used only when nothing else covers the condition.
RARE_DISEASE = 6

HEADINGS = {
    "overview": "What it is",
    "symptoms": "Symptoms",
    "treatment": "Treatment and care",
    "doctor": "See a doctor if",
    "causes": "Causes",
    "prevention": "Prevention",
    "diagnosis": "Tests and diagnosis",
    "outlook": "Outlook",
    "complications": "Complications",
    "inheritance": "Inheritance",
    "risk": "Who is at risk",
    "frequency": "How common it is",
}
# The first match wins, so "how do I treat the symptoms" asks about treatment.
QUESTIONS = (
    (
        "treatment",
        r"treat\w*|cur(?:e|es|ed|able|ing)|remed(?:y|ies)|solutions?|medicines?|medications?"
        r"|manage\w*|relie\w+|get rid|therap\w+|home care|what (?:should|can|do) i do|help with",
    ),
    ("prevention", r"prevent\w*|avoid\w*|protect\w*|stop (?:it )?spreading|vaccin\w+"),
    ("diagnosis", r"diagnos\w+|tests?|tested|detect\w*|scan"),
    ("symptoms", r"symptoms?|signs?|feels? like|looks? like"),
    ("inheritance", r"inherit\w*|genetic|hereditary|runs? in (?:the )?famil\w+"),
    ("complications", r"complications?|side effects?|long term"),
    ("outlook", r"outlook|prognosis|survi\w+|life expectancy|fatal|how long"),
    ("risk", r"who (?:gets|is at)|risk factors?|at risk"),
    ("causes", r"caus\w+|reasons?|why|spreads?|caught|contagious"),
    ("frequency", r"how (?:common|rare|many people)"),
)
_QUESTIONS = tuple((name, re.compile(rf"\b(?:{pattern})\b")) for name, pattern in QUESTIONS)

SPELLINGS = {
    "diarrhoea": "diarrhea", "anaemia": "anemia", "haemorrhoid": "hemorrhoid",
    "leukaemia": "leukemia", "oedema": "edema", "haemophilia": "hemophilia",
    "thalassaemia": "thalassemia", "gonorrhoea": "gonorrhea", "tumour": "tumor",
    "oesophageal": "esophageal", "coeliac": "celiac", "foetal": "fetal", "goitre": "goiter",
    "ischaemic": "ischemic", "paralysed": "paralyzed", "hypoglycaemia": "hypoglycemia",
    "hyperglycaemia": "hyperglycemia", "septicaemia": "septicemia",
    "apnoea": "apnea",
}  # fmt: skip
# Abbreviations and synonyms that are also everyday words.
AMBIGUOUS = {
    "all", "alpha", "art", "battery", "blow", "bulk", "crypto", "endo", "falls", "fit", "impact",
    "sad", "shock", "still", "help", "who", "was", "what", "how", "can", "has", "not", "you",
    "the", "and",
}  # fmt: skip
# Abbreviations that are also everyday words or names, so they must be typed in capitals.
CAPITALS_ONLY = {"pad", "ed", "del", "dup", "sca", "tos", "pps"}
# Words that appear in many names, so say little about which condition is meant.
GENERIC = {
    "disease", "disorder", "syndrome", "condition", "problem", "infection", "injury", "health",
    "the", "and", "of", "in", "for", "with", "a", "to", "your", "from", "other", "common", "type",
    "chronic", "acute", "pain", "child", "children", "woman", "women", "men", "teen", "drug",
    "medicine", "high", "low", "abuse", "general", "virus", "adult", "family", "care", "long",
    "hot", "cold", "human", "deficiency", "failure", "test", "eating", "sleep", "second", "home",
    "good", "bad", "sore", "time", "day", "work", "phone", "life", "food", "drinking",
    "personal", "people",
}  # fmt: skip


@dataclass(frozen=True)
class Condition:
    name: str
    source: str
    url: str
    rank: int
    sections: dict[str, str] = field(repr=False)
    look: dict | None = field(default=None, repr=False)

    @property
    def curated(self) -> bool:
        return self.rank == CURATED


@dataclass(frozen=True)
class Match:
    """The entries for one condition, best first."""

    conditions: tuple[Condition, ...]
    start: int
    length: int

    @property
    def name(self) -> str:
        return self.conditions[0].name


def words(text: str) -> list[str]:
    """Normalized words, singular and in American spelling, as the sources write them."""
    result = []
    for word in normalize(text).split():
        if word.endswith("ies") and len(word) > 5:
            word = word[:-3] + "y"
        elif word.endswith(("shes", "ches", "xes", "sses")):
            word = word[:-2]
        elif word in ("aids", "sids"):
            pass  # "First aid" isn't about AIDS.
        elif word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
            word = word[:-1]
        result.append(SPELLINGS.get(word, word))
    return result


def requested_section(message: str) -> str | None:
    text = normalize(message)
    return next((name for name, pattern in _QUESTIONS if pattern.search(text)), None)


class Library:
    def __init__(self, documents: list[dict], aliases: dict[str, str]) -> None:
        self._index: dict[tuple[str, ...], list[Condition]] = {}
        self._capitals: set[tuple[str, ...]] = set()  # Matched only when typed as "MS" or "RA".
        self._names: dict[str, set[str]] = {}
        self._typo_targets: dict[str, str] = {}
        self._common_words: set[str] = set()
        self.conditions: list[Condition] = []

        for document in documents:
            condition = Condition(
                name=document["name"],
                source=document["source"],
                url=document["url"],
                rank=document["rank"],
                sections=document["sections"],
                look=document.get("look"),
            )
            self.conditions.append(condition)
            for alias in [document["name"], *document["synonyms"]]:
                self._add(alias, condition)
            if condition.rank <= PLAIN_LANGUAGE:
                self._common_words.update(normalize(" ".join(condition.sections.values())).split())
                key_words = {w for w in words(condition.name) if w not in GENERIC and len(w) > 2}
                self._names.setdefault(condition.name, key_words)

        for alias, name in aliases.items():
            for condition in self._index[tuple(words(name))]:
                self._add(alias, condition)
        # "chILD" is a rare lung disease, but "child" is just a word.
        for key in [key for key in self._index if len(key) == 1 and key[0] in self._common_words]:
            named = [c for c in self._index[key] if c.rank <= 0 or tuple(words(c.name)) == key]
            if named:
                self._index[key] = named
            elif key not in self._capitals:
                del self._index[key]
        for entries in self._index.values():
            entries.sort(key=lambda condition: condition.rank)
        self._longest = max(map(len, self._index), default=0)
        # Never suggest a name that can't then be looked up, such as "Shock".
        self._names = {name: keys for name, keys in self._names.items() if self.get(name)}

        for key, entries in self._index.items():
            if len(key) == 1 and len(key[0]) >= 5 and entries[0].rank <= PLAIN_LANGUAGE:
                self._typo_targets[key[0]] = entries[0].name

    def _add(self, alias: str, condition: Condition) -> None:
        # "Neurofibromatosis (NF1)" should also match without the brackets.
        forms = {alias, re.sub(r"\s*\([^)]*\)", "", alias)}
        if condition.rank < RARE_DISEASE:  # People say "Alzheimer's", without "disease".
            forms.add(re.sub(r"^(\w+'s) (?:disease|syndrome)$", r"\1", alias, flags=re.I))
        for text in forms:
            key = tuple(words(text))
            if not key or (len(key) == 1 and (key[0] in AMBIGUOUS or len(key[0]) < 2)):
                continue
            entries = self._index.setdefault(key, [])
            if condition not in entries:
                entries.append(condition)
            plain = any(entry.rank <= PLAIN_LANGUAGE for entry in entries)
            typed_in_capitals = text.isupper() and (len(text) == 2 or not plain)
            if len(key) == 1 and (key[0] in CAPITALS_ONLY or typed_in_capitals):
                self._capitals.add(key)
            elif not text.isupper():
                self._capitals.discard(key)

    @classmethod
    def load(cls) -> "Library":
        curated = json.loads(CONDITIONS_PATH.read_text(encoding="utf-8"))
        own = [{**document, "rank": CURATED} for document in curated["conditions"]]
        return cls(own + json.loads(gzip.decompress(LIBRARY_PATH.read_bytes())), curated["aliases"])

    def find(self, message: str) -> list[Match]:
        """Return the conditions named in a message, the most specific name first."""
        spoken = words(message)
        shouting = message.isupper() and len(spoken) > 2
        typed_capitals = set() if shouting else set(re.findall(r"\b[A-Z][A-Z0-9]+\b", message))
        capitals = {word.lower() for word in typed_capitals}
        matches, position = [], 0
        while position < len(spoken):
            for length in range(min(self._longest, len(spoken) - position), 0, -1):
                key = tuple(spoken[position : position + length])
                entries = self._index.get(key)
                if entries and (key not in self._capitals or key[0] in capitals):
                    if entries[0].rank < RARE_DISEASE:
                        entries = [entry for entry in entries if entry.rank < RARE_DISEASE]
                    matches.append(Match(tuple(entries), position, length))
                    position += length
                    break
            else:
                position += 1
        return sorted(matches, key=lambda match: (-match.length, match.start))

    def get(self, name: str) -> Match | None:
        """Look up one exact name."""
        entries = self._index.get(tuple(words(name)))
        return Match(tuple(entries), 0, 1) if entries else None

    def suggest(self, message: str, limit: int = 4) -> list[str]:
        """Return names that share a word with the message, or that it may misspell."""
        spoken = {word for word in words(message) if word not in GENERIC and len(word) > 2}
        scored = [
            (len(spoken & key_words) / len(key_words), name)
            for name, key_words in self._names.items()
            if spoken & key_words
        ]
        if scored:
            best = max(score for score, _ in scored)
            scored = [item for item in scored if item[0] > best / 2]
            return [name for _, name in sorted(scored, key=lambda s: (-s[0], s[1]))[:limit]]
        names = []
        for word in normalize(message).split():
            if len(word) >= 5 and word not in self._common_words:
                for close in difflib.get_close_matches(word, self._typo_targets, 2, 0.8):
                    if self._typo_targets[close] not in names:
                        names.append(self._typo_targets[close])
        return names[:limit]


def describe(match: Match, section: str | None) -> tuple[str, Condition]:
    """Return the answer about a condition, and the entry it came from."""
    best = match.conditions[0]
    if section:
        best = next((c for c in match.conditions if section in c.sections), best)
    if section in best.sections:
        shown = [section]
        if section in ("symptoms", "treatment") and "doctor" in best.sections:
            shown.append("doctor")
    else:
        shown = [s for s in ("overview", "symptoms", "treatment", "doctor") if s in best.sections]
        if not best.curated:
            shown = shown[:2]
        shown = shown or [next(iter(best.sections))]

    parts = [f"**{best.name}**"]
    if section and section not in best.sections:
        # A summary often covers the question without a separate section for it.
        text = " ".join(best.sections[name] for name in shown).lower()
        if not dict(_QUESTIONS)[section].search(text):
            topic = HEADINGS[section].lower()
            parts.append(f"I don't have specific information about {topic}. Here is a summary.")
    for name in shown:
        # A lone overview needs no heading.
        heading = f"**{HEADINGS[name]}**\n\n" if len(shown) > 1 or name != "overview" else ""
        parts.append(heading + best.sections[name])
    if best.curated:
        parts.append("This is general information. Only a doctor can tell you what you have.")
    else:
        parts.append(
            "This is general information published before 2020, so treatment may have changed. "
            "Check the link for updates, and ask a doctor about your own situation."
        )
    return "\n\n".join(parts), best
