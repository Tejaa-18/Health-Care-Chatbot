import json
import re

import pytest

from medbot.library import Library, describe, requested_section
from medbot.paths import ROOT


@pytest.fixture(scope="module")
def library():
    return Library.load()


def found(library, message):
    matches = library.find(message)
    return matches[0].name if matches else None


def test_finds_the_right_condition(library):
    path = ROOT / "data" / "library_evaluation.json"
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    wrong = [
        (question, found(library, question))
        for question, expected in cases
        if (expected or "none") not in (found(library, question) or "none").lower()
    ]
    assert len(wrong) <= 2, wrong


@pytest.mark.parametrize(
    ("message", "name"),
    [
        ("piles", "Hemorrhoids"),
        ("loose motions", "Diarrhea"),
        ("anaemia", "Anemia"),
        ("TB", "Tuberculosis"),
        ("pcod", "Polycystic ovary syndrome (PCOS)"),
        ("a dog bit me", "Animal bites and rabies"),
        ("I have MS", "Multiple Sclerosis"),
    ],
)
def test_everyday_names(library, message, name):
    assert found(library, message) == name


@pytest.mark.parametrize(
    "message",
    ["ms smith is here", "my child is happy", "ALL OF THEM CAN", "first aid box", "a heating pad"],
)
def test_ordinary_words_are_not_diseases(library, message):
    assert found(library, message) is None


def test_every_entry_can_be_shown(library):
    assert len({condition.name.lower() for condition in library.conditions}) > 3000
    for condition in library.conditions:
        assert condition.url.startswith("https://")
        match = library.get(condition.name)
        if condition.name == "Shock":  # Too ambiguous: "I'm in shock about the price".
            assert match is None
            continue
        for section in (None, "symptoms", "treatment"):
            text, _ = describe(match, section)
            assert len(text) > 60


def test_library_gives_no_doses(library):
    for condition in library.conditions:
        for section in ("treatment", "prevention"):
            assert not re.search(r"\d ?mg(?:/kg| taken)", condition.sections.get(section, ""))


def test_our_own_entries_are_complete(library):
    for condition in library.conditions:
        if condition.curated:
            assert {"overview", "treatment", "doctor"} <= set(condition.sections)
            assert "nhs.uk" in condition.url or "who.int" in condition.url


def test_genes_are_not_the_cause_of_a_common_disease(library):
    text, _ = describe(library.find("what causes malaria")[0], "causes")
    assert "mosquito" in text and "mutation" not in text


@pytest.mark.parametrize(
    ("message", "section"),
    [
        ("how do I treat the symptoms of flu", "treatment"),
        ("signs of appendicitis", "symptoms"),
        ("how can I prevent cholera", "prevention"),
        ("why do people get gout", "causes"),
        ("malaria", None),
    ],
)
def test_requested_section(message, section):
    assert requested_section(message) == section


def test_still_is_not_stills_disease(library):
    assert library.find("I'm drinking loads of water and still thirsty") == []


def test_every_suggestion_can_be_opened(library):
    for message in ("shock", "liver", "kidney trouble", "maleria", "throat"):
        for name in library.suggest(message):
            assert library.get(name)
