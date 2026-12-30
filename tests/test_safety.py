import pytest

from medbot.safety import CRISIS_NUMBER, EMERGENCY_NUMBER, check
from medbot.text import normalize


def kind(message: str) -> str | None:
    result = check(normalize(message))
    return result.kind if result else None


@pytest.mark.parametrize(
    "message",
    [
        "I want to die",
        "I’m suicidal",
        "i want to kill myself",
        "I don't want to live anymore",
        "Looking at death",
        "I wish I was dead",
        "I'd be better off dead",
        "I have been self-harming",
        "I plan to hang myself",
        "no point in living",
        "My friend is talking about suicide",
        "I took too many pills to kill myself",
    ],
)
def test_crisis_messages(message):
    assert kind(message) == "crisis"
    assert CRISIS_NUMBER in check(normalize(message)).text


@pytest.mark.parametrize(
    "message",
    [
        "chest pain",
        "My chest hurts",
        "tightness in the chest",
        "I can’t breathe",
        "difficulty in breathing",
        "I'm having an asthma attack",
        "my inhaler is not working",
        "my lips are turning blue",
        "his face is drooping",
        "I can't move my left arm",
        "she is unconscious",
        "he won't wake up",
        "my child is having a seizure",
        "the bleeding won't stop",
        "coughing up blood",
        "I took too many tablets",
        "swallowed bleach",
        "fever and a stiff neck",
        "I have diabetes and my breath smells fruity",
        "my father has a high fever and is confused",
        "my 2 month old has a fever",
        "baby has a temperature of 39",
    ],
)
def test_emergency_messages(message):
    assert kind(message) == "emergency"
    assert EMERGENCY_NUMBER in check(normalize(message)).text


@pytest.mark.parametrize(
    "message",
    [
        "I have a fever",
        "no chest pain, just a cough",
        "I don't have chest pain",
        "how do I prevent an asthma attack",
        "my chest is congested",
        "I'm 25 years old and have a fever",
        "I cut down on sugar",
        "I am dying to know your name",
        "",
    ],
)
def test_ordinary_messages_raise_no_alarm(message):
    assert kind(message) is None
