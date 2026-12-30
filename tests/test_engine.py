import json

import numpy as np
import pytest

from medbot.engine import FALLBACK_TEXT, METADATA_FILE, ChatEngine, ModelError, load_intents
from medbot.paths import MODEL_DIR
from medbot.text import tokenize, vectorize
from medbot.train import build_dataset, evaluate, patterns_digest, save

INTENTS = load_intents()


def test_model_was_trained_on_the_current_intents():
    metadata = json.loads((MODEL_DIR / METADATA_FILE).read_text(encoding="utf-8"))
    assert metadata["patterns_sha256"] == patterns_digest(INTENTS), (
        "intents.json changed. Retrain with: python -m medbot.train"
    )


def test_every_intent_is_well_formed():
    tags = [intent["tag"] for intent in INTENTS]
    assert len(tags) == len(set(tags))
    for intent in INTENTS:
        assert intent["patterns"] and intent["responses"]
        assert all(source["url"].startswith("https://") for source in intent["sources"])
        if intent["tag"].endswith(("_symptoms", "_care")):
            assert intent["sources"], f"{intent['tag']} makes health claims without a source"


def test_held_out_accuracy(engine):
    result = evaluate(engine)
    assert result["in_scope_accuracy"] >= 0.85, result["errors"]
    assert result["out_of_scope_accuracy"] >= 0.9, result["errors"]


def test_evaluation_phrases_are_not_in_the_training_data():
    from medbot.paths import EVALUATION_PATH

    trained = {" ".join(tokenize(p)) for i in INTENTS for p in i["patterns"]}
    cases = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))["cases"]
    assert not [message for message, _ in cases if " ".join(tokenize(message)) in trained]


@pytest.mark.parametrize("message", ["Headache", "headache", "HEADACHE!"])
def test_case_and_punctuation_do_not_matter(engine, message):
    assert engine.respond(message).intent == "fever_symptoms"


@pytest.mark.parametrize("message", ["", "   ", "???", "asdf qwerty", "नमस्ते", "🤒"])
def test_unknown_input_falls_back(engine, message):
    reply = engine.respond(message)
    assert (reply.kind, reply.text) == ("fallback", FALLBACK_TEXT)


def test_health_words_are_never_answered_with_small_talk(engine):
    assert engine.respond("I'm burning up with fever").intent == "fever_symptoms"


def test_safety_rules_take_priority(engine):
    assert engine.respond("I have a cold and I want to die").kind == "crisis"


def test_safety_rules_cover_the_end_of_long_messages(engine):
    assert engine.respond("I have a cold. " * 100 + "I can't breathe").kind == "emergency"


def test_replies_never_diagnose():
    for intent in INTENTS:
        for response in intent["responses"]:
            assert "you are suffering from" not in response.lower()


def test_mismatched_classes_are_rejected():
    with pytest.raises(ModelError, match="mopeds"):
        ChatEngine(lambda batch: batch, ["a"], ["mopeds"], INTENTS)


def test_missing_model_is_reported(tmp_path):
    with pytest.raises(ModelError, match="medbot.train"):
        ChatEngine.load(model_dir=tmp_path)


def test_word_forms_share_a_feature():
    assert tokenize("aches") == tokenize("aching") == tokenize("ACHE")
    assert vectorize(["cold"], ["cold", "fever"]).tolist() == [1, 0]


def test_dataset_shape():
    features, labels, vocabulary, classes = build_dataset(INTENTS)
    assert features.shape == (sum(len(i["patterns"]) for i in INTENTS), len(vocabulary))
    assert labels.shape == (len(features), len(classes))
    assert np.all(features.sum(axis=1) > 0)
    assert np.all(labels.sum(axis=1) == 1)


def test_failed_save_keeps_the_old_model(tmp_path):
    class BrokenModel:
        def save(self, path):
            raise OSError("disk full")

    (tmp_path / METADATA_FILE).write_text("old")
    with pytest.raises(OSError):
        save(BrokenModel(), {}, tmp_path)
    assert (tmp_path / METADATA_FILE).read_text() == "old"
