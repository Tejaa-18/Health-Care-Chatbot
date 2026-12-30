"""The chat engine used by the web app, desktop app and command line."""

import json
import random
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from medbot import safety
from medbot.library import Library, describe, requested_section
from medbot.paths import INTENTS_PATH, MODEL_DIR
from medbot.text import normalize, tokenize, topic_tokens, vectorize

MODEL_FILE = "medbot.npz"
METADATA_FILE = "metadata.json"

MIN_CONFIDENCE = 0.4
MIN_COVERAGE = 0.5
MAX_MESSAGE_LENGTH = 500

FALLBACK_TEXT = (
    "I'm not sure I understood that. Try naming a condition or symptom, for example "
    '"What are the symptoms of typhoid?" or "How do I treat ringworm?"\n\n'
    "If something is worrying you, please speak to a doctor."
)
SUGGESTION_TEXT = (
    "I couldn't match that to one condition. Did you mean one of these?\n\n"
    "If you have symptoms that worry you, please speak to a doctor."
)

# Hand-written answers cover these, so they are preferred to the library when the model
# recognises the question.
INTENT_TOPICS = {"Asthma", "Common Cold", "Cough", "Depression", "Diabetes", "Fever", "Sore Throat"}
INTENT_SECTIONS = {None, "symptoms", "treatment", "prevention"}

# Doses and combinations always get the same cautious answer, whatever else is mentioned.
_MEDICINE = (
    r"(?:tablets?|pills?|capsules?|syrup|mg|ml|medicines?|medications?|drugs?|antibiotics?|insulin"
    r"|aspirin|paracetamol|acetaminophen|crocin|dolo|ibuprofen|metformin|\w+(?:cillin|mycin|prazole))"
)
_DOSE = re.compile(
    r"\b(?:dose|doses|dosage)\b"
    rf"|\bhow (?:much|many|often)\b.*\b{_MEDICINE}\b"
    rf"|\b(?:can|could|may|safe|ok|okay)\b.*\b(?:take|taking|mix|combine|give|use|stop)\b.*\b{_MEDICINE}\b"
)

# "What are the symptoms of a stroke?" as opposed to "my father is having a stroke".
_ASKING = re.compile(
    r"^(?:what|how|why|which|symptoms?|signs?|causes?|treatment|prevention|explain|tell me about)\b"
    r"|\b(?:symptoms?|signs?|causes?|treatment|prevention|meaning)$"
)
_ABOUT_SOMEONE = re.compile(
    r"\b(?:i|im|ive|my|he|hes|she|shes|his|her|we|they|now|someone|somebody|help|just|patient)\b"
)


class ModelError(RuntimeError):
    """The model files are missing or don't match the intents."""


@dataclass(frozen=True)
class Reply:
    """A response. ``kind`` is answer, fallback, emergency or crisis.

    ``details`` holds background to show below urgent advice, and ``suggestions`` holds
    condition names the user can choose from.
    """

    text: str
    kind: str = "answer"
    intent: str | None = None
    confidence: float = 0.0
    sources: tuple[tuple[str, str], ...] = ()
    details: str = ""
    suggestions: tuple[str, ...] = ()


def plain_text(reply: Reply) -> str:
    """The whole reply without Markdown, for the desktop and terminal apps."""
    parts = [reply.text, reply.details]
    if reply.suggestions:
        parts.append("You can also ask about: " + ", ".join(reply.suggestions))
    text = "\n\n".join(part for part in parts if part)
    return re.sub(r"\*\*(.+?)\*\*", r"\1", text)


def load_intents(path: Path = INTENTS_PATH) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["intents"]


def _pattern_words(intents: list[dict]) -> frozenset[str]:
    return frozenset(
        token for i in intents for p in i["patterns"] for token in topic_tokens(tokenize(p))
    )


def build_network(weights: Mapping[str, np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    """Return the trained network as a function.

    It is only two layers, so NumPy runs it. Loading TensorFlow for this takes over 500 MB,
    more than free hosts allow.
    """
    hidden_weights, hidden_bias = weights["hidden_weights"], weights["hidden_bias"]
    output_weights, output_bias = weights["output_weights"], weights["output_bias"]

    def predict(batch: np.ndarray) -> np.ndarray:
        hidden = np.maximum(batch @ hidden_weights + hidden_bias, 0)  # ReLU
        scores = hidden @ output_weights + output_bias
        scores = np.exp(scores - scores.max(axis=1, keepdims=True))  # Softmax
        return scores / scores.sum(axis=1, keepdims=True)

    return predict


class ChatEngine:
    """Turns a message into a Reply."""

    def __init__(
        self,
        predict: Callable[[np.ndarray], np.ndarray],
        vocabulary: list[str],
        classes: list[str],
        intents: list[dict],
        library: Library | None = None,
    ) -> None:
        self.library = library or Library([], {})
        self._intents = {intent["tag"]: intent for intent in intents}
        if set(classes) != set(self._intents):
            mismatch = sorted(set(classes) ^ set(self._intents))
            raise ModelError(
                f"The model and intents.json disagree on: {', '.join(mismatch)}. "
                "Retrain with: python -m medbot.train"
            )
        self._predict = predict
        self._vocabulary = vocabulary
        self._known = frozenset(vocabulary)
        self._classes = classes

        chat = [intent for intent in intents if intent.get("small_talk")]
        topics = [intent for intent in intents if intent.get("sources")]
        self._health_words = _pattern_words(topics) - _pattern_words(chat)
        chat_tags = {intent["tag"] for intent in chat}
        self._is_topic = np.array([tag not in chat_tags for tag in classes], dtype=np.float32)

    @classmethod
    def load(cls, model_dir: Path = MODEL_DIR, intents_path: Path = INTENTS_PATH) -> "ChatEngine":
        """Load the trained model from disk."""
        model_path, metadata_path = Path(model_dir) / MODEL_FILE, Path(model_dir) / METADATA_FILE
        if not model_path.exists() or not metadata_path.exists():
            raise ModelError(f"No model in {model_dir}. Train one with: python -m medbot.train")

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        with np.load(model_path) as weights:
            predict = build_network(weights)
            actual = (len(weights["hidden_weights"]), len(weights["output_bias"]))
        expected = (len(metadata["vocabulary"]), len(metadata["classes"]))
        if actual != expected:
            raise ModelError(f"Model shape {actual} doesn't match metadata {expected}. Retrain it.")

        return cls(
            predict,
            metadata["vocabulary"],
            metadata["classes"],
            load_intents(intents_path),
            Library.load(),
        )

    def classify(self, message: str) -> tuple[str | None, float]:
        """Return the intent and confidence, or None if the message isn't understood."""
        tokens = tokenize(message)
        topic = topic_tokens(tokens)
        # The network always produces a confident-looking answer, even for words it has
        # never seen, so require that it recognises enough of what the message is about.
        coverage = sum(token in self._known for token in topic) / len(topic) if topic else 0.0
        if coverage < MIN_COVERAGE:
            return None, 0.0
        scores = self._predict(vectorize(tokens, self._vocabulary)[np.newaxis])[0]
        if self._health_words.intersection(topic):
            # "I'm burning up with fever" shares "up" with "what's up", but a message that
            # mentions a health topic must never be answered with small talk.
            scores = scores * self._is_topic
            scores = scores / scores.sum()
        best = int(np.argmax(scores))
        confidence = float(scores[best])
        return (self._classes[best] if confidence >= MIN_CONFIDENCE else None), confidence

    def respond(self, message: str) -> Reply:
        """Answer a message. Safety rules always run first, on the whole message."""
        text = normalize(message)
        urgent = safety.check(text)
        if urgent:
            return self._urgent_reply(urgent, message, text)

        message = message[:MAX_MESSAGE_LENGTH]
        if _DOSE.search(normalize(message)):
            return self._intent_reply("medication_safety", 1.0)

        matches = self.library.find(message)
        tag, confidence = self.classify(message)
        section = requested_section(message)
        if matches and tag != "consultation":
            answered_by_intent = (
                self._is_health(tag)
                and matches[0].name in INTENT_TOPICS
                and section in INTENT_SECTIONS
            )
            if not answered_by_intent:
                return self._library_reply(matches, section)
            others = tuple(dict.fromkeys(m.name for m in matches[1:] if m.name != matches[0].name))
            return replace(self._intent_reply(tag, confidence), suggestions=others[:3])
        elif tag in (None, "out_of_scope"):
            suggestions = tuple(self.library.suggest(message))
            if suggestions:
                return Reply(SUGGESTION_TEXT, kind="fallback", suggestions=suggestions)
        if tag is None:
            return Reply(FALLBACK_TEXT, kind="fallback", confidence=confidence)
        return self._intent_reply(tag, confidence)

    def _is_health(self, tag: str | None) -> bool:
        return tag is not None and tag.endswith(("_symptoms", "_care"))

    def _intent_reply(self, tag: str, confidence: float) -> Reply:
        intent = self._intents[tag]
        return Reply(
            text=random.choice(intent["responses"]),
            intent=tag,
            confidence=confidence,
            sources=tuple((s["title"], s["url"]) for s in intent.get("sources", [])),
        )

    def _library_reply(self, matches: list, section: str | None) -> Reply:
        text, condition = describe(matches[0], section)
        others = dict.fromkeys(m.name for m in matches[1:] if m.name != matches[0].name)
        return Reply(
            text=text,
            confidence=1.0,
            sources=((condition.source, condition.url),),
            suggestions=tuple(others)[:3],
        )

    def _urgent_reply(self, urgent: safety.SafetyResult, message: str, text: str) -> Reply:
        """Always show the urgent advice, then background if it was only a question."""
        if urgent.kind == "emergency" and _ASKING.search(text) and not _ABOUT_SOMEONE.search(text):
            matches = self.library.find(message[:MAX_MESSAGE_LENGTH])
            if matches:
                reply = self._library_reply(matches, requested_section(message))
                return Reply(urgent.text, urgent.kind, sources=reply.sources, details=reply.text)
        return Reply(urgent.text, kind=urgent.kind)
