"""The chat engine used by the web app, desktop app and command line."""

import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from medbot import safety
from medbot.paths import INTENTS_PATH, MODEL_DIR
from medbot.text import normalize, tokenize, topic_tokens, vectorize

MODEL_FILE = "medbot.keras"
METADATA_FILE = "metadata.json"

MIN_CONFIDENCE = 0.4
MIN_COVERAGE = 0.5
MAX_MESSAGE_LENGTH = 500

FALLBACK_TEXT = (
    "I'm not sure I understood that. I can help with colds, fever, diabetes, depression "
    "and asthma.\n\n"
    'Try rephrasing, for example "What are the symptoms of a cold?" or "How can I '
    'prevent diabetes?" If something is worrying you, please speak to a doctor.'
)


class ModelError(RuntimeError):
    """The model files are missing or don't match the intents."""


@dataclass(frozen=True)
class Reply:
    """A response. ``kind`` is answer, fallback, emergency or crisis."""

    text: str
    kind: str = "answer"
    intent: str | None = None
    confidence: float = 0.0
    sources: tuple[tuple[str, str], ...] = ()


def load_intents(path: Path = INTENTS_PATH) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["intents"]


def _pattern_words(intents: list[dict]) -> frozenset[str]:
    return frozenset(
        token for i in intents for p in i["patterns"] for token in topic_tokens(tokenize(p))
    )


class ChatEngine:
    """Turns a message into a Reply."""

    def __init__(
        self,
        predict: Callable[[np.ndarray], np.ndarray],
        vocabulary: list[str],
        classes: list[str],
        intents: list[dict],
    ) -> None:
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

        from tensorflow import keras  # Slow to import, so only when needed.

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        model = keras.models.load_model(model_path, compile=False)
        expected = (len(metadata["vocabulary"]), len(metadata["classes"]))
        actual = (model.input_shape[-1], model.output_shape[-1])
        if actual != expected:
            raise ModelError(f"Model shape {actual} doesn't match metadata {expected}. Retrain it.")

        def predict(batch: np.ndarray) -> np.ndarray:
            return np.asarray(model(batch, training=False))

        return cls(predict, metadata["vocabulary"], metadata["classes"], load_intents(intents_path))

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
        urgent = safety.check(normalize(message))
        if urgent:
            return Reply(urgent.text, kind=urgent.kind)

        tag, confidence = self.classify(message[:MAX_MESSAGE_LENGTH])
        if tag is None:
            return Reply(FALLBACK_TEXT, kind="fallback", confidence=confidence)
        intent = self._intents[tag]
        return Reply(
            text=random.choice(intent["responses"]),
            intent=tag,
            confidence=confidence,
            sources=tuple((s["title"], s["url"]) for s in intent.get("sources", [])),
        )
