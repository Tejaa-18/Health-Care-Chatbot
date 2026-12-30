"""Train the intent classifier: ``python -m medbot.train``.

This needs TensorFlow (``requirements-dev.txt``). The apps don't.
"""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from medbot.engine import METADATA_FILE, MODEL_FILE, ChatEngine, build_network, load_intents
from medbot.library import Library
from medbot.paths import EVALUATION_PATH, INTENTS_PATH, MODEL_DIR
from medbot.text import tokenize, vectorize

SEED = 42
EPOCHS = 150


def patterns_digest(intents: list[dict]) -> str:
    """Fingerprint the training data, so that tests can spot a stale model."""
    data = json.dumps([[i["tag"], i["patterns"]] for i in intents], ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def build_dataset(intents: list[dict]) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Return features, one-hot labels, vocabulary and classes."""
    documents = [(tokenize(p), i["tag"]) for i in intents for p in i["patterns"]]
    vocabulary = sorted({token for tokens, _ in documents for token in tokens})
    classes = sorted(i["tag"] for i in intents)
    features = np.stack([vectorize(tokens, vocabulary) for tokens, _ in documents])
    labels = np.eye(len(classes), dtype=np.float32)[[classes.index(tag) for _, tag in documents]]
    return features, labels, vocabulary, classes


def fit(features: np.ndarray, labels: np.ndarray, epochs: int = EPOCHS) -> dict[str, np.ndarray]:
    """Train the network with Keras and return its weights."""
    from tensorflow import keras

    keras.utils.set_random_seed(SEED)
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(features.shape[1],)),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(labels.shape[1], activation="softmax"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.005),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    model.fit(features, labels, epochs=epochs, batch_size=16, verbose=0)
    names = ("hidden_weights", "hidden_bias", "output_weights", "output_bias")
    return dict(zip(names, model.get_weights(), strict=True))


def evaluate(engine: ChatEngine, path: Path = EVALUATION_PATH) -> dict:
    """Score the engine on held-out phrases. A null label means "should not be answered"."""
    cases = json.loads(Path(path).read_text(encoding="utf-8"))["cases"]
    correct = {"in_scope": 0, "out_of_scope": 0}
    totals = {"in_scope": 0, "out_of_scope": 0}
    errors = []
    for message, expected in cases:
        reply = engine.respond(message)
        group = "out_of_scope" if expected is None else "in_scope"
        declined = reply.kind == "fallback" or reply.intent == "out_of_scope"
        ok = declined if expected is None else reply.intent == expected
        totals[group] += 1
        correct[group] += ok
        if not ok:
            errors.append(
                (message, expected, reply.intent or reply.kind, round(reply.confidence, 2))
            )
    return {
        "in_scope_accuracy": round(correct["in_scope"] / totals["in_scope"], 3),
        "out_of_scope_accuracy": round(correct["out_of_scope"] / totals["out_of_scope"], 3),
        "cases": sum(totals.values()),
        "errors": errors,
    }


def save(weights: dict[str, np.ndarray], metadata: dict, output: Path) -> None:
    """Write both files, replacing the old ones only once both are complete."""
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as staging:
        np.savez(Path(staging) / MODEL_FILE, **weights)
        (Path(staging) / METADATA_FILE).write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        for name in (MODEL_FILE, METADATA_FILE):
            os.replace(Path(staging) / name, output / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MODEL_DIR, help="where to save the model")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    intents = load_intents(INTENTS_PATH)
    features, labels, vocabulary, classes = build_dataset(intents)
    print(
        f"Training on {len(features)} phrases, {len(classes)} intents, {len(vocabulary)} words..."
    )
    weights = fit(features, labels, args.epochs)

    engine = ChatEngine(build_network(weights), vocabulary, classes, intents, Library.load())
    metrics = evaluate(engine)
    errors = metrics.pop("errors")
    metadata = {
        "classes": classes,
        "vocabulary": vocabulary,
        "patterns_sha256": patterns_digest(intents),
        "evaluation": metrics,
    }
    save(weights, metadata, args.output)

    print(f"Held-out accuracy, topics it covers:   {metrics['in_scope_accuracy']:.0%}")
    print(f"Held-out accuracy, topics to decline:  {metrics['out_of_scope_accuracy']:.0%}")
    for message, expected, got, confidence in errors:
        print(f"  missed: {message!r} expected {expected}, got {got} ({confidence})")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
